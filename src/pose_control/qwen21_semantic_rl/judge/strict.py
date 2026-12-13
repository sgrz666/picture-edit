"""Versioned offline anatomy checks. Keep raw observations separate from score ceilings."""
from __future__ import annotations

from math import ceil
from .auth import Crop
from .schema import _object, validate_box


VERSION = "dual-anatomy-v2"
BODY = ("extra_leg", "extra_arm", "missing_leg", "missing_arm", "detached_limb",
        "duplicated_limb", "residual_limb", "fused_limbs", "wrong_owner", "joint_deformation",
        "implausible_proportion", "detached_foot", "extra_foot", "torso_deformation")
FACE = ("eye_deformation", "mouth_teeth", "nose_deformation", "asymmetry", "face_structure",
        "face_texture", "face_blur", "glasses_artifact", "double_features")
HAND = ("extra_finger", "missing_finger", "fused_fingers", "joint_deformation", "wrist_disconnect",
        "hand_blob", "missing_hand", "extra_hand", "wrong_owner", "hand_blur")
CONTACT = ("lost_contact", "merged_hands", "penetration", "wrong_owner", "ambiguous_contact")
UNKNOWN = ("occluded_normal", "low_resolution", "uncertain")
SEVERE = frozenset(("extra_leg", "extra_arm", "missing_leg", "missing_arm", "detached_limb",
                    "duplicated_limb", "residual_limb", "fused_limbs", "detached_foot", "extra_foot",
                    "torso_deformation", "wrong_owner", "extra_finger", "missing_finger", "fused_fingers",
                    "wrist_disconnect", "hand_blob", "missing_hand", "extra_hand", "double_features",
                    "face_structure", "eye_deformation", "mouth_teeth", "merged_hands", "penetration"))
PARTS = {
    "structure": {"p1_body": BODY, "p2_body": BODY},
    "face": {"p1_face": FACE, "p2_face": FACE},
    "hands": {**{f"p{i}_{side}_hand": HAND for i in (1, 2) for side in ("left", "right")},
              "interaction": CONTACT},
    "preserve": {k: (k,) for k in ("pose", "identity", "clothing", "background")},
}

COMMON = """严格检查生成图，p1 为画面左侧人物，p2 为右侧。裁剪是同一张图的局部，不可重复计数。
每个区域先写 evidence（简短中文，说明具体位置和可见现象），再填最严重的 error 和 0–4 整数 score。
4 仅限细节清晰且正常，3 轻微瑕疵，2 明显缺陷，1 严重变形，0 结构崩坏。
证据不足填 low_resolution、occluded_normal 或 uncertain，score 填 null。禁止臆测被挡部位。
可见的糊成块、重复或断开必须报错，不能用低分辨率掩盖。不得因构图好、衣着一致或人物可辨认而抵消缺陷。"""
PROMPTS = {
    "structure": """图一是生成图，图二为同图下半部分全宽放大观察区。先从画面最左扫到最右，找出每只鞋、
脚、悬空裤管和每条腿，包括两边边缘伸出的横向残肢、向后弯起的腿和站立腿。逐一追踪脚→膝→髋，
手→肘→肩。不要默认每人有两条腿。legs/arms 分别填实际看见的肢体数（包括多余、脱离的残肢），
无法确定归属的孤立腿或手臂只计入 orphan_legs/orphan_arms，正常遮挡、投影、包带、衣褶不要计入。
evidence 写清各肢体的方向。任何第三条腿、多余脚、断肢、重复肢体都属严重错误，最多1分。
正常双人合计应有四条腿、四条手臂。只审人体结构，不评姿势是否优美。""",
    "face": """按标签逐张审脸。看两眼眼睑与瞳孔是否错位或融化、鼻口是否扭曲、牙齿是否成块、
镜框与皮肤是否融合、轮廓是否重影、皮肤是否糊成塑料。自然笑眼、帽檐和眼镜遮挡本身不是错误。
眼口变形、器官重复至多1分；可见的明显涂抹至多2分。禁止仅因为人物在微笑就给高分。""",
    "hands": """按标签检查四只手和中间两手的接触，左右按人物自身。检查每只手腕和手掌连接、指根、
指尖和指间边界。握拳、自遮挡不能推断缺指；可见手指粘成块、掌指融化、断腕或两只手并成一只最多1分。
interaction 检查 p1 左手和 p2 右手是否有两个独立手腕、手掌和可信接触。不能仅据轮廓重叠判断接触。""",
    "preserve": """按标签比较源图 A、目标骨架和生成图。两人分别比对姿势、身份、衣着；背景只对比 A 中
没有被人物遮挡的共同区域。检查原位置残留、肢体方向与骨架不符。逐项报告较差一人的缺陷。
另填 overall 表示生成图整体质量；多肢、断肢或脸手严重崩坏的图不能给高分。""",
}


def schema(stage):
    fields = {}
    count = {"type": "integer", "minimum": 0, "maximum": 10}
    score = {"type": "integer", "minimum": 0, "maximum": 4}
    if stage == "structure":
        fields.update(orphan_legs=count, orphan_arms=count)
    for name, errors in PARTS[stage].items():
        region = {"evidence": {"type": "string"}}
        if stage == "structure":
            region.update(legs=count, arms=count)
        region.update(error={"type": "string", "enum": ["none", *errors, *UNKNOWN]},
                      score={"anyOf": [score, {"type": "null"}]})
        fields[name] = _object(region)
    if stage == "preserve":
        fields["overall"] = score
    return _object(fields)


def validate(stage, data):
    def check(value, spec):
        if "anyOf" in spec:
            if value is not None:
                check(value, spec["anyOf"][0])
        elif spec["type"] == "object":
            if not isinstance(value, dict) or value.keys() != spec["properties"].keys():
                raise ValueError("Unexpected fields")
            for key, child in spec["properties"].items():
                check(value[key], child)
        elif spec["type"] == "integer":
            if type(value) is not int or not spec["minimum"] <= value <= spec["maximum"]:
                raise ValueError("Invalid count or score")
        elif not isinstance(value, str) or not value.strip() or len(value) > 600 or (
                "enum" in spec and value not in spec["enum"]):
            raise ValueError("Invalid evidence or error type")
    check(data, schema(stage))
    for name in PARTS[stage]:
        row = data[name]
        if row["score"] is None and row["error"] not in UNKNOWN:
            raise ValueError("Missing score for an assessable region")


def adjudicate(results):
    """Apply conservative caps, without inferring missing limbs from occlusion."""
    regions, flags = {}, set()
    for stage, names in PARTS.items():
        data = results[stage]
        validate(stage, data)
        for name in names:
            row = data[name]
            error = row["error"]
            errors = set() if error in ("none", *UNKNOWN) else {error}
            if stage == "structure":
                for part in ("leg", "arm"):
                    if row[part + "s"] > 2:
                        errors.add("extra_" + part)
                flags.update(errors)
            cap = 1 if errors & SEVERE else 2 if errors else 4
            score = None if error in UNKNOWN else min(row["score"], cap)
            if errors & SEVERE and score is None:
                score = cap
            regions[name] = dict(score=score, errors=sorted(errors), evidence=row["evidence"],
                                 raw_score=row["score"], raw_error=error)
    body = results["structure"]
    for part in ("leg", "arm"):
        if body["orphan_" + part + "s"]:
            flags.add("detached_" + part)
    failed = bool(flags & (SEVERE | {"detached_leg", "detached_arm"}))
    severe = any(set(r["errors"]) & SEVERE or (r["score"] is not None and r["score"] <= 1)
                 for r in regions.values())
    uncertain = [k for k, r in regions.items() if r["score"] is None]
    cap = 1 if failed or severe else 2 if any(r["score"] == 2 for r in regions.values()) else 4
    overall = min(cap, results["preserve"]["overall"])
    return dict(regions=regions, structure_flags=sorted(flags), severe_structure=failed,
                unassessable=uncertain, overall=overall, overall_raw=results["preserve"]["overall"],
                decision="reject" if overall <= 1 else "review" if uncertain or overall == 2 else "pass")


def context_box(boxes, hw, minimum):
    """Include the union of target and detected ROIs with native-pixel context at all edges."""
    h, w = hw
    for box in boxes:
        validate_box(box)
    def span(axis, size):
        lo, hi = min(b[axis] for b in boxes), max(b[axis + 2] for b in boxes)
        width = min(1000, max(ceil(minimum * 1000 / size), 2 * (hi - lo)))
        start = max(0, min(1000 - width, (lo + hi - width) // 2))
        return start, start + width
    x, xx = span(0, w)
    y, yy = span(1, h)
    return x, y, xx, yy


def inputs(stage, image, refs, anchors, matched, hw):
    if stage == "structure":
        return [image, Crop(image, "lower_body", (0, 520, 1000, 1000))]
    if stage == "preserve":
        return [*refs, image]
    boxes = {s.region_id.replace(":", "_"): [s.bbox] + (
        [matched[s.region_id]["bbox_1000"]] if matched[s.region_id].get("bbox_1000") else [])
        for s in anchors if s.body_part in ("face", "left_hand", "right_hand")}
    if stage == "hands":
        boxes["interaction"] = boxes["p1_left_hand"] + boxes["p2_right_hand"]
    return [image] + [Crop(image, name, context_box(boxes[name], hw, 224 if name == "interaction"
                                                    else 144 if stage == "face" else 112))
                      for name in PARTS[stage]]
