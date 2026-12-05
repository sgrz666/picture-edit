"""V3 身体/膝盖门：COCO-18 body 点，判定「膝盖以上完整画面」。

DWPose 134 点布局：0-17 为 COCO-18 body（0 鼻、1 颈、2/5 肩、3/6 肘、
4/7 腕、8/11 髋、9/12 膝、10/13 踝、14-17 眼耳）；18-23 为 6 个 foot 点；
24 起 face；92/113 起手。本模块只读 candidate/confidence，不调用模型。
"""
from __future__ import annotations

import math

NOSE, NECK = 0, 1
RSHO, RELB, RWRI = 2, 3, 4
LSHO, LELB, LWRI = 5, 6, 7
RHIP, RKNEE, RANK = 8, 9, 10
LHIP, LKNEE, LANK = 11, 12, 13
REQUIRED_CORE = (NOSE, NECK, RSHO, LSHO, RHIP, LHIP)
KNEE_POINTS = (RKNEE, LKNEE)

DEFAULT_BODY = {
    "confidence_min": .3,
    "outside_margin_px": 2,
    "min_area_share": .08,
    "max_second_to_primary_ratio": .25,
    "min_body_span_ratio": .30,
    "knee_bottom_margin_ratio": .02,
    "knee_top_margin_ratio": .02,
    "min_kneeup_frames": 6,
    "min_kneeup_rate": .60,
}


def _settings(config):
    result = dict(DEFAULT_BODY)
    for key, value in (config or {}).items():
        if key in result and not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value):
            result[key] = float(value)
    return result


def _point(xy, confidence, index):
    try:
        return float(xy[index][0]), float(xy[index][1]), float(confidence[index])
    except (TypeError, ValueError, IndexError, KeyError):
        return None


def _valid(xy, confidence, index, width, height, margin, threshold):
    point = _point(xy, confidence, index)
    if point is None:
        return False
    x, y, score = point
    return (score >= threshold and math.isfinite(x) and math.isfinite(y)
            and -margin <= x < width + margin and -margin <= y < height + margin)


def _in_frame(x, y, width, height, margin):
    return -margin <= x < width + margin and -margin <= y < height + margin


def _knee(xy, confidence, hip, knee, ankle, width, height, margin, threshold):
    """返回 (point, source, confidence)；低置信/错检时用髋-踝中点插值。"""
    direct = _point(xy, confidence, knee)
    if direct is not None and direct[2] >= threshold and _in_frame(direct[0], direct[1], width, height, margin):
        return [direct[0], direct[1]], "direct", direct[2]
    hp, ap = _point(xy, confidence, hip), _point(xy, confidence, ankle)
    if (hp is None or ap is None or hp[2] < threshold or ap[2] < threshold
            or not _in_frame(hp[0], hp[1], width, height, margin)
            or not _in_frame(ap[0], ap[1], width, height, margin)):
        return None, "missing", 0.
    point = [(hp[0] + ap[0]) / 2., (hp[1] + ap[1]) / 2.]
    if not _in_frame(point[0], point[1], width, height, margin):
        return None, "missing", 0.
    return point, "interp", min(hp[2], ap[2])


def body_state(detection, image_hw, config=None):
    """输出 JSON 友好的身体/膝盖判定。detection 需含 candidate/confidence/original_hw。"""
    settings = _settings(config)
    height, width = int(image_hw[0]), int(image_hw[1])
    margin = settings["outside_margin_px"]
    threshold = settings["confidence_min"]
    candidate = detection.get("candidate") or []
    confidence = detection.get("confidence") or []
    reasons = []

    area_share = detection.get("area_share", detection.get("primary_image_area_share"))
    if area_share is None:
        box = detection.get("primary_box")
        if box is not None and len(box) == 4:
            area_share = float((box[2] - box[0]) * (box[3] - box[1]) / float(width * height))
        else:
            area_share = 0.
    area_share = float(area_share)
    second_ratio = float(detection.get("second_to_primary_ratio") or 0.)

    trusted = 0
    for index in range(18):
        if _valid(candidate, confidence, index, width, height, margin, threshold):
            trusted += 1

    if candidate is None or len(candidate) < 18 or len(confidence) < 18 or trusted == 0:
        reasons.append("no_person")
    if area_share < settings["min_area_share"]:
        reasons.append("primary_person_too_small")
    if second_ratio > settings["max_second_to_primary_ratio"]:
        reasons.append("second_foreground_person_too_large")
    if trusted < 6:
        reasons.append("insufficient_body_geometry")

    required_missing = [index for index in REQUIRED_CORE if not _valid(candidate, confidence, index, width, height, margin, threshold)]
    if required_missing:
        reasons.append("required_body_points_missing")

    right, right_source, right_conf = _knee(
        candidate, confidence, RHIP, RKNEE, RANK, width, height, margin, threshold)
    left, left_source, left_conf = _knee(
        candidate, confidence, LHIP, LKNEE, LANK, width, height, margin, threshold)
    for name, point in (("right", right), ("left", left)):
        if point is None:
            reasons.append(f"knee_{name}_missing")
            continue
        if point[1] > (1. - settings["knee_bottom_margin_ratio"]) * height:
            reasons.append(f"knee_{name}_too_close_to_bottom")
        if point[1] < settings["knee_top_margin_ratio"] * height:
            reasons.append(f"knee_{name}_too_high")

    nose = _point(candidate, confidence, NOSE)
    knee_mid_y = None
    if right is not None and left is not None:
        knee_mid_y = (right[1] + left[1]) / 2.
    span_ratio = None
    if nose is not None and knee_mid_y is not None and height > 0:
        span_ratio = float((knee_mid_y - nose[1]) / height)
        if span_ratio < settings["min_body_span_ratio"]:
            reasons.append("body_span_too_small")

    full = (not reasons)
    return {
        "full_above_knee": bool(full),
        "area_share": area_share,
        "second_to_primary_ratio": second_ratio,
        "trusted_inframe_body_points": int(trusted),
        "required_body_points": list(REQUIRED_CORE),
        "required_missing": required_missing,
        "knee_points": list(KNEE_POINTS),
        "knee_a": right,
        "knee_b": left,
        "knee_a_source": right_source,
        "knee_b_source": left_source,
        "knee_a_confidence": float(right_conf),
        "knee_b_confidence": float(left_conf),
        "knee_mid_y": knee_mid_y,
        "nose_y": nose[1] if nose is not None else None,
        "body_span_ratio": span_ratio,
        "reasons": reasons,
    }


def video_body_gate(states, config=None):
    """视频级膝盖以上覆盖门。states 是逐帧 body_state 列表。"""
    settings = _settings(config)
    evaluated = len(states)
    body_frames = sum(1 for state in states if state.get("full_above_knee") is True)
    rate = float(body_frames / evaluated) if evaluated else 0.
    reasons = []
    if body_frames < settings["min_kneeup_frames"]:
        reasons.append("kneeup_frames_below_minimum")
    if rate < settings["min_kneeup_rate"]:
        reasons.append("kneeup_rate_below_minimum")
    return {
        "evaluated": evaluated,
        "body_frames": body_frames,
        "body_rate": rate,
        "min_frames": int(settings["min_kneeup_frames"]),
        "min_rate": settings["min_kneeup_rate"],
        "passed": not reasons,
        "reasons": reasons,
    }


def _pose_points(frame, threshold):
    candidate = frame.get("candidate") or []
    confidence = frame.get("effective_confidence")
    if confidence is None:
        confidence = frame.get("confidence") or []
    return candidate, confidence, threshold


def body_distance(a, b, threshold=.3):
    """COCO-18 归一化身体距离；不足 8 个共视点或鼻/颈/髋不可信时返回 None。"""
    def normal(frame):
        points, confidence, _ = _pose_points(frame, threshold)
        if len(points) < 18 or len(confidence) < 18:
            return None
        if any(confidence[index] < threshold for index in (1, 8, 11)):
            return None
        pelvis = [(points[8][j] + points[11][j]) / 2. for j in (0, 1)]
        scale = math.dist(points[1], pelvis)
        if not math.isfinite(scale) or scale <= 1e-8:
            return None
        return [[(points[i][j] - pelvis[j]) / scale for j in (0, 1)] for i in range(18)]

    x, y = normal(a), normal(b)
    if x is None or y is None:
        return None
    confidence_a = a.get("effective_confidence") or a.get("confidence") or []
    confidence_b = b.get("effective_confidence") or b.get("confidence") or []
    common = [i for i in range(18) if confidence_a[i] >= threshold and confidence_b[i] >= threshold]
    if len(common) < 8:
        return None
    return math.sqrt(sum(math.dist(x[i], y[i]) ** 2 for i in common) / len(common))
