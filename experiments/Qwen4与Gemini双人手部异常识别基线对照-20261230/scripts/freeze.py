"""Build a blind job manifest from the 2026-12-30 server snapshot. No network or model."""

import ast
import hashlib
import importlib.util
import io
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RL = ROOT.parent
V2 = RL / "双人RL奖励机制V2六组离线评分实验-20261222"
OLD = RL / "双人手部形态与画质分项评测-20261227"
NEW = RL / "双人空间奖励重新校准与D组单次更新对照-20261229T1432Z"
WS = NEW / "校准采集1/rollout_scoring/group_0001_pair_379_680ce28c/judge_workspace"
SLOTS = ("p1:left_hand", "p1:right_hand", "p2:left_hand", "p2:right_hand")
CIDS = [f"C{i:02}" for i in range(1, 9)]
TASKS = [
    "T1_double_v_1345",
    "T2_open_palm_bouquet_164",
    "T3_crossed_arms_occl_180",
    "T4_grip_shoulder_wrap_089",
    "T5_point_fist_palm_325",
]
TM = [
    "facd4afa4a0483d27bcd97cbc8e484838eb2fda1f3a7be4984ae349bdf66f809",
    "d73fa8d0b505adafdcc871a8a68b51fd84d189de3d0e8a7ca81b53ff200cc96e",
    "b853924ae44e24e0d4548f84e486fb8fa2b80d88c23e4863557b9dcfdd70ea7a",
    "87f9a5df3cc545512264a4bd6d9fa4ead464f2e351ffed0400ca8f3c47cd3501",
    "883110ee1c1563e63e6f62296810ed3ec47492398dbb7f0dae4e999460d09902",
]
GROUPS = [
    (
        "6b15217ae4229c550c5fe4c995f1442a675bb4fae03dcbf77b5c3714e898b65e",
        "ecd378d4ae19a190d55bea42d52582a590509566dcd965d88a185f82c9a9d171",
    ),
    (
        "fe6542e480b0d0a69d790d301f24ce84164a01c4470dc39d26d1ac796bb83e23",
        "6add96bba826fd38afff34cd29fa89763c0499b104fe414fa46df30786c9ff10",
    ),
    (
        "a6d7cbb899934623abf6856a1c48d804a2a25e38fa96bebb6994c28a291ecec2",
        "ac1106ef48526aa2557289a4860ad19f96aeac0422fd7ea76a0b7cc80f2a4eff",
    ),
    (
        "243d2bfdd7714c52b61a4c157b98f875cfb9d8d095b048b5ff71ecac18796648",
        "245c9f363339ff0edc44e5081843331d5572b847e8d5041c34c4a533e33c67c1",
    ),
    (
        "9aec576734533d2cdf27d188e6c15b73e93cee6b647701b1a1030c13be32f42d",
        "5bc89f6687ec4e40c1e30f6cfeed7b7a30bf9ab8770e0081b704a2bdd01d497c",
    ),
    (
        "5f7acc77e88f413a292fd705f60c9baa55d004bdfb619f8dec4b3bca2cc2d677",
        "1951eb273513c4a41d9aef14224b5a6216fc5fcdfd956ebfbe7ac11d63568375",
    ),
]
REVIEW_SHA = "0bb566b886339cd4545d3ac445418c77a6cd6a108a79095c1fb7cc2f81f81d87"
LABELS = (
    "natural_separated",
    "normal_closed_fingers",
    "narrow_adhesion",
    "fused_fingers",
    "unassessable_occluded",
)
ROI_PROMPT = """独立检查这张生成图的单手原像素裁片。只判断中心手的指缝。不要把自然并拢、弯指、物体或另一只手的遮挡当作粘连。
先用一句中文描述能看清的指缝、轮廓和连接依据，随后给出唯一分类。natural_separated 自然分开，normal_closed_fingers 正常并指且边界合理，narrow_adhesion 异常细缝或局部粘连，fused_fingers 明显融合，unassessable_occluded 遮挡或证据不足。只输出 JSON。"""
ROI_SCHEMA = {
    "type": "object",
    "properties": {
        "evidence": {"type": "string"},
        "label": {"type": "string", "enum": list(LABELS)},
    },
    "required": ["evidence", "label"],
    "additionalProperties": False,
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, digest):
    b = Path(path).read_bytes()
    require(sha(b) == digest, f"SHA drift: {path}")
    return b


def save(path, value):
    with path.open("x", encoding="utf8", newline="\n") as f:
        print(
            json.dumps(
                value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ),
            file=f,
        )


def protocol():
    p = V2 / "scripts/v2_protocol.py"
    checked(p, "d749e9fc68940f038231cb0608fca4d28f60ed3db36dabd7b24d89b914a8967c")
    spec = importlib.util.spec_from_file_location("v2_protocol", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def input_rows():
    rows = {}
    for batch, digest in [
        ("pilot", "418e218dfc2acb86b50d8037bc34f3456ec7f474dd378cd9bd242db83e64ae1f"),
        ("rest", "ea17e411f81936a1cd535e2633fb484ee072d0685ed2564048b7918753d307d6"),
    ]:
        for r in json.loads(checked(OLD / f"data/{batch}.json", digest)):
            key = r["id"]
            require(
                key not in rows and [h["region_id"] for h in r["hands"]] == list(SLOTS),
                key,
            )
            full = Image.open(io.BytesIO(checked(r["path"], r["png_sha256"]))).convert(
                "RGB"
            )
            require(list(full.size) == r["wh"], key)
            for h in r["hands"]:
                crop = Image.open(
                    io.BytesIO(checked(h["path"], h["png_sha256"]))
                ).convert("RGB")
                require(
                    sha(crop.tobytes()) == h["rgb_sha256"]
                    and crop.tobytes() == full.crop(h["crop_xyxy"]).tobytes(),
                    key,
                )
            rows[key] = r
    require(
        set(rows) == {f"Task_{n:03}/{c}" for n in range(1, 11) for c in CIDS},
        "missing candidates",
    )
    return rows


def group_job(n, ws, rows):
    m = json.loads(checked(ws / "manifest.json", GROUPS[n][0]))
    require(
        m["protocol_version"] == "group-face-hand-v1" and m["read_order"] == CIDS, ws
    )
    names = [
        "references/source.png",
        "references/target_pose.png",
        "face_roi_board.png",
        "hand_roi_board.png",
    ]
    names += [f"candidates/{c}/{k}.png" for c in CIDS for k in ["full", "detail"]]
    require(sorted(names) == sorted(m["required_files"]), ws)
    digests = m["file_sha256"]
    images = []
    for name in names:
        checked(ws / name, digests[name])
        images.append([name, str(ws / name), digests[name]])
    if n:
        for c in CIDS:
            require(
                rows[f"Task_{n:03}/{c}"]["png_sha256"]
                == digests[f"candidates/{c}/full.png"],
                c,
            )
    prompt = checked(ws / "judge_prompt.md", digests["judge_prompt.md"]).decode()
    before = "必须用 read_file 逐图打开全部 20 张图片，每次使用清单中的一个完整路径。禁止重复读取。"
    require(prompt.count(before) == 1, "unexpected instructions")
    prompt = prompt.replace(
        before, "以下20张图片已逐一内联并标注原路径，按指定顺序各看一次，不调用工具。"
    )
    schema = json.loads(checked(ws / "schema.json", digests["schema.json"]))
    return dict(
        key=f"group_{n}",
        task=m["group_id"],
        images=images,
        prompt=prompt,
        schema=schema,
        workspace=str(ws),
        limit=32768,
    )


def single_jobs(n, tm, rows, proto, desc):
    for cid in CIDS:
        key = f"Task_{n:03}/{cid}"
        ref = rows[key]
        cand = tm["candidates"][cid]
        require(cand["full_sha256"] == ref["png_sha256"], key)
        inputs = cand["c_input_files"]
        require(
            len(inputs) == 13
            and [k[:2] for k, _ in inputs] == [f"{j:02}" for j in range(1, 14)],
            key,
        )
        hashes = [tm["source_sha256"], tm["target_pose_sha256"], cand["full_sha256"]]
        hashes.extend(cand["rois"][k]["png_sha256"] for k, _ in inputs[3:])
        require(hashes[7:11] == [h["png_sha256"] for h in ref["hands"]], key)
        images = []
        for (label, path), digest in zip(inputs, hashes, strict=True):
            checked(path, digest)
            images.append([label, path, digest])
        schema = proto.build_stage1_schema(task_id=tm["task_id"], candidate_id=cid)
        prompt = proto.build_stage1_prompt(
            task_id=tm["task_id"],
            candidate_id=cid,
            original_prompt=tm["original_prompt"],
            person_mapping=tm["person_mapping"],
            arm_layout="C_separate",
            image_descriptions=[(Path(p).name, desc[k]) for k, p in inputs],
        )
        yield dict(
            key=f"single_{n}_{cid}",
            task=tm["task_id"],
            candidate=cid,
            images=images,
            prompt=prompt,
            schema=schema,
            limit=6144,
        )


def main():
    rows = input_rows()
    proto = protocol()
    runner = checked(
        V2 / "scripts/run_v2_experiment.py",
        "75576ade0fa5769ef4bf7a18738c4a81e79e734e2d3a6e8d69006ac17c3bab7c",
    )
    desc = next(
        ast.literal_eval(s.value)
        for s in ast.parse(runner).body
        if isinstance(s, ast.Assign)
        and getattr(s.targets[0], "id", None) == "IMAGE_DESC_MAP"
    )
    groups = [group_job(0, WS, rows)]
    singles, rois = [], []
    for n, task in enumerate(TASKS, 1):
        tm = json.loads(
            checked(V2 / "dataset" / task / "task_manifest.json", TM[n - 1])
        )
        require(tm["task_id"] == task, task)
        groups.append(group_job(n, Path(tm["source_workspace"]), rows))
        singles.extend(single_jobs(n, tm, rows, proto, desc))
    for key, r in sorted(rows.items()):
        for idx, h in enumerate(r["hands"]):
            rois.append(
                dict(
                    key="roi_" + key[5:].replace("/", "_") + "_" + str(idx),
                    task=key,
                    slot=h["region_id"],
                    prompt=ROI_PROMPT,
                    schema=ROI_SCHEMA,
                    limit=256,
                    images=[["hand", h["path"], h["png_sha256"]]],
                )
            )
    for name, jobs in [("group", groups), ("single", singles), ("roi", rois)]:
        p = ROOT / "data" / (name + ".json")
        save(p, jobs)
        print(name, len(jobs), sum(len(j["images"]) for j in jobs), sha(p.read_bytes()))


if __name__ == "__main__":
    main()
