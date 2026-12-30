"""Exploratory full-frame check on all generated PNGs. No pose, ROI or prompt history."""

from argparse import ArgumentParser, Namespace
import json

from freeze import ROOT, CIDS, input_rows, save, sha, checked
import run

PROMPT = """这是一张双人人物生成结果，场景中应当只有两个主体。独立核查整图人体结构。
按人物追踪头、肩、肘、腕、手与髋、膝、脚。从每个可见手掌或脚反向检查连接，留意前后重叠、画面边缘及残留肢体。
说明能看到几位主体以及四肢归属的具体视觉证据。确认多余人物或头部、额外或断开的手臂、手、腿脚、严重融合或归属错乱才报警。
局部指缝和五官瑕疵不算整图严重异常。正常遮挡、裁边、镜中倒影、背景路人或道具不能直接作为多余肢体的证据。
输出 JSON，evidence 用简短中文指出具体位置或说明正常依据，type 填最主要的一项，证据不足填 uncertain。"""
TYPES = [
    "none",
    "extra_person_or_head",
    "extra_or_detached_arm_or_hand",
    "extra_or_detached_leg_or_foot",
    "severe_fusion_or_ownership",
    "uncertain",
]
SCHEMA = {
    "type": "object",
    "properties": {
        "evidence": {"type": "string"},
        "type": {"type": "string", "enum": TYPES},
    },
    "required": ["evidence", "type"],
    "additionalProperties": False,
}


def jobs():
    paths = {}
    first = json.loads(checked(ROOT / "data/group.json", run.JOBS["group"]))[0]
    for cid in CIDS:
        _, p, h = next(
            t for t in first["images"] if t[0] == f"candidates/{cid}/full.png"
        )
        paths["recent_" + cid] = (p, h)
    for k, r in sorted(input_rows().items()):
        paths[k.replace("/", "_")] = (r["path"], r["png_sha256"])
    return [
        dict(
            key="whole_" + k,
            images=[["full", p, h]],
            prompt=PROMPT,
            schema=SCHEMA,
            limit=512,
        )
        for k, (p, h) in paths.items()
    ]


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--gpu", type=int, default=2)
    args = parser.parse_args()
    f = ROOT / "data/whole.json"
    all_jobs = jobs()
    if not f.exists():
        save(f, all_jobs)
    if json.loads(f.read_bytes()) != all_jobs:
        raise ValueError("whole inputs differ")
    run.JOBS["whole"] = sha(f.read_bytes())
    run.run(
        Namespace(
            name=args.name,
            modes=["whole"],
            gpu=args.gpu,
            port=18430 + args.gpu,
            parallel=6,
            ctx=8192,
            start=0,
            end=None,
            min_image_tokens=None,
        )
    )
