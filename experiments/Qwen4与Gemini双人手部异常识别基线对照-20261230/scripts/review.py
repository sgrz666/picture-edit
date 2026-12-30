"""Generate a local, network-free review page. Reference images never enter an inference job here."""

import argparse
import json
from pathlib import Path

from freeze import CIDS, GROUPS, OLD, REVIEW_SHA, ROOT, SLOTS, checked, require, sha
from metrics import rows_from


def images():
    new = ROOT / "report/最新组"
    m = json.loads(checked(new / "manifest.json", GROUPS[0][0]))
    wanted = {
        "source.png": "references/source.png",
        "pose.png": "references/target_pose.png",
    }
    wanted.update({c + ".png": f"candidates/{c}/full.png" for c in CIDS})
    for file, upstream in wanted.items():
        checked(new / file, m["file_sha256"][upstream])
    checked(
        new / "gt.jpg",
        "b49d2a8cff4b520de8668d8a6f7535756d939aff1eaeea13b43688e3a5184fcd",
    )
    for c in CIDS:
        yield dict(
            id="最新组/" + c,
            images=[
                "最新组/" + p for p in ["source.png", "gt.jpg", "pose.png", c + ".png"]
            ],
            boxes=[],
            note="pair_379_680ce28c · 无独立盲标。比较诊断，不能据此计算准确率。",
        )


def historical(ref):
    prefix = "../../" + OLD.name + "/report/"
    archive = (
        OLD.parent
        / "HandCraft双人生成图与单手裁图畸形检测对照-20261226"
        / "data/input_manifest.json"
    )
    raw = archive.read_bytes().replace(b"\r\n", b"\n")
    require(
        sha(raw) == "55f4d82b62354c1e908e32cb8b46a6ccd1af2696d28155108c4e2ec89189cb7a",
        "asset manifest",
    )
    refs = {t["task_id"]: t["review_only_assets"] for t in json.loads(raw)["tasks"]}
    for key, r in sorted(ref.items()):
        if key.endswith("/C01"):
            for field, asset in refs[key.split("/")[0]].items():
                name = r["refs"][field]
                if "path" in asset:
                    checked(OLD / "report" / name, asset["sha256"])
                else:
                    require(name is None, "unexpected reference")
        paths = [
            r["refs"][k] for k in ("source_a", "target_gt_b", "target_skeleton")
        ] + [r["pic"]]
        require(all((OLD / "report" / p).is_file() for p in paths if p), key)
        require(sha((OLD / "report" / r["pic"]).read_bytes()) == r["sha"], key)
        yield dict(
            id=key,
            images=[prefix + p if p else None for p in paths],
            boxes=[h["box"] for h in r["hands"]],
            wh=r["wh"],
            note=(
                "V2 严重畸形与 V3 指缝盲标，历史 Gemini 同图可比。"
                if "v2" in r["hands"][0]
                else "仅有 V3 指缝盲标。仅运行 Qwen 单手专项，无同图 Gemini 记录。"
            ),
        )


def generate(src, controls, high, dest):
    run = json.loads(src.read_bytes())
    ref = json.loads(checked(OLD / "data/review.json", REVIEW_SHA))
    rows = list(rows_from(run, ref))
    board = list(images()) + list(historical(ref))
    require(len(board) == 88 and len(rows) == 320, "coverage")
    details = {}
    for model, jobs in run.items():
        details[model] = {
            key: {k: r[k] for k in ("groups", "single", "other", "valid", "errors")}
            for key, r in jobs.items()
        }
    extra = json.loads(controls.read_bytes())
    extra["high"] = json.loads(high.read_bytes())
    require(len(extra["high"]) == 16, "incomplete high")
    require(len(extra["whole"]) == 88 and len(extra["roi"]) == 320, "missing control")
    info = json.dumps(
        dict(photos=board, slots=SLOTS, rows=rows, details=details, extra=extra),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    template = Path(__file__).with_name("review.html").read_text(encoding="utf8")
    with dest.open("x", encoding="utf8") as f:
        f.write(template.replace("/*DATA*/", info.replace("<", r"\u003c")))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("controls", type=Path)
    p.add_argument("high", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    generate(a.source, a.controls, a.high, a.dest)
