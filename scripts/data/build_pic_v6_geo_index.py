#!/usr/bin/env python3
"""Build deduplicated image index for pic-v6 frames merged into xiaohognshu(two-rl).

Reuses 00_build_image_index.py format, reading pairs.jsonl (picv6 rows) from the
two-rl dataset. Output: EXP_ROOT/image_index_pic_v6.json
"""
from __future__ import annotations
import hashlib, json
from pathlib import Path
from PIL import Image

D = Path("/data/shangguanrz/datasets/xiaohognshu(two-rl)")
EXP = Path("/data/shangguanrz/pic-edit-experiments/姿态估计/xiaohongshu_two_pose_opt_20261123")

def main():
    rows = [json.loads(l) for l in open(D / "pairs/pairs.jsonl", encoding="utf-8") if json.loads(l).get("source_tag") == "picv6"]
    recs = {}
    for j in rows:
        pid = j["pair_id"]
        for key in ("source_rgb_path", "target_rgb_path"):
            fp = Path(j[key])
            if not fp.is_file():
                raise FileNotFoundError(fp)
            fid = fp.stem
            sha = hashlib.sha256(fp.read_bytes()).hexdigest()
            if fid in recs:
                if recs[fid]["sha256"] != sha:
                    raise RuntimeError(f"SHA mismatch {fid}")
                if pid not in recs[fid]["pair_ids"]:
                    recs[fid]["pair_ids"].append(pid)
                continue
            with Image.open(fp) as im:
                w, h = im.size
            recs[fid] = {
                "image_id": fid,
                "subset": "pic_v6_" + ("rl" if j["screen"].get("source") == "rl_std" else "sft"),
                "filename": fp.name,
                "src_path": str(fp),
                "sha256": sha,
                "width": w,
                "height": h,
                "pair_ids": [pid],
            }
    items = sorted(recs.values(), key=lambda x: x["image_id"])
    out = EXP / "image_index_pic_v6.json"
    json.dump({
        "dataset_root": str(D),
        "source": "pic-v6",
        "total_unique_images": len(items),
        "counts_by_subset": {s: sum(1 for x in items if x["subset"] == s) for s in ["pic_v6_sft", "pic_v6_rl"]},
        "images": items,
    }, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("wrote", out, "images:", len(items))

if __name__ == "__main__":
    main()
