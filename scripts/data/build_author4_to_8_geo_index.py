#!/usr/bin/env python3
"""Build deduplicated image index for author4..8 frames merged into xiaohognshu(two-rl)."""
from __future__ import annotations

import json
from pathlib import Path

D = Path("/data/shangguanrz/datasets/xiaohognshu(two-rl)")
EXP = Path("/data/shangguanrz/pic-edit-experiments/姿态估计/xiaohongshu_two_pose_opt_20261123")
NEW_PREFIXES = ("author4", "author5", "author6", "author7", "author8")


def main() -> None:
    pairs = [json.loads(l) for l in (D / "pairs/pairs.jsonl").open(encoding="utf-8")]
    frames = [json.loads(l) for l in (D / "frames/frames.jsonl").open(encoding="utf-8")]
    frame_by_id = {r["frame_id"]: r for r in frames}

    recs: dict[str, dict] = {}
    counts_by_subset: dict[str, int] = {}

    for j in pairs:
        tag = j.get("source_tag", "")
        if not tag.startswith(NEW_PREFIXES):
            continue
        pid = j["pair_id"]
        for fid, pkey in ((j["source_frame_id"], "source_rgb_path"), (j["target_frame_id"], "target_rgb_path")):
            fp = Path(j[pkey])
            if not fp.is_file():
                raise FileNotFoundError(f"Missing image for {pid}: {fp}")
            if fid in recs:
                if pid not in recs[fid]["pair_ids"]:
                    recs[fid]["pair_ids"].append(pid)
                continue
            fr = frame_by_id[fid]
            h_px, w_px = fr["original_hw"]
            subset = tag
            recs[fid] = {
                "image_id": fid,
                "subset": subset,
                "filename": fp.name,
                "src_path": str(fp),
                "sha256": fr["rgb_sha256"],
                "width": w_px,
                "height": h_px,
                "pair_ids": [pid],
            }
            counts_by_subset[subset] = counts_by_subset.get(subset, 0) + 1

    items = sorted(recs.values(), key=lambda x: (x["subset"], x["image_id"]))
    out = EXP / "image_index_author4_to_8.json"
    out.write_text(
        json.dumps(
            {
                "dataset_root": str(D),
                "source": "author4_to_8",
                "total_unique_images": len(items),
                "counts_by_subset": dict(sorted(counts_by_subset.items())),
                "images": items,
            },
            indent=1,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print("wrote", out, "images:", len(items), "by_subset:", dict(sorted(counts_by_subset.items())))


if __name__ == "__main__":
    main()
