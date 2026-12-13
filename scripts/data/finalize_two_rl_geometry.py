#!/usr/bin/env python3
"""Merge geometry indices, sync pose outputs, render missing dual-adapter geometry,
and build xiaohognshu(two-rl) geometry pair index + per-source coverage summary.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path

EXP = Path("/data/shangguanrz/pic-edit-experiments/姿态估计/xiaohongshu_two_pose_opt_20261123")
TWO_GEO = Path("/data/shangguanrz/datasets/xiaohongshu(two)/frames/geometry")
TWO_RL = Path("/data/shangguanrz/datasets/xiaohognshu(two-rl)")
PY_SDPOSE = Path("/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python")


def sync_dir(src: Path, dst: Path) -> int:
    dst.mkdir(parents=True, exist_ok=True)
    if not src.is_dir():
        return 0
    copied = 0
    for p in src.iterdir():
        if not p.is_file():
            continue
        target = dst / p.name
        if not target.exists():
            shutil.copy2(p, target)
            copied += 1
    return copied


def build_unified_index() -> Path:
    idx_files = [
        EXP / "image_index_full_20261127.json",
        EXP / "image_index_pic_v6.json",
        EXP / "image_index_author4_to_8.json",
    ]
    merged: dict[str, dict] = {}
    for f in idx_files:
        if not f.is_file():
            raise FileNotFoundError(f"Missing index file: {f}")
        d = json.loads(f.read_text(encoding="utf-8"))
        for rec in d["images"]:
            iid = rec["image_id"]
            if iid in merged:
                if merged[iid]["sha256"] != rec["sha256"]:
                    raise RuntimeError(f"SHA256 mismatch in unified index for {iid}")
                merged[iid]["pair_ids"] = sorted(set(merged[iid]["pair_ids"]) | set(rec["pair_ids"]))
            else:
                merged[iid] = dict(rec)

    items = sorted(merged.values(), key=lambda x: (x["subset"], x["image_id"]))
    by_subset = dict(Counter(x["subset"] for x in items))
    out = TWO_GEO / "image_index.json"
    out.write_text(
        json.dumps(
            {
                "dataset_root": str(TWO_RL),
                "source": "unified_two_and_two_rl",
                "total_unique_images": len(items),
                "counts_by_subset": dict(sorted(by_subset.items())),
                "images": items,
            },
            indent=1,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Unified image_index.json written: {len(items)} images -> {out}")
    return out


def build_two_rl_pairs_index() -> dict:
    frames = {
        json.loads(l)["frame_id"]: json.loads(l)
        for l in (TWO_RL / "frames/frames.jsonl").open(encoding="utf-8")
    }
    pairs = [json.loads(l) for l in (TWO_RL / "pairs/pairs.jsonl").open(encoding="utf-8")]

    valid_fids: set[str] = set()
    for p in (TWO_GEO / "records").glob("*.json"):
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
            if r.get("fg_pixels", 0) > 0 and (TWO_GEO / "smplx/sdpose_opt_pen" / f"{p.stem}.pt").is_file():
                valid_fids.add(p.stem)
        except Exception:
            continue

    def frame_assets(fid: str) -> dict:
        fr = frames[fid]
        h_px, w_px = fr["original_hw"]
        return {
            "frame_id": fid,
            "rgb": fr["rgb_path"],
            "width": w_px,
            "height": h_px,
            "smplx": str(TWO_GEO / "smplx/sdpose_opt_pen" / f"{fid}.pt"),
            "part_combined": str(TWO_GEO / "part/sdpose_opt_pen/combined" / f"{fid}_part.png"),
            "part_p0": str(TWO_GEO / "part/sdpose_opt_pen/p0" / f"{fid}_part.png"),
            "part_p1": str(TWO_GEO / "part/sdpose_opt_pen/p1" / f"{fid}_part.png"),
            "owner": str(TWO_GEO / "part/sdpose_opt_pen/owner" / f"{fid}_owner.png"),
            "depth_combined": str(TWO_GEO / "depth/sdpose_opt_pen/combined" / f"{fid}_depth.png"),
            "depth_p0": str(TWO_GEO / "depth/sdpose_opt_pen/p0" / f"{fid}_depth.png"),
            "depth_p1": str(TWO_GEO / "depth/sdpose_opt_pen/p1" / f"{fid}_depth.png"),
            "normal_combined": str(TWO_GEO / "normal/sdpose_opt_pen/combined" / f"{fid}_normal.png"),
            "normal_p0": str(TWO_GEO / "normal/sdpose_opt_pen/p0" / f"{fid}_normal.png"),
            "normal_p1": str(TWO_GEO / "normal/sdpose_opt_pen/p1" / f"{fid}_normal.png"),
            "skeleton_combined": str(TWO_GEO / "skeleton/sdpose_2d/combined" / f"{fid}_skeleton.png"),
            "skeleton_p0": str(TWO_GEO / "skeleton/sdpose_2d/p0" / f"{fid}_skeleton.png"),
            "skeleton_p1": str(TWO_GEO / "skeleton/sdpose_2d/p1" / f"{fid}_skeleton.png"),
            "keypoints_json": str(TWO_GEO / "skeleton/sdpose_2d_kp" / f"{fid}_keypoints.json"),
        }

    total_by_tag: Counter[str] = Counter()
    complete_by_tag: Counter[str] = Counter()
    out_rows = []
    for p in pairs:
        tag = p.get("source_tag", "unknown")
        total_by_tag[tag] += 1
        fa, fb = p["source_frame_id"], p["target_frame_id"]
        if fa in valid_fids and fb in valid_fids:
            complete_by_tag[tag] += 1
            out_rows.append(
                {
                    "pair_id": p["pair_id"],
                    "source_tag": tag,
                    "source": frame_assets(fa),
                    "target": frame_assets(fb),
                }
            )

    out_a = TWO_RL / "pairs/pairs_index_geometry.jsonl"
    out_b = TWO_GEO / "pairs_index_two_rl.jsonl"
    for out_p in (out_a, out_b):
        with out_p.open("w", encoding="utf-8") as f:
            for r in out_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    frames_by_tag: Counter[str] = Counter()
    frames_geo_by_tag: Counter[str] = Counter()
    for fid, fr in frames.items():
        t = fr.get("source_tag", "unknown")
        frames_by_tag[t] += 1
        if fid in valid_fids:
            frames_geo_by_tag[t] += 1

    summary = {
        "dataset": "xiaohognshu(two-rl)",
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total_unique_frames": len(frames),
        "frames_with_geometry": sum(frames_geo_by_tag.values()),
        "total_pairs": len(pairs),
        "pairs_with_complete_geometry": len(out_rows),
        "frames_by_source_tag": {
            t: {"total": frames_by_tag[t], "with_geometry": frames_geo_by_tag[t]}
            for t in sorted(frames_by_tag)
        },
        "pairs_by_source_tag": {
            t: {"total": total_by_tag[t], "complete_geometry": complete_by_tag[t]}
            for t in sorted(total_by_tag)
        },
    }
    (TWO_GEO / "geometry_summary_two_rl.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-render", action="store_true")
    ap.add_argument("--gpu", default="0")
    args = ap.parse_args()

    for geo_sub in ("pic_v6_geo", "author4_to_8_geo"):
        base = EXP / geo_sub
        if not base.is_dir():
            print(f"Warning: {base} does not exist, skipping sync")
            continue
        for sub in ("sdpose", "sdpose_opt_pen", "step4_ours"):
            n = sync_dir(base / sub, TWO_GEO / sub)
            print(f"Synced {geo_sub}/{sub} -> TWO_GEO/{sub}: +{n} files")

    build_unified_index()

    if not args.skip_render:
        import os
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = args.gpu
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["CUDA_HOME"] = "/home/shangguanrz/nihaochen/envs/qwen21"
        env["PATH"] = f"{env['CUDA_HOME']}/bin:" + env.get("PATH", "")
        env["TORCH_HOME"] = "/data/shangguanrz/nihaochen/pose_1120/pose_estimation_explore/torch_home"
        env["PYTHONPATH"] = "/data/shangguanrz/models/SDpose/SDPose-OOD:/home/shangguanrz/project/pic-edit:" + env.get("PYTHONPATH", "")
        cmd = [
            str(PY_SDPOSE),
            "-u",
            str(EXP / "scripts/07_render_dual_adapter_geometry.py"),
            "--geo-root",
            str(TWO_GEO),
            "--method",
            "sdpose_opt_pen",
            "--overlay-stride",
            "50",
        ]
        print("Running render:", " ".join(cmd))
        subprocess.run(cmd, env=env, check=True)

    build_two_rl_pairs_index()


if __name__ == "__main__":
    main()
