#!/usr/bin/env python3
"""Audit Stage 3 independent holdout generation pool with strict deduplication against V3 10 tasks.

Deduplicates by:
1) exact full image SHA256
2) condition_name / group_id
3) source video / note prefix (e.g. authorX_pair_YYY / authorX_video_rl_vpair_YYYY)

Reports available counts vs task-spec production reference targets (30 fused hands, 30 bad faces,
30 extra face/limb, 100 normal controls each), and prepares an anonymous independent holdout slice
from unseen groups for Stage 3 generalization & 8-choose-1 verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from PIL import Image

V3_ROOT = Path("/data/shangguanrz/pic-edit-experiments/RL/双人纯视觉质量评分与指缝奖励V3离线实验-20261224")
EXP_ROOT = Path("/data/shangguanrz/pic-edit-experiments/RL/双人手脸畸形检测与身份保持离线对照-20261225")
HARD_POOL_INV = V3_ROOT / "data/hard_pool_inventory.json"

JPEG_PARAMS = {
    "format": "JPEG",
    "quality": 95,
    "subsampling": 0,
    "optimize": False,
    "progressive": False,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_pair_key(name: str) -> str:
    # Normalize group/condition id to underlying pair stem (strip trailing 8-hex hash if any)
    m = re.match(r"^(.+)_[0-9a-f]{8}$", name)
    return m.group(1) if m else name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-holdout-groups", type=int, default=4, help="Number of unseen groups (x8 candidates) for Stage 3")
    args = parser.parse_args()

    amap = json.loads((V3_ROOT / "private/task_anonymization_map.json").read_text(encoding="utf-8"))
    v3_ver = json.loads((EXP_ROOT / "data/dataset_verification_report.json").read_text(encoding="utf-8"))
    priv_map = json.loads((EXP_ROOT / "private/anon_mapping.json").read_text(encoding="utf-8"))

    used_full_shas = {v["full_sha256"] for v in priv_map["by_anon_id"].values()}
    used_group_ids = set()
    used_pair_keys = set()
    for tid, info in amap.get("by_anon_id", {}).items():
        gid = info.get("group_id") or info.get("condition_name") or ""
        if gid:
            used_group_ids.add(gid)
            used_pair_keys.add(extract_pair_key(gid))
        orig_tid = info.get("orig_task_id") or ""
        if orig_tid:
            used_pair_keys.add(orig_tid)

    inv = json.loads(HARD_POOL_INV.read_text(encoding="utf-8"))
    unseen_groups: list[dict[str, Any]] = []
    seen_pair_keys_holdout: set[str] = set()
    excluded_overlap: list[str] = []

    for grp in inv.get("groups", []):
        cname = grp.get("condition_name", "")
        pkey = extract_pair_key(cname)
        gdir = Path(grp["abs_path"])
        if cname in used_group_ids or pkey in used_pair_keys:
            excluded_overlap.append(cname)
            continue
        if pkey in seen_pair_keys_holdout:
            continue
        if not gdir.is_dir():
            continue
        # Verify 8 candidate images exist and have zero SHA overlap with V3 80 images
        cands = []
        sha_overlap = False
        for idx in range(8):
            for fname in ("image.canvas.png", "full.png", "02_candidate_full.png"):
                cand_p = gdir / f"{idx:04d}" / fname
                if cand_p.is_file():
                    s = sha256_file(cand_p)
                    if s in used_full_shas:
                        sha_overlap = True
                    with Image.open(cand_p) as im:
                        w, h = im.size
                    cands.append({"cand_idx": idx, "cid": f"C{idx+1:02d}", "path": str(cand_p), "sha256": s, "wh": [w, h]})
                    break
        if sha_overlap or len(cands) != 8:
            excluded_overlap.append(f"{cname}(sha_overlap={sha_overlap},n={len(cands)})")
            continue

        seen_pair_keys_holdout.add(pkey)
        err_cnt = grp.get("historical_error_counts", {})
        # Score informativeness (rich in face defects, fused fingers, pose count anomalies)
        richness = (
            3 * err_cnt.get("fused_fingers", 0)
            + 3 * err_cnt.get("eye_deformation", 0)
            + 3 * err_cnt.get("mouth_teeth", 0)
            + 2 * err_cnt.get("face_structure", 0)
            + 2 * len(grp.get("pose_det_not_two_candidates", []))
            + err_cnt.get("missing_finger", 0)
            + err_cnt.get("extra_finger", 0)
            + err_cnt.get("hand_blob", 0)
        )
        unseen_groups.append(
            {
                "condition_name": cname,
                "pair_key": pkey,
                "rel_path": grp["rel_path"],
                "abs_path": str(gdir),
                "hw": grp.get("hw"),
                "pose_det_not_two_candidates": grp.get("pose_det_not_two_candidates", []),
                "historical_error_counts": err_cnt,
                "richness_score": richness,
                "has_credit_json": (gdir / "credit.json").is_file(),
                "candidates": cands,
            }
        )

    # Aggregate historical counts across ALL unseen deduplicated groups to audit vs 30/30/30/100 spec
    agg_errors: dict[str, int] = {}
    total_pose_not2 = 0
    for g in unseen_groups:
        total_pose_not2 += len(g["pose_det_not_two_candidates"])
        for k, v in g["historical_error_counts"].items():
            agg_errors[k] = agg_errors.get(k, 0) + int(v)

    unseen_groups.sort(key=lambda g: (-g["richness_score"], g["condition_name"]))
    selected = unseen_groups[: args.max_holdout_groups]

    # Prepare anonymous Stage 3 manifest + JPEG copies for selected unseen holdout groups
    out_jpg = EXP_ROOT / "cache_jpg_stage3"
    out_png = EXP_ROOT / "cache_png_stage3"
    out_jpg.mkdir(parents=True, exist_ok=True)
    out_png.mkdir(parents=True, exist_ok=True)

    anon_items = []
    private_map_s3 = {}
    seq = 0
    for g_idx, g in enumerate(selected, 1):
        htid = f"Holdout_{g_idx:02d}"
        for c in g["candidates"]:
            seq += 1
            aid = f"H3_{seq:04d}"
            png_link = out_png / f"{aid}.png"
            if not png_link.exists():
                os.symlink(c["path"], png_link)
            jpg_p = out_jpg / f"{aid}.jpg"
            if not jpg_p.exists():
                with Image.open(c["path"]) as im:
                    im.convert("RGB").save(jpg_p, **JPEG_PARAMS)
            jsha = sha256_file(jpg_p)
            anon_items.append(
                {
                    "anon_id": aid,
                    "stage": "stage3_holdout",
                    "png_path": str(png_link),
                    "jpg_path": str(jpg_p),
                    "png_sha256": c["sha256"],
                    "jpg_sha256": jsha,
                    "width": c["wh"][0],
                    "height": c["wh"][1],
                }
            )
            private_map_s3[aid] = {
                "anon_id": aid,
                "holdout_task_id": htid,
                "condition_name": g["condition_name"],
                "pair_key": g["pair_key"],
                "candidate_id": c["cid"],
                "cand_idx": c["cand_idx"],
                "orig_path": c["path"],
                "full_sha256": c["sha256"],
                "jpg_sha256": jsha,
                "wh": c["wh"],
                "pose_det_not_two": c["cand_idx"] in g["pose_det_not_two_candidates"],
                "group_abs_path": g["abs_path"],
            }

    s3_manifest = {
        "schema": "dual_v3_stage3_holdout_anon_manifest_v1",
        "scope": "stage3_holdout_full",
        "count": len(anon_items),
        "items": anon_items,
    }
    (EXP_ROOT / "data/anon_inputs_stage3_holdout_full.json").write_text(
        json.dumps(s3_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (EXP_ROOT / "private/stage3_holdout_mapping.json").write_text(
        json.dumps({"schema": "stage3_holdout_private_map_v1", "by_anon_id": private_map_s3}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    audit = {
        "schema": "dual_v3_stage3_holdout_pool_audit_v1",
        "pool_root": inv.get("pool_root"),
        "total_pool_groups": len(inv.get("groups", [])),
        "excluded_overlap_or_incomplete": excluded_overlap,
        "deduplicated_unseen_groups": len(unseen_groups),
        "deduplicated_unseen_candidates": len(unseen_groups) * 8,
        "aggregated_historical_error_counts_unseen_pool": agg_errors,
        "total_pose_det_not_two_candidates_unseen_pool": total_pose_not2,
        "production_gate_target_check": {
            "target_fused_hands": 30,
            "pool_historical_fused_fingers": agg_errors.get("fused_fingers", 0),
            "target_bad_faces": 30,
            "pool_historical_face_defects_sum": agg_errors.get("eye_deformation", 0)
            + agg_errors.get("mouth_teeth", 0)
            + agg_errors.get("face_structure", 0),
            "target_extra_face_or_limb": 30,
            "pool_pose_det_not_two": total_pose_not2,
            "meets_production_gate_sample_size": (
                agg_errors.get("fused_fingers", 0) >= 30
                and (agg_errors.get("eye_deformation", 0) + agg_errors.get("mouth_teeth", 0) + agg_errors.get("face_structure", 0)) >= 30
                and total_pose_not2 >= 30
            ),
        },
        "selected_holdout_groups": [
            {
                "holdout_task_id": f"Holdout_{i:02d}",
                "condition_name": g["condition_name"],
                "pair_key": g["pair_key"],
                "hw": g["hw"],
                "richness_score": g["richness_score"],
                "pose_det_not_two_candidates": g["pose_det_not_two_candidates"],
                "historical_error_counts": g["historical_error_counts"],
                "has_credit_json": g["has_credit_json"],
            }
            for i, g in enumerate(selected, 1)
        ],
    }
    (EXP_ROOT / "data/stage3_holdout_pool_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
