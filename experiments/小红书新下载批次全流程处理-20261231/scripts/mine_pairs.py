#!/usr/bin/env python3
"""SDPose-standardized single+dual SFT/RL pair miner for newly downloaded XHS batches.

Reads a frozen inventory manifest and verified shard feature caches produced by
``extract_features.py``, performs 16x16 RGB near-duplicate deduplication, applies
single-person (intra-note) and dual-person (intra-note + cross-note) SFT/RL gates,
excludes pairs already present in formal datasets by unordered ``(sha_a, sha_b)``,
and emits tiered manifests, a unified deduplicated review queue, summary, and full
per-image disposition accounting.

Safety guarantees:
- Refuses to overwrite an existing ``--out-dir`` (never runs ``shutil.rmtree``).
- Aborts on any shard count/signature/input_sha/cache SHA mismatch.
- Explicit numeric comparisons (``l1_bg == 0.0`` is valid and never coerced to 999).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import itertools
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from extract_features import (  # noqa: E402
    canonical_signature,
    hist_similarity,
    load_json,
    mask_iou,
    match_two_faces,
    pose_diff,
    read_feature,
    resolve_image_path,
    sha256_file,
    write_json_atomic,
)

MINING_SCHEMA = "xhs_sdpose_pair_mining_v1"
SID_PREFIX = "new20261231"

FORMAL_DATASET_NAMES = (
    "xiaohongshu(single-rl)",
    "xiaohongshu(single-sft)",
    "xiaohongshu(two)",
    "xiaohognshu(two-rl)",
)

SINGLE_SHARED = {
    "face_score_min": 0.65,
    "pfrac_min": 0.06,
    "pfrac_max": 0.58,
    "ar_ratio_max": 1.15,
    "pose_diff_min": 0.22,
    "pose_diff_max": 1.50,
    "mask_pose_min": 0.20,
}

SINGLE_SFT = {
    "bg_sim_min": 0.83,
    "l1_bg_max": 26.0,
    "person_col_sim_min": 0.52,
    "face_sim_min": 0.48,
    "pfrac_ratio_max": 1.75,
    "min_dim": 720,
    "min_lap": 100.0,
}

SINGLE_LEGACY_SFT = {
    "bg_sim_min": 0.82,
    "l1_bg_max": 28.0,
    "person_col_sim_min": 0.50,
    "face_sim_min": 0.48,
    "pfrac_ratio_max": 1.75,
    "min_dim": 720,
    "min_lap": 100.0,
}

SINGLE_RL = {
    "bg_sim_min": 0.55,
    "l1_bg_max": 45.0,
    "person_col_sim_min": 0.50,
    "face_sim_min": 0.42,
    "mask_pose_max": 0.60,
    "center_dist_max": 0.22,
    "pfrac_ratio_max": 1.40,
    "min_dim": 640,
    "min_lap": 80.0,
}

DUAL_SHARED = {
    "pfrac_min": 0.06,
    "pfrac_max": 0.68,
    "ar_ratio_max": 1.18,
    "pfrac_ratio_max": 1.80,
    "pose_mean_min": 0.16,
    "pose_mean_max": 1.60,
    "pose_max_min": 0.22,
    "mask_pose_min": 0.16,
}

DUAL_SFT = {
    "face_min": 0.50,
    "face_mean_min": 0.55,
    "bg_sim_min": 0.83,
    "l1_bg_max": 26.0,
    "person_col_sim_min": 0.52,
    "min_lap": 100.0,
}

DUAL_RL = {
    "face_min": 0.38,
    "face_mean_min": 0.42,
    "bg_sim_min": 0.55,
    "l1_bg_max": 45.0,
    "person_col_sim_min": 0.50,
    "min_lap": 80.0,
}


# ---------------------------------------------------------------------------
# Verification & loading of sharded feature caches and formal datasets
# ---------------------------------------------------------------------------

def read_verified_features(
    plan: dict[str, Any],
    features_dir: Path,
    cache_dir: Path,
) -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
    """Verify all shard outputs and load content-addressed features for every manifest row."""
    if "input_sha" not in plan or not isinstance(plan.get("images"), list):
        raise ValueError("Invalid manifest: missing 'input_sha' or 'images'")

    done0_path = features_dir / "done-0.json"
    if not done0_path.is_file():
        raise FileNotFoundError(f"Missing shard completion file: {done0_path}")
    done0 = load_json(done0_path)
    world = int(done0["world"])
    model_sha = str(done0["model_sha"])
    expected_input_sha = str(plan["input_sha"])
    if world <= 0:
        raise ValueError(f"Invalid shard world={world} in {done0_path}")

    # Reject stray done-<rank>.json files beyond 0..world-1
    found_dones = sorted(p.name for p in features_dir.glob("done-*.json"))
    expected_dones = sorted(f"done-{r}.json" for r in range(world))
    if found_dones != expected_dones:
        raise ValueError(f"Shard completion set mismatch: found={found_dones}, expected={expected_dones}")

    index: dict[str, str] = {}
    shard_provenance: list[dict[str, Any]] = []
    for rank in range(world):
        done_path = features_dir / f"done-{rank}.json"
        models_path = features_dir / f"models-{rank}.json"
        jsonl_path = features_dir / f"features-{rank}.jsonl"
        for p in (done_path, models_path, jsonl_path):
            if not p.is_file():
                raise FileNotFoundError(f"Missing shard artifact: {p}")

        done_r = load_json(done_path)
        meta_r = load_json(models_path)
        if canonical_signature(meta_r) != model_sha:
            raise ValueError(f"models-{rank}.json signature does not match model_sha={model_sha}")
        if meta_r.get("pose_backend") != "sdpose":
            raise ValueError(f"models-{rank}.json pose_backend must be 'sdpose', got {meta_r.get('pose_backend')!r}")
        if (
            done_r.get("model_sha") != model_sha
            or int(done_r.get("world", -1)) != world
            or str(done_r.get("input_sha")) != expected_input_sha
        ):
            raise ValueError(f"Shard done-{rank}.json metadata mismatch")
        if "rank" in done_r and int(done_r["rank"]) != rank:
            raise ValueError(f"Shard done-{rank}.json has rank={done_r['rank']}")

        jsonl_sha = sha256_file(jsonl_path)
        if "features_jsonl_sha" in done_r and done_r["features_jsonl_sha"] != jsonl_sha:
            raise ValueError(f"features-{rank}.jsonl SHA mismatch against done-{rank}.json")

        lines = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(lines) != int(done_r["count"]):
            raise ValueError(
                f"Partial shard features-{rank}.jsonl: {len(lines)} lines != done count {done_r['count']}"
            )
        for line in lines:
            item = json.loads(line)
            key = str(item["key"])
            if key in index:
                raise ValueError(f"Duplicate image key across shards: {key}")
            index[key] = str(item["sha"])

        shard_provenance.append(
            {
                "rank": rank,
                "count": int(done_r["count"]),
                "hits": int(done_r.get("hits", 0)),
                "features_jsonl_sha": jsonl_sha,
                "models_json_sha": sha256_file(models_path),
                "done_json_sha": sha256_file(done_path),
            }
        )

    expected_keys = {str(r["sha"]) for r in plan["images"]}
    if set(index.keys()) != expected_keys:
        missing = len(expected_keys - set(index.keys()))
        extra = len(set(index.keys()) - expected_keys)
        raise ValueError(
            f"Feature coverage mismatch against manifest: missing={missing}, extra={extra}"
        )

    cache_subdir = cache_dir / model_sha
    loaded_by_sha: dict[str, dict[str, Any]] = {}
    for key in sorted(expected_keys):
        cache_file = cache_subdir / f"{key}.npz"
        if not cache_file.is_file():
            raise FileNotFoundError(f"Missing cached feature file: {cache_file}")
        actual_cache_sha = sha256_file(cache_file)
        if actual_cache_sha != index[key]:
            raise ValueError(
                f"Cache file SHA changed for {cache_file}: expected {index[key]}, got {actual_cache_sha}"
            )
        loaded_by_sha[key] = read_feature(cache_file, key, model_sha)

    manifest_root = plan.get("root")
    records: list[dict[str, Any]] = []
    for row in plan["images"]:
        key = str(row["sha"])
        feat = loaded_by_sha[key]
        rec = dict(row)
        rec.update(feat)
        rec["abs_path"] = str(resolve_image_path(row, manifest_root))
        rec["extract_status"] = str(feat["status"])
        rec["final_status"] = str(feat["status"])
        rec["duplicate_of"] = None
        records.append(rec)

    provenance = {
        "world": world,
        "model_sha": model_sha,
        "input_sha": expected_input_sha,
        "shards": shard_provenance,
    }
    return records, model_sha, provenance


def load_formal_dataset_pairs(
    formal_datasets_dir: Path | None,
) -> tuple[set[tuple[str, str]], dict[str, Any]]:
    """Load unordered ``(sha_a, sha_b)`` pairs from the 4 formal datasets."""
    if formal_datasets_dir is None:
        return set(), {"enabled": False, "datasets": {}}

    root = Path(formal_datasets_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Formal datasets directory not found: {root}")

    all_pairs: set[tuple[str, str]] = set()
    meta: dict[str, Any] = {}
    found_any = False

    for name in FORMAL_DATASET_NAMES:
        ds_dir = root / name
        if not ds_dir.is_dir():
            meta[name] = {"present": False, "pairs": 0}
            continue
        found_any = True
        ds_pairs: set[tuple[str, str]] = set()
        info: dict[str, Any] = {"present": True}

        frames_path = ds_dir / "frames" / "frames.jsonl"
        pairs_path = ds_dir / "pairs" / "pairs.jsonl"
        if frames_path.is_file() and pairs_path.is_file():
            frames_sha_map: dict[str, str] = {}
            for line in frames_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                fr = json.loads(line)
                fid = fr.get("frame_id")
                rgb_sha = fr.get("rgb_sha256")
                if fid and rgb_sha:
                    frames_sha_map[str(fid)] = str(rgb_sha)
            for line in pairs_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                pr = json.loads(line)
                sa = pr.get("sha_a") or frames_sha_map.get(str(pr.get("source_frame_id", "")))
                sb = pr.get("sha_b") or frames_sha_map.get(str(pr.get("target_frame_id", "")))
                if sa and sb:
                    ds_pairs.add((sa, sb) if sa <= sb else (sb, sa))
            info["source"] = "frames+pairs.jsonl"
            info["frames_sha"] = sha256_file(frames_path)
            info["pairs_sha"] = sha256_file(pairs_path)
        else:
            manifest_candidates = [
                ds_dir / "pairs" / "pairs_manifest.json",
                ds_dir / "pairs" / "pairs" / "pairs_manifest.json",
                ds_dir / "pairs_manifest.json",
            ]
            manifest_path = next((p for p in manifest_candidates if p.is_file()), None)
            if manifest_path is None:
                raise FileNotFoundError(
                    f"Formal dataset directory {ds_dir} has neither frames/frames.jsonl+pairs/pairs.jsonl "
                    f"nor pairs_manifest.json"
                )
            doc = load_json(manifest_path)
            items = doc["pairs"] if isinstance(doc, dict) and "pairs" in doc else doc
            for pr in items:
                sa = pr.get("sha_a")
                sb = pr.get("sha_b")
                if sa and sb:
                    ds_pairs.add((sa, sb) if sa <= sb else (sb, sa))
            info["source"] = str(manifest_path.relative_to(ds_dir).as_posix())
            info["manifest_sha"] = sha256_file(manifest_path)

        info["pairs"] = len(ds_pairs)
        meta[name] = info
        all_pairs.update(ds_pairs)

    if not found_any:
        raise FileNotFoundError(
            f"None of expected formal dataset dirs {FORMAL_DATASET_NAMES} found under {root}"
        )
    return all_pairs, {"enabled": True, "root": str(root), "total_unique_pairs": len(all_pairs), "datasets": meta}


# ---------------------------------------------------------------------------
# Deduplication and Single / Dual Gate Evaluators
# ---------------------------------------------------------------------------

def dedup_records(records: list[dict[str, Any]], mad_threshold: float = 3.0) -> list[dict[str, Any]]:
    """Deduplicate near-identical images using 16x16 RGB MAD < 3.0.

    Keeps highest resolution first, tie-breaking by ``rel`` ascending.
    Updates ``final_status`` and ``duplicate_of`` in-place on ``records``.
    Returns the kept non-``small_or_ui`` records.
    """
    candidates = [r for r in records if r["extract_status"] != "small_or_ui"]
    ordered = sorted(candidates, key=lambda r: (-int(r["width"]) * int(r["height"]), str(r["rel"])))
    kept: list[dict[str, Any]] = []
    pixels = np.empty((len(ordered), 768), dtype=np.int16)
    limit = float(mad_threshold) * 768.0

    for rec in ordered:
        arr = np.asarray(rec["small"], dtype=np.int16).reshape(-1)
        if arr.size != 768:
            raise ValueError(f"Expected 16x16x3 small thumbnail (768 values), got {arr.size}")
        if kept:
            l1_sums = np.abs(pixels[: len(kept)] - arr).sum(axis=1)
            matches = np.flatnonzero(l1_sums < limit)
        else:
            matches = np.empty((0,), dtype=np.int64)
        if len(matches) > 0:
            rec["final_status"] = "duplicate"
            rec["duplicate_of"] = str(kept[int(matches[0])]["rel"])
        else:
            pixels[len(kept)] = arr
            kept.append(rec)
    return kept


def evaluate_single_tiers(metrics: dict[str, Any]) -> tuple[bool, bool, bool, bool]:
    """Evaluate single-person SFT, legacy-SFT diagnostic, strict-RL, and RL-union gates.

    Explicitly checks ``is not None`` rather than truthiness so ``l1_bg == 0.0`` passes cleanly.
    """
    bg_sim = metrics["bg_sim"]
    l1_bg = metrics["l1_bg"]
    person_col_sim = metrics["person_col_sim"]
    face_sim = metrics["face_sim"]
    pfrac_ratio = metrics["pfrac_ratio"]
    mask_pose = metrics["mask_pose"]
    center_dist = metrics["center_dist"]
    min_dim = metrics["min_dim"]
    min_lap = metrics["min_lap"]

    if any(v is None for v in (bg_sim, l1_bg, person_col_sim, face_sim, pfrac_ratio, mask_pose, center_dist, min_dim, min_lap)):
        return False, False, False, False

    in_sft = (
        bg_sim >= SINGLE_SFT["bg_sim_min"]
        and l1_bg <= SINGLE_SFT["l1_bg_max"]
        and person_col_sim >= SINGLE_SFT["person_col_sim_min"]
        and face_sim >= SINGLE_SFT["face_sim_min"]
        and pfrac_ratio <= SINGLE_SFT["pfrac_ratio_max"]
        and min_dim >= SINGLE_SFT["min_dim"]
        and min_lap >= SINGLE_SFT["min_lap"]
    )
    passes_legacy_sft = (
        bg_sim >= SINGLE_LEGACY_SFT["bg_sim_min"]
        and l1_bg <= SINGLE_LEGACY_SFT["l1_bg_max"]
        and person_col_sim >= SINGLE_LEGACY_SFT["person_col_sim_min"]
        and face_sim >= SINGLE_LEGACY_SFT["face_sim_min"]
        and pfrac_ratio <= SINGLE_LEGACY_SFT["pfrac_ratio_max"]
        and min_dim >= SINGLE_LEGACY_SFT["min_dim"]
        and min_lap >= SINGLE_LEGACY_SFT["min_lap"]
    )
    in_rl_strict = (
        bg_sim >= SINGLE_RL["bg_sim_min"]
        and l1_bg <= SINGLE_RL["l1_bg_max"]
        and person_col_sim >= SINGLE_RL["person_col_sim_min"]
        and face_sim >= SINGLE_RL["face_sim_min"]
        and mask_pose <= SINGLE_RL["mask_pose_max"]
        and center_dist <= SINGLE_RL["center_dist_max"]
        and pfrac_ratio <= SINGLE_RL["pfrac_ratio_max"]
        and min_dim >= SINGLE_RL["min_dim"]
        and min_lap >= SINGLE_RL["min_lap"]
    )
    in_rl_union = in_sft or in_rl_strict
    return bool(in_sft), bool(passes_legacy_sft), bool(in_rl_strict), bool(in_rl_union)


def evaluate_dual_tiers(metrics: dict[str, Any]) -> tuple[bool, bool, bool]:
    """Evaluate dual-person SFT, strict-RL, and RL-union gates."""
    face_min = metrics["face_min"]
    face_mean = metrics["face_mean"]
    bg_sim = metrics["bg_sim"]
    l1_bg = metrics["l1_bg"]
    person_col_sim = metrics["person_col_sim"]
    min_lap = metrics["min_lap"]

    if any(v is None for v in (face_min, face_mean, bg_sim, l1_bg, person_col_sim, min_lap)):
        return False, False, False

    in_sft = (
        face_min >= DUAL_SFT["face_min"]
        and face_mean >= DUAL_SFT["face_mean_min"]
        and bg_sim >= DUAL_SFT["bg_sim_min"]
        and l1_bg <= DUAL_SFT["l1_bg_max"]
        and person_col_sim >= DUAL_SFT["person_col_sim_min"]
        and min_lap >= DUAL_SFT["min_lap"]
    )
    in_rl_strict = (
        face_min >= DUAL_RL["face_min"]
        and face_mean >= DUAL_RL["face_mean_min"]
        and bg_sim >= DUAL_RL["bg_sim_min"]
        and l1_bg <= DUAL_RL["l1_bg_max"]
        and person_col_sim >= DUAL_RL["person_col_sim_min"]
        and min_lap >= DUAL_RL["min_lap"]
    )
    in_rl_union = in_sft or in_rl_strict
    return bool(in_sft), bool(in_rl_strict), bool(in_rl_union)


def _pair_key(sha_a: str, sha_b: str) -> tuple[str, str]:
    return (sha_a, sha_b) if sha_a <= sha_b else (sha_b, sha_a)


def _assign_sids(pairs: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
    """Deterministically sort pairs and assign ``sid`` per ``(mode, primary_tier)``."""
    ordered = sorted(
        pairs,
        key=lambda r: (
            0 if r["primary_tier"] == "sft" else 1,
            -(r["bg_sim"] + 0.3 * r["face_sim"] - r["l1_bg"] / 200.0),
            r["note_id"],
            r["target_note_id"],
            r["sha_a"],
            r["sha_b"],
        ),
    )
    bucket_idx: Counter[str] = Counter()
    for r in ordered:
        pt = r["primary_tier"]
        bucket_idx[pt] += 1
        note_short = str(r["note_id"])[:8] or "nonote00"
        r["sid"] = f"{SID_PREFIX}_{mode}_{pt}_{bucket_idx[pt]:04d}_{note_short}"
    return ordered


def mine_single_pairs(
    kept_single: list[dict[str, Any]],
    formal_pairs: set[tuple[str, str]],
) -> tuple[list[dict[str, Any]], Counter[str], Counter[str]]:
    """Mine intra-note single-person SFT and RL pairs."""
    stats: Counter[str] = Counter()
    formal_excluded_by_sha: Counter[str] = Counter()

    eligible: list[dict[str, Any]] = []
    for r in kept_single:
        fscore = float(np.asarray(r["face_scores"]).reshape(-1)[0])
        pfrac = float(r["person_frac"])
        if fscore < SINGLE_SHARED["face_score_min"]:
            stats["reject_img_face_score"] += 1
            continue
        if not (SINGLE_SHARED["pfrac_min"] <= pfrac <= SINGLE_SHARED["pfrac_max"]):
            stats["reject_img_person_frac"] += 1
            continue
        if min(int(r["width"]), int(r["height"])) < SINGLE_RL["min_dim"]:
            stats["reject_img_min_dim"] += 1
            continue
        if float(r["lap"]) < SINGLE_RL["min_lap"]:
            stats["reject_img_lap"] += 1
            continue
        eligible.append(r)

    stats["eligible_images"] = len(eligible)
    by_note: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in eligible:
        nid = str(r.get("note_id") or "")
        group_key = nid if nid else f"{r.get('batch', '')}::{Path(r['rel']).parent.as_posix()}"
        by_note[group_key].append(r)

    seen_keys: set[tuple[str, str]] = set()
    pairs: list[dict[str, Any]] = []

    for note_key in sorted(by_note):
        group = sorted(by_note[note_key], key=lambda x: str(x["rel"]))
        for a, b in itertools.combinations(group, 2):
            stats["combinations"] += 1
            wa, ha = int(a["width"]), int(a["height"])
            wb, hb = int(b["width"]), int(b["height"])
            ar_a, ar_b = wa / float(ha), wb / float(hb)
            ar_ratio = max(ar_a, ar_b) / min(ar_a, ar_b)
            if ar_ratio > SINGLE_SHARED["ar_ratio_max"]:
                stats["reject_ar_ratio"] += 1
                continue

            pd = pose_diff(a["kps"][0], b["kps"][0])
            if pd is None or not (SINGLE_SHARED["pose_diff_min"] <= pd <= SINGLE_SHARED["pose_diff_max"]):
                stats["reject_pose_diff"] += 1
                continue

            mp = 1.0 - mask_iou(a["mask"], b["mask"])
            if mp < SINGLE_SHARED["mask_pose_min"]:
                stats["reject_mask_pose"] += 1
                continue
            stats["pass_shared_geometry"] += 1

            pfa, pfb = float(a["person_frac"]), float(b["person_frac"])
            pfrac_ratio = max(pfa, pfb) / min(pfa, pfb)
            ca = np.asarray(a["center"], dtype=np.float64).reshape(2)
            cb = np.asarray(b["center"], dtype=np.float64).reshape(2)
            center_dist = float(np.hypot(ca[0] - cb[0], ca[1] - cb[1]))

            face_sim = float(np.dot(a["embs"][0], b["embs"][0]))
            bg_sim = float(np.dot(a["bg"], b["bg"]))
            l1_bg = float(np.abs(np.asarray(a["lab32"], dtype=np.float32) - np.asarray(b["lab32"], dtype=np.float32)).mean())
            bg_color_sim = hist_similarity(a["bg_hist"], b["bg_hist"])
            person_col_sim = hist_similarity(a["person_hist"], b["person_hist"])
            min_dim = min(min(wa, ha), min(wb, hb))
            lap_a, lap_b = float(a["lap"]), float(b["lap"])
            min_lap = min(lap_a, lap_b)

            in_sft, passes_legacy_sft, in_rl_strict, in_rl_union = evaluate_single_tiers(
                {
                    "bg_sim": bg_sim,
                    "l1_bg": l1_bg,
                    "person_col_sim": person_col_sim,
                    "face_sim": face_sim,
                    "pfrac_ratio": pfrac_ratio,
                    "mask_pose": mp,
                    "center_dist": center_dist,
                    "min_dim": min_dim,
                    "min_lap": min_lap,
                }
            )
            if passes_legacy_sft and not in_sft:
                stats["legacy_sft_only_diagnostic"] += 1
            if not in_rl_union:
                stats["reject_tier_gates"] += 1
                continue

            key = _pair_key(str(a["sha"]), str(b["sha"]))
            if key in formal_pairs:
                stats["excluded_formal_dataset"] += 1
                formal_excluded_by_sha[str(a["sha"])] += 1
                formal_excluded_by_sha[str(b["sha"])] += 1
                continue
            if key in seen_keys:
                stats["excluded_duplicate_pair"] += 1
                continue
            seen_keys.add(key)

            tiers = (["sft"] if in_sft else []) + (["rl"] if in_rl_strict else [])
            primary_tier = "sft" if in_sft else "rl"
            pairs.append(
                {
                    "pair_id": f"single_{canonical_signature(list(key))[:16]}",
                    "mode": "single",
                    "primary_tier": primary_tier,
                    "tiers": tiers,
                    "in_sft": in_sft,
                    "in_rl_strict": in_rl_strict,
                    "in_rl_union": in_rl_union,
                    "passes_legacy_sft": passes_legacy_sft,
                    "batch": str(a.get("batch", "")),
                    "target_batch": str(b.get("batch", "")),
                    "note_id": str(a.get("note_id", "")),
                    "target_note_id": str(b.get("note_id", "")),
                    "cross_note": False,
                    "rel_a": str(a["rel"]),
                    "rel_b": str(b["rel"]),
                    "src_a": Path(a["rel"]).name,
                    "src_b": Path(b["rel"]).name,
                    "src_path_a": str(a["abs_path"]),
                    "src_path_b": str(b["abs_path"]),
                    "sha_a": str(a["sha"]),
                    "sha_b": str(b["sha"]),
                    "bg_sim": round(bg_sim, 4),
                    "face_sim": round(face_sim, 4),
                    "face_scores": [
                        round(float(np.asarray(a["face_scores"]).reshape(-1)[0]), 4),
                        round(float(np.asarray(b["face_scores"]).reshape(-1)[0]), 4),
                    ],
                    "pose_diff": round(float(pd), 4),
                    "mask_pose": round(float(mp), 4),
                    "center_dist": round(float(center_dist), 4),
                    "l1_bg": round(float(l1_bg), 2),
                    "bg_color_sim": round(float(bg_color_sim), 4),
                    "person_col_sim": round(float(person_col_sim), 4),
                    "person_frac": [round(pfa, 4), round(pfb, 4)],
                    "pfrac_ratio": round(float(pfrac_ratio), 3),
                    "ar_ratio": round(float(ar_ratio), 3),
                    "resolution": [[wa, ha], [wb, hb]],
                    "sharpness_lap": [round(lap_a, 1), round(lap_b, 1)],
                    "visual_review": "not_run",
                    "training_approved": False,
                }
            )

    return _assign_sids(pairs, "single"), stats, formal_excluded_by_sha


def mine_dual_pairs(
    kept_dual: list[dict[str, Any]],
    formal_pairs: set[tuple[str, str]],
) -> tuple[list[dict[str, Any]], Counter[str], Counter[str]]:
    """Mine intra-note AND cross-note dual-person SFT and RL pairs (exact V12 gates)."""
    stats: Counter[str] = Counter()
    formal_excluded_by_sha: Counter[str] = Counter()

    eligible: list[dict[str, Any]] = []
    for r in kept_dual:
        pfrac = float(r["person_frac"])
        if not (DUAL_SHARED["pfrac_min"] <= pfrac <= DUAL_SHARED["pfrac_max"]):
            stats["reject_img_person_frac"] += 1
            continue
        if float(r["lap"]) < DUAL_RL["min_lap"]:
            stats["reject_img_lap"] += 1
            continue
        eligible.append(r)

    eligible.sort(key=lambda x: str(x["rel"]))
    stats["eligible_images"] = len(eligible)

    seen_keys: set[tuple[str, str]] = set()
    pairs: list[dict[str, Any]] = []

    for a, b in itertools.combinations(eligible, 2):
        stats["combinations"] += 1
        wa, ha = int(a["width"]), int(a["height"])
        wb, hb = int(b["width"]), int(b["height"])
        ar_a, ar_b = wa / float(ha), wb / float(hb)
        ar_ratio = max(ar_a, ar_b) / min(ar_a, ar_b)
        pfa, pfb = float(a["person_frac"]), float(b["person_frac"])
        pfrac_ratio = max(pfa, pfb) / min(pfa, pfb)
        if ar_ratio > DUAL_SHARED["ar_ratio_max"] or pfrac_ratio > DUAL_SHARED["pfrac_ratio_max"]:
            stats["reject_shape"] += 1
            continue
        stats["pass_shape"] += 1

        face_min, face_mean, perm = match_two_faces(a["embs"], b["embs"])
        if face_min < DUAL_RL["face_min"] or face_mean < DUAL_RL["face_mean_min"]:
            stats["reject_identity"] += 1
            continue

        pose_diffs = [pose_diff(a["kps"][i], b["kps"][perm[i]]) for i in range(2)]
        if any(d is None for d in pose_diffs):
            stats["reject_pose_missing"] += 1
            continue
        ds = [float(d) for d in pose_diffs]
        pose_mean = 0.5 * (ds[0] + ds[1])
        if not (DUAL_SHARED["pose_mean_min"] <= pose_mean <= DUAL_SHARED["pose_mean_max"]) or max(ds) < DUAL_SHARED["pose_max_min"]:
            stats["reject_pose_range"] += 1
            continue
        stats["pass_identity_pose"] += 1

        mp = 1.0 - mask_iou(a["mask"], b["mask"])
        if mp < DUAL_SHARED["mask_pose_min"]:
            stats["reject_mask_pose"] += 1
            continue

        ca = np.asarray(a["center"], dtype=np.float64).reshape(2)
        cb = np.asarray(b["center"], dtype=np.float64).reshape(2)
        center_dist = float(np.hypot(ca[0] - cb[0], ca[1] - cb[1]))

        bg_sim = float(np.dot(a["bg"], b["bg"]))
        l1_bg = float(np.abs(np.asarray(a["lab32"], dtype=np.float32) - np.asarray(b["lab32"], dtype=np.float32)).mean())
        bg_color_sim = hist_similarity(a["bg_hist"], b["bg_hist"])
        person_col_sim = hist_similarity(a["person_hist"], b["person_hist"])
        lap_a, lap_b = float(a["lap"]), float(b["lap"])
        min_lap = min(lap_a, lap_b)

        in_sft, in_rl_strict, in_rl_union = evaluate_dual_tiers(
            {
                "face_min": face_min,
                "face_mean": face_mean,
                "bg_sim": bg_sim,
                "l1_bg": l1_bg,
                "person_col_sim": person_col_sim,
                "min_lap": min_lap,
            }
        )
        if not in_rl_union:
            stats["reject_tier_gates"] += 1
            continue

        key = _pair_key(str(a["sha"]), str(b["sha"]))
        if key in formal_pairs:
            stats["excluded_formal_dataset"] += 1
            formal_excluded_by_sha[str(a["sha"])] += 1
            formal_excluded_by_sha[str(b["sha"])] += 1
            continue
        if key in seen_keys:
            stats["excluded_duplicate_pair"] += 1
            continue
        seen_keys.add(key)

        tiers = (["sft"] if in_sft else []) + (["rl"] if in_rl_strict else [])
        primary_tier = "sft" if in_sft else "rl"
        cross_note = str(a.get("note_id", "")) != str(b.get("note_id", ""))
        pairs.append(
            {
                "pair_id": f"dual_{canonical_signature(list(key))[:16]}",
                "mode": "dual",
                "primary_tier": primary_tier,
                "tiers": tiers,
                "in_sft": in_sft,
                "in_rl_strict": in_rl_strict,
                "in_rl_union": in_rl_union,
                "batch": str(a.get("batch", "")),
                "target_batch": str(b.get("batch", "")),
                "note_id": str(a.get("note_id", "")),
                "target_note_id": str(b.get("note_id", "")),
                "cross_note": cross_note,
                "rel_a": str(a["rel"]),
                "rel_b": str(b["rel"]),
                "src_a": Path(a["rel"]).name,
                "src_b": Path(b["rel"]).name,
                "src_path_a": str(a["abs_path"]),
                "src_path_b": str(b["abs_path"]),
                "sha_a": str(a["sha"]),
                "sha_b": str(b["sha"]),
                "bg_sim": round(bg_sim, 4),
                "face_sim": round(face_mean, 4),
                "face_min": round(face_min, 4),
                "face_mean": round(face_mean, 4),
                "face_scores_a": [round(float(x), 4) for x in np.asarray(a["face_scores"]).reshape(-1)],
                "face_scores_b": [round(float(x), 4) for x in np.asarray(b["face_scores"]).reshape(-1)],
                "perm": [int(perm[0]), int(perm[1])],
                "pose_diff": round(pose_mean, 4),
                "pose_mean": round(pose_mean, 4),
                "pose_diffs": [round(ds[0], 4), round(ds[1], 4)],
                "mask_pose": round(float(mp), 4),
                "center_dist": round(float(center_dist), 4),
                "l1_bg": round(float(l1_bg), 2),
                "bg_color_sim": round(float(bg_color_sim), 4),
                "person_col_sim": round(float(person_col_sim), 4),
                "person_frac": [round(pfa, 4), round(pfb, 4)],
                "pfrac_ratio": round(float(pfrac_ratio), 3),
                "ar_ratio": round(float(ar_ratio), 3),
                "resolution": [[wa, ha], [wb, hb]],
                "sharpness_lap": [round(lap_a, 1), round(lap_b, 1)],
                "visual_review": "not_run",
                "training_approved": False,
            }
        )

    return _assign_sids(pairs, "dual"), stats, formal_excluded_by_sha


# ---------------------------------------------------------------------------
# Output writing & per-image disposition accounting
# ---------------------------------------------------------------------------

def _manifest_envelope(
    *,
    mode: str,
    tier: str,
    pairs: list[dict[str, Any]],
    criteria: dict[str, Any],
    model_sha: str,
    input_sha: str,
) -> dict[str, Any]:
    unique_shas = {p[k] for p in pairs for k in ("sha_a", "sha_b")}
    unique_notes = {p[k] for p in pairs for k in ("note_id", "target_note_id") if p.get(k)}
    return {
        "schema": MINING_SCHEMA,
        "mode": mode,
        "tier": tier,
        "pose_backend": "sdpose",
        "model_sha": model_sha,
        "input_sha": input_sha,
        "criteria": criteria,
        "total_pairs": len(pairs),
        "unique_images": len(unique_shas),
        "unique_notes": len(unique_notes),
        "pairs": pairs,
    }


def build_image_disposition(
    records: list[dict[str, Any]],
    single_pairs: list[dict[str, Any]],
    dual_pairs: list[dict[str, Any]],
    formal_excluded_by_sha: Counter[str],
) -> list[dict[str, Any]]:
    """Account for 100% of images in the frozen manifest."""
    s_sft = Counter(p[k] for p in single_pairs if p["in_sft"] for k in ("sha_a", "sha_b"))
    s_rl = Counter(p[k] for p in single_pairs if p["in_rl_strict"] for k in ("sha_a", "sha_b"))
    s_all = Counter(p[k] for p in single_pairs for k in ("sha_a", "sha_b"))
    d_sft = Counter(p[k] for p in dual_pairs if p["in_sft"] for k in ("sha_a", "sha_b"))
    d_rl = Counter(p[k] for p in dual_pairs if p["in_rl_strict"] for k in ("sha_a", "sha_b"))
    d_all = Counter(p[k] for p in dual_pairs for k in ("sha_a", "sha_b"))

    dispositions: list[dict[str, Any]] = []
    for r in records:
        sha = str(r["sha"])
        final_status = str(r["final_status"])
        total_cand = int(s_all[sha] + d_all[sha])
        if final_status == "small_or_ui":
            reason = "small_or_ui"
        elif final_status == "duplicate":
            reason = f"duplicate_of:{r['duplicate_of']}"
        elif final_status in ("face_count", "person_count", "no_head"):
            reason = final_status
        elif total_cand > 0:
            reason = "paired"
        elif formal_excluded_by_sha[sha] > 0:
            reason = "only_formal_dataset_duplicate_pairs"
        else:
            reason = f"unpaired_{final_status}"

        dispositions.append(
            {
                "batch": str(r.get("batch", "")),
                "note_id": str(r.get("note_id", "")),
                "rel": str(r["rel"]),
                "abs_path": str(r["abs_path"]),
                "sha": sha,
                "width": int(r["width"]),
                "height": int(r["height"]),
                "bytes": int(r.get("bytes", 0)),
                "extract_status": str(r["extract_status"]),
                "final_status": final_status,
                "duplicate_of": r["duplicate_of"],
                "mode": str(r.get("mode", "none")),
                "faces": int(r["faces"]) if "faces" in r else None,
                "faces_ge50": int(r["faces_ge50"]) if "faces_ge50" in r else None,
                "faces_ge55": int(r["faces_ge55"]) if "faces_ge55" in r else None,
                "faces_ge65": int(r["faces_ge65"]) if "faces_ge65" in r else None,
                "raw_persons_detected": int(r["raw_persons_detected"]) if "raw_persons_detected" in r else None,
                "fg_persons_detected": int(r["fg_persons_detected"]) if "fg_persons_detected" in r else None,
                "person_frac": round(float(r["person_frac"]), 4) if "person_frac" in r else None,
                "lap": round(float(r["lap"]), 1) if "lap" in r else None,
                "candidate_pair_count": total_cand,
                "single_sft_count": int(s_sft[sha]),
                "single_rl_count": int(s_rl[sha]),
                "single_all_count": int(s_all[sha]),
                "dual_sft_count": int(d_sft[sha]),
                "dual_rl_count": int(d_rl[sha]),
                "dual_all_count": int(d_all[sha]),
                "formal_excluded_pair_count": int(formal_excluded_by_sha[sha]),
                "disposition_reason": reason,
            }
        )
    return dispositions


def run_mining(
    *,
    manifest_path: Path,
    features_dir: Path,
    cache_dir: Path,
    out_dir: Path,
    formal_datasets_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute full verified pair mining and write outputs into brand-new ``out_dir``."""
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing --out-dir: {out_dir}")

    plan = load_json(manifest_path)
    records, model_sha, shard_prov = read_verified_features(plan, features_dir, cache_dir)
    formal_pairs, formal_meta = load_formal_dataset_pairs(formal_datasets_dir)

    kept = dedup_records(records, mad_threshold=3.0)
    kept_single = [r for r in kept if r["final_status"] == "ok_single"]
    kept_dual = [r for r in kept if r["final_status"] == "ok_dual"]

    single_pairs, single_stats, single_formal_excl = mine_single_pairs(kept_single, formal_pairs)
    dual_pairs, dual_stats, dual_formal_excl = mine_dual_pairs(kept_dual, formal_pairs)
    formal_excluded_by_sha = single_formal_excl + dual_formal_excl

    # Create fresh output tree atomically (never overwrite existing out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)

    single_sft = [p for p in single_pairs if p["in_sft"]]
    single_rl = [p for p in single_pairs if p["in_rl_strict"]]
    single_rl_union = [p for p in single_pairs if p["in_rl_union"]]
    dual_sft = [p for p in dual_pairs if p["in_sft"]]
    dual_rl = [p for p in dual_pairs if p["in_rl_strict"]]

    input_sha = str(plan["input_sha"])
    manifests_to_write = [
        ("single", "sft", single_sft, SINGLE_SHARED | SINGLE_SFT),
        ("single", "rl", single_rl, SINGLE_SHARED | SINGLE_RL),
        ("single", "rl_union", single_rl_union, {"shared": SINGLE_SHARED, "sft": SINGLE_SFT, "rl": SINGLE_RL, "union": True}),
        ("single", "all", single_pairs, {"shared": SINGLE_SHARED, "sft": SINGLE_SFT, "rl": SINGLE_RL}),
        ("dual", "sft", dual_sft, DUAL_SHARED | DUAL_SFT),
        ("dual", "rl", dual_rl, DUAL_SHARED | DUAL_RL),
        ("dual", "all", dual_pairs, {"shared": DUAL_SHARED, "sft": DUAL_SFT, "rl": DUAL_RL}),
    ]
    for mode, tier, subset, criteria in manifests_to_write:
        tier_dir = out_dir / mode / tier
        tier_dir.mkdir(parents=True, exist_ok=False)
        env = _manifest_envelope(
            mode=mode,
            tier=tier,
            pairs=subset,
            criteria=criteria,
            model_sha=model_sha,
            input_sha=input_sha,
        )
        write_json_atomic(tier_dir / "pairs_manifest.json", env, overwrite=False)

    queue_items = single_pairs + dual_pairs
    # Assert strictly unique sids across unified queue
    sids = [p["sid"] for p in queue_items]
    if len(sids) != len(set(sids)):
        raise RuntimeError("Internal error: duplicate sid generated in review_queue")

    queue_doc = {
        "schema": "xhs_review_queue_v1",
        "pose_backend": "sdpose",
        "model_sha": model_sha,
        "input_sha": input_sha,
        "total_pairs": len(queue_items),
        "single_pairs": len(single_pairs),
        "dual_pairs": len(dual_pairs),
        "items": queue_items,
    }
    write_json_atomic(out_dir / "review_queue.json", queue_doc, overwrite=False)

    dispositions = build_image_disposition(records, single_pairs, dual_pairs, formal_excluded_by_sha)
    if len(dispositions) != len(plan["images"]):
        raise RuntimeError("Internal error: image_disposition length mismatch")
    write_json_atomic(
        out_dir / "image_disposition.json",
        {
            "schema": "xhs_image_disposition_v1",
            "input_sha": input_sha,
            "model_sha": model_sha,
            "total_images": len(dispositions),
            "images": dispositions,
        },
        overwrite=False,
    )

    summary = {
        "schema": MINING_SCHEMA,
        "pose_backend": "sdpose",
        "input_sha": input_sha,
        "manifest_sha": sha256_file(manifest_path),
        "model_sha": model_sha,
        "script_sha": sha256_file(Path(__file__).resolve()),
        "shards": shard_prov,
        "formal_datasets": formal_meta,
        "images": {
            "total": len(records),
            "extract_status_counts": dict(sorted(Counter(r["extract_status"] for r in records).items())),
            "final_status_counts": dict(sorted(Counter(r["final_status"] for r in records).items())),
            "disposition_counts": dict(sorted(Counter(d["disposition_reason"] for d in dispositions).items())),
            "kept_after_dedup": len(kept),
            "kept_single": len(kept_single),
            "kept_dual": len(kept_dual),
        },
        "single": {
            "sft_pairs": len(single_sft),
            "rl_strict_pairs": len(single_rl),
            "rl_union_pairs": len(single_rl_union),
            "all_pairs": len(single_pairs),
            "sft_only_pairs": sum(1 for p in single_pairs if p["in_sft"] and not p["in_rl_strict"]),
            "both_sft_and_rl_pairs": sum(1 for p in single_pairs if p["in_sft"] and p["in_rl_strict"]),
            "rl_only_pairs": sum(1 for p in single_pairs if not p["in_sft"] and p["in_rl_strict"]),
            "gates": dict(sorted(single_stats.items())),
        },
        "dual": {
            "sft_pairs": len(dual_sft),
            "rl_pairs": len(dual_rl),
            "all_pairs": len(dual_pairs),
            "cross_note_pairs": sum(1 for p in dual_pairs if p["cross_note"]),
            "cross_note_sft_pairs": sum(1 for p in dual_sft if p["cross_note"]),
            "cross_note_rl_pairs": sum(1 for p in dual_rl if p["cross_note"]),
            "gates": dict(sorted(dual_stats.items())),
        },
        "review_queue_total": len(queue_items),
        "review_queue_sha": sha256_file(out_dir / "review_queue.json"),
        "image_disposition_sha": sha256_file(out_dir / "image_disposition.json"),
    }
    write_json_atomic(out_dir / "summary.json", summary, overwrite=False)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True, help="Frozen inventory JSON manifest.")
    ap.add_argument("--features-dir", type=Path, required=True, help="Directory containing shard done/models/features files.")
    ap.add_argument("--cache-dir", type=Path, required=True, help="Content-addressed feature cache root.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Brand-new output directory (must not exist).")
    ap.add_argument(
        "--formal-datasets-dir",
        type=Path,
        default=None,
        help="Optional formal datasets root (e.g. /data/shangguanrz/datasets) for unordered (sha_a, sha_b) exclusion.",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_mining(
        manifest_path=args.manifest.resolve(strict=True),
        features_dir=args.features_dir.resolve(strict=True),
        cache_dir=args.cache_dir.resolve(strict=True),
        out_dir=args.out_dir,
        formal_datasets_dir=args.formal_datasets_dir.resolve(strict=True) if args.formal_datasets_dir else None,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    if hasattr(os, "umask"):
        os.umask(0o077)
    raise SystemExit(main())
