"""Download/verify SalArt-VQA v1, freeze hashes, construct stratified splits, and export Pilot images/crops."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
from typing import Any

import duckdb
from huggingface_hub import hf_hub_download

from common import (
    DATASET_REPO,
    DATASET_REVISION,
    DATASET_TAG,
    EXPERIMENT_ROOT,
    GLOBAL_SEED,
    sha256_bytes,
    sha256_file,
    sha256_text,
    write_json,
)
from crops import export_full_and_nine_crops, select_arm_b_windows, select_arm_execution_order


def largest_remainder_allocate(counts: dict[str, int], target: int) -> dict[str, int]:
    """Allocate `target` samples proportionally across strata using largest remainder."""
    total = sum(counts.values())
    if target > total:
        raise ValueError(f"Cannot allocate {target} from {total}")
    exact = {k: (counts[k] * target) / total for k in counts}
    alloc = {k: min(counts[k], math.floor(v)) for k, v in exact.items()}
    rem = target - sum(alloc.values())
    order = sorted(
        counts.keys(),
        key=lambda k: (-(exact[k] - alloc[k]), -counts[k], k),
    )
    for k in order:
        if rem <= 0:
            break
        if alloc[k] < counts[k]:
            alloc[k] += 1
            rem -= 1
    assert sum(alloc.values()) == target
    return alloc


def stratified_sample(
    rows: list[dict[str, Any]],
    *,
    key_fn,
    target: int,
    seed_tag: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(key_fn(row))].append(row)
    counts = {k: len(v) for k, v in sorted(groups.items())}
    alloc = largest_remainder_allocate(counts, target)
    chosen: list[dict[str, Any]] = []
    for stratum in sorted(groups.keys()):
        items = sorted(groups[stratum], key=lambda r: r["row_id"])
        rng = random.Random(f"{GLOBAL_SEED}|{seed_tag}|{stratum}")
        rng.shuffle(items)
        chosen.extend(items[: alloc[stratum]])
    return chosen, alloc


def load_and_verify_hf_shards() -> tuple[list[Path], dict[str, Any]]:
    release_path = Path(
        hf_hub_download(DATASET_REPO, "release.json", repo_type="dataset", revision=DATASET_REVISION)
    )
    checksums_path = Path(
        hf_hub_download(DATASET_REPO, "checksums.sha256", repo_type="dataset", revision=DATASET_REVISION)
    )
    release = json.loads(release_path.read_text(encoding="utf-8"))
    shard_paths: list[Path] = []
    verified_shards: list[dict[str, Any]] = []

    for shard in release["shards"]:
        rel = shard["path"]
        p = Path(hf_hub_download(DATASET_REPO, rel, repo_type="dataset", revision=DATASET_REVISION))
        actual_sha = sha256_file(p)
        actual_bytes = p.stat().st_size
        if actual_sha != shard["sha256"] or actual_bytes != shard["bytes"]:
            raise RuntimeError(
                f"Shard verification failed for {rel}: expected {shard['sha256']} ({shard['bytes']}B), "
                f"got {actual_sha} ({actual_bytes}B)"
            )
        shard_paths.append(p)
        verified_shards.append({
            "path": rel,
            "rows": shard["rows"],
            "bytes": actual_bytes,
            "sha256": actual_sha,
        })

    meta = {
        "dataset_repo": DATASET_REPO,
        "dataset_tag": DATASET_TAG,
        "frozen_revision": DATASET_REVISION,
        "release_json_sha256": sha256_file(release_path),
        "checksums_sha256_file_sha256": sha256_file(checksums_path),
        "shards": verified_shards,
    }
    return shard_paths, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and freeze SalArt-VQA v1 splits and Pilot crops.")
    parser.add_argument("--exp-dir", type=Path, default=EXPERIMENT_ROOT)
    parser.add_argument("--skip-pilot-export", action="store_true")
    args = parser.parse_args()

    exp_dir: Path = args.exp_dir.resolve()
    data_dir = exp_dir / "data"
    private_dir = data_dir / "private"
    pilot_img_dir = data_dir / "pilot_images"
    data_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)

    shard_paths, hf_meta = load_and_verify_hf_shards()
    con = duckdb.connect()
    parquet_list = [p.as_posix() for p in shard_paths]

    # Query metadata first (excluding heavy raw bytes until needed, or compute image sha in stream).
    rows_raw = con.execute(
        """
        SELECT
            row_id,
            image_role,
            pair_id,
            artifact_type,
            image.bytes AS img_bytes,
            image.path AS img_path,
            system_prompt,
            q1_prompt,
            q1_answer,
            q4_prompt,
            q4_answer
        FROM read_parquet(?)
        ORDER BY row_id
        """,
        [parquet_list],
    ).fetchall()

    if len(rows_raw) != 950:
        raise RuntimeError(f"Expected 950 rows in SalArt-VQA v1, got {len(rows_raw)}")

    all_rows: list[dict[str, Any]] = []
    img_bytes_by_row: dict[str, bytes] = {}
    q1_sys_prompts: set[str] = set()
    q1_prompts: set[str] = set()

    for (
        row_id, image_role, pair_id, artifact_type, img_bytes, img_path,
        system_prompt, q1_prompt, q1_answer, q4_prompt, q4_answer,
    ) in rows_raw:
        raw_b = bytes(img_bytes)
        img_sha = sha256_bytes(raw_b)
        img_bytes_by_row[row_id] = raw_b
        if q1_answer is not None:
            q1_sys_prompts.add(system_prompt)
            q1_prompts.add(q1_prompt)
        all_rows.append({
            "row_id": row_id,
            "image_role": image_role,
            "pair_id": pair_id,
            "has_pair": pair_id is not None,
            "artifact_type": artifact_type,
            "image_sha256": img_sha,
            "system_prompt_sha256": sha256_text(system_prompt),
            "q1_prompt_sha256": sha256_text(q1_prompt) if q1_prompt is not None else None,
            "q4_prompt_sha256": sha256_text(q4_prompt) if q4_prompt is not None else None,
            "q1_answer": q1_answer,
            "q4_answer": q4_answer,
            "system_prompt": system_prompt,
            "q1_prompt": q1_prompt,
        })

    # Verify dataset invariants matching Appendix E.4 and spec Section 3.
    role_counts = Counter(r["image_role"] for r in all_rows)
    unpaired_artifacts = [r for r in all_rows if r["image_role"] == "artifact" and not r["has_pair"]]
    paired_artifacts = [r for r in all_rows if r["image_role"] == "artifact" and r["has_pair"]]
    clean_refs = [r for r in all_rows if r["image_role"] == "clean_reference"]
    paired_counterparts = [r for r in all_rows if r["image_role"] == "paired_generated_counterpart"]

    assert role_counts["artifact"] == 475
    assert len(unpaired_artifacts) == 356
    assert len(paired_artifacts) == 119
    assert len(clean_refs) == 356
    assert len(paired_counterparts) == 119
    assert len(q1_sys_prompts) == 1 and len(q1_prompts) == 1
    assert all(r["q1_answer"] == "yes" for r in unpaired_artifacts + paired_artifacts)
    assert all(r["q1_answer"] == "no" for r in clean_refs)
    assert all(r["q1_answer"] is None for r in paired_counterparts)

    # Assign completely uninformative anonymous IDs S0001..S0950 by shuffling row_ids with GLOBAL_SEED.
    row_order = [r["row_id"] for r in all_rows]
    rng_anon = random.Random(f"{GLOBAL_SEED}|anonymous_ids")
    rng_anon.shuffle(row_order)
    row_id_to_anon = {rid: f"S{i + 1:04d}" for i, rid in enumerate(row_order)}
    for r in all_rows:
        r["anon_id"] = row_id_to_anon[r["row_id"]]

    # 1. Pilot: 8 unpaired artifact (stratified by artifact_type) + 8 clean_reference.
    pilot_pos, pilot_pos_strata = stratified_sample(
        unpaired_artifacts,
        key_fn=lambda r: r["artifact_type"],
        target=8,
        seed_tag="pilot_unpaired_artifact",
    )
    pilot_neg, _ = stratified_sample(
        clean_refs,
        key_fn=lambda r: "clean_reference",
        target=8,
        seed_tag="pilot_clean_reference",
    )
    pilot_ids = {r["row_id"] for r in pilot_pos + pilot_neg}
    assert len(pilot_ids) == 16

    # 2. Formal Batch 1: 50 artifact (from remaining 467, stratified by has_pair + artifact_type) + 50 clean_reference.
    rem_pos = [r for r in unpaired_artifacts + paired_artifacts if r["row_id"] not in pilot_ids]
    rem_neg = [r for r in clean_refs if r["row_id"] not in pilot_ids]
    assert len(rem_pos) == 467 and len(rem_neg) == 348

    batch1_pos, batch1_pos_strata = stratified_sample(
        rem_pos,
        key_fn=lambda r: f"paired={int(r['has_pair'])}|{r['artifact_type']}",
        target=50,
        seed_tag="formal_batch1_artifact",
    )
    batch1_neg, _ = stratified_sample(
        rem_neg,
        key_fn=lambda r: "clean_reference",
        target=50,
        seed_tag="formal_batch1_clean_reference",
    )
    batch1_ids = {r["row_id"] for r in batch1_pos + batch1_neg}
    assert len(batch1_ids) == 100 and not (pilot_ids & batch1_ids)

    # 3. Formal Remaining: remaining 417 artifact + 298 clean_reference = 715.
    rest_pos = [r for r in rem_pos if r["row_id"] not in batch1_ids]
    rest_neg = [r for r in rem_neg if r["row_id"] not in batch1_ids]
    assert len(rest_pos) == 417 and len(rest_neg) == 298
    rest_ids = {r["row_id"] for r in rest_pos + rest_neg}

    # 4. Paired Q4 review: all 119 pairs (238 rows). Verify zero overlap with pilot_ids.
    pair_rows = paired_artifacts + paired_counterparts
    pair_ids = {r["row_id"] for r in pair_rows}
    assert len(pair_ids) == 238 and not (pilot_ids & pair_ids)

    # Shuffle Pilot image execution order (interleaving pos & neg without exposing class).
    pilot_ordered = sorted(pilot_pos + pilot_neg, key=lambda r: r["anon_id"])
    rng_pilot_order = random.Random(f"{GLOBAL_SEED}|pilot_execution_order")
    rng_pilot_order.shuffle(pilot_ordered)

    # Export lossless Pilot full images + 9 crops locally (gitignored) and record crop digests.
    pilot_crop_meta: dict[str, dict[str, Any]] = {}
    if not args.skip_pilot_export:
        pilot_img_dir.mkdir(parents=True, exist_ok=True)
        for r in pilot_ordered:
            anon_id = r["anon_id"]
            item_dir = pilot_img_dir / anon_id
            meta = export_full_and_nine_crops(img_bytes_by_row[r["row_id"]], item_dir, prefix=anon_id)
            pilot_crop_meta[anon_id] = meta

    # Official Q1 prompt text (identical across all 831 Q1 rows).
    official_q1_system_prompt = next(iter(q1_sys_prompts))
    official_q1_prompt = next(iter(q1_prompts))

    # Build PUBLIC split manifest (ZERO answers, ZERO image_role, ZERO artifact_type, ZERO pair_id, ZERO row_id!).
    def public_entry(r: dict[str, Any], split_name: str, exec_index: int | None = None) -> dict[str, Any]:
        anon = r["anon_id"]
        entry: dict[str, Any] = {
            "anon_id": anon,
            "split": split_name,
            "question_id": "q1",
            "image_sha256": r["image_sha256"],
            "arm_b_fixed_windows": select_arm_b_windows(anon),
            "arm_execution_order": select_arm_execution_order(anon),
        }
        if exec_index is not None:
            entry["execution_index"] = exec_index
        if anon in pilot_crop_meta:
            cm = pilot_crop_meta[anon]
            entry["image_width"] = cm["width"]
            entry["image_height"] = cm["height"]
            entry["crop_width"] = cm["crop_width"]
            entry["crop_height"] = cm["crop_height"]
            entry["full_png_sha256"] = cm["full_sha256"]
            entry["window_sha256"] = {k: v["sha256"] for k, v in cm["windows"].items()}
        return entry

    public_manifest = {
        "seed": GLOBAL_SEED,
        "dataset_repo": DATASET_REPO,
        "frozen_revision": DATASET_REVISION,
        "official_q1_system_prompt": official_q1_system_prompt,
        "official_q1_system_prompt_sha256": sha256_text(official_q1_system_prompt),
        "official_q1_prompt": official_q1_prompt,
        "official_q1_prompt_sha256": sha256_text(official_q1_prompt),
        "split_counts": {
            "pilot": 16,
            "formal_batch1": 100,
            "formal_rest": 715,
            "q1_total": 831,
            "paired_q4_pairs": 119,
        },
        "pilot": [public_entry(r, "pilot", i + 1) for i, r in enumerate(pilot_ordered)],
        "formal_batch1_anon_ids": sorted(r["anon_id"] for r in batch1_pos + batch1_neg),
        "formal_rest_anon_ids": sorted(r["anon_id"] for r in rest_pos + rest_neg),
        "paired_q4_anon_ids": sorted(r["anon_id"] for r in pair_rows),
    }

    # Build PRIVATE answer map (scoring-side ONLY; never touched by runner or agy).
    private_map = {
        "seed": GLOBAL_SEED,
        "dataset_repo": DATASET_REPO,
        "frozen_revision": DATASET_REVISION,
        "warning": "SCORING-SIDE ONLY. Never expose to model workspaces or runner prompts.",
        "stratification_summary": {
            "total_rows": 950,
            "role_counts": dict(role_counts),
            "unpaired_artifact_count": len(unpaired_artifacts),
            "paired_artifact_count": len(paired_artifacts),
            "clean_reference_count": len(clean_refs),
            "paired_generated_counterpart_count": len(paired_counterparts),
            "pilot": {
                "positive_unpaired_artifact": len(pilot_pos),
                "negative_clean_reference": len(pilot_neg),
                "positive_by_artifact_type": pilot_pos_strata,
            },
            "formal_batch1": {
                "positive_artifact": len(batch1_pos),
                "negative_clean_reference": len(batch1_neg),
                "positive_by_stratum": batch1_pos_strata,
            },
            "formal_rest": {
                "positive_artifact": len(rest_pos),
                "negative_clean_reference": len(rest_neg),
            },
            "paired_q4": {
                "pairs": 119,
                "rows": 238,
            },
        },
        "by_anon_id": {
            r["anon_id"]: {
                "anon_id": r["anon_id"],
                "row_id": r["row_id"],
                "image_role": r["image_role"],
                "has_pair": r["has_pair"],
                "pair_id": r["pair_id"],
                "artifact_type": r["artifact_type"],
                "q1_answer": r["q1_answer"],
                "q4_answer": r["q4_answer"],
                "image_sha256": r["image_sha256"],
                "q1_split": (
                    "pilot" if r["row_id"] in pilot_ids
                    else "formal_batch1" if r["row_id"] in batch1_ids
                    else "formal_rest" if r["row_id"] in rest_ids
                    else None
                ),
                "in_paired_q4": r["row_id"] in pair_ids,
            }
            for r in sorted(all_rows, key=lambda x: x["anon_id"])
        },
    }

    dataset_freeze = {
        **hf_meta,
        "seed": GLOBAL_SEED,
        "rows_total": len(all_rows),
        "role_counts": dict(role_counts),
        "unpaired_artifact_count": len(unpaired_artifacts),
        "paired_artifact_count": len(paired_artifacts),
        "q1_eligible_total": 831,
        "paired_q4_pairs": 119,
        "official_q1_system_prompt_sha256": sha256_text(official_q1_system_prompt),
        "official_q1_prompt_sha256": sha256_text(official_q1_prompt),
        "all_rows_digest_sha256": sha256_text(
            "\n".join(
                f"{r['row_id']}|{r['image_sha256']}|{r['system_prompt_sha256']}|{r['q1_prompt_sha256']}|{r['q4_prompt_sha256']}"
                for r in sorted(all_rows, key=lambda x: x["row_id"])
            )
        ),
        "stratification_summary": private_map["stratification_summary"],
    }

    write_json(data_dir / "dataset_freeze.json", dataset_freeze)
    write_json(data_dir / "split_manifest_public.json", public_manifest)
    write_json(private_dir / "answer_map.json", private_map)

    print("Dataset frozen and verified successfully.")
    print(f"  Revision: {DATASET_REVISION}")
    print(f"  All-rows digest: {dataset_freeze['all_rows_digest_sha256']}")
    print(f"  Pilot strata (pos=8, neg=8): {pilot_pos_strata}")
    print(f"  Batch1 strata (pos=50, neg=50): {len(batch1_pos)} pos, {len(batch1_neg)} neg")
    print(f"  Rest (pos=417, neg=298): {len(rest_pos)} pos, {len(rest_neg)} neg")
    print(f"  Pilot crops exported: {len(pilot_crop_meta)}")


if __name__ == "__main__":
    main()
