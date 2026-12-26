"""Freeze full Q1-Q4 dataset metadata, verify 100-image hash, audit 32 reused Q1 records, and export immutable Pilot assets."""
from __future__ import annotations

import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import random
import sys
from typing import Any

import duckdb
from huggingface_hub import hf_hub_download
from PIL import Image

PARENT_SCRIPTS = Path(__file__).resolve().parent.parent.parent / "scripts"
if str(PARENT_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(PARENT_SCRIPTS))

from crops import export_full_and_nine_crops

from ac4_common import (
    AC4_ARM_LABELS,
    DATASET_REPO,
    DATASET_REVISION,
    DATASET_TAG,
    DEFAULT_WORKSPACE_STORE,
    EXPECTED_CLI_SHA256,
    EXPECTED_CLI_VERSION,
    EXPECTED_STAGE2_100_SHA256,
    GLOBAL_SEED,
    MODEL_ID,
    PARENT_EXP_ROOT,
    QUESTIONS,
    RUN_ROOT,
    sha256_bytes,
    sha256_file,
    sha256_text,
    write_json,
)


def _ac4_sort_key(anon_id: str) -> str:
    return sha256_text(f"{GLOBAL_SEED}|AC4|{anon_id}")


def compute_stage2_100_split(by_anon: dict[str, dict[str, Any]], pilot_anons: set[str]) -> tuple[list[str], list[str], dict[str, Any]]:
    """Reproduce the exact 100-image Stage 2 sample and verify its SHA256 against the task spec."""
    sha_counts = Counter(v["image_sha256"] for v in by_anon.values())
    dup_shas = {s for s, c in sha_counts.items() if c > 1}
    dup_pair_ids = {
        v["pair_id"]
        for v in by_anon.values()
        if v["image_sha256"] in dup_shas and v["pair_id"] is not None
    }
    excluded_dup = {
        a
        for a, v in by_anon.items()
        if v["image_sha256"] in dup_shas or (v["pair_id"] is not None and v["pair_id"] in dup_pair_ids)
    }
    if len(excluded_dup) != 10:
        raise RuntimeError(f"Expected 10 duplicate-linked rows held in rest, got {len(excluded_dup)}")

    elig = {
        a: v
        for a, v in by_anon.items()
        if a not in pilot_anons and a not in excluded_dup
    }

    unpaired_targets = {
        "anatomy_anomaly": 12,
        "topology_anomaly": 9,
        "count_anomaly": 3,
        "local_render_structure_anomaly": 3,
        "plausibility_anomaly": 3,
    }
    paired_targets = {
        "anatomy_anomaly": 1,
        "topology_anomaly": 3,
        "count_anomaly": 11,
        "local_render_structure_anomaly": 5,
        "plausibility_anomaly": 0,
    }

    sel_unpaired: list[str] = []
    for atype, n in unpaired_targets.items():
        cands = sorted(
            [a for a, v in elig.items() if v["image_role"] == "artifact" and not v["has_pair"] and v["artifact_type"] == atype],
            key=_ac4_sort_key,
        )
        if len(cands) < n:
            raise RuntimeError(f"Not enough unpaired {atype}: need {n}, have {len(cands)}")
        sel_unpaired.extend(cands[:n])

    sel_paired_art: list[str] = []
    for atype, n in paired_targets.items():
        if n == 0:
            continue
        cands = sorted(
            [a for a, v in elig.items() if v["image_role"] == "artifact" and v["has_pair"] and v["artifact_type"] == atype],
            key=_ac4_sort_key,
        )
        if len(cands) < n:
            raise RuntimeError(f"Not enough paired {atype}: need {n}, have {len(cands)}")
        sel_paired_art.extend(cands[:n])

    sel_pair_ids = {elig[a]["pair_id"] for a in sel_paired_art}
    assert len(sel_pair_ids) == 20
    sel_counterparts = sorted(
        [a for a, v in elig.items() if v["image_role"] == "paired_generated_counterpart" and v["pair_id"] in sel_pair_ids],
        key=_ac4_sort_key,
    )
    assert len(sel_counterparts) == 20

    sel_real = sorted(
        [a for a, v in elig.items() if v["image_role"] == "clean_reference"],
        key=_ac4_sort_key,
    )[:30]
    assert len(sel_real) == 30

    stage2_sorted = sorted(sel_unpaired + sel_paired_art + sel_counterparts + sel_real)
    assert len(stage2_sorted) == 100
    stage2_sha = sha256_text("\n".join(stage2_sorted))
    if stage2_sha != EXPECTED_STAGE2_100_SHA256:
        raise RuntimeError(
            f"Stage 2 100-image SHA256 mismatch! expected={EXPECTED_STAGE2_100_SHA256}, actual={stage2_sha}"
        )

    stage2_set = set(stage2_sorted)
    rest_sorted = sorted(a for a in by_anon.keys() if a not in pilot_anons and a not in stage2_set)
    assert len(rest_sorted) == 834

    # Verify zero shared image_sha256 and zero shared non-null pair_id between Stage 2 and Stage 3 (rest).
    s2_img_shas = {by_anon[a]["image_sha256"] for a in stage2_sorted}
    rest_img_shas = {by_anon[a]["image_sha256"] for a in rest_sorted}
    if s2_img_shas & rest_img_shas:
        raise RuntimeError("Stage 2 and Stage 3 share an image_sha256!")
    s2_pids = {by_anon[a]["pair_id"] for a in stage2_sorted if by_anon[a]["pair_id"] is not None}
    rest_pids = {by_anon[a]["pair_id"] for a in rest_sorted if by_anon[a]["pair_id"] is not None}
    if s2_pids & rest_pids:
        raise RuntimeError("Stage 2 and Stage 3 share a pair_id!")

    meta = {
        "stage2_100_sha256": stage2_sha,
        "expected_sha256_matched": True,
        "duplicate_image_shas_count": len(dup_shas),
        "duplicate_linked_rows_held_in_rest": sorted(excluded_dup),
        "stage2_counts": {
            "unpaired_artifact": len(sel_unpaired),
            "paired_artifact": len(sel_paired_art),
            "paired_generated_counterpart": len(sel_counterparts),
            "clean_reference": len(sel_real),
            "total": len(stage2_sorted),
            "pairs": len(sel_pair_ids),
        },
        "stage3_rest_counts": {
            "artifact": sum(1 for a in rest_sorted if by_anon[a]["image_role"] == "artifact"),
            "clean_reference": sum(1 for a in rest_sorted if by_anon[a]["image_role"] == "clean_reference"),
            "paired_generated_counterpart": sum(1 for a in rest_sorted if by_anon[a]["image_role"] == "paired_generated_counterpart"),
            "total": len(rest_sorted),
        },
    }
    return stage2_sorted, rest_sorted, meta


def build_balanced_ac_schedule(
    anon_ids_ordered: list[str],
    questions_by_anon: dict[str, list[str]],
    *,
    stage_tag: str,
) -> list[dict[str, Any]]:
    """Build deterministic adjacent A/C serial schedule with exact 50/50 A-first vs C-first balance."""
    pairs: list[tuple[str, str]] = []
    for aid in anon_ids_ordered:
        for q in questions_by_anon[aid]:
            pairs.append((aid, q))

    n = len(pairs)
    half = n // 2
    orders = [("A", "C")] * half + [("C", "A")] * (n - half)
    rng = random.Random(f"{GLOBAL_SEED}|ac4_balanced_arm_order|{stage_tag}")
    rng.shuffle(orders)

    schedule: list[dict[str, Any]] = []
    seq = 0
    for (aid, q), (first_arm, second_arm) in zip(pairs, orders):
        for arm in (first_arm, second_arm):
            seq += 1
            schedule.append({
                "execution_seq": seq,
                "anon_id": aid,
                "question_id": q,
                "arm": arm,
                "arm_label": AC4_ARM_LABELS[arm],
                "image_source": "q3_overlay_image" if q == "q3" else "image",
                "pair_arm_order": [first_arm, second_arm],
            })
    return schedule


def audit_reused_pilot_q1(
    pilot_anons: list[str],
    by_anon_full: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read-only verify the 32 existing A/C Q1 records from parent Pilot predictions."""
    old_pred_path = PARENT_EXP_ROOT / "output" / "pilot_predictions.jsonl"
    if not old_pred_path.exists():
        raise FileNotFoundError(f"Missing parent Pilot predictions: {old_pred_path}")

    raw_recs = [
        json.loads(line)
        for line in old_pred_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ac_recs = [r for r in raw_recs if r["arm"] in ("A", "C") and r["question_id"] == "q1"]
    pilot_set = set(pilot_anons)
    expected_keys = {(a, arm) for a in pilot_set for arm in ("A", "C")}
    actual_keys = {(r["anon_id"], r["arm"]) for r in ac_recs}
    if actual_keys != expected_keys or len(ac_recs) != 32:
        raise RuntimeError(f"Expected exactly 32 A/C Q1 Pilot records, got {len(ac_recs)}")

    seen_sessions: set[str] = set()
    reused_records: list[dict[str, Any]] = []
    index_entries: list[dict[str, Any]] = []

    for r in sorted(ac_recs, key=lambda x: (pilot_anons.index(x["anon_id"]), x["arm"])):
        aid = r["anon_id"]
        arm = r["arm"]
        row_meta = by_anon_full[aid]
        if r.get("cli_version") != EXPECTED_CLI_VERSION:
            raise RuntimeError(f"Reused Q1 CLI version mismatch on {r['run_id']}: {r.get('cli_version')}")
        if r.get("cli_sha256") != EXPECTED_CLI_SHA256:
            raise RuntimeError(f"Reused Q1 CLI sha256 mismatch on {r['run_id']}")
        if r.get("model") != MODEL_ID:
            raise RuntimeError(f"Reused Q1 model mismatch on {r['run_id']}: {r.get('model')}")
        if not r.get("is_valid") or not r.get("sequential_verified"):
            raise RuntimeError(f"Reused Q1 invalid or non-sequential on {r['run_id']}")
        sess = r.get("session_sha256")
        if not sess or sess in seen_sessions:
            raise RuntimeError(f"Duplicate or missing session_sha256 in reused Q1: {r['run_id']}")
        seen_sessions.add(sess)

        ev_path = PARENT_EXP_ROOT / r["event_log_relpath"]
        if not ev_path.exists():
            raise FileNotFoundError(f"Missing reused Q1 event log: {ev_path}")
        ev_sha = sha256_file(ev_path)

        reads = r.get("read_events") or []
        if arm == "A" and len(reads) != 1:
            raise RuntimeError(f"Reused Q1 Arm A read count != 1 on {r['run_id']}")
        if arm == "C" and (len(reads) != 3 or len(set(r.get("observed_windows") or [])) != 2):
            raise RuntimeError(f"Reused Q1 Arm C read compliance failed on {r['run_id']}")

        reused_entry = {
            **r,
            "arm_label": AC4_ARM_LABELS[arm],
            "source": "reused_pilot_q1",
            "source_predictions_relpath": "../output/pilot_predictions.jsonl",
            "source_event_log_relpath": f"../{r['event_log_relpath']}",
            "source_event_log_sha256": ev_sha,
            "image_source": "image",
            "source_image_sha256": row_meta["image_sha256"],
            "system_prompt_sha256": row_meta["system_prompt_sha256"],
            "question_prompt_sha256": row_meta["q1_prompt_sha256"],
        }
        reused_records.append(reused_entry)
        index_entries.append({
            "anon_id": aid,
            "question_id": "q1",
            "arm": arm,
            "original_run_id": r["run_id"],
            "session_sha256": sess,
            "model": r["model"],
            "cli_version": r["cli_version"],
            "cli_sha256": r["cli_sha256"],
            "config_sha256": r["config_sha256"],
            "prompt_sha256": r["prompt_sha256"],
            "source_event_log_relpath": f"../{r['event_log_relpath']}",
            "source_event_log_sha256": ev_sha,
            "observed_windows": r["observed_windows"],
            "is_valid": r["is_valid"],
            "sequential_verified": r["sequential_verified"],
            "final_answer": r["final_answer"],
            "duration_seconds": r["duration_seconds"],
            "wall_seconds": r.get("wall_seconds"),
            "usage": r.get("usage"),
        })

    audit_summary = {
        "source_file": "../output/pilot_predictions.jsonl",
        "source_file_sha256": sha256_file(old_pred_path),
        "reused_count": len(reused_records),
        "unique_sessions": len(seen_sessions),
        "cli_version": EXPECTED_CLI_VERSION,
        "cli_sha256": EXPECTED_CLI_SHA256,
        "model": MODEL_ID,
        "all_verified": True,
        "records": index_entries,
    }
    return reused_records, audit_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare AC4 full dataset freeze, 100-image split, and Pilot Q2-Q4 assets.")
    parser.add_argument("--run-dir", type=Path, default=RUN_ROOT)
    parser.add_argument("--workspace-store", type=Path, default=DEFAULT_WORKSPACE_STORE)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    ws_store = args.workspace_store.resolve()
    data_dir = run_dir / "data"
    private_dir = data_dir / "private"
    out_dir = run_dir / "output"
    data_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load parent freeze & existing Sxxxx mapping (read-only!).
    parent_freeze = json.loads((PARENT_EXP_ROOT / "data" / "dataset_freeze.json").read_text(encoding="utf-8"))
    parent_public = json.loads((PARENT_EXP_ROOT / "data" / "split_manifest_public.json").read_text(encoding="utf-8"))
    parent_private = json.loads((PARENT_EXP_ROOT / "data" / "private" / "answer_map.json").read_text(encoding="utf-8"))

    if parent_freeze["frozen_revision"] != DATASET_REVISION:
        raise RuntimeError("Parent freeze revision mismatch!")

    # 2. Verify all 5 HF shards SHA256 against frozen release.json.
    shard_paths: list[Path] = []
    verified_shards: list[dict[str, Any]] = []
    for shard in parent_freeze["shards"]:
        p = Path(hf_hub_download(DATASET_REPO, shard["path"], repo_type="dataset", revision=DATASET_REVISION))
        actual_sha = sha256_file(p)
        actual_bytes = p.stat().st_size
        if actual_sha != shard["sha256"] or actual_bytes != shard["bytes"]:
            raise RuntimeError(f"Shard SHA256 mismatch for {shard['path']}")
        shard_paths.append(p)
        verified_shards.append({**shard, "verified": True})

    # 3. Read all 950 rows with full Q1-Q4 fields via DuckDB.
    con = duckdb.connect()
    rows_raw = con.execute(
        """
        SELECT
            row_id, image_role, pair_id, artifact_type,
            image.bytes, q3_overlay_image.bytes,
            system_prompt,
            q1_prompt, q1_answer,
            q2_prompt, q2_options, q2_answer,
            q3_prompt, q3_boxes, q3_answer,
            q4_prompt, q4_options, q4_answer
        FROM read_parquet(?)
        ORDER BY row_id
        """,
        [[p.as_posix() for p in shard_paths]],
    ).fetchall()
    assert len(rows_raw) == 950

    row_id_to_anon = {v["row_id"]: a for a, v in parent_private["by_anon_id"].items()}
    pilot_anons_ordered = [item["anon_id"] for item in parent_public["pilot"]]
    pilot_set = set(pilot_anons_ordered)

    by_anon_full: dict[str, dict[str, Any]] = {}
    pilot_raw_images: dict[str, tuple[bytes, bytes]] = {}
    pilot_prompts_by_anon: dict[str, dict[str, str]] = {}
    diff_q234_artifacts = 0
    null_q1_count = 0

    for (
        row_id, role, pair_id, atype,
        img_b, ov_b, sys_p,
        q1_p, q1_a, q2_p, q2_opts, q2_a,
        q3_p, q3_boxes, q3_a, q4_p, q4_opts, q4_a,
    ) in rows_raw:
        anon_id = row_id_to_anon[row_id]
        raw_img = bytes(img_b)
        raw_ov = bytes(ov_b)
        img_sha = sha256_bytes(raw_img)
        ov_sha = sha256_bytes(raw_ov)
        if img_sha != parent_private["by_anon_id"][anon_id]["image_sha256"]:
            raise RuntimeError(f"Image SHA256 drift for {anon_id} ({row_id})")
        if img_sha == ov_sha:
            raise RuntimeError(f"Unexpected identical image and q3_overlay_image for {anon_id}")

        with Image.open(BytesIO(raw_img)) as im:
            w, h = im.size
        with Image.open(BytesIO(raw_ov)) as ov:
            ow, oh = ov.size
        if (w, h) != (ow, oh):
            raise RuntimeError(f"Overlay size mismatch for {anon_id}: {(w, h)} vs {(ow, oh)}")

        if q1_a is None:
            null_q1_count += 1
        if role == "artifact" and not (q2_a == q3_a == q4_a):
            diff_q234_artifacts += 1

        by_anon_full[anon_id] = {
            "anon_id": anon_id,
            "row_id": row_id,
            "image_role": role,
            "has_pair": pair_id is not None,
            "pair_id": pair_id,
            "artifact_type": atype,
            "image_width": w,
            "image_height": h,
            "image_sha256": img_sha,
            "q3_overlay_sha256": ov_sha,
            "system_prompt_sha256": sha256_text(sys_p),
            "q1_prompt_sha256": sha256_text(q1_p) if q1_p is not None else None,
            "q2_prompt_sha256": sha256_text(q2_p),
            "q3_prompt_sha256": sha256_text(q3_p),
            "q4_prompt_sha256": sha256_text(q4_p),
            "q1_answer": q1_a,
            "q2_answer": q2_a,
            "q2_options": dict(q2_opts),
            "q3_answer": q3_a,
            "q3_boxes": {k: dict(v) for k, v in q3_boxes.items()} if q3_boxes else {},
            "q4_answer": q4_a,
            "q4_options": dict(q4_opts),
        }

        if anon_id in pilot_set:
            pilot_raw_images[anon_id] = (raw_img, raw_ov)
            pilot_prompts_by_anon[anon_id] = {
                "system_prompt": sys_p,
                "q1_prompt": q1_p,
                "q2_prompt": q2_p,
                "q3_prompt": q3_p,
                "q4_prompt": q4_p,
            }

    assert null_q1_count == 119
    assert diff_q234_artifacts == 13

    # 4. Compute & verify exact Stage 2 (100 images) and Stage 3 (834 images) splits.
    stage2_sorted, rest_sorted, split_meta = compute_stage2_100_split(by_anon_full, pilot_set)
    stage2_set = set(stage2_sorted)
    for aid, info in by_anon_full.items():
        info["ac4_stage"] = "pilot_16" if aid in pilot_set else ("stage2_100" if aid in stage2_set else "stage3_834")

    # 5. Export IMMUTABLE lossless Pilot original + q3_overlay images & 9-crops to persistent store (NEVER deleted!).
    canonical_root = ws_store / "canonical_assets"
    pilot_assets_meta: dict[str, dict[str, Any]] = {}
    for aid in pilot_anons_ordered:
        raw_img, raw_ov = pilot_raw_images[aid]
        orig_dir = canonical_root / aid / "orig"
        ov_dir = canonical_root / aid / "q3_overlay"
        orig_meta = export_full_and_nine_crops(raw_img, orig_dir, prefix=f"{aid}_orig")
        ov_meta = export_full_and_nine_crops(raw_ov, ov_dir, prefix=f"{aid}_q3ov")
        if orig_meta["full_sha256"] == ov_meta["full_sha256"]:
            raise RuntimeError(f"Exported orig and q3_overlay PNGs identical for {aid}")
        pilot_assets_meta[aid] = {
            "anon_id": aid,
            "width": orig_meta["width"],
            "height": orig_meta["height"],
            "crop_width": orig_meta["crop_width"],
            "crop_height": orig_meta["crop_height"],
            "image": {
                "raw_sha256": orig_meta["raw_bytes_sha256"],
                "full_png_sha256": orig_meta["full_sha256"],
                "window_sha256": {k: v["sha256"] for k, v in orig_meta["windows"].items()},
            },
            "q3_overlay_image": {
                "raw_sha256": ov_meta["raw_bytes_sha256"],
                "full_png_sha256": ov_meta["full_sha256"],
                "window_sha256": {k: v["sha256"] for k, v in ov_meta["windows"].items()},
            },
        }

    # 6. Audit the 32 existing Pilot A/C Q1 records (read-only).
    _, reused_audit = audit_reused_pilot_q1(pilot_anons_ordered, by_anon_full)
    write_json(out_dir / "pilot_q1_reused_index.json", reused_audit)

    # 7. Build Stage 1 (96 new Q2-Q4 sessions) balanced schedule.
    pilot_q234_schedule = build_balanced_ac_schedule(
        pilot_anons_ordered,
        {aid: ["q2", "q3", "q4"] for aid in pilot_anons_ordered},
        stage_tag="pilot_16_q234",
    )
    assert len(pilot_q234_schedule) == 96
    a_first = sum(1 for i in range(0, len(pilot_q234_schedule), 2) if pilot_q234_schedule[i]["arm"] == "A")
    c_first = sum(1 for i in range(0, len(pilot_q234_schedule), 2) if pilot_q234_schedule[i]["arm"] == "C")
    assert a_first == 24 and c_first == 24

    # 8. Write PUBLIC manifests (ZERO labels, ZERO image_role, ZERO pair_id, ZERO artifact_type, ZERO row_id!).
    public_pilot_prompts = {
        aid: {
            "system_prompt": pilot_prompts_by_anon[aid]["system_prompt"],
            "q1_prompt": pilot_prompts_by_anon[aid]["q1_prompt"],
            "q2_prompt": pilot_prompts_by_anon[aid]["q2_prompt"],
            "q3_prompt": pilot_prompts_by_anon[aid]["q3_prompt"],
            "q4_prompt": pilot_prompts_by_anon[aid]["q4_prompt"],
            "system_prompt_sha256": by_anon_full[aid]["system_prompt_sha256"],
            "q1_prompt_sha256": by_anon_full[aid]["q1_prompt_sha256"],
            "q2_prompt_sha256": by_anon_full[aid]["q2_prompt_sha256"],
            "q3_prompt_sha256": by_anon_full[aid]["q3_prompt_sha256"],
            "q4_prompt_sha256": by_anon_full[aid]["q4_prompt_sha256"],
        }
        for aid in pilot_anons_ordered
    }

    split_manifest_public = {
        "seed": GLOBAL_SEED,
        "dataset_repo": DATASET_REPO,
        "frozen_revision": DATASET_REVISION,
        "stage2_100_sha256": split_meta["stage2_100_sha256"],
        "counts": {
            "pilot_16": 16,
            "stage2_100": 100,
            "stage3_834": 834,
            "total": 950,
        },
        "pilot_16_anon_ids": pilot_anons_ordered,
        "stage2_100_anon_ids": stage2_sorted,
        "stage3_834_anon_ids": rest_sorted,
        "pilot_assets": pilot_assets_meta,
    }

    pilot_schedule_public = {
        "stage": "stage1_pilot_16_q234_supplement",
        "seed": GLOBAL_SEED,
        "reused_q1_sessions": 32,
        "new_q234_sessions": len(pilot_q234_schedule),
        "merged_total_sessions": 128,
        "arm_order_balance": {"A_first_pairs": a_first, "C_first_pairs": c_first},
        "tasks": pilot_q234_schedule,
    }

    dataset_freeze = {
        "dataset_repo": DATASET_REPO,
        "dataset_tag": DATASET_TAG,
        "frozen_revision": DATASET_REVISION,
        "shards": verified_shards,
        "rows_total": 950,
        "null_q1_generated_counterparts": null_q1_count,
        "q1_eligible_rows": 950 - null_q1_count,
        "artifacts_with_differing_q234_answers": diff_q234_artifacts,
        "valid_question_slots_per_arm": 831 + 950 * 3,
        "valid_question_slots_two_arms": (831 + 950 * 3) * 2,
        "split_verification": split_meta,
    }

    private_answer_map = {
        "warning": "SCORING-SIDE ONLY. Never expose to model workspaces or runner prompts.",
        "seed": GLOBAL_SEED,
        "dataset_repo": DATASET_REPO,
        "frozen_revision": DATASET_REVISION,
        "rows_total": 950,
        "artifacts_with_differing_q234_answers": diff_q234_artifacts,
        "stage2_100_sha256": split_meta["stage2_100_sha256"],
        "by_anon_id": {k: by_anon_full[k] for k in sorted(by_anon_full.keys())},
    }

    write_json(data_dir / "ac4_dataset_freeze.json", dataset_freeze)
    write_json(data_dir / "ac4_split_manifest_public.json", split_manifest_public)
    write_json(data_dir / "ac4_pilot_prompts_public.json", public_pilot_prompts)
    write_json(data_dir / "ac4_pilot_schedule_public.json", pilot_schedule_public)
    write_json(private_dir / "ac4_answer_map.json", private_answer_map)

    print("AC4 preparation completed successfully.")
    print(f"  Stage 2 (100 images) SHA256 verified: {split_meta['stage2_100_sha256']}")
    print(f"  Artifacts with differing Q2-Q4 answers: {diff_q234_artifacts}")
    print(f"  Reused Pilot Q1 A/C records verified: {reused_audit['reused_count']} (unique sessions: {reused_audit['unique_sessions']})")
    print(f"  Stage 1 new Q2-Q4 schedule: {len(pilot_q234_schedule)} tasks (A-first={a_first}, C-first={c_first})")
    print(f"  Pilot canonical assets exported (orig + q3_overlay): {len(pilot_assets_meta)} images -> {canonical_root}")


if __name__ == "__main__":
    main()
