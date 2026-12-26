"""Offline Q1/Q4 scoring, stratified paired bootstrap (10,000 resamples), and error-flip analysis."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from common import ARM_LABELS, ARMS, EXPERIMENT_ROOT, GLOBAL_SEED, normalize_answer, write_json


def _is_valid_q1_pred(rec: Mapping[str, Any] | None) -> str | None:
    if not rec or not rec.get("is_valid"):
        return None
    return normalize_answer(rec.get("final_answer"), "q1")


def _is_valid_q4_pred(rec: Mapping[str, Any] | None) -> str | None:
    if not rec or not rec.get("is_valid"):
        return None
    return normalize_answer(rec.get("final_answer"), "q4")


def compute_q1_arm_metrics(
    records_by_anon: Mapping[str, Mapping[str, Any]],
    labels_by_anon: Mapping[str, Mapping[str, Any]],
    anon_ids: Sequence[str],
) -> dict[str, Any]:
    """Compute Q1 metrics matching spec Section 5 exactly:
    - Primary: balanced accuracy = 0.5 * (artifact_recall + real_correct_rate)
    - Invalid answers count as 0 in their category accuracy.
    - Real false positive rate = explicit 'yes' among clean_reference images (invalid NOT counted as FP).
    """
    pos_ids = [aid for aid in anon_ids if labels_by_anon[aid]["q1_answer"] == "yes"]
    neg_ids = [aid for aid in anon_ids if labels_by_anon[aid]["q1_answer"] == "no"]
    if len(pos_ids) + len(neg_ids) != len(anon_ids):
        raise ValueError("All anon_ids in Q1 evaluation must have q1_answer in {'yes', 'no'}")

    pos_correct = 0
    pos_invalid = 0
    for aid in pos_ids:
        pred = _is_valid_q1_pred(records_by_anon.get(aid))
        if pred is None:
            pos_invalid += 1
        elif pred == "yes":
            pos_correct += 1

    neg_correct = 0
    neg_fp_yes = 0
    neg_invalid = 0
    for aid in neg_ids:
        pred = _is_valid_q1_pred(records_by_anon.get(aid))
        if pred is None:
            neg_invalid += 1
        elif pred == "no":
            neg_correct += 1
        elif pred == "yes":
            neg_fp_yes += 1

    total = len(anon_ids)
    pos_n = len(pos_ids)
    neg_n = len(neg_ids)
    invalid_n = pos_invalid + neg_invalid
    total_correct = pos_correct + neg_correct

    pos_acc = (pos_correct / pos_n) if pos_n else None
    neg_acc = (neg_correct / neg_n) if neg_n else None
    bal_acc = (0.5 * (pos_acc + neg_acc)) if (pos_acc is not None and neg_acc is not None) else None
    overall_acc = (total_correct / total) if total else None
    real_fpr = (neg_fp_yes / neg_n) if neg_n else None
    invalid_rate = (invalid_n / total) if total else None

    durations = [
        float(records_by_anon[aid]["duration_seconds"])
        for aid in anon_ids
        if aid in records_by_anon and isinstance(records_by_anon[aid].get("duration_seconds"), (int, float))
    ]
    token_fields = ("input_tokens", "output_tokens", "thinking_tokens", "cache_read_tokens", "total_tokens")
    token_stats: dict[str, Any] = {}
    for tf in token_fields:
        vals = [
            int(records_by_anon[aid]["usage"][tf])
            for aid in anon_ids
            if aid in records_by_anon
            and isinstance(records_by_anon[aid].get("usage"), Mapping)
            and isinstance(records_by_anon[aid]["usage"].get(tf), (int, float))
        ]
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            token_stats[tf] = {
                "n": len(vals),
                "sum": int(arr.sum()),
                "mean": round(float(arr.mean()), 2),
                "median": round(float(np.median(arr)), 2),
                "p95": round(float(np.percentile(arr, 95)), 2),
            }

    return {
        "total": total,
        "artifact_total": pos_n,
        "artifact_correct": pos_correct,
        "artifact_invalid": pos_invalid,
        "artifact_recall": pos_acc,
        "real_total": neg_n,
        "real_correct": neg_correct,
        "real_explicit_yes_fp": neg_fp_yes,
        "real_invalid": neg_invalid,
        "real_correct_rate": neg_acc,
        "real_false_positive_rate": real_fpr,
        "balanced_accuracy": bal_acc,
        "overall_accuracy": overall_acc,
        "invalid_count": invalid_n,
        "invalid_rate": invalid_rate,
        "latency_seconds": {
            "n": len(durations),
            "mean": round(float(np.mean(durations)), 3) if durations else None,
            "median": round(float(np.median(durations)), 3) if durations else None,
            "p95": round(float(np.percentile(durations, 95)), 3) if durations else None,
            "min": round(float(np.min(durations)), 3) if durations else None,
            "max": round(float(np.max(durations)), 3) if durations else None,
        },
        "usage_tokens": token_stats,
    }


def stratified_paired_bootstrap_q1(
    by_arm: Mapping[str, Mapping[str, Mapping[str, Any]]],
    labels_by_anon: Mapping[str, Mapping[str, Any]],
    anon_ids: Sequence[str],
    *,
    n_resamples: int = 10_000,
    seed: int = GLOBAL_SEED,
) -> dict[str, Any]:
    """Stratified paired bootstrap resampling identical images across A, B, C (pos & neg strata)."""
    pos_ids = sorted(aid for aid in anon_ids if labels_by_anon[aid]["q1_answer"] == "yes")
    neg_ids = sorted(aid for aid in anon_ids if labels_by_anon[aid]["q1_answer"] == "no")
    n_pos, n_neg = len(pos_ids), len(neg_ids)

    pos_corr: dict[str, np.ndarray] = {}
    neg_corr: dict[str, np.ndarray] = {}
    neg_fp: dict[str, np.ndarray] = {}

    for arm in ARMS:
        recs = by_arm.get(arm, {})
        pos_corr[arm] = np.array(
            [1.0 if _is_valid_q1_pred(recs.get(aid)) == "yes" else 0.0 for aid in pos_ids],
            dtype=np.float64,
        )
        neg_corr[arm] = np.array(
            [1.0 if _is_valid_q1_pred(recs.get(aid)) == "no" else 0.0 for aid in neg_ids],
            dtype=np.float64,
        )
        neg_fp[arm] = np.array(
            [1.0 if _is_valid_q1_pred(recs.get(aid)) == "yes" else 0.0 for aid in neg_ids],
            dtype=np.float64,
        )

    rng = np.random.default_rng(seed)
    idx_pos = rng.integers(0, n_pos, size=(n_resamples, n_pos))
    idx_neg = rng.integers(0, n_neg, size=(n_resamples, n_neg))

    bal_samples: dict[str, np.ndarray] = {}
    rec_samples: dict[str, np.ndarray] = {}
    fpr_samples: dict[str, np.ndarray] = {}
    for arm in ARMS:
        rec_s = pos_corr[arm][idx_pos].mean(axis=1)
        neg_s = neg_corr[arm][idx_neg].mean(axis=1)
        fpr_s = neg_fp[arm][idx_neg].mean(axis=1)
        rec_samples[arm] = rec_s
        bal_samples[arm] = 0.5 * (rec_s + neg_s)
        fpr_samples[arm] = fpr_s

    def _summarize(point_a: float, point_b: float, boot_a: np.ndarray, boot_b: np.ndarray) -> dict[str, float]:
        diff = boot_a - boot_b
        lo, hi = np.percentile(diff, [2.5, 97.5])
        return {
            "point_diff": round(float(point_a - point_b), 6),
            "ci95_low": round(float(lo), 6),
            "ci95_high": round(float(hi), 6),
            "ci95_excludes_zero_positive": bool(lo > 0.0),
        }

    point_bal = {arm: float(0.5 * (pos_corr[arm].mean() + neg_corr[arm].mean())) for arm in ARMS}
    point_rec = {arm: float(pos_corr[arm].mean()) for arm in ARMS}
    point_fpr = {arm: float(neg_fp[arm].mean()) for arm in ARMS}

    contrasts = {}
    for lhs, rhs in (("C", "A"), ("C", "B"), ("B", "A")):
        key = f"{lhs}_minus_{rhs}"
        contrasts[key] = {
            "balanced_accuracy": _summarize(point_bal[lhs], point_bal[rhs], bal_samples[lhs], bal_samples[rhs]),
            "artifact_recall": _summarize(point_rec[lhs], point_rec[rhs], rec_samples[lhs], rec_samples[rhs]),
            "real_false_positive_rate": _summarize(point_fpr[lhs], point_fpr[rhs], fpr_samples[lhs], fpr_samples[rhs]),
        }

    # Gatekeeping rule per Section 5: test C-A first; only confirm C-B if C-A lower CI > 0.
    c_minus_a_sig = contrasts["C_minus_A"]["balanced_accuracy"]["ci95_excludes_zero_positive"]
    c_minus_b_sig = c_minus_a_sig and contrasts["C_minus_B"]["balanced_accuracy"]["ci95_excludes_zero_positive"]

    return {
        "n_resamples": n_resamples,
        "seed": seed,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "contrasts": contrasts,
        "gatekeeping": {
            "C_minus_A_lower_gt_0": c_minus_a_sig,
            "C_minus_B_confirmed_after_gate": c_minus_b_sig,
        },
    }


def compute_q4_paired_metrics(
    by_arm: Mapping[str, Mapping[str, Mapping[str, Any]]],
    labels_by_anon: Mapping[str, Mapping[str, Any]],
    *,
    n_resamples: int = 10_000,
    seed: int = GLOBAL_SEED,
) -> dict[str, Any]:
    """Compute Q4 paired both-sides-correct rate (119 pairs denominator, pair-level bootstrap)."""
    pairs: dict[str, dict[str, str]] = {}
    for aid, meta in labels_by_anon.items():
        pid = meta.get("pair_id")
        if not pid:
            continue
        role = meta["image_role"]
        pairs.setdefault(pid, {})[role] = aid

    pair_ids = sorted(
        pid for pid, members in pairs.items()
        if "artifact" in members and "paired_generated_counterpart" in members
    )
    n_pairs = len(pair_ids)
    per_arm: dict[str, Any] = {}
    vectors: dict[str, np.ndarray] = {}

    for arm in ARMS:
        recs = by_arm.get(arm, {})
        both_ok = []
        art_ok_n = 0
        ref_ok_n = 0
        for pid in pair_ids:
            art_aid = pairs[pid]["artifact"]
            ref_aid = pairs[pid]["paired_generated_counterpart"]
            art_pred = _is_valid_q4_pred(recs.get(art_aid))
            ref_pred = _is_valid_q4_pred(recs.get(ref_aid))
            art_gold = labels_by_anon[art_aid]["q4_answer"]
            ref_gold = labels_by_anon[ref_aid]["q4_answer"]  # 'E'
            a_ok = art_pred == art_gold
            r_ok = ref_pred == ref_gold
            art_ok_n += int(a_ok)
            ref_ok_n += int(r_ok)
            both_ok.append(1.0 if (a_ok and r_ok) else 0.0)
        vec = np.asarray(both_ok, dtype=np.float64)
        vectors[arm] = vec
        per_arm[arm] = {
            "pairs_total": n_pairs,
            "both_sides_correct": int(vec.sum()),
            "both_sides_rate": float(vec.mean()) if n_pairs else None,
            "artifact_side_correct": art_ok_n,
            "reference_side_correct": ref_ok_n,
        }

    contrasts = {}
    if n_pairs > 0:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n_pairs, size=(n_resamples, n_pairs))
        for lhs, rhs in (("C", "A"), ("C", "B"), ("B", "A")):
            diff = vectors[lhs][idx].mean(axis=1) - vectors[rhs][idx].mean(axis=1)
            lo, hi = np.percentile(diff, [2.5, 97.5])
            contrasts[f"{lhs}_minus_{rhs}"] = {
                "point_diff": round(float(vectors[lhs].mean() - vectors[rhs].mean()), 6),
                "ci95_low": round(float(lo), 6),
                "ci95_high": round(float(hi), 6),
            }
    return {"pairs_total": n_pairs, "per_arm": per_arm, "contrasts": contrasts}


def evaluate_q1_predictions(
    prediction_records: Sequence[Mapping[str, Any]],
    labels_by_anon: Mapping[str, Mapping[str, Any]],
    anon_ids: Sequence[str],
    *,
    n_resamples: int = 10_000,
    seed: int = GLOBAL_SEED,
) -> dict[str, Any]:
    """Align records by (arm, anon_id), score all three arms, run bootstrap, and list flip cases."""
    by_arm: dict[str, dict[str, Mapping[str, Any]]] = {arm: {} for arm in ARMS}
    for rec in prediction_records:
        arm = rec["arm"]
        aid = rec["anon_id"]
        if arm not in by_arm:
            raise ValueError(f"Unknown arm in predictions: {arm}")
        if aid in by_arm[arm]:
            raise ValueError(f"Duplicate prediction for ({arm}, {aid})")
        by_arm[arm][aid] = rec

    # Verify strict 1-to-1 alignment across all 3 arms for every anon_id.
    expected_set = set(anon_ids)
    alignment_check = {}
    for arm in ARMS:
        actual_set = set(by_arm[arm].keys())
        alignment_check[arm] = {
            "expected": len(expected_set),
            "actual": len(actual_set),
            "missing": sorted(expected_set - actual_set),
            "extra": sorted(actual_set - expected_set),
        }

    arm_metrics = {
        arm: {
            "arm_label": ARM_LABELS[arm],
            **compute_q1_arm_metrics(by_arm[arm], labels_by_anon, anon_ids),
        }
        for arm in ARMS
    }

    bootstrap = stratified_paired_bootstrap_q1(
        by_arm, labels_by_anon, anon_ids, n_resamples=n_resamples, seed=seed
    )

    # Per-image alignment table & flip cases (A wrong -> C right; A right -> C wrong).
    per_image: list[dict[str, Any]] = []
    a_wrong_c_right: list[dict[str, Any]] = []
    a_right_c_wrong: list[dict[str, Any]] = []
    error_cases: list[dict[str, Any]] = []

    for aid in anon_ids:
        meta = labels_by_anon[aid]
        gold = meta["q1_answer"]
        row_summary: dict[str, Any] = {
            "anon_id": aid,
            "image_role": meta["image_role"],
            "artifact_type": meta["artifact_type"],
            "gold_q1": gold,
            "arms": {},
        }
        for arm in ARMS:
            rec = by_arm[arm].get(aid)
            pred = _is_valid_q1_pred(rec)
            ok = pred == gold
            row_summary["arms"][arm] = {
                "pred": pred,
                "correct": ok,
                "is_valid": bool(rec and rec.get("is_valid")),
                "failure_reason": rec.get("failure_reason") if rec else "missing_record",
                "observed_windows": list(rec.get("observed_windows") or []) if rec else [],
                "sequential_verified": bool(rec and rec.get("sequential_verified")),
                "duration_seconds": rec.get("duration_seconds") if rec else None,
                "chosen_reason": rec.get("chosen_reason") if rec else None,
            }
        per_image.append(row_summary)

        a_ok = row_summary["arms"]["A"]["correct"]
        b_ok = row_summary["arms"]["B"]["correct"]
        c_ok = row_summary["arms"]["C"]["correct"]
        if (not a_ok) and c_ok:
            a_wrong_c_right.append({
                "anon_id": aid,
                "image_role": meta["image_role"],
                "artifact_type": meta["artifact_type"],
                "gold_q1": gold,
                "a_pred": row_summary["arms"]["A"]["pred"],
                "c_pred": row_summary["arms"]["C"]["pred"],
                "c_observed_windows": row_summary["arms"]["C"]["observed_windows"],
                "b_correct": b_ok,
                "b_observed_windows": row_summary["arms"]["B"]["observed_windows"],
            })
        elif a_ok and (not c_ok):
            a_right_c_wrong.append({
                "anon_id": aid,
                "image_role": meta["image_role"],
                "artifact_type": meta["artifact_type"],
                "gold_q1": gold,
                "a_pred": row_summary["arms"]["A"]["pred"],
                "c_pred": row_summary["arms"]["C"]["pred"],
                "c_observed_windows": row_summary["arms"]["C"]["observed_windows"],
                "b_correct": b_ok,
                "b_observed_windows": row_summary["arms"]["B"]["observed_windows"],
            })
        if not (a_ok and b_ok and c_ok):
            error_cases.append(row_summary)

    # Check session independence (every single run must have a unique conversation_id_sha256).
    all_sessions = [rec.get("session_sha256") for rec in prediction_records if rec.get("session_sha256")]
    unique_sessions = len(set(all_sessions))

    return {
        "alignment_check": alignment_check,
        "session_independence": {
            "total_records": len(prediction_records),
            "sessions_recorded": len(all_sessions),
            "unique_sessions": unique_sessions,
            "all_unique": len(all_sessions) == unique_sessions == len(prediction_records),
        },
        "arm_metrics": arm_metrics,
        "bootstrap": bootstrap,
        "flips": {
            "A_wrong_C_right_count": len(a_wrong_c_right),
            "A_wrong_C_right": a_wrong_c_right,
            "A_right_C_wrong_count": len(a_right_c_wrong),
            "A_right_C_wrong": a_right_c_wrong,
        },
        "error_cases_count": len(error_cases),
        "error_cases": error_cases,
        "per_image": per_image,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score SalArt-VQA Pilot predictions offline.")
    parser.add_argument("--exp-dir", type=Path, default=EXPERIMENT_ROOT)
    parser.add_argument("--predictions", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--resamples", type=int, default=10_000)
    args = parser.parse_args()

    exp_dir = args.exp_dir.resolve()
    pred_path = args.predictions or (exp_dir / "output" / "pilot_predictions.jsonl")
    out_path = args.out or (exp_dir / "output" / "pilot_metrics.json")

    public_manifest = json.loads((exp_dir / "data" / "split_manifest_public.json").read_text(encoding="utf-8"))
    private_map = json.loads((exp_dir / "data" / "private" / "answer_map.json").read_text(encoding="utf-8"))

    pilot_anon_ids = [item["anon_id"] for item in public_manifest["pilot"]]
    records = [
        json.loads(line)
        for line in pred_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    report = evaluate_q1_predictions(
        records,
        private_map["by_anon_id"],
        pilot_anon_ids,
        n_resamples=args.resamples,
        seed=GLOBAL_SEED,
    )
    write_json(out_path, report)
    print(f"Scored {len(records)} records across {len(pilot_anon_ids)} images -> {out_path}")
    for arm in ARMS:
        m = report["arm_metrics"][arm]
        print(
            f"  {m['arm_label']}: bal_acc={m['balanced_accuracy']:.4f}, "
            f"acc={m['overall_accuracy']:.4f}, recall={m['artifact_recall']:.4f}, "
            f"real_FPR={m['real_false_positive_rate']:.4f}, invalid={m['invalid_count']}/{m['total']}, "
            f"med_lat={m['latency_seconds']['median']}s"
        )


if __name__ == "__main__":
    main()
