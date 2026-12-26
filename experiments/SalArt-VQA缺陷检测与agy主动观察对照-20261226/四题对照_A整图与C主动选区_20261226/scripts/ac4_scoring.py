"""Offline Q1-Q4 scoring, teacher-table metrics, connected-unit paired bootstrap, and Q1 GT-box coverage."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

PARENT_SCRIPTS = Path(__file__).resolve().parent.parent.parent / "scripts"
if str(PARENT_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(PARENT_SCRIPTS))

from crops import compute_nine_window_boxes

from ac4_common import (
    AC4_ARM_LABELS,
    AC4_ARMS,
    GLOBAL_SEED,
    QUESTIONS,
    RUN_ROOT,
    normalize_answer,
    write_json,
)


def _valid_pred(rec: Mapping[str, Any] | None, q: str) -> str | None:
    if not rec or not rec.get("is_valid"):
        return None
    return normalize_answer(rec.get("final_answer"), q)


def _box_intersection_area(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0
    return (ix1 - ix0) * (iy1 - iy0)


def compute_two_window_box_coverage(
    width: int,
    height: int,
    gt_box: Mapping[str, int],
    observed_windows: Sequence[int],
) -> dict[str, Any]:
    """Compute exact pixel union coverage ratio of GT box by C's observed windows."""
    bx = (int(gt_box["x1"]), int(gt_box["y1"]), int(gt_box["x2"]), int(gt_box["y2"]))
    b_area = max(0, bx[2] - bx[0]) * max(0, bx[3] - bx[1])
    if b_area <= 0 or not observed_windows:
        return {"gt_box_area": b_area, "covered_area": 0, "coverage_ratio": 0.0, "full_coverage": False, "any_overlap": False}

    boxes_by_id = {wb.window_id: (wb.x0, wb.y0, wb.x1, wb.y1) for wb in compute_nine_window_boxes(width, height)}
    win_rects = [boxes_by_id[int(w)] for w in observed_windows if int(w) in boxes_by_id]
    if not win_rects:
        return {"gt_box_area": b_area, "covered_area": 0, "coverage_ratio": 0.0, "full_coverage": False, "any_overlap": False}

    if len(win_rects) == 1:
        covered = _box_intersection_area(bx, win_rects[0])
    elif len(win_rects) == 2:
        w1, w2 = win_rects[0], win_rects[1]
        a1 = _box_intersection_area(bx, w1)
        a2 = _box_intersection_area(bx, w2)
        inter_w12 = (max(w1[0], w2[0]), max(w1[1], w2[1]), min(w1[2], w2[2]), min(w1[3], w2[3]))
        a12 = _box_intersection_area(bx, inter_w12) if (inter_w12[2] > inter_w12[0] and inter_w12[3] > inter_w12[1]) else 0
        covered = a1 + a2 - a12
    else:
        # Exact scanline fallback for >2 windows
        mask = np.zeros((bx[3] - bx[1], bx[2] - bx[0]), dtype=bool)
        for wr in win_rects:
            ix0, iy0 = max(bx[0], wr[0]) - bx[0], max(bx[1], wr[1]) - bx[1]
            ix1, iy1 = min(bx[2], wr[2]) - bx[0], min(bx[3], wr[3]) - bx[1]
            if ix1 > ix0 and iy1 > iy0:
                mask[iy0:iy1, ix0:ix1] = True
        covered = int(mask.sum())

    ratio = covered / b_area
    return {
        "gt_box_area": b_area,
        "covered_area": covered,
        "coverage_ratio": round(float(ratio), 6),
        "full_coverage": bool(covered == b_area),
        "ge_50pct": bool(ratio >= 0.5),
        "any_overlap": bool(covered > 0),
    }


def _connected_units(anon_ids: Sequence[str], labels_by_anon: Mapping[str, Mapping[str, Any]]) -> list[list[str]]:
    """Group anon_ids connected by identical image_sha256 or identical non-null pair_id."""
    parent = {a: a for a in anon_ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: str, y: str) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    by_sha: dict[str, str] = {}
    by_pair: dict[str, str] = {}
    for a in sorted(anon_ids):
        m = labels_by_anon[a]
        s = m.get("image_sha256")
        if s:
            if s in by_sha:
                union(a, by_sha[s])
            else:
                by_sha[s] = a
        pid = m.get("pair_id")
        if pid is not None:
            if pid in by_pair:
                union(a, by_pair[pid])
            else:
                by_pair[pid] = a

    comps: dict[str, list[str]] = defaultdict(list)
    for a in sorted(anon_ids):
        comps[find(a)].append(a)
    return [sorted(v) for _, v in sorted(comps.items())]


def _metric_binary_compare(
    ok_a: Mapping[str, bool],
    ok_c: Mapping[str, bool],
    ids: Sequence[str],
    labels_by_anon: Mapping[str, Mapping[str, Any]],
    *,
    stratify_by: str | None = None,
    n_resamples: int = 10_000,
    seed: int = GLOBAL_SEED,
) -> dict[str, Any]:
    """Compute A/C accuracy, delta (C-A), flip counts, and connected-unit paired 95% bootstrap CI."""
    n = len(ids)
    if n == 0:
        return {
            "total": 0,
            "A_correct": 0, "A_rate": None,
            "C_correct": 0, "C_rate": None,
            "diff_C_minus_A": None,
            "A_wrong_C_right": 0, "A_right_C_wrong": 0, "both_wrong": 0,
            "ci95_low": None, "ci95_high": None, "ci95_includes_zero": None,
        }

    a_corr = sum(1 for i in ids if ok_a[i])
    c_corr = sum(1 for i in ids if ok_c[i])
    a_rate = a_corr / n
    c_rate = c_corr / n
    a_w_c_r = sum(1 for i in ids if (not ok_a[i]) and ok_c[i])
    a_r_c_w = sum(1 for i in ids if ok_a[i] and (not ok_c[i]))
    both_w = sum(1 for i in ids if (not ok_a[i]) and (not ok_c[i]))

    # Group into connected sampling units; stratify units if requested.
    units = _connected_units(ids, labels_by_anon)
    strata: dict[str, list[list[str]]] = defaultdict(list)
    for u in units:
        if stratify_by == "has_pair":
            key = f"paired={int(any(labels_by_anon[x].get('has_pair') for x in u))}"
        elif stratify_by == "role":
            roles = sorted({labels_by_anon[x]["image_role"] for x in u})
            key = "+".join(roles)
        else:
            key = "all"
        strata[key].append(u)

    rng = np.random.default_rng(seed)
    boot_num_a = np.zeros(n_resamples, dtype=np.float64)
    boot_num_c = np.zeros(n_resamples, dtype=np.float64)
    boot_den = np.zeros(n_resamples, dtype=np.float64)

    for s_key in sorted(strata.keys()):
        s_units = strata[s_key]
        m = len(s_units)
        u_a = np.array([sum(1.0 for x in u if ok_a[x]) for u in s_units], dtype=np.float64)
        u_c = np.array([sum(1.0 for x in u if ok_c[x]) for u in s_units], dtype=np.float64)
        u_len = np.array([float(len(u)) for u in s_units], dtype=np.float64)
        idx = rng.integers(0, m, size=(n_resamples, m))
        boot_num_a += u_a[idx].sum(axis=1)
        boot_num_c += u_c[idx].sum(axis=1)
        boot_den += u_len[idx].sum(axis=1)

    diffs = (boot_num_c / boot_den) - (boot_num_a / boot_den)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "total": n,
        "A_correct": a_corr,
        "A_rate": round(a_rate, 6),
        "C_correct": c_corr,
        "C_rate": round(c_rate, 6),
        "diff_C_minus_A": round(c_rate - a_rate, 6),
        "A_wrong_C_right": a_w_c_r,
        "A_right_C_wrong": a_r_c_w,
        "both_wrong": both_w,
        "ci95_low": round(float(lo), 6),
        "ci95_high": round(float(hi), 6),
        "ci95_includes_zero": bool(lo <= 0.0 <= hi),
    }


def _compute_q1_detection_bundle(
    preds_by_arm_q: Mapping[tuple[str, str], Mapping[str, Mapping[str, Any]]],
    labels_by_anon: Mapping[str, Mapping[str, Any]],
    q1_ids: Sequence[str],
    *,
    n_resamples: int = 10_000,
    seed: int = GLOBAL_SEED,
) -> dict[str, Any]:
    """Compute Q1 Accuracy, Precision, Recall, Specificity, F1, Balanced Acc, FN, Real FP, Invalid + bootstrap CIs."""
    pos_ids = sorted(i for i in q1_ids if labels_by_anon[i]["q1_answer"] == "yes")
    neg_ids = sorted(i for i in q1_ids if labels_by_anon[i]["q1_answer"] == "no")
    n_pos, n_neg = len(pos_ids), len(neg_ids)

    per_arm: dict[str, Any] = {}
    arm_arrays: dict[str, dict[str, np.ndarray]] = {}

    for arm in AC4_ARMS:
        recs = preds_by_arm_q.get((arm, "q1"), {})
        tp_vec = np.array([1.0 if _valid_pred(recs.get(i), "q1") == "yes" else 0.0 for i in pos_ids], dtype=np.float64)
        fn_vec = np.array([1.0 if _valid_pred(recs.get(i), "q1") != "yes" else 0.0 for i in pos_ids], dtype=np.float64)
        pos_inv = sum(1 for i in pos_ids if _valid_pred(recs.get(i), "q1") is None)

        tn_vec = np.array([1.0 if _valid_pred(recs.get(i), "q1") == "no" else 0.0 for i in neg_ids], dtype=np.float64)
        fp_vec = np.array([1.0 if _valid_pred(recs.get(i), "q1") == "yes" else 0.0 for i in neg_ids], dtype=np.float64)
        neg_inv = sum(1 for i in neg_ids if _valid_pred(recs.get(i), "q1") is None)

        tp = int(tp_vec.sum())
        fn = int(fn_vec.sum())
        tn = int(tn_vec.sum())
        fp = int(fp_vec.sum())
        inv = pos_inv + neg_inv
        tot = n_pos + n_neg

        acc = (tp + tn) / tot if tot else None
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / n_pos if n_pos else None
        spec = tn / n_neg if n_neg else None
        fpr = fp / n_neg if n_neg else None
        f1 = (2 * prec * rec / (prec + rec)) if (rec is not None and (prec + rec) > 0) else 0.0
        bal = 0.5 * (rec + spec) if (rec is not None and spec is not None) else None

        per_arm[arm] = {
            "total": tot,
            "positive_total": n_pos,
            "negative_total": n_neg,
            "tp": tp,
            "fn_missed_or_invalid": fn,
            "tn": tn,
            "fp_explicit_yes": fp,
            "invalid_count": inv,
            "accuracy": round(acc, 6) if acc is not None else None,
            "precision": round(prec, 6),
            "recall": round(rec, 6) if rec is not None else None,
            "specificity": round(spec, 6) if spec is not None else None,
            "real_false_positive_rate": round(fpr, 6) if fpr is not None else None,
            "f1": round(f1, 6),
            "balanced_accuracy": round(bal, 6) if bal is not None else None,
        }
        arm_arrays[arm] = {"tp": tp_vec, "tn": tn_vec, "fp": fp_vec}

    # Connected-unit stratified paired bootstrap on Q1 metrics (pos & neg strata).
    pos_units = _connected_units(pos_ids, labels_by_anon)
    neg_units = _connected_units(neg_ids, labels_by_anon)
    pos_idx_map = {a: idx for idx, a in enumerate(pos_ids)}
    neg_idx_map = {a: idx for idx, a in enumerate(neg_ids)}

    rng = np.random.default_rng(seed)
    idx_p = rng.integers(0, len(pos_units), size=(n_resamples, len(pos_units))) if pos_units else None
    idx_n = rng.integers(0, len(neg_units), size=(n_resamples, len(neg_units))) if neg_units else None

    boot_metrics: dict[str, dict[str, np.ndarray]] = {}
    for arm in AC4_ARMS:
        u_tp = np.array([sum(arm_arrays[arm]["tp"][pos_idx_map[x]] for x in u) for u in pos_units], dtype=np.float64)
        u_p_len = np.array([float(len(u)) for u in pos_units], dtype=np.float64)
        u_tn = np.array([sum(arm_arrays[arm]["tn"][neg_idx_map[x]] for x in u) for u in neg_units], dtype=np.float64)
        u_fp = np.array([sum(arm_arrays[arm]["fp"][neg_idx_map[x]] for x in u) for u in neg_units], dtype=np.float64)
        u_n_len = np.array([float(len(u)) for u in neg_units], dtype=np.float64)

        b_tp = u_tp[idx_p].sum(axis=1)
        b_p = u_p_len[idx_p].sum(axis=1)
        b_tn = u_tn[idx_n].sum(axis=1)
        b_fp = u_fp[idx_n].sum(axis=1)
        b_n = u_n_len[idx_n].sum(axis=1)

        b_acc = (b_tp + b_tn) / (b_p + b_n)
        prec_den = b_tp + b_fp
        b_prec = np.divide(b_tp, prec_den, out=np.zeros_like(b_tp), where=prec_den > 0)
        b_rec = b_tp / b_p
        b_spec = b_tn / b_n
        b_fpr = b_fp / b_n
        f1_den = b_prec + b_rec
        b_f1 = np.divide(2 * b_prec * b_rec, f1_den, out=np.zeros_like(b_prec), where=f1_den > 0)
        b_bal = 0.5 * (b_rec + b_spec)
        boot_metrics[arm] = {
            "accuracy": b_acc,
            "precision": b_prec,
            "recall": b_rec,
            "specificity": b_spec,
            "real_false_positive_rate": b_fpr,
            "f1": b_f1,
            "balanced_accuracy": b_bal,
        }

    contrasts: dict[str, Any] = {}
    for m_name in ("accuracy", "precision", "recall", "specificity", "real_false_positive_rate", "f1", "balanced_accuracy"):
        diff = boot_metrics["C"][m_name] - boot_metrics["A"][m_name]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        pt = float(per_arm["C"][m_name]) - float(per_arm["A"][m_name])
        contrasts[m_name] = {
            "A": per_arm["A"][m_name],
            "C": per_arm["C"][m_name],
            "diff_C_minus_A": round(pt, 6),
            "ci95_low": round(float(lo), 6),
            "ci95_high": round(float(hi), 6),
            "ci95_includes_zero": bool(lo <= 0.0 <= hi),
        }

    return {"per_arm": per_arm, "C_minus_A": contrasts}


def evaluate_ac4_predictions(
    records: Sequence[Mapping[str, Any]],
    labels_by_anon: Mapping[str, Mapping[str, Any]],
    anon_ids: Sequence[str],
    *,
    n_resamples: int = 10_000,
    seed: int = GLOBAL_SEED,
) -> dict[str, Any]:
    """Evaluate all applicable Q1-Q4 questions for Arms A and C across `anon_ids`."""
    preds_by_arm_q: dict[tuple[str, str], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    sessions_seen: list[str] = []
    for rec in records:
        arm = rec["arm"]
        q = rec["question_id"].lower()
        aid = rec["anon_id"]
        if arm not in AC4_ARMS or q not in QUESTIONS:
            raise ValueError(f"Invalid (arm, question_id) in AC4 predictions: {(arm, q)}")
        if aid in preds_by_arm_q[(arm, q)]:
            raise ValueError(f"Duplicate AC4 prediction for ({arm}, {q}, {aid})")
        preds_by_arm_q[(arm, q)][aid] = rec
        if rec.get("session_sha256"):
            sessions_seen.append(rec["session_sha256"])

    # Role partitions matching official SalArt-VQA metrics.py
    art_ids = [a for a in anon_ids if labels_by_anon[a]["image_role"] == "artifact"]
    real_ids = [a for a in anon_ids if labels_by_anon[a]["image_role"] == "clean_reference"]
    gen_ref_ids = [a for a in anon_ids if labels_by_anon[a]["image_role"] == "paired_generated_counterpart"]
    q1_eligible_ids = [a for a in anon_ids if labels_by_anon[a]["q1_answer"] is not None]

    # Check completeness of expected question slots (skipping null Q1 on generated counterparts!).
    missing_slots: list[tuple[str, str, str]] = []
    invalid_by_arm_q: dict[str, dict[str, int]] = {arm: {q: 0 for q in QUESTIONS} for arm in AC4_ARMS}
    for aid in anon_ids:
        gold_row = labels_by_anon[aid]
        for q in QUESTIONS:
            if gold_row[f"{q}_answer"] is None:
                continue
            for arm in AC4_ARMS:
                rec = preds_by_arm_q[(arm, q)].get(aid)
                if rec is None:
                    missing_slots.append((aid, q, arm))
                    invalid_by_arm_q[arm][q] += 1
                elif _valid_pred(rec, q) is None:
                    invalid_by_arm_q[arm][q] += 1

    # Per-question correctness maps.
    correct_map: dict[tuple[str, str], dict[str, bool]] = {}
    for arm in AC4_ARMS:
        for q in QUESTIONS:
            cmap: dict[str, bool] = {}
            for aid in anon_ids:
                gold = labels_by_anon[aid][f"{q}_answer"]
                if gold is None:
                    continue
                pred = _valid_pred(preds_by_arm_q[(arm, q)].get(aid), q)
                cmap[aid] = (pred == gold)
            correct_map[(arm, q)] = cmap

    # All Q1-4 (intersection across Q1,Q2,Q3,Q4 on Q1-eligible images) and All Q2-4 (intersection across Q2,Q3,Q4 on all images).
    all4_ok: dict[str, dict[str, bool]] = {
        arm: {aid: all(correct_map[(arm, q)][aid] for q in QUESTIONS) for aid in q1_eligible_ids}
        for arm in AC4_ARMS
    }
    all3_ok: dict[str, dict[str, bool]] = {
        arm: {aid: all(correct_map[(arm, q)][aid] for q in QUESTIONS[1:]) for aid in anon_ids}
        for arm in AC4_ARMS
    }

    # Official leaderboard 10 metrics + per-question breakdown (each with C-A delta, flips, 95% CI).
    official_specs = (
        ("artifact_q1", art_ids, "q1", "has_pair"),
        ("artifact_q2", art_ids, "q2", "has_pair"),
        ("artifact_q3", art_ids, "q3", "has_pair"),
        ("artifact_q4", art_ids, "q4", "has_pair"),
        ("artifact_all4", art_ids, "all4", "has_pair"),
        ("artifact_all3", art_ids, "all3", "has_pair"),
        ("real_q1", real_ids, "q1", None),
        ("real_q2", real_ids, "q2", None),
        ("real_q3", real_ids, "q3", None),
        ("real_q4", real_ids, "q4", None),
        ("real_all4", real_ids, "all4", None),
        ("real_all3", real_ids, "all3", None),
        ("generated_q2", gen_ref_ids, "q2", None),
        ("generated_q3", gen_ref_ids, "q3", None),
        ("generated_q4", gen_ref_ids, "q4", None),
        ("generated_all3", gen_ref_ids, "all3", None),
        ("overall_q1", q1_eligible_ids, "q1", "role"),
        ("overall_q2", anon_ids, "q2", "role"),
        ("overall_q3", anon_ids, "q3", "role"),
        ("overall_q4", anon_ids, "q4", "role"),
        ("overall_all4", q1_eligible_ids, "all4", "role"),
        ("overall_all3", anon_ids, "all3", "role"),
    )

    metrics_table: dict[str, Any] = {}
    for key, subset_ids, mode, strat in official_specs:
        if mode == "all4":
            ok_a, ok_c = all4_ok["A"], all4_ok["C"]
        elif mode == "all3":
            ok_a, ok_c = all3_ok["A"], all3_ok["C"]
        else:
            ok_a, ok_c = correct_map[("A", mode)], correct_map[("C", mode)]
        metrics_table[key] = _metric_binary_compare(
            ok_a, ok_c, subset_ids, labels_by_anon, stratify_by=strat, n_resamples=n_resamples, seed=seed
        )

    # Q1 detection bundle (Precision / Recall / Specificity / F1 / Accuracy / Balanced Acc / FN / Real FP).
    q1_detection = _compute_q1_detection_bundle(
        preds_by_arm_q, labels_by_anon, q1_eligible_ids, n_resamples=n_resamples, seed=seed
    )

    # Q4 paired both-sides-correct rate (when complete pairs exist in anon_ids).
    pairs_map: dict[str, dict[str, str]] = {}
    for a in anon_ids:
        pid = labels_by_anon[a].get("pair_id")
        if pid is not None:
            pairs_map.setdefault(pid, {})[labels_by_anon[a]["image_role"]] = a
    complete_pair_ids = sorted(
        pid for pid, m in pairs_map.items() if "artifact" in m and "paired_generated_counterpart" in m
    )
    q4_paired: dict[str, Any] = {"pairs_total": len(complete_pair_ids)}
    if complete_pair_ids:
        ok_p_a = {}
        ok_p_c = {}
        for pid in complete_pair_ids:
            art_a = pairs_map[pid]["artifact"]
            ref_a = pairs_map[pid]["paired_generated_counterpart"]
            ok_p_a[pid] = correct_map[("A", "q4")][art_a] and correct_map[("A", "q4")][ref_a]
            ok_p_c[pid] = correct_map[("C", "q4")][art_a] and correct_map[("C", "q4")][ref_a]
        n_p = len(complete_pair_ids)
        v_a = np.array([1.0 if ok_p_a[p] else 0.0 for p in complete_pair_ids])
        v_c = np.array([1.0 if ok_p_c[p] else 0.0 for p in complete_pair_ids])
        rng_p = np.random.default_rng(seed)
        idx_p = rng_p.integers(0, n_p, size=(n_resamples, n_p))
        diffs_p = v_c[idx_p].mean(axis=1) - v_a[idx_p].mean(axis=1)
        lo_p, hi_p = np.percentile(diffs_p, [2.5, 97.5])
        q4_paired.update({
            "A_both_correct": int(v_a.sum()),
            "A_rate": round(float(v_a.mean()), 6),
            "C_both_correct": int(v_c.sum()),
            "C_rate": round(float(v_c.mean()), 6),
            "diff_C_minus_A": round(float(v_c.mean() - v_a.mean()), 6),
            "A_wrong_C_right": sum(1 for p in complete_pair_ids if (not ok_p_a[p]) and ok_p_c[p]),
            "A_right_C_wrong": sum(1 for p in complete_pair_ids if ok_p_a[p] and (not ok_p_c[p])),
            "ci95_low": round(float(lo_p), 6),
            "ci95_high": round(float(hi_p), 6),
            "ci95_includes_zero": bool(lo_p <= 0.0 <= hi_p),
        })

    # Cost & latency breakdown per question and overall.
    cost_by_arm_q: dict[str, dict[str, Any]] = {}
    for arm in AC4_ARMS:
        cost_by_arm_q[arm] = {}
        all_wall: list[float] = []
        all_dur: list[float] = []
        all_tok: dict[str, list[int]] = defaultdict(list)
        for q in QUESTIONS:
            recs = [preds_by_arm_q[(arm, q)][a] for a in anon_ids if a in preds_by_arm_q[(arm, q)]]
            walls = [float(r["wall_seconds"]) for r in recs if isinstance(r.get("wall_seconds"), (int, float))]
            durs = [float(r["duration_seconds"]) for r in recs if isinstance(r.get("duration_seconds"), (int, float))]
            all_wall.extend(walls)
            all_dur.extend(durs)
            tok_summary: dict[str, Any] = {}
            for tf in ("input_tokens", "output_tokens", "thinking_tokens", "cache_read_tokens", "total_tokens"):
                vals = [int(r["usage"][tf]) for r in recs if isinstance(r.get("usage"), Mapping) and isinstance(r["usage"].get(tf), (int, float))]
                all_tok[tf].extend(vals)
                if vals:
                    arr = np.asarray(vals, dtype=np.float64)
                    tok_summary[tf] = {"sum": int(arr.sum()), "mean": round(float(arr.mean()), 2), "median": round(float(np.median(arr)), 2)}
            cost_by_arm_q[arm][q] = {
                "count": len(recs),
                "invalid_count": invalid_by_arm_q[arm][q],
                "wall_seconds": {
                    "total": round(float(sum(walls)), 3) if walls else 0.0,
                    "mean": round(float(np.mean(walls)), 3) if walls else None,
                    "median": round(float(np.median(walls)), 3) if walls else None,
                    "p95": round(float(np.percentile(walls, 95)), 3) if walls else None,
                },
                "cli_duration_seconds": {
                    "total": round(float(sum(durs)), 3) if durs else 0.0,
                    "median": round(float(np.median(durs)), 3) if durs else None,
                    "p95": round(float(np.percentile(durs, 95)), 3) if durs else None,
                },
                "tokens": tok_summary,
            }
        cost_by_arm_q[arm]["overall_all_questions"] = {
            "count": len(all_dur),
            "invalid_count": sum(invalid_by_arm_q[arm].values()),
            "wall_seconds": {
                "total": round(float(sum(all_wall)), 3) if all_wall else 0.0,
                "mean": round(float(np.mean(all_wall)), 3) if all_wall else None,
                "median": round(float(np.median(all_wall)), 3) if all_wall else None,
                "p95": round(float(np.percentile(all_wall, 95)), 3) if all_wall else None,
            },
            "tokens": {
                tf: {"sum": int(sum(vals)), "mean": round(float(np.mean(vals)), 2)}
                for tf, vals in all_tok.items() if vals
            },
        }

    # Q1 two-window union coverage of official Q3 GT box on all artifact images.
    q1_box_coverage_rows: list[dict[str, Any]] = []
    full_cov_yet_q1_wrong: list[dict[str, Any]] = []
    for aid in art_ids:
        meta = labels_by_anon[aid]
        q3_ans = meta["q3_answer"]
        gt_box = (meta.get("q3_boxes") or {}).get(q3_ans)
        rec_c_q1 = preds_by_arm_q[("C", "q1")].get(aid)
        wins = list(rec_c_q1.get("observed_windows") or []) if rec_c_q1 else []
        if gt_box and meta.get("image_width") and meta.get("image_height"):
            cov = compute_two_window_box_coverage(meta["image_width"], meta["image_height"], gt_box, wins)
        else:
            cov = {"gt_box_area": 0, "covered_area": 0, "coverage_ratio": 0.0, "full_coverage": False, "ge_50pct": False, "any_overlap": False}
        c_q1_ok = correct_map[("C", "q1")].get(aid, False)
        a_q1_ok = correct_map[("A", "q1")].get(aid, False)
        row_cov = {
            "anon_id": aid,
            "artifact_type": meta["artifact_type"],
            "q3_gt_letter": q3_ans,
            "q3_gt_box": gt_box,
            "c_q1_observed_windows": wins,
            "c_q1_correct": c_q1_ok,
            "a_q1_correct": a_q1_ok,
            "c_q1_reason": rec_c_q1.get("chosen_reason") if rec_c_q1 else None,
            **cov,
        }
        q1_box_coverage_rows.append(row_cov)
        if cov["full_coverage"] and (not c_q1_ok):
            full_cov_yet_q1_wrong.append(row_cov)

    q1_box_coverage_summary = {
        "artifact_total": len(q1_box_coverage_rows),
        "mean_coverage_ratio": round(float(np.mean([r["coverage_ratio"] for r in q1_box_coverage_rows])), 6) if q1_box_coverage_rows else None,
        "full_coverage_count": sum(1 for r in q1_box_coverage_rows if r["full_coverage"]),
        "full_coverage_rate": round(sum(1 for r in q1_box_coverage_rows if r["full_coverage"]) / len(q1_box_coverage_rows), 6) if q1_box_coverage_rows else None,
        "ge_50pct_count": sum(1 for r in q1_box_coverage_rows if r["ge_50pct"]),
        "any_overlap_count": sum(1 for r in q1_box_coverage_rows if r["any_overlap"]),
        "full_coverage_yet_q1_wrong_count": len(full_cov_yet_q1_wrong),
        "full_coverage_yet_q1_wrong": full_cov_yet_q1_wrong,
        "rows": q1_box_coverage_rows,
    }

    # Detailed per-image & per-question error / flip index.
    per_image_details: list[dict[str, Any]] = []
    flips_by_question: dict[str, dict[str, list[dict[str, Any]]]] = {
        q: {"A_wrong_C_right": [], "A_right_C_wrong": [], "both_wrong": []}
        for q in (*QUESTIONS, "all4", "all3")
    }

    for aid in anon_ids:
        meta = labels_by_anon[aid]
        q_details: dict[str, Any] = {}
        for q in QUESTIONS:
            gold = meta[f"{q}_answer"]
            if gold is None:
                q_details[q] = {"applicable": False}
                continue
            ra = preds_by_arm_q[("A", q)].get(aid)
            rc = preds_by_arm_q[("C", q)].get(aid)
            a_ok = correct_map[("A", q)][aid]
            c_ok = correct_map[("C", q)][aid]
            gold_text = (
                meta.get("q2_options", {}).get(gold) if q == "q2"
                else meta.get("q4_options", {}).get(gold) if q == "q4"
                else (meta.get("q3_boxes", {}).get(gold) if q == "q3" else gold)
            )
            entry = {
                "applicable": True,
                "gold": gold,
                "gold_detail": gold_text,
                "A_pred": _valid_pred(ra, q),
                "A_correct": a_ok,
                "A_reason": ra.get("chosen_reason") if ra else None,
                "C_pred": _valid_pred(rc, q),
                "C_correct": c_ok,
                "C_reason": rc.get("chosen_reason") if rc else None,
                "C_windows": list(rc.get("observed_windows") or []) if rc else [],
            }
            q_details[q] = entry
            flip_item = {"anon_id": aid, "image_role": meta["image_role"], "artifact_type": meta["artifact_type"], "question_id": q, **entry}
            if (not a_ok) and c_ok:
                flips_by_question[q]["A_wrong_C_right"].append(flip_item)
            elif a_ok and (not c_ok):
                flips_by_question[q]["A_right_C_wrong"].append(flip_item)
            elif (not a_ok) and (not c_ok):
                flips_by_question[q]["both_wrong"].append(flip_item)

        # Track All Q1-4 and All Q2-4 image-level flips.
        if aid in all4_ok["A"]:
            a4, c4 = all4_ok["A"][aid], all4_ok["C"][aid]
            item4 = {"anon_id": aid, "image_role": meta["image_role"], "artifact_type": meta["artifact_type"], "questions": q_details}
            if (not a4) and c4:
                flips_by_question["all4"]["A_wrong_C_right"].append(item4)
            elif a4 and (not c4):
                flips_by_question["all4"]["A_right_C_wrong"].append(item4)
            elif (not a4) and (not c4):
                flips_by_question["all4"]["both_wrong"].append(item4)

        a3, c3 = all3_ok["A"][aid], all3_ok["C"][aid]
        item3 = {"anon_id": aid, "image_role": meta["image_role"], "artifact_type": meta["artifact_type"], "questions": q_details}
        if (not a3) and c3:
            flips_by_question["all3"]["A_wrong_C_right"].append(item3)
        elif a3 and (not c3):
            flips_by_question["all3"]["A_right_C_wrong"].append(item3)
        elif (not a3) and (not c3):
            flips_by_question["all3"]["both_wrong"].append(item3)

        per_image_details.append({
            "anon_id": aid,
            "image_role": meta["image_role"],
            "artifact_type": meta["artifact_type"],
            "image_width": meta.get("image_width"),
            "image_height": meta.get("image_height"),
            "A_all4": all4_ok["A"].get(aid),
            "C_all4": all4_ok["C"].get(aid),
            "A_all3": all3_ok["A"][aid],
            "C_all3": all3_ok["C"][aid],
            "questions": q_details,
        })

    return {
        "scope": {
            "images_total": len(anon_ids),
            "artifact_images": len(art_ids),
            "real_images": len(real_ids),
            "generated_counterpart_images": len(gen_ref_ids),
            "q1_eligible_images": len(q1_eligible_ids),
            "records_total": len(records),
            "missing_slots_count": len(missing_slots),
            "missing_slots": missing_slots,
        },
        "session_independence": {
            "total_records": len(records),
            "sessions_recorded": len(sessions_seen),
            "unique_sessions": len(set(sessions_seen)),
            "all_unique": len(sessions_seen) == len(set(sessions_seen)) == len(records),
        },
        "primary_metric_artifact_all4": metrics_table["artifact_all4"],
        "q1_detection": q1_detection,
        "metrics_table": metrics_table,
        "q4_paired_both_sides": q4_paired,
        "cost_and_latency": cost_by_arm_q,
        "q1_gt_box_coverage": q1_box_coverage_summary,
        "flips_by_question": flips_by_question,
        "per_image": per_image_details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score AC4 Pilot merged predictions (128 records).")
    parser.add_argument("--run-dir", type=Path, default=RUN_ROOT)
    parser.add_argument("--resamples", type=int, default=10_000)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    split_manifest = json.loads((run_dir / "data" / "ac4_split_manifest_public.json").read_text(encoding="utf-8"))
    private_map = json.loads((run_dir / "data" / "private" / "ac4_answer_map.json").read_text(encoding="utf-8"))
    merged_path = run_dir / "output" / "pilot_ac4_merged_predictions.jsonl"

    records = [json.loads(l) for l in merged_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    pilot_ids = split_manifest["pilot_16_anon_ids"]
    report = evaluate_ac4_predictions(
        records,
        private_map["by_anon_id"],
        pilot_ids,
        n_resamples=args.resamples,
        seed=GLOBAL_SEED,
    )
    out_path = run_dir / "output" / "pilot_ac4_metrics.json"
    write_json(out_path, report)

    p = report["primary_metric_artifact_all4"]
    q1 = report["q1_detection"]["per_arm"]
    print(f"Scored {len(records)} AC4 records across {len(pilot_ids)} Pilot images -> {out_path}")
    print(f"  PRIMARY Artifact All Q1-4: A={p['A_correct']}/{p['total']} ({p['A_rate']:.2%}) vs C={p['C_correct']}/{p['total']} ({p['C_rate']:.2%}), diff={p['diff_C_minus_A']:+.2%}")
    print(f"  Overall All Q1-4: A={report['metrics_table']['overall_all4']['A_correct']}/{report['metrics_table']['overall_all4']['total']} vs C={report['metrics_table']['overall_all4']['C_correct']}/{report['metrics_table']['overall_all4']['total']}")
    print(f"  Overall All Q2-4: A={report['metrics_table']['overall_all3']['A_correct']}/{report['metrics_table']['overall_all3']['total']} vs C={report['metrics_table']['overall_all3']['C_correct']}/{report['metrics_table']['overall_all3']['total']}")
    print(f"  Q1 Recall/Prec/F1: A=({q1['A']['recall']:.2%}/{q1['A']['precision']:.2%}/{q1['A']['f1']:.2%}) vs C=({q1['C']['recall']:.2%}/{q1['C']['precision']:.2%}/{q1['C']['f1']:.2%})")
    print(f"  Q1 GT-box coverage by C's 2 windows: mean={report['q1_gt_box_coverage']['mean_coverage_ratio']:.2%}, full={report['q1_gt_box_coverage']['full_coverage_count']}/{report['q1_gt_box_coverage']['artifact_total']}")


if __name__ == "__main__":
    main()
