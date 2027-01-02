"""Stage 3/4 scoring, 4-way prefix logit evaluation, Wilson CI, paired group bootstrap, and checkpoint gate."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random

from had_stage2_common import VALID_LABELS, read_rows, write_json


WILSON_Z = 1.959963984540054


def wilson_ci(successes: int, total: int, z: float = WILSON_Z) -> list[float] | None:
    if total <= 0:
        return None
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return [round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)]


def select_choice_from_logits(raw_logits: dict[str, float]) -> str:
    """Deterministic argmax over A/B/C/D raw logits (ties broken in A/B/C/D order)."""
    if set(raw_logits) != set(VALID_LABELS):
        raise ValueError(f"raw_logits must contain exactly A/B/C/D: {sorted(raw_logits)}")
    for k, v in raw_logits.items():
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"Non-finite logit for {k}: {v!r}")
    return max(VALID_LABELS, key=lambda label: float(raw_logits[label]))


def check_greedy_json_valid(text: str) -> tuple[bool, str | None]:
    """Check whether free/greedy decoded text is a valid {"label":"<A|B|C|D>"} JSON object."""
    try:
        parsed = json.loads(text.strip())
    except Exception:
        return False, None
    if isinstance(parsed, dict) and set(parsed) == {"label"} and parsed["label"] in VALID_LABELS:
        return True, parsed["label"]
    return False, None


def _rate_block(num: int, den: int) -> dict:
    return {
        "numerator": num,
        "denominator": den,
        "rate": round(num / den, 6) if den > 0 else None,
        "ci95_wilson": wilson_ci(num, den),
    }


def compute_had_metrics(predictions: list[dict]) -> dict:
    """Compute Stage 4 headline metrics, 4x4 confusion matrix, and stratified breakdowns."""
    confusion = {t: {p: 0 for p in VALID_LABELS} for t in VALID_LABELS}
    tech_failures = 0
    greedy_checked = 0
    greedy_valid = 0

    sev_tp = sev_den = 0
    norm_fp = norm_fp_c = norm_den = 0
    hard_norm_fp = hard_norm_den = 0
    assess_abstain = assess_den = 0
    true_d_to_c = true_d_den = 0
    true_b_missed = true_b_den = 0

    for row in predictions:
        truth = row["structure_grade"]
        if truth not in VALID_LABELS:
            raise ValueError(f"Invalid truth label: {truth!r}")
        if row.get("technical_failure"):
            tech_failures += 1
            continue
        pred = row.get("pred_label")
        if pred is None and "logits" in row:
            pred = select_choice_from_logits(row["logits"])
        if pred not in VALID_LABELS:
            raise ValueError(f"Invalid predicted label: {pred!r} for {row.get('hand_id')}")
        confusion[truth][pred] += 1

        if "greedy_text" in row and row["greedy_text"] is not None:
            greedy_checked += 1
            ok, _ = check_greedy_json_valid(row["greedy_text"])
            if ok:
                greedy_valid += 1

        if truth == "C":
            sev_den += 1
            if pred == "C":
                sev_tp += 1
        elif truth == "A":
            norm_den += 1
            if pred in ("B", "C"):
                norm_fp += 1
            if pred == "C":
                norm_fp_c += 1
            if row.get("hard_normal"):
                hard_norm_den += 1
                if pred in ("B", "C"):
                    hard_norm_fp += 1
        elif truth == "B":
            true_b_den += 1
            if pred not in ("B", "C"):
                true_b_missed += 1
        elif truth == "D":
            true_d_den += 1
            if pred == "C":
                true_d_to_c += 1

        if truth in ("A", "B", "C"):
            assess_den += 1
            if pred == "D":
                assess_abstain += 1

    return {
        "total_rows": len(predictions),
        "technical_failures": tech_failures,
        "severe_recall": _rate_block(sev_tp, sev_den),
        "normal_false_positive": _rate_block(norm_fp, norm_den),
        "normal_false_positive_to_c": _rate_block(norm_fp_c, norm_den),
        "hard_normal_false_positive": _rate_block(hard_norm_fp, hard_norm_den),
        "assessable_abstention": _rate_block(assess_abstain, assess_den),
        "true_d_misclassified_as_c": _rate_block(true_d_to_c, true_d_den),
        "true_b_missed": _rate_block(true_b_missed, true_b_den),
        "greedy_json_valid": _rate_block(greedy_valid, greedy_checked),
        "confusion_matrix": confusion,
    }


def _strata_metrics(predictions: list[dict], field: str) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in predictions:
        if field == "single_vs_multi_hand":
            vnh = row.get("visible_neighbor_hand")
            if vnh == "no":
                key = "single_hand"
            elif isinstance(vnh, str) and vnh.startswith("yes"):
                key = "multi_hand"
            else:
                key = "unknown"
        else:
            key = str(row.get(field) or "unknown")
        groups[key].append(row)
    return {k: compute_had_metrics(v) for k, v in sorted(groups.items())}


def compare_paired_predictions(
    base_predictions: list[dict],
    lora_predictions: list[dict],
    *,
    bootstrap_iters: int = 2000,
    seed: int = 20270101,
) -> dict:
    """Compare frozen BF16 base vs joint LoRA with group-paired bootstrap and rescued/regressed lists."""
    base_by_id = {r["hand_id"]: r for r in base_predictions}
    lora_by_id = {r["hand_id"]: r for r in lora_predictions}
    if set(base_by_id) != set(lora_by_id):
        raise ValueError("Base and LoRA prediction hand_id sets disagree")

    ordered_ids = sorted(base_by_id)
    pairs = []
    rescued_severe = []
    newly_missed_severe = []
    newly_false_positive_normal = []
    fixed_false_positive_normal = []

    for hid in ordered_ids:
        b = base_by_id[hid]
        l = lora_by_id[hid]
        if b["structure_grade"] != l["structure_grade"] or b["group"] != l["group"]:
            raise ValueError(f"Mismatched ground truth or group for {hid}")
        pairs.append((b, l))
        truth = b["structure_grade"]
        bp = b.get("pred_label") or select_choice_from_logits(b["logits"])
        lp = l.get("pred_label") or select_choice_from_logits(l["logits"])
        if truth == "C":
            if bp != "C" and lp == "C":
                rescued_severe.append({"hand_id": hid, "group": b["group"], "base": bp, "lora": lp})
            elif bp == "C" and lp != "C":
                newly_missed_severe.append({"hand_id": hid, "group": b["group"], "base": bp, "lora": lp})
        elif truth == "A":
            b_fp = bp in ("B", "C")
            l_fp = lp in ("B", "C")
            if not b_fp and l_fp:
                newly_false_positive_normal.append({"hand_id": hid, "group": b["group"], "base": bp, "lora": lp})
            elif b_fp and not l_fp:
                fixed_false_positive_normal.append({"hand_id": hid, "group": b["group"], "base": bp, "lora": lp})

    base_m = compute_had_metrics(base_predictions)
    lora_m = compute_had_metrics(lora_predictions)

    # Paired bootstrap resampled by prompt group.
    by_group: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for b, l in pairs:
        by_group[b["group"]].append((b, l))
    group_keys = sorted(by_group)
    rng = random.Random(seed)
    delta_sev_recalls = []
    delta_norm_fps = []
    for _ in range(bootstrap_iters):
        sampled_groups = [rng.choice(group_keys) for _ in range(len(group_keys))]
        b_sample = [b for g in sampled_groups for b, _ in by_group[g]]
        l_sample = [l for g in sampled_groups for _, l in by_group[g]]
        bm = compute_had_metrics(b_sample)
        lm = compute_had_metrics(l_sample)
        if bm["severe_recall"]["rate"] is not None and lm["severe_recall"]["rate"] is not None:
            delta_sev_recalls.append(lm["severe_recall"]["rate"] - bm["severe_recall"]["rate"])
        if bm["normal_false_positive"]["rate"] is not None and lm["normal_false_positive"]["rate"] is not None:
            delta_norm_fps.append(lm["normal_false_positive"]["rate"] - bm["normal_false_positive"]["rate"])

    def pct_ci(vals: list[float]) -> list[float] | None:
        if not vals:
            return None
        s = sorted(vals)
        lo = s[int(0.025 * len(s))]
        hi = s[min(len(s) - 1, int(0.975 * len(s)))]
        return [round(lo, 6), round(hi, 6)]

    net_severe_gain = lora_m["severe_recall"]["numerator"] - base_m["severe_recall"]["numerator"]
    net_normal_fp_delta = lora_m["normal_false_positive"]["numerator"] - base_m["normal_false_positive"]["numerator"]

    # Stage 4 sealed-test promotion gate (advisory thresholds from 2027-01-01 plan).
    sealed_gate = {
        "severe_recall_ge_24_of_40": lora_m["severe_recall"]["numerator"] >= 24,
        "severe_net_gain_ge_6": net_severe_gain >= 6,
        "normal_fp_le_6_of_60": lora_m["normal_false_positive"]["numerator"] <= 6,
        "normal_fp_net_delta_le_3": net_normal_fp_delta <= 3,
        "assessable_abstention_le_11_of_110": lora_m["assessable_abstention"]["numerator"] <= 11,
    }
    sealed_gate["all_passed"] = all(sealed_gate.values())

    return {
        "base": base_m,
        "lora": lora_m,
        "net_severe_gain_count": net_severe_gain,
        "net_normal_fp_delta_count": net_normal_fp_delta,
        "paired_group_bootstrap_iters": bootstrap_iters,
        "paired_group_bootstrap_delta_severe_recall_ci95": pct_ci(delta_sev_recalls),
        "paired_group_bootstrap_delta_normal_fp_ci95": pct_ci(delta_norm_fps),
        "rescued_severe": rescued_severe,
        "newly_missed_severe": newly_missed_severe,
        "newly_false_positive_normal": newly_false_positive_normal,
        "fixed_false_positive_normal": fixed_false_positive_normal,
        "sealed_test_gate_check": sealed_gate,
        "stratified_lora": {
            "generator": _strata_metrics(lora_predictions, "generator"),
            "hand_short_side_bin": _strata_metrics(lora_predictions, "hand_short_side_bin"),
            "single_vs_multi_hand": _strata_metrics(lora_predictions, "single_vs_multi_hand"),
            "occlusion": _strata_metrics(lora_predictions, "occlusion"),
        },
    }


def select_dev_checkpoint(
    candidates: list[dict],
    *,
    max_normal_fp: int = 2,
    max_assessable_abstention: int = 5,
) -> dict:
    """Stage 4 dev checkpoint selector (step 25 vs 50): filter FP/abstain gates, then rank."""
    eligible = []
    rejected = []
    for entry in candidates:
        m = entry["metrics"]
        fp = m["normal_false_positive"]["numerator"]
        abstain = m["assessable_abstention"]["numerator"]
        reasons = []
        if fp > max_normal_fp:
            reasons.append(f"normal_fp={fp}>{max_normal_fp}")
        if abstain > max_assessable_abstention:
            reasons.append(f"assessable_abstention={abstain}>{max_assessable_abstention}")
        if reasons:
            rejected.append({"step": entry["step"], "adapter_sha256": entry.get("adapter_sha256"), "reasons": reasons})
        else:
            eligible.append(entry)
    if not eligible:
        return {"selected": None, "sealed_test_authorized": False, "rejected": rejected}
    # Rank by: higher severe recall, fewer normal FPs, earlier step.
    eligible.sort(
        key=lambda e: (
            -(e["metrics"]["severe_recall"]["rate"] or 0.0),
            e["metrics"]["normal_false_positive"]["numerator"],
            e["step"],
        )
    )
    winner = eligible[0]
    return {
        "selected": {
            "step": winner["step"],
            "adapter_sha256": winner.get("adapter_sha256"),
            "metrics": winner["metrics"],
        },
        "sealed_test_authorized": True,
        "rejected": rejected,
    }


def shuffle_within_stratum(rows: list[dict], seed: int = 20270101) -> list[dict]:
    """Same-generator same-scale image-binding shuffle diagnostic (negative control)."""
    rng = random.Random(seed)
    by_stratum: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        key = (str(row.get("generator") or "unknown"), str(row.get("hand_short_side_bin") or "unknown"))
        by_stratum[key].append(idx)
    out = [dict(r) for r in rows]
    for idxs in by_stratum.values():
        if len(idxs) < 2:
            continue
        perm = list(idxs)
        # Ensure derangement where possible so images actually swap within stratum.
        for _ in range(16):
            rng.shuffle(perm)
            if all(a != b for a, b in zip(idxs, perm)):
                break
        else:
            perm = idxs[1:] + idxs[:1]
        for dst_i, src_i in zip(idxs, perm):
            for img_field in ("crop_image", "crop_sha256", "crop_pixels_sha256"):
                if img_field in rows[src_i]:
                    out[dst_i][img_field] = rows[src_i][img_field]
            out[dst_i]["shuffled_from_hand_id"] = rows[src_i]["hand_id"]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Base BF16 predictions JSONL")
    parser.add_argument("--lora", type=Path, required=True, help="Joint LoRA predictions JSONL")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-iters", type=int, default=2000)
    args = parser.parse_args()
    report = compare_paired_predictions(
        read_rows(args.base),
        read_rows(args.lora),
        bootstrap_iters=args.bootstrap_iters,
    )
    if args.output.exists():
        args.output.unlink()
    write_json(args.output, report)
    print(json.dumps(report["sealed_test_gate_check"], ensure_ascii=False))


if __name__ == "__main__":
    main()
