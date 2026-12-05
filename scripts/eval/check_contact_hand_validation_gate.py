#!/usr/bin/env python3
"""Apply a predeclared quantitative Contact Hand validation gate to real held-out pairs."""

import argparse
import hashlib
import json
import math
from pathlib import Path


BASE_SHA = "ee1727122c0e8f0533199fc284224de93dda7db5362c4485c4ff9be6e2adfaa5"


def _mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_checkpoint_config(record):
    return json.loads(json.dumps(record["config"]))


def _number(row, name):
    value = row.get(name) if isinstance(row, dict) else None
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def _compare(left, left_key, right, right_key, op):
    first, second = _number(left, left_key), _number(right, right_key)
    return first is not None and second is not None and op(first, second)


def metric_checks(validation, wilor, *, expected_cases, seeds):
    baseline = validation["variants"]["baseline"]
    adapted = validation["variants"]["lora"]
    baseline_3d = wilor["variants"]["baseline"]
    adapted_3d = wilor["variants"]["lora"]
    common = adapted_3d.get("common_detected") or {}
    relative_3d = common.get("relative_delta")
    checks = {
        "sdpose_wholebody_yolo11x": (
            validation.get("pose_backend") == "sdpose"
            and (validation.get("evaluator") or {}).get("estimator") == "SDPose-Wholebody"
            and (validation.get("evaluator") or {}).get("detector") == "YOLO11x"
        ),
        "wilor_frozen_identity": (
            (wilor.get("evaluator") or {}).get("backend") == "wilor"
            and bool((wilor.get("evaluator") or {}).get("checkpoint_sha256"))
            and bool((wilor.get("evaluator") or {}).get("detector_sha256"))
            and bool((wilor.get("evaluator") or {}).get("config_sha256"))
        ),
        "expected_case_coverage": _number(baseline, "cases") == _number(adapted, "cases") == expected_cases,
        "all_category_groups_present": (
            set(baseline.get("groups") or {}) == set(adapted.get("groups") or {})
            == {"left", "right", "interacting", "interacting_partial"}
        ),
        "eligible_hand_denominator_positive_and_equal": (
            _number(baseline, "eligible_hands") == _number(adapted, "eligible_hands")
            and (_number(baseline, "eligible_hands") or 0) > 0
        ),
        "person_detection_preserved": _number(adapted, "person_detected") == expected_cases,
        "hand_detection_not_degraded": _compare(adapted, "hand_detected", baseline, "hand_detected", lambda a, b: a >= b),
        "pck_005_not_degraded": _compare(adapted, "hand_pck_005", baseline, "hand_pck_005", lambda a, b: a >= b),
        "pck_010_improved": _compare(adapted, "hand_pck_010", baseline, "hand_pck_010", lambda a, b: a > b),
        "wrist_relative_not_degraded": _compare(adapted, "wrist_relative", baseline, "wrist_relative", lambda a, b: a >= b),
        "target_mae_improved": _compare(adapted, "target_mae_0_255", baseline, "target_mae_0_255", lambda a, b: a < b),
        "source_background_increase_at_most_0_10": _compare(
            adapted, "source_background_mae_0_255", baseline, "source_background_mae_0_255", lambda a, b: a - b <= .10),
        "ssim_not_degraded": _compare(adapted, "ssim_target", baseline, "ssim_target", lambda a, b: a >= b),
        "lpips_not_degraded": _compare(adapted, "lpips_target", baseline, "lpips_target", lambda a, b: a <= b),
        "wilor_eligible_denominator_positive_and_equal": (
            _number(baseline_3d, "eligible_hands") == _number(adapted_3d, "eligible_hands")
            and (_number(baseline_3d, "eligible_hands") or 0) > 0
        ),
        "wilor_hand_detection_not_degraded": _compare(
            adapted_3d, "hand_detection_rate", baseline_3d, "hand_detection_rate", lambda a, b: a >= b),
        "wilor_miss_inclusive_nmpjpe_not_degraded": _compare(
            adapted_3d, "nmpjpe_miss_inclusive", baseline_3d, "nmpjpe_miss_inclusive", lambda a, b: a <= b),
        "wilor_mpjpe_joint_coverage_positive": (
            (_number(baseline_3d, "mpjpe_joint_coverage") or 0) > 0
            and (_number(adapted_3d, "mpjpe_joint_coverage") or 0) > 0
        ),
        "wilor_all_3d_joint_coverage_positive": (
            (_number(baseline_3d, "all_3d_mpjpe_joint_coverage") or 0) > 0
            and (_number(adapted_3d, "all_3d_mpjpe_joint_coverage") or 0) > 0
        ),
        "wilor_common_detected_mpjpe_within_5_percent": (
            _number(common, "hands") is not None and _number(common, "hands") > 0
            and isinstance(relative_3d, (int, float)) and math.isfinite(relative_3d) and relative_3d <= .05
        ),
    }
    partial_2d_base = (baseline.get("groups") or {}).get("interacting_partial", {})
    partial_2d_adapted = (adapted.get("groups") or {}).get("interacting_partial", {})
    checks["difficult_two_hand_detection_not_degraded"] = _compare(
        partial_2d_adapted, "hand_detected", partial_2d_base, "hand_detected", lambda a, b: a >= b)
    checks["difficult_two_hand_pck_not_degraded"] = _compare(
        partial_2d_adapted, "hand_pck_010", partial_2d_base, "hand_pck_010", lambda a, b: a >= b)
    partial_3d_base = (baseline_3d.get("groups") or {}).get("interacting_partial", {})
    partial_3d_adapted = (adapted_3d.get("groups") or {}).get("interacting_partial", {})
    checks["difficult_two_hand_3d_detection_not_degraded"] = _compare(
        partial_3d_adapted, "hand_detection_rate", partial_3d_base, "hand_detection_rate", lambda a, b: a >= b)
    checks["difficult_two_hand_3d_nmpjpe_not_degraded"] = _compare(
        partial_3d_adapted, "nmpjpe_miss_inclusive", partial_3d_base, "nmpjpe_miss_inclusive", lambda a, b: a <= b)
    details = {
        "baseline_2d": baseline, "adapted_2d": adapted,
        "baseline_3d": baseline_3d, "adapted_3d": adapted_3d,
        "expected_cases": expected_cases, "expected_seeds": sorted(seeds),
    }
    return checks, details


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--eval", required=True, type=Path)
    parser.add_argument("--validation", required=True, type=Path)
    parser.add_argument("--wilor", required=True, type=Path)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--adapter-strength", type=float, required=True)
    parser.add_argument("--expected-cases", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.expected_cases < 1 or not math.isfinite(args.adapter_strength) or args.adapter_strength < 0:
        parser.error("expected cases and adapter strength must be positive")
    root = args.root.resolve()
    eval_root = args.eval.resolve(strict=True)
    validation = json.loads(args.validation.read_text())
    wilor = json.loads(args.wilor.read_text())
    summary = json.loads((eval_root / "summary.json").read_text())
    receipts = sorted(eval_root.glob("*/verification.json"))
    rows = [json.loads(path.read_text()) for path in receipts]
    adapter_sha, manifest_sha = _sha(args.adapter), _sha(args.manifest)
    checks, details = metric_checks(validation, wilor, expected_cases=args.expected_cases, seeds=args.seeds)
    keys = {(row["id"], row["seed"]) for row in rows}
    summary_keys = {(row["id"], row["seed"]) for row in summary}
    checks["case_and_seed_receipts_match"] = (
        len(rows) == len(summary) == args.expected_cases
        and keys == summary_keys and {seed for _, seed in keys} == set(args.seeds)
    )
    checks["receipts_bind_checkpoint_base_manifest_and_budget"] = all(
        row["comparison_adapter_sha256"] == adapter_sha
        and row["base_sha256"] == BASE_SHA
        and row["base_manifest_sha256"] == manifest_sha
        and row["steps"] == 40 and row["mode"] == "global-local"
        and row["adapter_strength"] == args.adapter_strength
        for row in rows
    )
    import torch
    checkpoint = torch.load(args.adapter, map_location="cpu", weights_only=True)
    checkpoint_config = normalized_checkpoint_config(checkpoint)
    checks["selected_architecture_recorded"] = all(
        row.get("adapter_config", {}).get("architecture_version") == 3
        and all(row["adapter_config"].get(key) == value for key, value in checkpoint_config.items())
        and row.get("injection_mask_mode_override") is None
        for row in rows
    )
    checks["all_png_hashes_match"] = all(
        set(row["png_sha256"]) == {"source", "target", "baseline", "lora", "edit_mask", "background"}
        and all(_sha(path.parent / f"{name}.png") == expected for name, expected in row["png_sha256"].items())
        for path, row in zip(receipts, rows)
    )
    paired = [{
        "id": row["id"], "seed": row["seed"],
        "target_delta": row["metrics"]["lora"]["target_mae_0_255"] - row["metrics"]["baseline"]["target_mae_0_255"],
        "background_delta": (row["metrics"]["lora"]["background_mae_0_255"]
                             - row["metrics"]["baseline"]["background_mae_0_255"]),
    } for row in summary]
    target_delta = _mean(row["target_delta"] for row in paired)
    background_delta = _mean(row["background_delta"] for row in paired)
    checks["target_mae_improved_in_more_than_half_cases"] = (
        target_delta is not None and target_delta < 0
        and sum(row["target_delta"] < 0 for row in paired) > len(paired) / 2
    )
    checks["background_mae_increase_at_most_0_10"] = background_delta is not None and background_delta <= .10
    seams = validation.get("seam") or []
    outside = _mean(row.get("outside_mae_0_255") for row in seams)
    checks["seam_coverage_complete"] = len(seams) == args.expected_cases
    checks["seam_outside_mae_at_most_0_20"] = outside is not None and outside <= .20
    receipt = {
        "gate": f"contact_hand_{args.arm}_quantitative_validation_v1",
        "passed": all(checks.values()), "checks": checks, "details": details,
        "adapter": str(args.adapter), "adapter_sha256": adapter_sha,
        "adapter_strength": args.adapter_strength,
        "manifest": str(args.manifest), "manifest_sha256": manifest_sha,
        "eval": str(eval_root), "summary_sha256": _sha(eval_root / "summary.json"),
        "validation_sha256": _sha(args.validation), "wilor_sha256": _sha(args.wilor),
        "target_mae_delta": target_delta, "source_background_mae_delta": background_delta,
        "seam_outside_mae": outside,
        "not_tested": ["anonymous_anatomy_review", "contact_precision_recall",
                       "occlusion_depth_order_review", "independent_part_appearance_metric"],
        "scope": "quantitative held-out gate only; not final S2 admission while not_tested requirements remain",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False))
    if not receipt["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
