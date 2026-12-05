#!/usr/bin/env python3
"""Summarize matched S1 Hand Prior/Adapter ablations without hiding input differences."""

import argparse
import json
from pathlib import Path

from scripts.eval.audit_contact_hand_comparisons import compare_receipts


EXPERIMENTS = ("E0", "E1", "E2", "E3", "E4", "E5", "E2-standard", "E3-standard")


def _delta(adapted, baseline, name):
    return adapted[name] - baseline[name]


def summarize_arms(arms):
    if len(arms) < 2 or any(not arm.get("receipts") for arm in arms.values()):
        raise ValueError("At least two nonempty ablation arms are required")
    keys = None
    checks = {}
    mismatches = []
    for name, arm in arms.items():
        rows = arm["receipts"]
        arm_keys = {(row["id"], row["seed"]) for row in rows}
        keys = arm_keys if keys is None else keys
        if arm_keys != keys or len(rows) != len(keys):
            checks[f"{name}_case_seed_keys"] = False
        else:
            checks[f"{name}_case_seed_keys"] = True
        if {row["seed"] for row in rows} != {42, 43, 44}:
            checks[f"{name}_three_fixed_seeds"] = False
        else:
            checks[f"{name}_three_fixed_seeds"] = True
    for key in sorted(keys):
        rows = [next(row for row in arm["receipts"] if (row["id"], row["seed"]) == key) for arm in arms.values()]
        for field in ("source", "target", "background"):
            if len({row["png_sha256"].get(field) for row in rows}) != 1:
                mismatches.append({"case": key, "field": field})
        if len({(row["base_manifest_sha256"], row["base_sha256"], row["steps"]) for row in rows}) != 1:
            mismatches.append({"case": key, "field": "base_manifest_or_budget"})
    prior_shas = {row["hand_prior"]["sha256"] for arm in arms.values() for row in arm["receipts"]
                  if row.get("hand_prior") is not None}
    checks["same_prior_sha_when_used"] = len(prior_shas) <= 1
    checks["identical_source_target_and_background"] = not mismatches
    global_arms = {name: arm["receipts"] for name, arm in arms.items()
                   if all(row["mode"] == "global" for row in arm["receipts"])}
    comparison = compare_receipts(global_arms) if len(global_arms) >= 2 else {
        "passed": False, "checks": {"at_least_two_global_arms": False}, "cases": 0,
    }
    checks["matched_global_comparison"] = comparison["passed"]
    if "E5" in arms:
        checks["E5_is_local_refinement"] = all(row["mode"] == "global-local" for row in arms["E5"]["receipts"])
    metrics = {}
    for name, arm in arms.items():
        baseline = arm["validation"]["variants"]["baseline"]
        adapted = arm["validation"]["variants"]["lora"]
        baseline_3d = arm["wilor"]["variants"]["baseline"]
        adapted_3d = arm["wilor"]["variants"]["lora"]
        metrics[name] = {
            "mode": arm["receipts"][0]["mode"],
            "pck_010_delta": _delta(adapted, baseline, "hand_pck_010"),
            "wrist_delta": _delta(adapted, baseline, "wrist_relative"),
            "target_mae_delta": _delta(adapted, baseline, "target_mae_0_255"),
            "source_background_delta": _delta(adapted, baseline, "source_background_mae_0_255"),
            "ssim_delta": _delta(adapted, baseline, "ssim_target"),
            "lpips_delta": _delta(adapted, baseline, "lpips_target"),
            "hand_detection_delta": _delta(adapted, baseline, "hand_detected"),
            "nmpjpe_miss_inclusive_delta": _delta(adapted_3d, baseline_3d, "nmpjpe_miss_inclusive"),
            "common_detected_mpjpe_relative_delta": adapted_3d["common_detected"]["relative_delta"],
            "sdpose": arm["sdpose"]["summary"],
            "validation": arm["validation"]["variants"],
            "wilor": arm["wilor"]["variants"],
        }
    return {
        "passed": all(checks.values()), "checks": checks, "cases": len(keys),
        "arms": sorted(arms), "global_comparison": comparison, "mismatches": mismatches,
        "metrics": metrics,
        "not_tested": {"E6": "reliable Pose2D/Pose3D/Anatomy/Contact auxiliary labels and evaluators are unavailable"},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    root = args.root.resolve(strict=True)
    arms = {}
    for name in EXPERIMENTS:
        mode = "global-local" if name == "E5" else "global"
        eval_root = root / f"output/ablation-s1selected-{name}-{mode}-v1"
        report_root = root / f"report/ablation-s1selected-{name}-{mode}-v1"
        arms[name] = {
            "receipts": [json.loads(path.read_text()) for path in sorted(eval_root.glob("*/verification.json"))],
            "sdpose": json.loads((report_root / "scores.json").read_text()),
            "validation": json.loads((root / f"report/ablation-s1selected-{name}-{mode}-v1-validation.json").read_text()),
            "wilor": json.loads((root / f"report/ablation-s1selected-{name}-{mode}-v1-wilor.json").read_text()),
        }
    report = summarize_arms(arms)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
