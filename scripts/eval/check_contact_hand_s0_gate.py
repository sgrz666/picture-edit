#!/usr/bin/env python3
"""Apply the predeclared corrected-cache S0 gate without using test rows."""

import argparse
import hashlib
import json
import math
from pathlib import Path


BASE_SHA = "ee1727122c0e8f0533199fc284224de93dda7db5362c4485c4ff9be6e2adfaa5"


def mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--eval", type=Path)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--adapter-strength", type=float, default=1.)
    parser.add_argument("--arm", default="wrist3")
    args = parser.parse_args(argv)
    if not math.isfinite(args.adapter_strength) or args.adapter_strength < 0:
        parser.error("adapter strength must be finite and nonnegative")
    root = args.root.resolve()
    arm = args.arm
    adapter = args.adapter or root / f"output/s0-{arm}-fixed-step100.pt"
    eval_root = args.eval or root / f"output/s0-{arm}-fixed-eval-smoke-v1"
    score_path = args.scores or root / f"report/s0-{arm}-fixed-sdpose-smoke-v1/scores.json"
    summary_path = eval_root / "summary.json"
    val_manifest = root / "input/val-global-v1/manifest.jsonl"
    for path in (adapter, score_path, summary_path, val_manifest):
        if not path.is_file():
            raise FileNotFoundError(path)
    adapter_sha = sha256(adapter)
    manifest_sha = sha256(val_manifest)
    scores = json.loads(score_path.read_text())
    summary = json.loads(summary_path.read_text())
    baseline, adapted = scores["summary"]["baseline"], scores["summary"]["lora"]
    receipts = sorted(eval_root.glob("*/verification.json"))
    receipt_rows = [json.loads(path.read_text()) for path in receipts]
    receipt_keys = {(row["id"], row["seed"]) for row in receipt_rows}
    summary_keys = {(row["id"], row["seed"]) for row in summary}
    receipt_identity_ok = all(
        row["comparison_adapter_sha256"] == adapter_sha
        and row["base_sha256"] == BASE_SHA
        and row["base_manifest_sha256"] == manifest_sha
        and row["steps"] == 40 and row["mode"] == "global-local"
        and row["adapter_strength"] == args.adapter_strength
        for row in receipt_rows
    )
    png_hashes_ok = all(
        set(row["png_sha256"]) == ({"source", "target", "baseline", "lora", "edit_mask", "background"}
                                   if row["mode"] == "global-local" else {"source", "target", "baseline", "lora", "background"})
        and all(sha256(path.parent / f"{name}.png") == expected
                for name, expected in row["png_sha256"].items())
        for path, row in zip(receipts, receipt_rows)
    )
    checks = {
        "evaluator_is_sdpose_wholebody_yolo11x": (
            scores["pose_backend"] == "sdpose"
            and scores["evaluator"]["estimator"] == "SDPose-Wholebody"
            and scores["evaluator"]["detector"] == "YOLO11x"
        ),
        "twelve_paired_cases": baseline["images"] == adapted["images"] == 12 and len(summary) == len(receipt_rows) == 12,
        "case_and_seed_receipts_match": receipt_keys == summary_keys and {seed for _, seed in summary_keys} == {42, 43, 44},
        "receipts_bind_fixed_checkpoint_base_manifest_and_budget": receipt_identity_ok,
        "all_png_hashes_match": png_hashes_ok,
        "eligible_hand_denominator_positive_and_equal": (
            baseline["eligible_hands"] == adapted["eligible_hands"] and baseline["eligible_hands"] > 0
        ),
        "person_detection_preserved": adapted["person_detected"] == 12,
        "hand_detection_not_degraded": adapted["hand_detected"] >= baseline["hand_detected"],
        "pck_improved": adapted["hand_pck_010"] > baseline["hand_pck_010"],
        "wrist_relative_not_degraded": adapted["wrist_relative"] >= baseline["wrist_relative"],
    }
    paired = []
    for row in summary:
        paired.append({
            "id": row["id"], "seed": row["seed"],
            "target_delta": row["metrics"]["lora"]["target_mae_0_255"] - row["metrics"]["baseline"]["target_mae_0_255"],
            "background_delta": row["metrics"]["lora"]["background_mae_0_255"] - row["metrics"]["baseline"]["background_mae_0_255"],
        })
    target_delta = mean(row["target_delta"] for row in paired)
    background_delta = mean(row["background_delta"] for row in paired)
    checks["target_mae_improved_at_least_10_of_12"] = sum(row["target_delta"] < 0 for row in paired) >= 10 and target_delta < 0
    checks["background_mae_increase_at_most_0_10"] = background_delta is not None and background_delta <= .10
    receipt = {
        "gate": f"s0_{arm}_fixed_cache_strength_{args.adapter_strength:g}_v1", "passed": all(checks.values()), "checks": checks,
        "adapter_strength": args.adapter_strength,
        "adapter": str(adapter), "adapter_sha256": adapter_sha,
        "validation_manifest": str(val_manifest), "validation_manifest_sha256": manifest_sha,
        "scores_sha256": sha256(score_path), "summary_sha256": sha256(summary_path),
        "baseline": baseline, "adapted": adapted, "paired_cases": paired,
        "target_mae_delta": target_delta, "background_mae_delta": background_delta,
        "scope": "4 fixed validation pairs x seeds 42/43/44; not a 300-pair or multi-subject claim",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    if not receipt["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
