#!/usr/bin/env python3
"""Require quantitative, ablation, anonymous-anatomy and independent-contact evidence before S2."""

import argparse
import hashlib
import json
from pathlib import Path


def _mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def admission_checks(gate42, gate4344, ablations, review, contact, receipts, adapter_sha, *, min_review_cases=30):
    rows = review.get("results") or []
    by_case = {}
    for row in rows:
        by_case.setdefault((row["case"], row["seed"]), set()).add(row["arm"])
    paired_cases = {key for key, arms in by_case.items() if arms == {"baseline", "lora"}}
    receipt_map = {(row["id"], row["seed"]): row for row in receipts}
    categories = {receipt_map[key]["interhand"]["quality"]["category"] for key in paired_cases if key in receipt_map}
    seeds = {key[1] for key in paired_cases}
    rates = {}
    for arm in ("baseline", "lora"):
        selected = [row for row in rows if row["arm"] == arm]
        rates[arm] = {
            "finger": _mean(row["finger_count_score"] == 0 for row in selected),
            "fusion": _mean(row["fusion_score"] == 0 for row in selected),
            "identity": _mean(row.get("identity_score") for row in selected),
            "occlusion": _mean(row.get("occlusion_score") for row in selected),
        }
    checks = {
        "seed42_quantitative_gate_passed": gate42.get("passed") is True,
        "seed43_44_quantitative_gate_passed": gate4344.get("passed") is True,
        "ablation_inputs_and_summary_passed": ablations.get("passed") is True,
        "adapter_sha_bound_to_both_gates": (
            gate42.get("adapter_sha256") == adapter_sha == gate4344.get("adapter_sha256")
        ),
        "anonymous_review_scored": review.get("status") == "scored",
        "anonymous_review_minimum_paired_cases": len(paired_cases) >= min_review_cases,
        "anonymous_review_all_categories": categories == {"left", "right", "interacting", "interacting_partial"},
        "anonymous_review_three_seeds": seeds == {42, 43, 44},
        "anonymous_finger_errors_not_regressed": (
            rates["lora"]["finger"] is not None and rates["baseline"]["finger"] is not None
            and rates["lora"]["finger"] <= rates["baseline"]["finger"]
        ),
        "anonymous_fusion_errors_not_regressed": (
            rates["lora"]["fusion"] is not None and rates["baseline"]["fusion"] is not None
            and rates["lora"]["fusion"] <= rates["baseline"]["fusion"]
        ),
        "anonymous_identity_not_regressed": (
            rates["lora"]["identity"] is not None and rates["baseline"]["identity"] is not None
            and rates["lora"]["identity"] >= rates["baseline"]["identity"]
        ),
        "anonymous_occlusion_not_regressed": (
            rates["lora"]["occlusion"] is not None and rates["baseline"]["occlusion"] is not None
            and rates["lora"]["occlusion"] >= rates["baseline"]["occlusion"]
        ),
        "independent_contact_subset_passed": (
            contact.get("passed") is True and contact.get("independently_labeled") is True
            and contact.get("cases", 0) > 0
        ),
    }
    details = {
        "paired_review_cases": len(paired_cases), "review_categories": sorted(categories),
        "review_seeds": sorted(seeds), "severe_error_rates": rates,
        "minimum_review_cases": min_review_cases,
        "contact_cases": contact.get("cases", 0),
    }
    return checks, details


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--review-report", type=Path, action="append")
    parser.add_argument("--contact-report", type=Path)
    parser.add_argument("--min-review-cases", type=int, default=30)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.min_review_cases < 1:
        parser.error("minimum review cases must be positive")
    root = args.root.resolve(strict=True)
    load = lambda path: json.loads(path.read_text()) if path is not None and path.is_file() else {
        "status": "not_tested", "passed": False, "results": [],
    }
    gate42 = load(root / f"report/s1-{args.arm}-selected-quantitative-gate-seed42.json")
    gate4344 = load(root / f"report/s1-{args.arm}-selected-quantitative-gate-seed43-44.json")
    ablations = load(root / "report/s1-ablation-summary.json")
    review_reports = [load(path) for path in args.review_report or []]
    review = {"status": "scored" if review_reports and all(item.get("status") == "scored" for item in review_reports) else "not_tested",
              "results": [row for item in review_reports for row in item.get("results", [])]}
    contact = load(args.contact_report)
    receipts = []
    for suffix in ("seed42", "seed43-44"):
        directory = root / f"output/s1-{args.arm}-selected-eval-full-{suffix}"
        receipts.extend(json.loads(path.read_text()) for path in directory.glob("*/verification.json"))
    adapter_sha = _sha(args.adapter)
    checks, details = admission_checks(gate42, gate4344, ablations, review, contact, receipts, adapter_sha,
                                       min_review_cases=args.min_review_cases)
    report = {
        "passed": all(checks.values()), "checks": checks, "details": details,
        "adapter_sha256": adapter_sha,
        "inputs": {
            "seed42_gate": str(root / f"report/s1-{args.arm}-selected-quantitative-gate-seed42.json"),
            "seed43_44_gate": str(root / f"report/s1-{args.arm}-selected-quantitative-gate-seed43-44.json"),
            "ablations": str(root / "report/s1-ablation-summary.json"),
            "review": [str(path) for path in args.review_report or []],
            "contact": None if args.contact_report is None else str(args.contact_report),
        },
        "scope": "final S1 admission; E6 remains not_tested and is not represented as a passed auxiliary-loss arm",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
