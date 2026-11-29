#!/usr/bin/env python3
"""Audit that matched Contact Hand arms share native inputs and inference budget."""

import argparse
import json
from pathlib import Path


def compare_receipts(arms):
    if len(arms) < 2 or any(not rows for rows in arms.values()):
        raise ValueError("At least two nonempty arms are required")
    maps = {}
    for arm, rows in arms.items():
        mapping = {}
        for row in rows:
            key = (row["id"], row["seed"])
            if key in mapping:
                raise ValueError(f"Duplicate case {key} in {arm}")
            mapping[key] = row
        maps[arm] = mapping
    keys = set(next(iter(maps.values())))
    same_cases = all(set(mapping) == keys for mapping in maps.values())
    mismatches = []
    for key in sorted(keys):
        rows = [mapping[key] for mapping in maps.values() if key in mapping]
        for field in ("source", "target", "baseline", "edit_mask", "background"):
            values = {row["png_sha256"].get(field) for row in rows}
            if len(values) != 1:
                mismatches.append({"case": key, "field": field, "values": sorted(map(str, values))})
        if len({(row["steps"], row["mode"]) for row in rows}) != 1:
            mismatches.append({"case": key, "field": "inference_budget"})
    adapted = {row["png_sha256"].get("lora") for key in keys for row in [mapping[key] for mapping in maps.values()]}
    checks = {
        "same_case_seed_keys": same_cases,
        "identical_native_inputs_and_baseline": not mismatches,
        "adapter_outputs_not_all_identical": len(adapted) > 1,
    }
    return {"passed": all(checks.values()), "checks": checks, "cases": len(keys),
            "arms": sorted(arms), "mismatches": mismatches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    arms = {}
    for arm in args.arms:
        directory = args.root / f"output/s0-{arm}-fixed-eval-smoke-v1"
        arms[arm] = [json.loads(path.read_text()) for path in sorted(directory.glob("*/verification.json"))]
    output = compare_receipts(arms)
    with args.out.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))
    if not output["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
