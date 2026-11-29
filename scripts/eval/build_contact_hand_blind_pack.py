#!/usr/bin/env python3
"""Build an anonymous A/B hand-anatomy review pack and a separate private key."""

import argparse
import csv
import json
from pathlib import Path
import random
import shutil


def assign_labels(cases, *, seed):
    rng = random.Random(seed)
    rows = []
    for case, case_seed in cases:
        arms = ["baseline", "lora"]
        rng.shuffle(arms)
        for label, arm in zip(("A", "B"), arms):
            rows.append({"case": case, "seed": case_seed, "label": label, "arm": arm})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--key-out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args()
    if args.out.exists() or args.key_out.exists():
        raise FileExistsError("Blind pack and private key must be new artifacts")
    receipts = sorted(args.eval.glob("*/verification.json"))
    if not receipts:
        raise ValueError("No evaluation receipts found")
    cases = [(json.loads(path.read_text())["id"], json.loads(path.read_text())["seed"]) for path in receipts]
    assignments = assign_labels(cases, seed=args.seed)
    by_case = {(case, seed): path.parent for (case, seed), path in zip(cases, receipts)}
    (args.out / "images").mkdir(parents=True)
    reviewer = []
    for row in assignments:
        source_dir = by_case[(row["case"], row["seed"])]
        stem = f"{row['case']}-seed{row['seed']}"
        image_name = f"{stem}-{row['label']}.png"
        shutil.copyfile(source_dir / f"{row['arm']}.png", args.out / "images" / image_name)
        for name in ("source", "target"):
            reference = args.out / "images" / f"{stem}-{name}.png"
            if not reference.exists():
                shutil.copyfile(source_dir / f"{name}.png", reference)
        reviewer.append({
            "case": row["case"], "seed": row["seed"], "label": row["label"], "image": f"images/{image_name}",
            "source_ref": f"images/{stem}-source.png", "target_ref": f"images/{stem}-target.png",
            "finger_count_score": "", "fusion_score": "", "occlusion_score": "", "identity_score": "",
            "preference": "", "notes": "",
        })
    with (args.out / "review.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(reviewer[0]))
        writer.writeheader()
        writer.writerows(reviewer)
    (args.out / "README.txt").write_text(
        "Anonymous A/B review. Do not open the private key until all scores are submitted. "
        "Scores: 0=worst, 1=acceptable, 2=good. Check finger count, fusion, occlusion ordering, identity preservation, and A/B preference.\n",
        encoding="utf-8",
    )
    args.key_out.parent.mkdir(parents=True, exist_ok=True)
    with args.key_out.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps({"seed": args.seed, "assignments": assignments}, indent=2) + "\n")
    print(json.dumps({"review_rows": len(reviewer), "cases": len(cases), "out": str(args.out)}))


if __name__ == "__main__":
    main()
