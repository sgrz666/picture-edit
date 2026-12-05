#!/usr/bin/env python3
"""Unblind and summarize anonymous Contact Hand anatomy reviews."""

import argparse
import csv
import json
from pathlib import Path


SCORES = ("finger_count_score", "fusion_score", "occlusion_score", "identity_score")


def _mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def unblind_reviews(review_rows, key_rows):
    key = {(row["case"], int(row["seed"]), row["label"]): row["arm"] for row in key_rows}
    output = []
    for row in review_rows:
        identity = (row["case"], int(row["seed"]), row["label"])
        if identity not in key:
            raise ValueError(f"Unknown blind label {identity}")
        if any(row.get(name) in (None, "") for name in (*SCORES, "preference")):
            raise ValueError(f"missing review scores for {identity}")
        parsed = {name: int(row[name]) for name in SCORES}
        if any(value not in (0, 1, 2) for value in parsed.values()) or row["preference"] not in ("A", "B"):
            raise ValueError(f"Invalid review score for {identity}")
        output.append({**row, **parsed, "arm": key[identity]})
    return output


def summarize_blind_reviews(rows):
    output = {}
    for arm in sorted({row["arm"] for row in rows}):
        selected = [row for row in rows if row["arm"] == arm]
        output[arm] = {
            "reviews": len(selected),
            **{name.removesuffix("_score") + "_mean": _mean(row[name] for row in selected) for name in SCORES},
            "severe_finger_error_rate": _mean(row["finger_count_score"] == 0 for row in selected),
            "severe_fusion_error_rate": _mean(row["fusion_score"] == 0 for row in selected),
            "preference_selected_rate": _mean(row["preference"] == row["label"] for row in selected),
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", required=True, type=Path)
    parser.add_argument("--key", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with args.review.open(newline="", encoding="utf-8") as handle:
        review = list(csv.DictReader(handle))
    key = json.loads(args.key.read_text())["assignments"]
    rows = unblind_reviews(review, key)
    output = {"status": "scored" if rows else "not_tested", "reviews": len(rows),
              "variants": summarize_blind_reviews(rows), "results": rows}
    with args.out.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
