#!/usr/bin/env python3
"""Merge enriched InterHand pairs into a deduplicated, stratified S1 manifest."""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


QUOTAS = {"left": 200, "right": 200, "interacting": 350, "interacting_partial": 250}


def stratified_sample(rows, quotas, *, seed=142):
    unique = {}
    for row in rows:
        unique.setdefault(row["key"], row)
    rng = random.Random(seed)
    chosen = []
    for category, quota in quotas.items():
        bins = defaultdict(list)
        for row in unique.values():
            if row["category"] == category:
                bins[row.get("motion_bin", "unknown")].append(row)
        if sum(len(items) for items in bins.values()) < quota:
            raise ValueError(f"Category {category} has fewer than {quota} unique pairs")
        for items in bins.values():
            rng.shuffle(items)
        names = sorted(bins)
        for index in range(quota):
            name = names[index % len(names)]
            if not bins[name]:
                alternatives = [key for key in names if bins[key]]
                name = alternatives[0]
            chosen.append(bins[name].pop())
    return chosen


def _asset(path, out):
    from src.pose_edit.common import sha256_file

    return {"path": Path(os.path.relpath(path, out)).as_posix(), "sha256": sha256_file(path)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--heldout", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=142)
    args = parser.parse_args(argv)

    from src.pose_control.contact_hand_adapter.training import load_manifest
    from src.pose_edit.common import sha256_file

    heldout_sha = set()
    for path in args.heldout:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            heldout_sha.add(row["source_refs"][0]["sha256"])
            heldout_sha.add(row["target"]["sha256"])
    candidates = []
    seen = set()
    counters = Counter()
    source_manifests = []
    for path in args.input:
        path = path.resolve(strict=True)
        source_manifests.append({"path": str(path), "sha256": sha256_file(path)})
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            source_sha, target_sha = row["source_refs"][0]["sha256"], row["target"]["sha256"]
            if source_sha in heldout_sha or target_sha in heldout_sha:
                counters["heldout_overlap"] += 1
                continue
            key = f"{source_sha}:{target_sha}"
            if key in seen:
                counters["duplicate_pair"] += 1
                continue
            seen.add(key)
            quality = row.get("interhand", {}).get("quality", {})
            category = quality.get("category", row.get("interhand", {}).get("hand_type"))
            candidates.append({**row, "key": key, "category": category,
                               "motion_bin": quality.get("motion_bin", "unknown"), "_root": path.parent})
    selected = stratified_sample(candidates, QUOTAS, seed=args.seed)
    out = args.out.resolve()
    out.mkdir()
    rows = []
    for item in selected:
        root, row = item["_root"], dict(item)
        row.pop("_root")
        row.pop("key")
        row.pop("category")
        row.pop("motion_bin")
        for field in ("source_refs", "target", "condition", "source_condition"):
            value = row[field]
            if field == "source_refs":
                row[field] = [_asset((root / entry["path"]).resolve(strict=True), out) for entry in value]
            else:
                row[field] = _asset((root / value["path"]).resolve(strict=True), out)
        rows.append(row)
    with (out / "manifest.jsonl").open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    load_manifest(out / "manifest.jsonl")
    categories = Counter(item["category"] for item in selected)
    motions = Counter((item["category"], item["motion_bin"]) for item in selected)
    audit = {"source_manifests": source_manifests, "seed": args.seed, "quotas": QUOTAS,
             "counters": dict(counters), "categories": dict(categories),
             "motion_bins": {"|".join(key): value for key, value in sorted(motions.items())},
             "unique_pairs": len(selected), "heldout_sha_count": len(heldout_sha),
             "manifest_sha256": sha256_file(out / "manifest.jsonl")}
    (out / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    main()
