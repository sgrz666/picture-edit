#!/usr/bin/env python3
"""Audit the real unique-pair and full-condition contract for an S2 InterHand export."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _quota(limit):
    from src.pose_control.contact_hand_adapter.interhand_quality import PAIR_QUOTAS

    result = {name: math.floor(limit * weight) for name, weight in PAIR_QUOTAS.items()}
    remainder = limit - sum(result.values())
    order = sorted(result, key=lambda name: (-(limit * PAIR_QUOTAS[name] - result[name]), name))
    for name in order[:remainder]:
        result[name] += 1
    return result


def audit_rows(rows, *, expected_rows=10000, excluded_pair_ids=(), expected_split="train"):
    from src.pose_control.contact_hand_adapter.interhand_quality import THRESHOLDS

    rows = list(rows)
    identifiers = [row.get("id") for row in rows]
    categories = Counter()
    motion_bins = Counter()
    excluded = set(excluded_pair_ids)
    problems = {
        "missing_id": [], "invalid_split": [], "invalid_mode": [], "invalid_source_refs": [],
        "same_view_sequence": [], "distinct_source_target_sha": [], "frame_gap": [],
        "quality_thresholds": [], "category_hand_type": [], "missing_assets": [],
    }
    for index, row in enumerate(rows):
        label = row.get("id", f"row-{index}")
        if not isinstance(label, str) or not label:
            problems["missing_id"].append(index)
        if row.get("split") != expected_split:
            problems["invalid_split"].append(label)
        if row.get("mode") != "global":
            problems["invalid_mode"].append(label)
        refs = row.get("source_refs") or []
        if len(refs) != 1:
            problems["invalid_source_refs"].append(label)
            continue
        source, target = refs[0], row.get("target") or {}
        source_path, target_path = source.get("path"), target.get("path")
        if not source_path or not target_path:
            problems["missing_assets"].append(label)
            continue
        if PurePosixPath(source_path).parent != PurePosixPath(target_path).parent:
            problems["same_view_sequence"].append(label)
        if not source.get("sha256") or source.get("sha256") == target.get("sha256"):
            problems["distinct_source_target_sha"].append(label)
        info = row.get("interhand") or {}
        first, second = info.get("source_frame"), info.get("target_frame")
        if not isinstance(first, int) or not isinstance(second, int) or not 12 <= second - first <= 180:
            problems["frame_gap"].append(label)
        quality = info.get("quality") or {}
        category = quality.get("category")
        categories[category] += 1
        motion_bins[quality.get("motion_bin")] += 1
        rgb_ok = all(
            isinstance((quality.get(view) or {}).get(field), (int, float))
            and quality[view][field] >= THRESHOLDS[threshold]
            for view in ("source_rgb", "target_rgb")
            for field, threshold in (("min_hand_pixels", "minimum_hand_pixels"),
                                     ("min_sharpness", "minimum_sharpness"))
        )
        strength = quality.get("motion_strength")
        if not rgb_ok or not isinstance(strength, (int, float)) or strength < 1.:
            problems["quality_thresholds"].append(label)
        hand_type = info.get("hand_type")
        if category not in ("left", "right", "interacting", "interacting_partial"):
            problems["category_hand_type"].append(label)
        elif category in ("left", "right") and hand_type != category:
            problems["category_hand_type"].append(label)
        elif category in ("interacting", "interacting_partial") and hand_type != "interacting":
            problems["category_hand_type"].append(label)
        for field in ("condition", "source_condition"):
            asset = row.get(field) or {}
            if not asset.get("path") or not asset.get("sha256"):
                problems["missing_assets"].append(label)

    target_quota = _quota(expected_rows)
    category_counts = {name: categories[name] for name in target_quota}
    checks = {
        "row_count": len(rows) == expected_rows,
        "unique_pair_ids": len(identifiers) == len(set(identifiers)) and not problems["missing_id"],
        "category_quota": dict(category_counts) == target_quota,
        "excluded_pair_overlap_zero": not (set(identifiers) & excluded),
        **{name: not values for name, values in problems.items() if name != "missing_id"},
    }
    return {
        "passed": all(checks.values()), "checks": checks, "rows": len(rows), "split": expected_split,
        "unique_pair_ids": len(set(identifiers)), "categories": category_counts,
        "category_quota_target": target_quota, "motion_bins": dict(sorted(motion_bins.items())),
        "excluded_pair_overlap": len(set(identifiers) & excluded),
        "problem_counts": {name: len(values) for name, values in problems.items()},
        "problem_examples": {name: values[:20] for name, values in problems.items() if values},
    }


def _resolve(base, asset):
    return (base / asset["path"]).resolve(strict=True)


def audit_assets(rows, manifest, *, image_root=None):
    from src.pose_control.contact_hand_adapter.runtime import load_condition
    from src.pose_edit.common import sha256_file

    base = manifest.parent
    counts = Counter()
    errors = []
    for row in rows:
        label = row["id"]
        try:
            source_path = _resolve(base, row["source_refs"][0])
            target_path = _resolve(base, row["target"])
            condition_path = _resolve(base, row["condition"])
            source_condition_path = _resolve(base, row["source_condition"])
            if image_root is not None:
                source_path.relative_to(image_root)
                target_path.relative_to(image_root)
            assets = (
                (source_path, row["source_refs"][0]["sha256"]),
                (target_path, row["target"]["sha256"]),
                (condition_path, row["condition"]["sha256"]),
                (source_condition_path, row["source_condition"]["sha256"]),
            )
            for path, expected in assets:
                if sha256_file(path) != expected:
                    raise ValueError(f"asset SHA256 mismatch: {path}")
            condition = load_condition(condition_path).validate()
            source_condition = load_condition(source_condition_path).validate()
            target_hands = condition.present_hands()
            source_hands = source_condition.present_hands()
            if target_hands[2:].any() or source_hands[2:].any():
                raise ValueError("InterHand export illegally occupies B hand slots")
            if condition.person_ids[1] is not None or source_condition.person_ids[1] is not None:
                raise ValueError("InterHand export illegally declares a second person")
            if condition.canvas.fingerprint() != source_condition.canvas.fingerprint():
                raise ValueError("Source and Target conditions use different CanvasSpec fingerprints")
            source_sha = row["source_refs"][0]["sha256"]
            for slot in range(4):
                if condition.appearance_valid is not None and condition.appearance_valid[slot]:
                    if condition.appearance_sources[slot] != source_sha:
                        raise ValueError(f"appearance source SHA mismatch in slot {slot}")
            counts["rows_verified"] += 1
            counts["target_mano_hands"] += int(condition.mano_valid.sum()) if condition.mano_valid is not None else 0
            counts["source_mano_hands"] += int(source_condition.mano_valid.sum()) if source_condition.mano_valid is not None else 0
            counts["source_appearance_hands"] += int(condition.appearance_valid.sum()) if condition.appearance_valid is not None else 0
            counts["target_geometry_map_hands"] += (int(condition.map_valid.amax(dim=(1, 2, 3)).sum())
                                                      if condition.map_valid is not None else 0)
            counts["b_slot_rows"] += int(target_hands[2:].any() or source_hands[2:].any())
        except Exception as error:
            counts["failed_rows"] += 1
            if len(errors) < 50:
                errors.append({"id": label, "error": f"{type(error).__name__}: {error}"})
    return {
        "passed": counts["failed_rows"] == 0 and counts["rows_verified"] == len(rows),
        "counts": dict(counts), "errors": errors,
        "appearance_coverage": counts["source_appearance_hands"] / max(1, 2 * len(rows)),
        "target_mano_coverage": counts["target_mano_hands"] / max(1, 2 * len(rows)),
        "source_mano_coverage": counts["source_mano_hands"] / max(1, 2 * len(rows)),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--expected-rows", type=int, default=10000)
    parser.add_argument("--expected-split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--exclude-manifest", type=Path, action="append")
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--verify-assets", action="store_true")
    args = parser.parse_args(argv)
    if args.expected_rows < 1:
        parser.error("expected rows must be positive")
    manifest = args.manifest.resolve(strict=True)
    payload = manifest.read_bytes()
    rows = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]
    excluded, sources = set(), []
    for path in args.exclude_manifest or ():
        path = path.resolve(strict=True)
        data = path.read_bytes()
        identifiers = [json.loads(line)["id"] for line in data.decode("utf-8").splitlines() if line.strip()]
        excluded.update(identifiers)
        sources.append({"path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "rows": len(identifiers)})
    report = audit_rows(rows, expected_rows=args.expected_rows, excluded_pair_ids=excluded,
                        expected_split=args.expected_split)
    report["manifest"] = str(manifest)
    report["manifest_sha256"] = hashlib.sha256(payload).hexdigest()
    report["excluded_sources"] = sources
    if args.verify_assets:
        report["assets"] = audit_assets(rows, manifest, image_root=args.image_root)
        report["passed"] = report["passed"] and report["assets"]["passed"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
