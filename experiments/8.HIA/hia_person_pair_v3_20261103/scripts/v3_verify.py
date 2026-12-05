"""V3 全量校验：逐帧哈希/尺寸、pair 距离复算、split 泄漏、覆盖率与计数。"""
from __future__ import annotations

import math
import struct
import zlib
from collections import Counter, defaultdict
from pathlib import Path

from v3_finalize import (_audit_valid, _dump, _file_sha, _freeze, _indexed_lines,
                         _lines, _load, _motion, _sha, _validate_frame, CHAMP,
                         POSE_FIELDS, SCHEMA, SPLITS)


def _png_hw(path):
    data = Path(path).read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("invalid PNG signature")
    offset = 8
    header = None
    compressed = []
    ended = False
    while offset < len(data):
        if offset + 12 > len(data):
            raise ValueError("truncated PNG")
        size = struct.unpack(">I", data[offset:offset + 4])[0]
        kind = data[offset + 4:offset + 8]
        body = data[offset + 8:offset + 8 + size]
        if offset + size + 12 > len(data) or zlib.crc32(kind + body) != struct.unpack(">I", data[offset + 8 + size:offset + 12 + size])[0]:
            raise ValueError("PNG CRC/truncation")
        offset += size + 12
        if header is None and kind != b"IHDR":
            raise ValueError("PNG must start with IHDR")
        if kind == b"IHDR":
            if header is not None or size != 13:
                raise ValueError("invalid PNG IHDR")
            header = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            compressed.append(body)
        elif kind == b"IEND":
            if size or offset != len(data):
                raise ValueError("invalid PNG IEND")
            ended = True
            break
    if not header or not ended or not compressed:
        raise ValueError("incomplete PNG")
    width, height, depth, color, compression, filtering, interlace = header
    if color not in (0, 2, 4, 6) or depth not in (8, 16) or width <= 0 or height <= 0 or compression or filtering or interlace:
        raise ValueError("PNG requires noninterlaced 8/16-bit grayscale/RGB(A)")
    return [height, width]


def verify_v3(root, check_hashes=True):
    root = Path(root)
    errors = []
    counts = {prefix: {split: {"frames": 0, "pairs": 0} for split in SPLITS}
              for prefix in ("main", "strict")}
    try:
        summary = _load(root / "summary.json")
        registry = _load(root / "split_registry.json")
        audit = _load(root / "quality_gate_audit.json")
        expected = _load(root / "provenance/expected_counts.json")
        _audit_valid(audit)
        if summary.get("schema") != SCHEMA or registry.get("schema") != SCHEMA:
            raise ValueError("wrong V3 schema")
        if summary.get("split_protocol") != "video" or registry.get("split_protocol") != "video":
            raise ValueError("VIDEO protocol required")
        if summary.get("partial") is not False:
            raise ValueError("partial dataset cannot pass verification")
        if expected.get("partial") is not False:
            raise ValueError("partial expected_counts cannot pass verification")
        if summary.get("quality_gate_id") != audit.get("gate_id") or summary.get("gate_config_sha256") != audit.get("gate_config_sha256"):
            errors.append("gate reference mismatch")
        if summary.get("frozen_splits") != registry.get("frozen_splits"):
            errors.append("frozen registry/summary mismatch")
        frozen = registry.get("frozen_splits") or {}
        expected_frozen = _freeze(frozen)
        if frozen != expected_frozen:
            errors.append("frozen_splits is not canonical")
        for clip, split in CHAMP.items():
            if split not in frozen.get(clip, []):
                errors.append("CHAMP frozen table changed")
        groups = registry.get("groups") or []
        by_group = {group["group_id"]: group for group in groups}
        if len(by_group) != len(groups):
            errors.append("duplicate registry group IDs")
        for group in groups:
            if group.get("split") not in (*SPLITS, "quarantine"):
                errors.append("invalid group split")
            if group.get("frame_count", 0) < 0:
                errors.append("invalid group frame_count")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return {"passed": False, "ok": False, "errors": [f"V3 metadata: {exc}"], "counts": counts}

    refs = {}
    owners = {key: {} for key in ("clip_id", "source_video_sha256", "rgb_sha256")}
    group_counts = Counter()
    status_counts = {name: Counter() for name in ("hand_a", "hand_b")}
    strata_counts = Counter()
    expected_strict = set()
    seen_strict = set()
    strict_clips = {split: set() for split in SPLITS}
    clips_by_split = {split: set() for split in SPLITS}

    def resolve(path):
        return Path(path) if Path(path).is_absolute() else root / path

    try:
        for split in SPLITS:
            manifest_path = root / f"manifests/{split}.jsonl"
            for position, row in _indexed_lines(manifest_path):
                counts["main"][split]["frames"] += 1
                frame_id = row.get("frame_id", "unknown")
                try:
                    _validate_frame(row, audit, legacy=bool(row.get("legacy")))
                    if row.get("schema") != SCHEMA or row.get("split") != split or frame_id in refs:
                        raise ValueError("frame schema/split/duplicate mismatch")
                    group = by_group[row["group_id"]]
                    if group["split"] != split or row["clip_id"] not in group["clip_ids"]:
                        raise ValueError("group membership mismatch")
                    group_counts[group["group_id"]] += 1
                    clips_by_split[split].add(row["clip_id"])
                    for key, seen in owners.items():
                        if row[key] in seen and seen[row[key]] != split:
                            errors.append(f"{key} leaks across splits")
                        seen[row[key]] = split
                    if _png_hw(resolve(row["rgb_path"])) != row["original_hw"]:
                        raise ValueError("PNG original dimensions mismatch")
                    if check_hashes and _file_sha(resolve(row["rgb_path"])) != row["rgb_sha256"]:
                        raise ValueError("RGB SHA256 mismatch")
                    pose = _load(resolve(row["pose_path"]))
                    for key in POSE_FIELDS:
                        if pose.get(key) != row[key]:
                            raise ValueError(f"pose JSON {key} mismatch")
                    for key in ("hand_raw_pose_usable", "hand_landmarks21", "hand_landmarks_source"):
                        if key in pose and pose[key] != row.get(key):
                            raise ValueError(f"pose JSON {key} mismatch")
                    refs[frame_id] = {"row": row, "split": split,
                                      "row_hash": _sha(_dump(row)),
                                      "manifest_location": (str(manifest_path), position)}
                    for name in status_counts:
                        status_counts[name][row[name + "_status"]] += 1
                    strata_counts[row["quality"]["audit_stratum"]] += 1
                    if row["quality"]["strict_subset"]:
                        expected_strict.add(frame_id)
                        strict_clips[split].add(row["clip_id"])
                except (OSError, ValueError, KeyError, TypeError, AttributeError, zlib.error) as exc:
                    errors.append(f"frame {frame_id}: {exc}")
            for row in _lines(root / f"strict/manifests/{split}.jsonl"):
                counts["strict"][split]["frames"] += 1
                frame_id = row.get("frame_id")
                if (frame_id in seen_strict or frame_id not in expected_strict
                        or refs.get(frame_id, {}).get("split") != split
                        or refs.get(frame_id, {}).get("row_hash") != _sha(_dump(row))):
                    errors.append("strict frame is not an identical main-set strict member")
                seen_strict.add(frame_id)
        if expected_strict != seen_strict:
            errors.append("strict frame subset is incomplete")
        for group in groups:
            if group["split"] != "quarantine" and group_counts[group["group_id"]] != group["frame_count"]:
                errors.append("registry frame count mismatch")
        for a, b in registry.get("duplicate_links", []):
            if a in owners["clip_id"] and b in owners["clip_id"] and owners["clip_id"][a] != owners["clip_id"][b]:
                errors.append("true duplicate link crosses splits")

        main_pairs = {}
        strict_pair_ids = set()
        actual_strict_ids = set()
        targets = Counter()
        paired_ids = set()
        pair_cfg = summary.get("pair_config") or {}
        min_gap = float(pair_cfg.get("min_time_gap_sec", .25))
        max_sources = int(pair_cfg.get("max_sources_per_target", 8))
        distance_cfg = {"confidence_threshold": float(pair_cfg.get("confidence_threshold", .3)),
                        "min_pose_distance": float(pair_cfg.get("min_pose_distance", .06)),
                        "min_hand_distance": float(pair_cfg.get("min_hand_distance", .10)),
                        "min_face_distance": float(pair_cfg.get("min_face_distance", .06))}
        for split in SPLITS:
            for pair in _lines(root / f"pairs_{split}.jsonl"):
                counts["main"][split]["pairs"] += 1
                try:
                    source_id, target_id = pair["source_frame_id"], pair["target_frame_id"]
                    source, target = refs.get(source_id), refs.get(target_id)
                    if source is None or target is None:
                        raise ValueError("pair references unknown frame")
                    a, b = source["row"], target["row"]
                    if source_id == target_id or a["rgb_sha256"] == b["rgb_sha256"]:
                        raise ValueError("pair self/content violation")
                    if source["split"] != split or target["split"] != split:
                        raise ValueError("pair split mismatch")
                    if a["clip_id"] != b["clip_id"]:
                        raise ValueError("pair crosses clips")
                    if pair.get("schema") != SCHEMA or pair.get("split") != split or pair.get("clip_id") != b["clip_id"] or pair.get("person_id") != b["person_id"]:
                        raise ValueError("pair metadata mismatch")
                    for prefix, row in (("source", a), ("target", b)):
                        for suffix, key in (("rgb_path", "rgb_path"), ("pose_path", "pose_path"), ("loss_mask", "loss_mask")):
                            if pair[prefix + "_" + suffix] != row[key]:
                                raise ValueError("pair paths/loss_mask mismatch")
                    gap = abs(a["timestamp_sec"] - b["timestamp_sec"])
                    if gap + 1e-9 < min_gap or not math.isclose(gap, pair["time_gap_sec"], abs_tol=1e-9):
                        raise ValueError("pair temporal gap mismatch")
                    distances, reasons, score = _motion(a, b, distance_cfg)
                    if not reasons or pair["selection_reason"] != reasons:
                        raise ValueError("pair selection reasons invalid")
                    for key, value in {**distances, "distance": score}.items():
                        actual = pair[key]
                        if (value is None and actual is not None) or (
                                value is not None and (not isinstance(actual, (int, float)) or not math.isclose(value, actual, abs_tol=1e-9))):
                            raise ValueError(f"pair {key} mismatch")
                    pair_id = _sha(source_id + "\0" + target_id)
                    if pair["pair_id"] != pair_id or pair_id in main_pairs:
                        raise ValueError("pair ID/duplicate mismatch")
                    targets[target_id] += 1
                    if targets[target_id] > max_sources:
                        raise ValueError("too many sources per target")
                    if pair.get("cross_shot") is not (a["shot_id"] != b["shot_id"]):
                        raise ValueError("pair cross_shot mismatch")
                    main_pairs[pair_id] = _sha(_dump(pair))
                    paired_ids.add(source_id)
                    paired_ids.add(target_id)
                    if a["quality"]["strict_subset"] and b["quality"]["strict_subset"]:
                        strict_pair_ids.add(pair_id)
                except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                    errors.append(f"pair: {exc}")
            for pair in _lines(root / f"strict/pairs_{split}.jsonl"):
                counts["strict"][split]["pairs"] += 1
                pair_id = pair.get("pair_id")
                if (pair_id in actual_strict_ids or pair_id not in strict_pair_ids
                        or pair.get("split") != split or main_pairs.get(pair_id) != _sha(_dump(pair))):
                    errors.append("strict pair is not an identical strict main pair")
                actual_strict_ids.add(pair_id)
        if strict_pair_ids != actual_strict_ids:
            errors.append("strict pair subset is incomplete")
        if counts["main"] != summary["splits"] or counts["strict"] != summary["strict_splits"]:
            errors.append("summary counts mismatch")
        actual_clips = {split: len(clips_by_split[split]) for split in SPLITS}
        actual_groups = {split: sum(group["split"] == split for group in groups) for split in SPLITS}
        actual_strict_clips = {split: len(strict_clips[split]) for split in SPLITS}
        if actual_clips != summary["split_clip_counts"] or actual_groups != summary["split_group_counts"] or actual_strict_clips != summary["strict_clip_counts"]:
            errors.append("summary clip/group counts mismatch")
        if {name: dict(value) for name, value in status_counts.items()} != summary["hand_status_counts"] or dict(strata_counts) != summary["audit_stratum_counts"]:
            errors.append("summary quality status/stratum counts mismatch")
        if summary.get("unpaired_frames") != len(refs) - len(paired_ids):
            errors.append("summary unpaired_frames mismatch")
        total_clips = len({ref["row"]["clip_id"] for ref in refs.values()})
        if expected.get("frames") != len(refs) or expected.get("clips") != total_clips:
            errors.append("expected_counts coverage mismatch")
        if expected.get("records") != summary.get("source_records_read"):
            errors.append("records count mismatch")
        if expected.get("expected_records") is not None and expected.get("records", 0) < expected["expected_records"]:
            errors.append("record coverage is incomplete")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        errors.append(f"V3 manifest verification: {exc}")
    return {"schema": SCHEMA, "passed": not errors, "ok": not errors,
            "errors": errors, "counts": counts, "check_hashes": bool(check_hashes)}


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--release", required=True)
    parser.add_argument("--no-hashes", action="store_true")
    args = parser.parse_args()
    result = verify_v3(args.release, check_hashes=not args.no_hashes)
    print(json.dumps(result, ensure_ascii=False))
    raise SystemExit(0 if result["passed"] else 1)
