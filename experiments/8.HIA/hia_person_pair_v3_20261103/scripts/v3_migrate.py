"""V3 旧帧迁移：按新膝盖+单手+无糊手门重判 v2 主集，硬链接合格帧。

不重跑模型；不移动/删除旧文件；跨设备直接失败，不复制。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid

import numpy as np

from v3_body import body_state
from v3_frame_quality import replay_hand_decision
from v3_quality import DEFAULT_CONFIG

SPLITS = ("train", "val", "test")
HAND_ALLOWED = ("visible_clear", "occluded", "out_of_frame")
LEGACY_RELEASE = "HIA_v2_20261027"
LEGACY_POLICY = "bounds_raw_region_usability_v2"


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    staging = path.parent / ".metadata_staging"
    staging.mkdir(exist_ok=True)
    temp = staging / (uuid.uuid4().hex + "_" + path.name)
    with temp.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        handle.flush()
        os.fsync(handle.fileno())
    os.link(temp, path)


def filtered_quality_config(raw):
    result = json.loads(json.dumps(DEFAULT_CONFIG))
    for section in ("body", "face", "hand"):
        for key, value in (raw or {}).get(section, {}).items():
            if key in result[section]:
                result[section][key] = value
    return result


def _quality_sha(raw_config):
    return hashlib.sha256(json.dumps(filtered_quality_config(raw_config), sort_keys=True).encode()).hexdigest()


def _old_manifest_rows(legacy_root):
    root = Path(legacy_root) / "release" / "manifests"
    for split in SPLITS:
        path = root / (split + ".jsonl")
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield split, json.loads(line)


def _new_frame_index(pool_root, clip_id):
    path = Path(pool_root) / "records" / (clip_id + ".json")
    if not path.is_file():
        return set(), set()
    record = json.loads(path.read_text())
    by_index, by_sha = set(), set()
    for frame in record.get("frames", []):
        by_index.add(frame.get("frame_idx"))
        if frame.get("pixel_sha256"):
            by_sha.add(frame["pixel_sha256"])
    return by_index, by_sha


def _recompute_mask(row, pose, hand_usable):
    candidate = np.asarray(pose["candidate"], dtype=float)
    confidence = np.asarray(pose["confidence"], dtype=float)
    height, width = row["original_hw"]
    valid = (confidence >= .3) & (candidate[:, 0] >= 0) & (candidate[:, 0] < width) \
        & (candidate[:, 1] >= 0) & (candidate[:, 1] < height)
    mapping = pose.get("hand_block_slices", {"hand_a": [92, 113], "hand_b": [113, 134]})
    raw_usable = pose.get("hand_raw_pose_usable", {})
    for name in ("hand_a", "hand_b"):
        start, end = mapping.get(name, mapping.get(name[-1], [92, 113] if name == "hand_a" else [113, 134]))
        if not hand_usable.get(name) or not raw_usable.get(name, True):
            valid[start:end] = False
    return valid.tolist(), np.where(valid, confidence, 0.).tolist()


def replay_frame(row, old_split, raw_config, gate_id, config_sha, old_pose):
    """返回 (accepted, new_row, reason)。纯 JSON 重判，不调用模型。"""
    old_quality = row.get("quality") or {}
    old_body = old_quality.get("body") or {}
    detection = {"candidate": row["candidate"], "confidence": row["confidence"],
                 "area_share": old_body.get("area_share"),
                 "second_to_primary_ratio": old_body.get("second_to_primary_ratio"),
                 "primary_box": old_body.get("primary_box")}
    body = body_state(detection, row["original_hw"], raw_config.get("body", {}))
    face_ok = row.get("face_usable") is True and old_quality.get("face", {}).get("usable") is True
    hands = {}
    for name in ("hand_a", "hand_b"):
        hands[name] = replay_hand_decision((old_quality.get("hands") or {}).get(name, {}), raw_config)
    status_ok = all(hand["status"] in HAND_ALLOWED for hand in hands.values())
    any_trainable = any(hand["trainable"] for hand in hands.values())
    reasons = list(body.get("reasons", []))
    if not face_ok:
        reasons.append("face_not_present")
    if not status_ok:
        reasons.append("hand_status_not_allowed")
    if not any_trainable:
        reasons.append("no_hand_trainable")
    accepted = bool(body.get("full_above_knee") and face_ok and status_ok and any_trainable)
    if not accepted:
        return False, None, reasons

    losses = {"body": True, "face": True,
              "hand_a": bool(hands["hand_a"]["trainable"]),
              "hand_b": bool(hands["hand_b"]["trainable"])}
    strict = bool(losses["hand_a"] and losses["hand_b"])
    valid, effective = _recompute_mask(row, old_pose, {name: hands[name]["trainable"]
                                                       for name in ("hand_a", "hand_b")})
    new_quality = dict(old_quality)
    new_quality.update(main_pass=True, strict_subset=strict, reasons=[], loss_mask=losses,
                       body=body, hands=hands, face=old_quality.get("face", {}),
                       hand_any_trainable=any_trainable,
                       hand_any_clear=any(hands[name]["status"] == "visible_clear"
                                          for name in ("hand_a", "hand_b")),
                       hand_status_ok=True,
                       gate_id=gate_id, gate_config_sha256=config_sha,
                       audit_stratum="legacy|face_present|body_kneeup|" + "|".join(
                           f"{name}:{hands[name]['status']}:{'trainable' if hands[name]['trainable'] else 'no_supervision'}"
                           for name in ("hand_a", "hand_b")),
                       threshold_status="v3_legacy_replay")
    pose_record = {key: old_pose[key] for key in ("candidate", "confidence", "hand_block_slices",
                                                 "hand_raw_pose_usable", "hand_landmarks21",
                                                 "hand_landmarks_source") if key in old_pose}
    pose_record.update(valid_keypoint_mask=valid, effective_confidence=effective,
                       keypoint_visibility_policy=LEGACY_POLICY,
                       coordinate_space=old_pose.get("coordinate_space", "original_pixel"),
                       raw_response_semantics=old_pose.get("raw_response_semantics", "dwpose_simcc_not_probability"))
    new_row = dict(row)
    for key in ("candidate", "confidence", "hand_block_slices", "hand_raw_pose_usable",
                "hand_landmarks21", "hand_landmarks_source"):
        if key in pose_record:
            new_row[key] = pose_record[key]
    new_row.update(schema="hia_rgb_pose_v3", person_id=row["clip_id"],
                   pose_path=None, valid_keypoint_mask=valid, effective_confidence=effective,
                   keypoint_visibility_policy=LEGACY_POLICY,
                   hand_body_wrist_indices={"hand_a": 4, "hand_b": 7},
                   face_usable=True,
                   hand_a_usable=losses["hand_a"], hand_b_usable=losses["hand_b"],
                   hand_a_status=hands["hand_a"]["status"], hand_b_status=hands["hand_b"]["status"],
                   loss_mask=losses, quality=new_quality,
                   motion={"motion_score": None, "motion_max_joint": None,
                           "motion_percentile": None, "motion_window_sec": 0.,
                           "motion_source": "legacy_sparse"},
                   selection={"rank": None, "reason": "legacy_replay", "motion_score": None},
                   legacy={"release": LEGACY_RELEASE, "old_split": old_split,
                           "old_frame_id": row["frame_id"], "replay": "v3_kneeup_strict"})
    return True, (new_row, pose_record), []


def migrate(legacy_root, pool_root, out_root, config_path, gate_id):
    raw_config = json.loads(Path(config_path).read_text())
    config_sha = _quality_sha(raw_config)
    pool_root, out_root = Path(pool_root), Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    legacy_frames_path = out_root / "legacy_frames.jsonl"
    if legacy_frames_path.exists():
        raise FileExistsError(legacy_frames_path)
    audit, conflicts, rows_by_clip, old_split_by_clip = [], [], {}, {}
    new_index_cache = {}
    stats = {"read": 0, "accepted": 0, "rejected": 0, "duplicate_new_pool": 0,
             "conflicts": 0, "per_split": {split: {"read": 0, "accepted": 0}
                                           for split in SPLITS},
             "reject_reasons": {}}
    for old_split, row in _old_manifest_rows(legacy_root):
        stats["read"] += 1
        stats["per_split"][old_split]["read"] += 1
        clip = row["clip_id"]
        old_split_by_clip.setdefault(clip, old_split)
        if clip not in new_index_cache:
            new_index_cache[clip] = _new_frame_index(pool_root, clip)
        by_index, by_sha = new_index_cache[clip]
        if row.get("frame_idx") in by_index or row.get("pixel_sha256") in by_sha:
            stats["duplicate_new_pool"] += 1
            continue
        old_pose_path = Path(row["pose_path"])
        if not old_pose_path.is_file():
            conflicts.append({"clip_id": clip, "frame_id": row["frame_id"],
                              "reason": "legacy_pose_missing", "path": str(old_pose_path)})
            stats["conflicts"] += 1
            continue
        old_pose = json.loads(old_pose_path.read_text())
        accepted, payload, reasons = replay_frame(row, old_split, raw_config, gate_id, config_sha, old_pose)
        if not accepted:
            stats["rejected"] += 1
            for reason in reasons:
                stats["reject_reasons"][reason] = stats["reject_reasons"].get(reason, 0) + 1
            continue
        new_row, pose_record = payload
        source = Path(row["rgb_path"])
        if not source.is_file():
            conflicts.append({"clip_id": clip, "frame_id": row["frame_id"],
                              "reason": "legacy_rgb_missing", "path": str(source)})
            stats["conflicts"] += 1
            continue
        source_sha = sha_file(source)
        if source_sha != row["rgb_sha256"]:
            conflicts.append({"clip_id": clip, "frame_id": row["frame_id"],
                              "reason": "legacy_rgb_sha_mismatch", "path": str(source),
                              "expected": row["rgb_sha256"], "actual": source_sha})
            stats["conflicts"] += 1
            continue
        destination = pool_root / "persons" / clip / "frames" / (row["frame_id"] + ".png")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if sha_file(destination) == source_sha:
                stats["duplicate_new_pool"] += 1
                continue
            conflicts.append({"clip_id": clip, "frame_id": row["frame_id"],
                              "reason": "destination_differs", "path": str(destination)})
            stats["conflicts"] += 1
            continue
        before = source.stat()
        try:
            os.link(source, destination)
        except OSError as exc:
            conflicts.append({"clip_id": clip, "frame_id": row["frame_id"],
                              "reason": "hardlink_failed", "error": str(exc),
                              "source": str(source), "destination": str(destination)})
            stats["conflicts"] += 1
            continue
        after = source.stat()
        dest_stat = destination.stat()
        if (before.st_ino != after.st_ino or before.st_size != after.st_size
                or before.st_mtime_ns != after.st_mtime_ns or dest_stat.st_ino != after.st_ino):
            raise RuntimeError("hardlink audit failed: source metadata changed")
        pose_path = pool_root / "persons" / clip / "poses" / (row["frame_id"] + ".json")
        new_row["rgb_path"] = str(destination)
        new_row["pose_path"] = str(pose_path)
        if pose_path.exists():
            if json.loads(pose_path.read_text()) != pose_record:
                conflicts.append({"clip_id": clip, "frame_id": row["frame_id"],
                                  "reason": "pose_destination_differs", "path": str(pose_path)})
                stats["conflicts"] += 1
                continue
        else:
            json_new(pose_path, pose_record)
        rows_by_clip.setdefault(clip, []).append(new_row)
        audit.append({"clip_id": clip, "frame_id": row["frame_id"],
                      "source": str(source), "destination": str(destination),
                      "source_inode": int(after.st_ino), "destination_inode": int(dest_stat.st_ino),
                      "source_size": int(after.st_size), "source_mtime_ns": int(after.st_mtime_ns),
                      "rgb_sha256": source_sha, "status": "linked",
                      "source_preexisting_stat_unchanged": True})
        stats["accepted"] += 1
        stats["per_split"][old_split]["accepted"] += 1
    with legacy_frames_path.open("x", encoding="utf-8", newline="\n") as handle:
        for clip in sorted(rows_by_clip):
            for row in rows_by_clip[clip]:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False,
                                        separators=(",", ":")) + "\n")
    frozen = {clip: split for clip, split in old_split_by_clip.items() if split in ("val", "test")}
    json_new(out_root / "legacy_split.json", frozen)
    json_new(out_root / "link_audit.json", {"schema": "hia_legacy_link_audit_v3",
                                            "links": audit})
    json_new(out_root / "replay_report.json", {"schema": "hia_legacy_replay_v3",
                                               "gate_id": gate_id,
                                               "gate_config_sha256": config_sha,
                                               "legacy_release": LEGACY_RELEASE,
                                               "stats": stats,
                                               "frozen_val_test_clips": len(frozen)})
    with (out_root / "conflicts.jsonl").open("x", encoding="utf-8") as handle:
        for row in conflicts:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"stats": stats, "frozen_val_test_clips": len(frozen),
            "legacy_frames": str(legacy_frames_path)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--legacy-root", required=True)
    parser.add_argument("--pool-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--gate-id", default="hia_kneeup_v3_hand_strict_1")
    result = migrate(parser.parse_args().legacy_root, parser.parse_args().pool_root,
                     parser.parse_args().out, parser.parse_args().config, parser.parse_args().gate_id)
    print(json.dumps(result, ensure_ascii=False))
