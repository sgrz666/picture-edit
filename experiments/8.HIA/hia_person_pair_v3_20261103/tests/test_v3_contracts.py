"""V3 契约与反向探针。

覆盖：膝盖以上身体门、运动分数/选帧、单手 trainable 策略、双向配对/8 源、
帧校验、合成 release 的 verify（含篡改反向探针）。
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
CONFIG = json.loads((ROOT / "configs/hia_v3_kneeup_hand_strict_v1.json").read_text(encoding="utf-8"))

import v3_frame_quality
from v3_body import body_state, video_body_gate
from v3_finalize import (_audit_valid, _dump, _freeze, _pairs_v3, _sha,
                         _validate_frame, finalize_v3, SCHEMA)
from v3_frame_quality import assess_frame_v3, replay_hand_decision
from v3_migrate import migrate
from v3_motion import motion_scores, select_frames
from v3_verify import verify_v3


def body_candidate(knee_y=300, ankle_y=380):
    points = [[100, 50], [100, 80], [70, 100], [65, 150], [60, 190],
              [130, 100], [135, 150], [140, 190], [85, 200], [85, knee_y],
              [85, ankle_y], [115, 200], [115, knee_y], [115, ankle_y],
              [95, 45], [105, 45], [90, 55], [110, 55]]
    return points


def body_detection(knee_y=300, ankle_y=380):
    return {"candidate": body_candidate(knee_y, ankle_y),
            "confidence": [0.9] * 18,
            "area_share": 0.5, "second_to_primary_ratio": 0.0,
            "primary_box": [20, 20, 180, 390]}


def test_body_gate_kneeup_and_reverse():
    state = body_state(body_detection(), (400, 200), {})
    assert state["full_above_knee"] is True
    assert state["knee_a_source"] == "direct"
    state = body_state(body_detection(knee_y=395), (400, 200), {})
    assert state["full_above_knee"] is False
    assert "knee_right_too_close_to_bottom" in state["reasons"]
    state = body_state(body_detection(knee_y=420, ankle_y=450), (400, 200), {})
    assert state["full_above_knee"] is False
    assert any("knee" in reason for reason in state["reasons"])


def test_video_body_gate_needs_coverage_and_frames():
    good = [body_state(body_detection(), (400, 200), {}) for _ in range(8)]
    bad = [body_state(body_detection(knee_y=420, ankle_y=450), (400, 200), {}) for _ in range(2)]
    gate = video_body_gate(good + bad, {})
    assert gate["passed"] is True
    gate = video_body_gate(good[:5], {})
    assert gate["passed"] is False
    assert "kneeup_frames_below_minimum" in gate["reasons"]


def make_motion_frames(count=10, hw=(400, 200)):
    frames = []
    for index in range(count):
        points = body_candidate()
        points[4] = [60 + index * 6, 190]
        points[7] = [140 - index * 6, 190]
        frames.append({
            "frame_id": f"c_{index:03d}", "clip_id": "c", "frame_idx": index,
            "timestamp_sec": index * 0.1, "original_hw": list(hw),
            "candidate": points, "confidence": [0.9] * 18,
            "effective_confidence": [0.9] * 18,
            "quality": {"main_pass": True, "strict_subset": False},
        })
    return frames


def test_motion_scores_and_selection_deterministic():
    frames = make_motion_frames()
    motion_scores(frames, delta_sec=.2, min_gap=.1, max_gap=.5)
    assert any(frame["motion"]["motion_score"] > 0 for frame in frames)
    selected = select_frames(frames, max_frames=5, min_frames=4, min_gap=.05)
    assert len(selected) == 5
    assert selected == select_frames(frames, max_frames=5, min_frames=4, min_gap=.05)
    selected_ids = {frame["frame_id"] for frame in selected}
    peak = max(frames, key=lambda frame: frame["motion"]["motion_score"])
    assert peak["frame_id"] in selected_ids


def clear_hand():
    return {"status": "visible_clear", "usable": True,
            "metrics": {"valid": True, "evaluated_pixels": 100, "mask_pixels": 100,
                        "mask_retained_fraction": 1.0, "mask_erosion_px": 0,
                        "laplacian_var": 50., "gradient_mean": 2., "normalized_laplacian": .2,
                        "hf_ratio": .02, "multiscale_ratio": 10.,
                        "native_long_side_px": 60., "native_short_side_px": 40., "aspect_ratio": 1.5},
            "evidence": {"handedness_score": .9}, "reasons": [],
            "bbox_xyxy": [0, 0, 20, 10], "landmarks21": [[10, 5]] * 21,
            "quality_score": 1.}


def test_hand_replay_trainable_and_reverse():
    hand = clear_hand()
    result = replay_hand_decision(hand, CONFIG)
    assert result["status"] == "visible_clear"
    assert result["trainable"] is True
    blurred = copy.deepcopy(hand)
    blurred["metrics"]["laplacian_var"] = 5.
    result = replay_hand_decision(blurred, CONFIG)
    assert result["status"] == "visible_blurry"
    assert result["trainable"] is False


def _base_frame(hand_b_status="out_of_frame", hand_a_usable=True, body_full=True):
    hand_b = {"status": hand_b_status, "usable": False, "trainable": False,
              "evidence": {"method": "test"}, "metrics": {}, "reasons": []}
    return {"face": {"usable": True, "reasons": [], "quality_score": 1.},
            "hands": {"hand_a": {"status": "visible_clear", "usable": hand_a_usable,
                                 "trainable": hand_a_usable, "evidence": {"method": "test"},
                                 "metrics": {}, "reasons": []},
                      "hand_b": hand_b},
            "main_pass": True, "strict_subset": False,
            "loss_mask": {"body": True, "face": True, "hand_a": True, "hand_b": False}}


def test_frame_policy_one_trainable_hand(monkeypatch):
    body = {"full_above_knee": True, "reasons": []}
    face = {"usable": True, "reasons": [], "quality_score": 1.}
    monkeypatch.setattr(v3_frame_quality, "assess_frame",
                        lambda image, detection, hands, config: _base_frame())
    quality = assess_frame_v3(None, {}, {"hand_a": {}, "hand_b": {}}, body, face, None)
    assert quality["main_pass"] is True
    assert quality["loss_mask"] == {"body": True, "face": True, "hand_a": True, "hand_b": False}
    assert quality["strict_subset"] is False

    monkeypatch.setattr(v3_frame_quality, "assess_frame",
                        lambda image, detection, hands, config: _base_frame(hand_b_status="visible_blurry"))
    quality = assess_frame_v3(None, {}, {"hand_a": {}, "hand_b": {}}, body, face, None)
    assert quality["main_pass"] is False
    assert any("hand_b:visible_blurry" in reason for reason in quality["reasons"])

    monkeypatch.setattr(v3_frame_quality, "assess_frame",
                        lambda image, detection, hands, config: _base_frame(hand_a_usable=False))
    quality = assess_frame_v3(None, {}, {"hand_a": {}, "hand_b": {}}, body, face, None)
    assert quality["main_pass"] is False
    assert "no_hand_trainable" in quality["reasons"]

    monkeypatch.setattr(v3_frame_quality, "assess_frame",
                        lambda image, detection, hands, config: _base_frame())
    quality = assess_frame_v3(None, {}, {"hand_a": {}, "hand_b": {}},
                              {"full_above_knee": False, "reasons": ["knee_a_missing"]},
                              face, None)
    assert quality["main_pass"] is False
    assert "body_not_kneeup" in quality["reasons"]


def pair_row(index, shot="s0"):
    points = body_candidate()
    points[3] = [65, 90 + index * 15]
    points[4] = [60, 50 + index * 20]
    points[6] = [135, 90 + index * 15]
    points[7] = [140, 50 + index * 20]
    return {"frame_id": f"c_{index:03d}", "clip_id": "c", "person_id": "c",
            "frame_idx": index, "timestamp_sec": index * 0.3, "shot_id": shot,
            "original_hw": [400, 200], "candidate": points,
            "confidence": [0.9] * 18, "effective_confidence": [0.9] * 18,
            "face_usable": False, "hand_a_usable": False, "hand_b_usable": False,
            "hand_a_status": "out_of_frame", "hand_b_status": "out_of_frame",
            "rgb_sha256": hashlib.sha256(str(index).encode()).hexdigest(),
            "rgb_path": f"/tmp/{index}.png", "pose_path": f"/tmp/{index}.json",
            "loss_mask": {"body": True, "face": False, "hand_a": False, "hand_b": False},
            "quality": {"main_pass": True, "strict_subset": False},
            "motion": {"motion_score": 0.1, "motion_max_joint": 0.1},
            "split": "train"}


def test_pairs_bidirectional_cross_shot_and_cap():
    cfg = {"max_sources_per_target": 8, "min_time_gap_sec": .25,
           "min_pose_distance": .06, "min_hand_distance": .10,
           "min_face_distance": .06, "confidence_threshold": .3}
    rows = [pair_row(index, shot=f"s{index % 2}") for index in range(9)]
    pairs = list(_pairs_v3(rows, cfg, seed=1))
    assert len(pairs) == 9 * 8
    ids = {pair["pair_id"] for pair, _ in pairs}
    forward = _sha("c_000" + "\0" + "c_001")
    reverse = _sha("c_001" + "\0" + "c_000")
    assert forward in ids and reverse in ids and forward != reverse
    assert any(pair["cross_shot"] for pair, _ in pairs)
    targets = {}
    for pair, _ in pairs:
        targets[pair["target_frame_id"]] = targets.get(pair["target_frame_id"], 0) + 1
    assert all(count == 8 for count in targets.values())
    rows = [pair_row(index, shot=f"s{index % 2}") for index in range(10)]
    pairs = list(_pairs_v3(rows, cfg, seed=1))
    targets = {}
    for pair, _ in pairs:
        targets[pair["target_frame_id"]] = targets.get(pair["target_frame_id"], 0) + 1
    assert all(count == 8 for count in targets.values())


def _audit():
    return {"schema": "hia_v3_quality_gate_audit", "gate_id": "gate",
            "gate_config_sha256": "a" * 64,
            "review": {"passed": True,
                       "hand_blind_review": {"n": 60, "false_accept_rate": 0.0},
                       "body_blind_review": {"n": 40, "false_kill_rate": 0.0}}}


def _valid_row(tmp_path):
    clip, frame_id = "000001", "000001_000000"
    height, width = 10, 20
    png = tmp_path / "persons" / clip / "frames" / "frame.png"
    png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(png), np.zeros((height, width, 3), np.uint8))
    points = [[10.0, 5.0]] * 134
    for index, point in enumerate([[10, 1], [10, 2], [7, 2], [6, 4], [5, 6],
                                   [13, 2], [14, 4], [15, 6], [8, 7], [8, 9],
                                   [8, 9.5], [12, 7], [12, 9], [12, 9.5],
                                   [9, 1], [11, 1], [8, 1.5], [12, 1.5]]):
        points[index] = [float(point[0]), float(point[1])]
    confidence = [0.9] * 134
    valid = [True] * 134
    valid[113:134] = [False] * 21
    effective = [score if ok else 0. for score, ok in zip(confidence, valid)]
    hands = {"hand_a": {"status": "visible_clear", "usable": True, "trainable": True,
                        "evidence": {"method": "test"}, "metrics": {}, "reasons": []},
             "hand_b": {"status": "out_of_frame", "usable": False, "trainable": False,
                        "evidence": {"method": "test"}, "metrics": {}, "reasons": []}}
    losses = {"body": True, "face": True, "hand_a": True, "hand_b": False}
    pose = {"candidate": points, "confidence": confidence,
            "valid_keypoint_mask": valid, "effective_confidence": effective,
            "hand_block_slices": {"hand_a": [92, 113], "hand_b": [113, 134]},
            "hand_raw_pose_usable": {"hand_a": True, "hand_b": False},
            "hand_landmarks21": {"hand_a": [[10, 5]] * 21, "hand_b": None},
            "hand_landmarks_source": "mediapipe_native_crop",
            "coordinate_space": "original_pixel",
            "raw_response_semantics": "dwpose_simcc_not_probability",
            "keypoint_visibility_policy": "bounds_raw_region_usability_v3"}
    pose_path = tmp_path / "persons" / clip / "poses" / "frame.json"
    pose_path.parent.mkdir(parents=True, exist_ok=True)
    pose_path.write_text(json.dumps(pose))
    rgb_sha = hashlib.sha256(png.read_bytes()).hexdigest()
    quality = {"main_pass": True, "strict_subset": False, "reasons": [],
               "loss_mask": losses, "face": {"usable": True, "reasons": [], "quality_score": 1.},
               "body": {"full_above_knee": True, "reasons": []},
               "hands": hands, "gate_id": "gate", "gate_config_sha256": "a" * 64,
               "audit_stratum": "face_present|body_kneeup|hand_a:visible_clear:trainable|hand_b:out_of_frame:no_supervision"}
    return {"schema": SCHEMA, "frame_id": frame_id, "clip_id": clip, "person_id": clip,
            "shard": "000", "frame_idx": 0, "timestamp_sec": 0.0,
            "shot_id": clip + ":s000", "source_video_sha256": "b" * 64,
            "original_hw": [height, width], "rgb_path": str(png), "rgb_sha256": rgb_sha,
            "pose_path": str(pose_path), "candidate": points, "confidence": confidence,
            "valid_keypoint_mask": valid, "effective_confidence": effective,
            "hand_block_slices": {"hand_a": [92, 113], "hand_b": [113, 134]},
            "hand_raw_pose_usable": {"hand_a": True, "hand_b": False},
            "hand_landmarks21": {"hand_a": [[10, 5]] * 21, "hand_b": None},
            "hand_landmarks_source": "mediapipe_native_crop",
            "face_usable": True, "hand_a_usable": True, "hand_b_usable": False,
            "hand_a_status": "visible_clear", "hand_b_status": "out_of_frame",
            "loss_mask": losses, "quality": quality,
            "motion": {"motion_score": .1, "motion_max_joint": .1,
                       "motion_percentile": 1., "motion_window_sec": .5,
                       "motion_source": "test"},
            "keypoint_visibility_policy": "bounds_raw_region_usability_v3",
            "hand_body_wrist_indices": {"hand_a": 4, "hand_b": 7},
            "split": "train", "group_id": _sha(clip)}


def test_validate_frame_and_reverse_probes(tmp_path):
    audit = _audit()
    _audit_valid(audit)
    row = _valid_row(tmp_path)
    _validate_frame(row, audit)
    for mutate in (
        lambda value: value.__setitem__("person_id", "other"),
        lambda value: value["quality"].__setitem__("main_pass", False),
        lambda value: value["quality"]["body"].__setitem__("full_above_knee", False),
        lambda value: value["loss_mask"].__setitem__("hand_a", False),
        lambda value: value["valid_keypoint_mask"].__setitem__(0, False),
        lambda value: value.__setitem__("hand_b_status", "visible_blurry"),
        lambda value: value["quality"]["hands"]["hand_b"].__setitem__("status", "visible_blurry"),
    ):
        broken = copy.deepcopy(row)
        mutate(broken)
        with pytest.raises(ValueError):
            _validate_frame(broken, audit)


def _synthetic_release(tmp_path):
    audit = _audit()
    root = tmp_path / "release"
    (root / "manifests").mkdir(parents=True)
    (root / "strict" / "manifests").mkdir(parents=True)
    (root / "provenance").mkdir()
    row = _valid_row(tmp_path)
    row["split"] = "train"
    row["group_id"] = _sha(row["clip_id"])
    (root / "manifests/train.jsonl").write_text(_dump(row) + "\n")
    for split in ("val", "test"):
        (root / f"manifests/{split}.jsonl").write_text("")
        (root / f"strict/manifests/{split}.jsonl").write_text("")
    (root / "strict/manifests/train.jsonl").write_text("")
    for split in ("train", "val", "test"):
        (root / f"pairs_{split}.jsonl").write_text("")
        (root / f"strict/pairs_{split}.jsonl").write_text("")
    audit_text = _dump(audit) + "\n"
    (root / "quality_gate_audit.json").write_text(audit_text)
    frozen = _freeze({})
    registry = {"schema": SCHEMA, "split_protocol": "video", "seed": 1,
                "ratios": [.8, .1, .1], "frozen_splits": frozen,
                "duplicate_links": [],
                "groups": [{"group_id": row["group_id"], "clip_ids": [row["clip_id"]],
                            "frame_count": 1, "frozen_splits": [], "split": "train"}],
                "conflicts": []}
    summary = {"schema": SCHEMA, "split_protocol": "video", "seed": 1,
               "ratios": [.8, .1, .1], "frozen_splits": frozen,
               "input_main_frames": 1, "input_main_clips": 1,
               "source_records_read": 1, "rejected_clips": 0,
               "expected_records": 1, "partial": False,
               "split_clip_counts": {"train": 1, "val": 0, "test": 0},
               "split_group_counts": {"train": 1, "val": 0, "test": 0},
               "strict_clip_counts": {"train": 0, "val": 0, "test": 0},
               "hand_status_counts": {"hand_a": {"visible_clear": 1},
                                      "hand_b": {"out_of_frame": 1}},
               "audit_stratum_counts": {row["quality"]["audit_stratum"]: 1},
               "quarantined_frames": 0,
               "splits": {split: {"frames": 1 if split == "train" else 0, "pairs": 0}
                          for split in ("train", "val", "test")},
               "strict_splits": {split: {"frames": 0, "pairs": 0}
                                 for split in ("train", "val", "test")},
               "frames_per_clip": {"p50": 1}, "pairs_per_clip": {"p50": 0},
               "unpaired_frames": 1,
               "pair_config": {"max_sources_per_target": 8, "source_candidate_budget": None,
                               "min_time_gap_sec": .25, "min_pose_distance": .06,
                               "min_hand_distance": .10, "min_face_distance": .06,
                               "confidence_threshold": .3, "bidirectional": True,
                               "same_person_proxy": "same_clip"},
               "quality_gate_id": audit["gate_id"],
               "gate_config_sha256": audit["gate_config_sha256"],
               "quality_gate_audit_sha256": _sha(audit_text),
               "same_person_may_cross_splits": False,
               "cross_identity_independence_verified": False}
    expected = {"schema": SCHEMA, "records": 1, "expected_records": 1,
                "frames": 1, "clips": 1, "splits": summary["splits"],
                "strict_splits": summary["strict_splits"], "partial": False}
    (root / "split_registry.json").write_text(_dump(registry) + "\n")
    (root / "summary.json").write_text(_dump(summary) + "\n")
    (root / "provenance/expected_counts.json").write_text(_dump(expected) + "\n")
    return root, row


def test_verify_synthetic_release_and_tamper(tmp_path):
    root, row = _synthetic_release(tmp_path)
    result = verify_v3(root, check_hashes=True)
    assert result["passed"] is True, result["errors"]
    png = Path(row["rgb_path"])
    png.write_bytes(png.read_bytes() + b"tamper")
    result = verify_v3(root, check_hashes=True)
    assert result["passed"] is False


def test_migrate_and_finalize_legacy_roundtrip(tmp_path):
    legacy_root = tmp_path / "legacy"
    (legacy_root / "release" / "manifests").mkdir(parents=True)
    row = _valid_row(tmp_path)
    row["schema"] = "hia_rgb_pose_v2"
    row["keypoint_visibility_policy"] = "bounds_raw_region_usability_v2"
    row.pop("motion", None)
    row.pop("selection", None)
    row.pop("person_id", None)
    row["quality"] = {
        "main_pass": True, "strict_subset": False, "reasons": [],
        "loss_mask": row["loss_mask"],
        "face": {"usable": True, "reasons": [], "quality_score": 1.},
        "body": {"area_share": 0.5, "second_to_primary_ratio": 0.0,
                 "primary_box": [2, 0, 18, 10], "trusted_inframe_body_points": 18},
        "hands": {"hand_a": clear_hand(),
                  "hand_b": {"status": "out_of_frame", "usable": False,
                             "evidence": {"method": "test"}, "metrics": {}, "reasons": []}},
        "audit_stratum": "face_clear|hand_a:visible_clear:usable|hand_b:out_of_frame:no_supervision",
    }
    (legacy_root / "release" / "manifests" / "train.jsonl").write_text(_dump(row) + "\n")
    for split in ("val", "test"):
        (legacy_root / "release" / "manifests" / f"{split}.jsonl").write_text("")
    pool = tmp_path / "pool"
    (pool / "records").mkdir(parents=True)
    (pool / "records" / "000001.json").write_text(_dump({"clip_id": "000001", "frames": []}))
    out = tmp_path / "legacy_migration"
    result = migrate(str(legacy_root), str(pool), str(out),
                     str(ROOT / "configs/hia_v3_kneeup_hand_strict_v1.json"), "gate")
    assert result["stats"]["accepted"] == 1
    assert result["stats"]["rejected"] == 0
    replay = json.loads((out / "replay_report.json").read_text())
    audit = {"gate_id": "gate", "gate_config_sha256": replay["gate_config_sha256"],
             "review": {"passed": True,
                        "hand_blind_review": {"n": 60, "false_accept_rate": 0.0},
                        "body_blind_review": {"n": 40, "false_kill_rate": 0.0}}}
    release = tmp_path / "release_out"
    summary = finalize_v3(str(pool), str(release), audit, seed=1, frozen_splits={},
                          legacy_path=str(out / "legacy_frames.jsonl"),
                          expected_records=1, partial=False)
    assert summary["splits"]["train"]["frames"] == 1
    assert summary["unpaired_frames"] == 1
    verified = verify_v3(release, check_hashes=True)
    assert verified["passed"] is True, verified["errors"]
