"""V3 发布：视频级 split、同视频跨 shot 双向配对、8 源上限、summary/registry/audit。

只读 dense_pool/records 与 legacy_frames.jsonl，只写新的 release；不移动/删除媒体。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import uuid
import zlib
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

from v3_body import body_distance

SCHEMA = "hia_rgb_pose_v3"
SPLITS = ("train", "val", "test")
CHAMP = {**{c: "train" for c in ("000000", "000111", "000222", "000333", "000444", "000666", "000888")},
         "000555": "val", "000777": "test", "000999": "test"}
POSE_FIELDS = ("candidate", "confidence", "valid_keypoint_mask", "effective_confidence",
               "hand_block_slices", "hand_raw_pose_usable", "hand_landmarks21",
               "hand_landmarks_source")
V2_POLICY = "bounds_raw_region_usability_v2"
V3_POLICY = "bounds_raw_region_usability_v3"
HAND_ALLOWED = ("visible_clear", "occluded", "out_of_frame")


def _dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def _constant(value):
    raise ValueError(f"non-finite JSON: {value}")


def _load(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_constant)
    _dump(value)
    return value


def _lines(path):
    for _, value in _indexed_lines(path):
        yield value


def _indexed_lines(path):
    with Path(path).open(encoding="utf-8") as handle:
        while True:
            position = handle.tell()
            line = handle.readline()
            if not line:
                break
            if line.strip():
                value = json.loads(line, parse_constant=_constant)
                _dump(value)
                yield position, value


def _sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def _file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _number(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _slices(row):
    raw = row["hand_block_slices"]
    if not isinstance(raw, dict):
        raise ValueError("hand_block_slices must be a mapping")
    result = {name: raw.get(name, raw.get(name[-1])) for name in ("hand_a", "hand_b")}
    if any(not isinstance(value, list) or len(value) != 2 or any(isinstance(v, bool) or not isinstance(v, int) for v in value)
           for value in result.values()) or sorted(result.values()) != [[92, 113], [113, 134]]:
        raise ValueError("hand_block_slices must map the two distinct 21-point hand blocks")
    if any(name in raw and name[-1] in raw and raw[name] != raw[name[-1]] for name in result):
        raise ValueError("ambiguous hand_block_slices aliases")
    return result


def _raw_hand_usable(row, name):
    return row.get("hand_raw_pose_usable", {}).get(name, True)


def _audit_valid(audit):
    """V3 审计：pilot 盲审通过，且样本量达标；不再逐 stratum 要求审批。"""
    if not isinstance(audit, dict):
        raise ValueError("invalid quality gate audit")
    if not isinstance(audit.get("gate_id"), str) or not audit["gate_id"]:
        raise ValueError("invalid gate_id")
    if not _is_sha(audit.get("gate_config_sha256")):
        raise ValueError("invalid gate_config_sha256")
    review = audit.get("review")
    if not isinstance(review, dict) or review.get("passed") is not True:
        raise ValueError("v3 audit review has not passed")
    hand = review.get("hand_blind_review") or {}
    body = review.get("body_blind_review") or {}
    if not (isinstance(hand.get("n"), int) and hand["n"] >= 60
            and isinstance(hand.get("false_accept_rate"), (int, float))
            and 0 <= hand["false_accept_rate"] <= .05):
        raise ValueError("hand blind review insufficient or false accept rate > 5%")
    if not (isinstance(body.get("n"), int) and body["n"] >= 40
            and isinstance(body.get("false_kill_rate"), (int, float))
            and 0 <= body["false_kill_rate"] <= .10):
        raise ValueError("body blind review insufficient or false kill rate > 10%")


def _validate_frame(row, audit, *, legacy=False):
    required = ("frame_id", "clip_id", "person_id", "shard", "frame_idx", "timestamp_sec",
                "shot_id", "source_video_sha256", "original_hw", "rgb_path", "rgb_sha256",
                "pose_path", *POSE_FIELDS, "quality", "face_usable", "hand_a_usable",
                "hand_b_usable", "hand_a_status", "hand_b_status", "loss_mask", "motion")
    if not isinstance(row, dict) or any(key not in row for key in required):
        raise ValueError("V3 frame is missing required fields")
    for key in ("frame_id", "clip_id", "person_id", "shot_id", "rgb_path", "pose_path"):
        if not isinstance(row[key], str) or not row[key]:
            raise ValueError(f"invalid {key}")
    if row["person_id"] != row["clip_id"]:
        raise ValueError("person_id must equal clip_id")
    if not _is_sha(row["rgb_sha256"]) or not _is_sha(row["source_video_sha256"]):
        raise ValueError("invalid SHA256")
    if isinstance(row["frame_idx"], bool) or not isinstance(row["frame_idx"], int) or row["frame_idx"] < 0:
        raise ValueError("invalid frame_idx")
    if not _number(row["timestamp_sec"]) or row["timestamp_sec"] < 0:
        raise ValueError("invalid timestamp_sec")
    hw = row["original_hw"]
    if not isinstance(hw, list) or len(hw) != 2 or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in hw):
        raise ValueError("invalid original_hw")
    points, raw = row["candidate"], row["confidence"]
    if not isinstance(points, list) or len(points) != 134 or not isinstance(raw, list) or len(raw) != 134:
        raise ValueError("pose must be candidate[134,2], confidence[134]")
    if any(not isinstance(xy, list) or len(xy) != 2 or not all(_number(x) for x in xy) for xy in points) or not all(_number(v) for v in raw):
        raise ValueError("raw pose must be finite; SimCC values are not probabilities")
    q = row["quality"]
    if not isinstance(q, dict) or q.get("main_pass") is not True:
        raise ValueError("main_pass must be True")
    if q.get("gate_id") != audit["gate_id"] or q.get("gate_config_sha256") != audit["gate_config_sha256"]:
        raise ValueError("quality gate reference mismatch")
    if not isinstance(q.get("audit_stratum"), str) or not q["audit_stratum"]:
        raise ValueError("invalid audit_stratum")
    if row["face_usable"] is not True or q.get("face", {}).get("usable") is not True:
        raise ValueError("main_pass requires usable face")
    body = q.get("body") or {}
    if body.get("full_above_knee") is not True:
        raise ValueError("main_pass requires knee-up body framing")
    slices = _slices(row)
    if row.get("hand_body_wrist_indices", {"hand_a": 4, "hand_b": 7}) != {"hand_a": 4, "hand_b": 7}:
        raise ValueError("hand_a/body wrist4 and hand_b/body wrist7 mapping must be explicit and consistent")
    losses = {"body": True, "face": True}
    any_trainable = False
    for name in ("hand_a", "hand_b"):
        hand = q.get("hands", {}).get(name, {})
        status = hand.get("status")
        if status not in HAND_ALLOWED:
            raise ValueError(f"main_pass cannot contain hand status {status}")
        usable = hand.get("trainable")
        if not isinstance(usable, bool) or (usable and status != "visible_clear") or row[name + "_usable"] is not usable or row[name + "_status"] != status:
            raise ValueError(f"{name} trainable/status is not derived from the hand decision")
        if status in ("occluded", "out_of_frame") and not hand.get("evidence"):
            raise ValueError(f"{name} invisible/occluded state requires evidence")
        any_trainable = any_trainable or usable
        losses[name] = int(usable)
    if not any_trainable:
        raise ValueError("main_pass requires at least one trainable hand")
    if row["loss_mask"] != losses or q.get("loss_mask") != losses:
        raise ValueError("loss_mask differs from usable regions")
    strict = row["hand_a_usable"] and row["hand_b_usable"]
    if q.get("strict_subset") is not strict:
        raise ValueError("strict_subset is not derived from main/face/hands")
    height, width = hw
    if "hand_raw_pose_usable" in row:
        flags = row["hand_raw_pose_usable"]
        if not isinstance(flags, dict) or any(not isinstance(flags.get(name), bool) for name in ("hand_a", "hand_b")):
            raise ValueError("hand_raw_pose_usable requires a boolean for each side")
    if "hand_landmarks21" in row:
        native = row["hand_landmarks21"]
        if not isinstance(native, dict) or row.get("hand_landmarks_source") != "mediapipe_native_crop":
            raise ValueError("native hand_landmarks21 requires mediapipe_native_crop source")
        for name in ("hand_a", "hand_b"):
            points21 = native.get(name)
            if points21 is None:
                continue
            if row[name + "_status"] != "visible_clear" or not isinstance(points21, list) or len(points21) != 21 or any(
                    not isinstance(xy, list) or len(xy) != 2 or not all(_number(v) for v in xy)
                    or not (0 <= xy[0] < width and 0 <= xy[1] < height) for xy in points21):
                raise ValueError("native hand landmarks must be 21 finite original-pixel in-frame points on a visible clear hand")
    expected = [score >= .3 and 0 <= xy[0] < width and 0 <= xy[1] < height for xy, score in zip(points, raw)]
    for name, (start, end) in slices.items():
        if not row[name + "_usable"] or not _raw_hand_usable(row, name):
            expected[start:end] = [False] * 21
    mask, effective = row["valid_keypoint_mask"], row["effective_confidence"]
    if not isinstance(mask, list) or len(mask) != 134 or any(not isinstance(v, bool) for v in mask) or mask != expected:
        raise ValueError("valid_keypoint_mask is not bounds/raw/region derived")
    if not isinstance(effective, list) or len(effective) != 134 or not all(_number(v) for v in effective) or effective != [s if ok else 0 for s, ok in zip(raw, expected)]:
        raise ValueError("effective_confidence is not exactly masked raw confidence")
    policy = row.get("keypoint_visibility_policy", V3_POLICY)
    if policy not in (V3_POLICY, V2_POLICY):
        raise ValueError("invalid keypoint_visibility_policy")
    if legacy and policy != V2_POLICY:
        raise ValueError("legacy frame must keep the v2 keypoint policy")
    motion = row["motion"]
    if not isinstance(motion, dict) or "motion_score" not in motion:
        raise ValueError("motion metadata missing")
    _dump(row)


class _UF:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        self.parent[max(a, b)] = min(a, b)


def _freeze(extra):
    result = {clip: {split} for clip, split in CHAMP.items()}
    for clip, values in (extra or {}).items():
        values = [values] if isinstance(values, str) else values
        if not values or any(v not in SPLITS for v in values):
            raise ValueError("invalid frozen_splits")
        result.setdefault(str(clip), set()).update(values)
    return {clip: sorted(values) for clip, values in sorted(result.items())}


def _assign(groups, seed, ratios):
    active = [g for g in groups if g["split"] != "quarantine"]
    desired = [math.floor(len(active) * v) for v in ratios]
    for i in sorted(range(3), key=lambda i: (-(len(active) * ratios[i] - desired[i]), i))[:len(active) - sum(desired)]:
        desired[i] += 1
    if len(active) >= 3 and all(ratios):
        for i in range(3):
            if desired[i] == 0:
                donor = max(range(3), key=lambda j: desired[j])
                desired[donor] -= 1
                desired[i] += 1
    counts = Counter(g["split"] for g in active if g["split"])
    pending = sorted((g for g in active if g["split"] is None), key=lambda g: _sha(f"{seed}:{g['group_id']}"))
    for offset, g in enumerate(pending):
        empty = [i for i in range(3) if ratios[i] > 0 and counts[SPLITS[i]] == 0]
        choices = empty if len(pending) - offset <= len(empty) else [i for i in range(3) if ratios[i] > 0]
        i = max(choices, key=lambda i: (desired[i] - counts[SPLITS[i]], ratios[i], -i))
        g["split"] = SPLITS[i]
        counts[SPLITS[i]] += 1


def _normal(row, start, count, origin, scale_a, scale_b, threshold):
    points = row["candidate"][start:start + count]
    conf = row["effective_confidence"][start:start + count]
    if any(conf[i] < threshold for i in (origin, scale_a, scale_b)):
        return None
    scale = math.dist(points[scale_a], points[scale_b])
    if scale <= 1e-8:
        return None
    return [[(xy[j] - points[origin][j]) / scale for j in (0, 1)] for xy in points]


def _local(a, b, name, cfg):
    if name == "face":
        if not a["face_usable"] or not b["face_usable"]:
            return None
        sa = sb = 24
        count = 68
        origin = 30
        anchor_a, anchor_b = 36, 45
        minimum = 40
    else:
        if not a[name + "_usable"] or not b[name + "_usable"]:
            return None

        def hand(row):
            if "hand_landmarks21" in row:
                points = row["hand_landmarks21"].get(name)
                return (points, [True] * 21) if points is not None else (None, None)
            if not _raw_hand_usable(row, name):
                return None, None
            start, end = _slices(row)[name]
            return row["candidate"][start:end], [v >= cfg["confidence_threshold"] for v in row["effective_confidence"][start:end]]
        pa, va = hand(a)
        pb, vb = hand(b)
        if pa is None or pb is None or not all(va[i] and vb[i] for i in (0, 9)):
            return None
        sa, sb = math.dist(pa[0], pa[9]), math.dist(pb[0], pb[9])
        common = [i for i in range(21) if va[i] and vb[i]]
        if sa <= 1e-8 or sb <= 1e-8 or len(common) < 12:
            return None
        return sum(math.dist([(pa[i][j] - pa[0][j]) / sa for j in (0, 1)],
                             [(pb[i][j] - pb[0][j]) / sb for j in (0, 1)]) for i in common) / len(common)
    x = _normal(a, sa, count, origin, anchor_a, anchor_b, cfg["confidence_threshold"])
    y = _normal(b, sb, count, origin, anchor_a, anchor_b, cfg["confidence_threshold"])
    common = [i for i in range(count) if a["effective_confidence"][sa + i] >= cfg["confidence_threshold"]
              and b["effective_confidence"][sb + i] >= cfg["confidence_threshold"]]
    if x is None or y is None or len(common) < minimum:
        return None
    return sum(math.dist(x[i], y[i]) for i in common) / len(common)


def _motion(a, b, cfg):
    values = {"body_distance": body_distance(a, b, cfg["confidence_threshold"]),
              **{name + "_distance": _local(a, b, name, cfg) for name in ("hand_a", "hand_b", "face")}}
    thresholds = {"body": cfg["min_pose_distance"], "hand_a": cfg["min_hand_distance"],
                  "hand_b": cfg["min_hand_distance"], "face": cfg["min_face_distance"]}
    reasons = [name for name, limit in thresholds.items()
               if values[name + "_distance"] is not None and values[name + "_distance"] >= limit]
    score = max((v * (1 if name == "body_distance" else .5)
                 for name, v in values.items() if v is not None), default=0)
    return values, reasons, score


def _pairs_v3(frames, cfg, seed):
    """同 clip、跨 shot、双向；每个 target 最多 max_sources_per_target 个 source。"""
    rows = sorted(frames, key=lambda row: (row["timestamp_sec"], row["frame_id"]))
    for target in rows:
        candidates = []
        for source in rows:
            if source["frame_id"] == target["frame_id"] or source["rgb_sha256"] == target["rgb_sha256"]:
                continue
            gap = abs(source["timestamp_sec"] - target["timestamp_sec"])
            if gap + 1e-9 < cfg["min_time_gap_sec"]:
                continue
            distances, reasons, score = _motion(source, target, cfg)
            if not reasons:
                continue
            pair = {"schema": SCHEMA,
                    "pair_id": _sha(source["frame_id"] + "\0" + target["frame_id"]),
                    "split": target.get("split"),
                    "clip_id": target["clip_id"],
                    "person_id": target["person_id"],
                    "source_frame_id": source["frame_id"],
                    "target_frame_id": target["frame_id"],
                    "source_rgb_path": source["rgb_path"],
                    "target_rgb_path": target["rgb_path"],
                    "source_pose_path": source["pose_path"],
                    "target_pose_path": target["pose_path"],
                    "source_loss_mask": source["loss_mask"],
                    "target_loss_mask": target["loss_mask"],
                    **distances, "selection_reason": reasons, "distance": score,
                    "time_gap_sec": gap,
                    "cross_shot": source.get("shot_id") != target.get("shot_id"),
                    "source_motion_score": (source.get("motion") or {}).get("motion_score"),
                    "target_motion_score": (target.get("motion") or {}).get("motion_score"),
                    "same_person_proxy": "same_clip"}
            candidates.append((pair, source["quality"]["strict_subset"] and target["quality"]["strict_subset"]))
        candidates.sort(key=lambda item: (-item[0]["distance"], _sha(f"{seed}:{item[0]['pair_id']}")))
        yield from candidates[:cfg["max_sources_per_target"]]


def _quantiles(values):
    values = sorted(values)
    if not values:
        return {}
    def q(fraction):
        index = max(0, min(len(values) - 1, int(len(values) * fraction) - 1))
        return values[index]
    return {"p25": q(.25), "p50": q(.50), "p75": q(.75), "p90": q(.90), "p99": q(.99), "max": values[-1]}


def _iter_release_frames(records_root, legacy_path=None):
    """yield (clip_id, row)；records 与 legacy_frames.jsonl 合并。"""
    directory = Path(records_root)
    if (directory / "records").is_dir():
        directory = directory / "records"
    for path in sorted(directory.glob("*.json")):
        record = _load(path)
        clip = record.get("clip_id")
        for row in record.get("frames", []):
            yield clip, row
    if legacy_path is not None and Path(legacy_path).is_file():
        for row in _lines(legacy_path):
            yield row["clip_id"], row


def finalize_v3(records_root, out_root, quality_gate_audit, seed=20261103,
                ratios=(.8, .1, .1), duplicate_links=(), max_sources_per_target=8,
                min_time_gap_sec=.25, min_pose_distance=.06, min_hand_distance=.10,
                min_face_distance=.06, confidence_threshold=.3, frozen_splits=None,
                legacy_path=None, expected_records=None, partial=False):
    """按视频两遍读取；双向同 clip 配对；不复制/删除媒体。返回 summary。"""
    audit = _load(quality_gate_audit) if isinstance(quality_gate_audit, (str, Path)) else quality_gate_audit
    _audit_valid(audit)
    ratios = tuple(ratios)
    if len(ratios) != 3 or any(not _number(v) or v < 0 for v in ratios) or not math.isclose(sum(ratios), 1):
        raise ValueError("invalid ratios")
    cfg = {"max_sources_per_target": max_sources_per_target, "source_candidate_budget": None,
           "min_time_gap_sec": min_time_gap_sec, "min_pose_distance": min_pose_distance,
           "min_hand_distance": min_hand_distance, "min_face_distance": min_face_distance,
           "confidence_threshold": confidence_threshold}
    if isinstance(max_sources_per_target, bool) or not isinstance(max_sources_per_target, int) or not 1 <= max_sources_per_target <= 8:
        raise ValueError("max_sources_per_target must be an integer in [1,8]")
    if any(not _number(v) or v <= 0 for k, v in cfg.items()
           if k not in ("max_sources_per_target", "source_candidate_budget")):
        raise ValueError("invalid pair threshold")
    frozen = _freeze(frozen_splits)
    record_dir = Path(records_root)
    files = sorted((record_dir / "records").glob("*.json")) if (record_dir / "records").is_dir() else sorted(record_dir.glob("*.json"))
    if not files:
        raise ValueError("records_root contains no per-clip JSON records")
    uf, video_owner, rgb_owner, clip_counts = _UF(), {}, {}, Counter()
    frames_by_clip = defaultdict(list)
    frame_ids, rejected = set(), 0
    total_records = 0
    for path in files:
        record = _load(path)
        total_records += 1
        rows = record.get("frames", [])
        if not rows:
            rejected += 1
            continue
        for row in rows:
            if row.get("quality", {}).get("main_pass") is False:
                rejected += 1
                continue
            _validate_frame(row, audit, legacy=bool(row.get("legacy")))
            clip = row["clip_id"]
            if row["frame_id"] in frame_ids:
                raise ValueError("duplicate frame_id")
            frame_ids.add(row["frame_id"])
            clip_counts[clip] += 1
            frames_by_clip[clip].append(row)
            uf.find(clip)
            for field, owners in (("source_video_sha256", video_owner), ("rgb_sha256", rgb_owner)):
                uf.union(clip, owners.setdefault(row[field], clip))
    if legacy_path is not None and Path(legacy_path).is_file():
        for row in _lines(legacy_path):
            _validate_frame(row, audit, legacy=True)
            clip = row["clip_id"]
            if row["frame_id"] in frame_ids:
                raise ValueError("duplicate legacy frame_id")
            frame_ids.add(row["frame_id"])
            clip_counts[clip] += 1
            frames_by_clip[clip].append(row)
            uf.find(clip)
            for field, owners in (("source_video_sha256", video_owner), ("rgb_sha256", rgb_owner)):
                uf.union(clip, owners.setdefault(row[field], clip))
    if expected_records is not None and total_records < expected_records:
        partial = True
    if partial:
        raise ValueError("partial datasets cannot be published; run all records first")
    for a, b in duplicate_links:
        if a not in clip_counts or b not in clip_counts:
            raise ValueError("duplicate_links references unknown clips")
        uf.union(a, b)
    members = defaultdict(list)
    for clip in clip_counts:
        members[uf.find(clip)].append(clip)
    groups = []
    for clips in members.values():
        clips = sorted(clips)
        freezes = sorted({s for c in clips for s in frozen.get(c, [])})
        groups.append({"group_id": _sha("\0".join(clips)), "clip_ids": clips,
                       "frame_count": sum(clip_counts[c] for c in clips),
                       "frozen_splits": freezes,
                       "split": "quarantine" if len(freezes) > 1 else freezes[0] if freezes else None})
    groups.sort(key=lambda g: g["group_id"])
    _assign(groups, seed, ratios)
    by_clip = {c: g for g in groups for c in g["clip_ids"]}
    root = Path(out_root)
    names = [f"{prefix}manifests/{s}.jsonl" for prefix in ("", "strict/") for s in SPLITS]
    names += [f"{prefix}pairs_{s}.jsonl" for prefix in ("", "strict/") for s in SPLITS]
    names += ["split_registry.json", "quality_gate_audit.json", "summary.json", "provenance/expected_counts.json"]
    for name in names:
        if (root / name).exists() or (root / name).is_symlink():
            raise FileExistsError(root / name)
    staging = root / ".metadata_staging"
    staging.mkdir(parents=True, exist_ok=True)
    if staging.stat().st_dev != root.stat().st_dev:
        raise ValueError("staging must share output filesystem")
    staged = {name: staging / (uuid.uuid4().hex + "_" + Path(name).name) for name in names}
    counts = {prefix: {s: {"frames": 0, "pairs": 0} for s in SPLITS} for prefix in ("main", "strict")}
    strict_clips = {s: set() for s in SPLITS}
    hand_status_counts = {name: Counter() for name in ("hand_a", "hand_b")}
    strata_counts = Counter()
    frames_per_clip, pairs_per_clip, unpaired_frames = [], [], 0
    with ExitStack() as stack:
        handles = {name: stack.enter_context(path.open("x", encoding="utf-8", newline="\n")) for name, path in staged.items()}
        for clip in sorted(frames_by_clip):
            group = by_clip[clip]
            if group["split"] == "quarantine":
                continue
            rows = []
            for row in sorted(frames_by_clip[clip], key=lambda item: (item["timestamp_sec"], item["frame_id"])):
                row = {**row, "schema": SCHEMA, "split": group["split"], "group_id": group["group_id"]}
                rows.append(row)
                split = row["split"]
                strata_counts[row["quality"]["audit_stratum"]] += 1
                for name in hand_status_counts:
                    hand_status_counts[name][row[name + "_status"]] += 1
                handles[f"manifests/{split}.jsonl"].write(_dump(row) + "\n")
                counts["main"][split]["frames"] += 1
                if row["quality"]["strict_subset"]:
                    strict_clips[split].add(clip)
                    handles[f"strict/manifests/{split}.jsonl"].write(_dump(row) + "\n")
                    counts["strict"][split]["frames"] += 1
            frames_per_clip.append(len(rows))
            pair_count, paired_ids = 0, set()
            for pair, strict in _pairs_v3(rows, cfg, seed):
                split = pair["split"]
                paired_ids.add(pair["source_frame_id"])
                paired_ids.add(pair["target_frame_id"])
                handles[f"pairs_{split}.jsonl"].write(_dump(pair) + "\n")
                counts["main"][split]["pairs"] += 1
                pair_count += 1
                if strict:
                    handles[f"strict/pairs_{split}.jsonl"].write(_dump(pair) + "\n")
                    counts["strict"][split]["pairs"] += 1
            pairs_per_clip.append(pair_count)
            unpaired_frames += len(rows) - len(paired_ids)
        registry = {"schema": SCHEMA, "split_protocol": "video", "seed": seed,
                    "ratios": list(ratios), "frozen_splits": frozen,
                    "duplicate_links": list(duplicate_links),
                    "groups": groups,
                    "conflicts": [g for g in groups if g["split"] == "quarantine"],
                    "assignment": "legacy val/test clips are frozen; remaining clips 80/10/10"}
        audit_text = _dump(audit) + "\n"
        summary = {"schema": SCHEMA, "split_protocol": "video", "seed": seed,
                   "ratios": list(ratios), "frozen_splits": frozen,
                   "input_main_frames": len(frame_ids), "input_main_clips": len(clip_counts),
                   "source_records_read": total_records, "rejected_clips": rejected,
                   "expected_records": expected_records, "partial": bool(partial),
                   "split_clip_counts": {s: sum(g["split"] == s for c, g in by_clip.items()) for s in SPLITS},
                   "split_group_counts": {s: sum(g["split"] == s for g in groups) for s in SPLITS},
                   "strict_clip_counts": {s: len(strict_clips[s]) for s in SPLITS},
                   "hand_status_counts": {name: dict(counter) for name, counter in hand_status_counts.items()},
                   "audit_stratum_counts": dict(strata_counts),
                   "quarantined_frames": sum(g["frame_count"] for g in groups if g["split"] == "quarantine"),
                   "splits": counts["main"], "strict_splits": counts["strict"],
                   "frames_per_clip": _quantiles(frames_per_clip),
                   "pairs_per_clip": _quantiles(pairs_per_clip),
                   "unpaired_frames": int(unpaired_frames),
                   "pair_config": {**cfg, "bidirectional": True, "same_person_proxy": "same_clip"},
                   "quality_gate_id": audit["gate_id"],
                   "gate_config_sha256": audit["gate_config_sha256"],
                   "quality_gate_audit_sha256": _sha(audit_text),
                   "quality_policy": "v3_kneeup_hand_strict_pilot_blind_review",
                   "keypoint_visibility_policy": V3_POLICY,
                   "image_loss_policy": "one_trainable_hand_no_visible_blurry_hand",
                   "loss_mask_scope": "regional_auxiliary_supervision",
                   "same_person_may_cross_splits": False,
                   "cross_identity_independence_verified": False,
                   "conditions": {"rgb": True, "dwpose134_2d": True, "smplx": False}}
        expected = {"schema": SCHEMA, "records": total_records, "expected_records": expected_records,
                    "frames": len(frame_ids), "clips": len(clip_counts),
                    "splits": counts["main"], "strict_splits": counts["strict"],
                    "partial": bool(partial)}
        for name, text in (("quality_gate_audit.json", audit_text),
                           ("split_registry.json", _dump(registry) + "\n"),
                           ("summary.json", _dump(summary) + "\n"),
                           ("provenance/expected_counts.json", _dump(expected) + "\n")):
            handles[name].write(text)
        for handle in handles.values():
            handle.flush()
            os.fsync(handle.fileno())
    for name in names:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        os.link(staged[name], root / name)
    return summary
