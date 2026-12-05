"""HIA RGB/wholebody134 的视频原子划分、同镜头配对与独立校验。

只写新 JSON 文件，不改图片、pose 文件或原视频。阈值是固定工程值，
val/test 仅排序，任何 split 都不在这里拟合阈值或身份模型。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import uuid
import zlib


SCHEMA = "hia_rgb_pose_v1"
CONFIDENCE_SEMANTICS = "dwpose_simcc_raw_response_not_probability"
VISIBILITY_POLICY = "bounds_and_raw_response_v1"
VISIBILITY_FIELDS = ("keypoint_valid_mask", "confidence_for_training", "keypoint_visibility_policy")
SPLITS = ("train", "val", "test")
CHAMP_FROZEN = {
    **{clip: "train" for clip in ("000000", "000111", "000222", "000333", "000444", "000666", "000888")},
    "000555": "val", "000777": "test", "000999": "test",
}
REQUIRED = ("frame_id", "clip_id", "shard", "frame_idx", "timestamp_sec", "shot_id",
            "source_video_sha256", "original_hw", "rgb_path", "rgb_sha256", "pose_path",
            "quality", "candidate", "confidence")


def _plain(value):
    """Accept optional NumPy arrays/scalars without importing NumPy."""
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    return value


def _dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _reject_constant(value):
    raise ValueError(f"non-finite JSON value: {value}")


def _read_json(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject_constant)
    _dumps(value)  # JSON 1e999 also becomes Infinity, without invoking parse_constant.
    return value


def _read_jsonl(path):
    values = [json.loads(line, parse_constant=_reject_constant)
              for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    _dumps(values)
    return values


def _hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _path(root, value):
    result = Path(value)
    return result if result.is_absolute() else root / result


def _pose(candidate, confidence):
    if not isinstance(candidate, list) or len(candidate) != 134:
        raise ValueError("candidate must have shape (134, 2)")
    if not isinstance(confidence, list) or len(confidence) != 134:
        raise ValueError("confidence must have shape (134,)")
    for xy, score in zip(candidate, confidence):
        if not isinstance(xy, list) or len(xy) != 2:
            raise ValueError("candidate must have shape (134, 2)")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in xy):
            raise ValueError("candidate coordinates must be finite numbers")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError("confidence must contain finite raw SimCC response numbers")


def _validate_visibility(row):
    present = [key in row for key in VISIBILITY_FIELDS]
    if not any(present):
        return False
    if not all(present) or row["keypoint_visibility_policy"] != VISIBILITY_POLICY:
        raise ValueError("visibility annotation requires all three fields and bounds_and_raw_response_v1 policy")
    mask, effective = row["keypoint_valid_mask"], row["confidence_for_training"]
    if not isinstance(mask, list) or len(mask) != 134 or any(not isinstance(value, bool) for value in mask):
        raise ValueError("keypoint_valid_mask must contain exactly 134 booleans")
    if not isinstance(effective, list) or len(effective) != 134 or any(isinstance(value, bool) or
            not isinstance(value, (int, float)) or not math.isfinite(value) for value in effective):
        raise ValueError("confidence_for_training must contain exactly 134 finite numbers")
    height, width = row["original_hw"]
    expected_mask = [score >= .3 and 0 <= xy[0] < width and 0 <= xy[1] < height
                     for xy, score in zip(row["candidate"], row["confidence"])]
    if mask != expected_mask:
        raise ValueError("keypoint_valid_mask differs from raw response and original image bounds")
    if effective != [raw if valid else 0 for raw, valid in zip(row["confidence"], expected_mask)]:
        raise ValueError("confidence_for_training differs from exactly masked raw response")
    return True


def _training_confidence(row):
    return row.get("confidence_for_training", row["confidence"])


def _validate_frame(row):
    missing = [key for key in REQUIRED if key not in row]
    if missing:
        raise ValueError(f"frame missing fields: {missing}")
    if not isinstance(row["quality"], dict) or row["quality"].get("strict_pass") is not True:
        raise ValueError(f"frame {row.get('frame_id')}: quality.strict_pass must be True")
    for key in ("frame_id", "clip_id", "shot_id", "rgb_path", "pose_path"):
        if not isinstance(row[key], str) or not row[key]:
            raise ValueError(f"{key} must be a non-empty string")
    for key in ("source_video_sha256", "rgb_sha256"):
        value = row[key]
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"{key} must be a lowercase SHA256")
    if isinstance(row["frame_idx"], bool) or not isinstance(row["frame_idx"], int) or row["frame_idx"] < 0:
        raise ValueError("frame_idx must be a nonnegative integer")
    timestamp = row["timestamp_sec"]
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp) or timestamp < 0:
        raise ValueError("timestamp_sec must be finite and nonnegative")
    if not isinstance(row["original_hw"], list) or len(row["original_hw"]) != 2 or any(
            isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in row["original_hw"]):
        raise ValueError("original_hw must contain positive integer height and width")
    _pose(row["candidate"], row["confidence"])
    annotated = _validate_visibility(row)
    height, width = row["original_hw"]
    for index, ((x, y), score) in enumerate(zip(row["candidate"], row["confidence"])):
        if score >= .3 and not (0 <= x < width and 0 <= y < height) and (not annotated or index >= 24):
            raise ValueError("trusted pose coordinate is outside original_hw")
    _dumps(row)  # Reject NaN/Infinity anywhere, including nested quality metadata.


def _visual_review(row):
    """Validate the explicit model-review whitelist entry, independently of numeric gates."""
    review = row["quality"].get("visual_review")
    if not isinstance(review, dict) or review.get("verdict") != "pass":
        raise ValueError("quality.visual_review must contain an explicit pass verdict")
    if not isinstance(review.get("reviewer"), str) or not review["reviewer"].strip():
        raise ValueError("quality.visual_review.reviewer must name the model visual reviewer")
    digest = review.get("evidence_sha256")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdefABCDEF" for c in digest):
        raise ValueError("quality.visual_review.evidence_sha256 must be a 64-character SHA256")
    return review


def _visual_evidence(root):
    path = root / "quality_review.json"
    payload = path.read_bytes()
    evidence = json.loads(payload.decode("utf-8"), parse_constant=_reject_constant)
    _dumps(evidence)
    rows = evidence
    if isinstance(evidence, dict):
        rows = evidence.get("reviews", evidence.get("frames"))
    if not isinstance(rows, list):
        raise ValueError("visual_review evidence must contain a reviews list")
    by_frame = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("frame_id"), str) or not row["frame_id"]:
            raise ValueError("visual_review evidence rows must contain frame_id")
        if row["frame_id"] in by_frame:
            raise ValueError(f"visual_review evidence has duplicate frame_id: {row['frame_id']}")
        by_frame[row["frame_id"]] = row
    return hashlib.sha256(payload).hexdigest(), by_frame


class _UnionFind:
    def __init__(self, values):
        self.parent = {value: value for value in values}

    def find(self, value):
        self.parent.setdefault(value, value)
        root = value
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[value] != value:
            value, self.parent[value] = self.parent[value], root
        return root

    def union(self, left, right):
        left, right = self.find(left), self.find(right)
        self.parent[max(left, right)] = min(left, right)


def _identity_edges(identity_links):
    if identity_links is None:
        return []
    links = []
    if isinstance(identity_links, Mapping):
        for clip, others in identity_links.items():
            others = [others] if isinstance(others, str) else others
            links.extend((str(clip), str(other)) for other in others)
    else:
        for group in identity_links:
            if isinstance(group, (str, bytes)) or len(group) < 2:
                raise ValueError("each identity_links entry must contain at least two clip IDs")
            links.extend((str(group[0]), str(other)) for other in group[1:])
    return sorted({tuple(sorted(edge)) for edge in links})


def _groups(frames, links):
    selected_clips = {row["clip_id"] for row in frames}
    unknown = sorted({clip for edge in links for clip in edge} - selected_clips - CHAMP_FROZEN.keys())
    if unknown:
        raise ValueError(f"unknown identity_links clip IDs are not CHAMP anchors: {unknown}")
    uf = _UnionFind(selected_clips)
    first_video, first_rgb = {}, {}
    for row in frames:
        clip = row["clip_id"]
        for field, seen in (("source_video_sha256", first_video), ("rgb_sha256", first_rgb)):
            uf.union(clip, seen.setdefault(row[field], clip))
    for left, right in links:
        uf.union(left, right)
    grouped = defaultdict(list)
    for row in frames:
        grouped[uf.find(row["clip_id"])].append(row)
    group_clips = defaultdict(list)
    for clip in uf.parent:
        group_clips[uf.find(clip)].append(clip)
    result = []
    for root, values in grouped.items():
        # External CHAMP anchors constrain the split without adding any frames.
        clips = sorted(group_clips[root])
        frozen = sorted({CHAMP_FROZEN[c] for c in clips if c in CHAMP_FROZEN})
        result.append({"group_id": _hash("\0".join(clips)), "clip_ids": clips,
                       "frame_count": len(values), "frame_ids": sorted(row["frame_id"] for row in values),
                       "video_sha256": sorted({row["source_video_sha256"] for row in values}),
                       "rgb_sha256": sorted({row["rgb_sha256"] for row in values}),
                       "external_champ_anchors": sorted(set(clips) - selected_clips),
                       "frozen_splits": frozen,
                       "split": "quarantine" if len(frozen) > 1 else (frozen[0] if frozen else None)})
    return sorted(result, key=lambda group: group["group_id"])


def _assign(groups, seed, ratios):
    active = [group for group in groups if group["split"] != "quarantine"]
    count = len(active)
    desired = [math.floor(count * ratio) for ratio in ratios]
    remainder_order = sorted(range(3), key=lambda i: (-(count * ratios[i] - desired[i]), i))
    for index in remainder_order[:count - sum(desired)]:
        desired[index] += 1
    enabled = [i for i, value in enumerate(ratios) if value > 0]
    if count >= len(enabled):
        for index in enabled:
            if desired[index] == 0:
                donor = max(enabled, key=lambda i: (desired[i], ratios[i], -i))
                desired[donor] -= 1
                desired[index] += 1
    counts = Counter(group["split"] for group in active if group["split"])
    pending = sorted((group for group in active if group["split"] is None),
                     key=lambda group: _hash(f"{seed}:{group['group_id']}"))
    for offset, group in enumerate(pending):
        empty = [i for i in enabled if counts[SPLITS[i]] == 0]
        candidates = empty if len(pending) - offset <= len(empty) else enabled
        index = max(candidates, key=lambda i: (desired[i] - counts[SPLITS[i]], ratios[i], -i))
        group["split"] = SPLITS[index]
        counts[SPLITS[index]] += 1


def _normal_body(row, threshold):
    points, confidence = row["candidate"], _training_confidence(row)
    if any(confidence[i] < threshold for i in (1, 8, 11)):
        return None
    pelvis = [(points[8][j] + points[11][j]) / 2 for j in (0, 1)]
    scale = math.dist(points[1], pelvis)
    if scale <= 1e-8:
        return None
    return [[(xy[j] - pelvis[j]) / scale for j in (0, 1)] for xy in points[:18]]


def _distance(left, right, threshold):
    a, b = _normal_body(left, threshold), _normal_body(right, threshold)
    left_confidence, right_confidence = _training_confidence(left), _training_confidence(right)
    common = [i for i in range(18) if left_confidence[i] >= threshold and right_confidence[i] >= threshold]
    if a is None or b is None or len(common) < 8:
        return None
    return math.sqrt(sum(math.dist(a[i], b[i]) ** 2 for i in common) / len(common))


def _normal_local(row, start, count, origin_index, scale_indices, threshold):
    points = row["candidate"][start:start + count]
    confidence = _training_confidence(row)[start:start + count]
    if any(confidence[index] < threshold for index in {origin_index, *scale_indices}):
        return None
    scale = math.dist(points[scale_indices[0]], points[scale_indices[1]])
    if scale <= 1e-8:
        return None
    origin = points[origin_index]
    return [[(xy[axis] - origin[axis]) / scale for axis in (0, 1)] for xy in points]


def _local_distance(left, right, start, count, origin_index, scale_indices, threshold, min_common):
    a = _normal_local(left, start, count, origin_index, scale_indices, threshold)
    b = _normal_local(right, start, count, origin_index, scale_indices, threshold)
    left_confidence, right_confidence = _training_confidence(left), _training_confidence(right)
    common = [index for index in range(count) if left_confidence[start + index] >= threshold
              and right_confidence[start + index] >= threshold]
    if a is None or b is None or len(common) < min_common:
        return None
    return sum(math.dist(a[index], b[index]) for index in common) / len(common)


def _motion_distances(left, right, config):
    threshold = config["local_confidence_threshold"]
    hand_args = (21, 0, (0, 9), threshold, config["min_common_hand_joints"])
    return {"body_distance": _distance(left, right, config["body_confidence_threshold"]),
            "hand_a_distance": _local_distance(left, right, 92, *hand_args),
            "hand_b_distance": _local_distance(left, right, 113, *hand_args),
            "face_distance": _local_distance(left, right, 24, 68, 30, (36, 45), threshold,
                                             config["min_common_face_joints"])}


def _selection_reasons(distances, config):
    thresholds = {"body": config["min_pose_distance"], "hand_a": config["min_hand_distance"],
                  "hand_b": config["min_hand_distance"], "face": config["min_face_distance"]}
    return [name for name, threshold in thresholds.items()
            if distances[name + "_distance"] is not None and distances[name + "_distance"] >= threshold]


def _motion_score(distances):
    return max((value * (1 if name == "body_distance" else .5)
                for name, value in distances.items() if value is not None), default=0)


def _publish_metadata(root, payloads):
    """Durably stage all metadata, then publish complete files with exclusive hard links.

    Staged files remain as publication/failure traces. A staging write/fsync failure
    publishes no targets; a later link failure can leave only complete target files.
    No rename, move, cleanup or media operation is performed.
    """
    for target in payloads:
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"refusing to overwrite existing dataset output: {target}")
    staging = root / ".metadata_staging"
    staging.mkdir(parents=True, exist_ok=True)
    if staging.stat().st_dev != root.stat().st_dev:
        raise ValueError("metadata staging must be on the output root filesystem")
    prepared = []
    for target, payload in payloads.items():
        staged = staging / f"{uuid.uuid4().hex}_{target.name}"
        with staged.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        prepared.append((staged, target))
    for staged, target in prepared:
        target.parent.mkdir(parents=True, exist_ok=True)
        os.link(staged, target)  # Fails atomically if a concurrent publisher owns target.


def _rank(row):
    regions = row["quality"].get("regions", {})
    local_scores = []
    for region in regions.values():
        if isinstance(region, dict):
            metrics = region.get("metrics", {})
            score = metrics.get("laplacian_var", 0) if isinstance(metrics, dict) else 0
            if isinstance(score, (int, float)) and math.isfinite(score):
                local_scores.append(score)
    return (-(min(local_scores) if local_scores else 0), -sum(_training_confidence(row)[:18]),
            row["timestamp_sec"], row["frame_id"])


def _pairs(frames, config):
    by_clip = defaultdict(lambda: defaultdict(list))
    for row in frames:
        by_clip[row["clip_id"]][row["shot_id"]].append(row)
    result = []
    for clip in sorted(by_clip):
        candidates = []
        for shot in sorted(by_clip[clip]):
            representatives = []
            for row in sorted(by_clip[clip][shot], key=_rank):
                self_distances = _motion_distances(row, row, config)
                if all(value is None for value in self_distances.values()):
                    continue
                duplicate = False
                for prior, prior_self in representatives:
                    distances = _motion_distances(row, prior, config)
                    # A missing local measurement cannot prove the available local pose is unchanged.
                    comparable = all(value is not None or (self_distances[name] is None and prior_self[name] is None)
                                     for name, value in distances.items())
                    if comparable and not _selection_reasons(distances, config):
                        duplicate = True
                        break
                if duplicate:
                    continue
                representatives.append((row, self_distances))
            representatives = [row for row, _ in representatives]
            representatives.sort(key=lambda row: (row["timestamp_sec"], row["frame_id"]))
            for index, source in enumerate(representatives):
                for target in representatives[index + 1:]:
                    if abs(target["timestamp_sec"] - source["timestamp_sec"]) + 1e-9 < config["min_time_gap_sec"]:
                        continue
                    distances = _motion_distances(source, target, config)
                    reasons = _selection_reasons(distances, config)
                    if not reasons:
                        continue
                    candidates.append({"schema": SCHEMA, "split": source["split"], "clip_id": clip,
                                       "shot_id": shot, "source_frame_id": source["frame_id"],
                                       "target_frame_id": target["frame_id"],
                                       "source_rgb_path": source["rgb_path"], "target_rgb_path": target["rgb_path"],
                                       "source_pose_path": source["pose_path"], "target_pose_path": target["pose_path"],
                                       **distances, "selection_reason": reasons,
                                       "distance": _motion_score(distances), "time_gap_sec": target["timestamp_sec"] - source["timestamp_sec"],
                                       "identity_basis": "same_clip_same_shot"})
        candidates.sort(key=lambda pair: (-pair["distance"], pair["source_frame_id"], pair["target_frame_id"]))
        result.extend(candidates[:config["max_pairs_per_clip"]])
    return result


def _ensure_split_pair_groups(groups, frames, config, seed):
    """Move only unfrozen whole groups, using fixed pair eligibility and stable hashes."""
    by_clip = {clip: group for group in groups for clip in group["clip_ids"]}
    grouped_frames = defaultdict(list)
    for row in frames:
        group = by_clip[row["clip_id"]]
        if group["split"] in SPLITS:
            grouped_frames[group["group_id"]].append({**row, "split": group["split"]})
    for group in groups:
        group["initial_split"] = group["split"]
        group["usable_pair_count"] = (len(_pairs(grouped_frames[group["group_id"]], config))
                                      if group["split"] in SPLITS else 0)
    paired_groups = [group for group in groups if group["usable_pair_count"] > 0]
    if len(paired_groups) < 3:
        raise ValueError(f"ensure_split_pairs requires at least 3 groups with usable pairs; found {len(paired_groups)}")
    counts = Counter(group["split"] for group in paired_groups)
    adjustments = []
    for target in ("val", "test", "train"):
        if counts[target] > 0:
            continue
        candidates = [group for group in paired_groups if group["split"] != target
                      and counts[group["split"]] > 1 and not group["frozen_splits"]]
        if not candidates:
            raise ValueError(f"ensure_split_pairs cannot provide {target} a pair without changing frozen groups or removing the donor's last pair group")
        group = min(candidates, key=lambda value: (value["split"] != "train",
                    _hash(f"{seed}:ensure_split_pairs:{value['group_id']}"), value["group_id"]))
        source = group["split"]
        adjustments.append({"group_id": group["group_id"], "clip_ids": group["clip_ids"],
                            "from_split": source, "to_split": target,
                            "usable_pair_count": group["usable_pair_count"],
                            "donor_paired_groups_before": counts[source],
                            "donor_paired_groups_after": counts[source] - 1,
                            "selection_basis": "stable_hash_fixed_pose_pair_eligibility",
                            "selection_hash": _hash(f"{seed}:ensure_split_pairs:{group['group_id']}"),
                            "reason": "ensure_each_split_has_a_usable_pair"})
        group["split"] = target
        counts[source] -= 1
        counts[target] += 1
    return adjustments


def finalize_dataset(frames, out_root, seed=20261026, ratios=(.8, .1, .1), max_pairs_per_clip=40,
                     identity_links=None, *, min_pose_distance=.06, min_time_gap_sec=.3,
                     body_confidence_threshold=.3, require_visual_review=False,
                     min_hand_distance=.10, min_face_distance=.06, local_confidence_threshold=.3,
                     min_common_hand_joints=12, min_common_face_joints=40, ensure_split_pairs=False,
                     split_protocol="identity"):
    """写入新 split 清单并返回 summary；identity_links 为 clip ID 分组列表或邻接字典。

    冻结归属矛盾的整个连通组只记录在 registry.conflicts，不进入三个 split。
    未选中 CHAMP clip 可在 identity_links 中作为冻结锚点，其他未知 clip 拒绝。
    正式训练集须打开 require_visual_review，视觉复核白名单是模型审核，不是人工标注。
    ensure_split_pairs 仅按已有固定姿态门调剂无冻结约束的完整组，不使用生成效果。
    video 协议由调用者只传真实近重复链接；视频/RGB哈希与CHAMP源clip冻结仍生效。
    相对资源路径按 out_root 解析。调用者负责最后调用 verify_dataset。
    """
    frames = [_plain(row) for row in frames]
    if not isinstance(split_protocol, str) or split_protocol not in ("identity", "video"):
        raise ValueError("split_protocol must be 'identity' or 'video'")
    if not isinstance(require_visual_review, bool):
        raise ValueError("require_visual_review must be a boolean")
    if not isinstance(ensure_split_pairs, bool):
        raise ValueError("ensure_split_pairs must be a boolean")
    for row in frames:
        _validate_frame(row)
        if require_visual_review:
            _visual_review(row)
    frame_ids = [row["frame_id"] for row in frames]
    if len(frame_ids) != len(set(frame_ids)):
        raise ValueError("frame_id must be globally unique")
    ratios = tuple(float(value) for value in ratios)
    if len(ratios) != 3 or any(not math.isfinite(value) or value < 0 for value in ratios) or not math.isclose(sum(ratios), 1):
        raise ValueError("ratios must be three finite nonnegative values summing to 1")
    if isinstance(max_pairs_per_clip, bool) or not isinstance(max_pairs_per_clip, int) or max_pairs_per_clip < 0:
        raise ValueError("max_pairs_per_clip must be a nonnegative integer")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0
           for value in (min_pose_distance, min_time_gap_sec, body_confidence_threshold,
                         min_hand_distance, min_face_distance, local_confidence_threshold)):
        raise ValueError("pair thresholds must be finite and positive")
    for value, maximum, name in ((min_common_hand_joints, 21, "min_common_hand_joints"),
                                 (min_common_face_joints, 68, "min_common_face_joints")):
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
            raise ValueError(f"{name} must be an integer in [1, {maximum}]")
    links = _identity_edges(identity_links)
    groups = _groups(frames, links)
    _assign(groups, seed, ratios)
    visibility_policies = sorted({row.get("keypoint_visibility_policy", "legacy_global_trusted_bounds") for row in frames})
    visibility_policy = visibility_policies[0] if len(visibility_policies) == 1 else "mixed" if visibility_policies else "legacy_global_trusted_bounds"
    pair_config = {"max_pairs_per_clip": max_pairs_per_clip, "min_pose_distance": min_pose_distance,
                   "min_time_gap_sec": min_time_gap_sec, "body_confidence_threshold": body_confidence_threshold,
                   "min_common_body_joints": 8, "normalization": "pelvis_center_neck_torso_length",
                   "confidence_semantics": CONFIDENCE_SEMANTICS,
                   "keypoint_visibility_policy": visibility_policy, "keypoint_visibility_policies": visibility_policies,
                   "motion_distance_schema": "body_hand_face_v1", "min_hand_distance": min_hand_distance,
                   "min_face_distance": min_face_distance, "local_confidence_threshold": local_confidence_threshold,
                   "min_common_hand_joints": min_common_hand_joints, "min_common_face_joints": min_common_face_joints,
                   "hand_normalization": "wrist0_center_wrist0_to_middle_mcp9_length_mean_l2",
                   "face_normalization": "nose30_center_eye36_to_eye45_distance_mean_l2",
                   "admission_rule": "body_OR_hand_a_OR_hand_b_OR_face_independent_thresholds",
                   "sort_score": "max(body,0.5*hand_a,0.5*hand_b,0.5*face)",
                   "threshold_source": "fixed_engineering_values_no_split_fit"}
    adjustments = _ensure_split_pair_groups(groups, frames, pair_config, seed) if ensure_split_pairs else []
    by_clip = {clip: group for group in groups for clip in group["clip_ids"]}
    manifests = {split: [] for split in SPLITS}
    for frame in sorted(frames, key=lambda row: (row["clip_id"], row["frame_idx"], row["frame_id"])):
        group = by_clip[frame["clip_id"]]
        if group["split"] in SPLITS:
            manifests[group["split"]].append({**frame, "schema": SCHEMA, "split": group["split"], "group_id": group["group_id"]})
    pairs = {split: _pairs(rows, pair_config) for split, rows in manifests.items()}
    conflicts = [{**group, "reason": "conflicting_champ_frozen_splits"}
                 for group in groups if group["split"] == "quarantine"]
    registry = {"schema": SCHEMA, "seed": seed, "ratios": list(ratios), "champ_frozen": CHAMP_FROZEN,
                "split_protocol": split_protocol,
                "identity_links": links, "groups": groups, "conflicts": conflicts,
                "ensure_split_pairs": ensure_split_pairs, "split_adjustments": adjustments}
    summary = {"schema": SCHEMA, "seed": seed, "ratios": list(ratios), "input_frames": len(frames),
               "split_protocol": split_protocol,
               "keypoint_visibility_policy": visibility_policy, "keypoint_visibility_policies": visibility_policies,
               "require_visual_review": require_visual_review,
               "ensure_split_pairs": ensure_split_pairs, "split_adjustments": adjustments,
               "visual_review_type": "model_visual_review_not_human_annotation" if require_visual_review else "not_required",
               "quarantined_frames": sum(group["frame_count"] for group in conflicts),
               "quarantined_groups": len(conflicts),
               "splits": {split: {"frames": len(rows), "clips": len({r['clip_id'] for r in rows}),
                                   "groups": len({r['group_id'] for r in rows}), "pairs": len(pairs[split])}
                          for split, rows in manifests.items()},
               "pair_config": pair_config,
               "conditions": {"rgb": True, "dwpose134_2d": True, "smplx": False, "depth": False, "normal": False},
               "identity": {"basis": "video_sha_rgb_sha_and_supplied_clip_links",
                            "same_person_may_cross_splits": split_protocol == "video",
                            "cross_identity_independence_verified": False}}
    root = Path(out_root)
    payloads = {root / "split_registry.json": _dumps(registry) + "\n", root / "summary.json": _dumps(summary) + "\n"}
    for split in SPLITS:
        payloads[root / "manifests" / f"{split}.jsonl"] = "".join(_dumps(row) + "\n" for row in manifests[split])
        payloads[root / f"pairs_{split}.jsonl"] = "".join(_dumps(row) + "\n" for row in pairs[split])
    _publish_metadata(root, payloads)
    return summary


def _png_hw(path):
    """Validate PNG chunks/CRC/decompressed scanlines with stdlib, return original H/W."""
    blob = Path(path).read_bytes()
    if blob[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("invalid PNG signature")
    offset, header, ended, compressed = 8, None, False, []
    while offset < len(blob):
        if offset + 12 > len(blob):
            raise ValueError("truncated PNG chunk")
        size = struct.unpack(">I", blob[offset:offset + 4])[0]
        kind, data = blob[offset + 4:offset + 8], blob[offset + 8:offset + 8 + size]
        if offset + size + 12 > len(blob):
            raise ValueError("truncated PNG chunk")
        crc = struct.unpack(">I", blob[offset + 8 + size:offset + 12 + size])[0]
        if zlib.crc32(kind + data) != crc:
            raise ValueError("invalid PNG CRC")
        offset += size + 12
        if header is None and kind != b"IHDR":
            raise ValueError("PNG must begin with IHDR")
        if kind == b"IHDR":
            if header is not None or size != 13:
                raise ValueError("invalid PNG IHDR")
            header = struct.unpack(">IIBBBBB", data)
        elif kind == b"IDAT":
            compressed.append(data)
        elif kind == b"IEND":
            if size or offset != len(blob):
                raise ValueError("invalid PNG end")
            ended = True
            break
    if not header or not ended or not compressed:
        raise ValueError("incomplete PNG")
    width, height, depth, color, compression, filtering, interlace = header
    legal_depths = {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8), 4: (8, 16), 6: (8, 16)}
    if width <= 0 or height <= 0 or color not in legal_depths or depth not in legal_depths[color] or compression or filtering or interlace:
        raise ValueError("unsupported or invalid PNG header (requires noninterlaced PNG)")
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color]
    row_bytes = (width * channels * depth + 7) // 8
    expected = (row_bytes + 1) * height
    decoder = zlib.decompressobj()
    raw = decoder.decompress(b"".join(compressed), expected + 1)
    if len(raw) != expected or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise ValueError("PNG pixel stream has invalid dimensions or compression")
    if any(raw[index] > 4 for index in range(0, expected, row_bytes + 1)):
        raise ValueError("invalid PNG row filter")
    return [height, width]


def verify_dataset(out_root, check_hashes=True):
    """只读验证并返回 {ok, errors, counts}；调用者以新文件名保存 verification。"""
    root, errors = Path(out_root), []
    counts = {split: {"frames": 0, "pairs": 0} for split in SPLITS}
    try:
        registry, summary = _read_json(root / "split_registry.json"), _read_json(root / "summary.json")
        if not isinstance(registry, dict) or not isinstance(summary, dict):
            raise ValueError("registry/summary must be JSON objects")
        split_protocol = summary.get("split_protocol", "identity")
        if split_protocol not in ("identity", "video") or registry.get("split_protocol", "identity") != split_protocol:
            errors.append("registry/summary split_protocol is invalid or inconsistent")
        identity = summary.get("identity", {})
        if not isinstance(identity, dict):
            raise ValueError("summary.identity must be an object")
        if identity.get("same_person_may_cross_splits", False) is not (split_protocol == "video"):
            errors.append("summary.identity.same_person_may_cross_splits disagrees with split_protocol")
        if identity.get("cross_identity_independence_verified", False) is not False:
            errors.append("summary.identity.cross_identity_independence_verified must remain False")
        require_visual_review = summary.get("require_visual_review", False)
        if not isinstance(require_visual_review, bool):
            raise ValueError("summary.require_visual_review must be a boolean")
        ensure_split_pairs = summary.get("ensure_split_pairs", False)
        if not isinstance(ensure_split_pairs, bool):
            raise ValueError("summary.ensure_split_pairs must be a boolean")
        if registry.get("ensure_split_pairs", False) != ensure_split_pairs:
            errors.append("registry/summary ensure_split_pairs mismatch")
        adjustments = registry.get("split_adjustments", [])
        if not isinstance(adjustments, list) or any(not isinstance(entry, dict) for entry in adjustments):
            raise ValueError("invalid split_adjustments audit")
        if summary.get("split_adjustments", []) != adjustments:
            errors.append("registry/summary split_adjustments mismatch")
        visual_sha, visual_by_frame = (None, {})
        if require_visual_review:
            try:
                visual_sha, visual_by_frame = _visual_evidence(root)
            except (OSError, ValueError, TypeError) as error:
                errors.append(f"visual_review evidence quality_review.json cannot be verified: {error}")
        if registry.get("schema") != SCHEMA or summary.get("schema") != SCHEMA:
            errors.append("registry/summary schema must be hia_rgb_pose_v1")
        if registry.get("champ_frozen") != CHAMP_FROZEN:
            errors.append("CHAMP frozen registry was changed")
        groups = registry["groups"]
        if not isinstance(groups, list):
            raise ValueError("registry groups must be a list")
        for group in groups:
            if not isinstance(group, dict) or any(not isinstance(group.get(key), list) for key in
                    ("clip_ids", "frame_ids", "video_sha256", "rgb_sha256", "frozen_splits")):
                raise ValueError("invalid registry group structure")
            if not isinstance(group.get("group_id"), str) or group.get("split") not in (*SPLITS, "quarantine"):
                raise ValueError("invalid registry group_id/split")
            if group.get("frame_count") != len(group["frame_ids"]):
                raise ValueError("registry frame_count differs from frame_ids")
            if any(not isinstance(value, str) for key in ("clip_ids", "frame_ids", "video_sha256", "rgb_sha256", "frozen_splits") for value in group[key]):
                raise ValueError("registry group membership values must be strings")
        group_by_id = {group["group_id"]: group for group in groups}
        if len(group_by_id) != len(groups):
            errors.append("duplicate registry group_id")
        manifests = {split: _read_jsonl(root / "manifests" / f"{split}.jsonl") for split in SPLITS}
        pairs = {split: _read_jsonl(root / f"pairs_{split}.jsonl") for split in SPLITS}
        if any(not isinstance(row, dict) for table in (*manifests.values(), *pairs.values()) for row in table):
            raise ValueError("manifest/pair rows must be JSON objects")
        if not isinstance(summary.get("splits"), dict) or any(not isinstance(summary["splits"].get(split), dict) for split in SPLITS):
            raise ValueError("invalid summary split counts")
        config = summary["pair_config"]
        if not isinstance(config, dict) or any(isinstance(config.get(key), bool) or not isinstance(config.get(key), (int, float)) or not math.isfinite(config[key]) or config[key] <= 0
                for key in ("min_pose_distance", "min_time_gap_sec", "body_confidence_threshold")):
            raise ValueError("invalid pair_config thresholds")
        motion_schema = config.get("motion_distance_schema")
        if motion_schema is not None and motion_schema != "body_hand_face_v1":
            raise ValueError("unsupported pair_config motion_distance_schema")
        if motion_schema == "body_hand_face_v1":
            if any(isinstance(config.get(key), bool) or not isinstance(config.get(key), (int, float))
                   or not math.isfinite(config[key]) or config[key] <= 0 for key in
                   ("min_hand_distance", "min_face_distance", "local_confidence_threshold")):
                raise ValueError("invalid pair_config local motion thresholds")
            for key, maximum in (("min_common_hand_joints", 21), ("min_common_face_joints", 68)):
                if isinstance(config.get(key), bool) or not isinstance(config.get(key), int) or not 1 <= config[key] <= maximum:
                    raise ValueError(f"invalid pair_config {key}")
        if not isinstance(config.get("max_pairs_per_clip"), int) or config["max_pairs_per_clip"] < 0:
            raise ValueError("invalid pair_config max_pairs_per_clip")
        links = registry.get("identity_links", [])
        if not isinstance(links, list) or any(not isinstance(edge, list) or len(edge) != 2 or
                any(not isinstance(clip, str) for clip in edge) for edge in links):
            raise ValueError("invalid registry identity_links")
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"schema": SCHEMA, "ok": False, "passed": False, "errors": [f"cannot read dataset manifests: {error}"], "counts": counts}
    by_id, ownership, registry_seen = {}, {key: {} for key in ("clip_id", "source_video_sha256", "rgb_sha256", "group_id")}, defaultdict(list)
    config = summary.get("pair_config", {})
    for split, rows in manifests.items():
        counts[split]["frames"] = len(rows)
        for row in rows:
            label = row.get("frame_id", "unknown")
            try:
                _validate_frame(row)
                if require_visual_review:
                    review = _visual_review(row)
                    if visual_sha is None or review["evidence_sha256"].lower() != visual_sha:
                        raise ValueError("visual_review evidence SHA256 differs from quality_review.json")
                    if visual_by_frame.get(label, {}).get("verdict") != "pass":
                        raise ValueError("visual_review frame_id is missing or has no pass verdict in quality_review.json")
                if row.get("schema") != SCHEMA or row.get("split") != split:
                    raise ValueError("manifest schema/split mismatch")
                if label in by_id:
                    raise ValueError("duplicate frame_id")
                by_id[label] = row
                for field, seen in ownership.items():
                    value = row[field]
                    if value in seen and seen[value] != split:
                        errors.append(f"{field} leaks across splits: {value}")
                    seen[value] = split
                group = group_by_id[row["group_id"]]
                if group["split"] != split or row["clip_id"] not in group["clip_ids"]:
                    raise ValueError("frame disagrees with registry group")
                if row["source_video_sha256"] not in group["video_sha256"] or row["rgb_sha256"] not in group["rgb_sha256"]:
                    raise ValueError("frame SHA256 disagrees with registry")
                registry_seen[row["group_id"]].append(label)
                if row["clip_id"] in CHAMP_FROZEN and CHAMP_FROZEN[row["clip_id"]] != split:
                    raise ValueError("CHAMP frozen split mismatch")
                rgb, pose = _path(root, row["rgb_path"]), _path(root, row["pose_path"])
                if _png_hw(rgb) != row["original_hw"]:
                    raise ValueError("PNG dimensions differ from original_hw")
                if check_hashes and _file_hash(rgb) != row["rgb_sha256"]:
                    raise ValueError("RGB SHA256 mismatch")
                numeric = _read_json(pose)
                points = numeric.get("candidate", numeric.get("keypoints"))
                confidence = numeric.get("confidence", numeric.get("scores"))
                _pose(points, confidence)
                if points != row["candidate"] or confidence != row["confidence"]:
                    raise ValueError("pose JSON differs from manifest candidate/confidence")
                _validate_visibility({**numeric, "candidate": points, "confidence": confidence, "original_hw": row["original_hw"]})
                for key in VISIBILITY_FIELDS:
                    if (key in row) != (key in numeric) or row.get(key) != numeric.get(key):
                        raise ValueError(f"pose JSON {key} differs from frame manifest")
            except (OSError, ValueError, KeyError, TypeError, AttributeError, zlib.error) as error:
                errors.append(f"frame {label}: {error}")
    for group in groups:
        frozen = {CHAMP_FROZEN[c] for c in group["clip_ids"] if c in CHAMP_FROZEN}
        if len(frozen) > 1 and group["split"] != "quarantine":
            errors.append(f"conflicting frozen group not quarantined: {group['group_id']}")
        if len(frozen) == 1 and group["split"] != next(iter(frozen)):
            errors.append(f"frozen group split changed: {group['group_id']}")
        if group["split"] != "quarantine" and sorted(registry_seen[group["group_id"]]) != group.get("frame_ids"):
            errors.append(f"registry frame membership mismatch: {group['group_id']}")
    adjusted_ids = set()
    for adjustment in adjustments:
        group = group_by_id.get(adjustment.get("group_id"))
        if group is None or group["group_id"] in adjusted_ids:
            errors.append("split_adjustments references a missing or repeated group")
            continue
        adjusted_ids.add(group["group_id"])
        if any(clip in CHAMP_FROZEN for clip in group["clip_ids"]):
            errors.append(f"split_adjustments moved a frozen group: {group['group_id']}")
        if adjustment.get("from_split") not in SPLITS or adjustment.get("to_split") not in SPLITS or adjustment.get("from_split") == adjustment.get("to_split"):
            errors.append(f"invalid split_adjustments source/destination: {group['group_id']}")
        if group.get("initial_split") != adjustment.get("from_split") or group["split"] != adjustment.get("to_split"):
            errors.append(f"split_adjustments disagrees with group assignment: {group['group_id']}")
        if adjustment.get("clip_ids") != group["clip_ids"]:
            errors.append(f"split_adjustments did not preserve complete group membership: {group['group_id']}")
    if ensure_split_pairs:
        for group in groups:
            if group.get("initial_split") != group["split"] and group["group_id"] not in adjusted_ids:
                errors.append(f"ensure_split_pairs group change missing from split_adjustments: {group['group_id']}")
    registry_owners = {key: {} for key in ("clip_ids", "video_sha256", "rgb_sha256")}
    for group in groups:
        if group["group_id"] != _hash("\0".join(sorted(group["clip_ids"]))):
            errors.append(f"registry group_id does not match clip membership: {group['group_id']}")
        for field, seen in registry_owners.items():
            for value in group[field]:
                if value in seen and seen[value] != group["group_id"]:
                    errors.append(f"registry {field} appears in multiple groups: {value}")
                seen[value] = group["group_id"]
    for left, right in registry.get("identity_links", []):
        seen = registry_owners["clip_ids"]
        if any(clip not in seen and clip not in CHAMP_FROZEN for clip in (left, right)):
            errors.append(f"unknown identity link clip outside registry/CHAMP anchors: {left}, {right}")
        if (left in seen) != (right in seen):
            errors.append(f"identity link anchor missing from connected group: {left}, {right}")
        if left in seen and right in seen and seen[left] != seen[right]:
            errors.append(f"identity link was not grouped: {left}, {right}")
    pair_counts, pair_ids = Counter(), set()
    for split, values in pairs.items():
        counts[split]["pairs"] = len(values)
        if ensure_split_pairs and not values:
            errors.append(f"ensure_split_pairs requires at least one usable pair in {split}")
        for pair in values:
            try:
                if pair.get("schema") != SCHEMA or pair.get("split") != split:
                    raise ValueError("pair schema/split mismatch")
                source, target = by_id[pair["source_frame_id"]], by_id[pair["target_frame_id"]]
                if source["frame_id"] == target["frame_id"]:
                    raise ValueError("self pair")
                if source["split"] != split or target["split"] != split:
                    raise ValueError("pair crosses splits")
                if source["clip_id"] != target["clip_id"] or pair["clip_id"] != source["clip_id"]:
                    raise ValueError("pair crosses clips")
                if source["shot_id"] != target["shot_id"] or pair["shot_id"] != source["shot_id"]:
                    raise ValueError("pair crosses shots")
                for prefix, row in (("source", source), ("target", target)):
                    if pair[f"{prefix}_rgb_path"] != row["rgb_path"] or pair[f"{prefix}_pose_path"] != row["pose_path"]:
                        raise ValueError("pair paths differ from frame manifest")
                gap = abs(source["timestamp_sec"] - target["timestamp_sec"])
                if gap + 1e-9 < config["min_time_gap_sec"] or not math.isclose(gap, pair["time_gap_sec"], abs_tol=1e-9):
                    raise ValueError("pair temporal separation invalid")
                if config.get("motion_distance_schema") == "body_hand_face_v1":
                    distances = _motion_distances(source, target, config)
                    reasons = _selection_reasons(distances, config)
                    if not reasons:
                        raise ValueError("pair body/hand/face independent motion thresholds not met")
                    for field, expected in distances.items():
                        if field not in pair:
                            raise ValueError(f"pair {field} is missing")
                        actual = pair[field]
                        if expected is None:
                            if actual is not None:
                                raise ValueError(f"pair {field} must be None for insufficient trusted geometry")
                        elif isinstance(actual, bool) or not isinstance(actual, (int, float)) or not math.isclose(expected, actual, abs_tol=1e-9):
                            raise ValueError(f"pair {field} differs from recomputed normalized motion")
                    if pair.get("selection_reason") != reasons:
                        raise ValueError("pair selection_reason differs from independently passed motion gates")
                    if isinstance(pair.get("distance"), bool) or not isinstance(pair.get("distance"), (int, float)) or not math.isclose(
                            _motion_score(distances), pair["distance"], abs_tol=1e-9):
                        raise ValueError("pair composite distance differs from motion sort score")
                else:
                    # Historical body-only exports remain verifiable without rewriting frozen artifacts.
                    distance = _distance(source, target, config["body_confidence_threshold"])
                    if distance is None or distance < config["min_pose_distance"] or not math.isclose(distance, pair["distance"], abs_tol=1e-9):
                        raise ValueError("pair pose distance/common trusted joints invalid")
                key = tuple(sorted((source["frame_id"], target["frame_id"])))
                if key in pair_ids:
                    raise ValueError("duplicate pair")
                pair_ids.add(key)
                pair_counts[source["clip_id"]] += 1
                if pair_counts[source["clip_id"]] > config["max_pairs_per_clip"]:
                    raise ValueError("max_pairs_per_clip exceeded")
                if "identity_consistency" in pair:
                    raise ValueError("identity_consistency is not a measured field in this schema")
            except (ValueError, KeyError, TypeError) as error:
                errors.append(f"pair {pair.get('source_frame_id')} -> {pair.get('target_frame_id')}: {error}")
        recorded = summary.get("splits", {}).get(split, {})
        for field in ("frames", "pairs"):
            if recorded.get(field) != counts[split][field]:
                errors.append(f"summary {split}.{field} mismatch")
    return {"schema": SCHEMA, "ok": not errors, "passed": not errors, "check_hashes": bool(check_hashes), "errors": errors, "counts": counts}
