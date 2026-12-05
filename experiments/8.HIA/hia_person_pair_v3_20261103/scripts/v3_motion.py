"""V3 运动幅度分数与自适应选帧。

运动分数只用 DWPose body 0-13（COCO-18 的鼻/颈/肩/肘/腕/髋/膝），
以肩宽+颈-骨盆尺度归一化；选帧按动作幅度优先，同时保证时间间隔、
姿态多样性与至少少量双手可训练帧。
"""
from __future__ import annotations

import math

from v3_body import NECK, NOSE, RHIP, RKNEE, RSHO, RWRI, LSHO, LWRI, LHIP, LKNEE, RELB, LELB, body_distance

MOTION_JOINTS = (RSHO, RELB, RWRI, LSHO, LELB, LWRI, RHIP, RKNEE, LHIP, LKNEE)
JOINT_WEIGHTS = {RWRI: 1.5, LWRI: 1.5}


def _point(frame, index):
    candidate = frame.get("candidate") or []
    confidence = frame.get("confidence") or []
    if len(candidate) <= index or len(confidence) <= index:
        return None
    x, y = candidate[index]
    score = confidence[index]
    if not (isinstance(x, (int, float)) and isinstance(y, (int, float))
            and isinstance(score, (int, float)) and math.isfinite(x)
            and math.isfinite(y) and math.isfinite(score)):
        return None
    return float(x), float(y), float(score)


def _scale(frame):
    shoulder = (_point(frame, RSHO), _point(frame, LSHO))
    neck, right_hip, left_hip = _point(frame, NECK), _point(frame, RHIP), _point(frame, LHIP)
    if all(point is not None and point[2] >= .3 for point in shoulder) and neck is not None and right_hip is not None and left_hip is not None:
        shoulder_width = math.dist(shoulder[0][:2], shoulder[1][:2])
        pelvis = ((right_hip[0] + left_hip[0]) / 2., (right_hip[1] + left_hip[1]) / 2.)
        torso = math.dist(neck[:2], pelvis)
        scale = .5 * (shoulder_width + torso)
        if math.isfinite(scale) and scale > 1e-6:
            return scale, "shoulder_torso"
    height = frame.get("original_hw", [0, 0])[0]
    if height:
        return .25 * float(height), "image_height_fallback"
    return None, "unavailable"


def _neighbor(frames, index, direction, delta_sec, min_gap, max_gap):
    current = frames[index]["timestamp_sec"]
    best = None
    step = 1 if direction > 0 else -1
    cursor = index + step
    while 0 <= cursor < len(frames):
        gap = abs(frames[cursor]["timestamp_sec"] - current)
        if gap < min_gap:
            cursor += step
            continue
        if gap > max_gap:
            break
        if best is None or abs(gap - delta_sec) < abs(best[0] - delta_sec):
            best = (gap, cursor)
        cursor += step
    return best


def motion_scores(frames, delta_sec=.25, min_gap=.1, max_gap=.7):
    """给每个 frame 写 motion{motion_score,motion_max_joint,motion_window_sec,motion_source}。"""
    if not frames:
        return frames
    ordered = sorted(frames, key=lambda frame: (frame["timestamp_sec"], frame["frame_idx"]))
    for index, frame in enumerate(ordered):
        left = _neighbor(ordered, index, -1, delta_sec, min_gap, max_gap)
        right = _neighbor(ordered, index, 1, delta_sec, min_gap, max_gap)
        if left is not None and right is not None:
            before, after = ordered[left[1]], ordered[right[1]]
            window = after["timestamp_sec"] - before["timestamp_sec"]
            source = "two_sided"
        elif right is not None:
            before, after = frame, ordered[right[1]]
            window = after["timestamp_sec"] - before["timestamp_sec"]
            source = "right_sided"
        elif left is not None:
            before, after = ordered[left[1]], frame
            window = after["timestamp_sec"] - before["timestamp_sec"]
            source = "left_sided"
        else:
            frame["motion"] = {"motion_score": None, "motion_max_joint": None,
                              "motion_window_sec": 0., "motion_source": "no_neighbor"}
            continue
        if window <= 1e-6:
            frame["motion"] = {"motion_score": None, "motion_max_joint": None,
                              "motion_window_sec": window, "motion_source": source}
            continue
        scale, scale_source = _scale(before)
        if scale is None:
            scale, scale_source = _scale(after)
        if scale is None:
            frame["motion"] = {"motion_score": None, "motion_max_joint": None,
                              "motion_window_sec": window, "motion_source": source,
                              "scale_source": scale_source}
            continue
        weighted, total_weight, maximum = 0., 0., 0.
        for joint in MOTION_JOINTS:
            p0, p1 = _point(before, joint), _point(after, joint)
            if p0 is None or p1 is None or p0[2] < .3 or p1[2] < .3:
                continue
            displacement = math.dist(p0[:2], p1[:2]) / scale
            # 把窗口位移换算成 2*delta_sec 的等效幅度，便于不同窗口比较。
            amplitude = displacement * (2. * delta_sec / window)
            weight = JOINT_WEIGHTS.get(joint, 1.)
            weighted += amplitude * weight
            total_weight += weight
            maximum = max(maximum, amplitude)
        if total_weight <= 0:
            frame["motion"] = {"motion_score": None, "motion_max_joint": None,
                              "motion_window_sec": window, "motion_source": source,
                              "scale_source": scale_source}
            continue
        frame["motion"] = {"motion_score": float(weighted / total_weight),
                          "motion_max_joint": float(maximum),
                          "motion_window_sec": float(window),
                          "motion_source": source,
                          "scale_source": scale_source}
    _motion_percentiles(ordered)
    return frames


def _motion_percentiles(frames):
    scored = [(frame, frame["motion"]["motion_score"]) for frame in frames
              if frame.get("motion") and frame["motion"].get("motion_score") is not None]
    if not scored:
        for frame in frames:
            frame.setdefault("motion", {})
            frame["motion"]["motion_percentile"] = 0.
        return
    ordered = sorted(value for _, value in scored)
    count = len(ordered)
    for frame, value in scored:
        rank = sum(1 for other in ordered if other <= value) - 1
        frame["motion"]["motion_percentile"] = float(rank / (count - 1)) if count > 1 else 1.
    for frame in frames:
        frame.setdefault("motion", {})
        frame["motion"].setdefault("motion_percentile", 0.)


def _motion_value(frame):
    value = (frame.get("motion") or {}).get("motion_score")
    return float(value) if value is not None else -1.


def _unique_times(frames, min_gap):
    kept, last = [], None
    for frame in sorted(frames, key=lambda item: item["timestamp_sec"]):
        if last is None or frame["timestamp_sec"] - last >= min_gap:
            kept.append(frame)
            last = frame["timestamp_sec"]
    return kept


def select_frames(frames, *, max_frames=40, min_frames=4, min_gap=.12, min_body_distance=.01):
    """从 main_pass 帧里按动作幅度选帧；返回按时间排序的 selected 列表。"""
    passed = [frame for frame in frames if (frame.get("quality") or {}).get("main_pass") is True]
    if len(passed) < min_frames:
        return []
    if len(passed) <= max_frames:
        selected = _unique_times(passed, min_gap)
        if len(selected) < min_frames:
            chosen = {id(frame) for frame in selected}
            for frame in sorted(passed, key=lambda item: -_motion_value(item)):
                if len(selected) >= min_frames:
                    break
                if id(frame) not in chosen:
                    selected.append(frame)
                    chosen.add(id(frame))
        for rank, frame in enumerate(sorted(selected, key=lambda item: -_motion_value(item)), 1):
            frame["selection"] = {"rank": rank, "reason": "all_passed",
                                  "motion_score": _motion_value(frame)}
        return sorted(selected, key=lambda item: item["timestamp_sec"])

    ordered = sorted(passed, key=lambda frame: (-_motion_value(frame), frame["timestamp_sec"]))
    selected = []
    for frame in ordered:
        if len(selected) >= max_frames:
            break
        if any(abs(frame["timestamp_sec"] - other["timestamp_sec"]) < min_gap for other in selected):
            continue
        if len(selected) >= min_frames and any(
                (body_distance(frame, other) or 0.) < min_body_distance for other in selected):
            continue
        selected.append(frame)
        frame["selection"] = {"rank": len(selected), "reason": "motion_top",
                              "motion_score": _motion_value(frame)}
    # 时间覆盖补位：按时间分箱，每箱补一个最高运动帧。
    if len(selected) < max_frames:
        times = [frame["timestamp_sec"] for frame in passed]
        low, high = min(times), max(times)
        bins = max(1, max_frames - len(selected))
        chosen = {id(frame) for frame in selected}
        for bin_index in range(bins):
            lo = low + (high - low) * bin_index / bins
            hi = low + (high - low) * (bin_index + 1) / bins
            candidates = [frame for frame in passed
                          if id(frame) not in chosen and lo <= frame["timestamp_sec"] <= hi]
            if not candidates:
                continue
            frame = max(candidates, key=_motion_value)
            if any(abs(frame["timestamp_sec"] - other["timestamp_sec"]) < min_gap for other in selected):
                continue
            selected.append(frame)
            chosen.add(id(frame))
            frame["selection"] = {"rank": len(selected), "reason": "time_bin",
                                  "motion_score": _motion_value(frame)}
            if len(selected) >= max_frames:
                break
    # 补足：只按时间间隔补。
    if len(selected) < max_frames:
        for frame in ordered:
            if len(selected) >= max_frames:
                break
            if id(frame) in {id(item) for item in selected}:
                continue
            if any(abs(frame["timestamp_sec"] - other["timestamp_sec"]) < min_gap for other in selected):
                continue
            selected.append(frame)
            frame["selection"] = {"rank": len(selected), "reason": "fill",
                                  "motion_score": _motion_value(frame)}
    # 保证至少少量双手 trainable 帧。
    if selected:
        both = [frame for frame in passed if (frame.get("quality") or {}).get("strict_subset") is True]
        if both and not any((frame.get("quality") or {}).get("strict_subset") is True for frame in selected):
            extra = max(both, key=_motion_value)
            if len(selected) < max_frames:
                selected.append(extra)
                extra["selection"] = {"rank": len(selected), "reason": "both_hands",
                                      "motion_score": _motion_value(extra)}
            else:
                replace = min(selected, key=_motion_value)
                selected.remove(replace)
                selected.append(extra)
                extra["selection"] = {"rank": len(selected), "reason": "both_hands",
                                      "motion_score": _motion_value(extra)}
    return sorted(selected, key=lambda item: item["timestamp_sec"])


def selection_summary(frames, selected):
    def quantile(values, q):
        if not values:
            return None
        values = sorted(values)
        index = max(0, min(len(values) - 1, int(len(values) * q) - 1))
        return values[index]
    scores = [_motion_value(frame) for frame in selected]
    return {
        "evaluated": len(frames),
        "main_pass": sum(1 for frame in frames if (frame.get("quality") or {}).get("main_pass") is True),
        "selected": len(selected),
        "motion_p25": quantile(scores, .25),
        "motion_p50": quantile(scores, .50),
        "motion_p90": quantile(scores, .90),
        "both_hands_selected": sum(1 for frame in selected
                                   if (frame.get("quality") or {}).get("strict_subset") is True),
    }
