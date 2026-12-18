"""Target-locked endpoint accuracy and a bounded identity signal for tied faces."""
import math

import numpy as np
import torch

from .study_pose import _bind_hands, _hand_anatomy, _match_people, _read_people
from ..qwen21_full.region_rewards import pose_metrics


def anatomy_targets(poses, region):
    """Select only reference hands with sufficient palm resolution and complete fingers."""
    return [f"p{i}:{side}" for i, pose in enumerate(poses, 1)
            for side, hand in _bind_hands(pose, region).items() if _hand_anatomy(hand)[0] is not None]


def anatomy_coverage(eligible, references):
    rows = {name: references[name] for name in eligible}
    return {name: {"score": row["hand_plausibility"],
                   "status": row["diagnostic"]["hand_plausibility_status"]}
            for name, row in rows.items()}


def endpoint_score(targets, people, hw):
    """COCO17 wrists/ankles. Eligibility and distance scale depend only on the target."""
    observed = _read_people(people, hw)
    assignment, _ = _match_people(targets, observed, math.hypot(*hw))
    scores = {}
    for i, (target, index) in enumerate(zip(targets, assignment, strict=True)):
        pred = observed[index] if index is not None else None
        scale = max(1., float(np.linalg.norm(target.box[2:] - target.box[:2])))
        for joint, name in ((9, "left_wrist"), (10, "right_wrist"),
                            (15, "left_ankle"), (16, "right_ankle")):
            if not target.valid[joint]:
                continue
            value = 0.
            if pred is not None and pred.valid[joint]:
                distance = float(np.linalg.norm(target.points[joint] - pred.points[joint]))
                value = math.exp(-.5 * (distance / (.10 * scale)) ** 2)
            scores[f"p{i+1}:{name}"] = value
    return min(scores.values(), default=None), scores


def adjust_pose(values, detail, targets, people, hw, weight):
    worst, scores = endpoint_score(targets, people, hw)
    original = values["pose"]
    detail.update(body17_oks=original, endpoint_scores=scores, worst_endpoint=worst)
    if worst is not None:
        # A correct extremity cannot compensate for poor overall pose.
        values["pose"] = original - weight * max(0., original - worst)


def endpoint_misses(details, ids):
    """A missing endpoint or offset over 20% of the target box diagonal vetoes global promotion."""
    return [cid for item, cid in zip(details, ids, strict=True)
            if any(v < math.exp(-2.) for v in item["global_details"]["endpoint_scores"].values())]


def face_fallback(ids, details, masks, scores, advantage, stats, evidence, region):
    """Never turn a missing identity, failed candidate or tied identity into a ranking."""
    report = stats["face_identity_fallback"] = {}
    for j, name in enumerate(ids):
        if not name.endswith(":face") or stats["active_regions"][j]:
            continue
        pid = name.split(":")[0]
        slot = int(pid[1:]) - 1
        available = {}
        for i, (item, cid) in enumerate(zip(details, evidence["ordered_ids"], strict=True)):
            d = item["global_details"]
            if (cid in evidence["failures"] or d["identity_states"].get(pid) != "observed"
                    or not torch.isfinite(scores[i, j]) or not masks[i, j].any()
                    or stats["severe_regions"][i][j]):
                continue
            value = d["id_cosine"][slot]
            if value is not None and math.isfinite(value) and -1 <= value <= 1:
                available[i] = value
        info = report[name] = dict(eligible=list(available), status="insufficient_identity")
        if len(available) < region.min_valid:
            continue
        x = torch.tensor(list(available.values()), dtype=torch.float64)
        std = float(x.std(unbiased=False))
        info.update(std_cosine=std, status="low_identity_variance")
        if std <= region.std_floor:
            continue
        # Use raw cosine deviations, not unit-variance normalization of small differences.
        advantage[:, j] = 0.
        advantage[list(available), j] = (x - x.mean()).clamp(-.25, .25).to(advantage)
        for i in range(len(details)):
            if i not in available:
                masks[i, j] = 0.
        stats["active_regions"][j] = True
        info.update(status="identity_only", advantage=advantage[:, j].tolist())


def hand_fallback(ids, details, masks, scores, advantage, stats, evidence, region, targets, hw):
    """Use target-relative gesture only when the original hand column lacks variance."""
    report = stats["hand_gesture_fallback"] = {}
    columns = [(j, name) for j, name in enumerate(ids)
               if name.endswith((":left_hand", ":right_hand")) and not stats["active_regions"][j]]
    if not columns:
        return
    values = {name: {} for _, name in columns}
    for i, (item, cid) in enumerate(zip(details, evidence["ordered_ids"], strict=True)):
        if cid in evidence["failures"]:
            continue
        people = _read_people(item["pose_detections"]["people"], hw)
        assignment, _ = _match_people(targets, people, math.hypot(*hw))
        for j, name in columns:
            pid, side = name.split(":")
            slot = int(pid[1:]) - 1
            matched = assignment[slot]
            if (matched is None or stats["severe_regions"][i][j] or not torch.isfinite(scores[i, j])
                    or not masks[i, j].any() or not item["visibility_states"][name]["detected"]):
                continue
            target, pred = targets[slot], people[matched]
            hand = pose_metrics(target.wholebody, target.wholebody_valid,
                                pred.wholebody, pred.wholebody_valid, hw)[side]
            # The target defines the denominator. Missing predicted joints earn zero.
            if hand["gesture_reward"] is not None:
                values[name][i] = hand["gesture_reward"]
    for j, name in columns:
        available = values[name]
        info = report[name] = dict(eligible=list(available), gesture=list(available.values()),
                                   status="insufficient_gesture")
        if len(available) < region.min_valid:
            continue
        x = torch.tensor(list(available.values()), dtype=torch.float64)
        std = float(x.std(unbiased=False))
        info.update(std_gesture=std, status="low_gesture_variance")
        if std <= region.std_floor:
            continue
        advantage[:, j] = 0.
        advantage[list(available), j] = (x - x.mean()).clamp(-.25, .25).to(advantage)
        for i in range(len(details)):
            if i not in available:
                masks[i, j] = 0.
        stats["active_regions"][j] = True
        info.update(status="gesture_only", advantage=advantage[:, j].tolist())
