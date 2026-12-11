"""SDPose-only condition anchors and independent candidate geometry for the judge study."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from src.evaluation import hand_plausibility
from src.evaluation.sdpose import coco17, valid_joints
from src.pose_control.qwen21_full.native_rl.rewards import PersonPose, _assign, _iou, _pose_score

from .config import RegionConfigSpec
from .judge.schema import RegionSpec


_FACE = slice(24, 92)
_HANDS = {"left_hand": (slice(92, 113), 7), "right_hand": (slice(113, 134), 4)}
_INTERACTION_ID = "p1_p2:interaction"
_BACKGROUND_ID = "scene:background"


@dataclass(frozen=True)
class _Hand:
    points: np.ndarray
    valid: np.ndarray
    box: np.ndarray


def _read_people(people: list[dict], hw: tuple[int, int]) -> list[PersonPose]:
    height, width = hw
    if height <= 0 or width <= 0:
        raise ValueError("SDPose requires a positive canvas size")
    if not isinstance(people, list):
        raise ValueError("Expected the SDPose worker people list")
    poses = []
    for person in people:
        try:
            points = np.asarray(person["points"], dtype=float)
            scores = np.asarray(person["scores"], dtype=float)
            box = np.asarray(person["box_xyxy"], dtype=float)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Malformed SDPose worker person") from exc
        if points.shape != (134, 2) or scores.shape != (134,) or box.shape != (4,):
            raise ValueError("SDPose worker must provide geometry-134 points, scores and a person box")
        if not np.isfinite(box).all():
            raise ValueError("SDPose worker person box must be finite")
        box = np.clip(box, 0, [width, height, width, height])
        if not (box[2:] > box[:2]).all():
            raise ValueError("SDPose worker person box must intersect the canvas")
        body, body_scores = coco17({"points": points, "scores": scores})
        poses.append(PersonPose(
            body, valid_joints(body, body_scores, width, height), box,
            points, valid_joints(points, scores, width, height),
        ))
    return poses


def _target_poses(people: list[dict], hw: tuple[int, int]) -> list[PersonPose]:
    poses = _read_people(people, hw)
    if len(poses) > 2:
        raise ValueError("The condition must identify at most two target SDPose people")
    return sorted(poses, key=lambda pose: (pose.box[0] + pose.box[2], *pose.box))


def _point_box(points: np.ndarray) -> np.ndarray:
    low, high = points.min(axis=0), points.max(axis=0)
    return np.concatenate((low, np.maximum(high, low + 1)))


def _box1000(box: np.ndarray, hw: tuple[int, int]) -> tuple[int, int, int, int]:
    height, width = hw
    coords = np.clip((box / [width, height, width, height]) * 1000, 0, 1000)
    return (*map(int, np.floor(coords[:2])), *map(int, np.ceil(coords[2:])))


def _face_box(pose: PersonPose, cfg: RegionConfigSpec) -> np.ndarray | None:
    points = pose.wholebody[_FACE][pose.wholebody_valid[_FACE]]
    return _point_box(points) if len(points) >= cfg.min_face_joints else None


def _hands(pose: PersonPose, cfg: RegionConfigSpec) -> dict[str, _Hand]:
    hands = {}
    for side, (slots, _) in _HANDS.items():
        points, valid = pose.wholebody[slots], pose.wholebody_valid[slots]
        selected = points[valid]
        if len(selected) < cfg.min_hand_joints:
            continue
        if np.linalg.norm(np.ptp(selected, axis=0)) >= cfg.min_hand_diagonal_px:
            hands[side] = _Hand(points, valid, _point_box(selected))
    return hands


def _wrist(pose: PersonPose, side: str, hand: _Hand | None) -> np.ndarray | None:
    body_wrist = _HANDS[side][1]
    if pose.wholebody_valid[body_wrist]:
        return pose.wholebody[body_wrist]
    if hand is not None and hand.valid[0]:
        return hand.points[0]
    return None


def _interaction_pairs(
    targets: list[PersonPose], hands: list[dict[str, _Hand]], *, distance_limit: float,
) -> tuple[tuple[str, str], ...]:
    if len(targets) != 2:
        return ()
    pairs = []
    for left, right in product(*hands):
        first = _wrist(targets[0], left, hands[0][left])
        second = _wrist(targets[1], right, hands[1][right])
        if first is not None and second is not None and np.linalg.norm(first - second) <= distance_limit:
            pairs.append((left, right))
    return tuple(pairs)


def _interaction_box(hands: list[dict[str, _Hand]], pairs: tuple[tuple[str, str], ...]) -> np.ndarray | None:
    boxes = []
    for left, right in pairs:
        if left in hands[0] and right in hands[1]:
            boxes.extend((hands[0][left].box, hands[1][right].box))
    if not boxes:
        return None
    bounds = np.stack(boxes)
    return np.concatenate((bounds[:, :2].min(axis=0), bounds[:, 2:].max(axis=0)))


def build_anchors(
    target_people: list[dict], *, hw: tuple[int, int], cfg: RegionConfigSpec,
) -> tuple[RegionSpec, ...]:
    """Freeze visible target regions in left-to-right person order before candidates exist."""
    targets = _target_poses(target_people, hw)
    target_hands = [_bind_hands(pose, cfg) for pose in targets]
    specs = []
    for index, (pose, hands) in enumerate(zip(targets, target_hands, strict=True), start=1):
        person_id = f"p{index}"
        for part, hand in hands.items():
            specs.append(RegionSpec(f"{person_id}:{part}", person_id, part, True, _box1000(hand.box, hw)))
        face_box = _face_box(pose, cfg)
        if face_box is not None:
            specs.append(RegionSpec(f"{person_id}:face", person_id, "face", True, _box1000(face_box, hw)))
        specs.append(RegionSpec(f"{person_id}:body", person_id, "body", bool(pose.valid.any()), _box1000(pose.box, hw)))
    pairs = _interaction_pairs(targets, target_hands, distance_limit=cfg.interaction_proximity_ratio * np.hypot(*hw))
    interaction_box = _interaction_box(target_hands, pairs)
    if interaction_box is not None:
        specs.append(RegionSpec(_INTERACTION_ID, "p1_p2", "interaction", True, _box1000(interaction_box, hw)))
    specs.append(RegionSpec(_BACKGROUND_ID, "scene", "background", True, (0, 0, 1000, 1000)))
    return tuple(specs)


def _match_people(targets: list[PersonPose], predictions: list[PersonPose], diagonal: float):
    # Same identity-blind IoU/Body17 assignment as the Native RL evaluator.
    similarity = np.zeros((len(targets), len(predictions)))
    oks = np.zeros_like(similarity)
    for i, target in enumerate(targets):
        visible = target.valid.any()
        for j, candidate in enumerate(predictions):
            if visible:
                oks[i, j] = _pose_score(target, candidate, diagonal)[0]
            similarity[i, j] = 0.6 * _iou(target.box, candidate.box) + 0.4 * oks[i, j]
    assignment = _assign(similarity, 0.10)
    pose_scores = [
        (float(oks[i, j]) if j is not None else 0.0) if target.valid.any() else None
        for i, (target, j) in enumerate(zip(targets, assignment, strict=True))
    ]
    return assignment, pose_scores


def _relative(point: np.ndarray, box: np.ndarray) -> np.ndarray:
    return (point - (box[:2] + box[2:]) * 0.5) / np.linalg.norm(box[2:] - box[:2])


def _bind_hands(
    candidate: PersonPose, cfg: RegionConfigSpec, *,
    target: PersonPose | None = None, target_hands: dict[str, _Hand] | None = None,
) -> dict[str, _Hand]:
    observed = _hands(candidate, cfg)
    if not observed:
        return {}
    left, right = _HANDS

    def cost(part: str, detected: str) -> float:
        hand = observed[detected]
        # Require evidence to override the wholebody model's anatomical slot.
        swap_cost = 0.02 if part != detected else 0.0
        if not hand.valid[0]:
            return float("inf") if swap_cost else 0.0
        root = _relative(hand.points[0], candidate.box)
        prior_hand = target_hands.get(part) if target_hands is not None else None
        prior = _wrist(target, part, prior_hand) if target is not None else None
        prior_cost = np.linalg.norm(root - _relative(prior, target.box)) if prior is not None else 0.0
        wrist_slot = _HANDS[part][1]
        if candidate.wholebody_valid[wrist_slot]:
            wrist = _relative(candidate.wholebody[wrist_slot], candidate.box)
            return float(np.linalg.norm(root - wrist) + 0.15 * prior_cost + swap_cost)
        if prior is not None:
            return float(0.35 * prior_cost + swap_cost)
        # With two observed hands, the wrist of one side can resolve the other by exclusion.
        return float("inf") if swap_cost and len(observed) == 1 else swap_cost

    if len(observed) == 1:
        detected, hand = next(iter(observed.items()))
        return {min(_HANDS, key=lambda side: cost(side, detected)): hand}
    if cost(left, right) + cost(right, left) < cost(left, left) + cost(right, right):
        return {left: observed[right], right: observed[left]}
    return observed


def _hand_anatomy(hand: _Hand) -> tuple[float | None, dict]:
    from src.evaluation.hand_plausibility import FINGERS, NON_THUMB

    diagnostic = {"visible_hand_joints": int(hand.valid.sum()), "scored_fingers": 0}
    palm_joints = [0, *(FINGERS[name][0] for name in NON_THUMB)]
    if not hand.valid[palm_joints].all():
        diagnostic["hand_plausibility_status"] = "palm_joints_missing"
        return None, diagnostic
    report = hand_plausibility.analyze_hand(hand.points, hand.valid)
    checked = {name for name, finger in report["fingers"].items() if "segment_px" in finger}
    diagnostic.update(scored_fingers=len(checked), anatomy_flags=report["flags"])
    if "palm_px" in report:
        diagnostic["palm_px"] = report["palm_px"]
    if not checked:
        diagnostic["hand_plausibility_status"] = report["flags"][0] if report["flags"] else "no_complete_finger"
        return None, diagnostic
    failed = set()
    for flag in report["flags"]:
        if flag.startswith("tips_collapsed:"):
            failed.update(flag.split(":", 1)[1].split("+"))
        else:
            failed.add(flag.split(":", 1)[0])
    diagnostic["hand_plausibility_status"] = "measured"
    return len(checked - failed) / len(checked), diagnostic


def _region_result(
    spec: RegionSpec, *, hw: tuple[int, int], box: np.ndarray | None, matched: bool,
    pose_oks: float | None, hand_score: float | None = None, diagnostic: dict | None = None,
) -> dict:
    if spec.body_part == "background":
        status = "not_applicable"
    elif not spec.expected_visible:
        status = "target_unavailable"
        box, pose_oks, hand_score = None, None, None
    else:
        status = "detected" if box is not None else "candidate_miss"
    return {
        "expected_visible": spec.expected_visible,
        "bbox_1000": _box1000(box, hw) if box is not None else None,
        "pose_oks": pose_oks,
        "hand_plausibility": hand_score,
        "matched": matched,
        "detectable": box is not None,
        "status": status,
        "diagnostic": diagnostic or {},
    }


def match_candidate(
    target_people: list[dict], predicted_people: list[dict], anchors: tuple[RegionSpec, ...],
    *, hw: tuple[int, int], cfg: RegionConfigSpec,
) -> dict[str, dict]:
    """Match one candidate against locked target regions after a successful SDPose call."""
    targets, predicted = _target_poses(target_people, hw), _read_people(predicted_people, hw)
    diagonal = float(np.hypot(*hw))
    assignment, pose_oks = _match_people(targets, predicted, diagonal)
    person_slots = {f"p{i}": i - 1 for i in range(1, len(targets) + 1)}
    target_hands = [_bind_hands(target, cfg) for target in targets]
    bound_hands = [
        _bind_hands(predicted[j], cfg, target=target, target_hands=hands) if j is not None else {}
        for target, hands, j in zip(targets, target_hands, assignment, strict=True)
    ]
    pairs = _interaction_pairs(targets, target_hands, distance_limit=cfg.interaction_proximity_ratio * diagonal)

    results = {}
    for spec in anchors:
        if spec.region_id in results:
            raise ValueError("Duplicate SDPose anchor region")
        part = spec.body_part
        box, score, hand_score, diagnostic, matched = None, None, None, None, False
        if part == "interaction":
            if not pairs:
                raise ValueError("Interaction anchor requires two target people with nearby hands")
            box = _interaction_box(bound_hands, pairs)
            matched = all(j is not None for j in assignment)
            if all(oks is not None for oks in pose_oks):
                score = float(np.mean(pose_oks))
        elif part != "background":
            if spec.person_id not in person_slots:
                raise ValueError("SDPose anchor refers to an unknown target person")
            slot = person_slots[spec.person_id]
            index = assignment[slot]
            matched, score = index is not None, pose_oks[slot]
            if part in _HANDS and spec.expected_visible:
                hand = bound_hands[slot].get(part)
                if hand is None:
                    hand_score, diagnostic = 0.0, {"hand_plausibility_status": "candidate_miss"}
                else:
                    box = hand.box
                    hand_score, diagnostic = _hand_anatomy(hand)
            elif matched:
                candidate = predicted[index]
                if part == "face":
                    box = _face_box(candidate, cfg)
                elif candidate.valid.any():
                    box = candidate.box
        results[spec.region_id] = _region_result(
            spec, hw=hw, box=box, matched=matched, pose_oks=score, hand_score=hand_score, diagnostic=diagnostic,
        )
    return results
