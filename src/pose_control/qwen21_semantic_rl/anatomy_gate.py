"""Whole-candidate guard applied once, after group normalization and before PPO."""
from collections.abc import Mapping, Sequence
import json
import math
import re

import numpy as np
import torch

from .config import sha256_bytes
from .judge.group_reward.response_validator import is_severe_region_row


HARD_REASON = "all_severe_anatomy"
COUNT_DISPUTE_POLICIES = ("legacy", "duplicate_box_review_v1", "duplicate_box_review_v2")
DUPLICATE_BOX_REVIEW_POLICY = "duplicate_box_review_v1"
DUPLICATE_BOX_REVIEW_V2_POLICY = "duplicate_box_review_v2"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# First-principles geometric + Body17 duplicate detection criteria.
# Box coverage is a clue only and can NEVER clear an extra box without Body17 joint support.
_MIN_TARGET_VISIBLE_JOINTS = 4
_MIN_TARGET_POSE_OKS = 0.30
_MIN_DUP_BOX_COVERAGE = 0.70
_MIN_DUP_BOX_IOU = 0.25
_MIN_DUP_SHARED_JOINTS = 5
_MIN_DUP_SHARED_RATIO_EXTRA = 0.60
_MAX_DUP_MEDIAN_JOINT_DIST_NORM = 0.05
_CLOSE_JOINT_DIST_NORM = 0.08
_MIN_DUP_CLOSE_JOINT_FRACTION = 0.75
_MIN_DUP_JOINTS_IN_EXPANDED_BOX = 0.75
_MATCHED_BOX_EXPAND = 1.15

# First-principles matched-pair Body17 distinctness criteria (v2):
# Two distinct detection indices can still point to the same skeleton (duplicate boxes on one person).
_MIN_DISTINCT_SHARED_JOINTS = 4
_MIN_DISTINCT_MEDIAN_JOINT_DIST_NORM = 0.08
_MIN_DISTINCT_SEPARATED_JOINTS = 4
_MIN_DISTINCT_SEPARATED_FRACTION = 0.50
_SPARSE_PAIR_MAX_IOU = 0.10
_SPARSE_PAIR_MAX_COV = 0.25
_SPARSE_PAIR_MIN_CENTROID_NORM = 0.25


def diagnosis(response, ordered_ids, size):
    rows = response["candidates"]
    by_id = {row["candidate_id"]: row for row in rows}
    if (len(rows) != size or len(by_id) != size or len(ordered_ids) != size
            or set(ordered_ids) != set(by_id)):
        raise ValueError("Invalid anatomy candidate mapping")
    failures = {}
    for cid in ordered_ids:
        row = by_id[cid]
        anatomy = row["anatomy_diagnosis"]["severe_anatomy_defect"]
        count = row["preservation"]["person_count_correct"]
        if type(anatomy) is not bool or type(count) is not bool:
            raise ValueError("Missing validated anatomy or person count")
        reasons = []
        if anatomy:
            reasons.append("severe_anatomy")
        if not count:
            reasons.append("wrong_person_count")
        reasons.extend(r["region_id"] for r in row["regions"]
                       if r["body_part"] == "body" and r["evaluable"] and is_severe_region_row(r))
        if reasons:
            failures[cid] = reasons
    return {"ordered_ids": list(ordered_ids), "failures": failures}


def _box_intersection_area(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    x2, y2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _box_area(box: np.ndarray) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def _expand_xyxy(box: np.ndarray, scale: float, hw: tuple[int, int]) -> tuple[float, float, float, float]:
    h, w = hw
    dx = (float(box[2]) - float(box[0])) * (scale - 1.0) * 0.5
    dy = (float(box[3]) - float(box[1])) * (scale - 1.0) * 0.5
    return (
        max(0.0, float(box[0]) - dx),
        max(0.0, float(box[1]) - dy),
        min(float(w), float(box[2]) + dx),
        min(float(h), float(box[3]) + dy),
    )


def _validate_sha256(value: object, label: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise ValueError(f"Expected a 64-char hex SHA256 for {label}")
    return value


def _compare_extra_to_matched(extra_pose, matched_pose, *, matched_idx: int, hw: tuple[int, int]) -> dict:
    inter = _box_intersection_area(extra_pose.box, matched_pose.box)
    area_e = _box_area(extra_pose.box)
    area_m = _box_area(matched_pose.box)
    union = area_e + area_m - inter
    cov_extra_in_matched = inter / area_e if area_e > 0 else 0.0
    cov_matched_in_extra = inter / area_m if area_m > 0 else 0.0
    max_cov = max(cov_extra_in_matched, cov_matched_in_extra)
    iou = inter / union if union > 0 else 0.0

    shared = extra_pose.valid & matched_pose.valid
    n_extra = int(extra_pose.valid.sum())
    n_matched = int(matched_pose.valid.sum())
    n_shared = int(shared.sum())
    shared_ratio_extra = float(n_shared / n_extra) if n_extra > 0 else 0.0

    ref_scale = max(float(np.linalg.norm(matched_pose.box[2:] - matched_pose.box[:2])), 1.0)
    if n_shared > 0:
        dists_norm = np.linalg.norm(extra_pose.points[shared] - matched_pose.points[shared], axis=-1) / ref_scale
        median_dist_norm = float(np.median(dists_norm))
        close_fraction = float((dists_norm <= _CLOSE_JOINT_DIST_NORM).mean())
    else:
        median_dist_norm = None
        close_fraction = 0.0

    if n_extra > 0:
        ex1, ey1, ex2, ey2 = _expand_xyxy(matched_pose.box, _MATCHED_BOX_EXPAND, hw)
        pts = extra_pose.points[extra_pose.valid]
        in_exp = float(((pts[:, 0] >= ex1) & (pts[:, 0] <= ex2) & (pts[:, 1] >= ey1) & (pts[:, 1] <= ey2)).mean())
    else:
        in_exp = 0.0

    checks = {
        "box_coverage_clue": max_cov >= _MIN_DUP_BOX_COVERAGE,
        "box_iou_clue": iou >= _MIN_DUP_BOX_IOU,
        "sufficient_shared_joints": n_shared >= _MIN_DUP_SHARED_JOINTS,
        "shared_ratio_extra": shared_ratio_extra >= _MIN_DUP_SHARED_RATIO_EXTRA,
        "body17_median_aligned": median_dist_norm is not None and median_dist_norm <= _MAX_DUP_MEDIAN_JOINT_DIST_NORM,
        "body17_close_fraction": close_fraction >= _MIN_DUP_CLOSE_JOINT_FRACTION,
        "extra_joints_within_matched_box": in_exp >= _MIN_DUP_JOINTS_IN_EXPANDED_BOX,
    }
    return {
        "matched_detection_index": matched_idx,
        "box_coverage_extra_in_matched": round(cov_extra_in_matched, 6),
        "box_coverage_matched_in_extra": round(cov_matched_in_extra, 6),
        "max_box_coverage": round(max_cov, 6),
        "box_iou": round(iou, 6),
        "extra_visible_body17": n_extra,
        "matched_visible_body17": n_matched,
        "shared_visible_body17": n_shared,
        "shared_ratio_extra": round(shared_ratio_extra, 6),
        "median_joint_dist_norm": None if median_dist_norm is None else round(median_dist_norm, 6),
        "close_joint_fraction": round(close_fraction, 6),
        "extra_joints_in_matched_expanded_box": round(in_exp, 6),
        "checks": checks,
        "is_duplicate": all(checks.values()),
    }


def _check_matched_pair_distinct(pose_a, pose_b, *, idx_a: int, idx_b: int) -> dict:
    """Symmetrically check whether two matched detections represent two distinct Body17 people.

    Fails closed (`pair_distinct=False`) when the two boxes share nearly identical Body17 joints
    (same skeleton duplicated across boxes, even with slight joint jitter) or lack sufficient
    visible Body17 evidence while overlapping.
    """
    inter = _box_intersection_area(pose_a.box, pose_b.box)
    area_a = _box_area(pose_a.box)
    area_b = _box_area(pose_b.box)
    union = area_a + area_b - inter
    cov_ab = inter / area_a if area_a > 0 else 0.0
    cov_ba = inter / area_b if area_b > 0 else 0.0
    max_cov = max(cov_ab, cov_ba)
    iou = inter / union if union > 0 else 0.0

    diag_a = float(np.linalg.norm(pose_a.box[2:] - pose_a.box[:2]))
    diag_b = float(np.linalg.norm(pose_b.box[2:] - pose_b.box[:2]))
    pair_scale = max(min(diag_a, diag_b), 1.0)

    n_a = int(pose_a.valid.sum())
    n_b = int(pose_b.valid.sum())
    shared = pose_a.valid & pose_b.valid
    n_shared = int(shared.sum())

    centroid_dist_norm = None
    if n_a > 0 and n_b > 0:
        ca = pose_a.points[pose_a.valid].mean(axis=0)
        cb = pose_b.points[pose_b.valid].mean(axis=0)
        centroid_dist_norm = float(np.linalg.norm(ca - cb) / pair_scale)

    if n_shared >= _MIN_DISTINCT_SHARED_JOINTS:
        dists_norm = np.linalg.norm(pose_a.points[shared] - pose_b.points[shared], axis=-1) / pair_scale
        median_dist_norm = float(np.median(dists_norm))
        separated_joints = int((dists_norm > _CLOSE_JOINT_DIST_NORM).sum())
        separated_fraction = float(separated_joints / n_shared)
        close_fraction = float(1.0 - separated_fraction)
        checks = {
            "sufficient_shared_joints": True,
            "body17_median_separated": median_dist_norm >= _MIN_DISTINCT_MEDIAN_JOINT_DIST_NORM,
            "body17_separated_count": separated_joints >= _MIN_DISTINCT_SEPARATED_JOINTS,
            "body17_separated_fraction": separated_fraction >= _MIN_DISTINCT_SEPARATED_FRACTION,
        }
        pair_distinct = all(checks.values())
        reason = "distinct_body17_skeletons" if pair_distinct else "same_skeleton_or_insufficient_body17_separation"
    else:
        median_dist_norm = None
        separated_joints = 0
        separated_fraction = 0.0
        close_fraction = 0.0
        spatially_disjoint = (
            iou < _SPARSE_PAIR_MAX_IOU
            and max_cov < _SPARSE_PAIR_MAX_COV
            and centroid_dist_norm is not None
            and centroid_dist_norm >= _SPARSE_PAIR_MIN_CENTROID_NORM
        )
        checks = {
            "sufficient_shared_joints": False,
            "disjoint_fallback_low_iou": iou < _SPARSE_PAIR_MAX_IOU,
            "disjoint_fallback_low_cov": max_cov < _SPARSE_PAIR_MAX_COV,
            "disjoint_fallback_centroid": centroid_dist_norm is not None and centroid_dist_norm >= _SPARSE_PAIR_MIN_CENTROID_NORM,
        }
        pair_distinct = spatially_disjoint
        reason = "disjoint_sparse_people" if pair_distinct else "insufficient_shared_body17_evidence_for_overlapping_pair"

    return {
        "matched_detection_indices": sorted([idx_a, idx_b]),
        "box_iou": round(iou, 6),
        "max_box_coverage": round(max_cov, 6),
        "visible_body17_counts": [n_a, n_b],
        "shared_visible_body17": n_shared,
        "median_joint_dist_norm": None if median_dist_norm is None else round(median_dist_norm, 6),
        "separated_joints": separated_joints,
        "separated_joint_fraction": round(separated_fraction, 6),
        "close_joint_fraction": round(close_fraction, 6),
        "centroid_dist_norm": None if centroid_dist_norm is None else round(centroid_dist_norm, 6),
        "checks": checks,
        "reason": reason,
        "pair_distinct": pair_distinct,
    }


def _review_candidate_count(
    *,
    cid: str,
    candidate_index: int,
    image_sha256: str,
    sdpose_score: int,
    judge_wrong: bool,
    other_failures: list[str],
    targets,
    detection: Mapping,
    hw: tuple[int, int],
    policy: str = DUPLICATE_BOX_REVIEW_POLICY,
) -> dict:
    from .study_pose import _match_people, _read_people

    if not isinstance(detection, Mapping) or "people" not in detection or not isinstance(detection["people"], list):
        raise ValueError(f"Malformed SDPose detection for candidate {candidate_index} ({cid})")
    poses = _read_people(detection["people"], hw)
    diagonal = float(math.hypot(*hw))
    assignment, pose_oks = _match_people(targets, poses, diagonal)
    matched_indices = [None if idx is None else int(idx) for idx in assignment]
    matched_set = {idx for idx in matched_indices if idx is not None}
    expected_count = len(targets)
    both_matched = len(matched_indices) == expected_count and len(matched_set) == expected_count
    matched_visible_joints = [
        int(poses[idx].valid.sum()) if idx is not None else 0 for idx in matched_indices
    ]
    matched_targets_reliable = (
        both_matched
        and all(cnt >= _MIN_TARGET_VISIBLE_JOINTS for cnt in matched_visible_joints)
        and all(oks is not None and oks >= _MIN_TARGET_POSE_OKS for oks in pose_oks)
    )
    target_match_info = {
        "expected_count": expected_count,
        "matched_detection_indices": matched_indices,
        "matched_pose_oks": [None if oks is None else round(float(oks), 6) for oks in pose_oks],
        "matched_visible_body17": matched_visible_joints,
        "both_matched": both_matched,
        "targets_reliable": matched_targets_reliable,
    }

    raw_count = len(poses)
    judge_ok = not judge_wrong
    matched_pair_separation = None
    if policy == DUPLICATE_BOX_REVIEW_V2_POLICY and both_matched and len(matched_indices) == 2:
        matched_pair_separation = _check_matched_pair_distinct(
            poses[matched_indices[0]],
            poses[matched_indices[1]],
            idx_a=matched_indices[0],
            idx_b=matched_indices[1],
        )
    extra_reviews = []
    if raw_count > expected_count and matched_set:
        for ex_idx in range(raw_count):
            if ex_idx in matched_set:
                continue
            per_match = [
                _compare_extra_to_matched(poses[ex_idx], poses[m_idx], matched_idx=m_idx, hw=hw)
                for m_idx in sorted(matched_set)
            ]
            best = max(
                per_match,
                key=lambda item: (
                    item["is_duplicate"],
                    item["close_joint_fraction"],
                    item["max_box_coverage"],
                    item["box_iou"],
                ),
            )
            extra_reviews.append({"extra_detection_index": ex_idx, **best})

    if sdpose_score == 1 and judge_ok:
        dispute_reason = "none"
        disposition = "pass"
        decision_detail = "both_agree_count_correct"
    elif sdpose_score == 0 and judge_wrong:
        dispute_reason = "confirmed_count_error"
        disposition = "confirmed_error"
        decision_detail = "both_confirm_count_error"
    elif sdpose_score == 1 and judge_wrong:
        dispute_reason = "judge_only_count_error"
        disposition = "pending_review"
        decision_detail = "judge_flagged_count_error_without_detector_overcount"
    else:
        # sdpose_score == 0 and judge_ok
        if raw_count < expected_count:
            dispute_reason = "detector_undercount_only"
            disposition = "pending_review"
            decision_detail = "suspected_missing_person_undercount"
        elif raw_count == expected_count:
            dispute_reason = "detector_flag_count_match"
            disposition = "pending_review"
            decision_detail = "detector_flagged_without_extra_box"
        else:
            dispute_reason = "detector_overcount_only"
            pair_ok = (
                True
                if policy == DUPLICATE_BOX_REVIEW_POLICY
                else bool(matched_pair_separation is not None and matched_pair_separation["pair_distinct"])
            )
            if matched_targets_reliable and pair_ok and extra_reviews and all(r["is_duplicate"] for r in extra_reviews):
                disposition = "duplicate_box_cleared"
                decision_detail = (
                    "distinct_matched_pair_and_all_extra_boxes_verified_duplicate"
                    if policy == DUPLICATE_BOX_REVIEW_V2_POLICY
                    else "all_extra_boxes_verified_duplicate_via_box_and_body17"
                )
            else:
                disposition = "pending_review"
                if not matched_targets_reliable:
                    decision_detail = "target_people_not_reliably_matched"
                elif not pair_ok:
                    decision_detail = "matched_pair_not_distinct_same_skeleton_or_insufficient_evidence"
                else:
                    decision_detail = "extra_box_failed_body17_duplicate_verification"

    review_ev = {
        "policy_version": policy,
        "decision_detail": decision_detail,
        "extra_boxes": extra_reviews,
    }
    if policy == DUPLICATE_BOX_REVIEW_V2_POLICY:
        review_ev["matched_pair_separation"] = matched_pair_separation

    return {
        "candidate_id": cid,
        "candidate_index": candidate_index,
        "image_sha256": image_sha256,
        "raw_person_count": raw_count,
        "sdpose_person_count_score": int(sdpose_score),
        "judge_person_count_correct": judge_ok,
        "target_people_matched": target_match_info,
        "other_failure_reasons": list(other_failures),
        "dispute_reason": dispute_reason,
        "review_evidence": review_ev,
        "disposition": disposition,
    }


def count_guard(
    evidence,
    rewards,
    floor,
    *,
    policy: str = "legacy",
    target_people: Sequence[Mapping] | None = None,
    detections: Sequence[Mapping] | None = None,
    hw: tuple[int, int] | None = None,
    image_shas: Sequence[str] | None = None,
):
    """Use absolute SDPose and judge decisions even if GDPO guarded a constant count.

    Under `policy="legacy"`, preserves the historical behavior unchanged.
    Under `policy="duplicate_box_review_v1"`, keeps the raw SDPose person_count score intact
    and independently reviews detector-only overcount disputes using target matching + box
    overlap clues + Body17 visible-joint consistency bound to each candidate's image SHA256.
    Under `policy="duplicate_box_review_v2"`, additionally requires Body17 distinctness between
    the two matched detections before clearing an overcount dispute so same-skeleton duplicate
    boxes cannot masquerade as two distinct people, and binds unresolved `pending_review`
    candidates for post-normalization positive global advantage truncation in joint NFT arms.
    """
    if policy not in COUNT_DISPUTE_POLICIES:
        raise ValueError(f"Unknown count_dispute_policy: {policy!r}")
    ids = evidence["ordered_ids"]
    if policy == "legacy":
        failures = {cid: list(reasons) for cid, reasons in evidence["failures"].items()}
        confirmed, disputed, detector_errors, judge_errors = [], [], [], []
        for cid, row in zip(ids, rewards, strict=True):
            score = row.get("person_count")
            if type(score) not in (float, int) or score not in (0, 1):
                raise ValueError("Dual count guard requires a binary SDPose reward for each candidate")
            wrong = "wrong_person_count" in failures.get(cid, ())
            if wrong:
                judge_errors.append(cid)
            if score == 0:
                detector_errors.append(cid)
                failures.setdefault(cid, []).append("sdpose_wrong_person_count")
            if wrong and score == 0:
                confirmed.append(cid)
            elif wrong != (score == 0):
                disputed.append(cid)
        return dict(ordered_ids=ids, failures=failures, count_guard=dict(
            sdpose_errors=detector_errors, judge_errors=judge_errors, confirmed=confirmed,
            disputed=disputed, floor=floor, all_wrong=len(confirmed) == len(ids)))

    # policy in ("duplicate_box_review_v1", "duplicate_box_review_v2"): fail closed on missing inputs or invalid SHAs.
    from .study_pose import _target_poses

    if target_people is None or detections is None or hw is None or image_shas is None:
        raise ValueError(f"{policy} requires target_people, detections, hw, and image_shas")
    if len(detections) != len(ids) or len(image_shas) != len(ids) or len(rewards) != len(ids):
        raise ValueError("Aligned detections, rewards, and image_shas are required for count dispute review")
    targets = _target_poses(list(target_people), tuple(hw))
    if len(targets) != 2:
        raise ValueError(f"Dual count dispute review requires 2 target people, got {len(targets)}")
    validated_shas = [_validate_sha256(sha, f"candidate[{i}].image_sha256") for i, sha in enumerate(image_shas)]

    failures: dict[str, list[str]] = {}
    confirmed, disputed, detector_errors, judge_errors = [], [], [], []
    cleared_duplicate_boxes, pending_review, retained_count_errors = [], [], []
    candidates_record: dict[str, dict] = {}

    for idx, (cid, row, det, sha) in enumerate(zip(ids, rewards, detections, validated_shas, strict=True)):
        score = row.get("person_count")
        if type(score) not in (float, int) or score not in (0, 1):
            raise ValueError("Dual count guard requires a binary SDPose reward for each candidate")
        orig_reasons = list(evidence["failures"].get(cid, ()))
        judge_wrong = "wrong_person_count" in orig_reasons
        other_failures = [r for r in orig_reasons if r != "wrong_person_count"]
        if judge_wrong:
            judge_errors.append(cid)
        if score == 0:
            detector_errors.append(cid)
        if judge_wrong and score == 0:
            confirmed.append(cid)
        elif judge_wrong != (score == 0):
            disputed.append(cid)

        rec = _review_candidate_count(
            cid=cid,
            candidate_index=idx,
            image_sha256=sha,
            sdpose_score=int(score),
            judge_wrong=judge_wrong,
            other_failures=other_failures,
            targets=targets,
            detection=det,
            hw=tuple(hw),
            policy=policy,
        )
        candidates_record[cid] = rec
        cand_failures = list(other_failures)
        disp = rec["disposition"]
        if disp == "confirmed_error":
            cand_failures.extend(["wrong_person_count", "sdpose_wrong_person_count"])
            retained_count_errors.append(cid)
        elif disp == "duplicate_box_cleared":
            # Only lift the false sdpose_wrong_person_count truncation; independent failures stay intact.
            cleared_duplicate_boxes.append(cid)
        elif disp == "pending_review":
            pending_review.append(cid)
            retained_count_errors.append(cid)
            if judge_wrong:
                cand_failures.append("wrong_person_count")
            if score == 0:
                cand_failures.append("sdpose_wrong_person_count")
        if cand_failures:
            failures[cid] = cand_failures

    return dict(
        ordered_ids=list(ids),
        failures=failures,
        count_guard=dict(
            policy=policy,
            sdpose_errors=detector_errors,
            judge_errors=judge_errors,
            confirmed=confirmed,
            disputed=disputed,
            cleared_duplicate_boxes=cleared_duplicate_boxes,
            pending_review=pending_review,
            retained_count_errors=retained_count_errors,
            floor=floor,
            all_wrong=len(confirmed) == len(ids),
            candidates=candidates_record,
        ),
    )


def gate_batch(batch, evidence):
    """Keep raw credit artifacts intact. Never recenter after removing positive terms."""
    ids, failed = evidence["ordered_ids"], evidence["failures"]
    regional, whole = batch.advantages, batch.global_advantage
    if regional.shape[0] != len(ids) or whole.shape != (len(ids),):
        raise ValueError("Unaligned anatomy gate inputs")
    bad = torch.tensor([cid in failed for cid in ids], device=regional.device)
    batch.advantages = torch.where(bad[:, None], regional.clamp_max(0), regional)
    batch.global_advantage = torch.where(bad, whole.clamp_max(0), whole)
    if evidence.get("endpoint_misses"):
        miss = torch.tensor([cid in evidence["endpoint_misses"] for cid in ids], device=whole.device)
        batch.global_advantage = torch.where(miss, batch.global_advantage.clamp_max(0), batch.global_advantage)
    skip = bool(bad.all())
    guard = evidence.get("count_guard")
    if guard and not skip:
        # Preserve stronger penalties. Do not manufacture a ranking among all-wrong candidates.
        confirmed = torch.tensor([cid in guard["confirmed"] for cid in ids], device=whole.device)
        batch.global_advantage = torch.where(
            confirmed, whole.clamp_max(-guard["floor"]), batch.global_advantage)
    return dict(**evidence, skip=skip, global_before=whole.tolist(),
                global_after=batch.global_advantage.tolist(), regional_after=batch.advantages.tolist())


def hard_record(directory, *, policy, step, skipped, index, tokens, size, signature, count_floor=None):
    """Bind a completed skip to its validated response, policy and original group order."""
    hashes = {}

    def read(name):
        raw = (directory / name).read_bytes()
        hashes[name] = sha256_bytes(raw)
        return json.loads(raw)

    credit = read("credit.json")
    reward = read("judge_results/reward.json")
    metrics = read("judge_results/metrics.json")
    response = read("judge_results/response_validated.json")
    if (any(d["group_id"] != directory.name or d["policy_version"] != policy
            for d in (credit, reward, metrics)) or credit["config_signature"] != signature
            or metrics["status"] != "ok" or type(tokens) is not int or tokens < 0):
        raise ValueError("Unverified difficult-group evidence")
    evidence = diagnosis(response, reward["ordered_anonymous_ids"], size)
    if count_floor is not None and read("judge_workspace/manifest.json")["person_count"] == 2:
        evidence = count_guard(evidence, reward["global_rewards"], count_floor)
    if len(evidence["failures"]) != size:
        raise ValueError("Expected a fully severe group")
    used = metrics["total_usage"].get("total_tokens", 0)
    if type(used) is not int or not 0 <= used <= tokens:
        raise ValueError("Inconsistent difficult-group token accounting")
    return dict(reason=HARD_REASON, group_id=directory.name, policy=policy, step=step,
                skipped_before=skipped, batch_index=index, config_signature=signature,
                tokens_before=tokens-used, tokens_after=tokens, usage=metrics["total_usage"],
                evidence_sha256=hashes, **evidence)
