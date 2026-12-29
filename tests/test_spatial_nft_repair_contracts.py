"""Offline TDD tests for Spatial DiffusionNFT count dispute review, independent reservation, and save/restore."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from src.data.canvas_contract import native_pad
from src.pose_control.qwen21_semantic_rl.anatomy_gate import count_guard, diagnosis
from src.pose_control.qwen21_semantic_rl.config import RegionConfigSpec, load_config, sha256_json
from src.pose_control.qwen21_semantic_rl.edit_nft import EditRecipe, _candidate_loss
from src.pose_control.qwen21_semantic_rl.face_hand_credit import allocate, compile_credit
from src.pose_control.qwen21_semantic_rl.judge.group_reward.manifest import FACE_HAND_PROTOCOL
from src.pose_control.qwen21_semantic_rl.judge.group_reward.rank_compiler import compile_group_rankings
from src.pose_control.qwen21_semantic_rl.judge.group_reward.score_compiler import compile_expected_scores
from src.pose_control.qwen21_semantic_rl.judge.group_reward.cli_runner import GroupEvaluationResult
from src.pose_control.qwen21_semantic_rl.nft_calibration import build_velocity_calibration, load_and_verify_calibration
from src.pose_control.qwen21_semantic_rl.nft_regions import RegionScores, prepare_regions
from src.pose_control.qwen21_semantic_rl.nft_scoring import (
    GeminiNFTGroupScorer,
    TaskScoringContext,
    derive_nft_scores,
    extract_severe_candidates,
    restore_scored_group,
    scorer_signature,
    seal_scored_group,
)
from src.pose_control.qwen21_semantic_rl.regions import build_spatial_credit
from src.pose_control.qwen21_semantic_rl.sampler import Rollout
from src.pose_control.qwen21_semantic_rl.study_pose import _target_poses, build_anchors, match_candidate


def _make_person(
    cx: float,
    cy: float,
    *,
    w: float = 120.0,
    h: float = 360.0,
    box_override: list[float] | None = None,
    joint_shift: tuple[float, float] = (0.0, 0.0),
    visible_body_slots: tuple[int, ...] | None = None,
    hand_shift: tuple[float, float] = (0.0, 0.0),
) -> dict:
    """Synthesize a valid geometry-134 SDPose person dictionary."""
    pts = np.zeros((134, 2), dtype=float)
    sc = np.zeros(134, dtype=float)
    dx, dy = joint_shift
    # Geometry-134 body slots 0..17:
    # 0 nose, 1 neck, 2 R_shoulder, 3 R_elbow, 4 R_wrist, 5 L_shoulder, 6 L_elbow, 7 L_wrist,
    # 8 R_hip, 9 R_knee, 10 R_ankle, 11 L_hip, 12 L_knee, 13 L_ankle,
    # 14 R_eye, 15 R_ear, 16 L_eye, 17 L_ear
    body_coords = {
        0: (cx + dx, cy - 0.38 * h + dy),
        1: (cx + dx, cy - 0.28 * h + dy),
        2: (cx - 0.28 * w + dx, cy - 0.26 * h + dy),
        3: (cx - 0.36 * w + dx, cy - 0.08 * h + dy),
        4: (cx - 0.32 * w + dx + hand_shift[0], cy + 0.06 * h + dy + hand_shift[1]),
        5: (cx + 0.28 * w + dx, cy - 0.26 * h + dy),
        6: (cx + 0.36 * w + dx, cy - 0.08 * h + dy),
        7: (cx + 0.32 * w + dx + hand_shift[0], cy + 0.06 * h + dy + hand_shift[1]),
        8: (cx - 0.18 * w + dx, cy + 0.04 * h + dy),
        9: (cx - 0.20 * w + dx, cy + 0.24 * h + dy),
        10: (cx - 0.20 * w + dx, cy + 0.44 * h + dy),
        11: (cx + 0.18 * w + dx, cy + 0.04 * h + dy),
        12: (cx + 0.20 * w + dx, cy + 0.24 * h + dy),
        13: (cx + 0.20 * w + dx, cy + 0.44 * h + dy),
        14: (cx - 0.08 * w + dx, cy - 0.40 * h + dy),
        15: (cx - 0.16 * w + dx, cy - 0.39 * h + dy),
        16: (cx + 0.08 * w + dx, cy - 0.40 * h + dy),
        17: (cx + 0.16 * w + dx, cy - 0.39 * h + dy),
    }
    allowed = set(body_coords) if visible_body_slots is None else set(visible_body_slots)
    for k, (x, y) in body_coords.items():
        if k in allowed:
            pts[k] = [x, y]
            sc[k] = 0.92
    # Face landmarks 24..91 (place 12 points around head)
    for idx in range(24, 36):
        ang = (idx - 24) * (2.0 * np.pi / 12.0)
        pts[idx] = [cx + dx + 0.18 * w * np.cos(ang), cy - 0.38 * h + dy + 0.07 * h * np.sin(ang)]
        sc[idx] = 0.90
    # Left hand 92..112 around L_wrist (slot 7)
    lx, ly = body_coords[7]
    for i in range(21):
        pts[92 + i] = [lx + (i % 5) * 7.0, ly + (i // 5) * 7.0]
        sc[92 + i] = 0.90
    # Right hand 113..133 around R_wrist (slot 4)
    rx, ry = body_coords[4]
    for i in range(21):
        pts[113 + i] = [rx - (i % 5) * 7.0, ry + (i // 5) * 7.0]
        sc[113 + i] = 0.90
    box = box_override if box_override is not None else [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h]
    return {"points": pts.tolist(), "scores": sc.tolist(), "box_xyxy": [float(v) for v in box]}


def _sha_tag(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _diag_row(cid: str, *, severe_anatomy: bool = False, count_ok: bool = True, severe_body: bool = False) -> dict:
    regs = []
    if severe_body:
        regs.append({"region_id": "p1:body", "body_part": "body", "evaluable": True, "severity": "severe"})
    return {
        "candidate_id": cid,
        "anatomy_diagnosis": {"severe_anatomy_defect": severe_anatomy},
        "preservation": {"person_count_correct": count_ok},
        "regions": regs,
    }


def _face_hand_cfg() -> "SemanticRLConfig":
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/semantic_feedback_rl_face_hand.yaml")
    return cfg


# ---------------------------------------------------------------------------
# Task 02: Person count dispute review
# ---------------------------------------------------------------------------


def test_count_dispute_legacy_truncates_while_v1_clears_verified_duplicate_box():
    hw = (512, 512)
    p1 = _make_person(160.0, 260.0, w=120.0, h=360.0)
    p2 = _make_person(350.0, 260.0, w=120.0, h=360.0)
    # Duplicate box over p2: wider box covering p2 > 95%, Body17 almost identical
    p2_dup = _make_person(
        350.0, 260.0, w=120.0, h=360.0,
        box_override=[260.0, 75.0, 445.0, 445.0],
        joint_shift=(1.5, -1.0),
    )
    target_people = [p1, p2]
    ordered_ids = ["C01", "C02", "C03", "C04"]
    response = {"candidates": [_diag_row(cid) for cid in ordered_ids]}
    detections = [
        {"people": [p2_dup, p1, p2]},  # C01: duplicate box on p2
        {"people": [p1, p2]},          # C02: clean 2 people
        {"people": [p1, p2]},          # C03: clean 2 people
        {"people": [p1, p2]},          # C04: clean 2 people
    ]
    rewards = [
        {"person_count": 0.0},
        {"person_count": 1.0},
        {"person_count": 1.0},
        {"person_count": 1.0},
    ]
    shas = [_sha_tag(f"img-{i}") for i in range(4)]

    ev_legacy = count_guard(diagnosis(response, ordered_ids, 4), deepcopy(rewards), 0.0)
    assert "C01" in ev_legacy["failures"]
    assert "sdpose_wrong_person_count" in ev_legacy["failures"]["C01"]

    rewards_copy = deepcopy(rewards)
    ev_new = count_guard(
        diagnosis(response, ordered_ids, 4),
        rewards_copy,
        0.0,
        policy="duplicate_box_review_v1",
        target_people=target_people,
        detections=detections,
        hw=hw,
        image_shas=shas,
    )
    # Original SDPose binary person_count score is strictly preserved.
    assert rewards_copy[0]["person_count"] == 0.0
    assert "C01" not in ev_new["failures"]
    cg = ev_new["count_guard"]
    assert cg["policy"] == "duplicate_box_review_v1"
    assert cg["cleared_duplicate_boxes"] == ["C01"]
    assert cg["pending_review"] == []
    assert cg["confirmed"] == []
    assert cg["sdpose_errors"] == ["C01"]
    rec = cg["candidates"]["C01"]
    assert rec["image_sha256"] == shas[0]
    assert rec["raw_person_count"] == 3
    assert rec["sdpose_person_count_score"] == 0
    assert rec["judge_person_count_correct"] is True
    assert rec["target_people_matched"]["both_matched"] is True
    assert rec["dispute_reason"] == "detector_overcount_only"
    assert rec["disposition"] == "duplicate_box_cleared"
    assert len(rec["review_evidence"]["extra_boxes"]) == 1
    assert rec["review_evidence"]["extra_boxes"][0]["is_duplicate"] is True


def test_count_dispute_rejects_real_third_person_and_high_coverage_without_body17_support():
    hw = (512, 512)
    p1 = _make_person(150.0, 260.0, w=110.0, h=340.0)
    p2 = _make_person(350.0, 260.0, w=110.0, h=340.0)
    # Case A: Real third person standing separately
    p3_separate = _make_person(465.0, 270.0, w=80.0, h=280.0)
    # Case B: Real third person heavily overlapped (>95% box coverage inside p2), but Body17 joints shifted!
    p3_same_box_diff_pose = _make_person(
        350.0, 260.0, w=100.0, h=320.0,
        box_override=[296.0, 92.0, 404.0, 428.0],
        joint_shift=(32.0, -45.0),
    )
    # Case C: High box coverage (>95%), but only 2 visible Body17 joints -> insufficient evidence!
    p3_sparse_kpts = _make_person(
        350.0, 260.0, w=105.0, h=330.0,
        box_override=[296.0, 92.0, 404.0, 428.0],
        visible_body_slots=(0, 1),
    )
    ordered_ids = ["C01", "C02", "C03", "C04"]
    response = {"candidates": [_diag_row(cid) for cid in ordered_ids]}
    detections = [
        {"people": [p1, p2, p3_separate]},
        {"people": [p1, p2, p3_same_box_diff_pose]},
        {"people": [p1, p2, p3_sparse_kpts]},
        {"people": [p1, p2]},
    ]
    rewards = [
        {"person_count": 0.0},
        {"person_count": 0.0},
        {"person_count": 0.0},
        {"person_count": 1.0},
    ]
    shas = [_sha_tag(f"neg-{i}") for i in range(4)]
    ev = count_guard(
        diagnosis(response, ordered_ids, 4),
        rewards,
        0.0,
        policy="duplicate_box_review_v1",
        target_people=[p1, p2],
        detections=detections,
        hw=hw,
        image_shas=shas,
    )
    cg = ev["count_guard"]
    assert cg["cleared_duplicate_boxes"] == []
    assert cg["pending_review"] == ["C01", "C02", "C03"]
    for cid in ("C01", "C02", "C03"):
        assert cid in ev["failures"]
        assert cg["candidates"][cid]["disposition"] == "pending_review"
    # E-arm severe candidate extraction MUST still protect unresolved candidates!
    severe_map = extract_severe_candidates(ev, ordered_ids, (10, 11, 12, 13), require_review=True)
    assert set(severe_map.keys()) == {10, 11, 12}


def test_count_dispute_overlap_undercount_judge_only_and_severe_anatomy_independence():
    hw = (512, 512)
    p1 = _make_person(220.0, 260.0, w=120.0, h=340.0)
    p2 = _make_person(275.0, 260.0, w=120.0, h=340.0)  # closely overlapping pair
    p2_dup = _make_person(
        275.0, 260.0, w=120.0, h=340.0,
        box_override=[210.0, 88.0, 340.0, 432.0],
        joint_shift=(1.0, 1.0),
    )
    ordered_ids = ["C01", "C02", "C03", "C04", "C05"]
    response = {
        "candidates": [
            _diag_row("C01"),                                    # overlapping pair, 2 detected -> pass
            _diag_row("C02"),                                    # undercount (1 detected), judge says ok -> pending
            _diag_row("C03", count_ok=False),                    # judge-only wrong count (2 detected) -> pending
            _diag_row("C04", severe_anatomy=True),               # dup box + severe anatomy -> severe kept!
            _diag_row("C05", count_ok=False),                    # both say wrong count -> confirmed_error
        ]
    }
    detections = [
        {"people": [p1, p2]},
        {"people": [p1]},
        {"people": [p1, p2]},
        {"people": [p1, p2, p2_dup]},
        {"people": [p1, p2, p2_dup]},
    ]
    rewards = [
        {"person_count": 1.0},
        {"person_count": 0.0},
        {"person_count": 1.0},
        {"person_count": 0.0},
        {"person_count": 0.0},
    ]
    shas = [_sha_tag(f"case-{i}") for i in range(5)]
    ev = count_guard(
        diagnosis(response, ordered_ids, 5),
        rewards,
        0.05,
        policy="duplicate_box_review_v1",
        target_people=[p1, p2],
        detections=detections,
        hw=hw,
        image_shas=shas,
    )
    cg = ev["count_guard"]
    assert "C01" not in ev["failures"] and cg["candidates"]["C01"]["disposition"] == "pass"
    assert "C02" in ev["failures"] and cg["candidates"]["C02"]["disposition"] == "pending_review"
    assert cg["candidates"]["C02"]["dispute_reason"] == "detector_undercount_only"
    assert "C03" in ev["failures"] and cg["candidates"]["C03"]["disposition"] == "pending_review"
    assert cg["candidates"]["C03"]["dispute_reason"] == "judge_only_count_error"
    # C04 had its duplicate-box false count cleared, but independent severe_anatomy MUST remain!
    assert "C04" in ev["failures"]
    assert ev["failures"]["C04"] == ["severe_anatomy"]
    assert cg["candidates"]["C04"]["disposition"] == "duplicate_box_cleared"
    assert cg["candidates"]["C04"]["other_failure_reasons"] == ["severe_anatomy"]
    # C05 both confirmed count error -> stays confirmed
    assert "C05" in ev["failures"] and "C05" in cg["confirmed"]
    assert cg["candidates"]["C05"]["disposition"] == "confirmed_error"


def test_count_dispute_anonymous_shuffle_invariant_and_missing_sha_rejected():
    hw = (512, 512)
    p1 = _make_person(160.0, 260.0, w=120.0, h=360.0)
    p2 = _make_person(350.0, 260.0, w=120.0, h=360.0)
    p2_dup = _make_person(350.0, 260.0, w=120.0, h=360.0, box_override=[260.0, 75.0, 445.0, 445.0], joint_shift=(1.0, 0.0))
    detections = [{"people": [p1, p2, p2_dup]}, {"people": [p1, p2]}]
    rewards = [{"person_count": 0.0}, {"person_count": 1.0}]
    shas = [_sha_tag("a"), _sha_tag("b")]

    ids_a = ["C01", "C02"]
    resp_a = {"candidates": [_diag_row("C01"), _diag_row("C02")]}
    ev_a = count_guard(
        diagnosis(resp_a, ids_a, 2), rewards, 0.0,
        policy="duplicate_box_review_v1", target_people=[p1, p2],
        detections=detections, hw=hw, image_shas=shas,
    )

    # Shuffle anonymous IDs and reverse candidate rows in response
    ids_b = ["C02", "C01"]
    resp_b = {"candidates": [_diag_row("C01"), _diag_row("C02")]}
    ev_b = count_guard(
        diagnosis(resp_b, ids_b, 2), rewards, 0.0,
        policy="duplicate_box_review_v1", target_people=[p1, p2],
        detections=detections, hw=hw, image_shas=shas,
    )
    assert ev_a["count_guard"]["candidates"]["C01"]["disposition"] == "duplicate_box_cleared"
    assert ev_b["count_guard"]["candidates"]["C02"]["disposition"] == "duplicate_box_cleared"
    assert ev_a["count_guard"]["candidates"]["C01"]["image_sha256"] == ev_b["count_guard"]["candidates"]["C02"]["image_sha256"]

    # Missing/invalid SHA must fail closed (never allow task-ID bypass)
    with pytest.raises(ValueError, match="SHA"):
        count_guard(
            diagnosis(resp_a, ids_a, 2), rewards, 0.0,
            policy="duplicate_box_review_v1", target_people=[p1, p2],
            detections=detections, hw=hw, image_shas=["not-a-sha", shas[1]],
        )


def test_repair_policies_config_signature_and_protocol_scope():
    base_cfg = _face_hand_cfg()
    legacy_sig = base_cfg.signature()
    assert "count_dispute_policy" not in base_cfg.to_dict()["region"]
    assert "reservation_policy" not in base_cfg.to_dict()["region"]

    cfg_count = deepcopy(base_cfg)
    cfg_count.region.count_dispute_policy = "duplicate_box_review_v1"
    cfg_count.validate()
    assert cfg_count.signature() != legacy_sig
    assert cfg_count.to_dict()["region"]["count_dispute_policy"] == "duplicate_box_review_v1"
    assert "reservation_policy" not in cfg_count.to_dict()["region"]

    cfg_res = deepcopy(base_cfg)
    cfg_res.region.reservation_policy = "pre_eligibility_union_v1"
    cfg_res.validate()
    assert cfg_res.signature() not in (legacy_sig, cfg_count.signature())

    cfg_both = deepcopy(base_cfg)
    cfg_both.region.count_dispute_policy = "duplicate_box_review_v1"
    cfg_both.region.reservation_policy = "pre_eligibility_union_v1"
    cfg_both.validate()
    assert cfg_both.signature() not in (legacy_sig, cfg_count.signature(), cfg_res.signature())

    # Forbidden under GRPO (Arm A) or legacy non-face-hand protocol
    cfg_grpo = deepcopy(cfg_both)
    cfg_grpo.face_hand.arm = "A"
    cfg_grpo.face_hand.algorithm = "spatial_grpo"
    with pytest.raises(ValueError):
        cfg_grpo.validate()

    grpo_group_cfg = load_config(Path(__file__).resolve().parents[1] / "configs/semantic_feedback_rl_group_reward.yaml")
    grpo_group_cfg.region.reservation_policy = "pre_eligibility_union_v1"
    with pytest.raises(ValueError):
        grpo_group_cfg.validate()


# ---------------------------------------------------------------------------
# Task 03: Independent pre-eligibility reservation vs learnable region masks
# ---------------------------------------------------------------------------


def test_reservation_blocks_global_gradient_on_bbox_outside_prior_and_keeps_local_unchanged():
    hw = (512, 512)
    p1 = _make_person(150.0, 260.0, w=110.0, h=340.0)
    p2 = _make_person(350.0, 260.0, w=110.0, h=340.0)
    cfg_legacy = RegionConfigSpec(credit_protocol="separated", visibility_policy="review", dilate=0.15, soft_sigma_px=8.0)
    cfg_fixed = RegionConfigSpec(
        credit_protocol="separated", visibility_policy="review", dilate=0.15, soft_sigma_px=8.0,
        reservation_policy="pre_eligibility_union_v1",
    )
    anchors = build_anchors([p1, p2], hw=hw, cfg=cfg_legacy)
    refs = match_candidate([p1, p2], [p1, p2], anchors, hw=hw, cfg=cfg_legacy)
    assert refs["p2:right_hand"]["detectable"] and refs["p2:right_hand"]["bbox_1000"] is not None

    # Build a critique where p2:right_hand has a bad judge bbox -> bbox_outside_prior, while p1:face is valid
    crit_rows = []
    for spec in anchors:
        if spec.body_part == "background":
            continue
        box = refs[spec.region_id]["bbox_1000"]
        if spec.region_id == "p2:right_hand":
            # Far away from p2:right_hand SDPose prior -> triggers bbox_outside_prior
            box = (10, 10, 50, 50)
        crit_rows.append({
            "region_id": spec.region_id,
            "person_id": spec.person_id,
            "body_part": spec.body_part,
            "visibility": "visible",
            "evaluable": True,
            "score": 3,
            "score_value": 3.0,
            "confidence": 0.9,
            "bbox": list(box) if box is not None else None,
            "error_type": "none",
            "severity": "none",
        })
    critique = {"regions": crit_rows}

    c_old = build_spatial_credit(anchors, refs, critique, hw=hw, cfg=cfg_legacy)
    c_new = build_spatial_credit(anchors, refs, critique, hw=hw, cfg=cfg_fixed)
    assert c_old.reasons["p2:right_hand"] == "bbox_outside_prior"
    assert c_new.reasons["p2:right_hand"] == "bbox_outside_prior"
    # Local learnable scores and masks MUST stay byte-identical!
    torch.testing.assert_close(c_old.masks, c_new.masks)
    assert torch.equal(c_old.scores.isnan(), c_new.scores.isnan())
    assert c_new.reserved_masks is not None
    assert c_new.reservation_states["p2:right_hand"] == "reserved_bbox_outside_prior"

    rh_idx = c_new.region_ids.index("p2:right_hand")
    face_idx = c_new.region_ids.index("p1:face")
    assert not c_old.masks[rh_idx].any()
    assert not c_new.masks[rh_idx].any()
    assert c_new.reserved_masks[rh_idx].any()

    # Probe gradients under Joint D recipe
    seeds = (101, 102)
    t_count = c_old.masks.shape[-1]
    valid = torch.ones(t_count)
    adv = torch.zeros(2, len(c_old.region_ids))
    adv[0, face_idx] = 0.8
    adv[1, face_idx] = -0.8
    masks_active = torch.stack([c_old.masks, c_old.masks])
    ungated = masks_active.clone()
    rs_old = RegionScores(seeds, c_old.region_ids, masks_active, adv, ungated_masks=ungated)
    rs_new = RegionScores(
        seeds, c_new.region_ids, masks_active, adv, ungated_masks=ungated,
        reserved_masks=torch.stack([c_new.reserved_masks, c_new.reserved_masks]),
    )
    prep_old = prepare_regions(rs_old, seeds, valid, "D")
    prep_new = prepare_regions(rs_new, seeds, valid, "D")
    # Local masks, weights, and advantages MUST stay identical when enabling reservation alone.
    torch.testing.assert_close(prep_old.masks, prep_new.masks)
    torch.testing.assert_close(prep_old.weights, prep_new.weights)
    torch.testing.assert_close(prep_old.advantages, prep_new.advantages)

    # Compute gradients on candidate 0 with positive global advantage and non-zero residual
    box = refs["p2:right_hand"]["bbox_1000"]
    th, tw = hw[0] // 16, hw[1] // 16
    ys = (np.arange(th) + 0.5) * 16.0
    xs = (np.arange(tw) + 0.5) * 16.0
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    in_rh_box = torch.from_numpy(
        ((xx >= box[0] / 1000.0 * hw[1]) & (xx <= box[2] / 1000.0 * hw[1]) &
         (yy >= box[1] / 1000.0 * hw[0]) & (yy <= box[3] / 1000.0 * hw[0])).reshape(-1)
    )
    assert int(in_rh_box.sum()) > 0

    recipe_d = EditRecipe.pilot("joint", updates=1, prompts=1, candidates=2, reference_weight=1e-4)

    def _probe_grad(prep):
        v = torch.full((1, t_count, 4), 0.25, requires_grad=True)
        old_v = torch.zeros_like(v)
        ref_v = torch.zeros_like(v)
        noisy = torch.full_like(v, 0.8)
        clean = torch.zeros_like(v)
        local = (prep.masks[:1], prep.advantages[:1], prep.weights[:1], prep.reserved[:1])
        loss, terms = _candidate_loss(
            v, old_v, ref_v, noisy, clean, 0.5, torch.tensor([1.0]), valid.unsqueeze(0),
            recipe_d, local, return_terms=True,
        )
        g_global = torch.autograd.grad(terms["global"], v, retain_graph=True)[0][0].abs().sum(-1)
        g_local = torch.autograd.grad(terms["slots"].sum(), v)[0][0].abs().sum(-1)
        return g_global, g_local

    g_glob_old, g_loc_old = _probe_grad(prep_old)
    g_glob_new, g_loc_new = _probe_grad(prep_new)
    # Old leaked global gradient into all tokens inside p2:right_hand SDPose box
    assert int((g_glob_old[in_rh_box] > 0).sum()) == int(in_rh_box.sum())
    # Fixed drops global gradient inside p2:right_hand box to 0 while local remains 0
    assert int((g_glob_new[in_rh_box] > 0).sum()) == 0
    assert int((g_loc_new[in_rh_box] > 0).sum()) == 0
    # Outside valid tokens still receive non-zero global gradient
    outside_new = (~prep_new.reserved[0]) & (valid > 0)
    assert outside_new.any() and (g_glob_new[outside_new] > 0).all()


def test_reservation_handles_occluded_low_conf_miss_oversized_all_reserved_and_zero_local_signal():
    hw = (512, 512)
    p1 = _make_person(150.0, 260.0, w=110.0, h=340.0)
    p2 = _make_person(350.0, 260.0, w=110.0, h=340.0)
    cfg = RegionConfigSpec(
        credit_protocol="separated", visibility_policy="review",
        reservation_policy="pre_eligibility_union_v1",
    )
    anchors = build_anchors([p1, p2], hw=hw, cfg=cfg)
    refs = match_candidate([p1, p2], [p1, p2], anchors, hw=hw, cfg=cfg)

    # Mutate refs to test:
    # - p1:left_hand occluded_normal WITH candidate box -> reserved_occluded_normal
    # - p1:right_hand occluded_normal WITHOUT candidate box -> unreserved_occluded_normal_no_candidate_box
    # - p2:left_hand low_confidence WITH candidate box -> reserved_low_confidence
    # - p2:right_hand detector_miss (no box, not missing_abnormal) -> unreserved_detector_miss
    # - p2:face oversized unreliable box (>= 75% of person body area) -> unreserved_unreliable_box
    refs_mod = deepcopy(refs)
    refs_mod["p1:right_hand"]["detectable"] = False
    refs_mod["p1:right_hand"]["bbox_1000"] = None
    refs_mod["p2:right_hand"]["detectable"] = False
    refs_mod["p2:right_hand"]["bbox_1000"] = None
    refs_mod["p2:face"]["bbox_1000"] = refs_mod["p2:body"]["bbox_1000"]

    rows = []
    for spec in anchors:
        if spec.body_part == "background":
            continue
        vis = "occluded_normal" if spec.region_id in ("p1:left_hand", "p1:right_hand") else "visible"
        conf = 0.2 if spec.region_id == "p2:left_hand" else 0.9
        rows.append({
            "region_id": spec.region_id, "person_id": spec.person_id, "body_part": spec.body_part,
            "visibility": vis, "evaluable": vis == "visible", "score": 3 if vis == "visible" else None,
            "score_value": 3.0 if vis == "visible" else None, "confidence": conf,
            "bbox": list(refs_mod[spec.region_id]["bbox_1000"]) if refs_mod[spec.region_id]["bbox_1000"] else None,
            "error_type": "none", "severity": "none",
        })
    credit = build_spatial_credit(anchors, refs_mod, {"regions": rows}, hw=hw, cfg=cfg)
    states = credit.reservation_states
    assert states["p1:left_hand"] == "reserved_occluded_normal"
    assert credit.reserved_masks[credit.region_ids.index("p1:left_hand")].any()
    assert states["p1:right_hand"] == "unreserved_occluded_normal_no_candidate_box"
    assert not credit.reserved_masks[credit.region_ids.index("p1:right_hand")].any()
    assert states["p2:left_hand"] == "reserved_low_confidence"
    assert credit.reserved_masks[credit.region_ids.index("p2:left_hand")].any()
    assert states["p2:right_hand"] == "unreserved_detector_miss"
    assert not credit.reserved_masks[credit.region_ids.index("p2:right_hand")].any()
    assert states["p2:face"] == "unreserved_unreliable_box"
    assert not credit.reserved_masks[credit.region_ids.index("p2:face")].any()

    # Outstretched hand reaching outside own 1.5x body box (e.g., shoulder wrap on partner) MUST still be reserved!
    refs_outstretched = deepcopy(refs)
    refs_outstretched["p2:body"]["bbox_1000"] = (500, 260, 810, 970)
    refs_outstretched["p2:right_hand"]["bbox_1000"] = (342, 485, 382, 521)
    rows_out = deepcopy(rows)
    for r in rows_out:
        if r["region_id"] == "p2:right_hand":
            r["bbox"] = [10, 10, 40, 40]  # triggers bbox_outside_prior
    credit_out = build_spatial_credit(anchors, refs_outstretched, {"regions": rows_out}, hw=hw, cfg=cfg)
    assert credit_out.reasons["p2:right_hand"] == "bbox_outside_prior"
    assert credit_out.reservation_states["p2:right_hand"] == "reserved_bbox_outside_prior"
    assert credit_out.reserved_masks[credit_out.region_ids.index("p2:right_hand")].any()

    # Edge cases in prepare_regions & _candidate_loss:
    # 1. All-canvas reserved candidate in Joint D must not crash and must emit zero global term.
    seeds = (1, 2)
    rids = ("p1:face", "p1:right_hand")
    valid = torch.tensor([0.5, 1.0, 1.0, 0.25])  # boundary fractional valid coverage
    masks = torch.tensor([[[1., 0., 0., 0.], [0., 1., 0., 0.]]]).repeat(2, 1, 1)
    adv = torch.tensor([[0.8, -0.8], [-0.8, 0.8]])
    res_full = torch.ones(2, 2, 4)
    prep_full = prepare_regions(RegionScores(seeds, rids, masks, adv, reserved_masks=res_full), seeds, valid, "D")
    assert prep_full.reserved.all()
    recipe_d = EditRecipe.pilot("joint", updates=1, prompts=1, candidates=2, reference_weight=1e-4)
    v = torch.full((1, 4, 2), 0.2, requires_grad=True)
    loss, terms = _candidate_loss(
        v, torch.zeros_like(v), torch.zeros_like(v), torch.ones_like(v), torch.zeros_like(v),
        0.5, torch.tensor([1.0]), valid.unsqueeze(0), recipe_d,
        (prep_full.masks[:1], prep_full.advantages[:1], prep_full.weights[:1], prep_full.reserved[:1]),
        return_terms=True,
    )
    assert terms["global"] is None and loss.isfinite()

    # 2. Zero local signal must be rejected even with nonzero reserved_masks (never step on reference alone!)
    with pytest.raises(ValueError, match="No active local signal"):
        prepare_regions(
            RegionScores(seeds, rids, masks, torch.zeros(2, 2), reserved_masks=res_full),
            seeds, valid, "D",
        )


# ---------------------------------------------------------------------------
# Task 04: End-to-end live vs sealed/restored parity + tamper rejection + old calibration lock
# ---------------------------------------------------------------------------


def test_new_protocol_seal_restore_parity_gradient_match_and_tamper_rejection(tmp_path):
    from tests.test_semantic_rl_edit_nft import Euler, TinyPipeline, _condition

    hw = (64, 64)
    # Build two simple people scaled to 64x64 with detectable face and hands
    def _small_person(cx, cy, *, box_override=None, joint_shift=(0.0, 0.0)):
        pts = np.zeros((134, 2), dtype=float)
        sc = np.zeros(134, dtype=float)
        dx, dy = joint_shift
        # 18 body joints
        coords = {
            0: (cx + dx, cy - 18 + dy), 1: (cx + dx, cy - 12 + dy),
            2: (cx - 6 + dx, cy - 11 + dy), 3: (cx - 8 + dx, cy - 3 + dy), 4: (cx - 7 + dx, cy + 4 + dy),
            5: (cx + 6 + dx, cy - 11 + dy), 6: (cx + 8 + dx, cy - 3 + dy), 7: (cx + 7 + dx, cy + 4 + dy),
            8: (cx - 4 + dx, cy + 3 + dy), 9: (cx - 4 + dx, cy + 12 + dy), 10: (cx - 4 + dx, cy + 20 + dy),
            11: (cx + 4 + dx, cy + 3 + dy), 12: (cx + 4 + dx, cy + 12 + dy), 13: (cx + 4 + dx, cy + 20 + dy),
            14: (cx - 2 + dx, cy - 19 + dy), 15: (cx - 4 + dx, cy - 18 + dy),
            16: (cx + 2 + dx, cy - 19 + dy), 17: (cx + 4 + dx, cy - 18 + dy),
        }
        for k, (x, y) in coords.items():
            pts[k], sc[k] = [x, y], 0.95
        for idx in range(24, 34):
            pts[idx] = [cx + dx + ((idx - 24) % 5) - 2, cy - 18 + dy + ((idx - 24) // 5) * 2 - 1]
            sc[idx] = 0.95
        lx, ly = coords[7]
        for i in range(21):
            pts[92 + i] = [lx + (i % 5) * 1.5, ly + (i // 5) * 1.5]
            sc[92 + i] = 0.95
        rx, ry = coords[4]
        for i in range(21):
            pts[113 + i] = [rx - (i % 5) * 1.5, ry + (i // 5) * 1.5]
            sc[113 + i] = 0.95
        box = box_override if box_override is not None else [cx - 12, cy - 22, cx + 12, cy + 22]
        return {"points": pts.tolist(), "scores": sc.tolist(), "box_xyxy": [float(v) for v in box]}

    p1 = _small_person(18.0, 32.0)
    p2 = _small_person(46.0, 32.0)
    p2_dup = _small_person(46.0, 32.0, box_override=[31.0, 9.0, 61.0, 55.0], joint_shift=(0.2, 0.1))

    cat_dir = tmp_path / "cat"
    cat_dir.mkdir()
    src_path = cat_dir / "source.png"
    pose_path = cat_dir / "pose.png"
    Image.new("RGB", hw, (110, 120, 130)).save(src_path)
    Image.new("RGB", hw, (10, 10, 10)).save(pose_path)
    src_sha = hashlib.sha256(src_path.read_bytes()).hexdigest()
    pose_sha = hashlib.sha256(pose_path.read_bytes()).hexdigest()
    group = {
        "group_id": "pair_new_proto",
        "hw": list(hw),
        "source": {"path": "source.png", "sha256": src_sha, "upload_class": "xiaohongshu_real_person_rgb"},
        "pose": {"path": "pose.png", "sha256": pose_sha, "upload_class": "pose_skeleton_render"},
        "prompt": "dual",
        "source_people": [p1, p2],
        "target_people": [p1, p2],
        "person_mapping": [["p1", "p1"], ["p2", "p2"]],
    }

    cfg = _face_hand_cfg()
    cfg.region.min_hand_diagonal_px = 4.0
    cfg.region.soft_sigma_px = 0.0
    cfg.region.dilate = 0.0
    cfg.region.count_dispute_policy = "duplicate_box_review_v1"
    cfg.region.reservation_policy = "pre_eligibility_union_v1"
    cfg.validate()

    # Candidate 0 has duplicate box; others have 2 people.
    call_counter = {"n": 0}

    class _Pose:
        def detect(self, image):
            idx = call_counter["n"]
            call_counter["n"] += 1
            # First call is build_reward_target on source image -> 2 people
            if idx == 1:
                return {"people": [p1, p2, p2_dup]}
            return {"people": [p1, p2]}

    class _Bank:
        def __init__(self):
            self.pose = _Pose()
        def _faces(self, image, boxes):
            return [np.ones(4, dtype=np.float32) for _ in boxes]

    anchor_boxes = {
        a.region_id: list(a.bbox)
        for a in build_anchors([p1, p2], hw=hw, cfg=cfg.region)
        if a.bbox is not None
    }

    class _Judge:
        def _cli_identity(self):
            return "agy-1.5.30", "6" * 64
        def evaluate_group(self, ws):
            cids = ws.manifest["read_order"]
            cands = []
            for idx, cid in enumerate(cids):
                sc = 4 if idx % 2 == 0 else 2
                dist = {str(k): (100 if k == sc else 0) for k in range(5)}
                regs = []
                for reg_spec in ws.manifest["applicable_regions"]:
                    rid = reg_spec["region_id"] if isinstance(reg_spec, dict) else reg_spec
                    pid, part = rid.split(":")
                    attrs = {}
                    if part == "face":
                        attrs = {k: {"score": sc, "confidence": 0.9, "evidence": "clear facial detail"} for k in ("identity", "structure", "detail")}
                    elif part in ("left_hand", "right_hand"):
                        attrs = {k: {"score": sc, "confidence": 0.9, "evidence": "clear hand detail"} for k in ("topology", "wrist", "shape", "texture")}
                    elif part == "interaction":
                        attrs = {"contact": {"score": sc, "confidence": 0.9, "evidence": "clear contact"}}
                    # Force bbox_outside_prior on p2:right_hand for all candidates; align other regions to anchors
                    bbox = [0, 0, 50, 50] if rid == "p2:right_hand" else anchor_boxes.get(rid, [100, 100, 900, 900])
                    regs.append({
                        "region_id": rid, "person_id": pid, "body_part": part,
                        "visibility": "visible", "evaluable": True, "score": sc,
                        "score_distribution": dist, "confidence": 0.9,
                        "bbox": bbox, "error_type": "none", "severity": "none",
                        "evidence": "clear visible region", "correction_hint": "", "attributes": attrs,
                        "gesture_mismatch": False if part.endswith("_hand") else None,
                    })
                cands.append({
                    "candidate_id": cid, "overall_score": sc, "overall_distribution": dist,
                    "overall_evidence": "consistent candidate overall quality",
                    "preservation": {"pose": sc, "identity": sc, "clothing": sc, "background": sc, "person_count_correct": True},
                    "anatomy_diagnosis": {"severe_anatomy_defect": False, "defect_regions": [], "summary": "normal two-person anatomy"},
                    "regions": regs, "correction_suggestions": [],
                })
            # Rank higher-score candidates above lower-score candidates to satisfy ranking consistency
            high = [cids[i] for i in range(len(cids)) if i % 2 == 0]
            low = [cids[i] for i in range(len(cids)) if i % 2 == 1]
            rank_dims = list(ws.manifest["ranking_dimensions"])
            rankings = [{"dimension": d, "rank_groups": [high, low], "excluded": [], "evidence": "ranked by score"}
                        for d in rank_dims]
            raw = {
                "schema_version": ws.manifest["schema_version"],
                "group_id": ws.group_id,
                "candidates": cands,
                "rankings": rankings,
                "group_summary": {"common_defects": [], "quality_observations": ["synthetic test group"]},
            }
            (ws.judge_results / "response_validated.json").write_text(json.dumps(raw), encoding="utf-8")
            comp_s = compile_expected_scores(raw, score_mode="expected", strict_anatomy_gate=True, protocol_version=FACE_HAND_PROTOCOL)
            comp_r = compile_group_rankings(raw, cids)
            metrics = {
                "status": "ok", "cache_key": "k-new", "cache_hit": False, "attempts": 1,
                "model": cfg.judge.model, "cli_sha256": "6" * 64, "cli_version": "agy-1.5.30",
                "protocol_version": FACE_HAND_PROTOCOL,
                "required_files_read_count": 20, "required_files_expected_count": 20,
                "sessions": [{"kind": "visual", "usage": {"total_tokens": 42_000}}],
            }
            (ws.judge_results / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
            return GroupEvaluationResult(
                status="ok", error=None, cache_key="k-new", cache_hit=False, latency_s=1.0, attempts=1,
                session_sha256="s" * 64, model=cfg.judge.model, effort=cfg.judge.reasoning_effort,
                raw_response=raw, validated_response=raw, compiled_scores=comp_s, compiled_rankings=comp_r,
                event_report=None, validation_report=None, usage={"total_tokens": 42_000}, metrics=metrics,
            )

    pipe = TinyPipeline()
    cond = _condition(pipe, tmp_path, prompt="dual")
    canvas = native_pad(hw)
    rows = tuple(
        Rollout(seed=100 + i, initial_noise_sha256="n" * 64, final_latent=torch.randn(1, 16, 64, dtype=torch.bfloat16),
                replay=(), step_latents=(), condition_sha256=cond.condition_sha256,
                policy_version="old-v2", noise_level=0.0,
                schedule={"timesteps": Euler.timesteps.tolist(), "sigmas": Euler.sigmas.tolist(), "sde_steps": []})
        for i in range(8)
    )
    client = SimpleNamespace(ledger=None, backend=SimpleNamespace(revision="gemini-helium-high@agy-1.5.30"))
    decode_fn = lambda p, lat, size: Image.new("RGB", size, (int(lat.abs().sum().item()) % 200 + 20, 100, 120))

    scorer = GeminiNFTGroupScorer(
        cfg=cfg, objective="joint", pipe=pipe, client=client, bank=_Bank(),
        group_judge=_Judge(), output_root=tmp_path / "run_new",
        tasks_by_condition_sha={cond.condition_sha256: TaskScoringContext(group=group, root=cat_dir)},
        expected_required_images=20, decode_fn=decode_fn,
    )
    live = scorer(cond, canvas, rows)
    sig_new = scorer.scorer_signature()
    assert sig_new["schema"] == "gemini_nft_scorer_v3"
    assert sig_new["count_dispute_policy"] == "duplicate_box_review_v1"
    assert sig_new["reservation_policy"] == "pre_eligibility_union_v1"
    assert live.regions.reserved_masks is not None

    # Seal and restore
    ref = seal_scored_group(scorer.receipts[0], purpose="calibration")
    recipe = EditRecipe.pilot("joint", updates=1, prompts=1)
    restored_rows, restored = restore_scored_group(
        ref, condition=cond, policy="old-v2", signature=sig_new, recipe=recipe, purpose="calibration",
    )
    assert [r.seed for r in restored_rows] == [r.seed for r in rows]
    assert restored.global_scores == live.global_scores
    torch.testing.assert_close(restored.regions.advantages, live.regions.advantages)
    torch.testing.assert_close(restored.regions.masks, live.regions.masks)
    torch.testing.assert_close(restored.regions.ungated_masks, live.regions.ungated_masks)
    torch.testing.assert_close(restored.regions.reserved_masks, live.regions.reserved_masks)

    valid = canvas.token_valid_coverage().flatten()
    seeds = tuple(r.seed for r in rows)
    p_live = prepare_regions(live.regions, seeds, valid, "D")
    p_rest = prepare_regions(restored.regions, seeds, valid, "D")
    torch.testing.assert_close(p_live.weights, p_rest.weights)
    assert torch.equal(p_live.reserved, p_rest.reserved)

    # Compare direct output gradients between live and restored
    def _grad(prep):
        v = torch.full((1, valid.numel(), 4), 0.3, requires_grad=True)
        loss = _candidate_loss(
            v, torch.zeros_like(v), torch.zeros_like(v), torch.full_like(v, 0.7), torch.zeros_like(v),
            0.5, torch.tensor([0.9]), valid.unsqueeze(0), recipe,
            (prep.masks[:1], prep.advantages[:1], prep.weights[:1], prep.reserved[:1]),
        )
        return torch.autograd.grad(loss, v)[0]

    torch.testing.assert_close(_grad(p_live), _grad(p_rest))

    # 1) Reject reusing legacy signature / old calibration, and verify all 4 policy combinations have distinct signatures
    cfg_old = _face_hand_cfg()
    cfg_old.region.min_hand_diagonal_px = 4.0
    cfg_old.region.soft_sigma_px = 0.0
    cfg_old.region.dilate = 0.0
    cfg_count_only = deepcopy(cfg_old)
    cfg_count_only.region.count_dispute_policy = "duplicate_box_review_v1"
    cfg_res_only = deepcopy(cfg_old)
    cfg_res_only.region.reservation_policy = "pre_eligibility_union_v1"
    sig_old = scorer_signature(cfg_old, "joint", "agy-1.5.30", "6" * 64)
    sig_count = scorer_signature(cfg_count_only, "joint", "agy-1.5.30", "6" * 64)
    sig_res = scorer_signature(cfg_res_only, "joint", "agy-1.5.30", "6" * 64)
    assert len({s["signature_sha256"] for s in (sig_old, sig_count, sig_res, sig_new)}) == 4
    assert sig_old["schema"] == "gemini_nft_scorer_v2"
    assert all(s["schema"] == "gemini_nft_scorer_v3" for s in (sig_count, sig_res, sig_new))
    with pytest.raises(ValueError):
        restore_scored_group(
            ref, condition=cond, policy="old-v2", signature=sig_old, recipe=recipe, purpose="calibration",
        )
    # Old calibration built with sig_old MUST be rejected when verified against sig_new!
    meas = {p: [0.001 + 0.0001 * i for i in range(32)] for p in range(40)}
    old_cal = build_velocity_calibration(
        meas, recipe=recipe, lora_rank=32,
        base_manifest_sha256=cfg.base_manifest_sha256,
        parent_lora_file_sha256="a" * 64, parent_lora_digest="b" * 64,
        scoring_sha256=sig_old["signature_sha256"],
        training_pair_ids=["t1", "t2", "t3", "t4"],
        bank_shas=["1" * 64, "2" * 64, "3" * 64, "4" * 64],
        excluded_validation_ids=["v1"], excluded_test_ids=["z1"],
    )
    with pytest.raises(ValueError):
        load_and_verify_calibration(
            old_cal, recipe=recipe, lora_rank=32,
            base_manifest_sha256=cfg.base_manifest_sha256,
            parent_lora_file_sha256="a" * 64, parent_lora_digest="b" * 64,
            scoring_sha256=sig_new["signature_sha256"],
            require_real=True, allowed_train_ids={"t1", "t2", "t3", "t4"},
        )

    # 2) Reject tampered mask (even if someone re-seals or directly mutates masks.pt)
    tamper_dir = tmp_path / "tamper_mask"
    import shutil
    shutil.copytree(ref["path"], tamper_dir)
    m_path = tamper_dir / "0000" / "masks.pt"
    m_obj = torch.load(m_path, map_location="cpu", weights_only=True)
    m_obj["reserved_masks"] = torch.zeros_like(m_obj["reserved_masks"])
    torch.save(m_obj, m_path)
    with pytest.raises(ValueError):
        restore_scored_group(
            {**ref, "path": str(tamper_dir)},
            condition=cond, policy="old-v2", signature=sig_new, recipe=recipe, purpose="calibration",
        )

    # 2b) Reject missing reserved_masks even if commit SHA is forged (MUST NOT fall back to legacy!)
    drop_res_dir = tmp_path / "tamper_drop_reserved"
    shutil.copytree(ref["path"], drop_res_dir)
    m0_path = drop_res_dir / "0000" / "masks.pt"
    m0_obj = torch.load(m0_path, map_location="cpu", weights_only=True)
    m0_obj.pop("reserved_masks")
    torch.save(m0_obj, m0_path)
    # Recompute commit + receipt SHA to try forcing a silent legacy fallback
    rec_path = drop_res_dir / "nft_receipt.json"
    rec_doc = json.loads(rec_path.read_text(encoding="utf-8"))
    rec_doc["candidate_bindings"][0]["masks_pt_sha256"] = hashlib.sha256(m0_path.read_bytes()).hexdigest()
    rec_path.write_text(json.dumps(rec_doc), encoding="utf-8")
    c2_path = drop_res_dir / "bank.commit.json"
    c2_doc = json.loads(c2_path.read_text(encoding="utf-8"))
    c2_doc.pop("sha256")
    c2_doc["files"]["0000/masks.pt"] = hashlib.sha256(m0_path.read_bytes()).hexdigest()
    c2_doc["files"]["nft_receipt.json"] = hashlib.sha256(rec_path.read_bytes()).hexdigest()
    forged_drop_sha = sha256_json(c2_doc)
    c2_doc["sha256"] = forged_drop_sha
    c2_path.write_text(json.dumps(c2_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="reserved_masks"):
        restore_scored_group(
            {**ref, "path": str(drop_res_dir), "sha256": forged_drop_sha},
            condition=cond, policy="old-v2", signature=sig_new, recipe=recipe, purpose="calibration",
        )

    # 3) Reject swapped candidate binding even if bank.commit.json is forged/rehashed!
    swap_dir = tmp_path / "tamper_swap"
    shutil.copytree(ref["path"], swap_dir)
    mp_path = swap_dir / "private" / "candidate_mapping.json"
    mp_doc = json.loads(mp_path.read_text(encoding="utf-8"))
    keys = list(mp_doc["mapping"].keys())
    k0, k1 = keys[0], keys[1]
    mp_doc["mapping"][k0]["candidate_dir"], mp_doc["mapping"][k1]["candidate_dir"] = (
        mp_doc["mapping"][k1]["candidate_dir"], mp_doc["mapping"][k0]["candidate_dir"],
    )
    mp_path.write_text(json.dumps(mp_doc), encoding="utf-8")
    # Recompute bank.commit.json SHA to simulate forged commit
    commit_path = swap_dir / "bank.commit.json"
    c_doc = json.loads(commit_path.read_text(encoding="utf-8"))
    c_doc.pop("sha256")
    c_doc["files"]["private/candidate_mapping.json"] = hashlib.sha256(mp_path.read_bytes()).hexdigest()
    forged_sha = sha256_json(c_doc)
    c_doc["sha256"] = forged_sha
    commit_path.write_text(json.dumps(c_doc), encoding="utf-8")
    with pytest.raises(ValueError):
        restore_scored_group(
            {**ref, "path": str(swap_dir), "sha256": forged_sha},
            condition=cond, policy="old-v2", signature=sig_new, recipe=recipe, purpose="calibration",
        )

    # 4) Verify replay_historical_bank on sealed bank is shuffle-invariant and strictly read-only
    from src.pose_control.qwen21_semantic_rl.nft_scoring import replay_historical_bank
    cond_manifest_path = tmp_path / "cond_manifest.json"
    cond_manifest_path.write_text(json.dumps({"groups": [group]}), encoding="utf-8")
    rcfg_new = deepcopy(cfg.region)
    before_commit_bytes = (Path(ref["path"]) / "bank.commit.json").read_bytes()
    rep_orig = replay_historical_bank(
        ref["path"], ref["sha256"], condition_manifest=cond_manifest_path,
        region_cfg=rcfg_new, diagnose_new_policies=True,
    )
    rep_shuf = replay_historical_bank(
        ref["path"], ref["sha256"], condition_manifest=cond_manifest_path,
        region_cfg=rcfg_new, shuffle_seed=12345, diagnose_new_policies=True,
    )
    assert (Path(ref["path"]) / "bank.commit.json").read_bytes() == before_commit_bytes
    assert rep_orig["within_1e6_tolerance"] is True
    assert rep_shuf["within_1e6_tolerance"] is True
    assert rep_orig["candidates"] == rep_shuf["candidates"]
    assert rep_orig["new_policy_diagnostics"] == rep_shuf["new_policy_diagnostics"]
    # Candidate 0 had a verified duplicate box: count_only & both_repairs clear it!
    assert len(rep_orig["new_policy_diagnostics"]["both_repairs"]["cleared_duplicate_boxes"]) == 1
    assert any(x > 0 for x in rep_orig["new_policy_diagnostics"]["reservation_only"]["extra_reserved_token_counts"])


def test_objectives_b_c_d_e_f_reference_penalty_counted_once_and_conflict_reserved():
    """Verify B (global), C (spatial), D/E/F (joint) objectives, single reference penalty, boundary valid area, and conflict reservation."""
    seeds = (11, 22)
    ids = ("p1:face", "p1:right_hand")
    # Token 0: face only, Token 1: overlap with opposing signs (conflict!), Token 2: right_hand only,
    # Token 3: outside with fractional boundary coverage 0.5, Token 4: padding (valid=0)
    masks = torch.tensor([
        [[1., 1., 0., 0., 0.], [0., 1., 1., 0., 0.]],
        [[1., 1., 0., 0., 0.], [0., 1., 1., 0., 0.]],
    ])
    adv = torch.tensor([[0.8, -0.8], [-0.8, 0.8]])
    valid = torch.tensor([1.0, 1.0, 1.0, 0.5, 0.0])
    prep = prepare_regions(RegionScores(seeds, ids, masks, adv), seeds, valid, "D")
    # Conflict token 1 MUST be zero in allocated masks AND True in reserved so global loss cannot touch it!
    assert not prep.masks[:, :, 1].any()
    assert prep.reserved[:, 1].all()
    assert not prep.reserved[:, 3].any()

    v = torch.full((1, 5, 2), 0.35, requires_grad=True)
    old_v = torch.zeros_like(v)
    ref_v = torch.full_like(v, 0.05)
    noisy = torch.full_like(v, 0.75)
    clean = torch.zeros_like(v)
    local = (prep.masks[:1], prep.advantages[:1], prep.weights[:1], prep.reserved[:1])
    sigmas = [1.0 - i / 40.0 for i in range(41)]

    # Arm B (global): full valid canvas receives global gradient (including token 1 and fractional token 3, excluding padding token 4)
    recipe_b = EditRecipe.pilot("global", updates=1, prompts=1, candidates=2, reference_weight=1e-4)
    loss_b, terms_b = _candidate_loss(v, old_v, ref_v, noisy, clean, 0.5, torch.tensor([1.0]), valid.unsqueeze(0), recipe_b, None, return_terms=True)
    g_b = torch.autograd.grad(terms_b["global"], v)[0][0].abs().sum(-1)
    assert (g_b[:4] > 0).all() and g_b[4] == 0

    # Arm C (spatial): no global term, reference counted once
    recipe_c = EditRecipe.pilot("spatial", updates=1, prompts=1, candidates=2, reference_weight=1e-4)
    loss_c, terms_c = _candidate_loss(v, old_v, ref_v, noisy, clean, 0.5, torch.tensor([1.0]), valid.unsqueeze(0), recipe_c, local, return_terms=True)
    assert terms_c["global"] is None
    expected_ref = 1e-4 * (((v - ref_v).square().mean(-1) * valid.unsqueeze(0)).sum() / valid.sum())
    torch.testing.assert_close(terms_c["reference"], expected_ref)

    # Arms D, E, F (joint): outside = valid * ~reserved preserves fractional boundary token 3, blocks conflict token 1,
    # and counts reference penalty EXACTLY ONCE!
    for kw in (
        dict(),  # D
        dict(anomaly_guard=True),  # E
        dict(stage_weighting="phase_credit"),  # F
    ):
        recipe_j = EditRecipe.pilot("joint", updates=1, prompts=1, candidates=2, reference_weight=1e-4, **kw)
        loss_j, terms_j = _candidate_loss(
            v, old_v, ref_v, noisy, clean, 0.5, torch.tensor([1.0]), valid.unsqueeze(0),
            recipe_j, local, sigmas=sigmas, region_ids=ids, return_terms=True,
        )
        torch.testing.assert_close(terms_j["reference"], expected_ref)
        torch.testing.assert_close(loss_j, terms_j["slots"].sum() + terms_j["global"] + terms_j["reference"])
        g_glob = torch.autograd.grad(terms_j["global"], v)[0][0].abs().sum(-1)
        assert (g_glob[:3] == 0).all() and g_glob[3] > 0 and g_glob[4] == 0


# ---------------------------------------------------------------------------
# Section 05: Post-review patches (05a pending count global gate, 05b matched pair separation)
# ---------------------------------------------------------------------------


def test_05b_same_skeleton_three_duplicate_boxes_rejected_and_distinct_overlap_passes():
    from itertools import permutations

    hw = (512, 512)
    t1 = _make_person(220.0, 260.0, w=120.0, h=340.0)
    t2 = _make_person(280.0, 260.0, w=120.0, h=340.0)
    targets = [t1, t2]

    def _center_dup(width: float, shift: tuple[float, float] = (0.0, 0.0)) -> dict:
        return _make_person(
            250.0, 260.0, w=120.0, h=340.0,
            box_override=[250.0 - width * 0.5, 260.0 - 170.0, 250.0 + width * 0.5, 260.0 + 170.0],
            joint_shift=shift,
        )

    # Exact Section 05b counterexample: one skeleton at (250, 260) duplicated into widths 120, 190, 300.
    same_three = [_center_dup(120.0), _center_dup(190.0), _center_dup(300.0)]
    jittered_three = [_center_dup(120.0, (0.0, 0.0)), _center_dup(190.0, (3.0, -2.5)), _center_dup(300.0, (-2.0, 3.0))]
    # Insufficient evidence: two heavily overlapping matched boxes with disjoint sparse Body17 joints (<4 shared).
    sparse_a = _make_person(250.0, 260.0, w=120.0, h=340.0, visible_body_slots=(0, 1, 2, 5, 14, 16))
    sparse_b = _make_person(
        250.0, 260.0, w=120.0, h=340.0,
        box_override=[160.0, 90.0, 340.0, 430.0],
        visible_body_slots=(8, 9, 10, 11, 12, 13),
    )
    sparse_c = _make_person(
        250.0, 260.0, w=120.0, h=340.0,
        box_override=[155.0, 90.0, 345.0, 430.0],
        visible_body_slots=(8, 9, 10, 11, 12, 13),
    )

    ordered_ids = ["C01", "C02"]
    response = {"candidates": [_diag_row("C01"), _diag_row("C02")]}
    rewards = [{"person_count": 0.0}, {"person_count": 1.0}]
    shas = [_sha_tag("05b-bad"), _sha_tag("05b-ok")]

    # Confirm v1 reproduces the false clearance on the exact 05b counterexample.
    ev_v1 = count_guard(
        diagnosis(response, ordered_ids, 2), deepcopy(rewards), 0.0,
        policy="duplicate_box_review_v1", target_people=targets,
        detections=[{"people": same_three}, {"people": [t1, t2]}], hw=hw, image_shas=shas,
    )
    assert ev_v1["count_guard"]["candidates"]["C01"]["disposition"] == "duplicate_box_cleared"
    assert "C01" not in ev_v1["failures"]

    # v2 MUST reject all 6 box permutations of the same-skeleton triple AND jittered triple AND sparse overlap!
    for perm in permutations(same_three):
        ev = count_guard(
            diagnosis(response, ordered_ids, 2), deepcopy(rewards), 0.0,
            policy="duplicate_box_review_v2", target_people=targets,
            detections=[{"people": list(perm)}, {"people": [t1, t2]}], hw=hw, image_shas=shas,
        )
        assert "C01" in ev["failures"]
        cg = ev["count_guard"]
        assert cg["pending_review"] == ["C01"]
        assert cg["cleared_duplicate_boxes"] == []
        rec = cg["candidates"]["C01"]
        assert rec["disposition"] == "pending_review"
        assert rec["image_sha256"] == shas[0]
        assert rec["review_evidence"]["matched_pair_separation"]["pair_distinct"] is False
        # E-arm severe extraction must also receive the failure reason!
        sev = extract_severe_candidates(ev, ordered_ids, (10, 11), require_review=True)
        assert 10 in sev

    for bad_people in (jittered_three, [sparse_a, sparse_b, sparse_c]):
        ev = count_guard(
            diagnosis(response, ordered_ids, 2), deepcopy(rewards), 0.0,
            policy="duplicate_box_review_v2", target_people=targets,
            detections=[{"people": bad_people}, {"people": [t1, t2]}], hw=hw, image_shas=shas,
        )
        assert "C01" in ev["failures"]
        assert ev["count_guard"]["candidates"]["C01"]["disposition"] == "pending_review"

    # Positive control: closely overlapping REAL dual pair (220, 260) & (280, 260) + duplicate box on t2
    # must pass under all 6 detection orders!
    t2_dup = _make_person(
        280.0, 260.0, w=120.0, h=340.0,
        box_override=[200.0, 88.0, 360.0, 432.0],
        joint_shift=(1.5, -1.0),
    )
    for perm in permutations([t1, t2, t2_dup]):
        ev_real = count_guard(
            diagnosis(response, ordered_ids, 2), deepcopy(rewards), 0.0,
            policy="duplicate_box_review_v2", target_people=targets,
            detections=[{"people": list(perm)}, {"people": [t1, t2]}], hw=hw, image_shas=shas,
        )
        assert "C01" not in ev_real["failures"]
        rec = ev_real["count_guard"]["candidates"]["C01"]
        assert rec["disposition"] == "duplicate_box_cleared"
        assert rec["review_evidence"]["matched_pair_separation"]["pair_distinct"] is True


def test_05a_pending_count_global_truncation_in_joint_def_and_seal_restore(tmp_path, monkeypatch):
    from src.pose_control.qwen21_semantic_rl.edit_nft import EditNFT, advantages as global_advantages
    from tests.test_semantic_rl_edit_nft import Euler, TinyPipeline, _condition

    hw = (64, 64)

    def _small_person(cx, cy, *, box_override=None, joint_shift=(0.0, 0.0)):
        pts = np.zeros((134, 2), dtype=float)
        sc = np.zeros(134, dtype=float)
        dx, dy = joint_shift
        coords = {
            0: (cx + dx, cy - 18 + dy), 1: (cx + dx, cy - 12 + dy),
            2: (cx - 6 + dx, cy - 11 + dy), 3: (cx - 8 + dx, cy - 3 + dy), 4: (cx - 7 + dx, cy + 4 + dy),
            5: (cx + 6 + dx, cy - 11 + dy), 6: (cx + 8 + dx, cy - 3 + dy), 7: (cx + 7 + dx, cy + 4 + dy),
            8: (cx - 4 + dx, cy + 3 + dy), 9: (cx - 4 + dx, cy + 12 + dy), 10: (cx - 4 + dx, cy + 20 + dy),
            11: (cx + 4 + dx, cy + 3 + dy), 12: (cx + 4 + dx, cy + 12 + dy), 13: (cx + 4 + dx, cy + 20 + dy),
            14: (cx - 2 + dx, cy - 19 + dy), 15: (cx - 4 + dx, cy - 18 + dy),
            16: (cx + 2 + dx, cy - 19 + dy), 17: (cx + 4 + dx, cy - 18 + dy),
        }
        for k, (x, y) in coords.items():
            pts[k], sc[k] = [x, y], 0.95
        for idx in range(24, 34):
            pts[idx] = [cx + dx + ((idx - 24) % 5) - 2, cy - 18 + dy + ((idx - 24) // 5) * 2 - 1]
            sc[idx] = 0.95
        lx, ly = coords[7]
        for i in range(21):
            pts[92 + i] = [lx + (i % 5) * 1.5, ly + (i // 5) * 1.5]
            sc[92 + i] = 0.95
        rx, ry = coords[4]
        for i in range(21):
            pts[113 + i] = [rx - (i % 5) * 1.5, ry + (i // 5) * 1.5]
            sc[113 + i] = 0.95
        box = box_override if box_override is not None else [cx - 12, cy - 22, cx + 12, cy + 22]
        return {"points": pts.tolist(), "scores": sc.tolist(), "box_xyxy": [float(v) for v in box]}

    p1 = _small_person(18.0, 32.0)
    p2 = _small_person(46.0, 32.0)
    p2_dup = _small_person(46.0, 32.0, box_override=[31.0, 9.0, 61.0, 55.0], joint_shift=(0.2, 0.1))
    # Genuine third person standing in middle with distinct Body17
    p3_real = _small_person(32.0, 32.0, box_override=[26.0, 12.0, 38.0, 52.0])

    cat_dir = tmp_path / "cat05a"
    cat_dir.mkdir()
    src_path, pose_path = cat_dir / "source.png", cat_dir / "pose.png"
    Image.new("RGB", hw, (110, 120, 130)).save(src_path)
    Image.new("RGB", hw, (10, 10, 10)).save(pose_path)
    group = {
        "group_id": "pair_05a",
        "hw": list(hw),
        "source": {"path": "source.png", "sha256": hashlib.sha256(src_path.read_bytes()).hexdigest(), "upload_class": "xiaohongshu_real_person_rgb"},
        "pose": {"path": "pose.png", "sha256": hashlib.sha256(pose_path.read_bytes()).hexdigest(), "upload_class": "pose_skeleton_render"},
        "prompt": "dual",
        "source_people": [p1, p2],
        "target_people": [p1, p2],
        "person_mapping": [["p1", "p1"], ["p2", "p2"]],
    }

    cfg = _face_hand_cfg()
    cfg.region.min_hand_diagonal_px = 4.0
    cfg.region.soft_sigma_px = 0.0
    cfg.region.dilate = 0.0
    cfg.region.count_dispute_policy = "duplicate_box_review_v2"
    cfg.region.reservation_policy = "pre_eligibility_union_v1"
    cfg.validate()

    # Candidate roles by true index 0..7:
    # 0: high score (4), judge-only count error -> pending_review (+) -> MUST be truncated to 0 in D, E, F
    # 1: high score (4), detector-only overcount (real 3rd person) -> pending_review (+) -> MUST be truncated to 0 in D, E, F
    # 2: high score (4), verified duplicate box -> duplicate_box_cleared (+) -> MUST stay positive in D, E, F
    # 3: low score (1), judge-only count error -> pending_review (-) -> MUST preserve original negative value!
    # 4: high score (4), independent severe_anatomy -> NOT pending -> stays positive in D & F, truncated in E ONLY!
    # 5: high score (4), clean -> stays positive
    # 6: low score (2), clean -> stays negative
    # 7: low score (1), clean -> stays negative
    cand_scores = [4, 4, 4, 1, 4, 4, 2, 1]
    det_by_idx = {
        0: [p1, p2],
        1: [p1, p2, p3_real],
        2: [p1, p2, p2_dup],
        3: [p1, p2],
        4: [p1, p2],
        5: [p1, p2],
        6: [p1, p2],
        7: [p1, p2],
    }
    call_idx = {"n": 0}

    class _Pose:
        def detect(self, image):
            k = call_idx["n"]
            call_idx["n"] += 1
            if k == 0:
                return {"people": [p1, p2]}  # source image
            return {"people": det_by_idx[k - 1]}

    class _Bank:
        def __init__(self):
            self.pose = _Pose()
        def _faces(self, image, boxes):
            return [np.ones(4, dtype=np.float32) for _ in boxes]

    anchor_boxes = {
        a.region_id: list(a.bbox)
        for a in build_anchors([p1, p2], hw=hw, cfg=cfg.region)
        if a.bbox is not None
    }

    class _Judge:
        def _cli_identity(self):
            return "agy-1.5.30", "7" * 64
        def evaluate_group(self, ws):
            cids = ws.manifest["read_order"]
            cands = []
            for cid in cids:
                tidx = ws.candidate_mapping[cid]["true_index"]
                sc = cand_scores[tidx]
                severe_anat = tidx == 4
                count_ok = tidx not in (0, 3)
                # Keep overall_score high for candidate 4 (to test E vs D global divergence) while marking severe_anatomy;
                # note strict validator caps severe_anatomy overall_score at 1, so we set severe_body=False and
                # let global score reflect high preservation/pose/id/overall for candidate 4, or test severe via body/region.
                # Specifically: in group_reward, overall_score is 1 when severe_anatomy=True, while preservation=4,
                # pose=1, id=1, bg=1; let's set low candidates to 0 so candidate 4 still has positive global advantage!
                ov_sc = 1 if severe_anat else (2 if tidx in (0, 1, 2, 5) else 0)
                pres_sc = 4 if tidx in (0, 1, 2, 4, 5) else 0
                ov_dist = {str(k): (100 if k == ov_sc else 0) for k in range(5)}
                reg_dist = {str(k): (100 if k == sc else 0) for k in range(5)}
                regs = []
                for reg_spec in ws.manifest["applicable_regions"]:
                    rid = reg_spec["region_id"] if isinstance(reg_spec, dict) else reg_spec
                    pid, part = rid.split(":")
                    attrs = {}
                    if part == "face":
                        attrs = {k: {"score": sc, "confidence": 0.9, "evidence": "clear"} for k in ("identity", "structure", "detail")}
                    elif part in ("left_hand", "right_hand"):
                        attrs = {k: {"score": sc, "confidence": 0.9, "evidence": "clear"} for k in ("topology", "wrist", "shape", "texture")}
                    elif part == "interaction":
                        attrs = {"contact": {"score": sc, "confidence": 0.9, "evidence": "clear"}}
                    regs.append({
                        "region_id": rid, "person_id": pid, "body_part": part,
                        "visibility": "visible", "evaluable": True, "score": sc,
                        "score_distribution": reg_dist, "confidence": 0.9,
                        "bbox": anchor_boxes.get(rid, [100, 100, 900, 900]),
                        "error_type": "none", "severity": "none",
                        "evidence": "clear region", "correction_hint": "", "attributes": attrs,
                        "gesture_mismatch": False if part.endswith("_hand") else None,
                    })
                cands.append({
                    "candidate_id": cid, "overall_score": ov_sc, "overall_distribution": ov_dist,
                    "overall_evidence": "evaluated",
                    "preservation": {"pose": pres_sc, "identity": pres_sc, "clothing": pres_sc, "background": pres_sc, "person_count_correct": count_ok},
                    "anatomy_diagnosis": {"severe_anatomy_defect": severe_anat, "defect_regions": [], "summary": "anat"},
                    "regions": regs, "correction_suggestions": [],
                })
            # For candidate 4 (severe_anatomy with ov_sc=1), set cand 3,6,7 to ov_sc=0 so cand 4 has positive global advantage
            for c in cands:
                tidx = ws.candidate_mapping[c["candidate_id"]]["true_index"]
                if tidx in (3, 6, 7):
                    c["overall_score"] = 0
                    c["overall_distribution"] = {"0": 100, "1": 0, "2": 0, "3": 0, "4": 0}
                    for r in c["regions"]:
                        r["score"] = 1
                        r["score_distribution"] = {"0": 0, "1": 100, "2": 0, "3": 0, "4": 0}
            # Build score-consistent rankings
            by_ov = {}
            for c in cands:
                by_ov.setdefault(c["overall_score"], []).append(c["candidate_id"])
            ov_groups = [by_ov[k] for k in sorted(by_ov, reverse=True)]
            rank_dims = list(ws.manifest["ranking_dimensions"])
            rankings = [{"dimension": "overall", "rank_groups": ov_groups, "excluded": [], "evidence": "ranked"}]
            for d in rank_dims:
                if d == "overall":
                    continue
                by_r = {}
                for c in cands:
                    rs = next(r["score"] for r in c["regions"] if r["region_id"] == d)
                    by_r.setdefault(rs, []).append(c["candidate_id"])
                rankings.append({"dimension": d, "rank_groups": [by_r[k] for k in sorted(by_r, reverse=True)], "excluded": [], "evidence": "ranked"})
            raw = {
                "schema_version": ws.manifest["schema_version"],
                "group_id": ws.group_id, "candidates": cands, "rankings": rankings,
                "group_summary": {"common_defects": [], "quality_observations": ["05a test"]},
            }
            (ws.judge_results / "response_validated.json").write_text(json.dumps(raw), encoding="utf-8")
            comp_s = compile_expected_scores(raw, score_mode="expected", strict_anatomy_gate=True, protocol_version=FACE_HAND_PROTOCOL)
            comp_r = compile_group_rankings(raw, cids)
            metrics = {
                "status": "ok", "cache_key": "k-05a", "cache_hit": False, "attempts": 1,
                "model": cfg.judge.model, "cli_sha256": "7" * 64, "cli_version": "agy-1.5.30",
                "protocol_version": FACE_HAND_PROTOCOL,
                "required_files_read_count": 20, "required_files_expected_count": 20,
                "sessions": [{"kind": "visual", "usage": {"total_tokens": 40_000}}],
            }
            (ws.judge_results / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
            return GroupEvaluationResult(
                status="ok", error=None, cache_key="k-05a", cache_hit=False, latency_s=1.0, attempts=1,
                session_sha256="s" * 64, model=cfg.judge.model, effort=cfg.judge.reasoning_effort,
                raw_response=raw, validated_response=raw, compiled_scores=comp_s, compiled_rankings=comp_r,
                event_report=None, validation_report=None, usage={"total_tokens": 40_000}, metrics=metrics,
            )

    pipe = TinyPipeline()
    cond = _condition(pipe, tmp_path, prompt="dual")
    canvas = native_pad(hw)
    base_seed = 200
    rows = tuple(
        Rollout(seed=base_seed + i, initial_noise_sha256="n" * 64, final_latent=torch.randn(1, 16, 64, dtype=torch.bfloat16),
                replay=(), step_latents=(), condition_sha256=cond.condition_sha256,
                policy_version="old-v2", noise_level=0.0,
                schedule={"timesteps": Euler.timesteps.tolist(), "sigmas": Euler.sigmas.tolist(), "sde_steps": []})
        for i in range(8)
    )
    client = SimpleNamespace(ledger=None, backend=SimpleNamespace(revision="gemini-helium-high@agy-1.5.30"))
    decode_fn = lambda p, lat, size: Image.new("RGB", size, (int(lat.abs().sum().item()) % 200 + 20, 100, 120))

    scorer = GeminiNFTGroupScorer(
        cfg=cfg, objective="joint", pipe=pipe, client=client, bank=_Bank(),
        group_judge=_Judge(), output_root=tmp_path / "run_05a",
        tasks_by_condition_sha={cond.condition_sha256: TaskScoringContext(group=group, root=cat_dir)},
        expected_required_images=20, decode_fn=decode_fn,
    )
    live = scorer(cond, canvas, rows)
    sig_v2 = scorer.scorer_signature()
    assert sig_v2["schema"] == "gemini_nft_scorer_v4"
    assert sig_v2["count_dispute_policy"] == "duplicate_box_review_v2"
    # Verify raw SDPose person_count score was preserved untouched in credit.json!
    credit_doc = json.loads((Path(scorer.receipts[0]["group_dir"]) / "credit.json").read_text(encoding="utf-8"))
    assert credit_doc["candidates"][1]["global_rewards"]["person_count"] == 0.0
    assert credit_doc["candidates"][2]["global_rewards"]["person_count"] == 0.0

    # Verify v2 signature rejects v1 and legacy signatures on restore & calibration!
    cfg_v1 = deepcopy(cfg)
    cfg_v1.region.count_dispute_policy = "duplicate_box_review_v1"
    sig_v1 = scorer_signature(cfg_v1, "joint", "agy-1.5.30", "7" * 64)
    cfg_leg = deepcopy(cfg)
    cfg_leg.region.count_dispute_policy = "legacy"
    cfg_leg.region.reservation_policy = "legacy"
    sig_leg = scorer_signature(cfg_leg, "joint", "agy-1.5.30", "7" * 64)
    assert len({sig_leg["signature_sha256"], sig_v1["signature_sha256"], sig_v2["signature_sha256"]}) == 3

    ref = seal_scored_group(scorer.receipts[0], purpose="calibration")
    recipe_d = EditRecipe.pilot("joint", updates=1, prompts=1, candidates=8, times=2)
    for stale_sig in (sig_v1, sig_leg):
        with pytest.raises(ValueError):
            restore_scored_group(ref, condition=cond, policy="old-v2", signature=stale_sig, recipe=recipe_d, purpose="calibration")
        meas = {p: [0.001 + 0.0001 * i for i in range(32)] for p in range(40)}
        stale_cal = build_velocity_calibration(
            meas, recipe=recipe_d, lora_rank=32,
            base_manifest_sha256=cfg.base_manifest_sha256,
            parent_lora_file_sha256="a" * 64, parent_lora_digest="b" * 64,
            scoring_sha256=stale_sig["signature_sha256"],
            training_pair_ids=["t1", "t2", "t3", "t4"],
            bank_shas=["1" * 64, "2" * 64, "3" * 64, "4" * 64],
            excluded_validation_ids=["v1"], excluded_test_ids=["z1"],
        )
        with pytest.raises(ValueError):
            load_and_verify_calibration(
                stale_cal, recipe=recipe_d, lora_rank=32,
                base_manifest_sha256=cfg.base_manifest_sha256,
                parent_lora_file_sha256="a" * 64, parent_lora_digest="b" * 64,
                scoring_sha256=sig_v2["signature_sha256"],
                require_real=True, allowed_train_ids={"t1", "t2", "t3", "t4"},
            )

    restored_rows, restored = restore_scored_group(
        ref, condition=cond, policy="old-v2", signature=sig_v2, recipe=recipe_d, purpose="calibration",
    )
    assert restored.pending_count_candidates == live.pending_count_candidates
    assert set(live.pending_count_candidates.keys()) == {base_seed + 0, base_seed + 1, base_seed + 3}
    assert (base_seed + 2) not in live.pending_count_candidates  # verified duplicate box cleared!
    assert (base_seed + 4) not in live.pending_count_candidates  # severe_anatomy is independent of pending count!

    # Compute raw un-truncated global advantages for exact comparison (no recentering check)
    raw_r = torch.tensor([[live.global_scores[base_seed + i] for i in range(8)]], dtype=torch.float64)
    raw_adv = global_advantages(raw_r)[0].tolist()
    # Sanity check signs before gating: 0,1,2,4,5 positive; 3,6,7 negative
    for idx in (0, 1, 2, 4, 5):
        assert raw_adv[idx] > 0.0, f"Expected raw_adv[{idx}] > 0, got {raw_adv}"
    for idx in (3, 6, 7):
        assert raw_adv[idx] < 0.0, f"Expected raw_adv[{idx}] < 0, got {raw_adv}"

    # Helper to run EditNFT.step and capture exact advantages passed into _backward!
    from src.pose_control.qwen21_semantic_rl import sampler as _sampler
    from tests.test_semantic_rl_edit_nft import TinyLoRA
    monkeypatch.setattr(_sampler, "prepare_schedule", lambda *args: (Euler(), 0.))

    def _run_step(recipe_obj, *, use_restored: bool):
        p = TinyPipeline()
        p.transformer = TinyLoRA().eval()
        cdir = tmp_path / f"cond_{recipe_obj.objective}_{recipe_obj.anomaly_guard}_{recipe_obj.stage_weighting}_{use_restored}"
        cdir.mkdir(parents=True, exist_ok=True)
        c_local = _condition(p, cdir, prompt="dual")
        # Bind policy_version & condition_sha256 for stored replay
        from src.pose_control.qwen21_semantic_rl.edit_nft import rollout_version
        from src.pose_control.qwen21_semantic_rl.lora import lora_parameters_digest
        trainer = EditNFT(p, recipe_obj, base_sha256=c_local.base_sha256, reward_protocol="p-05a", velocity_limits=[1e3] * 40)
        pv = rollout_version(c_local.base_sha256, lora_parameters_digest(p.transformer), 0)
        rebound_rows = tuple(replace(r, condition_sha256=c_local.condition_sha256, policy_version=pv) for r in (restored_rows if use_restored else rows))
        payload = restored if use_restored else live
        if recipe_obj.objective == "global":
            payload = dict(payload.global_scores)
        elif recipe_obj.objective == "spatial":
            payload = payload.regions
        captured = []
        orig_backward = trainer._backward
        def _spy_backward(cond_arg, valid_arg, row_arg, adv_arg, divisor_arg, local_arg, **kw):
            captured.append((row_arg.seed, None if adv_arg is None else float(adv_arg.item())))
            return orig_backward(cond_arg, valid_arg, row_arg, adv_arg, divisor_arg, local_arg, **kw)
        monkeypatch.setattr(trainer, "_backward", _spy_backward)
        res = trainer.step([(c_local, canvas)], None, seed=base_seed, stored=[(rebound_rows, payload)])
        return res, dict(captured)

    # D arm (live & restored): truncates pending positive 0 & 1 to 0.0; preserves 2, 3 (neg), 4 (severe_anatomy), 5, 6, 7!
    res_d_live, cap_d_live = _run_step(recipe_d, use_restored=False)
    res_d_rest, cap_d_rest = _run_step(recipe_d, use_restored=True)
    assert cap_d_live == cap_d_rest
    assert cap_d_live[base_seed + 0] == 0.0
    assert cap_d_live[base_seed + 1] == 0.0
    assert cap_d_live[base_seed + 2] == pytest.approx(raw_adv[2])  # duplicate box cleared keeps positive!
    assert cap_d_live[base_seed + 3] == pytest.approx(raw_adv[3])  # pending negative preserved!
    assert cap_d_live[base_seed + 4] == pytest.approx(raw_adv[4])  # D does NOT enable E's anomaly_guard!
    for idx in (5, 6, 7):
        assert cap_d_live[base_seed + idx] == pytest.approx(raw_adv[idx])  # no recentering!
    pg_d = res_d_live["pending_count_guard"]
    assert pg_d["flagged_candidates"] == 3 and pg_d["truncated_candidates"] == 2
    assert pg_d["suppressed_positive_mass"] == pytest.approx(raw_adv[0] + raw_adv[1], abs=1e-5)
    assert res_d_live["anomaly_guard"]["enabled"] is False

    # F arm (joint + phase_credit, anomaly_guard=False): same pending truncation as D!
    recipe_f = EditRecipe.pilot("joint", updates=1, prompts=1, candidates=8, times=2, stage_weighting="phase_credit")
    res_f, cap_f = _run_step(recipe_f, use_restored=True)
    assert cap_f == cap_d_live

    # E arm (joint + anomaly_guard=True): truncates 0, 1 once in pending_count_guard, and 4 independently in anomaly_guard!
    recipe_e = EditRecipe.pilot("joint", updates=1, prompts=1, candidates=8, times=2, anomaly_guard=True)
    res_e, cap_e = _run_step(recipe_e, use_restored=True)
    assert cap_e[base_seed + 0] == 0.0
    assert cap_e[base_seed + 1] == 0.0
    assert cap_e[base_seed + 2] == pytest.approx(raw_adv[2])
    assert cap_e[base_seed + 3] == pytest.approx(raw_adv[3])
    assert cap_e[base_seed + 4] == 0.0  # E independently truncates severe_anatomy!
    assert res_e["pending_count_guard"]["truncated_candidates"] == 2
    assert res_e["anomaly_guard"]["truncated_candidates"] == 1  # NO double-counting of candidates 0 & 1!
    assert (
        res_e["pending_count_guard"]["suppressed_positive_mass"]
        + res_e["anomaly_guard"]["suppressed_positive_mass"]
    ) == pytest.approx(raw_adv[0] + raw_adv[1] + raw_adv[4], abs=1e-5)

    # Verify direct global gradient is strictly 0 at current == old for truncated pending candidate 0!
    valid_flat = canvas.token_valid_coverage().flatten()
    prep_d = prepare_regions(restored.regions, tuple(r.seed for r in restored_rows), valid_flat, "D")
    v_probe = torch.full((1, valid_flat.numel(), 4), 0.25, requires_grad=True)
    old_probe = v_probe.detach().clone()
    _, terms_0 = _candidate_loss(
        v_probe, old_probe, old_probe, torch.full_like(v_probe, 0.8), torch.zeros_like(v_probe),
        0.5, torch.tensor([cap_d_rest[base_seed + 0]]), valid_flat.unsqueeze(0), recipe_d,
        (prep_d.masks[:1], prep_d.advantages[:1], prep_d.weights[:1], prep_d.reserved[:1]),
        return_terms=True,
    )
    if terms_0["global"] is not None:
        g_glob_0 = torch.autograd.grad(terms_0["global"], v_probe)[0].abs().sum()
        assert float(g_glob_0.item()) == 0.0

    # B (global) & C (spatial) keep their respective objectives unchanged!
    recipe_b = EditRecipe.pilot("global", updates=1, prompts=1, candidates=8, times=2)
    _, cap_b = _run_step(recipe_b, use_restored=True)
    for idx in range(8):
        assert cap_b[base_seed + idx] == pytest.approx(raw_adv[idx])
    recipe_c = EditRecipe.pilot("spatial", updates=1, prompts=1, candidates=8, times=2)
    _, cap_c = _run_step(recipe_c, use_restored=True)
    assert all(v is None for v in cap_c.values())


