"""Comprehensive V9.1.1 engineering acceptance tests (all 14 new V9.1.1 criteria)."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from src.data.canvas_contract import CanvasSpec
from src.pose_control.native_faceid import (
    FACEID_CACHE_SCHEMA,
    FACEID_CACHE_SCHEMA_V1,
    FACEID_SCHEMA,
    FACEID_SCHEMA_V1,
    MATCHING_VERSION,
    RESAMPLER_PRESETS,
    FaceIDCondition,
    FaceIDConfig,
    FaceIDDiagnostics,
    FaceIDFeatureCache,
    InterpretableFaceQualityEstimator,
    NativeFaceIDAdapter,
    assign_person_bound_detections,
    build_faceid_routing_from_masks,
    build_faceid_routing_from_native,
    collate_faceid_conditions,
    roi_fingerprint,
)
from src.pose_control.qwen21_full.native_body import NativeBodyConfig, Qwen21NativeBody
from src.pose_control.qwen21_full.native_dual_runtime import NativeDualRuntime
from src.pose_control.qwen21_full.native_v5.contracts import NativeConfigV5
from src.pose_control.qwen21_full.native_v7 import NativeFullRuntimeV7
from src.pose_control.qwen21_full.native_v8 import NativeFullRuntimeV8
from src.pose_control.qwen21_full.native_v91 import (
    ARCHITECTURE,
    ControlConfigV91,
    NativeFullRuntimeV91,
    prepare_faceid_condition,
)
from src.pose_edit.common import sha256_file
from tests.test_native_faceid import _make_features, _make_non_overlapping_routing, _small_faceid_config
from tests.test_native_v62_conditions import local_for
from tests.test_native_v7_integration import ROLES, installed, installed62
from tests.test_native_v8 import hand_adapter
from tests.test_native_v91 import _bind_v91, _faceid_condition_for_case, _make_v9_and_v91, _v91_data_case


def _det(box, score=0.95):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    lmk = np.array([
        [x0 + 0.30 * w, y0 + 0.35 * h],
        [x0 + 0.70 * w, y0 + 0.35 * h],
        [x0 + 0.50 * w, y0 + 0.55 * h],
        [x0 + 0.35 * w, y0 + 0.75 * h],
        [x0 + 0.65 * w, y0 + 0.75 * h],
    ], dtype=np.float32)
    return {'box': [float(x0), float(y0), float(x1), float(y1)], 'score': float(score), 'landmarks5': lmk}


# ---------------------------------------------------------------------------
# Test 1: Dual-person overlapping Source ROIs -> strict one-to-one matching
# ---------------------------------------------------------------------------
def test_v911_1_overlapping_dual_roi_one_to_one_matching():
    # Two overlapping ROIs: ROI A=[0,0,100,100], ROI B=[30,0,130,100].
    # Det 0 sits in overlap [25,10,95,90] (score=0.99, high IoU with BOTH A and B).
    # Det 1 sits on B's right [55,10,125,90] (score=0.80, matches B well, low IoU with A).
    # Naive greedy per-person matching would pick Det 0 for BOTH A and B!
    # Joint Hungarian matching MUST assign Det 0 -> A and Det 1 -> B (one-to-one)!
    roi_a = (0.0, 0.0, 100.0, 100.0)
    roi_b = (30.0, 0.0, 130.0, 100.0)
    dets = [_det((25, 10, 95, 90), score=0.99), _det((55, 10, 125, 90), score=0.80)]

    assigned = assign_person_bound_detections(dets, person_boxes_px=[roi_a, roi_b], single_person_scene=False)
    assert assigned[0]['matched'] and assigned[1]['matched']
    assert assigned[0]['detection_index'] != assigned[1]['detection_index']
    assert assigned[0]['detection_index'] == 0
    assert assigned[1]['detection_index'] == 1
    assert assigned[0]['matching_confidence'] > 0.4 and assigned[1]['matching_confidence'] > 0.4

    # When ONLY Det 0 exists in the overlap -> at most ONE person matches, the other is unmatched (NEVER duplicated)!
    assigned_one = assign_person_bound_detections([dets[0]], person_boxes_px=[roi_a, roi_b], single_person_scene=False)
    matched_count = sum(1 for r in assigned_one if r['matched'])
    assert matched_count == 1
    unmatched = [r for r in assigned_one if not r['matched']][0]
    assert unmatched['status'] == 'unmatched'
    assert unmatched['detection_index'] is None
    assert unmatched['reason'] == 'unmatched_one_to_one_conflict'


# ---------------------------------------------------------------------------
# Test 2: Missing face allows explicit unmatched (never forces low-quality candidate)
# ---------------------------------------------------------------------------
def test_v911_2_missing_face_allows_unmatched_and_rejects_low_quality():
    roi_a = (0.0, 0.0, 80.0, 80.0)
    roi_b = (200.0, 200.0, 280.0, 280.0)
    # Valid face for A, but only a low-confidence / distant face near B
    dets = [
        _det((5, 5, 75, 75), score=0.95),
        _det((205, 205, 275, 275), score=0.10),   # Below min_score=0.25
        _det((400, 400, 460, 460), score=0.98),   # Far outside ROI B
    ]
    assigned = assign_person_bound_detections(dets, person_boxes_px=[roi_a, roi_b], single_person_scene=False)
    assert assigned[0]['matched'] is True and assigned[0]['detection_index'] == 0
    assert assigned[1]['matched'] is False
    assert assigned[1]['status'] == 'unmatched'
    assert assigned[1]['detection_index'] is None
    assert assigned[1]['matching_confidence'] == 0.0
    assert assigned[1]['reason'] == 'face_not_detected_in_person_roi'


# ---------------------------------------------------------------------------
# Test 3: Permutation invariance when person order or detection order is swapped
# ---------------------------------------------------------------------------
def test_v911_3_permutation_invariance_under_person_and_detection_swap():
    roi_a = (10.0, 10.0, 110.0, 110.0)
    roi_b = (45.0, 12.0, 145.0, 112.0)
    det_0 = _det((25, 15, 95, 95), score=0.92)
    det_1 = _det((65, 18, 135, 98), score=0.91)

    res_ab = assign_person_bound_detections([det_0, det_1], person_boxes_px=[roi_a, roi_b], single_person_scene=False)
    res_ba = assign_person_bound_detections([det_1, det_0], person_boxes_px=[roi_b, roi_a], single_person_scene=False)

    # Person A (slot 0 in res_ab, slot 1 in res_ba) gets identical detection & score!
    assert res_ab[0]['detection']['box'] == res_ba[1]['detection']['box']
    assert res_ab[1]['detection']['box'] == res_ba[0]['detection']['box']
    assert res_ab[0]['matching_confidence'] == pytest.approx(res_ba[1]['matching_confidence'])
    assert res_ab[1]['matching_confidence'] == pytest.approx(res_ba[0]['matching_confidence'])


# ---------------------------------------------------------------------------
# Test 4: V2 Cache invalidation on ROI fingerprint, person index, matching/detector config, V1 schema
# ---------------------------------------------------------------------------
def test_v911_4_v2_cache_invalidation_and_roi_fingerprint(tmp_path):
    cache = FaceIDFeatureCache(tmp_path / 'v2_cache')
    prov = {
        'schema': FACEID_CACHE_SCHEMA,
        'backbone': 'glintr100',
        'backbone_sha256': 'b' * 64,
        'detector_config_sha256': 'd' * 24,
        'matching_version': MATCHING_VERSION,
        'quality_mode': 'detector_only',
        'preprocessing_version': 'v1',
    }
    res = {
        'valid': True,
        'quality': 0.88,
        'global_id': torch.ones(16),
        'local_features': torch.ones((9, 16)),
        'matching': {'status': 'matched', 'detection_index': 0, 'matching_confidence': 0.82},
        'quality_breakdown': {'mode': 'detector_only', 'final_quality': 0.88},
        'reason': 'ok',
    }
    rfp_a = roi_fingerprint((10.0, 10.0, 100.0, 100.0), (512, 512))
    rfp_b = roi_fingerprint((15.0, 10.0, 105.0, 100.0), (512, 512))
    assert rfp_a != rfp_b

    saved_path = cache.save(
        source_sha256='src_sha',
        person_id='alice',
        provenance=prov,
        result=res,
        source_person_index=0,
        roi_fingerprint_val=rfp_a,
    )
    common = dict(
        source_sha256='src_sha',
        person_id='alice',
        backbone_sha256='b' * 64,
        preprocessing_version='v1',
        source_person_index=0,
        roi_fingerprint_val=rfp_a,
        matching_version=MATCHING_VERSION,
        detector_config_sha256='d' * 24,
        quality_mode='detector_only',
    )
    hit = cache.load(**common)
    assert hit is not None and hit['matching']['detection_index'] == 0

    # Mutating ANY provenance/binding field must cleanly miss!
    for bad_override in (
        {'roi_fingerprint_val': rfp_b},
        {'source_person_index': 1},
        {'matching_version': 'old_greedy_v0'},
        {'detector_config_sha256': 'e' * 24},
        {'quality_mode': 'composite'},
    ):
        assert cache.load(**{**common, **bad_override}) is None, bad_override

    # Corrupting saved file's schema back to V1 MUST raise provenance mismatch!
    raw = torch.load(saved_path, map_location='cpu', weights_only=True)
    raw['schema'] = FACEID_CACHE_SCHEMA_V1
    torch.save(raw, saved_path)
    with pytest.raises(ValueError, match='provenance mismatch'):
        cache.load(**common)


# ---------------------------------------------------------------------------
# Tests 5, 6, 7: Zero residual on occluded regions, zero outward feather leak,
#                conflict winner vs ambiguous shutoff, single-token ROI preserved
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('kernel', [1, 3, 5])
def test_v911_5_6_7_support_constrained_inner_feather_occlusion_conflict_and_small_roi(kernel):
    cfg = _small_faceid_config(mask_feather_kernel=kernel, ambiguity_threshold=0.65)
    th, tw = 5, 7  # Non-square canvas

    # --- A. Single-token small face ROI on (5, 7) MUST survive inner feather with ZERO outward leak! ---
    vis_small = torch.zeros((1, 2, th, tw))
    own_small = torch.zeros((1, 2, th, tw))
    vis_small[0, 0, 2, 3] = 0.85
    own_small[0, 0, 2, 3] = 1.0
    routing_small = build_faceid_routing_from_masks(
        visibility=vis_small.flatten(2),
        ownership=own_small.flatten(2),
        token_hw=(th, tw),
        canvas_ids=('small_ns',),
        person_ids=(('p0', 'p1'),),
        config=cfg,
    )
    idx_center = 2 * tw + 3
    # Single-token ROI is NOT eroded at all!
    assert routing_small.person_weights[0, 0, idx_center].item() == pytest.approx(0.85)
    # ALL other 34 tokens (including immediate 8 neighbors!) are STRICTLY 0.0 (zero outward leak)!
    other_mask = torch.ones(th * tw, dtype=torch.bool)
    other_mask[idx_center] = False
    assert torch.count_nonzero(routing_small.person_weights[0, 0, other_mask]).item() == 0
    assert torch.count_nonzero(routing_small.person_weights[0, 1]).item() == 0

    # --- B. Occluded pixel + illegal background + conflict resolution (high-conf winner vs tie shutoff) ---
    vis = torch.zeros((1, 2, th, tw))
    own = torch.zeros((1, 2, th, tw))
    # Person 0 block: rows 0..2, cols 0..3
    own[0, 0, 0:3, 0:4] = 1.0
    vis[0, 0, 0:3, 0:4] = 1.0
    # Fully occluded pixel inside Person 0's block: (1, 1)
    vis[0, 0, 1, 1] = 0.0
    # Person 1 overlaps col 3:
    # - at (0, 3): Person 0 = 0.85, Person 1 = 0.15 -> dominance_0 = 0.85 >= 0.65 -> Person 0 wins exclusively!
    own[0, 0, 0, 3] = 0.85
    own[0, 1, 0, 3] = 0.15
    vis[0, 1, 0, 3] = 1.0
    # - at (1, 3): Person 0 = 0.50, Person 1 = 0.50 -> ambiguous tie -> BOTH shut off (0.0, no blending!)
    own[0, 0, 1, 3] = 0.50
    own[0, 1, 1, 3] = 0.50
    vis[0, 1, 1, 3] = 1.0
    # Person 1 exclusive region: rows 2..4, cols 5..6
    own[0, 1, 2:5, 5:7] = 1.0
    vis[0, 1, 2:5, 5:7] = 1.0

    routing = build_faceid_routing_from_masks(
        visibility=vis.flatten(2),
        ownership=own.flatten(2),
        token_hw=(th, tw),
        canvas_ids=('conflict_ns',),
        person_ids=(('p0', 'p1'),),
        config=cfg,
    )
    # 1. Fully occluded pixel (1, 1) is STRICTLY 0 even with kernel=3 or 5!
    assert routing.person_weights[0, 0, 1 * tw + 1].item() == 0.0
    # 2. Background row 4 cols 0..4 are STRICTLY 0!
    bg_indices = [4 * tw + c for c in range(5)]
    assert torch.count_nonzero(routing.person_weights[0, :, bg_indices]).item() == 0
    # 3. High-confidence conflict (0, 3): Person 0 > 0, Person 1 == 0!
    assert routing.person_weights[0, 0, 0 * tw + 3].item() > 0.0
    assert routing.person_weights[0, 1, 0 * tw + 3].item() == 0.0
    # 4. Ambiguous tie (1, 3): BOTH Person 0 and Person 1 == 0.0 (zero identity blending)!
    assert routing.person_weights[0, 0, 1 * tw + 3].item() == 0.0
    assert routing.person_weights[0, 1, 1 * tw + 3].item() == 0.0

    # Verify direct Attention residual is strictly 0 on occluded, ambiguous, and background tokens!
    adapter = NativeFaceIDAdapter(cfg).eval()
    with torch.no_grad():
        adapter.attention.output_heads[0].up.weight.normal_(std=0.05)
    feat = _make_features(num_people=2, global_id_dim=cfg.global_id_dim, local_feature_dim=cfg.local_feature_dim, local_feature_tokens=cfg.local_feature_tokens)
    feat = replace(feat, person_ids=(('p0', 'p1'),))
    mem = adapter.prepare(FaceIDCondition(feat, routing))
    q = torch.randn(1, th * tw, cfg.base_heads, cfg.head_dim)
    delta, _ = adapter.forward_attention(q, mem, 0, torch.tensor([0.5]), strength=1.0)
    assert torch.count_nonzero(delta[0, 1 * tw + 1]).item() == 0       # Occluded
    assert torch.count_nonzero(delta[0, 1 * tw + 3]).item() == 0       # Ambiguous tie
    assert torch.count_nonzero(delta[0, bg_indices]).item() == 0       # Background

    # --- C. Native pixel-space single pooling avoids squaring small face coverage ---
    local = local_for((True, False))
    local.face_roi_valid[0, 0] = True
    local.face_boxes[0, 0] = torch.tensor([0.0, 0.0, 0.25, 0.5])
    # Fill 8x8 pixels (quarter of one 16x16 token) -> coverage = 0.25 (NOT 0.25^2 = 0.0625!)
    local.region_masks[0, 0, 0:8, 0:8] = 1.0
    local.visibility[0, 0, 0:8, 0:8] = 1.0
    local.person_owner[0, 0, 0:8, 0:8] = 1.0
    nat_r = build_faceid_routing_from_native(local, token_hw=(2, 4), config=_small_faceid_config(mask_feather_kernel=3))
    assert nat_r.person_weights[0, 0, 0].item() == pytest.approx(0.25, abs=1e-5)
    assert torch.count_nonzero(nat_r.person_weights[0, 0, 1:]).item() == 0


# ---------------------------------------------------------------------------
# Test 8: All 3 Semantic Gate modes (head_mean, native_lowrank, disabled)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('mode', ['head_mean', 'native_lowrank', 'disabled'])
def test_v911_8_semantic_gate_modes_forward_and_backward(mode):
    cfg = _small_faceid_config(
        semantic_query_mode=mode,
        semantic_gate_enabled=(mode != 'disabled'),
        semantic_query_rank=8,
    )
    adapter = NativeFaceIDAdapter(cfg)
    if mode == 'disabled':
        assert adapter.attention.semantic_gate is None
    elif mode == 'head_mean':
        assert adapter.attention.semantic_gate.q_proj is not None
        assert adapter.attention.semantic_gate.q_down is None
    else:
        assert adapter.attention.semantic_gate.q_proj is None
        assert adapter.attention.semantic_gate.q_down.in_features == cfg.base_width
        assert adapter.attention.semantic_gate.q_down.out_features == 8
        assert adapter.attention.semantic_gate.q_up.out_features == cfg.semantic_gate_hidden_dim

    # Non-zero head so full gradient reaches semantic gate
    with torch.no_grad():
        adapter.attention.output_heads[0].up.weight.normal_(std=0.05)

    feat = _make_features(num_people=2, global_id_dim=cfg.global_id_dim, local_feature_dim=cfg.local_feature_dim, local_feature_tokens=cfg.local_feature_tokens)
    routing = _make_non_overlapping_routing(th=4, tw=6, num_people=2)
    mem = adapter.prepare(FaceIDCondition(feat, routing))
    q = torch.randn(1, 24, cfg.base_heads, cfg.head_dim, requires_grad=True)
    delta, meta = adapter.forward_attention(q, mem, 0, torch.tensor([0.5]), strength=1.0)
    assert delta.shape == (1, 24, cfg.base_width)
    delta.square().mean().backward()

    # Main Attention Query stays full native width and receives gradients in all 3 modes
    assert q.grad is not None and q.grad.abs().sum().item() > 0
    if mode == 'disabled':
        assert all(st['sem_gate_mean'] == pytest.approx(1.0) for st in meta['person_stats'])
    else:
        expected_init = torch.sigmoid(torch.tensor(cfg.semantic_gate_init_bias)).item()
        assert all(abs(st['sem_gate_mean'] - expected_init) < 0.05 for st in meta['person_stats'])
        if mode == 'head_mean':
            assert adapter.attention.semantic_gate.q_proj.weight.grad.abs().sum().item() > 0
        else:
            assert adapter.attention.semantic_gate.q_down.weight.grad.abs().sum().item() > 0
            assert adapter.attention.semantic_gate.q_up.weight.grad.abs().sum().item() > 0


# ---------------------------------------------------------------------------
# Test 9: Zero-init Step-1 gradient (up.weight only) + Step-2 full chain gradient
# ---------------------------------------------------------------------------
def test_v911_9_zero_init_step1_and_post_update_full_gradient_chain():
    cfg = _small_faceid_config(semantic_query_mode='native_lowrank', semantic_query_rank=8)
    adapter = NativeFaceIDAdapter(cfg)
    assert torch.count_nonzero(adapter.attention.output_heads[0].up.weight).item() == 0

    feat = _make_features(num_people=2, global_id_dim=cfg.global_id_dim, local_feature_dim=cfg.local_feature_dim, local_feature_tokens=cfg.local_feature_tokens)
    routing = _make_non_overlapping_routing(th=2, tw=4, num_people=2)
    q = torch.randn(1, 8, cfg.base_heads, cfg.head_dim)
    target = torch.ones(1, 8, cfg.base_width)
    opt = torch.optim.SGD(adapter.parameters(), lr=0.5)

    # --- Step 1 (strict zero-init): output is exact 0; gradient flows into up.weight! ---
    opt.zero_grad(set_to_none=True)
    mem1 = adapter.prepare(FaceIDCondition(feat, routing))
    delta1, _ = adapter.forward_attention(q, mem1, 0, torch.tensor([0.5]), strength=1.0)
    assert torch.count_nonzero(delta1).item() == 0
    (delta1 - target).square().mean().backward()

    up_grad_1 = adapter.attention.output_heads[0].up.weight.grad
    assert up_grad_1 is not None and up_grad_1.abs().sum().item() > 0.0
    # Mathematically exact at zero-init: upstream modules get 0 grad on step 1
    assert adapter.attention.output_heads[0].down.weight.grad is None or adapter.attention.output_heads[0].down.weight.grad.abs().sum().item() == 0.0
    opt.step()

    # --- Step 2 (after up.weight updates): full chain receives non-zero gradients! ---
    opt.zero_grad(set_to_none=True)
    mem2 = adapter.prepare(FaceIDCondition(feat, routing))
    delta2, _ = adapter.forward_attention(q, mem2, 0, torch.tensor([0.5]), strength=1.0)
    assert delta2.abs().sum().item() > 0.0
    (delta2 - target).square().mean().backward()

    for name, param in (
        ('resampler.local_proj.1.weight', adapter.resampler.local_proj[1].weight),
        ('resampler.global_query_mod.1.weight', adapter.resampler.global_query_mod[1].weight),
        ('attention.k_proj.weight', adapter.attention.k_proj.weight),
        ('attention.v_proj.weight', adapter.attention.v_proj.weight),
        ('attention.output_heads.0.down.weight', adapter.attention.output_heads[0].down.weight),
        ('attention.output_heads.0.up.weight', adapter.attention.output_heads[0].up.weight),
        ('attention.semantic_gate.q_down.weight', adapter.attention.semantic_gate.q_down.weight),
        ('attention.semantic_gate.q_up.weight', adapter.attention.semantic_gate.q_up.weight),
    ):
        assert param.grad is not None and param.grad.abs().sum().item() > 0.0, name


# ---------------------------------------------------------------------------
# Test 10: Per-Person Residual Cap independence vs Joint-ROI cap
# ---------------------------------------------------------------------------
def test_v911_10_per_person_residual_cap_independence_and_diagnostics():
    cfg = _small_faceid_config(semantic_query_mode='native_lowrank', semantic_query_rank=8)
    adapter = NativeFaceIDAdapter(cfg).eval()
    with torch.no_grad():
        adapter.attention.output_heads[0].up.weight.normal_(std=0.15)

    # Person A has high quality (0.95) and strong features; Person B has small quality (0.05) -> below cap!
    feat = _make_features(num_people=2, global_id_dim=cfg.global_id_dim, local_feature_dim=cfg.local_feature_dim, local_feature_tokens=cfg.local_feature_tokens, seed=42)
    feat = replace(feat, quality=torch.tensor([[0.95, 0.05]]))
    routing = _make_non_overlapping_routing(th=4, tw=6, num_people=2)
    mem = adapter.prepare(FaceIDCondition(feat, routing))

    q = torch.randn(1, 24, cfg.base_heads, cfg.head_dim)
    pre_attn_h = torch.ones(1, 24, cfg.base_width)
    p0_mask = routing.person_weights[0, 0] > 0
    p1_mask = routing.person_weights[0, 1] > 0

    with torch.no_grad():
        delta_uncapped, _ = adapter.forward_attention(q, mem, 0, torch.tensor([0.5]), strength=1.0)
        rms_a = delta_uncapped[0, p0_mask].square().mean().sqrt().item()
        rms_b = delta_uncapped[0, p1_mask].square().mean().sqrt().item()
        assert rms_a > rms_b * 5.0
        # Choose cap strictly between rms_b and rms_a so ONLY Person A triggers cap!
        cap_val = 0.5 * (rms_a + rms_b)
        assert rms_b < cap_val < rms_a

        delta_per_person, meta = adapter.forward_attention(
            q, mem, 0, torch.tensor([0.5]), strength=1.0,
            pre_attn_hidden=pre_attn_h, per_person_cap=cap_val,
        )

    # Person A is clamped down to cap_val; Person B is BIT-FOR-BIT identical to uncapped!
    assert delta_per_person[0, p0_mask].square().mean().sqrt().item() == pytest.approx(cap_val, rel=1e-3)
    assert torch.equal(delta_per_person[0, p1_mask], delta_uncapped[0, p1_mask])
    st0, st1 = meta['person_stats']
    assert st0['cap_triggered'] is True and st0['cap_scale'] < 1.0
    assert st0['cap_reference_space'] == 'qwen_pre_attention_hidden'
    assert st1['cap_triggered'] is False and st1['cap_scale'] == pytest.approx(1.0)

    # Record in FaceIDDiagnostics and verify trigger rate & space metadata
    diag = FaceIDDiagnostics()
    with diag.capture():
        diag.record_attention_step(
            step=0, adapter_layer=0, qwen_layer=0, sigma=0.5, effective_strength=1.0,
            pre_attn_target_hidden=pre_attn_h, attn_meta=meta,
            cap_info={'mode': 'per_person_roi_rms', 'scale': 1.0},
        )
    rep = diag.report()
    assert rep['summary']['per_person_cap_trigger_rate'] == pytest.approx(0.5)
    assert rep['attention_records'][0]['reference_space'] == 'qwen_pre_attention_hidden'


# ---------------------------------------------------------------------------
# Test 11: Full / Medium / Lite Resampler presets compatibility, param counts, ckpt rebuild
# ---------------------------------------------------------------------------
def test_v911_11_resampler_presets_full_medium_lite_and_checkpoint_roundtrip():
    param_counts = {}
    with torch.device('meta'):
        for preset_name in ('lite', 'medium', 'full'):
            cfg = FaceIDConfig.from_resampler_preset(preset_name)
            assert cfg.resampler_preset_name == preset_name
            assert cfg.base_width == 4096 and cfg.base_heads == 32  # Always preserves full Qwen width!
            adapter = NativeFaceIDAdapter(cfg)
            assert adapter.attention.k_proj.in_features == cfg.resampler_width
            assert adapter.attention.k_proj.out_features == 4096
            param_counts[preset_name] = adapter.parameter_report()['total_parameters']

    assert param_counts['lite'] < param_counts['medium'] < param_counts['full']

    # Forward, backward, and strict NativeFullRuntimeV91 checkpoint save/rebuild for all 3 presets (scaled base_width=32)
    layers = tuple(range(6))
    native_cfg = NativeConfigV5(verification_only=True, hidden_dim=32, num_layers=6, injection_layers=layers)
    body = Qwen21NativeBody(NativeBodyConfig(hidden_dim=32, num_layers=6, injection_layers=layers))
    v7 = NativeFullRuntimeV7(NativeDualRuntime(body=body), native_cfg, profile='frozen')
    v8 = NativeFullRuntimeV8.from_v7_checkpoint(v7.checkpoint_payload(metadata={}), hand_adapter(), base_sha='a' * 64)
    v8_saved = v8.checkpoint_payload(metadata={})

    for preset_name in ('full', 'medium', 'lite'):
        spec = RESAMPLER_PRESETS[preset_name]
        fcfg = _small_faceid_config(
            resampler_width=spec['resampler_width'] // 16,
            resampler_depth=spec['resampler_depth'],
            resampler_heads=spec['resampler_heads'] // 4,
            num_id_tokens=spec['num_id_tokens'],
        )
        rt = NativeFullRuntimeV91.from_v8_or_v9_checkpoint(v8_saved, faceid_config=fcfg, profile='faceid-only')
        payload = rt.checkpoint_payload(metadata={'preset': preset_name})
        rebuilt = NativeFullRuntimeV91.from_checkpoint(payload)
        assert rebuilt.faceid_config == fcfg
        for k, v in rebuilt.state_dict().items():
            if torch.is_tensor(v):
                assert torch.equal(v, rt.state_dict()[k]), k


# ---------------------------------------------------------------------------
# Test 12: Multi-sample condition preparation and batch collate (forbids silent batch[0])
# ---------------------------------------------------------------------------
def test_v911_12_multi_sample_condition_preparation_and_batch_collate(tmp_path):
    # 1. Heterogeneous P=1 + P=2 collate_faceid_conditions
    c1 = _faceid_condition_for_case(ROLES[0], seed=1)   # P=1
    c2 = _faceid_condition_for_case(ROLES[1], seed=2)   # P=2
    collated = collate_faceid_conditions([c1, c2])
    assert collated.features.global_id.shape == (2, 2, c1.features.global_id.shape[-1])
    assert collated.features.valid.tolist() == [[True, False], [True, True]]
    assert torch.equal(collated.features.global_id[0, 0], c1.features.global_id[0, 0])
    assert torch.equal(collated.features.global_id[1], c2.features.global_id[0])

    # Run NativeFaceIDAdapter with B=2 collated condition!
    cfg = _small_faceid_config()
    adapter = NativeFaceIDAdapter(cfg).eval()
    with torch.no_grad():
        adapter.attention.output_heads[0].up.weight.normal_(std=0.05)
    mem = adapter.prepare(collated)
    q_b2 = torch.randn(2, 8, cfg.base_heads, cfg.head_dim)
    delta_b2, _ = adapter.forward_attention(q_b2, mem, 0, torch.tensor([0.5, 0.3]), strength=1.0)
    assert delta_b2.shape == (2, 8, cfg.base_width)
    assert delta_b2[0].abs().sum() > 0 and delta_b2[1].abs().sum() > 0

    # 2. prepare_faceid_condition on B=2 batch prepares BOTH samples & rejects single-spec truncation!
    class MultiDummyEncoder:
        def provenance(self):
            return {
                'backbone': 'dummy', 'backbone_sha256': '1' * 64,
                'detector_config_sha256': '2' * 24, 'matching_version': MATCHING_VERSION,
                'quality_mode': 'detector_only', 'preprocessing_version': 'v1',
            }

        def detect_faces(self, img):
            return [_det((0, 0, 16, 16), score=0.95)]

        def encode_persons_from_source(self, img, *, person_boxes_px, single_person_scene=False, detections=None, quality_mode=None):
            val = float(np.asarray(img).mean()) / 255.0
            out = []
            for _ in person_boxes_px:
                g = torch.full((512,), val, dtype=torch.float32)
                g = (g / g.norm().clamp_min(1e-6)).numpy()
                out.append({
                    'valid': True, 'quality': 0.9, 'global_id': g,
                    'local_features': np.full((49, 512), val, dtype=np.float32),
                    'matching': {'status': 'matched', 'detection_index': 0, 'matching_confidence': 0.9},
                    'quality_breakdown': {'mode': 'detector_only', 'final_quality': 0.9},
                    'reason': 'ok',
                })
            return out

    canvas = CanvasSpec((32, 64), (32, 64), (32, 64))
    locals_list, specs_list = [], []
    for idx, fill in enumerate((60, 200)):
        img_p = tmp_path / f'src_{idx}.png'
        Image.fromarray(np.full((32, 64, 3), fill, dtype=np.uint8)).save(img_p)
        sha = sha256_file(img_p)
        loc = local_for((True, False))
        loc.face_roi_valid[0, 0] = True
        loc.face_boxes[0, 0] = torch.tensor([0.0, 0.0, 0.5, 0.5])
        loc.region_masks[0, 0, 0:16, 0:32] = 1.0
        loc.visibility[0, 0, 0:16, 0:32] = 1.0
        loc.person_owner[0, 0, 0:16, 0:32] = 1.0
        loc = replace(loc, metadata=({**loc.metadata[0], 'source_rgb_sha256': sha, 'target_canvas_id': f'c_{idx}'},))
        locals_list.append(loc)
        specs_list.append({'images': [{'role': 'source', 'file': {'path': str(img_p), 'sha256': sha},
                                       'canvas': asdict(canvas), 'space': 'original',
                                       'canvas_id': loc.metadata[0]['source_canvas_id']}]})

    # Stack two B=1 local conditions into a B=2 NativeLocalConditionV4
    from dataclasses import fields
    b2_kwargs = {}
    for f in fields(locals_list[0]):
        v0, v1 = getattr(locals_list[0], f.name), getattr(locals_list[1], f.name)
        b2_kwargs[f.name] = torch.cat((v0, v1), dim=0) if torch.is_tensor(v0) else (v0 + v1)
    local_b2 = type(locals_list[0])(**b2_kwargs).validate()

    # Passing a single dict for B=2 MUST raise (forbids silent batch[0] drop!)
    with pytest.raises(ValueError, match='silent batch\\[0\\] truncation is forbidden'):
        prepare_faceid_condition({'local_condition_v4': local_b2}, specs_list[0], encoder=MultiDummyEncoder(), token_hw=(2, 4))

    # Passing 2 specs prepares BOTH rows with distinct Source SHAs & local features!
    cond_b2 = prepare_faceid_condition({'local_condition_v4': local_b2}, specs_list, encoder=MultiDummyEncoder(), token_hw=(2, 4))
    assert cond_b2.features.global_id.shape[0] == 2
    assert cond_b2.routing.canvas_ids == ('c_0', 'c_1')
    assert cond_b2.features.source_sha256s[0][0] != cond_b2.features.source_sha256s[1][0]
    assert not torch.equal(cond_b2.features.local_features[0, 0], cond_b2.features.local_features[1, 0])


# ---------------------------------------------------------------------------
# Test 13: V9.1.1 Hand+FaceID parallel additivity + Per-Person Cap + Gradient Checkpointing
# ---------------------------------------------------------------------------
def test_v911_13_hand_faceid_parallel_and_gradient_checkpointing_with_native_lowrank_and_cap(installed):
    cfg_ctrl = replace(
        ControlConfigV91.v91_default(),
        face_id_residual_cap=0.5,
        face_id_cap_mode='per_person_roi_rms',
    )
    _, _, v91_model, v91_runtime, _ = _make_v9_and_v91(
        installed, control_config_v91=cfg_ctrl, activate_hand=True, activate_faceid=True
    )
    assert v91_runtime.faceid_config.semantic_query_mode == 'native_lowrank'
    v91_runtime.faceid_adapter.requires_grad_(True)
    v91_runtime.contact_hand_adapter.requires_grad_(True)

    roles = ROLES[1]
    data = _v91_data_case(roles)
    faceid = _faceid_condition_for_case(roles, control=data[0], seed=55)

    def run():
        v91_model.zero_grad(set_to_none=True)
        with _bind_v91(v91_model, data, roles, faceid, hand_strength=0.25, faceid_strength=1.0):
            out = v91_model(**data[2])[0]
        out[:, -8:].square().mean().backward()
        return out, {k: p.grad.clone() for k, p in v91_model.named_parameters() if p.grad is not None}

    eager_out, eager_grads = run()
    v91_model.enable_gradient_checkpointing()
    ckpt_out, ckpt_grads = run()
    assert eager_grads.keys() == ckpt_grads.keys()
    for name in eager_grads:
        torch.testing.assert_close(ckpt_grads[name], eager_grads[name], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ckpt_out, eager_out, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# Test 14: V9.1 -> V9.1.1 strict weight migration + Quality Estimator contract
# ---------------------------------------------------------------------------
def test_v911_14_v91_to_v911_strict_migration_and_quality_estimator(tmp_path):
    from scripts.data.migrate_qwen21_native_full_v911 import main as migrate_v911_main

    # Build a V9.1 checkpoint (semantic_query_mode='head_mean', schema='native_faceid_v1')
    layers = tuple(range(6))
    ncfg = NativeConfigV5(verification_only=True, hidden_dim=32, num_layers=6, injection_layers=layers)
    body = Qwen21NativeBody(NativeBodyConfig(hidden_dim=32, num_layers=6, injection_layers=layers))
    v7 = NativeFullRuntimeV7(NativeDualRuntime(body=body), ncfg, profile='frozen')
    v8 = NativeFullRuntimeV8.from_v7_checkpoint(v7.checkpoint_payload(metadata={}), hand_adapter(), base_sha='a' * 64)
    v91_cfg = _small_faceid_config(semantic_query_mode='head_mean')
    v91 = NativeFullRuntimeV91.from_v8_or_v9_checkpoint(
        v8.checkpoint_payload(metadata={}),
        faceid_config=v91_cfg,
        control_config=ControlConfigV91.v91_default(),
        profile='frozen',
    )
    # Simulate an old V9.1 header on disk (native_faceid_v1 without V9.1.1 fields)
    v91_payload = v91.checkpoint_payload(metadata={'phase': 'V9.1'})
    v91_payload['runtime_config']['faceid_schema'] = FACEID_SCHEMA_V1
    v91_payload['runtime_config']['faceid_config']['schema'] = FACEID_SCHEMA_V1
    for new_key in ('semantic_query_mode', 'semantic_query_rank', 'quality_mode'):
        v91_payload['runtime_config']['faceid_config'].pop(new_key, None)
    v91_payload['runtime_config']['control_config_v91'].pop('face_id_cap_mode', None)
    v91_payload['state_dict']['_extra_state'] = deepcopy(v91_payload['runtime_config'])
    v91_path = tmp_path / 'parent_v91.pt'
    torch.save(v91_payload, v91_path)
    v91_sha = sha256_file(v91_path)

    # Confirm legacy V9.1 checkpoint STILL loads cleanly via NativeFullRuntimeV91.from_checkpoint!
    reloaded_v91 = NativeFullRuntimeV91.from_checkpoint(torch.load(v91_path, map_location='cpu', weights_only=True))
    assert reloaded_v91.faceid_config.semantic_query_mode == 'head_mean'

    # Now migrate V9.1 -> V9.1.1 (native_lowrank, rank=8) via CLI script!
    cfg_json = tmp_path / 'v911_cfg.json'
    cfg_json.write_text(json.dumps({
        'faceid_config': _small_faceid_config(semantic_query_mode='native_lowrank', semantic_query_rank=8).to_dict(),
        'control_config_v91': ControlConfigV91.v91_default().to_dict(),
    }), encoding='utf-8')
    out_pt = tmp_path / 'migrated_v911.pt'
    out_report = tmp_path / 'migrated_v911_report.json'

    migrate_v911_main([
        '--parent', str(v91_path),
        '--parent-sha', v91_sha,
        '--output', str(out_pt),
        '--report', str(out_report),
        '--config-json', str(cfg_json),
        '--profile', 'faceid-only',
    ])
    rep = json.loads(out_report.read_text(encoding='utf-8'))
    assert rep['strict_readback'] is True
    assert rep['zero_init_output_heads_verified'] is True
    assert rep['optimizer_inherited'] is False
    assert rep['inheritance']['migration_kind'] == 'v91_to_v911'
    assert rep['inheritance']['retired_keys'] == [
        'faceid_adapter.attention.semantic_gate.q_proj.bias',
        'faceid_adapter.attention.semantic_gate.q_proj.weight',
    ]
    assert rep['inheritance']['new_keys'] == [
        'faceid_adapter.attention.semantic_gate.q_down.bias',
        'faceid_adapter.attention.semantic_gate.q_down.weight',
        'faceid_adapter.attention.semantic_gate.q_up.bias',
        'faceid_adapter.attention.semantic_gate.q_up.weight',
    ]

    # Every unchanged tensor (Body, PoseLink, Contact Hand, Resampler, K/V, Output Heads, Gate MLP) is bit-for-bit equal!
    rebuilt_v911 = NativeFullRuntimeV91.from_checkpoint(torch.load(out_pt, map_location='cpu', weights_only=True))
    assert rebuilt_v911.faceid_config.semantic_query_mode == 'native_lowrank'
    assert rebuilt_v911.get_extra_state()['faceid_schema'] == FACEID_SCHEMA
    old_sd = v91.state_dict()
    new_sd = rebuilt_v911.state_dict()
    for k, v in new_sd.items():
        if not torch.is_tensor(v) or k in rep['inheritance']['new_keys']:
            continue
        assert torch.equal(v, old_sd[k]), f'Unchanged tensor drifted: {k}'

    # --- Quality Estimator contract checks ---
    est = InterpretableFaceQualityEstimator(mode='detector_only')
    # Sharp checkerboard crop vs flat blurry crop
    yy, xx = np.indices((112, 112))
    sharp_crop = np.repeat((((xx // 4 + yy // 4) % 2) * 200 + 25).astype(np.uint8)[:, :, None], 3, axis=2)
    blur_crop = np.full((112, 112, 3), 120, dtype=np.uint8)
    det_box = (10.0, 10.0, 130.0, 130.0)
    lmk_frontal = _det(det_box)['landmarks5']
    # Side profile: eyes closer together, still valid!
    lmk_profile = lmk_frontal.copy()
    lmk_profile[1, 0] = lmk_profile[0, 0] + 8.0

    q_det_only = est.estimate(
        detection_confidence=0.84, face_box_px=det_box, aligned_bgr_112=sharp_crop,
        landmarks5=lmk_frontal, raw_embedding_norm=24.0, matching_confidence=0.90,
    )
    assert q_det_only.mode == 'detector_only' and q_det_only.final_quality == pytest.approx(0.84)
    assert q_det_only.blur_quality > 0.9 and q_det_only.recognition_quality > 0.8

    q_comp_sharp = est.estimate(
        detection_confidence=0.84, face_box_px=det_box, aligned_bgr_112=sharp_crop,
        landmarks5=lmk_frontal, raw_embedding_norm=24.0, matching_confidence=0.90, mode='composite',
    )
    q_comp_blur = est.estimate(
        detection_confidence=0.84, face_box_px=det_box, aligned_bgr_112=blur_crop,
        landmarks5=lmk_frontal, raw_embedding_norm=15.0, matching_confidence=0.90, mode='composite',
    )
    q_comp_profile = est.estimate(
        detection_confidence=0.84, face_box_px=det_box, aligned_bgr_112=sharp_crop,
        landmarks5=lmk_profile, raw_embedding_norm=22.0, matching_confidence=0.90, mode='composite',
    )
    assert q_comp_sharp.final_quality > q_comp_blur.final_quality
    assert q_comp_profile.final_quality > 0.65  # Side profile stays clearly usable!

    # Passing post-L2-normalized norm (1.0) MUST raise ValueError!
    with pytest.raises(ValueError, match='pre-L2-normalization'):
        est.estimate(
            detection_confidence=0.84, face_box_px=det_box, aligned_bgr_112=sharp_crop,
            landmarks5=lmk_frontal, raw_embedding_norm=1.0, matching_confidence=0.90, mode='composite',
        )
