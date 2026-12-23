"""Unit and contract tests for standalone src/pose_control/native_faceid."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.pose_control.native_faceid import (
    FaceIDCondition,
    FaceIDConfig,
    FaceIDDiagnostics,
    FaceIDFeatureCache,
    FaceIDRouting,
    IdentityResampler,
    LowRankResidualHead,
    NativeFaceIDAdapter,
    SemanticActivationGate,
    SourceFaceFeatures,
    bind_faceid_condition,
    build_faceid_routing_from_masks,
    build_faceid_routing_from_native,
    install_faceid_adapter,
    select_person_bound_detection,
)
from tests.test_native_v62_conditions import local_for
from tests.test_native_v7_integration import installed, installed62


def _small_faceid_config(**overrides) -> FaceIDConfig:
    defaults = dict(
        global_id_dim=16,
        local_feature_dim=16,
        local_feature_tokens=9,
        num_id_tokens=8,
        num_global_context_tokens=2,
        resampler_width=32,
        resampler_depth=2,
        resampler_heads=4,
        base_width=32,
        base_heads=2,
        layers=(0, 3),
        output_rank=8,
        share_kv_across_layers=True,
        semantic_gate_enabled=True,
        semantic_gate_hidden_dim=16,
        semantic_gate_init_bias=2.5,
        mask_feather_kernel=1,
    )
    defaults.update(overrides)
    return FaceIDConfig(**defaults)


def _make_features(
    *,
    num_people: int = 2,
    global_id_dim: int = 16,
    local_feature_dim: int = 16,
    local_feature_tokens: int = 9,
    valid: tuple[bool, ...] | None = None,
    seed: int = 7,
) -> SourceFaceFeatures:
    g = torch.Generator().manual_seed(seed)
    global_id = torch.randn((1, num_people, global_id_dim), generator=g)
    global_id = global_id / global_id.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    local_feat = torch.randn((1, num_people, local_feature_tokens, local_feature_dim), generator=g) * 0.5
    v = torch.tensor([list(valid if valid is not None else (True,) * num_people)], dtype=torch.bool)
    q = torch.where(v, torch.full((1, num_people), 0.9), torch.zeros((1, num_people)))
    return SourceFaceFeatures(
        global_id=global_id,
        local_features=local_feat,
        valid=v,
        quality=q,
        person_ids=(tuple(f'person_{i}' for i in range(num_people)),),
        source_sha256s=(tuple('s' * 64 for _ in range(num_people)),),
        metadata=({'backbone': 'glintr100_test', 'backbone_sha256': '0' * 64, 'preprocessing_version': 'test_v1'},),
    ).validate()


def _make_non_overlapping_routing(th: int = 4, tw: int = 6, *, num_people: int = 2) -> FaceIDRouting:
    masks = torch.zeros((1, num_people, th, tw), dtype=torch.float32)
    masks[0, 0, 0:2, 0:2] = 1.0
    if num_people > 1:
        masks[0, 1, 2:4, 4:6] = 1.0
    flat = masks.flatten(2)
    return build_faceid_routing_from_masks(
        visibility=flat,
        ownership=flat,
        token_hw=(th, tw),
        canvas_ids=('canvas_0',),
        person_ids=(tuple(f'person_{i}' for i in range(num_people)),),
        config=_small_faceid_config(mask_feather_kernel=1),
    )


def test_faceid_config_and_contracts_roundtrip():
    cfg = FaceIDConfig()
    assert FaceIDConfig.from_dict(cfg.to_dict()) == cfg
    assert cfg.layers == (3, 7, 11, 15, 19, 23, 27, 31)
    assert cfg.base_width == 4096 and cfg.base_heads == 32 and cfg.head_dim == 128
    # Verify legacy V9.1 config JSON parses cleanly as head_mean, and V9.1.1 JSON matches default native_lowrank
    raw_v91 = json.loads(Path('configs/native_v91_faceid.json').read_text(encoding='utf-8'))
    cfg_v91 = FaceIDConfig.from_dict(raw_v91['faceid_config'])
    assert cfg_v91.semantic_query_mode == 'head_mean'
    raw_v911 = json.loads(Path('configs/native_v911_faceid.json').read_text(encoding='utf-8'))
    assert FaceIDConfig.from_dict(raw_v911['faceid_config']) == cfg
    with pytest.raises(ValueError, match='divisible'):
        FaceIDConfig(base_width=4096, base_heads=30)


def test_person_bound_detection_forbids_largest_face_fallback_in_dual_scene():
    # Two detected faces: big face at left [0,0,80,80], small face at right [100,10,140,50].
    detections = [
        {'box': [0.0, 0.0, 80.0, 80.0], 'landmarks5': np.zeros((5, 2), dtype=np.float32), 'score': 0.99},
        {'box': [100.0, 10.0, 140.0, 50.0], 'landmarks5': np.ones((5, 2), dtype=np.float32), 'score': 0.90},
    ]
    # Dual scene with NO person box -> MUST raise (NEVER fallback to largest face!).
    with pytest.raises(ValueError, match='largest-face fallback is forbidden'):
        select_person_bound_detection(detections, person_box_px=None, single_person_scene=False)
    # Single scene with 1 detection -> binds cleanly; with 2 ambiguous detections -> returns None
    assert select_person_bound_detection([detections[0]], person_box_px=None, single_person_scene=True) is detections[0]
    assert select_person_bound_detection(detections, person_box_px=None, single_person_scene=True) is None
    # Person B's box on right -> binds to right face, NOT the bigger left face!
    pick_b = select_person_bound_detection(detections, person_box_px=(95.0, 5.0, 145.0, 55.0), single_person_scene=False)
    assert pick_b is not None and pick_b['box'][0] == pytest.approx(100.0)
    # Person B's box in empty region -> returns None (NEVER substitutes Person A's face!).
    miss_b = select_person_bound_detection(detections, person_box_px=(200.0, 200.0, 260.0, 260.0), single_person_scene=False)
    assert miss_b is None


def test_feature_cache_provenance_roundtrip_and_mismatch(tmp_path):
    cache = FaceIDFeatureCache(tmp_path / 'faceid_cache')
    prov = {
        'backbone': 'glintr100',
        'backbone_sha256': '0' * 64,
        'preprocessing_version': 'test_v1',
    }
    res = {
        'valid': True,
        'quality': 0.92,
        'global_id': torch.ones(16, dtype=torch.float32),
        'local_features': torch.full((9, 16), 0.25, dtype=torch.float32),
        'reason': 'ok',
    }
    path = cache.save(source_sha256='abc123', person_id='person_0', provenance=prov, result=res)
    assert path.exists()
    loaded = cache.load(
        source_sha256='abc123',
        person_id='person_0',
        backbone_sha256='0' * 64,
        preprocessing_version='test_v1',
    )
    assert loaded is not None
    assert torch.equal(loaded['global_id'], res['global_id'])
    assert torch.equal(loaded['local_features'], res['local_features'])
    assert loaded['valid'] is True
    # Different backbone SHA -> cache miss (returns None)
    assert cache.load(
        source_sha256='abc123',
        person_id='person_0',
        backbone_sha256='f' * 64,
        preprocessing_version='test_v1',
    ) is None


def test_identity_resampler_strict_person_isolation():
    cfg = _small_faceid_config()
    resampler = IdentityResampler(cfg).eval()
    feat = _make_features(
        num_people=2,
        global_id_dim=cfg.global_id_dim,
        local_feature_dim=cfg.local_feature_dim,
        local_feature_tokens=cfg.local_feature_tokens,
    )
    tokens_1, valid_1 = resampler(feat.global_id, feat.local_features, feat.valid)
    assert tokens_1.shape == (1, 2, cfg.num_id_tokens, cfg.resampler_width)
    assert torch.equal(valid_1, feat.valid)

    # Replace Person A's global & local features completely; Person B must stay bit-for-bit identical!
    feat_mod = deepcopy(feat)
    feat_mod.global_id[:, 0] = -feat_mod.global_id[:, 0] * 3.0 + 0.7
    feat_mod.local_features[:, 0] = torch.randn_like(feat_mod.local_features[:, 0]) * 5.0
    tokens_2, _ = resampler(feat_mod.global_id, feat_mod.local_features, feat_mod.valid)

    assert not torch.equal(tokens_1[:, 0], tokens_2[:, 0])
    assert torch.equal(tokens_1[:, 1], tokens_2[:, 1])


def test_low_rank_head_zero_init_and_step1_gradient():
    head = LowRankResidualHead(width=32, rank=8)
    assert head.down.weight.abs().sum().item() > 0.0
    assert torch.count_nonzero(head.up.weight).item() == 0
    x = torch.randn(1, 10, 32, requires_grad=True)
    y = head(x)
    assert torch.count_nonzero(y).item() == 0
    # Non-zero target loss gives non-zero gradient on up.weight at step 1!
    loss = (y - torch.ones_like(y)).square().mean()
    loss.backward()
    assert head.up.weight.grad is not None and head.up.weight.grad.abs().sum().item() > 0.0


def test_semantic_activation_gate_init_and_disable_switch():
    cfg_on = _small_faceid_config(semantic_gate_enabled=True, semantic_gate_init_bias=2.5)
    gate_on = SemanticActivationGate(cfg_on)
    q_sparse = torch.randn(6, cfg_on.base_heads, cfg_on.head_dim)
    id_sum = torch.randn(cfg_on.resampler_width)
    sigma = torch.tensor(0.5)
    g_val = gate_on(q_sparse, id_sum, sigma, layer_index=0)
    assert g_val.shape == (6, 1)
    expected_init = torch.sigmoid(torch.tensor(2.5)).item()
    assert abs(g_val.mean().item() - expected_init) < 0.02

    cfg_off = _small_faceid_config(semantic_gate_enabled=False)
    adapter_off = NativeFaceIDAdapter(cfg_off)
    assert adapter_off.attention.semantic_gate is None


def test_routing_non_square_occlusion_and_ambiguity_no_double_counting():
    # Non-square (3, 5) grid with overlapping face masks & explicit occlusion map
    vis = torch.zeros((1, 2, 3, 5))
    own = torch.zeros((1, 2, 3, 5))
    own[0, 0, 0:2, 0:3] = 1.0
    own[0, 1, 0:2, 2:5] = 1.0  # Column 2 overlaps between Person 0 and Person 1!
    vis.copy_(own)
    vis[0, 0, 0, 0] = 0.0  # Fully occluded pixel for person 0
    vis[0, 0, 1, 0] = 0.5  # Half-occluded pixel for person 0 (ownership stays 1.0 -> NO double-counting!)

    routing = build_faceid_routing_from_masks(
        visibility=vis.flatten(2),
        ownership=own.flatten(2),
        token_hw=(3, 5),
        canvas_ids=('canvas_ns',),
        person_ids=(('p0', 'p1'),),
        config=_small_faceid_config(mask_feather_kernel=1),
    )
    assert routing.token_hw == (3, 5)
    # Exclusive pixel (0, 1) for person 0: vis=1, own=1, ambig=1 -> weight=1.0
    idx_excl = 0 * 5 + 1
    assert routing.person_weights[0, 0, idx_excl].item() == pytest.approx(1.0)
    assert routing.person_weights[0, 1, idx_excl].item() == pytest.approx(0.0)
    # Fully occluded pixel (0, 0) for person 0 -> vis=0 -> weight=0
    assert routing.visibility[0, 0, 0].item() == pytest.approx(0.0)
    assert routing.person_weights[0, 0, 0].item() == pytest.approx(0.0)
    # Half-occluded pixel (1, 0) -> vis=0.5, own=1.0 -> weight=0.5 (NOT 0.25!)
    idx_half = 1 * 5 + 0
    assert routing.visibility[0, 0, idx_half].item() == pytest.approx(0.5)
    assert routing.ownership[0, 0, idx_half].item() == pytest.approx(1.0)
    assert routing.person_weights[0, 0, idx_half].item() == pytest.approx(0.5)
    # Overlap column (0, 2): equal ownership (0.5 dominance <= 0.5) -> ambiguity attenuates to 0!
    idx_ov = 0 * 5 + 2
    assert routing.ambiguity_attenuation[0, 0, idx_ov].item() == pytest.approx(0.0)
    assert routing.ambiguity_attenuation[0, 1, idx_ov].item() == pytest.approx(0.0)
    # Background row 2 -> strictly 0
    assert torch.count_nonzero(routing.person_weights[:, :, 10:]).item() == 0

    # Build from real NativeLocalConditionV4 on non-square (2, 4) grid
    local = local_for((True, True))
    local.face_roi_valid[0, :2] = True
    local.face_boxes[0, 0] = torch.tensor([0.0, 0.0, 0.375, 0.5])
    local.face_boxes[0, 1] = torch.tensor([0.625, 0.0, 1.0, 0.5])
    local.region_masks[0, 0, 0:16, 0:24] = 1.0
    local.region_masks[0, 1, 0:16, 40:64] = 1.0
    local.visibility[0, 0] = 0.8
    local.visibility[0, 1] = 1.0
    local.person_owner[0, 0, :, :32] = 1.0
    local.person_owner[0, 1, :, 32:] = 1.0
    nat_routing = build_faceid_routing_from_native(
        local, token_hw=(2, 4), config=_small_faceid_config(mask_feather_kernel=1)
    )
    assert nat_routing.token_hw == (2, 4)
    assert nat_routing.person_weights[0, 0].sum() > 0
    assert nat_routing.person_weights[0, 1].sum() > 0


@pytest.mark.parametrize('share_kv', [True, False])
def test_faceid_attention_zero_init_roi_locality_and_person_isolation(share_kv):
    cfg = _small_faceid_config(share_kv_across_layers=share_kv)
    adapter = NativeFaceIDAdapter(cfg).eval()
    feat = _make_features(
        num_people=2,
        global_id_dim=cfg.global_id_dim,
        local_feature_dim=cfg.local_feature_dim,
        local_feature_tokens=cfg.local_feature_tokens,
    )
    routing = _make_non_overlapping_routing(th=4, tw=6, num_people=2)
    cond = FaceIDCondition(features=feat, routing=routing).validate()
    mem = adapter.prepare(cond)

    q_pre_rope = torch.randn(1, 24, cfg.base_heads, cfg.head_dim)
    sigma = torch.tensor([0.5])

    with pytest.raises(ValueError, match='Static FaceID'):
        adapter.forward_attention(q_pre_rope, mem, 0, sigma)
    with pytest.raises(ValueError, match='Static FaceID'):
        adapter.forward_attention(None, mem, 0, sigma, pre_attn_hidden=q_pre_rope.flatten(2))

    # 1. Zero-init output must be strictly zero
    delta_zero, _ = adapter.forward_attention(None, mem, 0, sigma, strength=1.0)
    assert torch.count_nonzero(delta_zero).item() == 0

    # 2. Activate output head -> modifies ONLY Person 0 & Person 1 ROI tokens (zero on background!)
    with torch.no_grad():
        adapter.attention.output_heads[0].up.weight.normal_(std=0.05)
    delta_1, stats = adapter.forward_attention(None, mem, 0, sigma, strength=1.0)
    assert [s['roi_tokens'] for s in stats['person_stats']] == [4, 4]
    bg_mask = routing.person_weights.sum(dim=1) == 0
    assert torch.count_nonzero(delta_1[bg_mask]).item() == 0
    p0_mask = routing.person_weights[0, 0] > 0
    p1_mask = routing.person_weights[0, 1] > 0
    assert delta_1[0, p0_mask].abs().sum().item() > 0
    assert delta_1[0, p1_mask].abs().sum().item() > 0

    # 3. Replace ID Bank A completely -> Person B's direct residual must stay bit-for-bit equal!
    feat_mod = deepcopy(feat)
    feat_mod.global_id[:, 0] = torch.randn_like(feat_mod.global_id[:, 0]) * 4.0
    feat_mod.local_features[:, 0] = torch.randn_like(feat_mod.local_features[:, 0]) * 4.0
    mem_mod = adapter.prepare(FaceIDCondition(features=feat_mod, routing=routing))
    delta_2, _ = adapter.forward_attention(None, mem_mod, 0, sigma, strength=1.0)
    assert not torch.equal(delta_1[0, p0_mask], delta_2[0, p0_mask])
    assert torch.equal(delta_1[0, p1_mask], delta_2[0, p1_mask])
    assert torch.count_nonzero(delta_2[bg_mask]).item() == 0

    # 4. Missing face (valid=[False, True]), empty ROI -> zero NaN, zero leak!
    feat_miss = deepcopy(feat)
    feat_miss.valid[0, 0] = False
    mem_miss = adapter.prepare(FaceIDCondition(features=feat_miss, routing=routing))
    delta_miss, _ = adapter.forward_attention(None, mem_miss, 0, sigma, strength=1.0)
    assert torch.isfinite(delta_miss).all()
    assert torch.count_nonzero(delta_miss[0, p0_mask]).item() == 0
    assert torch.equal(delta_miss[0, p1_mask], delta_1[0, p1_mask])

    empty_routing = build_faceid_routing_from_masks(
        visibility=torch.zeros((1, 2, 24)),
        ownership=torch.zeros((1, 2, 24)),
        token_hw=(4, 6),
        canvas_ids=('empty',),
        person_ids=(('person_0', 'person_1'),),
        config=cfg,
    )
    delta_empty, _ = adapter.forward_attention(
        None, adapter.prepare(FaceIDCondition(features=feat, routing=empty_routing)), 0, sigma, strength=1.0
    )
    assert torch.isfinite(delta_empty).all()
    assert torch.count_nonzero(delta_empty).item() == 0


def test_standalone_faceid_install_and_diagnostics_space_separation(installed):
    bare, _, _, _, _ = installed
    model = deepcopy(bare).eval()
    cfg = _small_faceid_config()
    adapter = NativeFaceIDAdapter(cfg).eval()
    with torch.no_grad():
        for head in adapter.attention.output_heads:
            head.up.weight.normal_(std=0.04)

    report = install_faceid_adapter(model, adapter)
    assert not report['unified_attention_capture']
    assert all(not block.attn.norm_q._forward_hooks for block in model.transformer_blocks)
    assert report['hooked_blocks'] == 2
    assert report['faceid_layers'] == (0, 3)

    feat = _make_features(
        num_people=2,
        global_id_dim=cfg.global_id_dim,
        local_feature_dim=cfg.local_feature_dim,
        local_feature_tokens=cfg.local_feature_tokens,
    )
    routing = _make_non_overlapping_routing(th=2, tw=4, num_people=2)
    cond = FaceIDCondition(features=feat, routing=routing)

    from tests.test_native_v7_integration import ROLES, control_case

    _, _, _, inputs = control_case(ROLES[0])
    with torch.no_grad():
        out_base = model(**inputs)[0]
    diag = FaceIDDiagnostics()
    with torch.no_grad(), diag.capture(), bind_faceid_condition(model, cond, strength=1.0):
        out_face = model(**inputs)[0]

    assert torch.equal(out_face[:, :-8], out_base[:, :-8])
    assert not torch.equal(out_face[:, -8:], out_base[:, -8:])
    rep = diag.report()
    assert rep['schema'] == 'native_faceid_static_diagnostics_v1'
    assert rep['spaces_separated'] is True
    assert rep['summary']['attention_space_records'] == 2
    assert all(r['space'] == 'qwen_attention_output' for r in rep['attention_records'])
    assert rep['summary']['routing_violation_audits'] == 1
    audit = rep['routing_violation_records'][0]
    assert audit['ab_overlap_tokens_gt_005'] == 0 and audit['ab_max_product'] == 0.0
    assert audit['reference_tokens_touched'] == 0 and audit['background_tokens_touched'] == 0
