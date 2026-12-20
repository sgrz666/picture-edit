"""End-to-end engineering acceptance tests for Native Full V9.1 (all 11 criteria)."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from src.pose_control.native_faceid import (
    FaceIDCondition,
    FaceIDDiagnostics,
    NativeFaceIDAdapter,
    build_faceid_routing_from_masks,
)
from src.pose_control.qwen21_full.native_v5.contracts import NativeConfigV5, NativeControlOptionsV5
from src.pose_control.qwen21_full.native_v5.strength import Schedule
from src.pose_control.qwen21_full.native_v8 import NativeFullRuntimeV8
from src.pose_control.qwen21_full.native_v9 import (
    ControlConfigV9,
    NativeFullRuntimeV9,
    SpatialDecouplingConfigV9,
    bind_native_full_v9,
    install_native_full_v9,
)
from src.pose_control.qwen21_full.native_v9.coordinator import SpatialMasksV9
from src.pose_control.qwen21_full.native_v91 import (
    ARCHITECTURE,
    ControlConfigV91,
    DenoiseControlCoordinatorV91,
    NativeFullRuntimeV91,
    bind_native_full_v91,
    install_native_full_v91,
    prepare_faceid_condition,
)
from tests.test_native_faceid import _make_features, _small_faceid_config
from tests.test_native_v6_data import _bank
from tests.test_native_v62_conditions import local_for
from tests.test_native_v7_integration import ROLES, installed, installed62
from tests.test_native_v8 import data_case, hand_adapter


def _disable_legacy_face(options: NativeControlOptionsV5) -> NativeControlOptionsV5:
    return replace(
        options,
        face=False,
        hand=False,
        detail=False,
        face_strength=0.0,
        detail_strength=0.0,
        hand_strength=0.0,
        face_identity_gain=0.0,
        face_texture_gain=0.0,
        face_geometry_gain=0.0,
        hand_geometry_gain=0.0,
        hand_texture_gain=0.0,
    )


def _faceid_condition_for_case(
    roles,
    *,
    control=None,
    th: int = 2,
    tw: int = 4,
    valid: tuple[bool, ...] | None = None,
    seed: int = 11,
    empty_roi: bool = False,
    full_occlusion: bool = False,
) -> FaceIDCondition:
    num_people = 2 if len(roles) > 2 else 1
    cfg = _small_faceid_config()
    feat = _make_features(
        num_people=num_people,
        global_id_dim=cfg.global_id_dim,
        local_feature_dim=cfg.local_feature_dim,
        local_feature_tokens=cfg.local_feature_tokens,
        valid=valid,
        seed=seed,
    )
    canvas_ids = control.pose.canvas_ids if control is not None else ('canvas_0',)
    if control is not None:
        people = tuple(
            pid if active else None
            for pid, active in zip(control.routing.person_ids[0], control.pose.person_valid[0].tolist())
        )
        p_ids = (people[:num_people],)
        feat = replace(feat, person_ids=p_ids)
    own = torch.zeros((1, num_people, th, tw), dtype=torch.float32)
    if not empty_roi:
        own[0, 0, 0:1, 0:2] = 1.0
        if num_people > 1:
            own[0, 1, 1:2, 2:4] = 1.0
    vis = torch.zeros_like(own) if full_occlusion else own.clone()
    routing = build_faceid_routing_from_masks(
        visibility=vis.flatten(2),
        ownership=own.flatten(2),
        token_hw=(th, tw),
        canvas_ids=canvas_ids,
        person_ids=feat.person_ids,
        config=cfg,
    )
    return FaceIDCondition(features=feat, routing=routing).validate()


def _make_v9_and_v91(installed_fixture, *, control_config_v91=None, activate_hand=True, activate_faceid=False):
    bare, _, _, _, previous = installed_fixture
    v8_runtime = NativeFullRuntimeV8.__new__(NativeFullRuntimeV8)
    nn.Module.__init__(v8_runtime)
    v8_runtime.config = previous.config
    v8_runtime.pose_config = previous.pose_config
    v8_runtime.qwen_base_sha = 'a' * 64
    v8_runtime.profile = 'frozen'
    v8_runtime.trainability = {}
    for name in ('base', 'interaction_head', 'strength', 'face_controller', 'poselink'):
        setattr(v8_runtime, name, deepcopy(getattr(previous, name)))
    v8_runtime.hand_controller = None
    v8_runtime.contact_hand_adapter = hand_adapter()
    with torch.no_grad():
        if activate_hand:
            v8_runtime.contact_hand_adapter.output.shared.weight.normal_(std=0.04)
        for head in v8_runtime.poselink.output_heads.values():
            head.weight.normal_(std=0.02)
        for head in v8_runtime.base.body.output_heads:
            head.weight.normal_(std=0.02)
    v8_runtime.requires_grad_(False)

    v9_runtime = NativeFullRuntimeV9.from_v8_runtime(deepcopy(v8_runtime), control_config=ControlConfigV9.e0_baseline())
    v9_model = deepcopy(bare)
    install_native_full_v9(v9_model, v9_runtime)

    v91_runtime = NativeFullRuntimeV91.__new__(NativeFullRuntimeV91)
    nn.Module.__init__(v91_runtime)
    v91_runtime.config = previous.config
    v91_runtime.pose_config = previous.pose_config
    v91_runtime.qwen_base_sha = 'a' * 64
    v91_runtime.profile = 'frozen'
    v91_runtime.trainability = {}
    for name in ('base', 'interaction_head', 'strength', 'poselink', 'contact_hand_adapter'):
        setattr(v91_runtime, name, deepcopy(getattr(v8_runtime, name)))
    v91_runtime.face_preparer = None
    v91_runtime.face_controller = None
    v91_runtime.detail_bridge = None
    v91_runtime.hand_preparer = None
    v91_runtime.hand_controller = None
    v91_runtime.faceid_config = _small_faceid_config()
    v91_runtime.control_config = control_config_v91 or ControlConfigV91.v91_e0_compat()
    v91_runtime.faceid_adapter = NativeFaceIDAdapter(v91_runtime.faceid_config)
    v91_runtime.coordinator = DenoiseControlCoordinatorV91(v91_runtime.control_config)
    if activate_faceid:
        with torch.no_grad():
            for head in v91_runtime.faceid_adapter.attention.output_heads:
                head.up.weight.normal_(std=0.05)
    v91_runtime.requires_grad_(False)

    v91_model = deepcopy(bare)
    install_report = install_native_full_v91(v91_model, v91_runtime)
    assert install_report['architecture'] == ARCHITECTURE
    assert install_report['legacy_face_active'] is False
    return v9_model.eval(), v9_runtime, v91_model.eval(), v91_runtime, install_report


def _v91_data_case(roles, *, x=10):
    control, options, inputs, hand = data_case(roles, x=x)
    opts = _disable_legacy_face(options)
    control_v91 = replace(
        control,
        local=None,
        metadata=tuple({**m, 'options': asdict(opts)} for m in control.metadata),
    ).validate()
    return control_v91, opts, inputs, hand


def _bind_v9(model, data, roles, **kwargs):
    control, opts, _, hand = data
    return bind_native_full_v9(
        model, control, hand, options=opts, valid_mask=control.pose.coverage,
        reference_roles=roles, reference_canvas_ids=control.pose.canvas_ids * len(roles),
        **kwargs,
    )


def _bind_v91(model, data, roles, faceid_cond, **kwargs):
    control, opts, _, hand = data
    return bind_native_full_v91(
        model, control, hand, faceid_cond, options=opts, valid_mask=control.pose.coverage,
        reference_roles=roles, reference_canvas_ids=control.pose.canvas_ids * len(roles),
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Criteria 1 & 2 & 5: disabling FaceID and zero initialization preserve
# the same static baseline across 2/4/5-ref layouts.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('roles', ROLES)
def test_acceptance_1_2_5_zero_strength_and_zero_init_match_static_baseline(installed, roles):
    v9_model, _, v91_model, _, _ = _make_v9_and_v91(
        installed, control_config_v91=ControlConfigV91.v91_e0_compat(), activate_faceid=False
    )
    data = _v91_data_case(roles)
    _, _, inputs, _ = data
    faceid = _faceid_condition_for_case(roles, control=data[0])

    with torch.no_grad(), _bind_v9(v9_model, data, roles, hand_strength=0.25):
        expected_v9 = v9_model(**inputs)[0]

    # E0 retains constant scheduling. Its active residuals now use only conditions.
    with torch.no_grad(), _bind_v91(v91_model, data, roles, None, hand_strength=0.25, faceid_strength=0.0):
        expected_static = v91_model(**inputs)[0]
    assert torch.equal(expected_static[:, :-8], expected_v9[:, :-8])
    assert not torch.equal(expected_static[:, -8:], expected_v9[:, -8:])
    with torch.no_grad(), _bind_v91(v91_model, data, roles, faceid, hand_strength=0.25, faceid_strength=0.0):
        out_zero_str = v91_model(**inputs)[0]
    assert torch.equal(out_zero_str, expected_static)

    # Criterion 2: fresh zero-init FaceID with faceid_strength=1.0 is strictly identical to 0
    with torch.no_grad(), _bind_v91(v91_model, data, roles, faceid, hand_strength=0.25, faceid_strength=1.0):
        out_zero_init = v91_model(**inputs)[0]
    assert torch.equal(out_zero_init, expected_static)


# ---------------------------------------------------------------------------
# Criteria 3 & 4: Non-zero head only modifies correct Target ROI;
#                 replacing ID Bank A leaves Person B's direct residual unchanged
# ---------------------------------------------------------------------------
def test_acceptance_3_4_roi_locality_and_direct_residual_person_isolation(installed):
    _, _, v91_model, v91_runtime, _ = _make_v9_and_v91(
        installed, control_config_v91=ControlConfigV91.v91_default(), activate_faceid=True
    )
    roles = ROLES[1]  # 4-ref dual person
    data = _v91_data_case(roles)
    _, _, inputs, _ = data
    faceid = _faceid_condition_for_case(roles, control=data[0], seed=21)

    with torch.no_grad(), _bind_v91(v91_model, data, roles, faceid, hand_strength=0.25, faceid_strength=0.0):
        out_off = v91_model(**inputs)[0]
    with torch.no_grad(), _bind_v91(v91_model, data, roles, faceid, hand_strength=0.25, faceid_strength=1.0):
        out_on = v91_model(**inputs)[0]

    # Reference tokens must be strictly untouched
    assert torch.equal(out_on[:, :-8], out_off[:, :-8])
    assert not torch.equal(out_on[:, -8:], out_off[:, -8:])

    # Capture direct current-layer FaceID residual on layer 0 for exact ROI & A/B isolation verification
    captured = {}
    orig_forward_attn = v91_runtime.faceid_adapter.forward_attention

    def spy_forward(q_pre_rope, memory, layer_index, sigma, *, strength=1.0, return_person_deltas=False):
        delta, stats = orig_forward_attn(
            q_pre_rope, memory, layer_index, sigma, strength=strength, return_person_deltas=return_person_deltas
        )
        if layer_index == 0:
            captured['delta'] = delta.detach().clone()
            assert q_pre_rope is None
            captured['sigma'] = sigma.detach().clone()
            captured['strength'] = strength.detach().clone() if torch.is_tensor(strength) else strength
        return delta, stats

    v91_runtime.faceid_adapter.forward_attention = spy_forward
    try:
        with torch.no_grad(), _bind_v91(v91_model, data, roles, faceid, hand_strength=0.25, faceid_strength=1.0):
            _ = v91_model(**inputs)[0]
        delta_1 = captured['delta']
        sigma_0 = captured['sigma']
        str_0 = captured['strength']
    finally:
        v91_runtime.faceid_adapter.forward_attention = orig_forward_attn

    p0_mask = faceid.routing.person_weights[0, 0] > 0
    p1_mask = faceid.routing.person_weights[0, 1] > 0
    bg_mask = faceid.routing.person_weights.sum(dim=1)[0] == 0

    assert torch.count_nonzero(delta_1[0, bg_mask]).item() == 0
    assert delta_1[0, p0_mask].abs().sum().item() > 0
    assert delta_1[0, p1_mask].abs().sum().item() > 0

    # Replace ID Bank A completely. Both the query and values for B must stay isolated.
    faceid_mod = deepcopy(faceid)
    faceid_mod.features.global_id[:, 0] = torch.randn_like(faceid_mod.features.global_id[:, 0]) * 5.0
    faceid_mod.features.local_features[:, 0] = torch.randn_like(faceid_mod.features.local_features[:, 0]) * 5.0
    with torch.no_grad():
        mem_mod = v91_runtime.faceid_adapter.prepare(faceid_mod)
        delta_2, _ = v91_runtime.faceid_adapter.forward_attention(None, mem_mod, 0, sigma_0, strength=str_0)
    assert not torch.equal(delta_1[0, p0_mask], delta_2[0, p0_mask])
    assert torch.equal(delta_1[0, p1_mask], delta_2[0, p1_mask])
    assert torch.count_nonzero(delta_2[0, bg_mask]).item() == 0


# ---------------------------------------------------------------------------
# Criterion 6: Missing face, empty ROI, full occlusion -> 0 NaN, 0 leak
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('mode', ['missing_person_0', 'missing_both', 'empty_roi', 'full_occlusion'])
def test_acceptance_6_edge_cases_zero_nan_and_zero_leak(installed, mode):
    _, _, v91_model, _, _ = _make_v9_and_v91(
        installed, control_config_v91=ControlConfigV91.v91_default(), activate_faceid=True
    )
    roles = ROLES[1]
    data = _v91_data_case(roles)
    _, _, inputs, _ = data
    faceid = _faceid_condition_for_case(
        roles,
        control=data[0],
        valid=(False, True) if mode == 'missing_person_0' else ((False, False) if mode == 'missing_both' else (True, True)),
        empty_roi=(mode == 'empty_roi'),
        full_occlusion=(mode == 'full_occlusion'),
    )
    with torch.no_grad(), _bind_v91(v91_model, data, roles, faceid, hand_strength=0.25, faceid_strength=0.0):
        out_off = v91_model(**inputs)[0]
    with torch.no_grad(), _bind_v91(v91_model, data, roles, faceid, hand_strength=0.25, faceid_strength=1.0):
        out_on = v91_model(**inputs)[0]
    assert torch.isfinite(out_on).all()
    if mode != 'missing_person_0':
        assert torch.equal(out_on, out_off)
    else:
        assert torch.equal(out_on[:, :-8], out_off[:, :-8])
        assert not torch.equal(out_on[:, -8:], out_off[:, -8:])


# ---------------------------------------------------------------------------
# Criterion 7: Contact Hand V3 + FaceID hook coexistence, exact parallel
#              additivity, and Block-Output Impact Probe preserving Hand state
# ---------------------------------------------------------------------------
def test_acceptance_7_hand_faceid_hook_coexistence_additivity_and_probe_isolation(installed):
    _, _, v91_model, _, install_report = _make_v9_and_v91(
        installed, control_config_v91=ControlConfigV91.v91_default(), activate_hand=True, activate_faceid=True
    )
    assert install_report['hooked_blocks'] == 2
    assert install_report['contact_hand_layers'] == (0, 3)
    assert install_report['faceid_layers'] == (0, 3)

    roles = ROLES[1]
    data = _v91_data_case(roles)
    _, _, inputs, _ = data
    faceid = _faceid_condition_for_case(roles, control=data[0])

    # Probe exact parallel additivity on layer 0 attn output:
    # H_both - H_neither == (H_hand - H_neither) + (H_face - H_neither)
    attn_outputs = {}

    def record_attn0(tag):
        def _hook(_mod, _inp, out):
            attn_outputs[tag] = (out[0] if isinstance(out, tuple) else out).detach().clone()
        return _hook

    for tag, hs, fs in (('neither', 0.0, 0.0), ('hand', 0.25, 0.0), ('face', 0.0, 1.0), ('both', 0.25, 1.0)):
        h = v91_model.transformer_blocks[0].attn.register_forward_hook(record_attn0(tag))
        try:
            with torch.no_grad(), _bind_v91(v91_model, data, roles, faceid, hand_strength=hs, faceid_strength=fs):
                _ = v91_model(**inputs)[0]
        finally:
            h.remove()

    delta_hand = attn_outputs['hand'] - attn_outputs['neither']
    delta_face = attn_outputs['face'] - attn_outputs['neither']
    delta_both = attn_outputs['both'] - attn_outputs['neither']
    assert delta_hand[:, -8:].abs().sum() > 0
    assert delta_face[:, -8:].abs().sum() > 0
    torch.testing.assert_close(delta_both, delta_hand + delta_face, atol=1e-5, rtol=1e-5)

    # Probe mode (FaceID ON/OFF block impact) must NEVER mutate Hand Memory/trajectory or final output!
    with torch.no_grad(), _bind_v91(v91_model, data, roles, faceid, hand_strength=0.25, faceid_strength=1.0):
        out_plain = v91_model(**inputs)[0]
    diag = FaceIDDiagnostics(probe_faceid_block_impact=True, probe_step_indices=(0,))
    with torch.no_grad(), diag.capture(), _bind_v91(v91_model, data, roles, faceid, hand_strength=0.25, faceid_strength=1.0):
        out_probed = v91_model(**inputs)[0]
    assert torch.equal(out_probed, out_plain)
    rep = diag.report()
    assert rep['spaces_separated'] is True
    assert rep['summary']['attention_space_records'] == 2
    assert rep['summary']['block_output_probe_records'] == 2
    assert all(r['space'] == 'qwen_attention_output' for r in rep['attention_records'])
    assert all(r['space'] == 'qwen_block_output' for r in rep['block_impact_records'])


# ---------------------------------------------------------------------------
# Criterion 8: Non-reentrant Gradient Checkpointing matches eager forward & backward
# ---------------------------------------------------------------------------
def test_acceptance_8_gradient_checkpointing_matches_eager_forward_and_backward(installed):
    _, _, v91_model, v91_runtime, _ = _make_v9_and_v91(
        installed, control_config_v91=ControlConfigV91.v91_default(), activate_hand=True, activate_faceid=True
    )
    v91_runtime.faceid_adapter.requires_grad_(True)
    v91_runtime.contact_hand_adapter.requires_grad_(True)
    v91_runtime.poselink.output_heads['0'].requires_grad_(True)

    cases = []
    for roles, x, s in zip(ROLES[:2], (10, 39), (31, 37)):
        d = _v91_data_case(roles, x=x)
        cases.append((roles, d, _faceid_condition_for_case(roles, control=d[0], seed=s)))

    def run():
        v91_model.zero_grad(set_to_none=True)
        outs = []
        for roles, data, faceid in cases:
            with _bind_v91(v91_model, data, roles, faceid, hand_strength=0.25, faceid_strength=1.0):
                outs.append(v91_model(**data[2])[0])
        sum(o[:, -8:].square().mean() for o in outs).backward()
        grads = {name: p.grad.clone() for name, p in v91_model.named_parameters() if p.grad is not None}
        return outs, grads

    eager_outs, eager_grads = run()
    for expected_key in (
        'native_faceid_adapter.resampler.local_proj.1.weight',
        'native_faceid_adapter.resampler.global_query_mod.1.weight',
        'native_faceid_adapter.attention.k_proj.weight',
        'native_faceid_adapter.attention.output_heads.0.up.weight',
        'native_faceid_adapter.attention.semantic_gate.q_down.weight',
        'native_faceid_adapter.attention.semantic_gate.q_up.weight',
        'contact_hand_adapter.feedback.image_query.weight',
        'native_v62_poselink.output_heads.0.weight',
    ):
        assert expected_key in eager_grads and eager_grads[expected_key].abs().sum() > 0, expected_key

    v91_model.enable_gradient_checkpointing()
    ckpt_outs, ckpt_grads = run()
    assert eager_grads.keys() == ckpt_grads.keys()
    for name in eager_grads:
        torch.testing.assert_close(ckpt_grads[name], eager_grads[name], atol=1e-5, rtol=1e-5)
    for a, b in zip(eager_outs, ckpt_outs):
        torch.testing.assert_close(b, a, atol=1e-5, rtol=1e-5)
    assert v91_model._faceid_execution.get() is None
    assert v91_model._contact_hand_execution.get() is None
    assert v91_model._native_v62_execution.get() is None


# ---------------------------------------------------------------------------
# Criteria 9 & 10: Trainability isolation, legacy Face forbid, V8/V9 -> V9.1
#                  migration script + strict V9.1 save/reload
# ---------------------------------------------------------------------------
def test_acceptance_9_10_trainability_legacy_forbid_and_migration_roundtrip(tmp_path):
    from scripts.data.migrate_qwen21_native_full_v91 import main as migrate_main
    from src.pose_control.qwen21_full.native_body import NativeBodyConfig, Qwen21NativeBody
    from src.pose_control.qwen21_full.native_dual_runtime import NativeDualRuntime
    from src.pose_control.qwen21_full.native_v7 import NativeFullRuntimeV7
    from src.pose_edit.common import sha256_file

    layers = tuple(range(6))
    cfg = NativeConfigV5(verification_only=True, hidden_dim=32, num_layers=6, injection_layers=layers)
    body = Qwen21NativeBody(NativeBodyConfig(hidden_dim=32, num_layers=6, injection_layers=layers))
    v7 = NativeFullRuntimeV7(NativeDualRuntime(body=body), cfg, profile='frozen')
    v8 = NativeFullRuntimeV8.from_v7_checkpoint(v7.checkpoint_payload(metadata={}), hand_adapter(), base_sha='a' * 64)
    v8_path = tmp_path / 'parent_v8.pt'
    torch.save(v8.checkpoint_payload(metadata={}), v8_path)
    v8_sha = sha256_file(v8_path)

    cfg_json = tmp_path / 'v91_cfg.json'
    cfg_json.write_text(json.dumps({
        'faceid_config': _small_faceid_config().to_dict(),
        'control_config_v91': ControlConfigV91.v91_default().to_dict(),
    }), encoding='utf-8')
    out_pt = tmp_path / 'migrated_v91.pt'
    out_report = tmp_path / 'migrated_v91_report.json'

    migrate_main([
        '--parent', str(v8_path),
        '--parent-sha', v8_sha,
        '--output', str(out_pt),
        '--report', str(out_report),
        '--config-json', str(cfg_json),
        '--profile', 'faceid-only',
    ])
    report = json.loads(out_report.read_text(encoding='utf-8'))
    assert report['architecture'] == ARCHITECTURE
    assert report['strict_readback'] is True
    assert report['legacy_face_active'] is False
    assert report['optimizer_inherited'] is False
    assert report['rng_inherited'] is False
    assert report['inheritance']['retired_legacy_face_tensors'] > 0
    assert report['inheritance']['new_faceid_tensors'] > 0

    rebuilt = NativeFullRuntimeV91.from_checkpoint(torch.load(out_pt, map_location='cpu', weights_only=True))
    assert rebuilt.profile == 'faceid-only'
    for name, param in rebuilt.named_parameters():
        if name.startswith('faceid_adapter.'):
            assert param.requires_grad, name
        else:
            assert not param.requires_grad, name
    for bad in ('face-heads', 'face-full', 'detail-full', 'hand-heads'):
        with pytest.raises(ValueError, match='retired'):
            rebuilt.set_trainability(bad)
    for bad_opts in (
        NativeControlOptionsV5(face=True, hand=False, detail=False),
        NativeControlOptionsV5(face=False, hand=False, detail=True),
        NativeControlOptionsV5(face=False, hand=True, detail=False),
    ):
        with pytest.raises(ValueError, match='forbids'):
            rebuilt.encode({}, target_token_hw=(2, 4), options=bad_opts)
    with pytest.raises(ValueError, match='V9.1'):
        NativeFullRuntimeV91.from_checkpoint(torch.load(v8_path, map_location='cpu', weights_only=True))


def test_acceptance_5_prepare_faceid_condition_source_only_and_dual_source(tmp_path):
    from src.pose_edit.common import sha256_file

    seen_calls = []

    class DummyEncoder:
        def provenance(self):
            return {
                'backbone': 'dummy_glint',
                'backbone_sha256': '1' * 64,
                'preprocessing_version': 'dummy_v1',
            }

        def detect_faces(self, img):
            return [{'box': [0.0, 0.0, 16.0, 16.0], 'score': 0.99, 'landmarks5': np.zeros((5, 2), dtype=np.float32)}]

        def encode_person_from_source(self, img, *, person_box_px=None, single_person_scene=False, detections=None):
            seen_calls.append((img.size, person_box_px, single_person_scene))
            g = torch.ones(512, dtype=torch.float32)
            g = (g / g.norm()).numpy()
            loc = np.full((49, 512), 0.25, dtype=np.float32)
            return {'global_id': g, 'local_features': loc, 'valid': True, 'quality': 0.95, 'reason': 'ok'}

    # 1. Independent dual-source 5-ref Source Bank (with swapped actor mapping)
    from src.data.canvas_contract import CanvasSpec
    from tests.test_native_v6_data import _local

    bank = _bank(tmp_path)
    images = [
        dict(
            role=role,
            file=src.references.metadata[0]['reference_sources'][0]['rgb'],
            canvas=src.canvas,
            canvas_id=src.record()['canvas_id'],
            space='original',
        )
        for src, role in zip(bank.sources, ('source_a', 'source_b'))
    ]
    swapped = replace(
        bank,
        target_qwen_image_indices=torch.tensor([[1, 0]]),
        target_person_ids=(('person1', 'person0'),),
    )
    canvas = CanvasSpec((32, 64), (32, 64), (32, 64))
    local = _local(swapped, canvas, {'sha256': 'target'})
    local.face_roi_valid[0, :2] = True
    local.face_boxes[0, 0] = torch.tensor([0.0, 0.0, 0.375, 0.5])
    local.face_boxes[0, 1] = torch.tensor([0.625, 0.0, 1.0, 0.5])
    local.region_masks[0, 0, 0:16, 0:24] = 1.0
    local.region_masks[0, 1, 0:16, 40:64] = 1.0
    local.visibility[0, :2] = 1.0
    local.person_owner[0, 0, :, :32] = 1.0
    local.person_owner[0, 1, :, 32:] = 1.0
    cond = prepare_faceid_condition(
        {
            'local_condition_v4': local,
            'source_bank_v5': swapped,
            'native_scene_kind': 'dual',
            'pose_provenance': ({'person_id': 'person1'},),
            'pose_provenance_b': ({'person_id': 'person0'},),
        },
        {'images': images, 'target_canvas_id': canvas.fingerprint()},
        encoder=DummyEncoder(),
        token_hw=(2, 4),
    )
    assert cond.features.global_id.shape == (1, 2, 512)
    assert cond.features.local_features.shape == (1, 2, 49, 512)
    assert cond.features.valid.tolist() == [[True, True]]
    assert cond.features.person_ids == (('person1', 'person0'),)
    assert cond.features.source_sha256s == ((bank.sources[1].rgb_sha256, bank.sources[0].rgb_sha256),)
    assert cond.features.metadata[0]['shared_source'] is False
    assert len(seen_calls) == 2

    # 2. Shared source (2/4-ref) + forbid Target/Driver RGB leak!
    src_img = tmp_path / 'shared_src.png'
    Image.fromarray(np.full((32, 64, 3), 120, dtype=np.uint8)).save(src_img)
    src_sha = sha256_file(src_img)
    local_base = local_for((True, True))
    local_base.face_roi_valid[0, :2] = True
    local_base.face_boxes[0, 0] = torch.tensor([0.0, 0.0, 0.375, 0.5])
    local_base.face_boxes[0, 1] = torch.tensor([0.625, 0.0, 1.0, 0.5])
    local_base.region_masks[0, 0, 0:16, 0:24] = 1.0
    local_base.region_masks[0, 1, 0:16, 40:64] = 1.0
    local_base.visibility[0, :2] = 1.0
    local_base.person_owner[0, 0, :, :32] = 1.0
    local_base.person_owner[0, 1, :, 32:] = 1.0
    local2 = replace(local_base, metadata=({**local_base.metadata[0], 'source_rgb_sha256': src_sha, 'driver_rgb_sha256': 'target_sha'},))
    spec_4ref = {'images': [{'role': 'source', 'file': {'path': str(src_img), 'sha256': src_sha},
                             'canvas': asdict(canvas), 'space': 'original',
                             'canvas_id': local_base.metadata[0]['source_canvas_id']}]}
    cond2 = prepare_faceid_condition(
        {'local_condition_v4': local2, 'native_scene_kind': 'dual'},
        spec_4ref,
        encoder=DummyEncoder(),
        token_hw=(2, 4),
    )
    assert cond2.features.metadata[0]['shared_source'] is True

    # If driver_rgb_sha256 equals source SHA -> MUST raise!
    local_bad = replace(local_base, metadata=({**local_base.metadata[0], 'source_rgb_sha256': src_sha, 'driver_rgb_sha256': src_sha},))
    with pytest.raises(ValueError, match='never Target/Driver RGB'):
        prepare_faceid_condition(
            {'local_condition_v4': local_bad, 'native_scene_kind': 'dual'},
            spec_4ref,
            encoder=DummyEncoder(),
            token_hw=(2, 4),
        )


def test_coordinator_v91_config_json_faceid_schedule_beta_face_and_attention_cap():
    raw = json.loads(Path('configs/native_v91_faceid.json').read_text(encoding='utf-8'))
    cfg = ControlConfigV91.from_dict(raw['control_config_v91'])
    assert cfg == ControlConfigV91.v91_default()
    coord = DenoiseControlCoordinatorV91(cfg)
    assert coord.branch_multiplier('face_id', torch.tensor([1.0])).item() == pytest.approx(0.2)
    assert coord.branch_multiplier('face_id', torch.tensor([0.5])).item() == pytest.approx(1.0)
    assert coord.branch_multiplier('face_id', torch.tensor([0.0])).item() == pytest.approx(0.8)

    # beta_face is OFF by default; even if turned ON in custom config, faceid_active=False forces it OFF!
    cfg_beta = ControlConfigV91(
        preset='custom',
        spatial=SpatialDecouplingConfigV9(
            enabled=True,
            beta_hand=Schedule('constant', 0.0, 1.0, 0.0, 0.0),
            beta_face=Schedule('constant', 0.0, 1.0, 0.5, 0.5),
            min_pose_retention=0.25,
            preserve_contact_floor=0.5,
            mask_blur_kernel=1,
        ),
    )
    coord_beta = DenoiseControlCoordinatorV91(cfg_beta)
    masks = SpatialMasksV9(
        face=torch.ones((1, 8)),
        hand=torch.zeros((1, 8)),
        body_fg=torch.ones((1, 8)),
        contact=torch.zeros((1, 8)),
        token_hw=(2, 4),
    )
    att_off = coord_beta.pose_spatial_attenuation(torch.tensor([0.5]), masks, faceid_active=False)
    att_on = coord_beta.pose_spatial_attenuation(torch.tensor([0.5]), masks, faceid_active=True)
    assert att_off is None
    assert float(att_on.mean().item()) < 0.6

    # Independent Attention-space FaceID cap
    cfg_cap = ControlConfigV91(preset='custom', face_id_residual_cap=0.1)
    coord_cap = DenoiseControlCoordinatorV91(cfg_cap)
    routing = _faceid_condition_for_case(ROLES[1]).routing
    h = torch.ones(1, 8, 32)
    delta = torch.ones(1, 8, 32) * 2.0
    capped, info = coord_cap.apply_faceid_attention_cap(delta, h, routing)
    assert info['capped'] is True and info['scale'] < 1.0 and info['pre_ratio'] == pytest.approx(2.0, rel=1e-4)
    assert capped.pow(2).mean().sqrt().item() == pytest.approx(0.1, abs=1e-4)
