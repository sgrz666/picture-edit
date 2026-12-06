"""Contract and numerical tests for Native Full V9 decoupled control architecture."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import pytest
import torch
from torch import nn

from src.pose_control.qwen21_full.native_v5.strength import Schedule
from src.pose_control.qwen21_full.native_v8 import NativeFullRuntimeV8, install_native_full_v8
from src.pose_control.qwen21_full.native_v9 import (
    ControlConfigV9,
    DenoiseControlCoordinator,
    DiagnosticsV9,
    NativeFullRuntimeV9,
    ResidualCapConfigV9,
    SpatialDecouplingConfigV9,
    bind_native_full_v9,
    install_native_full_v9,
)
from tests.test_native_v7_integration import ROLES, installed, installed62
from tests.test_native_v8 import bind_v8, data_case, hand_adapter


def _make_v8_and_v9(installed_fixture, control_config=None):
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
        v8_runtime.contact_hand_adapter.output.shared.weight.normal_(std=0.04)
        for head in v8_runtime.poselink.output_heads.values():
            head.weight.normal_(std=0.02)
        for head in v8_runtime.face_controller.output_heads:
            head.weight.normal_(std=0.02)
        for head in v8_runtime.base.body.output_heads:
            head.weight.normal_(std=0.02)
    v8_runtime.requires_grad_(False)

    v9_runtime = NativeFullRuntimeV9.from_v8_runtime(
        deepcopy(v8_runtime), control_config=control_config or ControlConfigV9.e0_baseline()
    )
    v8_model = deepcopy(bare)
    install_native_full_v8(v8_model, v8_runtime)
    v9_model = deepcopy(bare)
    report = install_native_full_v9(v9_model, v9_runtime)
    assert report['architecture'] == 'native_full_v9'
    return v8_model.eval(), v8_runtime, v9_model.eval(), v9_runtime


def _bind_v9(model, data, roles, **kwargs):
    control, options, _, hand = data
    return bind_native_full_v9(
        model, control, hand, options=options, valid_mask=control.pose.coverage,
        reference_roles=roles, reference_canvas_ids=control.pose.canvas_ids * len(roles),
        **kwargs,
    )


def test_presets_and_config_roundtrip():
    for name in ('e0', 'e1', 'e2', 'e3', 'e4', 'e5'):
        cfg = ControlConfigV9.from_preset(name)
        rebuilt = ControlConfigV9.from_dict(cfg.to_dict())
        assert rebuilt == cfg
    assert ControlConfigV9.e0_baseline().is_identity()
    assert not ControlConfigV9.e1_pose_late_decay().is_identity()
    assert ControlConfigV9.e4_spatial_decoupled().spatial.enabled
    assert ControlConfigV9.e5_residual_capped().residual_cap.enabled


@pytest.mark.parametrize('roles', ROLES)
def test_e0_baseline_matches_v8_bit_for_bit_with_and_without_diagnostics(installed, roles):
    v8_model, _, v9_model, _ = _make_v8_and_v9(installed, ControlConfigV9.e0_baseline())
    data = data_case(roles)
    _, _, inputs, _ = data

    with torch.no_grad(), bind_v8(v8_model, data, roles, hand_strength=0.25):
        expected = v8_model(**inputs)[0]

    with torch.no_grad(), _bind_v9(v9_model, data, roles, hand_strength=0.25):
        actual_fast = v9_model(**inputs)[0]
    assert torch.equal(actual_fast, expected)

    diag = DiagnosticsV9(probe_hand_block_impact=True, probe_step_indices=(0,))
    with torch.no_grad(), diag.capture(), _bind_v9(v9_model, data, roles, hand_strength=0.25):
        actual_diag = v9_model(**inputs)[0]
    assert torch.equal(actual_diag, expected)

    report = diag.report()
    assert report['schema'] == 'native_v9_diagnostics_v1'
    assert report['summary']['steps_recorded'] == 1
    assert len(report['roi_records']) > 0
    assert len(report['cosine_records']) > 0
    assert len(report['hand_attention_records']) == 2  # hand_adapter has 2 layers (0, 3)
    assert len(report['hand_impact_records']) == 2
    # Layer 0 and 3 are shared with native injection_layers in test fixture; verify same-space cosine recorded
    shared = [r for r in report['hand_impact_records'] if r['same_space_cosine_with_native']]
    assert len(shared) > 0
    assert any(r['body_perturbation_by_hand'] is not None for r in shared)


def test_temporal_decoupling_controls_poselink_body_face_and_hand_by_real_sigma(installed):
    _, _, v9_model, v9_runtime = _make_v8_and_v9(installed, ControlConfigV9.e0_baseline())
    roles = ROLES[1]
    data = data_case(roles)
    _, _, inputs, _ = data

    # At sigma = 0.05 (late, progress = 0.95), E1 decays Body & PoseLink strongly vs E0.
    late_inputs = {**inputs, 'timestep': torch.tensor([0.05])}
    early_inputs = {**inputs, 'timestep': torch.tensor([0.95])}

    diag_e0_late = DiagnosticsV9()
    with torch.no_grad(), diag_e0_late.capture(), _bind_v9(v9_model, data, roles, hand_strength=0.25):
        out_e0_late = v9_model(**late_inputs)[0]

    v9_runtime.set_control_config(ControlConfigV9.e1_pose_late_decay())
    diag_e1_late = DiagnosticsV9()
    with torch.no_grad(), diag_e1_late.capture(), _bind_v9(v9_model, data, roles, hand_strength=0.25):
        out_e1_late = v9_model(**late_inputs)[0]

    assert not torch.equal(out_e0_late[:, -8:], out_e1_late[:, -8:])
    e0_body = diag_e0_late.summary()['rms_ratio_by_branch_phase_roi']['body']['late']['global']['mean']
    e1_body = diag_e1_late.summary()['rms_ratio_by_branch_phase_roi']['body']['late']['global']['mean']
    e0_pl = diag_e0_late.summary()['rms_ratio_by_branch_phase_roi']['poselink']['late']['global']['mean']
    e1_pl = diag_e1_late.summary()['rms_ratio_by_branch_phase_roi']['poselink']['late']['global']['mean']
    assert e1_body < e0_body * 0.45
    assert e1_pl < e0_pl * 0.40

    # At early sigma = 0.95 (progress = 0.05), E1 keeps Pose at 1.0 -> identical to E0!
    v9_runtime.set_control_config(ControlConfigV9.e0_baseline())
    with torch.no_grad(), _bind_v9(v9_model, data, roles, hand_strength=0.25):
        out_e0_early = v9_model(**early_inputs)[0]
    v9_runtime.set_control_config(ControlConfigV9.e1_pose_late_decay())
    with torch.no_grad(), _bind_v9(v9_model, data, roles, hand_strength=0.25):
        out_e1_early = v9_model(**early_inputs)[0]
    torch.testing.assert_close(out_e1_early, out_e0_early)

    # E3 external Contact Hand schedule scales hand attention residual cleanly without breaking TypedDenoiseGate
    v9_runtime.set_control_config(ControlConfigV9.e3_hand_schedule())
    diag_e3 = DiagnosticsV9()
    with torch.no_grad(), diag_e3.capture(), _bind_v9(v9_model, data, roles, hand_strength=0.25):
        _ = v9_model(**late_inputs)[0]
    mults = [r['external_multiplier'] for r in diag_e3.hand_attention_records]
    assert all(m > 1.1 for m in mults)


def test_spatial_decoupling_attenuates_pose_in_hand_face_roi_without_zeroing_boundaries(installed):
    _, _, v9_model, v9_runtime = _make_v8_and_v9(installed, ControlConfigV9.e0_baseline())
    roles = ROLES[1]
    data = data_case(roles)
    _, _, inputs, _ = data
    late_inputs = {**inputs, 'timestep': torch.tensor([0.05])}

    # Compare pure spatial decoupling (temporal schedules constant 1.0) vs E0
    spatial_only = ControlConfigV9(
        preset='spatial_only',
        spatial=SpatialDecouplingConfigV9(
            enabled=True,
            beta_hand=Schedule('constant', 0.0, 1.0, 0.70, 0.70),
            beta_face=Schedule('constant', 0.0, 1.0, 0.70, 0.70),
            min_pose_retention=0.25,
            mask_blur_kernel=1,
        ),
    )
    diag_base = DiagnosticsV9()
    with torch.no_grad(), diag_base.capture(), _bind_v9(v9_model, data, roles, hand_strength=0.25):
        out_base = v9_model(**late_inputs)[0]

    v9_runtime.set_control_config(spatial_only)
    diag_sp = DiagnosticsV9()
    with torch.no_grad(), diag_sp.capture(), _bind_v9(v9_model, data, roles, hand_strength=0.25):
        out_sp = v9_model(**late_inputs)[0]

    assert not torch.equal(out_base[:, -8:], out_sp[:, -8:])
    assert len(diag_sp.attenuation_records) > 0
    for rec in diag_sp.attenuation_records:
        assert rec['min'] >= 0.25 - 1e-6
        if rec['hand_roi_mean'] is not None:
            assert rec['hand_roi_mean'] < 0.99

    # Verify body residual inside hand_roi actually decreased
    b_base = diag_base.summary()['rms_ratio_by_branch_phase_roi']['body']['late']['hand_roi']['mean']
    b_sp = diag_sp.summary()['rms_ratio_by_branch_phase_roi']['body']['late']['hand_roi']['mean']
    assert b_sp < b_base


def test_residual_magnitude_cap_enforces_upper_bound(installed):
    _, _, v9_model, v9_runtime = _make_v8_and_v9(installed, ControlConfigV9.e0_baseline())
    roles = ROLES[1]
    data = data_case(roles)
    _, _, inputs, _ = data

    tiny_cap = ControlConfigV9(
        preset='cap_test',
        residual_cap=ResidualCapConfigV9(
            enabled=True,
            mode='active_roi_rms',
            soft=False,
            caps=(('body', 0.005), ('poselink', 0.005), ('contact_hand', 0.005)),
        ),
    )
    v9_runtime.set_control_config(tiny_cap)
    diag = DiagnosticsV9()
    with torch.no_grad(), diag.capture(), _bind_v9(v9_model, data, roles, hand_strength=0.5):
        _ = v9_model(**inputs)[0]

    assert diag.summary()['residual_cap_events']['triggered'] > 0
    for rec in diag.cap_records:
        if rec.get('capped') and 'post_ratio' in rec:
            assert rec['post_ratio'] <= rec['cap'] + 1e-4


def test_v9_gradient_checkpointing_matches_eager(installed):
    _, _, v9_model, v9_runtime = _make_v8_and_v9(installed, ControlConfigV9.e4_spatial_decoupled())
    v9_runtime.contact_hand_adapter.requires_grad_(True)
    v9_runtime.poselink.output_heads['0'].requires_grad_(True)
    roles = ROLES[1]
    data = data_case(roles)
    inputs = {**data[2], 'timestep': torch.tensor([0.2])}

    def run():
        v9_model.zero_grad(set_to_none=True)
        with _bind_v9(v9_model, data, roles, hand_strength=0.25):
            out = v9_model(**inputs)[0]
        out[:, -8:].square().mean().backward()
        grads = {k: p.grad.clone() for k, p in v9_model.named_parameters() if p.grad is not None}
        return out, grads

    eager_out, eager_grads = run()
    assert eager_grads['contact_hand_adapter.feedback.image_query.weight'].abs().sum() > 0
    assert eager_grads['native_v62_poselink.output_heads.0.weight'].abs().sum() > 0
    v9_model.enable_gradient_checkpointing()
    ckpt_out, ckpt_grads = run()
    torch.testing.assert_close(ckpt_out, eager_out)
    assert eager_grads.keys() == ckpt_grads.keys()
    for name in eager_grads:
        torch.testing.assert_close(ckpt_grads[name], eager_grads[name])
    assert v9_model._native_v9_execution.get() is None


def test_v8_to_v9_checkpoint_wrapping_and_v9_strict_reload():
    from src.pose_control.qwen21_full.native_body import NativeBodyConfig, Qwen21NativeBody
    from src.pose_control.qwen21_full.native_dual_runtime import NativeDualRuntime
    from src.pose_control.qwen21_full.native_v5.contracts import NativeConfigV5
    from src.pose_control.qwen21_full.native_v7 import NativeFullRuntimeV7

    layers = tuple(range(6))
    cfg = NativeConfigV5(verification_only=True, hidden_dim=32, num_layers=6, injection_layers=layers)
    body = Qwen21NativeBody(NativeBodyConfig(hidden_dim=32, num_layers=6, injection_layers=layers))
    v7 = NativeFullRuntimeV7(NativeDualRuntime(body=body), cfg, profile='frozen')
    v8 = NativeFullRuntimeV8.from_v7_checkpoint(v7.checkpoint_payload(metadata={}), hand_adapter(), base_sha='a' * 64)
    v8_payload = v8.checkpoint_payload(metadata={})

    v9 = NativeFullRuntimeV9.from_v8_checkpoint(v8_payload, control_config=ControlConfigV9.e4_spatial_decoupled())
    v9_payload = v9.checkpoint_payload(metadata={'source': 'unit_test'})
    rebuilt = NativeFullRuntimeV9.from_checkpoint(v9_payload)
    assert rebuilt.control_config == ControlConfigV9.e4_spatial_decoupled()
    for key, val in rebuilt.state_dict().items():
        if torch.is_tensor(val):
            assert torch.equal(val, v8_payload['state_dict'][key]), key

    with pytest.raises(ValueError, match='V9'):
        NativeFullRuntimeV9.from_checkpoint(v8_payload)
    rebuilt_any = NativeFullRuntimeV9.from_any_checkpoint(v8_payload, control_config=ControlConfigV9.e1_pose_late_decay())
    assert rebuilt_any.control_config == ControlConfigV9.e1_pose_late_decay()
