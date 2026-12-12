"""Tests for ParameterCatalogV91, RL policy profiles, per-module gradients, and frozen audits."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from src.pose_control.qwen21_full.native_rl.backend_protocol import PreparedCondition
from src.pose_control.qwen21_full.native_rl.policy_profiles import (
    DEFAULT_BRANCH_LRS,
    POLICY_PROFILES,
    audit_frozen_parameters,
    build_optimizer,
    resolve_policy_profile,
    select_catalog_parameters,
    snapshot_frozen_parameters,
)
from src.pose_control.qwen21_full.native_rl.runner import NativeRollout, update_policy
from src.pose_control.qwen21_full.native_v91 import ControlConfigV91
from src.pose_control.qwen21_full.native_v91.training import NativeBackendV91, ParameterCatalogV91
from tests.test_native_v62_integration import installed as installed62
from tests.test_native_v7_integration import installed
from tests.test_native_v91 import _faceid_condition_for_case, _make_v9_and_v91, _v91_data_case
from tests.test_native_v91_rl_backend import _attach_catalog_base_groups, _build_real_v91_runtime, _make_dummy_pipe


def test_parameter_catalog_and_all_policy_profiles():
    runtime = _build_real_v91_runtime()
    catalog = ParameterCatalogV91(runtime)
    assert len(catalog.rows) == len(dict(runtime.named_parameters()))

    expected_branches = {
        'geometry-only': {'body', 'poselink', 'interaction'},
        'hand-only': {'hand'},
        'faceid-only': {'faceid'},
        'local-only': {'hand', 'faceid'},
        'joint-heads': {'body', 'poselink', 'interaction', 'hand', 'faceid'},
        'joint-heads-gated': {'body', 'poselink', 'interaction', 'hand', 'faceid', 'semantic_gate'},
    }
    for profile in POLICY_PROFILES:
        spec = resolve_policy_profile(profile, scene='dual', interaction_eligible=True)
        assert set(spec.branches) == expected_branches[profile]
        active_names, active, groups = select_catalog_parameters(catalog, spec, training=True)
        opt = build_optimizer(groups)
        assert opt is not None
        assert {id(p) for g in opt.param_groups for p in g['params']} == {id(p) for p in active}
        for g in opt.param_groups:
            assert g['lr'] == pytest.approx(DEFAULT_BRANCH_LRS[g['branch']])
            # Encoders / resampler / K,V must NEVER appear in active_names
            assert not any('.resampler.' in n or '.k_proj.' in n or '.v_proj.' in n or '.joint_graph.' in n for n in g['names'])
        catalog.assert_flags(active_names)


def test_real_backward_gradients_zero_init_step2_and_frozen_audit(installed, monkeypatch):
    roles = ('source', 'combined_pose', 'person_0_pose', 'person_1_pose')
    # Start with zero-initialized FaceID (activate_faceid=False) to verify step 1 vs step 2 gradient flow!
    _, _, model, runtime, _ = _make_v9_and_v91(
        installed, control_config_v91=ControlConfigV91.v91_default(), activate_hand=True, activate_faceid=False
    )
    data = _v91_data_case(roles)
    control, opts, inputs, hand = data
    faceid = _faceid_condition_for_case(roles, control=control)

    device = torch.device('cpu')
    pipe = _make_dummy_pipe(model, runtime, control, device=device)
    model.enable_gradient_checkpointing()
    prepared = control.to(device=device)
    monkeypatch.setattr(runtime, 'encode', lambda *a, **k: prepared)

    pair = {
        'qwen_condition_profile': 'dual_4ref',
        'reference_latents': inputs['hidden_states'][:, :32],
        'reference_roles': roles,
        'reference_canvas_ids': control.pose.canvas_ids * len(roles),
        'target_canvas_id': control.pose.canvas_ids[0],
        'target_token_hw': (2, 4),
        'source_token_hw': (2, 4),
        'reference_token_hws': ((2, 4),) * len(roles),
        'source_latent': inputs['hidden_states'][:, :8],
        'img_mask': inputs['img_mask'],
        'prompt_embeds': inputs['encoder_hidden_states'],
        'prompt_mask': inputs['encoder_hidden_states_mask'],
        'condition_sha256': 'c' * 64,
    }
    batch = {
        'local_condition_v4': SimpleNamespace(metadata=[{'target_canvas_id': control.pose.canvas_ids[0]}]),
        'valid_image_mask': control.spatial.valid_pixels,
    }
    backend = NativeBackendV91.__new__(NativeBackendV91)
    backend.device, backend.pipe, backend.runtime = device, pipe, _attach_catalog_base_groups(runtime)
    backend.catalog = ParameterCatalogV91(runtime)
    backend.config = SimpleNamespace(generation_seed=42)
    backend._condition_cache = {}
    cond = PreparedCondition(
        key=('train', 0), pair_id='pair_0', profile='dual_4ref', scene_kind='dual',
        sample={}, batch=batch, pair=pair, options=opts, base_options=SimpleNamespace(identity=False),
        poselink_strength=1.0, condition_fingerprint='fp', control_config_fingerprint='cfp',
        person_binding=((0, 'p0', 0), (1, 'p1', 1)), hand_condition=hand, hand_strength=0.25,
        faceid_condition=faceid, faceid_strength=1.0, control_config=runtime.control_config,
    )

    spec = resolve_policy_profile('joint-heads-gated', scene='dual', interaction_eligible=True, train_semantic_gate=True)
    _, active, groups = select_catalog_parameters(backend.catalog, spec, training=True)
    active_ids = {id(p) for p in active}
    frozen = [p for p in dict.fromkeys([*backend.catalog.parameters.values(), *pipe.transformer.parameters()]) if id(p) not in active_ids]
    frozen_snap = snapshot_frozen_parameters(pipe.transformer.named_parameters())
    opt = torch.optim.AdamW(groups, lr=1e-2)

    rollout = NativeRollout(backend, cond, steps=10, sde_step=4, noise_level=0.7)
    rows = [rollout.generate(seed, stochastic=True)[1] for seed in (31, 32)]

    # Update 1 (zero-init FaceID up.weight -> faceid head gets nonzero grad, semantic_gate gets 0 grad on step 1)
    s1 = update_policy(opt, [(rows, torch.tensor([-1.0, 1.0]), rollout.predict)], active, frozen,
                       beta=0.0, frozen_named_parameters=pipe.transformer.named_parameters(),
                       frozen_snapshot=frozen_snap)
    assert s1['grad_norm_by_branch']['faceid'] > 0.0
    assert s1['grad_norm_by_branch']['semantic_gate'] == 0.0
    assert s1['frozen_audit']['ok'] is True

    # Update 2 (now up.weight is nonzero -> semantic_gate receives nonzero grad too!)
    s2 = update_policy(opt, [(rows, torch.tensor([-1.0, 1.0]), rollout.predict)], active, frozen,
                       beta=0.0, check_parity=False,
                       frozen_named_parameters=pipe.transformer.named_parameters(),
                       frozen_snapshot=frozen_snap)
    assert s2['grad_norm_by_branch']['semantic_gate'] > 0.0
    assert s2['parameter_delta_by_branch']['faceid']['delta_l2'] > 0.0
    assert s2['parameter_delta_by_branch']['hand']['delta_l2'] > 0.0
    assert audit_frozen_parameters(pipe.transformer.named_parameters(), frozen_snap)['ok'] is True

    # P2 experimental: decoupled per-branch advantage isolation
    s3 = update_policy(
        opt,
        [(rows, torch.tensor([-1.0, 1.0]), rollout.predict)],
        active,
        frozen,
        beta=0.0,
        check_parity=False,
        branch_advantages={
            'faceid': [torch.tensor([1.0, -1.0])],
            'hand': [torch.tensor([-1.0, 1.0])],
        },
    )
    assert s3['grad_norm_by_branch']['faceid'] > 0.0
    assert s3['grad_norm_by_branch']['hand'] > 0.0
