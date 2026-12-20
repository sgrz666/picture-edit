"""Tests for V9.1.1 Rollout/Replay parity, Hand/FaceID Memory lifecycle, and SDE presets."""
from __future__ import annotations

from functools import partial
from types import SimpleNamespace

import pytest
import torch

from src.pose_control.qwen21_full.native_rl.backend_protocol import PreparedCondition
from src.pose_control.qwen21_full.native_rl.objective import transition
from src.pose_control.qwen21_full.native_rl.policy_profiles import resolve_policy_profile, select_catalog_parameters
from src.pose_control.qwen21_full.native_rl.runner import (
    SDE_PRESETS,
    NativeRollout,
    Replay,
    audit_replay,
    update_policy,
)
from src.pose_control.qwen21_full.native_v91 import ControlConfigV91, bind_native_full_v91
from src.pose_control.qwen21_full.native_v91.training import NativeBackendV91, ParameterCatalogV91
from tests.test_native_v62_integration import installed as installed62
from tests.test_native_v7_integration import installed
from tests.test_native_v91 import _faceid_condition_for_case, _make_v9_and_v91, _v91_data_case
from tests.test_native_v91_rl_backend import _attach_catalog_base_groups, _make_dummy_pipe


def test_v911_rollout_replay_parity_and_memory_lifecycle(installed, monkeypatch):
    roles = ('source', 'combined_pose', 'person_0_pose', 'person_1_pose')
    _, _, model, runtime, _ = _make_v9_and_v91(
        installed, control_config_v91=ControlConfigV91.v91_default(), activate_hand=True, activate_faceid=True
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
    backend.device = device
    backend.pipe = pipe
    backend.runtime = _attach_catalog_base_groups(runtime)
    backend.catalog = ParameterCatalogV91(runtime)
    backend.config = SimpleNamespace(generation_seed=42, contact_hand_strength=0.25, faceid_strength=1.0)
    backend._condition_cache = {}

    cond = PreparedCondition(
        key=('train', 0),
        pair_id='pair_0',
        profile='dual_4ref',
        scene_kind='dual',
        sample={},
        batch=batch,
        pair=pair,
        options=opts,
        base_options=SimpleNamespace(identity=False),
        poselink_strength=1.0,
        condition_fingerprint='cond_fp_1',
        control_config_fingerprint='ctrl_fp_1',
        person_binding=((0, 'p0', 0), (1, 'p1', 1)),
        hand_condition=hand,
        hand_hashes=(),
        hand_support=None,
        hand_strength=0.25,
        hand_condition_identity={'schema': 'contact_hand_v3'},
        faceid_condition=faceid,
        faceid_strength=1.0,
        faceid_cache_identity={'faceid_schema': 'native_faceid_v1_1'},
        control_config=runtime.control_config,
    )

    rollout = NativeRollout(backend, cond, steps=40, sde_step=18, noise_level=0.7)
    rows = [rollout.generate(seed, stochastic=True)[1] for seed in (11, 12)]
    assert all(r.condition_fingerprint == 'cond_fp_1' for r in rows)
    assert all(r.control_config_fingerprint == 'ctrl_fp_1' for r in rows)
    assert all(r.sde_step == 18 and r.sde_config == {'steps': 40, 'sde_step': 18, 'noise_level': 0.7} for r in rows)
    assert all(r.faceid_cache_identity == {'faceid_schema': 'native_faceid_v1_1'} for r in rows)
    assert all(r.hand_condition_identity == {'schema': 'contact_hand_v3'} for r in rows)

    # Audit replay parity before any parameter update: |ratio - 1| <= 1e-4
    max_err = audit_replay([(rows, torch.tensor([1.0, -1.0]), rollout.predict)], noise_level=0.7, tolerance=1e-4)
    assert max_err <= 1e-4

    # Check sigma correspondence: t / 1000 == sigma
    for r in rows:
        assert abs(r.timestep / 1000.0 - r.sigma) <= 1e-5

    # Mismatched condition fingerprint in Replay must be rejected
    bad_row = Replay(rows[0].state, rows[0].action, rows[0].old_log_prob, rows[0].timestep,
                     rows[0].sigma, rows[0].next_sigma, condition_fingerprint='wrong')
    with pytest.raises(ValueError, match='condition_fingerprint'):
        rollout.predict(bad_row)

    # Verify Hand + FaceID parameters receive gradients when memory is recomputed during Replay
    spec = resolve_policy_profile('joint-heads', scene='dual', interaction_eligible=True)
    _, active, param_groups = select_catalog_parameters(backend.catalog, spec, training=True)
    active_ids = {id(p) for p in active}
    frozen = [p for p in dict.fromkeys([*backend.catalog.parameters.values(), *pipe.transformer.parameters()]) if id(p) not in active_ids]
    opt = torch.optim.AdamW(param_groups)
    stats = update_policy(opt, [(rows, torch.tensor([-1.0, 1.0]), rollout.predict)], active, frozen, beta=0.0)
    assert stats['max_ratio_error'] <= 1e-4
    assert stats['grad_norm_by_branch']['hand'] > 0.0
    assert stats['grad_norm_by_branch']['faceid'] > 0.0
    assert stats['grad_norm_by_branch']['body'] > 0.0
    assert stats['grad_norm_by_branch']['poselink'] > 0.0


def test_sde_cycle_presets_and_validation():
    import argparse
    from src.pose_control.qwen21_full.native_rl.runner import add_sde_arguments, configure_sde

    assert SDE_PRESETS == {'early': (5, 9, 14), 'distributed': (5, 18, 31), 'detail': (22, 27, 31)}
    historical = {'early': [1, 2, 3], 'distributed': [1, 4, 7], 'detail': [5, 6, 7]}
    for name, expected in SDE_PRESETS.items():
        p = argparse.ArgumentParser()
        add_sde_arguments(p)
        args = p.parse_args(['--sde-preset', name])
        assert configure_sde(p, args, steps=40, default=(14,)) == list(expected)
        assert configure_sde(p, args, steps=10, default=(3,)) == historical[name]
