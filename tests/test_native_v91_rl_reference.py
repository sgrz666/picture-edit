"""Tests for V9.1.1 FrozenReference correctness, isolation, and KL computation."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from src.pose_control.qwen21_full.native_rl.backend_protocol import PreparedCondition
from src.pose_control.qwen21_full.native_rl.policy_profiles import resolve_policy_profile, select_catalog_parameters
from src.pose_control.qwen21_full.native_rl.runner import (
    FrozenReference,
    NativeRollout,
    fixed_reference_means,
    update_policy,
)
from src.pose_control.qwen21_full.native_v91 import ControlConfigV91
from src.pose_control.qwen21_full.native_v91.training import NativeBackendV91, ParameterCatalogV91
from tests.test_native_v62_integration import installed as installed62
from tests.test_native_v7_integration import installed
from tests.test_native_v91 import _faceid_condition_for_case, _make_v9_and_v91, _v91_data_case
from tests.test_native_v91_rl_backend import _attach_catalog_base_groups, _make_dummy_pipe


def test_v911_reference_isolation_kl_and_policy_restoration(installed, monkeypatch):
    roles = ('source', 'combined_pose', 'person_0_pose', 'person_1_pose')
    _, _, model, runtime, _ = _make_v9_and_v91(
        installed, control_config_v91=ControlConfigV91.v91_default(), activate_hand=True, activate_faceid=True
    )
    data = _v91_data_case(roles)
    control, opts, inputs, hand = data
    faceid = _faceid_condition_for_case(roles, control=control)

    device = torch.device('cpu')
    pipe = _make_dummy_pipe(model, runtime, control, device=device)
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
        key=('train', 0), pair_id='pair_0', profile='dual_4ref', scene_kind='dual',
        sample={}, batch=batch, pair=pair, options=opts, base_options=SimpleNamespace(identity=False),
        poselink_strength=1.0, condition_fingerprint='fp', control_config_fingerprint='cfp',
        person_binding=((0, 'p0', 0), (1, 'p1', 1)), hand_condition=hand, hand_strength=0.25,
        faceid_condition=faceid, faceid_strength=1.0, control_config=runtime.control_config,
    )

    spec = resolve_policy_profile('joint-heads-gated', scene='dual', interaction_eligible=True, train_semantic_gate=True)
    _, active, param_groups = select_catalog_parameters(backend.catalog, spec, training=True)
    active_ids = {id(p) for p in active}
    frozen = [p for p in dict.fromkeys([*backend.catalog.parameters.values(), *pipe.transformer.parameters()]) if id(p) not in active_ids]
    reference = backend.build_reference(active)

    rollout = NativeRollout(backend, cond, steps=10, sde_step=4, noise_level=0.7)
    rows = [rollout.generate(seed, stochastic=True)[1] for seed in (21, 22)]

    # Capture reference means at no-grad boundary
    means = fixed_reference_means(reference, [(rows, torch.tensor([-1.0, 1.0]), rollout.predict)], noise_level=0.7)

    # Reference forward must require no-grad boundary
    with pytest.raises(RuntimeError, match='no-grad'):
        with reference.use():
            pass

    opt = torch.optim.AdamW(param_groups, lr=1e-3)
    # First update: policy == reference -> KL == 0
    s1 = update_policy(opt, [(rows, torch.tensor([-1.0, 1.0]), rollout.predict)], active, frozen,
                       reference_means=means, beta=0.001)
    assert s1['kl'] == pytest.approx(0.0, abs=1e-7)

    # Snapshot updated policy weights
    updated_copy = [p.detach().clone() for p in active]
    with torch.no_grad(), reference.use():
        # Inside reference.use(): params equal SFT reference, NOT updated policy
        for p, ref_w in zip(active, reference.weights):
            torch.testing.assert_close(p, ref_w, rtol=0, atol=0)
        # Re-evaluating reference means stays identical (no memory contamination)
        means_again = fixed_reference_means(reference, [(rows, None, rollout.predict)], noise_level=0.7)
    for k in means:
        torch.testing.assert_close(means[k], means_again[k], rtol=0, atol=0)

    # Outside reference.use(): updated policy weights are strictly restored
    for p, upd in zip(active, updated_copy):
        torch.testing.assert_close(p, upd, rtol=0, atol=0)

    # Second update: policy moved away from reference -> KL > 0
    s2 = update_policy(opt, [(rows, torch.tensor([-1.0, 1.0]), rollout.predict)], active, frozen,
                       reference_means=means, beta=0.001, check_parity=False)
    assert s2['kl'] > 0.0
