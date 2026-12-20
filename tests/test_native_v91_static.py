"""Residual writes must be independent of every Qwen stream, including on replay."""
from copy import deepcopy
from dataclasses import asdict, replace

import pytest
import torch

from src.pose_control.residual_ablation import ResidualScales, residual_ablation
from src.pose_control.qwen21_full.native_v9.contracts import ResidualCapConfigV9
from src.pose_control.qwen21_full.native_v91 import ControlConfigV91, NativeFullRuntimeV91
from tests.test_native_v7_integration import ROLES, installed, installed62
from tests.test_native_v91 import (
    _bind_v91, _faceid_condition_for_case, _make_v9_and_v91, _v91_data_case,
)
from tests.test_native_v91_rl_backend import _build_real_v91_runtime


def _active_case(installed, config):
    roles = ROLES[1]
    _, _, model, runtime, report = _make_v9_and_v91(
        installed, control_config_v91=config, activate_hand=True, activate_faceid=True,
    )
    control, options, inputs, hand = _v91_data_case(roles)
    options = replace(options, interaction=True)
    control = replace(
        control, relation=torch.randn_like(control.relation),
        relation_valid=torch.ones_like(control.relation_valid),
        metadata=({'options': asdict(options)},),
    ).validate()
    with torch.no_grad():
        for head in runtime.interaction_head.output_heads:
            head.weight.normal_(std=.01)
    face = _faceid_condition_for_case(roles, control=control)
    return model, runtime, report, (control, options, inputs, hand), face


@pytest.mark.parametrize('config', [
    ControlConfigV91.v91_default(),
    ControlConfigV91.v91_e0_compat(),
    *[replace(
        ControlConfigV91.v91_hand_spatial(), face_id_residual_cap=1e-5, face_id_cap_mode=face,
        residual_cap=ResidualCapConfigV9(
            enabled=True, mode=mode,
            caps=tuple((key, 1e-4) for key in ('body', 'poselink', 'interaction', 'contact_hand')),
        ),
    ) for mode, face in [('per_token_norm', 'per_person_roi_rms'), ('active_roi_rms', 'joint_roi_rms')]],
], ids=['default', 'constant', 'token-cap', 'roi-cap'])
def test_five_static_residuals_are_nonzero_and_independent_of_qwen(installed, config):
    model, runtime, report, data, face = _active_case(installed, config)
    inputs = data[2]
    other = {**inputs, 'hidden_states': torch.randn_like(inputs['hidden_states']) * 7,
             'encoder_hidden_states': torch.randn_like(inputs['encoder_hidden_states']) * 3}

    def run(batch):
        writes = {}

        def capture(branch, layer, raw, actual, hidden, positions):
            assert (branch, layer) not in writes
            writes[branch, layer] = actual.detach().clone()

        with torch.no_grad(), _bind_v91(model, data, ROLES[1], face), residual_ablation(ResidualScales(), capture):
            out = model(**batch)[0]
        # The normal route must be identical, even for the old E0 fast path.
        with torch.no_grad(), _bind_v91(model, data, ROLES[1], face):
            assert torch.equal(model(**batch)[0], out)
        return out, writes

    original, first = run(inputs)
    changed, second = run(other)
    assert not torch.equal(original[:, -8:], changed[:, -8:])
    expected = {(key, layer) for key in ('body', 'interaction', 'poselink') for layer in range(6)}
    expected |= {(key, layer) for key in ('hand', 'face') for layer in (0, 3)}
    assert first.keys() == second.keys() == expected
    for key, delta in first.items():
        assert torch.isfinite(delta).all() and delta.count_nonzero(), key
        assert torch.equal(delta, second[key]), key
    assert report['residual_source'] == 'condition_only_v1'
    for block in model.transformer_blocks:
        assert not block.attn.norm_q._forward_hooks
        assert not block.attn.to_out[0]._forward_pre_hooks


def test_static_checkpoint_upgrades_only_known_headers():
    runtime = _build_real_v91_runtime()
    payload = runtime.checkpoint_payload(metadata={})
    cfg = payload['runtime_config']
    assert cfg['control_config_v91'].pop('residual_source') == 'condition_only_v1'
    payload['state_dict']['_extra_state'] = deepcopy(cfg)
    with pytest.warns(UserWarning, match='condition_only'):
        loaded = NativeFullRuntimeV91.from_checkpoint(payload)
    assert 'residual_source' not in cfg['control_config_v91']
    for key, val in loaded.state_dict().items():
        if torch.is_tensor(val):
            assert torch.equal(val, payload['state_dict'][key]), key
    assert loaded.get_extra_state()['control_config_v91']['residual_source'] == 'condition_only_v1'
    cfg['control_config_v91']['residual_source'] = 'unknown'
    with pytest.raises(ValueError, match='residual_source'):
        NativeFullRuntimeV91.from_checkpoint(payload)
