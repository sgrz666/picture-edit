"""Tests for V9.1/V9.1.1 SFT checkpoint loading, lineage verification, and RL commit/restore."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random

import pytest
import torch

from src.pose_control.native_faceid.contracts import FACEID_SCHEMA, FACEID_SCHEMA_V1
from src.pose_control.qwen21_full.native_rl import checkpointing as rl_ckpt
from src.pose_control.qwen21_full.native_rl.runner import RunCounters
from src.pose_control.qwen21_full.native_v91 import (
    ARCHITECTURE,
    ControlConfigV91,
    NativeFullRuntimeV91,
)
from src.pose_control.qwen21_full.native_v91.training import (
    SCHEMA as V91_CONFIG_SCHEMA,
    load_v91_sft_checkpoint,
)
from tests.test_native_v91_rl_backend import _build_real_v91_runtime


def _sha256_file(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_load_v91_sft_checkpoint_init_vs_trained_and_lineage(tmp_path):
    runtime = _build_real_v91_runtime()
    init_payload = runtime.checkpoint_payload(
        metadata={
            'inheritance': {'parent': 'v8.pt'},
            'completed_updates': 0,
            'phase': 'native-v911-faceid-init',
        }
    )
    init_path = tmp_path / 'init.pt'
    torch.save(init_payload, init_path)
    init_ref = {'path': str(init_path), 'sha256': _sha256_file(init_path)}

    # Allowed when require_sft_trained=False (e.g., geometry-only / hand-only / smoke)
    saved, verified_ref, lineage = load_v91_sft_checkpoint(
        init_ref, config_schema=V91_CONFIG_SCHEMA, require_sft_trained=False
    )
    assert saved['architecture'] == ARCHITECTURE
    assert verified_ref == init_ref
    assert lineage['faceid_schema'] == FACEID_SCHEMA
    assert lineage['completed_updates'] == 0

    # Rejected when require_sft_trained=True for untrained init checkpoint
    with pytest.raises(ValueError, match='FaceID SFT'):
        load_v91_sft_checkpoint(init_ref, config_schema=V91_CONFIG_SCHEMA, require_sft_trained=True)

    # Trained SFT checkpoint passes require_sft_trained=True and records lineage
    sft_payload = {
        **runtime.checkpoint_payload(metadata={'completed_updates': 120, 'phase': 'faceid-sft', 'parent': 'init.pt'}),
        'training_state': {'stage_update': 120, 'global_update': 120, 'config': {'stage': {'stage_id': 'S3'}}},
    }
    sft_path = tmp_path / 'sft_trained.pt'
    torch.save(sft_payload, sft_path)
    sft_ref = {'path': str(sft_path), 'sha256': _sha256_file(sft_path)}
    _, _, sft_lineage = load_v91_sft_checkpoint(
        sft_ref, config_schema=V91_CONFIG_SCHEMA, require_sft_trained=True
    )
    assert sft_lineage['completed_updates'] == 120
    assert sft_lineage['stage'] == 'S3'
    assert sft_lineage['parent'] == 'init.pt'


def test_load_v91_sft_checkpoint_rejects_bad_schema_sha_and_rl_payload(tmp_path):
    runtime = _build_real_v91_runtime()
    payload = runtime.checkpoint_payload(metadata={'completed_updates': 10})
    bad_schema_payload = {**payload, 'runtime_config': {**payload['runtime_config'], 'faceid_schema': 'unknown_v99'}}
    bad_path = tmp_path / 'bad_schema.pt'
    torch.save(bad_schema_payload, bad_path)
    with pytest.raises(ValueError, match='FaceID schema'):
        load_v91_sft_checkpoint({'path': str(bad_path), 'sha256': _sha256_file(bad_path)}, config_schema=V91_CONFIG_SCHEMA)

    rl_payload = {**payload, 'native_rl_state': {'counters': {}}}
    rl_path = tmp_path / 'already_rl.pt'
    torch.save(rl_payload, rl_path)
    with pytest.raises(ValueError, match='original native_full_v91'):
        load_v91_sft_checkpoint({'path': str(rl_path), 'sha256': _sha256_file(rl_path)}, config_schema=V91_CONFIG_SCHEMA)

    good_path = tmp_path / 'good.pt'
    torch.save(payload, good_path)
    with pytest.raises(ValueError, match='SHA'):
        load_v91_sft_checkpoint({'path': str(good_path), 'sha256': '0' * 64}, config_schema=V91_CONFIG_SCHEMA)


def test_v91_rl_save_and_strict_restore_checkpoint(tmp_path):
    runtime = _build_real_v91_runtime()
    other_runtime = _build_real_v91_runtime()
    hand_out_param = next(p for n, p in runtime.contact_hand_adapter.named_parameters() if n.startswith('output.'))
    other_hand_param = next(p for n, p in other_runtime.contact_hand_adapter.named_parameters() if n.startswith('output.'))
    face_out_param = next(p for n, p in runtime.faceid_adapter.named_parameters() if n.startswith('attention.output_heads.'))
    other_face_param = next(p for n, p in other_runtime.faceid_adapter.named_parameters() if n.startswith('attention.output_heads.'))
    params = [hand_out_param, face_out_param]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=1e-5)
    loss = sum(p.float().pow(2).sum() for p in params)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    selector = random.Random(123)
    counters = RunCounters()
    counters.rollout(3)
    counters.updated(2)
    identity = {'sft_reference': {'sha256': 'a' * 64}, 'policy_profile': 'joint-heads'}
    payload = runtime.checkpoint_payload(metadata={'rl_test': True})
    ref = rl_ckpt.save_checkpoint(
        tmp_path,
        payload,
        opt,
        selector,
        counters,
        identity=identity,
        selection={'baseline': {'pose': 0.5}},
        pending=None,
        resumable=True,
    )

    commit_file = Path(ref['path']).with_suffix('.commit.json')
    assert commit_file.is_file()
    commit = json.loads(commit_file.read_text(encoding='utf8'))
    assert commit['schema'] == rl_ckpt.SCHEMA
    assert commit['checkpoint']['sha256'] == ref['sha256']

    loaded, verified = rl_ckpt.load_checkpoint(ref)
    assert verified == ref

    other_params = [
        other_hand_param,
        other_face_param,
    ]
    other_opt = torch.optim.AdamW(other_params, lr=1e-5)
    restored_counters, restored_pending = rl_ckpt.restore_checkpoint(
        loaded, other_runtime, other_opt, selector, identity
    )
    assert restored_counters.record() == counters.record()
    assert restored_pending is None
    torch.testing.assert_close(other_params[0], params[0], rtol=0, atol=0)
    torch.testing.assert_close(other_params[1], params[1], rtol=0, atol=0)

    # Incompatible identity must be strictly rejected
    with pytest.raises(ValueError, match='identity'):
        rl_ckpt.restore_checkpoint(loaded, other_runtime, other_opt, selector, {**identity, 'policy_profile': 'hand-only'})
