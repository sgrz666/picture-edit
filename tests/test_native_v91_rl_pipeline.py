"""Tests for scripts/train/run_native_dual_rl_pipeline.py V9.1.1 defaults, prepare, and prelaunch checks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from scripts.train import run_native_dual_rl_pipeline as pipe
from src.pose_control.qwen21_full.native_v91.training import TrainingConfigV91
from tests.test_native_v91_rl_backend import _build_real_v91_runtime


def _make_dual_dataset(root: Path, src_id: str = 'dual_xhs') -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cache_entries = {}
    cache_bindings = {}
    sources = []
    for role in ('train', 'validation', 'test'):
        rows = []
        groups = {}
        role_src_id = f'{src_id}_{role}'
        for i in range(2):
            pid = f'{role}_{i}'
            rows.append({'pair_id': pid, 'video_id': f'vid_{role}_{i}', 'eligible': True})
            groups[pid] = f'vid_{role}_{i}'
            key = f'{role_src_id}\0{pid}'
            cache_entries[key] = {'sha256': '1' * 64}
            cache_bindings[key] = {'sha256': '2' * 64}
        m_path = root / f'{role}.jsonl'
        m_path.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf8')
        g_path = root / f'{role}_groups.json'
        g_path.write_text(json.dumps(groups), encoding='utf8')
        sources.append({
            'source_id': role_src_id,
            'role': role,
            'manifest': {'path': str(m_path), 'sha256': hashlib.sha256(m_path.read_bytes()).hexdigest()},
            'groups': {'path': str(g_path), 'sha256': hashlib.sha256(g_path.read_bytes()).hexdigest()},
        })
    cache_path = root / 'cache-index.json'
    cache_path.write_text(json.dumps({'entries': cache_entries, 'condition_bindings': cache_bindings}), encoding='utf8')
    cfg = {
        'schema': 'native_full_v7_config_v1',
        'qwen_condition_profile': 'dual_4ref',
        'sources': sources,
        'cache_identity': {'path': str(cache_path), 'sha256': hashlib.sha256(cache_path.read_bytes()).hexdigest()},
    }
    cfg_path = root / 'config-dual-rl.json'
    cfg_path.write_text(json.dumps(cfg), encoding='utf8')
    return cfg_path


def test_pipeline_build_rl_args_v911_defaults(tmp_path):
    args = pipe.build_parser().parse_args([
        'train',
        '--exp-root', str(tmp_path / 'exp'),
        '--models', str(tmp_path / 'models'),
        '--spatial-model', str(tmp_path / 'SpatialReward-8B'),
        '--antelope-dir', str(tmp_path / 'antelopev2'),
    ])
    assert args.reward_profile == 'v911_dual'
    assert args.spatial_mode == 'face-id-hand'
    assert args.policy_profile == 'joint-heads'
    assert args.sde_preset == 'distributed'

    cmd = pipe.build_rl_args(args, tmp_path / 'cfg.json', 'cuda:0', action='train', output_dir=tmp_path / 'out')
    assert '--reward-profile' in cmd and cmd[cmd.index('--reward-profile') + 1] == 'v911_dual'
    assert '--spatial-mode' in cmd and cmd[cmd.index('--spatial-mode') + 1] == 'face-id-hand'
    assert '--policy-profile' in cmd and cmd[cmd.index('--policy-profile') + 1] == 'joint-heads'
    assert '--sde-preset' in cmd and cmd[cmd.index('--sde-preset') + 1] == 'distributed'


def test_pipeline_prepare_adapts_v7_data_config_to_v911(tmp_path):
    rt = _build_real_v91_runtime()
    ckpt = tmp_path / 'v911_sft.pt'
    payload = rt.checkpoint_payload(metadata={'completed_updates': 20, 'phase': 'faceid-sft'})
    torch.save(payload, ckpt)
    sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()

    v7_cfg_path = _make_dual_dataset(tmp_path / 'src_data')
    models = tmp_path / 'models'
    antelope = models / 'antelopev2'
    antelope.mkdir(parents=True)

    args = pipe.build_parser().parse_args([
        'prepare',
        '--exp-root', str(tmp_path / 'exp'),
        '--sft-config', str(v7_cfg_path),
        '--sft-checkpoint', str(ckpt),
        '--sft-sha256', sha,
        '--models', str(models),
        '--antelope-dir', str(antelope),
        '--policy-profile', 'joint-heads',
        '--train-limit', '1',
        '--val-limit-data', '1',
        '--test-limit', '1',
    ])
    prepared_path = pipe.run_prepare(args)
    raw = json.loads(prepared_path.read_text(encoding='utf8'))
    parsed = TrainingConfigV91.from_dict(raw)
    assert parsed.schema == 'native_v91_training_v1'
    assert parsed.qwen_condition_profile == 'dual_4ref'
    assert parsed.policy_profile == 'joint-heads'
    assert parsed.initialization == {'path': str(ckpt.resolve()), 'sha256': sha}

    manifest = json.loads((tmp_path / 'exp' / 'data' / 'pipeline-manifest.json').read_text(encoding='utf8'))
    assert manifest['architecture'] == 'native_full_v91'
    assert manifest['counts'] == {'train': 1, 'validation': 1, 'test': 1}


def test_pipeline_prelaunch_environment_check_rejects_missing_assets_and_accepts_ready(tmp_path, monkeypatch):
    exp_root = tmp_path / 'exp'
    py_exe = Path(sys.executable)
    models = tmp_path / 'models'
    antelope = models / 'antelopev2'
    spatial = tmp_path / 'SpatialReward-8B'
    antelope.mkdir(parents=True)
    spatial.mkdir(parents=True)

    args = pipe.build_parser().parse_args([
        'train',
        '--exp-root', str(exp_root),
        '--python', str(py_exe),
        '--models', str(models),
        '--antelope-dir', str(antelope),
        '--spatial-model', str(spatial),
        '--min-free-gib', '0',
        '--min-policy-gib', '10',
        '--min-reward-gib', '10',
    ])
    monkeypatch.setattr(pipe, 'query_gpu_free_mib', lambda: {0: 60000, 1: 60000, 2: 60000})
    monkeypatch.setattr(pipe, 'check_gpu_headroom', lambda *a, **k: None)
    status = pipe.prelaunch_environment_check(args)
    assert status['ok'] is True

    # Missing AdaFace model fails strictly
    args.adaface_model = tmp_path / 'missing_adaface.pt'
    with pytest.raises(FileNotFoundError, match='missing_adaface.pt'):
        pipe.prelaunch_environment_check(args)
