"""Unit tests for the automated large-scale Native V7 dual-person RL pipeline."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / 'scripts/train/run_native_v7_dual_rl_pipeline.py'


def _load_module():
    spec = importlib.util.spec_from_file_location('run_native_v7_dual_rl_pipeline', SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gpu_headroom_and_child_env(tmp_path):
    mod = _load_module()
    stats = {
        0: {'used_mib': 20, 'free_mib': 80000, 'total_mib': 85651, 'util_pct': 0},
        1: {'used_mib': 45000, 'free_mib': 40000, 'total_mib': 85651, 'util_pct': 90},
        2: {'used_mib': 20, 'free_mib': 80000, 'total_mib': 85651, 'util_pct': 0},
    }
    assert mod.check_gpu_headroom(2, 0, gpu_stats=stats) == stats
    with pytest.raises(RuntimeError, match='Policy GPU 1'):
        mod.check_gpu_headroom(1, 0, min_policy_gib=50., gpu_stats=stats)
    with pytest.raises(RuntimeError, match='combined'):
        mod.check_gpu_headroom(1, 1, min_policy_gib=28., min_reward_gib=24., gpu_stats=stats)
    with pytest.raises(RuntimeError, match='not visible'):
        mod.check_gpu_headroom(3, 0, gpu_stats=stats)

    env_split, rdev_split = mod.child_env(tmp_path, 2, 0)
    assert env_split['PYTHONNOUSERSITE'] == '1'
    assert env_split['CUDA_VISIBLE_DEVICES'] == '2,0'
    assert rdev_split == 'cuda:1'

    env_same, rdev_same = mod.child_env(tmp_path, 0, 0)
    assert env_same['PYTHONNOUSERSITE'] == '1'
    assert env_same['CUDA_VISIBLE_DEVICES'] == '0'
    assert rdev_same == 'cuda:0'


def test_select_distinct_groups_and_build_rl_args(tmp_path):
    mod = _load_module()
    rows = [{'pair_id': f'p{i}'} for i in range(6)]
    groups = {'p0': 'g0', 'p1': 'g0', 'p2': 'g1', 'p3': 'g2', 'p4': 'g3', 'p5': 'g3'}
    all_rows, all_g = mod.select_distinct_groups(rows, groups, 0)
    assert len(all_rows) == 6 and len(all_g) == 6
    sub_rows, sub_g = mod.select_distinct_groups(rows, groups, 3)
    assert len(sub_rows) == 3 and len(set(sub_g.values())) == 3

    args = mod.build_parser().parse_args(['run', '--exp-root', str(tmp_path)])
    cmd = mod.build_rl_args(args, tmp_path / 'cfg.json', 'cuda:1', action='train', output_dir=tmp_path / 'seg')
    pairs = {cmd[i]: cmd[i + 1] for i in range(len(cmd) - 1) if cmd[i].startswith('--')}
    assert pairs['--reward-profile'] == 'dual-unlabeled'
    assert pairs['--background-weight'] == '0.14'
    assert pairs['--spatial-weight'] == '0.25'
    assert pairs['--spatial-min-hand-px'] == '36.0'
    assert pairs['--spatial-min-face-px'] == '48.0'
    assert pairs['--sampling-mode'] == 'stratified'
    assert pairs['--max-replay-kl'] == '0.05'
    assert pairs['--pose-device'] == 'cuda:1'
    assert pairs['--spatial-device'] == 'cuda:1'


def test_latest_commit_state_multi_segment(tmp_path):
    mod = _load_module()
    seg1 = tmp_path / 'segment-001'
    seg2 = tmp_path / 'segment-002'
    seg1.mkdir()
    seg2.mkdir()
    (seg1 / 'update-000005-batch-000003.commit.json').write_text(json.dumps({
        'resumable': True, 'counters': {'optimizer_updates': 5, 'rollout_batches': 3},
        'checkpoint': {'path': str(seg1 / 'update-000005.pt')},
    }))
    (seg2 / 'update-000010-batch-000006.commit.json').write_text(json.dumps({
        'resumable': True, 'counters': {'optimizer_updates': 10, 'rollout_batches': 6},
        'checkpoint': {'path': str(seg2 / 'update-000010.pt')},
    }))
    state = mod.latest_commit_state(tmp_path)
    assert state['terminal'] is None
    assert state['latest_resumable']['segment'] == 'segment-002'
    assert state['latest_resumable']['marker']['counters']['optimizer_updates'] == 10

    (seg2 / 'summary.json').write_text(json.dumps({'stop': 'budget', 'optimizer_updates': 10}))
    state2 = mod.latest_commit_state(tmp_path)
    assert state2['terminal'] is not None and state2['terminal']['summary']['stop'] == 'budget'


def test_run_prepare_verifies_commit_and_custom_test_manifest(tmp_path):
    mod = _load_module()
    ckpt = tmp_path / 'sft_u2000.pt'
    ckpt.write_bytes(b'dummy-sft-weights')
    sha = hashlib.sha256(b'dummy-sft-weights').hexdigest()
    ckpt.with_suffix('.commit.json').write_text(json.dumps({'checkpoint': {'path': str(ckpt), 'sha256': sha}}))

    src_dir = tmp_path / 'src_data'
    src_dir.mkdir()
    entries, bindings = {}, {}
    sources = []
    for role in ('train', 'validation', 'test'):
        rows = [{'pair_id': f'{role}_{i}', 'video_id': f'v_{role}_{i}'} for i in range(4)]
        m_ref = mod.write_jsonl(src_dir / f'{role}.jsonl', rows)
        g_ref = mod.write_json(src_dir / f'{role}-groups.json', {r['pair_id']: r['video_id'] for r in rows})
        for r in rows:
            key = f"{role}\0{r['pair_id']}"
            entries[key] = {'path': f'/cache/{role}/{r["pair_id"]}.pt'}
            bindings[key] = {'condition_sha256': 'a' * 64}
        sources.append({'source_id': role, 'role': role, 'manifest': m_ref, 'groups': g_ref})
    cache_ref = mod.write_json(src_dir / 'cache-index.json', {'entries': entries, 'condition_bindings': bindings})
    sft_cfg = tmp_path / 'S3-ready.json'
    mod.write_json(sft_cfg, {'sources': sources, 'cache_identity': cache_ref, 'initialization': {}})

    # Custom curated test manifest (2 of the 4 test rows)
    curated = src_dir / 'panel-test.jsonl'
    mod.write_jsonl(curated, [{'pair_id': 'test_1', 'video_id': 'v_test_1'}, {'pair_id': 'test_3', 'video_id': 'v_test_3'}])

    exp_root = tmp_path / 'exp1'
    args = mod.build_parser().parse_args([
        'prepare', '--exp-root', str(exp_root),
        '--sft-config', str(sft_cfg), '--sft-checkpoint', str(ckpt), '--sft-sha256', sha,
        '--test-manifest', str(curated),
    ])
    cfg_path = mod.run_prepare(args)
    prepared = json.loads(cfg_path.read_text(encoding='utf8'))
    assert prepared['initialization']['sha256'] == sha
    manifest = json.loads((exp_root / 'data/pipeline-manifest.json').read_text(encoding='utf8'))
    assert manifest['counts'] == {'train': 4, 'validation': 4, 'test': 2}

    # Wrong pinned sha must fail fast
    bad_args = mod.build_parser().parse_args([
        'prepare', '--exp-root', str(tmp_path / 'exp2'),
        '--sft-config', str(sft_cfg), '--sft-checkpoint', str(ckpt), '--sft-sha256', '0' * 64,
    ])
    with pytest.raises(ValueError, match='differs from pinned'):
        mod.run_prepare(bad_args)

    # Fast preflight subset slicing keeps full config intact and shrinks large datasets
    pre_cfg = mod._preflight_config(exp_root, cfg_path, max_train=2, max_val=1)
    assert pre_cfg != cfg_path and pre_cfg.is_file()
    pre_data = json.loads(pre_cfg.read_text(encoding='utf8'))
    train_src = next(s for s in pre_data['sources'] if s['role'] == 'train')
    assert len(mod.read_jsonl(Path(train_src['manifest']['path']))) == 2
