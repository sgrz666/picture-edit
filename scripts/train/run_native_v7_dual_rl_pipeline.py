#!/usr/bin/env python3
"""Automated, resume-safe pipeline for large-scale Native V7 dual-person RL.

Orchestrates:
  prepare -> check-data -> preflight -> train (auto-resume across immutable segments) -> eval-test

Key operational safeguards:
- Pins and SHA256-verifies an explicit committed Native V7 SFT checkpoint (never follows mutable `latest`).
- Sets `PYTHONNOUSERSITE=1` in the launcher and all child processes to block `~/.local` site-packages drift.
- Checks free VRAM headroom on `--policy-gpu` and `--reward-gpu` before launching GPU phases.
- Never overwrites prior outputs: automatic recovery resumes into a new `output/segment-XXX` directory.
- Redirects logs directly to files (never pipes through `tee` over SSH) and holds an exclusive lockfile.
- Automatically renders and scores SFT vs RL on the held-out `test` split with side-by-side panels.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.pose_control.rl_schedule import DENOISING_STEPS, EARLY_SDE

TERMINAL_STOPS = frozenset({'budget', 'ode_regression', 'kl_instability', 'storage_budget', 'no_reward_signal'})


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf8')
    tmp.replace(path)
    return {'path': str(path.resolve()), 'sha256': file_sha(path)}


def write_jsonl(path: Path, rows: list[dict]) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n', encoding='utf8')
    return {'path': str(path.resolve()), 'sha256': file_sha(path)}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding='utf8').splitlines() if line.strip()]


def query_gpu_free_mib() -> dict[int, dict]:
    """Query free/used VRAM (MiB) per physical GPU via nvidia-smi."""
    out = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,memory.used,memory.free,memory.total,utilization.gpu',
         '--format=csv,noheader,nounits'],
        text=True,
    )
    info = {}
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 5:
            continue
        idx = int(parts[0])
        info[idx] = {
            'used_mib': int(parts[1]),
            'free_mib': int(parts[2]),
            'total_mib': int(parts[3]),
            'util_pct': int(parts[4]),
        }
    return info


def check_gpu_headroom(policy_gpu: int, reward_gpu: int, *, min_policy_gib: float = 28., min_reward_gib: float = 24.,
                       gpu_stats: dict[int, dict] | None = None) -> dict:
    stats = query_gpu_free_mib() if gpu_stats is None else gpu_stats
    for gpu in (policy_gpu, reward_gpu):
        if gpu not in stats:
            raise RuntimeError(f'GPU {gpu} not visible in nvidia-smi (available: {sorted(stats)})')
    if policy_gpu == reward_gpu:
        needed_gib = min_policy_gib + min_reward_gib
        free_gib = stats[policy_gpu]['free_mib'] / 1024.
        if free_gib < needed_gib:
            raise RuntimeError(
                f'GPU {policy_gpu} has {free_gib:.1f} GiB free, below combined {needed_gib:.1f} GiB requirement'
            )
    else:
        p_free = stats[policy_gpu]['free_mib'] / 1024.
        r_free = stats[reward_gpu]['free_mib'] / 1024.
        if p_free < min_policy_gib:
            raise RuntimeError(f'Policy GPU {policy_gpu} has {p_free:.1f} GiB free (< {min_policy_gib:.1f} GiB)')
        if r_free < min_reward_gib:
            raise RuntimeError(f'Reward GPU {reward_gpu} has {r_free:.1f} GiB free (< {min_reward_gib:.1f} GiB)')
    return stats


def child_env(code_root: Path, policy_gpu: int, reward_gpu: int) -> tuple[dict[str, str], str]:
    """Build isolated subprocess environment with PYTHONNOUSERSITE=1 and GPU mapping."""
    env = {k: v for k, v in os.environ.items() if k not in ('PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV')}
    env['PYTHONNOUSERSITE'] = '1'
    env['PYTHONPATH'] = str(code_root.resolve())
    if policy_gpu == reward_gpu:
        env['CUDA_VISIBLE_DEVICES'] = str(policy_gpu)
        reward_device = 'cuda:0'
    else:
        env['CUDA_VISIBLE_DEVICES'] = f'{policy_gpu},{reward_gpu}'
        reward_device = 'cuda:1'
    return env, reward_device


@contextmanager
def exclusive_lock(lock_path: Path):
    """Advisory non-blocking lockfile to prevent duplicate concurrent pipeline runs."""
    import fcntl

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open('a+', encoding='utf8')
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        raise RuntimeError(f'Another pipeline process already holds {lock_path}') from exc
    try:
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps({'pid': os.getpid(), 'started_at': utc_now()}) + '\n')
        handle.flush()
        yield
    finally:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


def select_distinct_groups(rows: list[dict], groups: dict[str, str], limit: int) -> tuple[list[dict], dict[str, str]]:
    if limit <= 0 or limit >= len(rows):
        return list(rows), {r['pair_id']: groups[r['pair_id']] for r in rows}
    by_group = {}
    for row in rows:
        gid = groups[row['pair_id']]
        if gid not in by_group:
            by_group[gid] = row
    unique_rows = list(by_group.values())
    if len(unique_rows) >= limit:
        step = len(unique_rows) / limit
        picked = [unique_rows[int(i * step)] for i in range(limit)]
    else:
        picked = rows[:limit]
    return picked, {r['pair_id']: groups[r['pair_id']] for r in picked}


def discover_segments(output_root: Path) -> list[Path]:
    if not output_root.is_dir():
        return []
    return sorted(p for p in output_root.iterdir() if p.is_dir() and p.name.startswith('segment-'))


def latest_commit_state(output_root: Path) -> dict:
    """Inspect all segment summaries & commits to determine resume or completion state."""
    segments = discover_segments(output_root)
    terminal = None
    best_resumable = None
    latest_any = None
    for seg in segments:
        summary_path = seg / 'summary.json'
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding='utf8'))
            if summary.get('stop') in TERMINAL_STOPS:
                terminal = {'segment': seg.name, 'summary': summary}
        for commit_path in sorted(seg.glob('update-*.commit.json')):
            marker = json.loads(commit_path.read_text(encoding='utf8'))
            upd = marker.get('counters', {}).get('optimizer_updates', 0)
            batches = marker.get('counters', {}).get('rollout_batches', 0)
            rank = (upd, batches, seg.name)
            entry = {'segment': seg.name, 'marker_path': str(commit_path), 'marker': marker, 'rank': rank}
            if latest_any is None or rank > latest_any['rank']:
                latest_any = entry
            if marker.get('resumable') and (best_resumable is None or rank > best_resumable['rank']):
                best_resumable = entry
    return {
        'segments': [s.name for s in segments],
        'terminal': terminal,
        'latest_resumable': best_resumable,
        'latest_commit': latest_any,
    }


def build_rl_args(args, config_path: Path, reward_device: str, *, action: str, output_dir: Path | None = None,
                  checkpoint: Path | None = None) -> list[str]:
    cmd = [
        str(args.python), '-u', 'scripts/train/train_qwen21_native_v62_rl.py', action,
        '--config', str(config_path),
        '--models', str(args.models),
        '--reward-profile', args.reward_profile,
        '--background-weight', str(args.background_weight),
        '--spatial-model', str(args.spatial_model),
        '--spatial-device', reward_device,
        '--spatial-batch-size', str(args.spatial_batch_size),
        '--spatial-weight', str(args.spatial_weight),
        '--spatial-min-hand-px', str(args.spatial_min_hand_px),
        '--spatial-min-face-px', str(args.spatial_min_face_px),
        '--spatial-parse-retries', str(args.spatial_parse_retries),
        '--pose-device', reward_device,
        '--groups-per-update', str(args.groups_per_update),
        '--group-size', str(args.group_size),
        '--steps', str(args.steps),
        '--eval-steps', str(args.eval_steps),
        '--sde-cycle', *map(str, args.sde_cycle),
        '--updates', str(args.updates),
        '--replay-epochs', str(args.replay_epochs),
        '--lr', str(args.lr),
        '--clip', str(args.clip),
        '--beta', str(args.beta),
        '--validate-every', str(args.validate_every),
        '--save-every', str(args.save_every),
        '--patience', str(args.patience),
        '--sampling-mode', args.sampling_mode,
        '--max-replay-kl', str(args.max_replay_kl),
        '--max-replay-clip', str(args.max_replay_clip),
        '--kl-stop-patience', str(args.kl_stop_patience),
        '--min-free-gib', str(args.min_free_gib),
    ]
    if args.val_limit and args.val_limit > 0:
        cmd.extend(('--val-limit', str(args.val_limit)))
    if args.spatial_dual_scale_hand:
        cmd.append('--spatial-dual-scale-hand')
    if args.spatial_structure_audit:
        cmd.append('--spatial-structure-audit')
    if args.count_cost_weight > 0:
        cmd.extend(('--count-cost-weight', str(args.count_cost_weight)))
    if args.swap_cost_weight > 0:
        cmd.extend(('--swap-cost-weight', str(args.swap_cost_weight)))
    if args.max_cost_advantage_abs is not None:
        cmd.extend(('--max-cost-advantage-abs', str(args.max_cost_advantage_abs)))
    if args.region_fm_manifest is not None and args.region_fm_weight > 0:
        cmd.extend(('--region-fm-manifest', str(args.region_fm_manifest),
                    '--region-fm-weight', str(args.region_fm_weight),
                    '--region-fm-pairs-per-update', str(args.region_fm_pairs_per_update)))
        if args.region_fm_max_grad_ratio is not None:
            cmd.extend(('--region-fm-max-grad-ratio', str(args.region_fm_max_grad_ratio)))
    if args.appearance_model is not None:
        cmd.extend(('--appearance-model', str(args.appearance_model),
                    '--appearance-weight', str(args.appearance_weight),
                    '--appearance-device', reward_device))
    if args.adaface_model is not None:
        cmd.extend(('--adaface-model', str(args.adaface_model)))
        if args.adaface_rpe_extension is not None:
            cmd.extend(('--adaface-rpe-extension', str(args.adaface_rpe_extension)))
    if output_dir is not None:
        cmd.extend(('--output', str(output_dir)))
    if checkpoint is not None:
        cmd.extend(('--checkpoint', str(checkpoint)))
    return cmd


def update_state(exp_root: Path, **fields) -> None:
    state_path = exp_root / 'pipeline-state.json'
    state = json.loads(state_path.read_text(encoding='utf8')) if state_path.is_file() else {}
    state.update(fields, updated_at=utc_now())
    write_json(state_path, state)


def run_prepare(args) -> Path:
    exp_root = args.exp_root.resolve()
    data_dir = exp_root / 'data'
    data_dir.mkdir(parents=True, exist_ok=True)
    config_path = data_dir / 'config-dual-rl.json'

    sft_cfg = json.loads(args.sft_config.read_text(encoding='utf8'))
    ckpt = args.sft_checkpoint.resolve()
    commit_path = ckpt.with_suffix('.commit.json')
    if not commit_path.is_file():
        raise ValueError(f'SFT checkpoint lacks commit record: {commit_path}')
    commit = json.loads(commit_path.read_text(encoding='utf8'))
    actual_sha = file_sha(ckpt)
    if commit.get('checkpoint', {}).get('sha256') != actual_sha:
        raise ValueError('SFT checkpoint SHA256 differs from its .commit.json record')
    if args.sft_sha256 and actual_sha != args.sft_sha256:
        raise ValueError(f'SFT checkpoint SHA256 {actual_sha} differs from pinned --sft-sha256 {args.sft_sha256}')

    if args.train_limit == 0 and args.val_limit_data == 0 and args.test_limit == 0 and args.test_manifest is None:
        # Use exact full SFT sources and cache index without copying manifests
        sources = sft_cfg['sources']
        cache_identity = sft_cfg['cache_identity']
        counts = {src['role']: len(read_jsonl(Path(src['manifest']['path']))) for src in sources}
    else:
        full_cache = json.loads(Path(sft_cfg['cache_identity']['path']).read_text(encoding='utf8'))
        sources = []
        sub_entries, sub_bindings, counts = {}, {}, {}
        limits = {'train': args.train_limit, 'validation': args.val_limit_data, 'test': args.test_limit}
        for src in sft_cfg['sources']:
            role = src['role']
            src_id = src['source_id']
            m_path = args.test_manifest if (role == 'test' and args.test_manifest is not None) else Path(src['manifest']['path'])
            rows = [r for r in read_jsonl(m_path) if f"{src_id}\0{r['pair_id']}" in full_cache['entries']]
            raw_groups = json.loads(Path(src['groups']['path']).read_text(encoding='utf8'))
            groups = {r['pair_id']: raw_groups.get(r['pair_id']) or r.get('video_id') or r['pair_id'] for r in rows}
            picked, picked_groups = select_distinct_groups(rows, groups, limits.get(role, 0))
            for r in picked:
                key = f"{src_id}\0{r['pair_id']}"
                sub_entries[key] = full_cache['entries'][key]
                sub_bindings[key] = full_cache['condition_bindings'][key]
            m_ref = write_jsonl(data_dir / f'{src_id}.jsonl', picked)
            g_ref = write_json(data_dir / f'{src_id}-groups.json', picked_groups)
            sources.append({**src, 'manifest': m_ref, 'groups': g_ref})
            counts[role] = len(picked)
        cache_identity = write_json(data_dir / 'cache-index.json', {
            **full_cache, 'condition_bindings': sub_bindings, 'entries': sub_entries,
        })

    rl_cfg = {
        **sft_cfg,
        'sources': sources,
        'initialization': {'path': str(ckpt), 'sha256': actual_sha},
        'cache_identity': cache_identity,
        'output_root': str((exp_root / 'output').resolve()),
    }
    cfg_ref = write_json(config_path, rl_cfg)
    manifest = {
        'prepared_at': utc_now(),
        'config': cfg_ref,
        'sft_initialization': rl_cfg['initialization'],
        'sft_commit': commit,
        'counts': counts,
        'policy_gpu': args.policy_gpu,
        'reward_gpu': args.reward_gpu,
        'hyperparameters': {
            'updates': args.updates, 'groups_per_update': args.groups_per_update, 'group_size': args.group_size,
            'steps': args.steps, 'eval_steps': args.eval_steps, 'sde_cycle': args.sde_cycle,
            'replay_epochs': args.replay_epochs, 'lr': args.lr, 'clip': args.clip, 'beta': args.beta,
            'reward_profile': args.reward_profile, 'background_weight': args.background_weight,
            'spatial_weight': args.spatial_weight, 'spatial_min_hand_px': args.spatial_min_hand_px,
            'spatial_min_face_px': args.spatial_min_face_px, 'sampling_mode': args.sampling_mode,
        },
    }
    write_json(data_dir / 'pipeline-manifest.json', manifest)
    update_state(exp_root, phase='prepared', config=cfg_ref, counts=counts, sft_sha256=actual_sha)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)
    return config_path


def run_check_data(args, config_path: Path) -> None:
    exp_root = args.exp_root.resolve()
    out_path = exp_root / 'data/check-data.json'
    log_path = exp_root / 'logs/check-data.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env, reward_device = child_env(args.code_root, args.policy_gpu, args.reward_gpu)
    cmd = build_rl_args(args, config_path, reward_device, action='check-data')
    update_state(exp_root, phase='check_data_running')
    with out_path.open('wb') as out_f, log_path.open('ab') as err_f:
        proc = subprocess.run(cmd, cwd=args.code_root, env=env, stdout=out_f, stderr=err_f)
    if proc.returncode != 0:
        update_state(exp_root, phase='check_data_failed', returncode=proc.returncode)
        raise RuntimeError(f'check-data failed with exit code {proc.returncode}; inspect {log_path}')
    report = json.loads(out_path.read_text(encoding='utf8'))
    summary = {k: report[k] for k in ('scene', 'train_tasks', 'eval_tasks', 'test_tasks',
                                      'weights', 'eligibility_coverage', 'train_strata',
                                      'cross_split_audit', 'skipped_summary') if k in report}
    update_state(exp_root, phase='check_data_passed', check_data_summary=summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def _preflight_config(exp_root: Path, config_path: Path, *, max_train: int = 4, max_val: int = 2) -> Path:
    """Build a small subset config for fast preflight parity/VRAM verification when dataset is large."""
    cfg = json.loads(config_path.read_text(encoding='utf8'))
    train_src = next((s for s in cfg['sources'] if s['role'] == 'train'), None)
    if train_src is None or len(read_jsonl(Path(train_src['manifest']['path']))) <= max_train:
        return config_path
    pre_dir = exp_root / 'data/preflight'
    pre_dir.mkdir(parents=True, exist_ok=True)
    full_cache = json.loads(Path(cfg['cache_identity']['path']).read_text(encoding='utf8'))
    sources, sub_entries, sub_bindings = [], {}, {}
    limits = {'train': max_train, 'validation': max_val, 'test': 1}
    for src in cfg['sources']:
        role, src_id = src['role'], src['source_id']
        rows = read_jsonl(Path(src['manifest']['path']))
        raw_groups = json.loads(Path(src['groups']['path']).read_text(encoding='utf8'))
        groups = {r['pair_id']: raw_groups.get(r['pair_id']) or r.get('video_id') or r['pair_id'] for r in rows}
        picked, picked_groups = select_distinct_groups(rows, groups, limits.get(role, 2))
        for r in picked:
            key = f"{src_id}\0{r['pair_id']}"
            sub_entries[key] = full_cache['entries'][key]
            sub_bindings[key] = full_cache['condition_bindings'][key]
        m_ref = write_jsonl(pre_dir / f'{src_id}.jsonl', picked)
        g_ref = write_json(pre_dir / f'{src_id}-groups.json', picked_groups)
        sources.append({**src, 'manifest': m_ref, 'groups': g_ref})
    cache_ref = write_json(pre_dir / 'cache-index.json', {
        **full_cache, 'condition_bindings': sub_bindings, 'entries': sub_entries,
    })
    pre_cfg = {**cfg, 'sources': sources, 'cache_identity': cache_ref}
    pre_cfg_path = pre_dir / 'config-preflight.json'
    write_json(pre_cfg_path, pre_cfg)
    return pre_cfg_path


def run_preflight(args, config_path: Path) -> None:
    exp_root = args.exp_root.resolve()
    preflight_dir = exp_root / 'output/preflight'
    summary_path = preflight_dir / 'summary.json'
    if summary_path.is_file():
        print(json.dumps({'phase': 'preflight_reused', 'summary': str(summary_path)}), flush=True)
        return
    check_gpu_headroom(args.policy_gpu, args.reward_gpu,
                       min_policy_gib=args.min_policy_gib, min_reward_gib=args.min_reward_gib)
    log_path = exp_root / 'logs/preflight.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env, reward_device = child_env(args.code_root, args.policy_gpu, args.reward_gpu)
    pre_cfg_path = _preflight_config(exp_root, config_path)
    # Lightweight 1-group, 2-candidate preflight matching full training configuration
    pre_args = argparse.Namespace(**{**vars(args), 'groups_per_update': 1, 'group_size': 2, 'val_limit': 1, 'updates': 1})
    cmd = build_rl_args(pre_args, pre_cfg_path, reward_device, action='preflight', output_dir=preflight_dir)
    update_state(exp_root, phase='preflight_running')
    with log_path.open('ab') as log_f:
        proc = subprocess.run(cmd, cwd=args.code_root, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        update_state(exp_root, phase='preflight_failed', returncode=proc.returncode)
        raise RuntimeError(f'preflight failed with exit code {proc.returncode}; inspect {log_path}')
    replay = json.loads((preflight_dir / 'rollout-000001/replay.json').read_text(encoding='utf8'))
    update_state(exp_root, phase='preflight_passed', preflight_replay=replay)
    print(json.dumps({'phase': 'preflight_passed', 'replay': replay}, indent=2), flush=True)


def run_train_loop(args, config_path: Path) -> dict:
    exp_root = args.exp_root.resolve()
    output_root = exp_root / 'output'
    logs_dir = exp_root / 'logs'
    logs_dir.mkdir(parents=True, exist_ok=True)

    restarts = 0
    while True:
        state = latest_commit_state(output_root)
        if state['terminal'] is not None:
            update_state(exp_root, phase='train_finished', terminal=state['terminal'])
            return state['terminal']['summary']

        check_gpu_headroom(args.policy_gpu, args.reward_gpu,
                           min_policy_gib=args.min_policy_gib, min_reward_gib=args.min_reward_gib)
        next_idx = len(state['segments']) + 1
        seg_dir = output_root / f'segment-{next_idx:03d}'
        log_path = logs_dir / f'segment-{next_idx:03d}.log'
        env, reward_device = child_env(args.code_root, args.policy_gpu, args.reward_gpu)

        resumable = state['latest_resumable']
        if resumable is not None:
            action = 'resume'
            ckpt_path = Path(resumable['marker']['checkpoint']['path'])
            if next_idx > 1:
                restarts += 1
                if restarts > args.max_restarts:
                    update_state(exp_root, phase='train_failed_max_restarts', restarts=restarts)
                    raise RuntimeError(f'Exceeded --max-restarts={args.max_restarts}; inspect {logs_dir}')
        else:
            if state['segments']:
                # Previous segment failed before producing any resumable checkpoint
                restarts += 1
                if restarts > args.max_restarts:
                    update_state(exp_root, phase='train_failed_max_restarts', restarts=restarts)
                    raise RuntimeError(f'Exceeded --max-restarts={args.max_restarts} with no checkpoint; inspect {logs_dir}')
            action = 'train'
            ckpt_path = None

        cmd = build_rl_args(args, config_path, reward_device, action=action, output_dir=seg_dir, checkpoint=ckpt_path)
        update_state(exp_root, phase='training', current_segment=seg_dir.name, action=action,
                     resume_checkpoint=str(ckpt_path) if ckpt_path else None, restarts=restarts,
                     log=str(log_path))
        with log_path.open('ab') as log_f:
            log_f.write(f'\n=== {utc_now()} LAUNCH {action} -> {seg_dir} ===\n'.encode('utf8'))
            log_f.flush()
            proc = subprocess.run(cmd, cwd=args.code_root, env=env, stdin=subprocess.DEVNULL,
                                  stdout=log_f, stderr=subprocess.STDOUT)

        summary_path = seg_dir / 'summary.json'
        if proc.returncode == 0 and summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding='utf8'))
            if summary.get('stop') in TERMINAL_STOPS:
                update_state(exp_root, phase='train_finished', terminal={'segment': seg_dir.name, 'summary': summary})
                return summary
        # Non-terminal pause or transient crash -> pause briefly and attempt clean resume on next loop
        time.sleep(5)


def run_eval_test(args, config_path: Path) -> Path:
    exp_root = args.exp_root.resolve()
    state = latest_commit_state(exp_root / 'output')
    rl_ckpt = args.rl_checkpoint
    rl_label = 'rl-custom'
    if rl_ckpt is None:
        if state['terminal'] is not None:
            summary = state['terminal']['summary']
            chosen = summary.get('best_rl') or summary.get('checkpoint')
            rl_label = 'rl-best' if summary.get('best_rl') else f"rl-u{summary.get('optimizer_updates', 0)}"
            if chosen:
                rl_ckpt = Path(chosen['path'])
        elif state['latest_commit'] is not None:
            marker = state['latest_commit']['marker']
            rl_ckpt = Path(marker['checkpoint']['path'])
            rl_label = f"rl-u{marker['counters']['optimizer_updates']}"
    if rl_ckpt is None or not rl_ckpt.is_file():
        raise ValueError('No committed RL checkpoint found for held-out test evaluation')

    check_gpu_headroom(args.policy_gpu, args.reward_gpu,
                       min_policy_gib=args.min_policy_gib, min_reward_gib=args.min_reward_gib)
    eval_dir = exp_root / 'report' / f'test_eval_{rl_label}_{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")}'
    eval_dir.mkdir(parents=True, exist_ok=False)
    update_state(exp_root, phase='eval_test_running', eval_dir=str(eval_dir), rl_checkpoint=str(rl_ckpt))

    sys.path.insert(0, str(args.code_root.resolve()))
    os.environ['PYTHONNOUSERSITE'] = '1'
    env, reward_device = child_env(args.code_root, args.policy_gpu, args.reward_gpu)
    # Run evaluation in a clean child process so CUDA_VISIBLE_DEVICES and PYTHONNOUSERSITE apply cleanly
    helper_code = f"""
import argparse, json, sys
from contextlib import ExitStack
from pathlib import Path
from PIL import Image, ImageDraw
import torch
sys.path.insert(0, {str(args.code_root.resolve())!r})
from src.evaluation.sdpose import SDPOSE_PYTHON
from src.pose_control.qwen21_full.native_rl.cli import _add_spatial, _settings, _summarize, _targets
from src.pose_control.qwen21_full.native_rl.pose_worker import SDPoseWorker
from src.pose_control.qwen21_full.native_rl.rewards import ImageRewardBank
from src.pose_control.qwen21_full.native_rl.runner import NativeRollout
from src.pose_control.qwen21_full.native_rl.spatial_worker import SpatialWorker
from src.pose_control.qwen21_full.native_v62.training.data import route_options
from src.pose_control.qwen21_full.native_v62.training.io import file_sha, verify, write_json
from src.pose_control.qwen21_full.native_v7.training import DataPlanV7, NativeBackendV7

def make_strip(src_i, pose_i, sft_i, rl_i, title, sft_t, rl_t):
    h, pad, hdr = 512, 8, 56
    panels = [im.convert('RGB').resize((max(1, round(im.width * h / im.height)), h), Image.Resampling.BILINEAR)
              for im in (src_i, pose_i, sft_i, rl_i)]
    canvas = Image.new('RGB', (sum(p.width for p in panels) + pad * 5, h + hdr + pad), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    x = pad
    for p, lbl in zip(panels, [f'Source A | {{title}}', 'Target Pose', f'SFT\\n{{sft_t}}', f'RL ({rl_label})\\n{{rl_t}}']):
        draw.text((x + 4, 6), lbl, fill=(20, 20, 20))
        canvas.paste(p, (x, hdr))
        x += p.width + pad
    return canvas

out_root = Path({str(eval_dir)!r})
config, route = _settings(argparse.Namespace(config=Path({str(config_path)!r}), action='preflight', route=None))
data = DataPlanV7(config)
test_rows = [r for r in data.records if r['eligible'] and r['role'] == 'test']
if {int(args.eval_test_limit)!r} > 0:
    test_rows = test_rows[:{int(args.eval_test_limit)!r}]
sft_ref = verify(config.initialization)
rl_ref = {{'path': {str(rl_ckpt.resolve())!r}, 'sha256': file_sha(Path({str(rl_ckpt.resolve())!r}))}}
sft_saved = torch.load(sft_ref['path'], map_location='cpu', weights_only=True, mmap=True)
rl_saved = torch.load(rl_ref['path'], map_location='cpu', weights_only=True, mmap=True)

with ExitStack() as stack:
    spatial = stack.enter_context(SpatialWorker(
        Path({str(args.spatial_model)!r}), device={reward_device!r}, mode='face-hand',
        batch_size={int(args.spatial_batch_size)!r}, min_hand_px={float(args.spatial_min_hand_px)!r},
        min_face_px={float(args.spatial_min_face_px)!r}, parse_retries={int(args.spatial_parse_retries)!r},
        dual_scale_hand={bool(args.spatial_dual_scale_hand)!r}, structure_audit={bool(args.spatial_structure_audit)!r},
    ))
    pose_worker = stack.enter_context(SDPoseWorker(Path(SDPOSE_PYTHON), device={reward_device!r}))
    bank = ImageRewardBank(Path({str(args.models)!r}), pose=pose_worker, spatial=spatial)
    targets, skipped, _ = _targets(bank, data, test_rows, {{}})
    test_keys = [(r['source_id'], r['index']) for r in test_rows if (r['source_id'], r['index']) in targets]
    backend = NativeBackendV7(config, data, saved=sft_saved, purpose='grad')
    backend.runtime.eval(); backend.pipe.transformer.eval()

    def eval_tag(tag, sd):
        backend.runtime.load_state_dict(sd, strict=True); backend.runtime.eval()
        tag_dir = out_root / tag; tag_dir.mkdir()
        rows = []
        for i, key in enumerate(test_keys):
            sample, batch, pair = backend.pair(*key)
            options, base = route_options(route, sample['native_scene_kind'])
            rollout = NativeRollout(backend, batch, pair, route, options, base, steps={int(args.eval_steps)!r}, sde_step=3, noise_level=.7)
            seed = config.generation_seed + i
            image, _ = rollout.generate(seed)
            path = tag_dir / f'{{i:04d}}.png'; image.save(path)
            reward, detail = bank.score(*targets[key], image)
            asset = {{'path': str(path.resolve()), 'sha256': file_sha(path)}}
            row = {{'source': key[0], 'pair_id': data.datasets[key[0]].rows[key[1]]['pair_id'],
                    'seed': seed, 'steps': {int(args.eval_steps)!r}, 'image': asset,
                    'condition': data.conditions[key][0], 'reward': reward, **detail}}
            _add_spatial(bank, targets[key][0], [asset], [row], tag_dir, key)
            rows.append(row)
        summary = _summarize(rows)
        write_json(out_root / f'{{tag}}.json', {{'tag': tag, 'metrics': summary, 'rows': rows}})
        return summary, rows

    sft_m, sft_rows = eval_tag('sft', sft_saved['state_dict'])
    rl_m, rl_rows = eval_tag({rl_label!r}, rl_saved['state_dict'])

panel_dir = out_root / 'panels'; panel_dir.mkdir()
strips = []
for i, (key, sr, rr) in enumerate(zip(test_keys, sft_rows, rl_rows, strict=True)):
    _, cond = data.conditions[key]
    with Image.open(cond['images'][0]['file']['path']) as si, Image.open(cond['images'][1]['file']['path']) as pi, \\
            Image.open(sr['image']['path']) as sf, Image.open(rr['image']['path']) as rl:
        st = f"Pose={{sr['reward'].get('pose',0):.3f}} Hand={{sr['reward'].get('hands',0):.3f}} ID={{sr['reward'].get('identity',0):.3f}} VLM_F={{sr['reward'].get('spatial_face',0):.3f}} VLM_H={{sr['reward'].get('spatial_hand',0):.3f}}"
        rt = f"Pose={{rr['reward'].get('pose',0):.3f}} Hand={{rr['reward'].get('hands',0):.3f}} ID={{rr['reward'].get('identity',0):.3f}} VLM_F={{rr['reward'].get('spatial_face',0):.3f}} VLM_H={{rr['reward'].get('spatial_hand',0):.3f}}"
        strip = make_strip(si, pi, sf, rl, sr['pair_id'], st, rt)
        strip.save(panel_dir / f'{{i:02d}}_{{sr["pair_id"]}}.png')
        if len(strips) < 12:
            strips.append(strip)
if strips:
    grid = Image.new('RGB', (max(s.width for s in strips), sum(s.height for s in strips) + 8 * (len(strips) - 1)), (230, 230, 230))
    y = 0
    for s in strips:
        grid.paste(s, (0, y)); y += s.height + 8
    grid.save(out_root / 'panel_sft_vs_rl.png')

keys = ['pose', 'worst_person_pose', 'pck_002', 'hands', 'worst_person_hands', 'hands_placement', 'hands_gesture',
        'identity', 'worst_person_identity', 'binding', 'worst_person_binding', 'id_swap_rate',
        'identity_collapse_rate', 'two_person_detection_rate', 'person_count_error', 'background',
        'source_background_l1', 'layout', 'spatial_face', 'spatial_hand', 'worst_person_face_scores',
        'worst_person_hand_anatomy', 'spatial_severe_rate']
deltas, lines = {{}}, ['# Held-Out Test Comparison: SFT vs RL', '', f'- Pairs: {{len(test_keys)}} (skipped: {{len(skipped)}})',
                       f'- SFT: `{{sft_ref["path"]}}` (`{{sft_ref["sha256"][:12]}}`)',
                       f'- RL: `{{rl_ref["path"]}}` (`{{rl_ref["sha256"][:12]}}`)', '',
                       '| Metric | SFT | RL | Delta |', '|---|---:|---:|---:|']
for k in keys:
    sv, rv = sft_m.get(k), rl_m.get(k)
    if sv is None and rv is None:
        continue
    d = (rv - sv) if isinstance(sv, (int, float)) and isinstance(rv, (int, float)) else None
    deltas[k] = {{'sft': sv, 'rl': rv, 'delta': d}}
    lines.append(f'| `{{k}}` | {{f"{{sv:.4f}}" if isinstance(sv,(int,float)) else sv}} | {{f"{{rv:.4f}}" if isinstance(rv,(int,float)) else rv}} | {{f"{{d:+.4f}}" if d is not None else "N/A"}} |')
(out_root / 'comparison.md').write_text('\\n'.join(lines) + '\\n', encoding='utf8')
write_json(out_root / 'comparison.json', {{'sft': sft_ref, 'rl': rl_ref, 'test_pairs': len(test_keys),
                                           'skipped': skipped, 'sft_metrics': sft_m, 'rl_metrics': rl_m, 'deltas': deltas}})
"""
    log_path = exp_root / 'logs' / f'{eval_dir.name}.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('ab') as log_f:
        proc = subprocess.run([str(args.python), '-u', '-c', helper_code], cwd=args.code_root, env=env,
                              stdin=subprocess.DEVNULL, stdout=log_f, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        update_state(exp_root, phase='eval_test_failed', returncode=proc.returncode, eval_log=str(log_path))
        raise RuntimeError(f'eval-test failed with exit code {proc.returncode}; inspect {log_path}')
    comparison = json.loads((eval_dir / 'comparison.json').read_text(encoding='utf8'))
    update_state(exp_root, phase='completed', eval_dir=str(eval_dir), test_deltas=comparison['deltas'])
    print(json.dumps({'phase': 'eval_test_completed', 'eval_dir': str(eval_dir),
                      'deltas': comparison['deltas']}, indent=2, ensure_ascii=False), flush=True)
    return eval_dir


def run_status(args) -> None:
    exp_root = args.exp_root.resolve()
    state_path = exp_root / 'pipeline-state.json'
    state = json.loads(state_path.read_text(encoding='utf8')) if state_path.is_file() else {}
    commits = latest_commit_state(exp_root / 'output')
    latest_replay = None
    for seg in reversed(discover_segments(exp_root / 'output')):
        replays = sorted(seg.glob('rollout-*/replay.json'))
        if replays:
            latest_replay = {'segment': seg.name, 'file': replays[-1].name,
                             'data': json.loads(replays[-1].read_text(encoding='utf8'))}
            break
    latest_ode = None
    for seg in reversed(discover_segments(exp_root / 'output')):
        odes = sorted(seg.glob('ode-[0-9]*.json'))
        if odes:
            raw = json.loads(odes[-1].read_text(encoding='utf8'))
            latest_ode = {'segment': seg.name, 'file': odes[-1].name, 'regressed': raw.get('regressed'),
                          'regressed_metrics': raw.get('regressed_metrics'), 'metrics': raw.get('metrics')}
            break
    lock_info = None
    lock_path = exp_root / 'pipeline.lock'
    if lock_path.is_file():
        text = lock_path.read_text(encoding='utf8').strip()
        if text:
            try:
                lock_info = json.loads(text)
                pid = lock_info.get('pid')
                if isinstance(pid, int):
                    try:
                        os.kill(pid, 0)
                        lock_info['alive'] = True
                    except OSError:
                        lock_info['alive'] = False
            except ValueError:
                lock_info = {'raw': text}
    print(json.dumps({
        'exp_root': str(exp_root),
        'pipeline_state': state,
        'lock': lock_info,
        'segments': commits['segments'],
        'terminal': commits['terminal'],
        'latest_commit': commits['latest_commit']['marker'] if commits['latest_commit'] else None,
        'latest_replay': latest_replay,
        'latest_ode': latest_ode,
    }, indent=2, ensure_ascii=False), flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('prepare', 'check-data', 'preflight', 'train', 'eval-test', 'run', 'status'))
    p.add_argument('--exp-root', type=Path, required=True, help='New or existing experiment root under /data/shangguanrz/')
    p.add_argument('--code-root', type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument('--python', type=Path, default=Path('/home/shangguanrz/nihaochen/envs/qwen21/bin/python'))
    p.add_argument('--models', type=Path, default=Path('/home/shangguanrz/project/pic-edit/models'))
    p.add_argument('--sft-config', type=Path, help='Base Native V7 SFT config JSON (required for prepare/run)')
    p.add_argument('--sft-checkpoint', type=Path, help='Pinned committed Native V7 SFT checkpoint (required for prepare/run)')
    p.add_argument('--sft-sha256', help='Expected SHA256 of --sft-checkpoint')
    p.add_argument('--test-manifest', type=Path, help='Optional curated test jsonl (e.g. panel-test.jsonl)')
    p.add_argument('--train-limit', type=int, default=0, help='Optional cap on train pairs (0 = full dataset)')
    p.add_argument('--val-limit-data', type=int, default=0, help='Optional cap on validation pairs in data manifest (0 = full)')
    p.add_argument('--test-limit', type=int, default=0, help='Optional cap on test pairs in data manifest (0 = full)')
    p.add_argument('--eval-test-limit', type=int, default=25, help='Max held-out test pairs rendered in eval-test (0 = all)')
    p.add_argument('--rl-checkpoint', type=Path, help='Explicit RL checkpoint for eval-test (default: best/final)')
    # Hardware & recovery
    p.add_argument('--policy-gpu', type=int, default=2)
    p.add_argument('--reward-gpu', type=int, default=0)
    p.add_argument('--min-policy-gib', type=float, default=28.)
    p.add_argument('--min-reward-gib', type=float, default=24.)
    p.add_argument('--max-restarts', type=int, default=3)
    # RL training hyperparameters (hardened defaults from pilot findings)
    p.add_argument('--updates', type=int, default=100)
    p.add_argument('--groups-per-update', type=int, default=2)
    p.add_argument('--group-size', type=int, default=8)
    p.add_argument('--steps', type=int, default=DENOISING_STEPS)
    p.add_argument('--eval-steps', type=int, default=DENOISING_STEPS)
    p.add_argument('--sde-cycle', type=int, nargs='+', default=list(EARLY_SDE))
    p.add_argument('--replay-epochs', type=int, default=2)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--clip', type=float, default=.001)
    p.add_argument('--beta', type=float, default=.001)
    p.add_argument('--validate-every', type=int, default=10)
    p.add_argument('--save-every', type=int, default=5)
    p.add_argument('--val-limit', type=int, default=12)
    p.add_argument('--patience', type=int, default=3)
    p.add_argument('--reward-profile', choices=('legacy', 'hands42', 'dual-unlabeled'), default='dual-unlabeled')
    p.add_argument('--background-weight', type=float, default=.14,
                   help='Background fraction before SpatialReward (0.14 * 0.75 = 10.5% effective)')
    p.add_argument('--spatial-model', type=Path, default=Path('/data/shangguanrz/models/rl/SpatialReward-8B'))
    p.add_argument('--spatial-batch-size', type=int, default=4)
    p.add_argument('--spatial-weight', type=float, default=.25)
    p.add_argument('--spatial-min-hand-px', type=float, default=36.)
    p.add_argument('--spatial-min-face-px', type=float, default=48.)
    p.add_argument('--spatial-parse-retries', type=int, default=2)
    p.add_argument('--spatial-dual-scale-hand', action='store_true')
    p.add_argument('--spatial-structure-audit', action='store_true')
    p.add_argument('--sampling-mode', choices=('uniform', 'stratified'), default='stratified')
    p.add_argument('--max-replay-kl', type=float, default=.05)
    p.add_argument('--max-replay-clip', type=float, default=.5)
    p.add_argument('--kl-stop-patience', type=int, default=3)
    p.add_argument('--min-free-gib', type=float, default=100.)
    p.add_argument('--count-cost-weight', type=float, default=0.)
    p.add_argument('--swap-cost-weight', type=float, default=0.)
    p.add_argument('--max-cost-advantage-abs', type=float)
    p.add_argument('--region-fm-manifest', type=Path)
    p.add_argument('--region-fm-weight', type=float, default=0.)
    p.add_argument('--region-fm-pairs-per-update', type=int, default=2)
    p.add_argument('--region-fm-max-grad-ratio', type=float)
    p.add_argument('--appearance-model', type=Path)
    p.add_argument('--appearance-weight', type=float, default=.08)
    p.add_argument('--adaface-model', type=Path)
    p.add_argument('--adaface-rpe-extension', type=Path)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.action == 'status':
        run_status(args)
        return
    exp_root = args.exp_root.resolve()
    config_path = exp_root / 'data/config-dual-rl.json'
    if args.action == 'prepare':
        if args.sft_config is None or args.sft_checkpoint is None:
            raise ValueError('--sft-config and --sft-checkpoint are required for prepare')
        config_path = run_prepare(args)
        return
    if args.action == 'run':
        if not config_path.is_file():
            if args.sft_config is None or args.sft_checkpoint is None:
                raise ValueError('--sft-config and --sft-checkpoint are required when config is not yet prepared')
            config_path = run_prepare(args)
        elif args.sft_config is not None and args.sft_checkpoint is not None and not discover_segments(exp_root / 'output'):
            config_path = run_prepare(args)
    if not config_path.is_file():
        raise FileNotFoundError(f'Missing prepared config {config_path}; run prepare first')
    if args.action == 'check-data':
        run_check_data(args, config_path)
        return
    with exclusive_lock(exp_root / 'pipeline.lock'):
        if args.action == 'preflight':
            run_preflight(args, config_path)
        elif args.action == 'train':
            run_train_loop(args, config_path)
        elif args.action == 'eval-test':
            run_eval_test(args, config_path)
        elif args.action == 'run':
            if not (exp_root / 'data/check-data.json').is_file():
                run_check_data(args, config_path)
            run_preflight(args, config_path)
            run_train_loop(args, config_path)
            run_eval_test(args, config_path)


if __name__ == '__main__':
    main()
