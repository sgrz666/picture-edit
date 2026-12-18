"""Summarize actual committed batches, following parents across pilot restarts."""
import hashlib
import json
import math
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_bytes())


def trace(checkpoint):
    rows = []
    expected = None
    while True:
        marker = read(checkpoint / '.commit.json')
        step = marker['step']
        if expected and (step, marker['commit_sha256']) != expected:
            raise ValueError(f'Broken checkpoint chain at {checkpoint}')
        if step == 0:
            break
        weights = 'pytorch_lora_weights.safetensors'
        digest = hashlib.sha256((checkpoint / weights).read_bytes()).hexdigest()
        if digest != marker['files'][weights]:
            raise ValueError(f'LoRA hash mismatch at step {step}')
        phase = checkpoint.parent
        update = read(phase / f'update-{step:06d}.json')
        batch = marker['extra']['next_batch_index'] - 1
        credit_path, = (phase / f'batch-{batch:04d}').glob('*/credit.json')
        credit = read(credit_path)
        metrics = read(credit_path.parent / 'judge_results/metrics.json')
        records = update['post_update']['records']
        if (not update['accepted'] or update['step'] != step or
                update['rollout_policy_version'] != credit['policy_version'] or
                len(records) != 8 or {r['candidate'] for r in records} != set(range(8)) or
                any(not math.isfinite(r['kl']) or r['kl'] < 0 for r in records)):
            raise ValueError(f'Invalid update at {step}')
        stats = credit['region_statistics']
        regions = {}
        for i, name in enumerate(credit['region_ids']):
            if not name.endswith(('face', 'hand', 'interaction')):
                continue
            count, std = stats['valid_counts'][i], stats['std'][i]
            if stats['active_regions'][i]:
                reason = 'active'
            elif count < stats['min_valid']:
                reason = 'insufficient_valid'
            elif std == 0:
                reason = 'constant'
            elif std is not None and std < stats['std_floor']:
                reason = 'below_floor'
            else:
                reason = 'other'
            regions[name] = dict(count=count, std=std, status=reason)
        norms = update['gradient_audit']['norms']
        rows.append(dict(step=step, sha256=digest, group=credit['group_id'], batch=batch,
                         sde=credit['sde_steps'], regions=regions,
                         face=norms['regional/face'], hand=norms['regional/hand'],
                         protected=sum(stats['protected_token_counts']),
                         max_kl=max(r['kl'] for r in records),
                         limits=sorted({r.get('kl_limit') for r in records}),
                         judge={k: metrics.get(k) for k in ('attempts', 'cache_hit',
                                'total_latency_s', 'total_usage', 'status')}))
        if step == 1:
            break
        parent = marker['parent']
        expected = step - 1, parent['commit_sha256']
        checkpoint = Path(parent['path'])
        if not checkpoint.is_absolute():
            checkpoint = phase / checkpoint
    return rows[::-1]


if __name__ == '__main__':
    print(json.dumps(trace(Path(sys.argv[1]).resolve()), indent=2, allow_nan=False))
