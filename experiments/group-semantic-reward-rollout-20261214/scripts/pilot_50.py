"""Run only from an isolated, dated snapshot with fresh output directories."""
import gc
import json
import math
import os
import shutil
import sys
from pathlib import Path
import torch
from pilot_pool import config, sd
from pilot_trust import parent_sha, pair, read, check
from src.pose_control.qwen21_semantic_rl.config import load_config
from src.pose_control.qwen21_semantic_rl.evaluation import run_eval_arms
from src.pose_control.qwen21_semantic_rl.spatial_rl import run_spatial_rl, _selected_groups, check_group_training
from src.pose_control.qwen21_semantic_rl.judge.group_reward import GroupRewardJudge

def save(name, doc):
    with open(name, 'x') as f:
        json.dump(doc, f, indent=2, allow_nan=False)

def room():
    if shutil.disk_usage('.').free < 60 * 1024**3:
        raise RuntimeError('Low free space on /data')

class PilotJudge(GroupRewardJudge):
    tokens = 0

    def evaluate_group(self, workspace):
        room()
        if self.tokens >= self.cfg.budget.max_total_tokens:
            raise RuntimeError('CLI token budget exhausted')
        result = super().evaluate_group(workspace)
        # GroupRewardJudge accounts for each visual or repair call before a retry.
        print('judge', result.status, 'total reported tokens', self.tokens)
        if self.tokens > self.cfg.budget.max_total_tokens:
            raise RuntimeError('CLI token budget exceeded')
        return result

def inputs(ids):
    return dict(manifests=[Path('conditions')/k/'manifest.json' for k in ids], group_ids=ids)

def release():
    gc.collect()
    torch.cuda.empty_cache()

def complete_holdout(ids):
    """Keep one task per note first, then fill with distinct targets from those same notes."""
    chosen = list(ids)
    if len(chosen) >= 32:
        return chosen
    def meta(path):
        doc = read(path)
        if doc['background']['status'] != 'aligned':
            return None
        prov = doc['provenance']
        assert prov['prompt_meta']['geom_status'] == 'PASS'
        return prov['pair']['note_id'], prov['prompt_meta']['target_sha256']
    notes, seen = map(set, zip(*(meta(p) for p in inputs(ids)['manifests'])))
    for p in sorted(Path('conditions').glob('*/manifest.json')):
        item = meta(p)
        if item and item[0] in notes and item[1] not in seen:
            chosen.append(p.parent.name)
            seen.add(item[1])
            if len(chosen) == 32:
                break
    return chosen

def main():
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES') != '1':
        raise RuntimeError('Require GPU 1 and Python assertions')
    room()
    cfg = load_config(config)
    cfg.lora = load_config(pair/'input/rollout.json').lora
    assert cfg.lora.init_sha256 == parent_sha
    parent = Path(cfg.lora.init_from)
    check(parent, parent_sha)
    trust = read(Path('trust.json'))
    assert trust['parent'] == parent_sha and trust['parity'] <= cfg.rl.replay_tolerance
    assert trust['limits']['max_kl'] == max(trust['kl1344'] + trust['kl1351'])
    regression = read(Path('regression_full.json'))
    assert len(regression['candidates']) == 8 and all(not v['reinforced'] for v in regression['candidates'].values())
    cfg.rl.shuffle_pool = True
    cfg.rl.max_skipped_batches = 5
    cfg.rl.trust_limits = trust['limits']
    cfg.judge.allowed_upload_classes = ['xiaohongshu_real_person_rgb','pose_skeleton_render']
    cfg.judge.cache_root = str(Path('judge-cache').resolve())
    cfg.validate()
    check_group_training(cfg)
    pool = read(Path('pool.json'))
    train, hold = pool['train'], pool['holdout']
    assert len(train) >= 5 and len(hold) >= 2
    hold = pool['holdout'] = complete_holdout(hold)
    manifests = inputs(train+hold)['manifests']
    _selected_groups(manifests, train+hold, cfg)
    def notes(ids):
        return {read(p)['provenance']['pair']['note_id'] for p in inputs(ids)['manifests']}
    assert notes(train).isdisjoint(notes(hold))
    judge = PilotJudge(cfg.judge)
    judge.runner.resolve_executable()
    print('Preflight OK', len(train), len(hold), cfg.rl.trust_limits, cfg.judge.model)
    if sys.argv[1:] == ['--check']:
        return
    assert not sys.argv[1:]
    seeds = [cfg.eval_seed, cfg.eval_seed+1]
    save('plan.json', dict(config=cfg.to_dict(), steps=[5,20,50], seeds=seeds,
        manifest_sha256=[read(p)['manifest_sha256'] for p in manifests], pool=pool))
    run_stages(cfg, judge, train, hold, seeds, parent)

def verify_holdout(summary, arm):
    for key in ('pose_oks','identity_cosine','background'):
        parent = summary['parent'][key]
        student = summary[arm][key]
        paired = summary[f'{arm}_minus_parent'][key]
        if (not parent['measured_groups'] or paired['measured_groups'] != parent['measured_groups']
                or student['measured_groups'] < parent['measured_groups']
                or any(row['mean'] is None or not math.isfinite(row['mean'])
                       for row in (parent,student,paired))
                or paired['mean'] < -.03):
            raise RuntimeError(f'Exploratory holdout gate failed for {key}')


def run_stages(cfg, judge, train, hold, seeds, parent, *, previous=0, resume=None, source_cfg=None,
               resume_skips=(), stop_after=50):
    if stop_after not in (5, 20, 50) or not 0 <= previous < stop_after:
        raise ValueError('Invalid pilot stage boundary')
    common = dict(device='cuda:0', sdpose_python=sd)
    arms = [('parent', parent, parent_sha)]
    for stop in (5,20,50):
        if stop <= previous:
            continue
        out = Path(f'to-{stop:02d}').resolve()
        room()
        print('Starting updates', previous+1, 'through', stop)
        report = run_spatial_rl(cfg, **common, **inputs(train), output=out, updates=stop-previous,
                                resume=resume, group_judge=judge, resume_cfg=source_cfg, resume_skips=resume_skips)
        source_cfg = None
        resume_skips = ()
        release()
        logs = report['optimizer_updates']
        assert report['frozen_unchanged'] and report['checkpoint']['reloaded']
        assert [l['step'] for l in logs] == list(range(previous+1, stop+1))
        assert all(l['accepted'] and l['post_update']['transitions']==8 and
                   l['first_replay_parity']<=cfg.rl.replay_tolerance for l in logs)
        resume = out/report['checkpoint']['path']
        lora = resume/parent.name
        digest = read(resume/'.commit.json')['files'][parent.name]
        check(lora, digest)
        previous = stop
        arm = (f'u{stop}', lora, digest)
        if stop >= 20:
            arms.append(arm)
        for seed in (seeds if stop==50 else seeds[:1]):
            result = run_eval_arms(cfg, **common, **inputs(hold if stop==50 else hold[:4]),
                arms=arms if stop==50 else [arms[0],arm], output=Path(f'eval-{stop}-{seed}'),
                seed=seed, steps=20)
            release()
            delta = result['summary'][f'u{stop}_minus_parent']
            print('ODE', stop, seed, delta)
            if stop < 50:
                verify_holdout(result['summary'],arm[0])
        save(f'completed-{stop}.json', dict(step=stop, sha256=digest, reported_tokens=judge.tokens))
        if stop == stop_after:
            print('Finished', stop, 'updates and holdout evaluation')
            return

if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        print('STOPPED', type(exc).__name__, str(exc)[:300])
        raise
