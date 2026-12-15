"""One explicitly signed transition from the GPU1 pilot's first committed update."""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import time

from pilot_50 import PilotJudge, inputs, run_stages, room, save
from pilot_trust import check, read, parent_sha
from src.pose_control.qwen21_semantic_rl.config import load_config, sha256_bytes
from src.pose_control.qwen21_semantic_rl.judge.group_reward.cli_runner import GroupCLIRunner
from src.pose_control.qwen21_semantic_rl.judge.group_reward.manifest import GROUP_CACHE_NAMESPACE
from src.pose_control.qwen21_semantic_rl.spatial_rl import _check_pilot_transition, _selected_groups

source = Path.cwd().parent/'gpu1-u50-20261214T170410Z'
phase = source/'to-05'
resume = phase/'checkpoint-000001'
pin = '6bbc4270dcbf96d05c907728cdd2c31469c51a454b731b828698dec92f2d68e4'


def calibration(old):
    # KL for a fixed velocity perturbation scales as |dt| / diffusion_sq
    # (noise_level is constant). Apply only the square root of this ratio.
    ratios = {i: [] for i in old.rl.sde_steps}
    records = []
    for i in range(5):
        folder = phase/f'batch-{i:04d}'
        audit = read(phase/'update-000001.json') if not i else read(folder/'rejected.json')['audit']
        group, = folder.glob('*/0000/rollout.json')
        raw = read(group)
        sigma = raw['schedule']['sigmas']
        def scale(j):
            return (sigma[j]-sigma[j+1]) * (1-sigma[j]) / sigma[j]
        assert raw['noise_level'] == old.rl.noise_level
        for j in ratios:
            ratios[j].append(scale(j)/scale(1))
        rows = audit['post_update']['records']
        assert len(rows) == 8 and all(r['step'] == raw['schedule']['sde_steps'][0] for r in rows)
        records.append(dict(batch=i, step=rows[0]['step'], peak=max(r['kl'] for r in rows)))
    base = old.rl.trust_limits['max_kl']
    caps = {str(j): base*math.sqrt(min(v)) for j,v in ratios.items()}
    for r in records:
        r['passed_kl_only'] = r['peak'] <= caps[str(r['step'])]
    return dict(max_kl=max(caps.values()), max_kl_by_step=caps, lr_factor=.5), records


class OnlineRunner(GroupCLIRunner):
    def run_once(self, workspace, *, prompt_text, **kwargs):
        # Check availability only on cache misses. Never retry a denied read.
        for attempt in range(72):
            exe, _ = self.resolve_executable()
            try:
                p = subprocess.run([exe,'models'], stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60)
                if p.returncode == 0 and any(line.split()[:1] == [self.model]
                        for line in p.stdout.decode().splitlines()):
                    break
            except subprocess.TimeoutExpired:
                pass
            print('Waiting for Hydrogen High availability', attempt+1, flush=True)
            time.sleep(240)
        else:
            raise RuntimeError('Judge unavailable, no update')
        guide = ('Use the relative read_file paths below verbatim from the current working directory. '
                 'Do not reconstruct or prepend any absolute directory.\n')
        guide += '\n'.join(workspace.manifest['required_files'])
        return super().run_once(workspace, prompt_text=prompt_text+'\n'+guide, **kwargs)


def main():
    if not __debug__ or os.getenv('CUDA_VISIBLE_DEVICES') != '1':
        raise RuntimeError('GPU 1 and enabled assertions required')
    room()
    assert sha256_bytes((source/'plan.json').read_bytes()) == '8209fc058aef1241beafc6469066a8fc804171831e4ef2d51d80714dfaaf72ef'
    plan = read(source/'plan.json')
    old = load_config(phase/'config.json')
    assert old.to_dict() == plan['config']
    assert old.signature() == read(resume/'.commit.json')['run_signature']
    assert old.lora.init_sha256 == parent_sha
    parent = Path(old.lora.init_from)
    check(parent, parent_sha)
    check(resume/parent.name, pin)
    assert sha256_bytes((resume/'training.pt').read_bytes()) == '13313766af781d98f2313ddc69b44a5e0b79aad2b99e89d5d370bfd28c367c87'
    cfg = deepcopy(old)
    cfg.rl.trust_limits, audit = calibration(old)
    cfg.rl.require_hand_signal = True
    cfg.rl.max_skipped_batches = 12
    cfg.judge.cache_root = str(Path('cache').resolve())
    cfg.validate()
    _check_pilot_transition(old,cfg)
    train, hold = plan['pool']['train'], plan['pool']['holdout']
    files = inputs(train+hold)['manifests']
    assert [read(p)['manifest_sha256'] for p in files] == plan['manifest_sha256']
    _selected_groups(files, train+hold, cfg)
    cache = Path(GROUP_CACHE_NAMESPACE)/'group_responses.sqlite3'
    dest = Path(cfg.judge.cache_root)/cache
    dest.parent.mkdir(parents=True, exist_ok=False)
    with sqlite3.connect((Path(old.judge.cache_root)/cache).as_uri()+'?mode=ro', uri=True) as src:
        with sqlite3.connect(dest) as dst:
            src.backup(dst)
    runner = OnlineRunner(model=cfg.judge.model, reasoning_effort=cfg.judge.reasoning_effort,
        timeout_s=cfg.judge.timeout_s, executable=Path('bin/agy').resolve(),
        staging_root=Path('/data/shangguanrz')/('judge'+Path.cwd().name.split('-')[-1]))
    runner.resolve_executable()
    judge = PilotJudge(cfg.judge, runner=runner)
    judge.tokens = sum(read(p)['total_usage']['total_tokens']
                       for p in phase.glob('batch-*/*/judge_results/metrics.json'))
    assert judge.tokens == 631474
    plan.update(config=cfg.to_dict(), start_step=1, resume=str(resume), resume_sha=pin,
                previous_tokens=judge.tokens, audit=audit, previous_signature=old.signature())
    save('plan.json',plan)
    print('Verified resume', pin, cfg.rl.trust_limits, audit)
    run_stages(cfg,judge,train,hold,plan['seeds'],parent,previous=1,resume=resume,source_cfg=old)


if __name__ == '__main__':
    main()
