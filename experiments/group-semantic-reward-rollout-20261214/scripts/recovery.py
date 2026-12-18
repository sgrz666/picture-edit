"""Offline inspection by default. --train is a separate, explicit operator action."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

from pilot_50 import PilotJudge, room, run_stages, save
from pilot_trust import read, check, parent_sha
from resume_48 import RoutingRunner, verify_binary
from src.pose_control.qwen21_semantic_rl.checkpoint import _read_commit
from src.pose_control.qwen21_semantic_rl.config import load_config, sha256_bytes
from src.pose_control.qwen21_semantic_rl.judge.group_reward.prompts import GROUP_PROMPT_VERSION
from src.pose_control.qwen21_semantic_rl.spatial_rl import (
    _check_pilot_transition, _resume_skips, _selected_groups, choose_cohort,
)

SOURCE = Path('/data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/gpu1-resume-20261215T0425Z')
PHASE = SOURCE/'to-05'
CHECKPOINT = PHASE/'checkpoint-000003'
COMMIT = '92a00690a26ae45684a42984ecf3548e06be09c453bd32773c388ebb3413f7cd'
SKIPS = (
    ('590aca5f3d8d951365ee927593f14401c3dad5d8daec69c331a361ad591b42a9',
     'a6533a8d663c2aa8fd2cddd9261af60315754416495578a74937fc38b44f125e'),
    ('5d674bb792657d6745ad27fbacab6b10888770ccda32bcdae13de37ec008ff16',
     'a5a9ac0a2ae2f18f2b87c87c22a9c34130cd104587e127d26377a118d38335c4'),
)
METRICS = (
    'a4f4dc607d100abb0daf0145522f8278dbe9cc1554406995e728d036a4f9a9d0',
    '84d843a4bebced811ae9a37eba00e255d17cd5168b610f1a21578af446368d67',
    '4ce21b5b6c8f3a45b7101cc841eed38a67da64fcb64fcff733bc49bb1ad704f7',
    '18cf6009eec7818464bc87c885695277728f5d9037580dc2ba477f68d3a0a932',
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def preflight():
    if not __debug__:
        raise RuntimeError('Verification requires Python assertions')
    plan_raw=(SOURCE/'plan.json').read_bytes()
    require(sha256_bytes(plan_raw)=='d5f29ecf2c835bb632291c1a058d65ab844e3acda961a9717d8414ea8cfdb28e','Plan mismatch')
    plan=json.loads(plan_raw)
    cfg=load_config(PHASE/'config.json')
    require(cfg.to_dict()==plan['config'] and cfg.lora.init_sha256==parent_sha,'Original config mismatch')
    marker,_=_read_commit(CHECKPOINT,cfg,cfg.base_manifest_sha256)
    require(marker['commit_sha256']==COMMIT and marker['step']==3 and
            marker['parent']['commit_sha256']==read(Path(plan['resume'])/'.commit.json')['commit_sha256'],
            'Wrong source checkpoint')
    for name,digest in marker['files'].items():
        with (CHECKPOINT/name).open('rb') as f:
            require(hashlib.file_digest(f,'sha256').hexdigest()==digest, 'Checkpoint payload hash mismatch')
    check(Path(cfg.lora.init_from),parent_sha)
    check(Path(plan['resume'])/Path(cfg.lora.init_from).name,plan['resume_sha'])
    for exe in ('bin/agy','probe/agy'):
        verify_binary(SOURCE/exe)
    ids=plan['pool']['train']+plan['pool']['holdout']
    paths=[SOURCE/'conditions'/k/'manifest.json' for k in ids]
    groups=_selected_groups(paths,ids,cfg)
    require([sha for _,_,sha in groups]==plan['manifest_sha256'],'Holdout or condition changed')
    selected=groups[:len(plan['pool']['train'])]
    require([[g['group_id'],sha] for g,_,sha in selected]==marker['extra']['condition_pool_v1'],
            'Checkpoint cohort order changed')
    cursor,skipped=_resume_skips(CHECKPOINT,marker,selected,cfg,SKIPS)
    total=plan['previous_tokens']
    for i,pin in enumerate(METRICS,2):
        key=choose_cohort(selected,cfg,i)[0][0]['group_id']
        raw=(PHASE/f'batch-{i:04d}'/key/'judge_results/metrics.json').read_bytes()
        require(sha256_bytes(raw)==pin,'Unverified judge usage')
        total+=json.loads(raw)['total_usage']['total_tokens']
    require(total==1549240 and total<cfg.judge.budget.max_total_tokens,'Invalid reported usage')
    state=dict(start_step=3,resume=str(CHECKPOINT),resume_sha=marker['files'][Path(cfg.lora.init_from).name],
               previous_tokens=total,previous_signature=cfg.signature(),next_batch_index=cursor,
               skipped_batches=skipped,remaining_skip_budget=cfg.rl.max_skipped_batches-skipped,
               next_group=choose_cohort(selected,cfg,cursor)[0][0]['group_id'],
               prompt_version=GROUP_PROMPT_VERSION)
    print(json.dumps(state,indent=2),flush=True)
    return cfg,plan,state


def launch(bundle):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='1':
        raise RuntimeError('Expected GPU 1')
    old,plan,state=bundle
    room()
    work=Path.cwd()
    require(work.parent==SOURCE.parent and work.name.startswith('gpu1-') and not any(work.iterdir()),
            'Use a new empty sibling run directory')
    cfg=deepcopy(old)
    cfg.judge.cache_root=str(work/'cache')
    cfg.validate()
    _check_pilot_transition(old,cfg)
    (work/'conditions').symlink_to(SOURCE/'conditions',target_is_directory=True)
    for directory in ('bin','probe'):
        (work/directory).symlink_to(SOURCE/directory,target_is_directory=True)
    runner=RoutingRunner(model=cfg.judge.model,reasoning_effort=cfg.judge.reasoning_effort,
        timeout_s=cfg.judge.timeout_s,executable=SOURCE/'bin/agy',staging_root=work/'judge')
    judge=PilotJudge(cfg.judge,runner=runner)
    judge.tokens=state['previous_tokens']
    plan.update(state,config=cfg.to_dict(),steps=[5])
    save('plan.json',plan)
    run_stages(cfg,judge,plan['pool']['train'],plan['pool']['holdout'],plan['seeds'],
               Path(cfg.lora.init_from),previous=3,resume=CHECKPOINT,source_cfg=old,resume_skips=SKIPS,
               stop_after=5)


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--train',action='store_true',help='Explicitly permit training in a new empty run directory')
    args=parser.parse_args(argv)
    bundle=preflight()
    if args.train:
        launch(bundle)


if __name__=='__main__':
    main()
