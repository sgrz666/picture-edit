"""Resume the second committed pilot step with a separate, read-only server CLI."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import subprocess
import time
import yaml

from pilot_50 import PilotJudge, inputs, run_stages, room, save
from pilot_trust import check, read, parent_sha
from src.pose_control.qwen21_semantic_rl.judge.backends import BackendError
from src.pose_control.qwen21_semantic_rl.config import load_config, sha256_bytes
from src.pose_control.qwen21_semantic_rl.judge.group_reward.cli_runner import GroupCLIRunner
from src.pose_control.qwen21_semantic_rl.judge.gemini_cli import AGY_SHA256
from src.pose_control.qwen21_semantic_rl.spatial_rl import _selected_groups

previous = Path.cwd().parent/'gpu1-resume-20261215T0348Z'
checkpoint = previous/'to-05/checkpoint-000002'
pin = 'f4a0db7d2fd4def6620689c7f6552dc312499070582c1d91d65184a6318aa448'
profile = Path('/data/shangguanrz/.config/rl-judge-20261215/config.yaml')
keys = ('HTTPS_PROXY','HTTP_PROXY','https_proxy','http_proxy','ALL_PROXY','all_proxy','NO_PROXY','no_proxy')


def routes():
    if os.environ.get("PILOT_SSH_JUDGE") == "1":
        yield 'ssh', 'http://127.0.0.1:17897'
    yield 'direct', None
    if profile.exists():
        if profile.stat().st_mode & 0o077 or profile.stat().st_uid != os.getuid():
            raise RuntimeError('Expected private judge profile')
        data = yaml.safe_load(profile.read_bytes())
        assert data['port'] == 18693 and data['allow-lan'] is False
        yield 'server', 'http://'+data['authentication'][0]+'@127.0.0.1:18693'
    yield 'shared', 'http://127.0.0.1:7890'


@contextmanager
def network(proxy):
    old = {k:os.environ.get(k) for k in keys}
    try:
        for k in keys:
            os.environ.pop(k,None)
        if proxy:
            for k in keys[:4]:
                os.environ[k] = proxy
        os.environ['NO_PROXY'] = os.environ['no_proxy'] = 'localhost,127.0.0.1,::1'
        yield
    finally:
        for k,v in old.items():
            if v is None:
                os.environ.pop(k,None)
            else:
                os.environ[k]=v


def verify_binary(p):
    if p.stat().st_mode & 0o222 or p.parent.stat().st_mode & 0o222:
        raise RuntimeError('The CLI file and directory must be read-only')
    with p.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=AGY_SHA256:
            raise RuntimeError('Unexpected agy version')


def available(model, *, prefer_last=None):
    probe = Path('probe/agy').resolve()
    verify_binary(probe)
    for name, url in sorted(routes(), key=lambda route: route[0] == prefer_last):
        with network(url):
            try:
                for host in ('oauth2.googleapis.com','cloudcode-pa.googleapis.com'):
                    p = subprocess.run(['curl','-q','-Is','-o','/dev/null','--max-time','10',
                                        '-w','%{http_code}','https://'+host+'/'],
                                       stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=12)
                    if p.returncode or p.stdout not in (b'200',b'301',b'302',b'403',b'404',b'405'):
                        break
                else:
                    proc = subprocess.run([str(probe),'models'],stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=50)
                    if proc.returncode==0 and any(line.split()[:1]==[model.encode()]
                                                  for line in proc.stdout.splitlines()):
                        verify_binary(probe)
                        print('Judge route:',name,flush=True)
                        return name,url
            except subprocess.TimeoutExpired:
                pass
    return None


class RoutingRunner(GroupCLIRunner):
    chosen = None
    failed_route = None

    def run_once(self,workspace,*,prompt_text,**kwargs):
        deadline=time.monotonic()+6*3600
        while time.monotonic()<deadline:
            self.chosen=available(self.model, prefer_last=self.failed_route)
            if self.chosen:
                break
            print('Waiting for server CLI access',flush=True)
            time.sleep(180)
        else:
            raise RuntimeError('No route to judge within six hours')
        try:
            with network(self.chosen[1]):
                response=super().run_once(workspace, prompt_text=prompt_text, **kwargs)
        except BackendError as exc:
            if exc.retryable:
                self.failed_route=self.chosen[0]
            raise
        self.failed_route=None
        return response

    def numeric_patch(self,issues):
        if self.chosen is None:
            raise RuntimeError('No audited connection for numeric patch')
        # The long visual session may outlive its network connection.
        selected = available(self.model, prefer_last=self.failed_route)
        if selected is None:
            raise BackendError("numeric_repair_network_unavailable", retryable=True)
        self.chosen = selected
        try:
            with network(selected[1]):
                receipt=super().numeric_patch(issues)
        except BackendError as exc:
            if exc.retryable:
                self.failed_route=selected[0]
            raise
        self.failed_route=None
        return receipt


def main():
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='1':
        raise RuntimeError('GPU 1 and assertions required')
    room()
    verify_binary(Path('bin/agy'))
    verify_binary(Path('probe/agy'))
    assert sha256_bytes((previous/'plan.json').read_bytes())=='1924e48d2a1e45ad23444e7e410a9a9294dce0f916a25b7cf9a927ed580620a1'
    plan=read(previous/'plan.json')
    cfg=load_config(previous/'to-05/config.json')
    assert cfg.to_dict()==plan['config'] and cfg.lora.init_sha256==parent_sha
    parent=Path(cfg.lora.init_from)
    check(parent,parent_sha)
    check(checkpoint/parent.name,pin)
    assert sha256_bytes((checkpoint/'training.pt').read_bytes())=='3c5d593d08946282811b3e17200d4a1a47d2250b596e2e4d5b95312ebdca9365'
    marker=read(checkpoint/'.commit.json')
    assert marker['step']==2 and marker['run_signature']==cfg.signature()
    assert marker['extra']['next_batch_index']==2
    train,hold=plan['pool']['train'],plan['pool']['holdout']
    files=inputs(train+hold)['manifests']
    assert [read(p)['manifest_sha256'] for p in files]==plan['manifest_sha256']
    _selected_groups(files,train+hold,cfg)
    runner=RoutingRunner(model=cfg.judge.model,reasoning_effort=cfg.judge.reasoning_effort,
        timeout_s=cfg.judge.timeout_s, executable=Path('bin/agy').resolve(),
        staging_root=Path('/data/shangguanrz')/('judge'+Path.cwd().name.split('-')[-1]))
    judge=PilotJudge(cfg.judge,runner=runner)
    judge.tokens=plan['previous_tokens']+sum(read(p)['total_usage'].get('total_tokens',0)
        for p in (previous/'to-05').glob('batch-*/*/judge_results/metrics.json'))
    plan.update(start_step=2,resume=str(checkpoint),resume_sha=pin,previous_tokens=judge.tokens,
                previous_signature=cfg.signature())
    save('plan.json',plan)
    print('Verified update 2',pin,cfg.signature(),judge.tokens,flush=True)
    run_stages(cfg,judge,train,hold,plan['seeds'],parent,previous=2,resume=checkpoint)


if __name__=='__main__':
    main()
