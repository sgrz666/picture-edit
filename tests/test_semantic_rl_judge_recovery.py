"""Offline failure injection for the GPU1 group judge. No CLI requests."""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.pose_control.qwen21_semantic_rl.judge.backends import BackendError
from src.pose_control.qwen21_semantic_rl.judge.group_reward import cli_runner as cli
from src.pose_control.qwen21_semantic_rl.judge.group_reward.repair import score_issues
from tests.test_semantic_rl_group_followup import config, ws
from tests.test_semantic_rl_group_reward import _make_valid_group_response, _make_cli_events


def test_isolated_absolute_paths(ws, tmp_path):
    prompt = (ws.judge_workspace/'judge_prompt.md').read_text(encoding='utf8')
    root = tmp_path/'other session'/'judge_workspace'
    result = cli._absolute_prompt(prompt, root, ws.manifest)
    for rel in ws.manifest['required_files']:
        assert (root/rel).resolve().as_posix() in result
        assert '`'+rel+'`' not in result
    assert str(ws.judge_workspace) not in result
    assert 'merged_hands' in result and 'severe_anatomy_defect' in result
    with pytest.raises(ValueError):
        cli._absolute_prompt(prompt, root, {'required_files':['../private/x']})


def test_hung_stream_has_a_deadline(tmp_path):
    start = time.monotonic()
    with pytest.raises(BackendError, match='timeout'):
        cli._run_stream([sys.executable, '-c', 'import time;time.sleep(30)'], tmp_path, .25)
    assert time.monotonic()-start < 6


class Frozen:
    cli_version = 'fixture'

    def __init__(self, ws, faults):
        self.visual = self.patches = 0
        self.faults = iter(faults)
        self.raw = _make_valid_group_response(ws.manifest)
        row = self.raw['candidates'][4]['regions'][0]
        row.update(error_type='merged_hands', severity='obvious', score=2,
                   score_distribution={'0':0,'1':20,'2':75,'3':5,'4':0})
        assert len(score_issues(self.raw)) == 1

    def resolve_executable(self):
        return 'fake', 'a'*64

    def run_once(self, workspace, **kw):
        self.visual += 1
        events = _make_cli_events(workspace.judge_workspace, workspace.manifest, self.raw,
                                  model=config().judge.model, effort='high')
        return events, 0, 4., workspace.judge_workspace

    def numeric_patch(self, issues):
        self.patches += 1
        error = next(self.faults, None)
        if error:
            raise error
        patch = {k:dict(score=1, distribution={'0':25,'1':75,'2':0,'3':0,'4':0}) for k in issues}
        return SimpleNamespace(raw_result_payload={'patch':patch}, usage={'total_tokens':80},
                               duration_seconds=2., session_sha256='b'*64)


def judge(tmp_path, runner):
    cfg = config().judge
    cfg.cache_root = str(tmp_path/'cache')
    return cli.GroupRewardJudge(cfg, runner=runner)


def test_patch_retry_stays_on_locked_visual_session(ws,tmp_path):
    runner = Frozen(ws,[BackendError('numeric_repair_timeout', retryable=True, usage={'total_tokens':33})])
    result = judge(tmp_path,runner).evaluate_group(ws)
    assert result.status == 'ok'
    assert (runner.visual, runner.patches) == (1,2)
    assert result.usage['total_tokens'] == 54000+33+80
    assert result.raw_response == runner.raw
    assert not score_issues(result.validated_response)
    assert len(result.metrics['sessions']) == 3


def test_invalid_group_no_cache_no_visual_retry_after_patch_exhaustion(ws,tmp_path):
    runner = Frozen(ws,[BackendError('numeric_repair_timeout', retryable=True)]*10)
    j = judge(tmp_path,runner)
    result = j.evaluate_group(ws)
    assert result.status == 'invalid' and j._get_cached(result.cache_key) is None
    assert (runner.visual,runner.patches) == (1,2)
    assert result.metrics['replaceable'] is True
    assert result.compiled_scores is None


@pytest.mark.parametrize('code',['cli_denied_actions','cli_unexpected_tool:write','agy_revision_mismatch'])
def test_stop_on_denied_or_changed_binary(ws,tmp_path,code):
    runner = Frozen(ws,[BackendError(code)])
    result = judge(tmp_path,runner).evaluate_group(ws)
    assert result.status=='invalid' and not result.metrics.get('replaceable')
    assert (runner.visual,runner.patches)==(1,1)


def test_budget_checked_before_retry(ws,tmp_path):
    runner = Frozen(ws,[])
    j = judge(tmp_path,runner)
    j.cfg.budget.max_total_tokens = 54000
    with pytest.raises(RuntimeError,match='budget'):
        j.evaluate_group(ws)
    assert runner.patches==0


def test_numeric_exit_diagnostic_and_usage(tmp_path,monkeypatch):
    cfg = config().judge
    runner = cli.GroupCLIRunner(model=cfg.model, reasoning_effort='high', staging_root=tmp_path)
    monkeypatch.setattr(runner,'resolve_executable', lambda:('agy','a'*64))
    def failure(args, cwd, timeout):
        assert Path(args[args.index('--json-schema')+1]).is_file()
        assert not list(cwd.iterdir())
        return SimpleNamespace(returncode=1,stderr=b'TLS handshake timeout PRIVATE_VALUE',
            stdout=json.dumps({'event':'result','result':{'usage':{'total_tokens':11}}}).encode())
    monkeypatch.setattr(cli,'_run_stream',failure)
    with pytest.raises(BackendError) as info:
        runner.numeric_patch({'C02.overall':{'maximum':1}})
    assert info.value.retryable and 'network' in info.value.code
    assert info.value.usage['total_tokens']==11 and 'PRIVATE_VALUE' not in str(info.value)


def test_replace_only_invalid_score_group_before_update(tmp_path):
    from src.pose_control.qwen21_semantic_rl.spatial_rl import _require_group_score, _RejectedScoreGroup
    cfg=config()
    cfg.rl.max_skipped_batches=2
    cfg.rl.shuffle_pool=True
    failed=SimpleNamespace(status='invalid',error='numeric_repair_invalid',
                           metrics={'replaceable':True,'failure_stage':'repair'})
    with pytest.raises(_RejectedScoreGroup):
        _require_group_score(failed,cfg)
    failed.metrics['replaceable']=False
    with pytest.raises(RuntimeError,match='judge_unusable') as err:
        _require_group_score(failed,cfg)
    assert not isinstance(err.value,_RejectedScoreGroup)
    failed.metrics['replaceable']=True
    cfg.judge.on_invalid_policy='retry_error'
    with pytest.raises(RuntimeError) as err:
        _require_group_score(failed,cfg)
    assert not isinstance(err.value,_RejectedScoreGroup)


def test_failed_patch_cannot_change_evidence_or_send_unknown_fields(ws,tmp_path):
    runner=Frozen(ws,[])
    runner.raw['candidates'][4]['regions'][0]['other']='untrusted'
    result=judge(tmp_path,runner).evaluate_group(ws)
    assert result.status=='invalid' and runner.patches==0


def test_full_audit_and_nonfinite_gate():
    from src.pose_control.qwen21_semantic_rl.policy_audit import guarded_step
    import torch
    cfg=config().rl
    cfg.trust_limits=dict(max_kl=1.,lr_factor=.5,max_kl_by_step={str(k):1. for k in cfg.sde_steps})
    param=torch.nn.Parameter(torch.ones(1))
    opt=torch.optim.AdamW([param],lr=.1)
    param.sum().backward()
    row=dict(step=cfg.sde_steps[0],kl=0.,token_ratio_min=1.,token_ratio_max=1.,sequence_ratio=1.,
             regions={},token_clip_fraction=0.)
    with pytest.raises(RuntimeError,match='Incomplete'):
        guarded_step(opt,[param],cfg,lambda:{'records':[row]})
    assert param.item()==1 and not opt.state


def test_real_cli_argument_assembly_without_network(ws,tmp_path,monkeypatch):
    cfg = config().judge
    runner = cli.GroupCLIRunner(model=cfg.model,reasoning_effort='high',staging_root=tmp_path/'stage')
    monkeypatch.setattr(runner,'resolve_executable',lambda: ('fixture','0'*64))
    response=_make_valid_group_response(ws.manifest)
    def run(args,cwd,timeout):
        assert '--sandbox' in args and timeout>0
        prompt = args[args.index('-p')+1]
        settings=json.loads(Path(args[args.index('--settings')+1]).read_bytes())
        assert settings['permissions']['allow']==[f'{tool}({cwd.as_posix()}/**)' for tool in ('read_file','view_file')]
        assert ws.private_dir.as_posix() not in prompt and not (cwd.parent/'private').exists()
        assert all((cwd/name).as_posix() in prompt for name in ws.manifest['required_files'])
        events = _make_cli_events(cwd,ws.manifest,response,model=cfg.model,effort='high')
        return SimpleNamespace(returncode=0,stderr=b'',stdout=b'\n'.join(json.dumps(x).encode() for x in events))
    monkeypatch.setattr(cli,'_run_stream',run)
    result=judge(tmp_path,runner).evaluate_group(ws)
    assert result.status=='ok' and len(result.event_report.required_files_read)==18


def test_cli_denial_does_not_retry_even_on_timeout(ws,tmp_path):
    runner=Frozen(ws,[])
    def denied(workspace,**kwargs):
        runner.visual+=1
        events=_make_cli_events(workspace.judge_workspace,workspace.manifest,runner.raw,
                                model=config().judge.model,effort='high')
        events[-1]['result']['denied_actions']=['read']
        raise cli._exit_error(SimpleNamespace(returncode=1,stderr=b'timeout'),events,'visual')
    runner.run_once=denied
    result=judge(tmp_path,runner).evaluate_group(ws)
    assert result.error=='cli_denied_actions' and not result.metrics['replaceable']
    assert runner.visual==1 and not runner.patches and result.usage['total_tokens']==54000


def test_numeric_repair_failures_never_redisclose_raw_stderr(tmp_path,monkeypatch):
    runner=cli.GroupCLIRunner(model='gemini-4-hydrogen-high',reasoning_effort='high',staging_root=tmp_path)
    monkeypatch.setattr(runner,'resolve_executable',lambda:('agy','a'*64))
    def cli_failure(args,cwd,timeout):
        assert args[args.index('--print-timeout')+1]=='300s' and timeout==315
        return SimpleNamespace(returncode=1,stderr=b'permission denied: PRIVATE',stdout=b'')
    monkeypatch.setattr(cli,'_run_stream',cli_failure)
    with pytest.raises(BackendError) as err:
        runner.numeric_patch({'C02.overall':{'maximum':1}})
    assert not err.value.retryable and err.value.code=='numeric_repair_denied_exit_1'


def test_no_extra_scoring_session_on_patch_tool_use(ws,tmp_path):
    runner=Frozen(ws,[BackendError('unexpected_repair_tools')])
    result=judge(tmp_path,runner).evaluate_group(ws)
    assert not result.metrics['replaceable'] and result.status=='invalid'
    assert (runner.visual,runner.patches)==(1,1)


def test_reject_mixed_sde_window_before_rollout():
    cfg=config()
    cfg.rl.sde_window='late'
    cfg.rl.trust_limits=dict(max_kl=1.,lr_factor=.5,max_kl_by_step={'1':1.,'2':1.,'3':1.})
    with pytest.raises(ValueError,match='Each SDE step'):
        cfg.validate()
