"""Run offline against the sealed server snapshot. Replies below are test fixtures only."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from jsonschema import Draft7Validator

from recovery import PHASE, read, load_config, sha256_bytes
from src.pose_control.qwen21_semantic_rl.judge.backends import BackendError
from src.pose_control.qwen21_semantic_rl.judge.group_reward import cli_runner as cli
from src.pose_control.qwen21_semantic_rl.judge.group_reward.repair import score_issues
from src.pose_control.qwen21_semantic_rl.judge.group_reward.workspace import verify_workspace_integrity
from src.pose_control.qwen21_semantic_rl.judge.group_reward.prompts import build_judge_prompt_md, build_rubric_md


def test_frozen_1782(tmp_path):
    source = PHASE/'batch-0005/author8_video_rl_vpair_1782_6836fd96'
    if not source.exists():
        pytest.skip("Requires frozen sg batch-0005")
    assert tmp_path.resolve() not in source.parents and source not in tmp_path.resolve().parents

    def sealed(path, digest):
        raw = (source/path).read_bytes()
        assert sha256_bytes(raw)==digest
        return raw

    binding = json.loads(sealed('private/policy_binding.json',
        '7836716ac47af05a6c1e14fb63ddac9332609b10e9bd8a570e4af68fcddd67ca'))
    response = json.loads(sealed('judge_results/response_attempt_02.json',
        '63bd025a61143e0b728e504f7d253f7aa80129ae95a2cebfe11c5bec6173dfc2'))
    stream = sealed('judge_results/events_attempt_02.jsonl',
        '523897ba92a6482f43149b68f1569003d9b1e8f6d53a058cf7bf12b704fb0e1d')
    locked = source/'judge_workspace'
    manifest = read(locked/'manifest.json')
    schema = read(locked/'schema.json')
    assert Draft7Validator(schema).is_valid(response)
    issues = score_issues(response)
    assert set(issues)=={'C02.overall','C05.p1:left_hand','C05.p2:right_hand','C05.p1_p2:interaction'}
    assert all(item['maximum']==1 for item in issues.values())
    with pytest.raises(ValueError,match='cannot exceed'):
        cli.validate_group_response(response,manifest)

    ws = SimpleNamespace(judge_workspace=locked, file_digests=binding['file_digests'],
        manifest=manifest, schema=schema, group_id=manifest['group_id'], policy_version=binding['policy_version'],
        rubric_sha256=binding['rubric_sha256'], schema_sha256=binding['schema_sha256'])
    verify_workspace_integrity(ws)
    tools = [json.loads(line) for line in stream.splitlines() if json.loads(line)['step_type']=='tool']
    assert sum(t['state']=='DONE' for t in tools)==18
    root = Path(tools[0]['parameters']['Path']).parents[1]
    verify_workspace_integrity(ws,root_override=root)
    rubric = build_rubric_md(rubric_version=manifest['rubric_version'], criteria=None,
                             preserve_constraints=None, applicable_regions=manifest['applicable_regions'])
    text = build_judge_prompt_md(manifest,task_md=(locked/'task.md').read_text(),rubric_md=rubric)
    rendered = cli._absolute_prompt(text,root,manifest)
    assert all((root/name).as_posix() in rendered for name in manifest['required_files'])
    assert '`references/source.png`' not in rendered

    class Replay:
        cli_version='offline-fixture'
        visuals=patches=0
        def resolve_executable(self):
            return 'NOT_EXECUTABLE', '0'*64
        def run_once(self, workspace, **kwargs):
            self.visuals+=1
            # Saved logs only contain tool steps. Supply synthetic envelope metadata.
            events=[{'event':'init','init':{'model':cfg.model,'effort':cfg.reasoning_effort}}]
            for t in tools:
                events.append(dict(event=t['event'],step_update=dict(
                    step_type='tool',step_index=t['step_index'],state=t['state'],tool_name=t['tool_name'],
                    tool_info=dict(parameters=t['parameters'],error=t['error']))))
            events.append(dict(event='result',result=dict(status='SUCCESS',model=cfg.model,
                num_turns=1,conversation_id='offline-fixture',structured_output=response)))
            return events,0,0,root
        def numeric_patch(self, frozen):
            self.patches+=1
            assert frozen==issues
            if self.patches==1 or fail:
                raise BackendError('numeric_repair_timeout',retryable=True)
            # Artificial values exercise only schema and evidence invariants. Never save to a real cache.
            reply={k:dict(score=1,distribution={'0':20,'1':80,'2':0,'3':0,'4':0}) for k in frozen}
            return SimpleNamespace(raw_result_payload={'patch':reply},session_sha256='b'*64,
                                   usage={},duration_seconds=0.)

    cfg=load_config(PHASE/'config.json').judge
    for fail in (True,False):
        ws.judge_results = tmp_path/('failure' if fail else 'fixture')
        ws.judge_results.mkdir()
        cfg.cache_root=str(ws.judge_results/'test-cache')
        runner=Replay()
        judge=cli.GroupRewardJudge(cfg,runner=runner)
        result=judge.evaluate_group(ws)
        assert (runner.visuals,runner.patches)==(1,2)
        assert result.raw_response==response
        if fail:
            assert result.status=='invalid' and result.metrics['replaceable']
            assert judge._get_cached(result.cache_key) is None and result.compiled_scores is None
        else:
            assert result.status=='ok',result.error
            assert len(result.event_report.required_files_read)==18
            assert not score_issues(result.validated_response)
            for before,after in zip(response['candidates'],result.validated_response['candidates'],strict=True):
                assert before['anatomy_diagnosis']==after['anatomy_diagnosis']
                for r,t in zip(before['regions'],after['regions'],strict=True):
                    assert {k for k in r if r[k]!=t[k]} <= {'score','score_distribution'}
    verify_workspace_integrity(ws)
    print('Frozen 1782: 18 reads, four caps, synthetic retry success and exhaustion verified')
