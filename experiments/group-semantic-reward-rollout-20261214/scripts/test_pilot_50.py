"""Orchestration only. No model, image, CLI call or training output."""
from pathlib import Path
from types import SimpleNamespace
import sys
import pytest
import pilot_50 as pilot

@pytest.mark.parametrize('drop,expected', [(0., [5,15,30]), (-.04, [5]), (0., [2])])
def test_stage_boundaries(monkeypatch, drop, expected):
    recovering = expected == [2]
    stages, saves, evals = [], [], []
    def read(path):
        if path.name == 'pool.json':
            return dict(train=list('abcde'), holdout=list('fghi'))
        if path.name == 'trust.json':
            return dict(parent=pilot.parent_sha, parity=0, kl1344=[1.], kl1351=[2.],
                        limits=dict(max_kl=2., lr_factor=.5))
        if path.name == 'regression_full.json':
            return dict(candidates={i:dict(reinforced=0) for i in range(8)})
        if path.name == '.commit.json':
            return dict(files={'parent': 'sha'})
        return dict(provenance=dict(pair=dict(note_id=path.parent.name)), manifest_sha256='catalog')

    def train(**kwargs):
        start = sum(stages) + (3 if recovering else 0)
        assert kwargs['resume'] == (Path(f'to-{start:02d}').resolve()/'checkpoint' if start else None)
        stages.append(kwargs['updates'])
        return dict(frozen_unchanged=True, checkpoint=dict(path='checkpoint', reloaded=True),
                    optimizer_updates=[dict(step=i, accepted=True, post_update=dict(transitions=8),
                                            first_replay_parity=0.) for i in range(start+1,start+kwargs['updates']+1)])

    def evaluate(**kwargs):
        names = [arm[0] for arm in kwargs['arms']]
        evals.append((names,kwargs['seed']))
        metrics = {k:dict(mean=drop,measured_groups=4) for k in ('pose_oks','identity_cosine','background')}
        return dict(summary={k:metrics for k in names+[names[-1]+'_minus_parent']})

    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','1')
    monkeypatch.setattr(sys,'argv',['pilot_50.py'])
    monkeypatch.setattr(pilot,'read',read)
    monkeypatch.setattr(pilot,'save',lambda name, doc:saves.append(name))
    monkeypatch.setattr(pilot,'room',lambda:None)
    monkeypatch.setattr(pilot,'release',lambda:None)
    monkeypatch.setattr(pilot,'complete_holdout',list)
    monkeypatch.setattr(pilot,'check',lambda *args:None)
    monkeypatch.setattr(pilot,'_selected_groups',lambda *args:None)
    monkeypatch.setattr(pilot,'check_group_training',lambda cfg:None)
    monkeypatch.setattr(pilot,'PilotJudge',lambda cfg:SimpleNamespace(
        runner=SimpleNamespace(resolve_executable=lambda:None),tokens=0))
    cfg = pilot.load_config(pilot.config)
    cfg.lora.init_from = 'parent'
    cfg.lora.init_sha256 = pilot.parent_sha
    monkeypatch.setattr(pilot,'load_config',lambda path:cfg)
    monkeypatch.setattr(pilot,'run_spatial_rl',lambda cfg, **kw:train(**kw))
    monkeypatch.setattr(pilot,'run_eval_arms',lambda cfg, **kw:evaluate(**kw))
    if recovering:
        pilot.run_stages(cfg, SimpleNamespace(tokens=0), ['train'], list('abcdef'), [20261214,20261215],
                         Path('parent'), previous=3, resume=Path('to-03/checkpoint').resolve(), stop_after=5)
        assert saves == ['completed-5.json']
        assert evals == [(['parent','u5'], 20261214)]
    elif drop:
        with pytest.raises(RuntimeError,match='holdout gate'):
            pilot.main()
        assert saves == ['plan.json']
    else:
        pilot.main()
        assert saves[-1] == 'completed-50.json'
        assert evals[-2:] == [(['parent','u20','u50'], s) for s in (20261214,20261215)]
    assert stages == expected
