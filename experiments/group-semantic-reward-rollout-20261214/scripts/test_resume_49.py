from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch

from pilot_pool import config
from resume_49 import OnlineRunner
from src.pose_control.qwen21_semantic_rl.config import load_config
from src.pose_control.qwen21_semantic_rl.policy_audit import guarded_step, validate_limits
from src.pose_control.qwen21_semantic_rl.spatial_rl import _has_hand_signal, _check_pilot_transition
from src.pose_control.qwen21_semantic_rl.judge.group_reward.cli_runner import GroupCLIRunner
from src.pose_control.qwen21_semantic_rl.judge.group_reward.event_validator import _resolve_workspace_relpath
from src.pose_control.qwen21_semantic_rl.judge.backends import BackendError


def configs():
    old = load_config(config)
    old.lora.init_sha256 = 'a'*64
    old.lora.init_from = 'base.safetensors'
    old.rl.trust_limits = dict(max_kl=1., lr_factor=.5)
    new = deepcopy(old)
    new.rl.require_hand_signal = True
    new.rl.trust_limits.update(max_kl=3., max_kl_by_step={'1':1.,'2':2.,'3':3.})
    return old, new


def test_transition():
    old, new = configs()
    _check_pilot_transition(old,new)
    assert old.signature()!=new.signature()
    new.rl.lr *= 2
    with pytest.raises(ValueError,match='locked'):
        _check_pilot_transition(old,new)


@pytest.mark.parametrize('step,ok',[(1,False),(2,True),(3,True),(4,None)])
def test_step_kl(step,ok):
    _, new = configs()
    x = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.AdamW([x],lr=.1)
    x.sum().backward()
    def audit():
        return dict(records=[dict(batch=b,candidate=i,kl=1.5,step=step,regions={},token_ratio_min=1.,
                         token_ratio_max=1.,sequence_ratio=1.,token_clip_fraction=0.)
                        for b in range(new.rl.groups_per_update) for i in range(new.rl.group_size)])
    if ok is None:
        with pytest.raises(RuntimeError,match='uncalibrated'):
            guarded_step(opt,[x],new.rl,audit)
    else:
        assert guarded_step(opt,[x],new.rl,audit)['accepted'] == ok
    if not ok:
        assert x.item()==1 and not opt.state
    else:
        assert x.item()<1


def test_missing_step():
    _, new = configs()
    del new.rl.trust_limits['max_kl_by_step']['3']
    with pytest.raises(ValueError):
        validate_limits(new.rl)


def test_signal():
    b=SimpleNamespace(region_ids=('p1:left_hand','p1:face','p1_p2:interaction'),
        masks=torch.ones(1,3,1),advantages=torch.tensor([[0.,1.,0.]]))
    assert not _has_hand_signal(b)
    b.advantages[0,0]=-1
    assert _has_hand_signal(b)
    b.masks[0,0]=0
    assert not _has_hand_signal(b)
    b.advantages[0,2]=1
    assert _has_hand_signal(b)


def test_relative_read_and_rejection(tmp_path,monkeypatch):
    ws = tmp_path/'group_semantic_reward_v1'
    image = 'candidates/C03/detail.png'
    assert _resolve_workspace_relpath(image,ws,{image}) == image
    with pytest.raises(BackendError):
        _resolve_workspace_relpath(str(tmp_path/'group_semantic-reward-v1'/image),ws,{image})
    runner=OnlineRunner(model='gemini-4-hydrogen-high',reasoning_effort='high')
    monkeypatch.setattr(runner,'resolve_executable',lambda:('agy','sha'))
    monkeypatch.setattr('resume_49.subprocess.run',lambda *a,**kw:SimpleNamespace(
        returncode=0,stdout=b'gemini-4-hydrogen-high  Gemini'))
    monkeypatch.setattr(GroupCLIRunner,'run_once',lambda self,w,**kw:kw['prompt_text'])
    text=runner.run_once(SimpleNamespace(manifest={'required_files':[image]}),prompt_text='task')
    assert text == 'task'  # Actual paths are bound later, when the isolated copy exists.
