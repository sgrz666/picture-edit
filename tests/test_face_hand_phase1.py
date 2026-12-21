"""Face/hand pilot contracts, independent of network and pretrained models."""
from pathlib import Path
import importlib.util
import json
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "人脸手部空间强化学习五组消融-20261220"


def script(name):
    spec = importlib.util.spec_from_file_location(name, EXP / "scripts" / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pool_split_is_disjoint_and_no_near_by_resize():
    prep = script("prepare")
    assert prep.shot(58, 85, False) is None
    assert prep.shot(68, 105, False) == "near"
    assert prep.shot(25, 48, True) == "full"
    pool = [{"note": str(i), "id": str(i), "shot": "near", "category": "hand",
             "sha": [str(i)+"a",str(i)+"b"]} for i in range(8)]
    pool[1]["sha"][0] = pool[0]["sha"][0]
    split = prep.split(pool, {"hand": 2}, {"near": 3}, {"7"})
    assert len(split["validation"]) == 2
    assert len(split["train"]) == 3
    all_rows = split["validation"] + split["train"]
    assert len({x for r in all_rows for x in r["sha"]}) == 10
    assert "7" not in {r["note"] for r in all_rows}
    assert prep.split(pool, {"hand": 20}, {"near": 3}, set())["ready"] is False


def test_nft_reduction_and_local_sign():
    from src.pose_control.qwen21_semantic_rl.spatial_nft import spatial_nft_loss
    x0 = torch.zeros(1,4,2)
    x = torch.ones_like(x0) * .5
    old = torch.zeros_like(x)
    v = old.clone().requires_grad_()
    masks = torch.tensor([[[1.,0,0,0],[0.,1,0,0]]])
    advantage = torch.tensor([[.8,-.6]])
    terms = spatial_nft_loss(v, old, old, x, x0, .5, masks, advantage, torch.tensor([[.5,.5]]),
                             torch.ones(1,4), beta=1., clip=1., preserve=1e-4)
    assert terms["loss"].item() == pytest.approx(.5)
    terms["loss"].backward()
    assert v.grad[0,0,0] < 0 < v.grad[0,1,0]
    assert not v.grad[0,2:].any()
    assert terms["preserve"].item() == 0
    assert not old.requires_grad


def test_nft_official_full_mask_and_reference_outside():
    from src.pose_control.qwen21_semantic_rl.spatial_nft import spatial_nft_loss
    x = torch.tensor([[[.2, .3],[.6,.7]]])
    v = torch.tensor([[[.55, .25],[.3, .4]]], requires_grad=True)
    z = torch.zeros_like(x)
    kwargs = dict(current=v, old=z, reference=z, noisy=x, clean=z, t=.6,
                  advantages=torch.tensor([[.4]]), weights=torch.ones(1,1),
                  valid=torch.ones(1,2), beta=.7, clip=2., preserve=.02)
    loss = spatial_nft_loss(masks=torch.ones(1,1,2), **kwargs)
    a, b = x-.6*.7*v, x+.6*.7*v
    expected = (2./.7)*(.6*a.square().mean()/a.detach().abs().mean()
                          + .4*b.square().mean()/b.detach().abs().mean())
    torch.testing.assert_close(loss["loss"], expected)
    local = spatial_nft_loss(masks=torch.tensor([[[1.,0.]]]), **kwargs)
    torch.testing.assert_close(local["preserve"], v[:,1].square().mean())
    kwargs["advantages"].zero_()
    with pytest.raises(ValueError):
        spatial_nft_loss(masks=torch.ones(1,1,2), **kwargs)


def test_dynamic_budget_and_conflicts():
    from src.pose_control.qwen21_semantic_rl.face_hand_credit import allocate
    ids = ["p1:face", "p1:left_hand", "p2:right_hand", "p1_p2:interaction"]
    mask = torch.eye(4)[None].repeat(2,1,1)
    advantage = torch.tensor([[1.,-1.,1.,1.],[0.,1.,0.,0.]])
    _, w = allocate(ids, mask, advantage, "D")
    torch.testing.assert_close(w, torch.tensor([[.5,.2,.2,.1],[0.,1.,0.,0.]]))
    _, w = allocate(ids, mask, advantage, "B")
    assert w.sum().item() == 1 and w[0,0]==1
    mask[0,1] = mask[0,0]
    regions, w = allocate(ids, mask, advantage, "D")
    assert not regions[0,:,0].any() and not w[0,:2].any()


def test_signal_gates_and_arm_schedule():
    from src.pose_control.qwen21_semantic_rl.face_hand_credit import fuse, schedule
    assert len(schedule()) == 10 and schedule().count("near") == 7
    assert schedule()[0] == "near"
    x = torch.tensor([0.,1.] * 4)
    a, report = fuse({"identity": x,"structure":x,"detail":x,"cosine":1.-x}, "face")
    torch.testing.assert_close(a, (2*x-1)*.6)
    assert report["active"]
    a, report = fuse({"identity":x*0,"structure":x*0,"detail":x*0,"cosine":x}, "face")
    assert not a.any() and not report["active"]


def test_policy_restored_on_rejection_and_checkpoint():
    from src.pose_control.qwen21_semantic_rl.nft_policy import PolicyState
    p = torch.nn.Parameter(torch.tensor([1.]))
    state = PolicyState([p])
    opt = torch.optim.AdamW([p],lr=.1)
    p.sum().backward()
    result = state.propose(opt, lambda: {"accepted":False}, decay=.5)
    assert not result["accepted"] and p.item()==1. and not opt.state
    p.sum().backward()
    state.propose(opt, lambda: {"accepted":True}, decay=.5)
    new_value = p.item()
    with torch.no_grad(), state.old.use():
        assert p.item()==pytest.approx((1+new_value)/2)
    with torch.no_grad(), state.reference.use():
        assert p.item()==1.
    assert p.item()==new_value
    other = PolicyState([p])
    other.load_state_dict(state.state_dict())
    torch.testing.assert_close(other.old.weights[0],state.old.weights[0])


def test_rollout_bank_hash_and_reuse(tmp_path):
    from src.pose_control.qwen21_semantic_rl.rollout_bank import seal, verify
    src=tmp_path/"batch"
    src.mkdir()
    (src/"x").write_bytes(b"example")
    record=seal(src, {"policy":"abc","condition":"def"}, status="skipped")
    assert verify(src,record["sha256"],training=False)["status"]=="skipped"
    with pytest.raises(ValueError):
        verify(src,record["sha256"],training=True)
    (src/"x").write_bytes(b"changed")
    with pytest.raises(ValueError):
        verify(src,record["sha256"],training=False)


def example_batch():
    from types import SimpleNamespace
    from src.pose_control.qwen21_semantic_rl.sampler import Rollout
    from src.pose_control.qwen21_semantic_rl.spatial_rl import SpatialBatch
    c=SimpleNamespace(prompt_embeds=torch.zeros(1), reference_latents=torch.zeros(1),
                      condition_sha256="cond",verify_frozen=lambda:None)
    grid=torch.linspace(1.,0.,41)
    rows=[Rollout(i,"noise",torch.randn(1,4,2),(),(),"cond","policy",.7,
                  {"sigmas":grid.tolist(),"timesteps":(grid[:-1]*1000).tolist(),"sde_steps":[]})
          for i in range(8)]
    return SpatialBatch(c, rows, torch.eye(4)[:2][None].repeat(8,1,1),
                        torch.tensor([[1.,-.5],[-1.,.5]]*4),region_ids=("p1:face","p1:left_hand"))


def test_real_autograd_training_and_rollback(monkeypatch):
    from src.pose_control.qwen21_semantic_rl import face_hand_train as train
    from src.pose_control.qwen21_semantic_rl.nft_policy import PolicyState
    from src.pose_control.qwen21_semantic_rl.config import RLConfigSpec
    model=torch.nn.Linear(2,2,bias=False)
    state=PolicyState(model.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3)
    monkeypatch.setattr(train,"predict_velocity",lambda model,cond,x,t:model(x))
    batch=example_batch()
    cfg=RLConfigSpec()
    args=dict(valid=torch.ones(4), arm="D", seed=45, rl=cfg,
              limits={"velocity_mse":.1},beta=1.,clip=1.,preserve=1e-4)
    first=train.update(model,opt,state,batch,**args)
    assert first["accepted"] and first["preserve"]==0
    assert first["gradients"]["norms"]["p1:left_hand"]>0
    second=train.update(model,opt,state,batch,**args)
    assert second["accepted"] and second["preserve"]>0 and state.updates==2
    locked=model.weight.detach().clone()
    args["limits"]={"velocity_mse":1e-20}
    assert not train.update(model,opt,state,batch,**args)["accepted"]
    torch.testing.assert_close(model.weight,locked,rtol=0,atol=0)
    assert state.updates==2


def test_shared_requires_both_tasks():
    from src.pose_control.qwen21_semantic_rl.face_hand_train import eligible
    batch=example_batch()
    assert eligible(batch,"D",shared=True)
    batch.advantages[:,0]=0
    assert not eligible(batch,"D",shared=True)
    assert eligible(batch,"D",shared=False)
    assert not eligible(batch,"B",shared=False)
    assert eligible(batch,"C",shared=False)
