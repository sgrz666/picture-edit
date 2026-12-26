"""No model weights, remote services, image datasets or network calls."""
from contextlib import nullcontext
from dataclasses import replace
import os
from pathlib import Path

import pytest
import torch

from src.data.canvas_contract import native_pad
from src.pose_control.qwen21_semantic_rl import edit_nft as nft, sampler
from src.pose_control.qwen21_semantic_rl.spatial_nft import spatial_nft_loss
from tests.test_semantic_rl_rollout import TinyPipeline, _condition


def test_report_budget_and_prompt_centering():
    cfg = nft.EditRecipe()
    assert (cfg.updates, cfg.prompts, cfg.candidates, cfg.steps, cfg.lr) == (10, 80, 48, 40, 1e-5)
    assert cfg.updates * cfg.prompts * cfg.candidates == 38400
    assert cfg.times == 39
    with pytest.raises(ValueError):
        replace(cfg, times=41)
    rewards = torch.tensor([[2., 4.], [10., 10.]])
    expected = torch.tensor([[-1., 1.], [0., 0.]]) / (rewards.std(correction=0) + .0001)
    torch.testing.assert_close(nft.advantages(rewards), expected)
    for invalid in (torch.ones(2, 3), torch.tensor([[1., float("nan")]])):
        with pytest.raises(ValueError):
            nft.advantages(invalid)


@pytest.mark.parametrize("beta", [.1, 1.])
def test_loss_and_gradient_against_dense_reference(beta):
    # Independent image-layout calculation of NVlabs' positive/negative reconstruction terms.
    gen = torch.Generator().manual_seed(37)
    x, eps, v, old, ref = [torch.randn(5, 3, 2, 2, generator=gen, requires_grad=True) for _ in range(5)]
    t = torch.tensor([1., .9, .5, .2, .01]).reshape(-1, 1, 1, 1)
    a = torch.tensor([-9., -1., 0., 2., 8.])
    xt = ((1-t)*x + t*eps).detach()
    reward = (a.clamp(-5, 5) / 5 + 1) / 2

    def error(pred):
        diff = xt - t * pred - x.detach()
        scale = diff.detach().double().abs().mean((1, 2, 3)).clamp_min(1e-5)
        return diff.square().mean((1, 2, 3)) / scale

    pos = error(beta*v + (1-beta)*old.detach())
    neg = error((1+beta)*old.detach() - beta*v)
    expected = (5 / beta * (reward*pos + (1-reward)*neg)).mean() + .07*(v-ref.detach()).square().mean()
    cfg = nft.EditRecipe(beta=beta, reference_weight=.07)
    args = [z.flatten(2).transpose(1, 2) for z in (v, old, ref, xt, x)]
    loss = nft.edit_loss(*args, t.flatten(), a, torch.ones(5, 4), cfg)
    torch.testing.assert_close(loss.double(), expected, rtol=1e-6, atol=1e-6)
    loss.backward()
    torch.testing.assert_close(v.grad, torch.autograd.grad(expected, v)[0])
    assert all(p.grad is None for p in (x, eps, old, ref))


def test_full_mask_matches_spatial_without_reference_and_excludes_padding():
    v = torch.tensor([[[.2], [.1], [1e5]]], requires_grad=True)
    z = torch.zeros_like(v)
    valid = torch.tensor([[1., .25, 0.]])
    cfg = nft.EditRecipe(reference_weight=0., clip=1.)
    loss = nft.edit_loss(v, z, z, z+1, z, .5, torch.tensor([.5]), valid, cfg)
    spatial = spatial_nft_loss(v, z, z, z+1, z, .5, torch.ones(1, 1, 3), torch.tensor([[.5]]),
                               torch.ones(1, 1), valid, preserve=0.)
    torch.testing.assert_close(loss.float(), spatial["loss"])
    grad = torch.autograd.grad(loss, v)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(spatial["loss"], v)[0])
    assert grad[0, -1].item() == 0.
    for mask in (valid*0, valid*2):
        with pytest.raises(ValueError):
            nft.edit_loss(v, z, z, z+1, z, .5, torch.tensor([.5]), mask, cfg)


class TinyLoRA(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_A = torch.nn.Parameter(torch.tensor([.125]))

    def cache_context(self, name):
        return nullcontext()

    def forward(self, **inputs):
        z = inputs["hidden_states"]
        text = int((~inputs["img_mask"]).sum())
        return (torch.cat([z.new_zeros(1, text, 64), z * self.lora_A], dim=1),)


class Euler:
    config = {}
    sigmas = torch.linspace(1., 0., 41)
    timesteps = sigmas[:-1] * 1000

    def step(self, velocity, t, latent, *, return_dict):
        return (latent - velocity / 40,)


@pytest.fixture
def setup_edit(tmp_path, monkeypatch):
    monkeypatch.setattr(sampler, "prepare_schedule", lambda *args: (Euler(), 0.))
    pipe = TinyPipeline()
    pipe.transformer = TinyLoRA().eval()
    groups = [(_condition(pipe, tmp_path, prompt=p), native_pad((61, 59))) for p in ("one", "two")]
    cfg = nft.EditRecipe(prompts=2, candidates=3, times=3)
    trainer = nft.EditNFT(pipe, cfg, base_sha256="a"*64, reward_protocol="synthetic-v1",
                          velocity_limits=[1.] * 40)
    return trainer, groups


def scores(cond, canvas, rows):
    assert len(rows) == 3 and all(not r.replay and not r.step_latents for r in rows)
    assert all(r.condition_sha256 == cond.condition_sha256 and len(r.schedule["timesteps"]) == 40
               for r in rows)
    return {row.seed: float(i) for i, row in reversed(list(enumerate(rows)))}


def test_two_pass_accumulation_old_sampling_and_update_count(setup_edit):
    trainer, tasks = setup_edit
    p = trainer.pipe.transformer.lora_A
    start = p.detach().clone()
    r = trainer.step(iter(tasks), scores, seed=9)
    assert r["accepted"] and r["step"] == 1 and r["backward_calls"] == 18
    assert trainer.optimizer.state[p]["step"].item() == 1 and not torch.equal(p, start)
    assert len(r["checks"]) == 6 and len({x["seed"] for x in r["checks"]}) == 6
    assert all(len(set(x["indices"])) == 3 for x in r["checks"])
    torch.testing.assert_close(trainer.state.reference.weights[0], start)
    with torch.no_grad():
        p.add_(.01)
    old = trainer.state.old.weights[0].clone()

    def inspect(cond, canvas, rows):
        assert torch.equal(p, old)
        return scores(cond, canvas, rows)

    r2 = trainer.step(tasks, inspect, seed=9)
    assert r2["step"] == 2 and r["policy_version"] != r2["policy_version"]
    assert {x["seed"] for x in r2["checks"]}.isdisjoint({x["seed"] for x in r["checks"]})


def test_failed_score_or_missing_group_never_steps(setup_edit):
    trainer, tasks = setup_edit
    p = trainer.pipe.transformer.lora_A
    for bad_tasks, score in [(tasks, lambda *args: {}), (tasks[:1], scores),
                             ([tasks[0], tasks[0]], scores),
                             (tasks, lambda c, v, rows: {r.seed: 2. for r in rows}),
                             (tasks, lambda c, v, rows: {r.seed: float("nan") for r in rows})]:
        with pytest.raises(ValueError):
            trainer.step(bad_tasks, score, seed=77)
        assert p.item() == .125 and p.grad is None and not trainer.optimizer.state
        assert trainer.state.updates == 0


def test_rejected_velocity_restores_adam_and_old(setup_edit, monkeypatch):
    trainer, tasks = setup_edit
    trainer.step(tasks, scores, seed=5)
    p = trainer.pipe.transformer.lora_A
    current, old = p.detach().clone(), trainer.state.old.weights[0].clone()
    moments = {k: v.clone() for k, v in trainer.optimizer.state[p].items()}
    audit = trainer._audit

    def inject_drift(probes):
        with torch.no_grad():
            p.add_(1000)
        return audit(probes)

    monkeypatch.setattr(trainer, "_audit", inject_drift)
    r = trainer.step(tasks, scores, seed=5)
    assert not r["accepted"] and r["step"] == 1 and p.grad is None
    assert torch.equal(p, current) and torch.equal(trainer.state.old.weights[0], old)
    for k, v in moments.items():
        assert torch.equal(trainer.optimizer.state[p][k], v)


def test_scoring_cannot_edit_training_latents_or_caps(setup_edit):
    trainer, tasks = setup_edit

    def corrupt(cond, canvas, rows):
        rows[0].final_latent.zero_()
        return scores(cond, canvas, rows)

    with pytest.raises(ValueError, match="modified"):
        trainer.step(tasks, corrupt, seed=1)
    trainer.velocity_limits = (2.,) * 40
    with pytest.raises(ValueError, match="thresholds"):
        trainer.step(tasks, scores, seed=1)
    assert not trainer.optimizer.state


def test_reproducible_ten_steps_and_budget_limit(setup_edit):
    trainer, tasks = setup_edit
    for i in range(10):
        row = trainer.step(tasks, scores, seed=1000)
        assert row["accepted"] and row["step"] == i + 1
        assert row["old_decay"] == pytest.approx((i+1) * .001)
    with pytest.raises(ValueError, match="budget"):
        trainer.step(tasks, scores, seed=1000)


def test_bad_schedule_and_invalid_canvas_abort(setup_edit, monkeypatch):
    trainer, tasks = setup_edit
    cond, _ = tasks[0]
    with pytest.raises(ValueError, match="canvas"):
        trainer.step([(cond, native_pad((32, 32))), tasks[1]], scores, seed=1)
    monkeypatch.setattr(Euler, "timesteps", Euler.timesteps + 5.)
    with pytest.raises(ValueError, match="timesteps"):
        trainer.step(tasks, scores, seed=1)
    assert not trainer.optimizer.state


@pytest.mark.skipif(os.environ.get("SEMANTIC_RL_TEST_DEVICE") != "cuda", reason="Qwen 2.1 CUDA integration")
def test_real_qwen_edit_nft_cuda():
    """One real Diffusers block and PEFT adapter, with synthetic frozen embeddings and rewards."""
    from diffusers import FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline, QwenImage21Transformer2DModel
    from src.pose_control.qwen21_semantic_rl.conditioning import Condition, condition_digest
    from src.pose_control.qwen21_semantic_rl.lora import inject_lora, lora_parameters_digest

    torch.manual_seed(373)
    pipe = TinyPipeline()
    pipe.transformer = QwenImage21Transformer2DModel(
        num_layers=1, num_attention_heads=2, attention_head_dim=16, context_in_dim=32,
        axes_dims_rope=(2, 6, 8),
    )
    pipe._pack_latents = QwenImage21Pipeline._pack_latents
    pipe.scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)
    inject_lora(pipe, rank=2, alpha=2)
    pipe.transformer.cuda().eval()
    before = lora_parameters_digest(pipe.transformer)
    base = "a"*64
    refs = (("source", Path("synthetic_source"), "b"*64, (4, 4)),
            ("pose", Path("synthetic_pose"), "c"*64, (4, 4)))
    canvas = native_pad((63, 61))
    key = condition_digest("edit", base, canvas.canvas_hw, [(r, h, s) for r, _, h, s in refs], torch.float32)
    mask = torch.tensor([[False] + [True]*4 + [False] + [True]*4 + [False] + [True]*4])
    cond = Condition("edit", refs, canvas.canvas_hw, base, key, torch.randn(1, 32, 64),
                     torch.randn(1, 11, 32), None, mask)
    trainer = nft.EditNFT(pipe, nft.EditRecipe(prompts=1, candidates=3, times=2),
                          base_sha256=base, reward_protocol="synthetic-v1", velocity_limits=[1.] * 40)
    row = trainer.step([(cond, canvas)], scores, seed=37)
    assert row["accepted"] and row["backward_calls"] == 6 and row["delta_l2"] > 0
    assert before != lora_parameters_digest(pipe.transformer)
