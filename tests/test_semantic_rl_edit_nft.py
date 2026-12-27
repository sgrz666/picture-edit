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


def test_pilot_recipes_and_candidate_group_sizes():
    for obj in ("global", "spatial", "joint"):
        cfg = nft.EditRecipe.pilot(obj)
        assert (cfg.prompts, cfg.candidates, cfg.steps, cfg.times, cfg.updates) == (8, 8, 40, 4, 10)
        assert cfg.time_sampling == "stratified"
        assert cfg.updates * cfg.prompts * cfg.candidates == 640
    for c in (8, 16, 24, 48):
        assert nft.EditRecipe(prompts=4, candidates=c, times=4, time_sampling="stratified").candidates == c
    for bad in (
        dict(objective="global", stage_weighting="phase_credit"),
        dict(objective="global", anomaly_guard=True),
        dict(objective="spatial", time_sampling="uniform"),
        dict(objective="joint", global_share=0.0),
    ):
        with pytest.raises(ValueError):
            nft.EditRecipe.pilot(**bad) if "objective" in bad else nft.EditRecipe(**bad)


def test_old_interval_two_and_verl_delayed_ema_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(sampler, "prepare_schedule", lambda *args: (Euler(), 0.))
    pipe = TinyPipeline()
    pipe.transformer = TinyLoRA().eval()
    tasks = [(_condition(pipe, tmp_path, prompt=p), native_pad((61, 59))) for p in ("p1", "p2")]
    cfg = nft.EditRecipe(prompts=2, candidates=3, times=2, time_sampling="stratified",
                         old_interval=2, old_schedule="verl")
    trainer = nft.EditNFT(pipe, cfg, base_sha256="a"*64, reward_protocol="synthetic-v1",
                          velocity_limits=[1.] * 40)
    old0 = trainer.state.old.weights[0].clone()
    r1 = trainer.step(tasks, scores, seed=21)
    assert r1["accepted"] and r1["step"] == 1 and not r1["old_refreshed"] and r1["old_decay"] is None
    assert torch.equal(trainer.state.old.weights[0], old0)
    r2 = trainer.step(tasks, scores, seed=21)
    assert r2["accepted"] and r2["step"] == 2 and r2["old_refreshed"] and r2["old_decay"] == 0.0
    assert torch.equal(trainer.state.old.weights[0], pipe.transformer.lora_A.detach().cpu())


def _joint_scores_factory(severe_first=False):
    def _score(cond, canvas, rows):
        t = canvas.token_valid_coverage().numel()
        seeds = tuple(r.seed for r in rows)
        masks = torch.zeros(len(rows), 2, t)
        masks[:, 0, : t // 4] = 1.0
        masks[:, 1, t // 4 : t // 2] = 1.0
        adv = torch.tensor([[0.9, -0.8], [-0.7, 0.6], [0.4, 0.3]][: len(rows)])
        severe = {seeds[0]: ("extra_face_severe_anatomy",)} if severe_first else None
        regions = nft.RegionScores(seeds, ("p1:face", "p1:right_hand"), masks, adv, severe_candidates=severe)
        g_scores = {seeds[0]: 0.95, seeds[1]: 0.55, seeds[2]: 0.25}
        return nft.JointScores(global_scores=g_scores, regions=regions, severe_candidates=severe)
    return _score


def test_spatial_joint_staged_and_gradient_audit_invariance(tmp_path, monkeypatch):
    monkeypatch.setattr(sampler, "prepare_schedule", lambda *args: (Euler(), 0.))
    for objective, extra_kw in [
        ("spatial", {}),
        ("joint", {"global_share": 0.35}),
        ("joint", {"global_share": 0.35, "stage_weighting": "phase_credit"}),
    ]:
        def _make_trainer():
            pipe = TinyPipeline()
            pipe.transformer = TinyLoRA().eval()
            tasks = [(_condition(pipe, tmp_path, prompt=p), native_pad((61, 59))) for p in ("a", "b")]
            cfg = nft.EditRecipe.pilot(objective, prompts=2, candidates=3, times=2, **extra_kw)
            tr = nft.EditNFT(pipe, cfg, base_sha256="a"*64, reward_protocol="synthetic-v2",
                             velocity_limits=[10.] * 40)
            return tr, tasks

        tr_plain, tasks_plain = _make_trainer()
        tr_audit, tasks_audit = _make_trainer()
        scorer = (lambda c, cv, rows: _joint_scores_factory()(c, cv, rows).regions) if objective == "spatial" else _joint_scores_factory()
        r_plain = tr_plain.step(tasks_plain, scorer, seed=42, audit_gradients=False)
        r_audit = tr_audit.step(tasks_audit, scorer, seed=42, audit_gradients=True)
        assert r_plain["accepted"] and r_audit["accepted"]
        torch.testing.assert_close(tr_plain.pipe.transformer.lora_A, tr_audit.pipe.transformer.lora_A, rtol=0, atol=0)
        assert r_plain["gradient_norm"] == pytest.approx(r_audit["gradient_norm"], rel=1e-6)
        assert r_plain["gradients"] is None and r_audit["gradients"] is not None
        g = r_audit["gradients"]
        assert "p1:face" in g["norms"] and "p1:right_hand" in g["norms"]
        assert "group/face" in g["norms"] and "group/right_hand" in g["norms"]
        assert "cancellation" in g and "local_slots" in g["cancellation"]
        if objective == "joint":
            assert "global" in g["norms"] and r_audit["reward_stats"]["prompts"] == 2


def test_joint_global_reward_cannot_override_local_negative_signal():
    cfg = nft.EditRecipe.pilot("joint", global_share=0.45)
    # 6 tokens: token 0-1 face, token 2 protected severe defect, token 3-4 outside background, token 5 padding
    valid = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 0.0]])
    masks = torch.tensor([[[1.0, 1.0, 0.0, 0.0, 0.0, 0.0]]])
    reserved = torch.tensor([[True, True, True, False, False, False]])
    adv_local = torch.tensor([[-1.0]])
    weights = torch.tensor([[1.0]])
    local = (masks, adv_local, weights, reserved)
    old = torch.zeros(1, 6, 2)
    ref = torch.zeros(1, 6, 2)
    clean = torch.zeros(1, 6, 2)
    x = torch.ones(1, 6, 2)

    grads = []
    for g_adv in (-5.0, 0.0, 5.0):
        v = torch.full((1, 6, 2), 0.25, requires_grad=True)
        loss = nft._candidate_loss(v, old, ref, x, clean, 0.5, torch.tensor([g_adv]), valid, cfg, local)
        loss.backward()
        grads.append(v.grad.clone())
    # Face tokens (0, 1), protected token (2), and padding token (5) must be 100% invariant to global advantage!
    for idx in (0, 1, 2, 5):
        torch.testing.assert_close(grads[0][0, idx], grads[1][0, idx], rtol=0, atol=0)
        torch.testing.assert_close(grads[1][0, idx], grads[2][0, idx], rtol=0, atol=0)
    # Outside background tokens (3, 4) DO respond to global advantage.
    assert not torch.allclose(grads[0][0, 3], grads[2][0, 3])
    assert grads[0][0, 5].abs().sum().item() == 0.0


def test_anomaly_guard_truncates_global_and_local_positive_without_recentering(tmp_path, monkeypatch):
    monkeypatch.setattr(sampler, "prepare_schedule", lambda *args: (Euler(), 0.))

    def _run(guard: bool):
        pipe = TinyPipeline()
        pipe.transformer = TinyLoRA().eval()
        tasks = [(_condition(pipe, tmp_path, prompt=p), native_pad((61, 59))) for p in ("p1", "p2")]
        cfg = nft.EditRecipe.pilot("joint", prompts=2, candidates=3, times=2, anomaly_guard=guard)
        tr = nft.EditNFT(pipe, cfg, base_sha256="a"*64, reward_protocol="synthetic-v2",
                         velocity_limits=[10.] * 40)
        return tr.step(tasks, _joint_scores_factory(severe_first=True), seed=55)

    r_off = _run(False)
    r_on = _run(True)
    # Candidate 0 in each prompt had global score 0.95 (positive advantage) and face advantage +0.9.
    assert r_off["advantages"][0][0] > 0.0
    assert r_on["advantages"][0][0] == 0.0
    # Non-severe candidates (indices 1 and 2) are NOT recentered.
    assert r_on["advantages"][0][1:] == pytest.approx(r_off["advantages"][0][1:])
    assert r_on["anomaly_guard"]["truncated_candidates"] == 2
    assert r_on["regional"][0]["advantages"][0][0] == 0.0
    assert r_on["regional"][0]["advantages"][0][1] == pytest.approx(-0.8)


class _PEFTTinyLoRA(torch.nn.Module):
    """Minimal PEFT-named LoRA adapter compatible with checkpoint.py and TinyPipeline."""

    def __init__(self):
        super().__init__()
        self.base = torch.nn.Linear(64, 64, bias=False).requires_grad_(False)
        torch.nn.init.eye_(self.base.weight)
        self.proj = torch.nn.Module()
        self.proj.lora_A = torch.nn.ModuleDict({"semantic_rl": torch.nn.Linear(64, 2, bias=False)})
        self.proj.lora_B = torch.nn.ModuleDict({"semantic_rl": torch.nn.Linear(2, 64, bias=False)})
        with torch.no_grad():
            torch.nn.init.constant_(self.proj.lora_A["semantic_rl"].weight, 0.05)
            torch.nn.init.constant_(self.proj.lora_B["semantic_rl"].weight, 0.05)

    def cache_context(self, name):
        return nullcontext()

    def forward(self, **inputs):
        z = inputs["hidden_states"]
        text = int((~inputs["img_mask"]).sum())
        out = self.base(z) + self.proj.lora_B["semantic_rl"](self.proj.lora_A["semantic_rl"](z))
        return (torch.cat([z.new_zeros(1, text, 64), out], dim=1),)


def test_edit_nft_checkpoint_save_and_resume_bit_exact(tmp_path, monkeypatch):
    from src.pose_control.qwen21_semantic_rl.config import load_config

    monkeypatch.setattr(sampler, "prepare_schedule", lambda *args: (Euler(), 0.))
    base = "a" * 64
    rl_cfg = replace(load_config(), base_manifest_sha256=base)

    def _build():
        pipe = TinyPipeline()
        pipe.transformer = _PEFTTinyLoRA().eval()
        tasks = [(_condition(pipe, tmp_path, prompt=p), native_pad((61, 59))) for p in ("p1", "p2")]
        recipe = nft.EditRecipe.pilot("joint", prompts=2, candidates=3, times=2, old_interval=2)
        tr = nft.EditNFT(pipe, recipe, base_sha256=base, reward_protocol="ckpt-test-v1",
                         velocity_limits=[50.] * 40)
        return tr, tasks

    tr_continuous, tasks_c = _build()
    r1 = tr_continuous.step(tasks_c, _joint_scores_factory(), seed=101)
    r2 = tr_continuous.step(tasks_c, _joint_scores_factory(), seed=101)
    ckpt_dir = tmp_path / "ckpt-step2"
    marker = tr_continuous.save_checkpoint(ckpt_dir, cfg=rl_cfg, policy_version=r2["policy_version"])
    assert marker["optimizer_kind"] == "Adam" and marker["step"] == 2
    assert marker["extra"]["edit_nft_signature"] == tr_continuous.signature
    assert marker["policy_version"] == nft.sha256_json(
        {"base_manifest_sha256": base, "lora": marker["lora_digest"], "step": 2}
    )
    assert marker["policy_version"] == r2["current_policy_version"]
    assert marker["extra"]["rollout_policy_version"] == r2["rollout_policy_version"]
    assert r1["rollout_policy_version"] == r2["rollout_policy_version"] != marker["policy_version"]
    with pytest.raises(ValueError, match="Current"):
        tr_continuous.save_checkpoint(tmp_path / "wrong", cfg=rl_cfg, policy_version=r2["rollout_policy_version"])

    r3_expected = tr_continuous.step(tasks_c, _joint_scores_factory(), seed=101)

    # Resume into a fresh trainer with perturbed initial weights to verify full restoration.
    tr_resumed, tasks_r = _build()
    with torch.no_grad():
        for p in tr_resumed.state.parameters:
            p.add_(9.9)
    loaded = tr_resumed.load_checkpoint(ckpt_dir, cfg=rl_cfg)
    assert loaded["step"] == 2 and tr_resumed.state.updates == 2
    assert tr_resumed.signature == tr_continuous.signature
    assert tr_resumed.initial_lora == tr_continuous.initial_lora
    r3_resumed = tr_resumed.step(tasks_r, _joint_scores_factory(), seed=101)
    assert r3_resumed["loss"] == pytest.approx(r3_expected["loss"], rel=1e-7, abs=1e-7)
    for p1, p2 in zip(tr_continuous.state.parameters, tr_resumed.state.parameters, strict=True):
        torch.testing.assert_close(p1, p2, rtol=0, atol=0)

    # Mismatched recipe must be rejected cleanly.
    pipe_bad = TinyPipeline()
    pipe_bad.transformer = _PEFTTinyLoRA().eval()
    tr_bad = nft.EditNFT(
        pipe_bad, nft.EditRecipe.pilot("spatial", prompts=2, candidates=3, times=2),
        base_sha256=base, reward_protocol="ckpt-test-v1", velocity_limits=[50.] * 40,
    )
    with pytest.raises(ValueError, match="signature"):
        tr_bad.load_checkpoint(ckpt_dir, cfg=rl_cfg)


def test_phase1_six_arm_ablation_matrix_single_variable_contract():
    from src.pose_control.qwen21_semantic_rl.nft_ablation import (
        build_phase1_ablation_matrix,
        validate_ablation_matrix,
    )

    matrix = build_phase1_ablation_matrix(
        base_manifest_sha256="1" * 64,
        parent_lora_sha256="2" * 64,
        dataset_sha256="3" * 64,
        reward_protocol="face-hand-v2",
    )
    assert matrix["effective_candidates_per_arm"] == 640
    assert matrix["total_effective_candidates"] == 3840
    deltas = validate_ablation_matrix(matrix)
    assert deltas == {
        "B_vs_C": ["objective"],
        "C_vs_D": ["global_share", "objective"],
        "D_vs_E": ["anomaly_guard"],
        "D_vs_F": ["stage_weighting"],
    }
    # Corrupting a second variable in E without rehashing fails SHA256; rehashing still fails single-variable check.
    matrix["arms"]["E"]["recipe"]["beta"] = 0.5
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        validate_ablation_matrix(matrix)
    from src.pose_control.qwen21_semantic_rl.nft_ablation import canonical_matrix_digest
    matrix["matrix_sha256"] = canonical_matrix_digest(matrix)
    with pytest.raises(ValueError, match="Controlled pair D_vs_E"):
        validate_ablation_matrix(matrix)


@pytest.mark.skipif(os.environ.get("SEMANTIC_RL_TEST_DEVICE") != "cuda", reason="Qwen 2.1 CUDA integration")
def test_real_qwen_joint_staged_checkpoint_cuda(tmp_path):
    """Real Diffusers Qwen 2.1 block + PEFT LoRA: Joint + Staged + Guard + GradientAudit + Resume on CUDA."""
    from diffusers import FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline, QwenImage21Transformer2DModel
    from src.pose_control.qwen21_semantic_rl.conditioning import Condition, condition_digest
    from src.pose_control.qwen21_semantic_rl.config import load_config
    from src.pose_control.qwen21_semantic_rl.lora import inject_lora, lora_parameters_digest

    rl_cfg = load_config()
    base = rl_cfg.base_manifest_sha256

    def _make_pipe():
        torch.manual_seed(707)
        pipe = TinyPipeline()
        pipe.transformer = QwenImage21Transformer2DModel(
            num_layers=1, num_attention_heads=2, attention_head_dim=16, context_in_dim=32,
            axes_dims_rope=(2, 6, 8),
        )
        pipe._pack_latents = QwenImage21Pipeline._pack_latents
        pipe.scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)
        inject_lora(pipe, rank=2, alpha=2, adapter_name=rl_cfg.lora.adapter_name)
        pipe.transformer.cuda().eval()
        return pipe

    pipe = _make_pipe()
    before = lora_parameters_digest(pipe.transformer)
    refs = (("source", Path("synthetic_source"), "b" * 64, (4, 4)),
            ("pose", Path("synthetic_pose"), "c" * 64, (4, 4)))
    canvas = native_pad((63, 61))
    key = condition_digest("edit", base, canvas.canvas_hw, [(r, h, s) for r, _, h, s in refs], torch.float32)
    mask = torch.tensor([[False] + [True] * 4 + [False] + [True] * 4 + [False] + [True] * 4])
    cond = Condition("edit", refs, canvas.canvas_hw, base, key, torch.randn(1, 32, 64),
                     torch.randn(1, 11, 32), None, mask)
    recipe = nft.EditRecipe.pilot(
        "joint", prompts=1, candidates=3, times=2,
        stage_weighting="phase_credit", anomaly_guard=True,
    )
    trainer = nft.EditNFT(pipe, recipe, base_sha256=base, reward_protocol="cuda-joint-v1",
                          velocity_limits=[5.0] * 40)
    r1 = trainer.step([(cond, canvas)], _joint_scores_factory(severe_first=True), seed=91, audit_gradients=True)
    assert r1["accepted"] and r1["backward_calls"] == 6 and r1["delta_l2"] > 0
    assert r1["anomaly_guard"]["truncated_candidates"] == 1
    assert r1["gradients"]["cancellation"]["local_slots"]["active_terms"] == 2
    assert before != lora_parameters_digest(pipe.transformer)

    ckpt_dir = tmp_path / "cuda-joint-step1"
    trainer.save_checkpoint(ckpt_dir, cfg=rl_cfg, policy_version=r1["policy_version"])
    r2_cont = trainer.step([(cond, canvas)], _joint_scores_factory(severe_first=True), seed=91)

    pipe2 = _make_pipe()
    trainer2 = nft.EditNFT(pipe2, recipe, base_sha256=base, reward_protocol="cuda-joint-v1",
                           velocity_limits=[5.0] * 40)
    trainer2.load_checkpoint(ckpt_dir, cfg=rl_cfg)
    r2_res = trainer2.step([(cond, canvas)], _joint_scores_factory(severe_first=True), seed=91)
    assert r2_res["loss"] == pytest.approx(r2_cont["loss"], rel=1e-6, abs=1e-6)
    assert lora_parameters_digest(pipe.transformer) == lora_parameters_digest(pipe2.transformer)
