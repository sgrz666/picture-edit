"""Joint policy gradients use a common Student state and one KL contribution."""

import math
from hashlib import sha256
from types import SimpleNamespace

import pytest
import torch

from src.pose_control.qwen21_semantic_rl.config import JointConfigSpec, SemanticRLConfig


def _objectives(parameter, gradients):
    from src.pose_control.qwen21_semantic_rl.joint import _ObjectiveGradient, _accumulate_gradients

    results = {}
    for name, gradient in gradients.items():
        objective = _ObjectiveGradient([None])
        loss = parameter @ parameter.new_tensor(gradient)
        _accumulate_gradients(loss, [parameter], objective)
        results[name] = objective
    return results


def test_summed_update_applies_each_real_objective_gradient_and_one_kl():
    from src.pose_control.qwen21_semantic_rl.joint import _apply_joint_gradients

    parameter = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0]))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    measured = _objectives(parameter, {"rl": [2, 0, 0], "sft": [-3, 4, 0], "distill": [0, 2, 2], "kl": [0, 0, 1]})
    cfg = JointConfigSpec(schedule="summed", lambda_rl=2.0, lambda_sft=0.5, lambda_distill=0.25,
                          beta_kl=0.1, max_aux_grad_ratio=None)

    trace = _apply_joint_gradients(optimizer, [parameter], measured, cfg=cfg, phase="summed", max_grad=100.0)

    torch.testing.assert_close(parameter, torch.tensor([0.75, 1.75, 2.94]))
    assert trace["gradient_norm"] == pytest.approx(math.sqrt(2.5**2 + 2.5**2 + 0.6**2))
    assert trace["terms"]["kl"]["effective_weight"] == 0.1
    assert trace["terms"]["distill"]["gradient_norm"] == pytest.approx(math.sqrt(8))
    assert trace["pairwise_cosines"]["rl_sft"] == pytest.approx(-0.6)


def test_alternating_update_logs_all_measured_terms_but_applies_only_phase_and_kl():
    from src.pose_control.qwen21_semantic_rl.joint import _apply_joint_gradients

    parameter = torch.nn.Parameter(torch.tensor([2.0, 2.0]))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    measured = _objectives(parameter, {"rl": [9, 0], "sft": [-2, 1], "distill": [6, 1], "kl": [1, 1]})
    cfg = JointConfigSpec(lambda_sft=0.25, beta_kl=0.5)
    trace = _apply_joint_gradients(optimizer, [parameter], measured, cfg=cfg, phase="sft", max_grad=100.0)

    torch.testing.assert_close(parameter, torch.tensor([2.0, 1.925]))
    assert trace["terms"]["rl"]["computed"] and not trace["terms"]["rl"]["active"]
    assert trace["terms"]["distill"]["effective_weight"] == 0
    assert trace["terms"]["sft"]["active"] and trace["terms"]["kl"]["active"]
    assert trace["pairwise_cosines"]["rl_sft"] == pytest.approx(-2 / math.sqrt(5))


def test_auxiliary_cap_and_cosine_handle_low_norm_rl_without_suppressing_sft():
    from src.pose_control.qwen21_semantic_rl.joint import _apply_joint_gradients

    parameter = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    measured = _objectives(parameter, {"rl": [1e-15, 0], "sft": [0, 2]})
    cfg = JointConfigSpec(schedule="summed", lambda_sft=1.0, max_aux_grad_ratio=0.5)
    trace = _apply_joint_gradients(optimizer, [parameter], measured, cfg=cfg, phase="summed", max_grad=100.0)

    assert parameter[1].item() == pytest.approx(-0.2)
    assert trace["pairwise_cosines"]["rl_sft"] is None
    assert trace["auxiliary_to_rl_ratio"] is None
    assert trace["auxiliary_scale"] == 1


def test_summed_auxiliary_cap_scales_combined_weighted_auxiliary_gradient():
    from src.pose_control.qwen21_semantic_rl.joint import _apply_joint_gradients

    parameter = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    measured = _objectives(parameter, {"rl": [1, 0], "sft": [0, 4], "distill": [0, -2]})
    cfg = JointConfigSpec(schedule="summed", lambda_sft=1.0, lambda_distill=1.0, max_aux_grad_ratio=0.5)
    trace = _apply_joint_gradients(optimizer, [parameter], measured, cfg=cfg, phase="summed", max_grad=100.0)

    torch.testing.assert_close(parameter, torch.tensor([-0.1, -0.05]))
    assert trace["auxiliary_to_rl_ratio"] == 2
    assert trace["auxiliary_scale"] == 0.25
    assert trace["terms"]["sft"]["effective_weight"] == trace["terms"]["distill"]["effective_weight"] == 0.25


def test_spatial_transition_iterator_preserves_standalone_policy_formula(monkeypatch):
    from src.pose_control.qwen21_semantic_rl import spatial_rl

    parameter = torch.nn.Parameter(torch.tensor([0.2, -0.1]))
    row = SimpleNamespace(old_log_prob_tokens=parameter.detach().reshape(1, 2).clone())
    rollout = SimpleNamespace(replay=[row], seed=7, noise_level=0.7)
    batch = spatial_rl.SpatialBatch(
        SimpleNamespace(prompt_embeds=torch.zeros(1)), [rollout], torch.tensor([[[1, 0]]]),
        torch.tensor([[1.0]]), torch.tensor([-1.0]), references=[[torch.zeros(1, 2, 1)]],
    )
    monkeypatch.setattr(spatial_rl, "replay_transition", lambda *a, **k: (parameter.view(1, 2), parameter.view(1, 2, 1), 0.25))
    cfg = SemanticRLConfig()
    cfg.rl.beta_kl = 0.2
    opts = {"cfg": cfg, "rollout_policy": "current", "update_index": 0, "first_epoch": True}
    terms = list(spatial_rl.iter_spatial_transition_losses(None, [batch], **opts))
    assert len(terms) == 1 and terms[0].first_replay_deviation == 0
    assert terms[0].region.item() == -1
    assert terms[0].global_loss.item() == 1
    assert terms[0].kl.item() == pytest.approx(0.05)

    from src.pose_control.qwen21_semantic_rl.single_sample import _region_gradient_norms

    norms = _region_gradient_norms(None, batch, cfg, [parameter], ["hand"], "current")
    assert norms["hand"] > 0
    assert parameter.grad is None and cfg.rl.beta_kl == 0.2

    optimizer = torch.optim.SGD([parameter], lr=0.1)
    trace = spatial_rl.update_spatial_policy(None, optimizer, [batch], active=[parameter], **opts)
    assert trace["total"] == pytest.approx(-1 + cfg.rl.lambda_global + 0.2 * 0.05)
    assert trace["differentiable_first_replay_deviation"] == 0
    assert trace["gradient_norm"] > 0


def test_joint_policy_replay_separates_ppo_and_fixed_reference_gradients(monkeypatch):
    from src.pose_control.qwen21_full.native_rl.runner import FrozenReference
    from src.pose_control.qwen21_semantic_rl import joint, spatial_rl

    parameter = torch.nn.Parameter(torch.tensor(1.0))
    reference = FrozenReference([parameter], storage_device="cpu")
    with torch.no_grad():
        parameter.fill_(2)
    row = SimpleNamespace(old_log_prob_tokens=torch.full((1, 1), 4.0))
    rollout = SimpleNamespace(replay=[row], seed=1, noise_level=0.7)
    batch = spatial_rl.SpatialBatch(
        SimpleNamespace(prompt_embeds=torch.zeros(1)), [rollout], torch.ones(1, 1, 1), torch.ones(1, 1), torch.zeros(1),
    )

    def replay(*args, **kwargs):
        position = parameter.square()
        return position.reshape(1, 1), position.reshape(1, 1, 1), 0.5

    monkeypatch.setattr(spatial_rl, "replay_transition", replay)
    cfg = SemanticRLConfig()
    cfg.rl.beta_kl = 77.0
    objectives = {name: joint._ObjectiveGradient([None]) for name in ("rl", "kl")}
    report = joint._measure_policy(None, [parameter], [batch], objectives, cfg=cfg, reference=reference,
                                   policy="current", update_index=0)

    assert report["first_replay_parity"] == report["differentiable_first_replay_deviation"] == 0
    assert objectives["rl"].loss == -1 and objectives["rl"].gradients[0].item() == -4
    assert objectives["kl"].loss == 9 and objectives["kl"].gradients[0].item() == 24
    assert parameter.item() == 2 and parameter.grad is None and reference.weights[0].item() == 1


def test_sft_only_joint_run_skips_rollouts_and_reloads_real_checkpoint(tmp_path, monkeypatch):
    from src.pose_control.qwen21_semantic_rl import joint
    from src.pose_control.qwen21_semantic_rl.correction_data import write_correction_data
    from tests.test_semantic_rl_checkpoint import _TinyPolicy
    from tests.test_semantic_rl_correction_data import _row

    model = _TinyPolicy()
    cfg = SemanticRLConfig()
    cfg.joint.lambda_rl = cfg.joint.lambda_distill = cfg.joint.beta_kl = 0.0
    cfg.rl.gradient_checkpointing = False
    parent = tmp_path / "parent.safetensors"
    parent.write_bytes(b"Tiny pinned initializer")
    cfg.lora.init_from, cfg.lora.init_sha256 = str(parent), sha256(parent.read_bytes()).hexdigest()
    dataset = tmp_path / "corrections.jsonl"
    write_correction_data(dataset, [_row(tmp_path)])
    pipe = SimpleNamespace(transformer=model, vae=torch.nn.Linear(1, 1).requires_grad_(False),
                           text_encoder=torch.nn.Linear(1, 1).requires_grad_(False))
    monkeypatch.setattr(joint, "load_pipeline", lambda *_a, **_kw: (pipe, cfg.base_manifest_sha256, "parent", {}))
    monkeypatch.setattr(joint, "_selected_groups", lambda *_a: pytest.fail("RL is disabled"))
    monkeypatch.setattr(joint, "JudgeClient", lambda *_a, **_kw: pytest.fail("Judge is disabled"))
    monkeypatch.setattr(joint, "prepare_sft_example", lambda *_a, **_kw: SimpleNamespace(
        condition=SimpleNamespace(condition_sha256="student"), target_latent=torch.zeros(1, 2, 1), mask_sha256="mask",
    ))
    monkeypatch.setattr(joint, "sft_training_loss", lambda transformer, *_a, **_kw: transformer(torch.ones(1, 3)).square().mean())

    output = tmp_path / "joint"
    report = joint.run_joint(
        cfg, manifests=[], group_ids=[], dataset=dataset, evidence=None, teacher_weights=None, teacher_sha=None,
        output=output, device="cpu", sdpose_python=None, updates=1,
    )
    step = report["optimizer_updates"][0]
    assert step["phase"] == "sft" and step["terms"]["sft"]["active"]
    assert not step["terms"]["rl"]["computed"] and step["first_replay_parity"] is None
    assert report["frozen_unchanged"] and report["checkpoint"]["reloaded"]
    assert (output / report["checkpoint"]["path"] / ".commit.json").is_file()
