import json
from types import SimpleNamespace

import pytest
import torch

from src.pose_control.qwen21_full.native_rl.runner import FrozenReference
from src.pose_control.qwen21_semantic_rl.config import DistillConfigSpec, load_config, sha256_bytes
from src.pose_control.qwen21_semantic_rl.sampler import _tensor_sha256
from tests.test_semantic_rl_correction_data import _row
from tests.test_semantic_rl_rollout import TinyPipeline


class _Weight(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_A = torch.nn.Parameter(torch.tensor(1.0))


def _example():
    student = SimpleNamespace(condition=SimpleNamespace(condition_sha256="student", base_sha256="a" * 64),
                              target_latent=torch.ones(1, 2, 64), error_mask=torch.tensor([1.0, 0.0]))
    return SimpleNamespace(student=student, teacher=SimpleNamespace(condition_sha256="teacher"))


def test_distill_conditions_separate_student_from_teacher(tmp_path):
    from src.pose_control.qwen21_semantic_rl.distill import prepare_distill_example

    row = _row(tmp_path)
    example = prepare_distill_example(TinyPipeline(), row, base_sha256="a" * 64)
    assert example.student.condition.roles == ("source", "pose")
    assert example.student.condition.prompt == row["original_prompt"]
    assert example.teacher.roles == ("source", "pose", "failed")
    assert example.teacher.prompt == row["original_prompt"] + "\n\n" + row["correction_prompt"]
    assert example.student.condition.condition_sha256 != example.teacher.condition_sha256


def test_distill_teacher_is_stop_grad_at_exactly_the_student_state_and_time(monkeypatch):
    from src.pose_control.qwen21_semantic_rl import distill

    example = _example()
    model = _Weight()
    reference = FrozenReference(model.parameters(), storage_device="cpu")
    with torch.no_grad():
        model.lora_A.fill_(2)
    calls = []

    def predict(transformer, condition, state, timestep):
        calls.append((condition.condition_sha256, id(state), timestep, torch.is_grad_enabled(), transformer.training))
        return state * transformer.lora_A

    monkeypatch.setattr(distill, "predict_velocity", predict)
    state = torch.tensor([1.0, 3.0]).reshape(1, 2, 1).expand(1, 2, 64).contiguous()
    point = distill.DistillPoint(state, 400.0, 0.4, {"mode": "offline", "condition_sha256": "student",
                                                    "state_sha256": _tensor_sha256(state)})
    loss = distill.distill_training_loss(model, example, point, cfg=DistillConfigSpec(), reference=reference)
    loss.backward()

    assert calls[0] == ("teacher", calls[1][1], 400.0, False, False)
    assert calls[1] == ("student", calls[0][1], 400.0, True, True)
    assert loss.item() == pytest.approx(3.0)
    assert model.lora_A.item() == 2 and model.lora_A.grad.item() == pytest.approx(6.0)
    assert reference.weights[0].item() == 1 and reference.weights[0].grad is None


def test_offline_and_on_policy_points_use_actual_scheduler_and_rollout(monkeypatch):
    from src.pose_control.qwen21_semantic_rl import distill

    example = _example()
    model = _Weight()
    sigmas = [1.0, 0.75, 0.375, 0.0]
    times = [1000.0, 750.0, 375.0]
    scheduler = SimpleNamespace(sigmas=torch.tensor(sigmas), timesteps=torch.tensor(times), config={})
    monkeypatch.setattr(distill, "prepare_schedule", lambda *args: (scheduler, 0.5))
    pipe = SimpleNamespace(transformer=model)
    gen = torch.Generator().manual_seed(13)
    offline = distill.prepare_distill_point(pipe, example, mode="offline", generator=gen, rollout_steps=3, step=0)
    duplicate = torch.Generator().manual_seed(13)
    index = int(torch.randint(0, 2, (), generator=duplicate)) + 1
    noise = torch.randn(example.student.target_latent.shape, generator=duplicate)
    torch.testing.assert_close(offline.state, (1 - sigmas[index]) * example.student.target_latent + sigmas[index] * noise)
    assert offline.timestep == times[index]

    latents = tuple(torch.full_like(example.student.target_latent, value) for value in (0.0, 4.0, 8.0, 16.0))
    calls = []

    def rollout(pipe, condition, *, seed, steps, policy_version, save_all_step_latents):
        calls.append((condition, seed, steps, policy_version, save_all_step_latents, pipe.transformer.training))
        return SimpleNamespace(seed=seed, policy_version=policy_version, condition_sha256="student",
                               schedule={"sigmas": sigmas, "timesteps": times, "sde_steps": []},
                               initial_noise_sha256="b" * 64, step_latents=latents, replay=())

    monkeypatch.setattr(distill, "sample_candidate", rollout)
    point = distill.prepare_distill_point(pipe, example, mode="on_policy", generator=gen, rollout_steps=3, step=0)
    index = point.record["step_index"]
    assert index in (1, 2) and point.timestep == times[index] and point.sigma == sigmas[index]
    assert torch.equal(point.state, latents[index])
    assert point.record["policy_version"] == calls[0][3] == distill._policy_version(model, "a" * 64, 0)
    assert calls[0][4:] == (True, False) and model.training
    reference = FrozenReference(model.parameters(), storage_device="cpu")
    with torch.no_grad():
        model.lora_A.add_(1)
    with pytest.raises(ValueError, match="policy"):
        distill.distill_training_loss(model, example, point, cfg=DistillConfigSpec(mode="on_policy"), reference=reference)


def test_evidence_and_separate_enable_flags(tmp_path):
    from src.pose_control.qwen21_semantic_rl.distill import _lock_evidence, _require_enabled

    cfg = load_config()
    cfg.distill.mode = "on_policy"
    with pytest.raises(ValueError, match="enable_velocity_distillation"):
        _require_enabled(cfg, False)
    cfg.enable_velocity_distillation = True
    with pytest.raises(ValueError, match="enable_on_policy_distillation"):
        _require_enabled(cfg, False)
    _require_enabled(cfg, True)
    evidence = tmp_path / "teacher_evidence.json"
    doc = {"stable": False, "teacher_checkpoint_sha256": "a" * 64, "teacher_policy_version": "locked",
           "dataset_sha256": "d" * 64}
    evidence.write_text(json.dumps(doc), encoding="utf-8")
    rows = [{"teacher_checkpoint_sha256": "a" * 64, "teacher_policy_version": "locked"}]
    with pytest.raises(ValueError, match="stable"):
        _lock_evidence(evidence, "d" * 64, "a" * 64, rows, mechanism_smoke=False)
    assert _lock_evidence(evidence, "d" * 64, "a" * 64, rows, mechanism_smoke=True)["stable"] is False
    with pytest.raises(ValueError, match="dataset"):
        _lock_evidence(evidence, "e" * 64, "a" * 64, rows, mechanism_smoke=True)


def test_frozen_teacher_loading_preserves_live_student_and_checks_exact_sha(tmp_path):
    from safetensors.torch import save_file
    from src.pose_control.qwen21_semantic_rl.distill import load_frozen_teacher
    from tests.test_semantic_rl_checkpoint import _TinyPolicy

    transformer = _TinyPolicy()
    live = [p.detach().clone() for p in transformer.adapter_parameters()]
    path = tmp_path / "teacher.safetensors"
    save_file({f"transformer.projection.lora_{part}.weight": torch.full_like(p, 0.5)
               for part, p in zip("AB", live, strict=True)}, str(path))
    digest = sha256_bytes(path.read_bytes())
    teacher = load_frozen_teacher(transformer, path, teacher_sha=digest, adapter_name="semantic_rl")
    assert all(value.device.type == "cpu" and value.eq(0.5).all() for value in teacher.weights)
    assert all(torch.equal(p, expected) for p, expected in zip(transformer.adapter_parameters(), live, strict=True))
    with pytest.raises(ValueError, match="SHA256"):
        load_frozen_teacher(transformer, path, teacher_sha="0" * 64, adapter_name="semantic_rl")
