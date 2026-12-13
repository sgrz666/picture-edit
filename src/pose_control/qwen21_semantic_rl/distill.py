"""Frozen-Teacher velocity matching on offline and fresh Student trajectory states."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random

import torch
from safetensors.torch import load as load_safetensors

from src.pose_control.qwen21_full.frozen_bfs_lora import _file_sha256, _is_lora_parameter, _tensor_digest
from src.pose_control.qwen21_full.native_rl.runner import FrozenReference

from .checkpoint import LORA_FILENAME, _check_tensors, _lora_inventory, load_checkpoint, save_checkpoint
from .conditioning import Condition, encode_condition, predict_velocity
from .config import DistillConfigSpec, SemanticRLConfig, assert_no_secrets, claim_directory, sha256_bytes
from .correction_data import _commit_path, load_correction_data
from .lora import lora_parameters_digest, select_trainable_and_frozen, verify_freeze_integrity
from .runtime import load_pipeline
from .sampler import _tensor_sha256, prepare_schedule, sample_candidate
from .sft import SFTExample, prepare_sft_example
from .spatial_rl import _frozen_digest, _policy_version, _write_json


@dataclass(frozen=True)
class DistillExample:
    student: SFTExample
    teacher: Condition


@dataclass(frozen=True)
class DistillPoint:
    state: torch.Tensor
    timestep: float
    sigma: float
    record: dict


def _require_enabled(cfg: SemanticRLConfig, mechanism_smoke: bool) -> None:
    if cfg.distill.mode not in ("offline", "on_policy"):
        raise ValueError("Unsupported velocity distillation mode")
    if cfg.distill.teacher_update_mode != "frozen":
        raise ValueError("Velocity distillation currently requires a frozen Teacher")
    if not mechanism_smoke and not cfg.enable_velocity_distillation:
        raise ValueError("Distillation requires enable_velocity_distillation")
    if not mechanism_smoke and cfg.distill.mode == "on_policy" and not cfg.enable_on_policy_distillation:
        raise ValueError("On-policy distillation additionally requires enable_on_policy_distillation")


def _lock_evidence(path: Path, dataset_sha: str, teacher_sha: str, rows: list[dict], *, mechanism_smoke: bool) -> dict:
    evidence = json.loads(path.read_bytes())
    assert_no_secrets(evidence, context="velocity distillation Teacher evidence")
    if not isinstance(evidence, dict) or type(evidence.get("stable")) is not bool or evidence.get("mock") is True:
        raise ValueError("Distillation requires real Teacher evidence with an explicit stable result")
    if not mechanism_smoke and evidence["stable"] is not True:
        raise ValueError("Distillation requires stable paired Teacher evidence")
    policy = evidence.get("teacher_policy_version")
    if (not isinstance(policy, str) or not policy or evidence.get("teacher_checkpoint_sha256") != teacher_sha
            or any(row["teacher_checkpoint_sha256"] != teacher_sha or row["teacher_policy_version"] != policy for row in rows)):
        raise ValueError("Distillation Teacher evidence, weights and dataset policies differ")
    bound_dataset = evidence.get("dataset_sha256")
    if bound_dataset is None:
        report_path = path.with_name("run.json")
        if report_path.is_file():
            report = json.loads(report_path.read_bytes())
            if report.get("teacher_evidence") == evidence:
                bound_dataset = report.get("approved_dataset", {}).get("sha256")
    if bound_dataset != dataset_sha:
        raise ValueError("Distillation evidence must match the exact committed dataset SHA256")
    return evidence


def load_frozen_teacher(transformer, teacher_weights: Path, *, teacher_sha: str, adapter_name: str) -> FrozenReference:
    """Load a canonical Diffusers adapter into the frozen CPU reference."""
    raw = teacher_weights.read_bytes()
    if sha256_bytes(raw) != teacher_sha:
        raise ValueError("Distillation Teacher weights SHA256 differs")
    exported = load_safetensors(raw)
    live, wires = _lora_inventory(transformer, adapter_name)
    _check_tensors(exported, {wires[name]: parameter for name, parameter in live.items()}, kind="Teacher LoRA")
    if not all(torch.isfinite(value).all() for value in exported.values()):
        raise ValueError("Distillation Teacher contains non-finite LoRA weights")
    reference = FrozenReference(live.values(), storage_device="cpu")
    with torch.no_grad():
        for name, dest in zip(live, reference.weights, strict=True):
            dest.copy_(exported[wires[name]])
    reference.versions = tuple(value._version for value in reference.weights)
    return reference


@torch.no_grad()
def prepare_distill_example(pipe, row: dict, *, base_sha256: str) -> DistillExample:
    student = prepare_sft_example(pipe, row, base_sha256=base_sha256, mode="feedback_free")
    roles = ("source", "pose", "failed")
    teacher = encode_condition(
        pipe, f"{row['original_prompt']}\n\n{row['correction_prompt']}",
        {role: row[role]["path"] for role in roles}, target_hw=student.condition.target_hw, base_sha256=base_sha256,
    )
    if tuple((role, sha) for role, _, sha, _ in teacher.references) != tuple((role, row[role]["sha256"]) for role in roles):
        raise ValueError("Distillation Teacher reference SHA256 or order differs")
    if (teacher.reference_latents.device != student.target_latent.device
            or teacher.reference_latents.dtype != student.target_latent.dtype):
        raise ValueError("Teacher and Student must use the same target dtype and device")
    return DistillExample(student, teacher)


@contextmanager
def _eval(module):
    modes = [(layer, layer.training) for layer in module.modules()]
    module.eval()
    try:
        yield
    finally:
        for layer, training in modes:
            layer.training = training


def _interior_index(schedule: dict, steps: int, generator: torch.Generator) -> int:
    sigmas, times = schedule["sigmas"], schedule["timesteps"]
    if len(sigmas) != steps + 1 or len(times) != steps or not all(math.isfinite(x) for x in (*sigmas, *times)):
        raise ValueError("Distillation requires a complete finite scheduler trace")
    interior = [index for index in range(1, steps) if 0 < sigmas[index] < 1]
    if not interior:
        raise ValueError("Distillation requires an interior denoising state")
    index = torch.randint(0, len(interior), (), device=generator.device, generator=generator).item()
    return interior[index]


@torch.no_grad()
def prepare_distill_point(pipe, example: DistillExample, *, mode: str, generator: torch.Generator,
                          rollout_steps: int, step: int) -> DistillPoint:
    """Select one scheduler-indexed state under the requested Student state distribution."""
    if type(rollout_steps) is not int or rollout_steps < 2:
        raise ValueError("Distillation requires at least two denoising steps")
    clean = example.student.target_latent
    condition = example.student.condition
    policy = _policy_version(pipe.transformer, condition.base_sha256, step)
    record = {"mode": mode, "condition_sha256": condition.condition_sha256, "policy_version": policy, "step": step}
    if mode == "on_policy":
        seed = int(torch.randint(0, 2**63 - 1, (), device=generator.device, generator=generator))
        with _eval(pipe.transformer):
            rollout = sample_candidate(pipe, condition, seed=seed, steps=rollout_steps,
                                       policy_version=policy, save_all_step_latents=True)
        if (rollout.policy_version != policy or rollout.seed != seed or rollout.condition_sha256 != condition.condition_sha256
                or rollout.replay or len(rollout.step_latents) != rollout_steps + 1):
            raise ValueError("Distillation rollout lacks a complete current Student ODE provenance")
        schedule = rollout.schedule
        index = _interior_index(schedule, rollout_steps, generator)
        state = rollout.step_latents[index]
        if state.shape != clean.shape or state.dtype != clean.dtype:
            raise ValueError("Distillation Student rollout state shape or dtype differs")
        state = state.to(clean.device)
        record.update(rollout_seed=seed, initial_noise_sha256=rollout.initial_noise_sha256)
    elif mode == "offline":
        scheduler, mu = prepare_schedule(pipe, clean.size(1), rollout_steps, clean.device)
        schedule = {"scheduler": type(scheduler).__name__, "scheduler_config": dict(scheduler.config), "mu": mu,
                    "sigmas": scheduler.sigmas.detach().cpu().tolist(),
                    "timesteps": scheduler.timesteps.detach().cpu().tolist(), "sde_steps": []}
        index = _interior_index(schedule, rollout_steps, generator)
        sigma = schedule["sigmas"][index]
        noise = torch.randn(clean.shape, device=clean.device, dtype=torch.float32, generator=generator)
        state = ((1 - sigma) * clean.float() + sigma * noise).to(clean.dtype)
        record["y1_noise_sha256"] = _tensor_sha256(noise)
    else:
        raise ValueError("Unsupported distillation state distribution")
    if not torch.isfinite(state).all():
        raise ValueError("Distillation state contains non-finite values")
    record.update(step_index=index, state_sha256=_tensor_sha256(state), schedule=schedule)
    return DistillPoint(state.detach(), schedule["timesteps"][index], schedule["sigmas"][index], record)


def distill_training_loss(transformer, example: DistillExample, point: DistillPoint, *,
                          cfg: DistillConfigSpec, reference: FrozenReference) -> torch.Tensor:
    """Compare detached Teacher and live Student velocities on an identical state and timestep."""
    condition = example.student.condition
    if (point.record["mode"] != cfg.mode or point.record["condition_sha256"] != condition.condition_sha256
            or point.record["state_sha256"] != _tensor_sha256(point.state)):
        raise ValueError("Distillation state does not match the locked Student condition or provenance")
    if cfg.mode == "on_policy" and point.record["policy_version"] != _policy_version(
        transformer, condition.base_sha256, point.record["step"],
    ):
        raise ValueError("Distillation rollout was generated by a stale Student policy")
    if {id(p) for p in reference.parameters} != {id(p) for name, p in transformer.named_parameters()
                                                 if _is_lora_parameter(name)}:
        raise ValueError("Frozen Teacher reference does not belong to the Student transformer")
    if type(cfg.error_alpha) not in (float, int) or not math.isfinite(cfg.error_alpha) or cfg.error_alpha < 0:
        raise ValueError("Distillation error weight must be finite and nonnegative")
    if not 0 < point.sigma < 1 or not math.isfinite(point.timestep):
        raise ValueError("Distillation requires a verified interior timestep")

    state = point.state.detach()
    with torch.no_grad(), _eval(transformer), reference.use():
        target = predict_velocity(transformer, example.teacher, state, point.timestep).detach()
    prediction = predict_velocity(transformer, condition, state, point.timestep)
    token_error = (prediction.float() - target.float()).square().mean(dim=(0, 2))
    weights = 1 + cfg.error_alpha * example.student.error_mask
    return (weights * token_error).sum() / weights.sum()


def run_distill(
    cfg: SemanticRLConfig, *, dataset: Path, evidence: Path, teacher_weights: Path, teacher_sha: str,
    output: Path, device: str, steps: int, mechanism_smoke: bool = False,
) -> dict:
    """Train the Student on a locked correction dataset with a frozen Teacher adapter."""
    cfg.require_single_prompt()
    _require_enabled(cfg, mechanism_smoke)
    if not cfg.train_lora or type(steps) is not int or steps < 1 or type(cfg.rl.steps) is not int or cfg.rl.steps < 2:
        raise ValueError("Distillation requires LoRA, a positive update count and at least two denoising steps")
    lr, max_grad, alpha = cfg.distill.lr, cfg.distill.max_grad, cfg.distill.error_alpha
    if (any(type(x) not in (float, int) or not math.isfinite(x) for x in (lr, max_grad, alpha))
            or lr <= 0 or max_grad <= 0 or alpha < 0):
        raise ValueError("Distillation requires finite learning rate, gradient bound and error weight")
    if type(cfg.seed) is not int or not 0 <= cfg.seed < 2**64:
        raise ValueError("Distillation requires an unsigned 64-bit seed")
    if not cfg.lora.init_from or not cfg.lora.init_sha256:
        raise ValueError("Distillation requires the SHA-pinned Student initialization")
    student_path = Path(cfg.lora.init_from).resolve(strict=True)
    student_sha = _file_sha256(student_path)
    if student_sha != cfg.lora.init_sha256:
        raise ValueError("Distillation Student initialization SHA256 differs")
    parent = {"path": str(student_path), "sha256": student_sha}
    teacher_weights = teacher_weights.resolve(strict=True)
    if _file_sha256(teacher_weights) != teacher_sha:
        raise ValueError("Distillation Teacher weights SHA256 differs")

    dataset = dataset.resolve(strict=True)
    evidence = evidence.resolve(strict=True)
    marker_path = _commit_path(dataset)
    dataset_sha, evidence_sha = _file_sha256(dataset), _file_sha256(evidence)
    marker_sha = _file_sha256(marker_path) if marker_path.is_file() else None
    report_path = evidence.with_name("run.json")
    binding_sha = _file_sha256(report_path) if report_path.is_file() else None
    rows = load_correction_data(dataset)
    evidence_value = _lock_evidence(evidence, dataset_sha, teacher_sha, rows, mechanism_smoke=mechanism_smoke)
    if (_file_sha256(dataset) != dataset_sha or _file_sha256(marker_path) != marker_sha
            or _file_sha256(evidence) != evidence_sha or (binding_sha is not None and _file_sha256(report_path) != binding_sha)):
        raise ValueError("Distillation corpus or evidence changed during validation")
    dataset_record = {"path": str(dataset), "sha256": dataset_sha, "rows": len(rows),
                      "commit_path": str(marker_path), "commit_file_sha256": marker_sha}
    teacher_record = {"path": str(teacher_weights), "sha256": teacher_sha,
                      "policy_version": evidence_value["teacher_policy_version"], "update_mode": "frozen"}
    evidence_record = {"path": str(evidence), "sha256": evidence_sha, "stable": evidence_value["stable"],
                       "binding_report_sha256": binding_sha if evidence_value.get("dataset_sha256") is None else None}

    claim_directory(output)
    _write_json(output / "config.json", cfg.to_dict())
    cuda = torch.device(device).type == "cuda"
    if cuda:
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    pipe, base_sha, initial_policy, initialization = load_pipeline(cfg, device, train_lora=True)
    transformer = pipe.transformer
    active, frozen = select_trainable_and_frozen(transformer)
    if cfg.rl.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()
    transformer.train()
    optimizer = torch.optim.AdamW(active, lr=lr, weight_decay=0.0)
    reference = load_frozen_teacher(transformer, teacher_weights, teacher_sha=teacher_sha, adapter_name=cfg.lora.adapter_name)
    live, _ = _lora_inventory(transformer, cfg.lora.adapter_name)
    teacher_digest = _tensor_digest(zip(live, reference.weights, strict=True))
    initial_digest = lora_parameters_digest(transformer)
    print("Verifying frozen Qwen tensors before velocity distillation", flush=True)
    frozen_digest = _frozen_digest(pipe)

    torch.manual_seed(cfg.seed)
    order = list(range(len(rows)))
    random.Random(cfg.seed).shuffle(order)
    prepared, history = {}, []
    for update in range(1, steps + 1):
        index = order[(update - 1) % len(order)]
        if index not in prepared:
            prepared[index] = prepare_distill_example(pipe, rows[index], base_sha256=base_sha)
        example = prepared[index]
        latent_device = example.student.target_latent.device
        generator = torch.cuda.default_generators[latent_device.index] if cuda else torch.default_generator
        point = prepare_distill_point(pipe, example, mode=cfg.distill.mode, generator=generator,
                                      rollout_steps=cfg.rl.steps, step=update - 1)
        optimizer.zero_grad(set_to_none=True)
        loss = distill_training_loss(transformer, example, point, cfg=cfg.distill, reference=reference)
        if not torch.isfinite(loss):
            raise RuntimeError("Velocity distillation produced a non-finite loss")
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(active, max_grad, error_if_nonfinite=True))
        if norm <= 0:
            raise RuntimeError("Velocity distillation produced no LoRA gradient")
        optimizer.step()
        record = {"step": update, "case_id": example.student.case_id, "arm": example.student.arm,
                  "loss": float(loss.detach()), "gradient_norm": norm, "timestep": point.timestep, "sigma": point.sigma,
                  "teacher_condition_sha256": example.teacher.condition_sha256,
                  "student_condition_sha256": example.student.condition.condition_sha256,
                  "mask_sha256": example.student.mask_sha256, "state": point.record}
        _write_json(output / f"update-{update:06d}.json", record)
        history.append(record)
        print(f"Velocity distillation step {update}/{steps}: loss {record['loss']:.6g}, gradient {norm:.6g}", flush=True)

    optimizer.zero_grad(set_to_none=True)
    verify_freeze_integrity(transformer, expected_lora_count=len(active))
    final_digest = lora_parameters_digest(transformer)
    if initial_digest == final_digest or not all(torch.isfinite(value).all() for value in active):
        raise RuntimeError("Velocity distillation failed to produce a finite, changed Student LoRA")
    policy = _policy_version(transformer, base_sha, steps)
    checkpoint = output / f"checkpoint-{steps:06d}"
    marker = save_checkpoint(checkpoint, transformer, optimizer, cfg=cfg, step=steps, base_sha256=base_sha,
                             policy_version=policy, reference=reference,
                             extra={"dataset": dataset_record, "parent": parent, "teacher": teacher_record,
                                    "teacher_evidence": evidence_record, "example_order": order,
                                    "mechanism_smoke": mechanism_smoke, "mode": cfg.distill.mode})
    transformer.eval()
    restored = load_checkpoint(checkpoint, transformer, None, cfg=cfg, base_sha256=base_sha, reference=reference)
    ref_unchanged = teacher_digest == restored["reference_digest"] == _tensor_digest(zip(live, reference.weights, strict=True))
    if restored["commit_sha256"] != marker["commit_sha256"] or lora_parameters_digest(transformer) != final_digest or not ref_unchanged:
        raise RuntimeError("Distillation reload did not reproduce the Student LoRA and frozen Teacher")
    if _frozen_digest(pipe) != frozen_digest or any(value.grad is not None for value in frozen):
        raise RuntimeError("A frozen Qwen base parameter changed during velocity distillation")

    example = prepared[order[0]]
    report = {
        "schema": "semantic_velocity_distillation_v1", "run_signature": cfg.signature(), "base_manifest_sha256": base_sha,
        "dataset": dataset_record, "parent": parent, "teacher": teacher_record, "teacher_evidence": evidence_record,
        "mode": cfg.distill.mode, "error_alpha": alpha, "mechanism_smoke": mechanism_smoke,
        "initial_student_policy_version": initial_policy, "student_initialization": initialization,
        "student_condition": example.student.condition.record(), "teacher_condition": example.teacher.record(),
        "optimizer_updates": history, "policy_version": policy, "initial_lora_digest": initial_digest,
        "final_lora_digest": final_digest, "frozen_sha256": frozen_digest, "frozen_unchanged": True,
        "teacher_lora_digest": teacher_digest, "teacher_unchanged": ref_unchanged,
        "checkpoint": {"path": checkpoint.name, "commit_sha256": marker["commit_sha256"], "reloaded": True,
                       "weights_sha256": marker["files"][LORA_FILENAME]},
        "peak_allocated_cuda_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
        "peak_reserved_cuda_bytes": torch.cuda.max_memory_reserved(device) if cuda else None,
    }
    _write_json(output / "run.json", report)
    return report
