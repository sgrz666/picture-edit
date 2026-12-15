"""Feedback-aligned KD. The V1 offline and historical on-policy baselines live in distill.py."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path

import torch
from PIL import Image

from src.pose_control.qwen21_full.native_rl.runner import FrozenReference

from .checkpoint import LORA_FILENAME, _lora_inventory, _read_commit
from .conditioning import Condition, predict_velocity
from .config import load_config, sha256_bytes, sha256_json
from .correction_buffer import Entry
from .distill import _eval, load_frozen_teacher
from .residual_distill import regional_losses, residual_target, transition_loss
from .sampler import _tensor_sha256
from .spatial_rl import _policy_version
from .timestep_policy import TimestepPolicy
from .trajectory_feedback import Feedback


METHODS = ("feedback_aligned", "transition", "residual")


@dataclass(frozen=True)
class DistillV2:
    method: str = "feedback_aligned"
    gamma: float = .5
    timing: TimestepPolicy = field(default_factory=TimestepPolicy)
    sampler: str = "ode"
    candidates: int = 2
    batch_size: int = 4
    ratios: tuple[float, float, float] = (.5, .3, .2)
    keep_weight: float = 1.
    repair_weight: float = 1.
    regional: bool = True
    resamples: int = 2
    max_skips: int = 3

    def __post_init__(self):
        if self.method not in METHODS or self.sampler not in ("ode", "sde"):
            raise ValueError("Unknown V2 method or sampler")
        if not self.regional and self.method == "residual":
            raise ValueError("Residual KD requires regional supervision")
        if (min(self.candidates, self.batch_size) < 1 or min(self.resamples, self.max_skips) < 0
                or not 0 < self.gamma < math.inf or not 0 < self.repair_weight < math.inf
                or not 0 < self.keep_weight < math.inf):
            raise ValueError("Expected positive V2 budgets and finite residual weights")


@dataclass(frozen=True)
class Teachers:
    corrector: FrozenReference
    reference: FrozenReference
    sha256: str
    version: str
    training_conditions: frozenset[str] = frozenset()

    @classmethod
    def load(cls, transformer, cfg, directory: Path, teacher_sha: str):
        receipt = json.loads((directory / "corrector.json").read_bytes())
        root = directory / "hand-corrector"
        teacher_cfg = load_config(root / "config.json")
        checkpoint = root / receipt["checkpoint"]["path"]
        marker, _ = _read_commit(checkpoint, teacher_cfg, cfg.base_manifest_sha256)
        corpus = (directory / "hand-pairs.jsonl").read_bytes()
        if (receipt["schema"] != "hand_corrector_v2" or marker["files"][LORA_FILENAME] != teacher_sha
                or marker["commit_sha256"] != receipt["checkpoint"]["commit_sha256"]
                or marker["extra"]["mode"] != "feedback_conditioned"
                or marker["extra"]["dataset"]["sha256"] != sha256_bytes(corpus)
                or marker["policy_version"] != receipt["policy_version"]
                or teacher_cfg.lora.alpha != cfg.lora.alpha or teacher_cfg.lora.rank != cfg.lora.rank):
            raise ValueError("Incorrect Hand Corrector checkpoint, corpus or adapter scale")
        conditions = frozenset(sha256_json([row["source"]["sha256"], row["pose"]["sha256"]])
                               for row in map(json.loads, corpus.splitlines()))
        corrector = load_frozen_teacher(transformer, checkpoint / LORA_FILENAME, teacher_sha=teacher_sha,
                                        adapter_name=cfg.lora.adapter_name)
        live, _ = _lora_inventory(transformer, cfg.lora.adapter_name)
        return cls(corrector, FrozenReference(live.values(), storage_device="cpu"), teacher_sha,
                   marker["policy_version"], conditions)

    def verify(self, transformer):
        live = {id(p) for p in transformer.parameters() if p.requires_grad}
        for adapter in (self.corrector, self.reference):
            if (live != {id(p) for p in adapter.parameters}
                    or tuple(p._version for p in adapter.weights) != adapter.versions
                    or any(p.requires_grad or p.grad is not None for p in adapter.weights)):
                raise ValueError("Frozen LoRA changed or belongs to another transformer")


@dataclass(frozen=True)
class TeacherQuery:
    feedback: Feedback
    positive: Condition | None
    neutral: Condition | None

    @classmethod
    def encode(cls, pipe, feedback, *, residual):
        if feedback.region is None:
            return cls(feedback, None, None)
        positive = feedback.teacher_condition(pipe)
        neutral = feedback.teacher_condition(pipe, neutral=True) if residual else None
        if neutral and (neutral.references != positive.references
                        or not torch.equal(neutral.reference_latents, positive.reference_latents)):
            raise ValueError("Neutral and feedback Teacher must share all image conditions")
        return cls(feedback, positive, neutral)

    @torch.no_grad()
    def target(self, transformer, teachers: Teachers, state, timestep, gamma, *, regional=True):
        f = self.feedback
        if teachers.sha256 != f.teacher_checkpoint_sha256:
            raise ValueError("Teacher differs from the feedback checkpoint")
        with _eval(transformer):
            if self.positive is not None:
                with teachers.corrector.use():
                    plus = predict_velocity(transformer, self.positive, state, timestep)
                    if not regional:
                        return plus.detach(), None
                    if self.neutral is not None:
                        neutral = predict_velocity(transformer, self.neutral, state, timestep)
            with teachers.reference.use():
                ref = predict_velocity(transformer, f.trajectory.student, state, timestep).detach()
            if self.positive is None:
                return ref, ref
            if self.neutral is None:
                return plus.detach(), ref
            error, _ = f.weights.normalized(state)
            return residual_target(ref, plus, neutral, error, gamma), ref


def save_heatmap(path, delta, token_hw):
    rms = delta.detach().float().square().mean((0, 2)).sqrt().reshape(token_hw)
    peak = rms.max()
    pixels = (255 * rms / peak.clamp_min(1e-12)).round().byte().cpu().numpy()
    with path.open("xb") as stream:
        Image.fromarray(pixels).save(stream, format="PNG")
    return {"path": str(path.resolve()), "max_rms": float(peak), "sha256": sha256_bytes(path.read_bytes())}


def aligned_loss(pipe, entry: Entry, teachers: Teachers, *, options: DistillV2, step: int, rng, error_alpha: float,
                 heatmap=None):
    """Select a state from the exact judged trajectory. Never draws a new rollout or reads historical Y0."""
    entry.check_training_pair()
    model, f = pipe.transformer, entry.feedback
    teachers.verify(model)
    r, student = f.trajectory.rollout, f.trajectory.student
    if entry.mode(_policy_version(model, student.base_sha256, step)) != "on_policy":
        raise ValueError("Cannot train on stale off-policy feedback")
    schedule = r.schedule
    if bool(schedule["sde_steps"]) != (options.sampler == "sde"):
        raise ValueError("Student sampler differs from the requested KD sampler")
    index = options.timing.sample(schedule, f.error_type, rng, stochastic_only=options.sampler == "sde")
    timestep = schedule["timesteps"][index]
    sigma, next_sigma = schedule["sigmas"][index:index + 2]
    state = r.step_latents[index].detach().to(student.reference_latents.device)
    if state.dtype != student.reference_latents.dtype or not torch.isfinite(state).all():
        raise ValueError("Invalid Student latent")
    query = TeacherQuery.encode(pipe, f, residual=options.method == "residual")
    if entry.result:
        trace = entry.result["sampler"]
        if trace["policy_version"] != teachers.version or trace["condition_sha256"] != query.positive.condition_sha256:
            raise ValueError("Teacher query differs from the approved correction")
    target, reference = query.target(model, teachers, state, timestep, options.gamma, regional=options.regional)
    prediction = predict_velocity(model, student, state, timestep)
    transition = dict(state=state, sigma=sigma, next_sigma=next_sigma,
                      noise_level=r.noise_level if index in schedule["sde_steps"] else None)
    keep = prediction.new_zeros(())
    if reference is not None:
        repair, keep = regional_losses(prediction, target, reference, f.weights,
                                       transition=transition if options.method == "transition" and f.region else None)
    elif options.method == "transition":
        repair = transition_loss(prediction=prediction, target=target, **transition)
    else:
        weights = 1 + error_alpha * f.weights.error_mask.to(state.device)
        repair = ((prediction.float() - target.float()).square().mean((0, 2)) * weights).sum() / weights.sum()
    loss = options.repair_weight * repair + options.keep_weight * keep
    record = {**f.record(), "feedback_binding": f.binding, "mode": "on_policy", "step": step, "seed": r.seed,
              "method": options.method if f.region else "preservation", "step_index": index,
              "repair_loss": float(repair.detach()), "keep_loss": float(keep.detach()),
              "scheduler_sha256": sha256_json(schedule), "initial_noise_sha256": r.initial_noise_sha256,
              "sigma": sigma, "next_sigma": next_sigma, "timestep": timestep, "window": options.timing.phase(sigma),
              "state_sha256": _tensor_sha256(state), "true_cfg_scale": 1., "loss": float(loss.detach()),
              "teacher_condition_sha256": query.positive.condition_sha256 if query.positive else None,
              "neutral_condition_sha256": query.neutral.condition_sha256 if query.neutral else None}
    if heatmap is not None:
        baseline = reference if options.method == "residual" and f.region else prediction.detach()
        record["velocity_residual"] = save_heatmap(heatmap, target.float() - baseline.float(), student.target_token_hw)
    return loss, record
