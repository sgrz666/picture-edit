"""Opt-in global, spatial, or joint DiffusionNFT for Qwen-Image-2.1 edit conditions.

Budget: Qwen-Image-2.1 §5.2. Objective and defaults: NVlabs/DiffusionNFT
cbb14f84, scripts/train_nft_sd3.py and config/{base,nft}.py. Neither the
proprietary RGB expert nor its reward models are assumed to be available.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
import json
import math
from numbers import Real
from pathlib import Path

import torch

from src.data.canvas_contract import CanvasSpec, native_pad
from src.pose_control.rl_schedule import DENOISING_STEPS

from .checkpoint import COMMIT_FILENAME, load_checkpoint as _load_ckpt, save_checkpoint as _save_ckpt
from .conditioning import Condition, predict_velocity
from .config import sha256_json
from .face_hand_credit import kind as region_kind
from .gradient_audit import GradientAudit
from .lora import lora_parameters_digest, verify_freeze_integrity
from .nft_policy import PolicyState
from .nft_regions import (
    JointScores,
    PreparedRegions,
    RegionScores,
    normalize_severe_candidates,
    prepare_regions,
    truncate_severe_advantages,
)
from .nft_schedule import (
    old_decay,
    positions_from_generator,
    stage_global_multiplier,
    stage_slot_multipliers,
    validate_schedule,
    validate_stage_weighting,
)
from .sampler import Rollout, sample_candidate
from .spatial_nft import spatial_nft_loss, weighted_mean


@dataclass(frozen=True)
class EditRecipe:
    # Published per-expert budget. One accumulated Adam update per prompt batch.
    updates: int = 10
    prompts: int = 80
    candidates: int = 48
    steps: int = DENOISING_STEPS
    lr: float = 1e-5
    # NVlabs-inspired choices, not disclosed Qwen hyperparameters.
    times: int = int(.99 * DENOISING_STEPS)
    beta: float = 1.
    clip: float = 5.
    reference_weight: float = 1e-4
    max_grad: float = 1.
    objective: str = "global"
    time_sampling: str = "uniform"
    old_interval: int = 1
    old_schedule: str = "linear"
    arm: str = "D"
    global_share: float = 0.
    stage_weighting: str = "uniform"
    anomaly_guard: bool = False

    @classmethod
    def pilot(cls, objective: str, **overrides):
        """Common, budget-matched short run. Keep the published global defaults separate."""
        kwargs = dict(prompts=8, candidates=8, times=4, clip=1., time_sampling="stratified",
                      global_share=.35 if objective == "joint" else 0.)
        return cls(objective=objective, **{**kwargs, **overrides})

    def __post_init__(self):
        counts = self.updates, self.prompts, self.candidates, self.steps, self.times
        if (any(type(n) is not int or n < 1 for n in counts) or self.candidates < 2
                or self.steps != 40 or self.times > self.steps):
            raise ValueError("Require 40 rollout steps, 1–40 times and complete groups of at least two")
        positive = self.lr, self.beta, self.clip, self.max_grad
        if (not all(math.isfinite(x) and x > 0 for x in positive)
                or not math.isfinite(self.reference_weight) or self.reference_weight < 0):
            raise ValueError("Invalid DiffusionNFT coefficients")
        validate_schedule(self.steps, self.times, self.time_sampling, self.old_interval, self.old_schedule)
        validate_stage_weighting(self.stage_weighting)
        if type(self.anomaly_guard) is not bool:
            raise ValueError("anomaly_guard must be boolean")
        if self.objective not in ("global", "spatial", "joint"):
            raise ValueError("Unknown NFT objective")
        if self.objective != "global" and self.time_sampling != "stratified":
            raise ValueError("Spatial credit requires stratified interior noise positions")
        if self.objective == "global" and self.stage_weighting != "uniform":
            raise ValueError("Stage regional weighting requires spatial or joint NFT objective")
        if self.objective == "global" and self.anomaly_guard:
            raise ValueError("Anomaly guard requires spatial or joint scores with severe_candidates")
        if self.arm not in ("B", "C", "D", "E") or (self.objective != "spatial" and self.arm != "D"):
            raise ValueError("Use B/C/D/E only for spatial ablations")
        if self.objective != "global" and (self.arm == "E") != (self.reference_weight == 0):
            raise ValueError("Only spatial arm E disables reference protection")
        if (self.objective == "joint" and not 0 < self.global_share < 1
                or self.objective != "joint" and self.global_share != 0):
            raise ValueError("A nonzero global share below one is exclusive to joint training")


def advantages(rewards: torch.Tensor) -> torch.Tensor:
    """One row per edit condition. All scores are available before any backward."""
    r = rewards.detach().double()
    if r.ndim != 2 or not r.size(0) or r.size(1) < 2 or not r.isfinite().all():
        raise ValueError("Expected a complete finite [prompts, candidates] reward matrix")
    centered = r - r.mean(1, keepdim=True)
    if not (r != r[:, :1]).any():
        raise ValueError("No within-prompt reward variation")
    a = (centered / (r.std(correction=0) + 1e-4)).float()
    if not a.isfinite().all():
        raise ValueError("Nonfinite normalized rewards")
    return a


def edit_loss(current, old, reference, noisy, clean, t, advantage, valid, cfg: EditRecipe):
    """Scalar loss on packed target tokens. A zero advantage still mixes both branches.

    The full-domain reference penalty must not vanish on an all-ones mask.
    The padding mask participates in both the detached scale and the reduction.
    """
    if current.ndim != 3 or any(x.shape != current.shape for x in (old, reference, noisy, clean)):
        raise ValueError("Mismatched [batch, target tokens, channels] tensors")
    if valid.shape != current.shape[:2] or advantage.shape != current.shape[:1]:
        raise ValueError("Expected one advantage and one coverage vector per target")
    valid = valid.detach().to(current.device, torch.float32)
    t = torch.as_tensor(t, dtype=torch.float32, device=current.device).detach().reshape(-1, 1, 1)
    if (t.size(0) not in (1, current.size(0)) or not ((t > 0) & (t <= 1)).all()
            or not ((valid >= 0) & (valid <= 1)).all() or not (valid.sum(1) > 0).all()
            or not advantage.isfinite().all()):
        raise ValueError("Invalid noise time, coverage or advantage")
    old = old.detach().float()
    delta = current.float() - old
    noisy, clean = noisy.detach().float(), clean.detach().float()

    def branch(sign):
        residual = noisy - t * (old + sign * cfg.beta * delta) - clean
        scale = weighted_mean(residual.detach().double().abs().mean(-1), valid.double())
        return weighted_mean(residual.square().mean(-1), valid) / scale.clamp_min(1e-5)

    r = .5 * (1 + (advantage.detach().to(current.device).float() / cfg.clip).clamp(-1, 1))
    policy = (r * branch(1) + (1-r) * branch(-1)) * (cfg.clip / cfg.beta)
    penalty = weighted_mean((current.float() - reference.detach().float()).square().mean(-1), valid)
    loss = (policy + cfg.reference_weight * penalty).mean()
    if not loss.isfinite():
        raise FloatingPointError("Nonfinite DiffusionNFT loss")
    return loss


def _move(cond: Condition, device) -> Condition:
    cond.verify_identity()
    cond.verify_frozen()
    tensors = {}
    for name in ("reference_latents", "prompt_embeds", "img_mask", "prompt_mask"):
        value = getattr(cond, name)
        if value is not None:
            tensors[name] = value.detach().to(device)
    return replace(cond, **tensors)


def _check_schedule(row: Rollout, steps: int):
    ts, sigmas = row.schedule["timesteps"], row.schedule["sigmas"]
    if (row.replay or row.step_latents or row.schedule["sde_steps"]
            or len(ts) != steps or len(sigmas) != steps + 1 or sigmas[-1] != 0
            or not all(0 <= b < a <= 1 for a, b in zip(sigmas, sigmas[1:]))
            or not all(math.isclose(t / 1000, s, abs_tol=1e-6) for t, s in zip(ts, sigmas[:-1]))):
        raise ValueError("Expected clean ODE endpoints and matching Qwen timesteps/sigmas")


Score = Callable[[Condition, CanvasSpec, tuple[Rollout, ...]], Mapping[int, float] | RegionScores | JointScores]


def _candidate_loss(v, old, ref, x, clean, t, advantage, valid, cfg, local,
                    *, sigmas=None, region_ids=None, return_terms=False):
    if local is None:
        loss = edit_loss(v, old, ref, x, clean, t, advantage, valid, cfg)
        if not return_terms:
            return loss
        policy = edit_loss(v, old, ref, x, clean, t, advantage, valid,
                           replace(cfg, objective="global", reference_weight=0., global_share=0.))
        penalty = weighted_mean((v.float() - ref.detach().float()).square().mean(-1),
                                valid.detach().to(v.device, torch.float32)).mean()
        return loss, {"global": policy, "reference": cfg.reference_weight * penalty, "slots": None}
    masks, advantages_local, weights, reserved = local
    slot_mult = (
        stage_slot_multipliers(t, region_ids, cfg.stage_weighting, sigmas=sigmas)
        if cfg.stage_weighting != "uniform" and region_ids is not None
        else None
    )
    terms = spatial_nft_loss(v, old, ref, x, clean, t, masks, advantages_local, weights,
                             valid, beta=cfg.beta, clip=cfg.clip, preserve=cfg.reference_weight,
                             slot_multipliers=slot_mult)
    if cfg.objective == "spatial":
        if not return_terms:
            return terms["loss"]
        return terms["loss"], {
            "slots": terms["slots"],
            "weights": weights,
            "global": None,
            "reference": cfg.reference_weight * terms["preserve"],
        }
    # Do not broadcast a scalar over face/hand, disputed overlap, or protected tokens.
    # Preserve exact fractional boundary coverage on non-reserved tokens.
    # The spatial term already accounts for the reference penalty exactly once.
    outside = valid * (~reserved).to(valid.dtype)
    slot_scale = 1.0 - cfg.global_share
    local_term = slot_scale * terms["slots"].sum(-1).mean()
    ref_term = cfg.reference_weight * terms["preserve"]
    loss = local_term + ref_term
    global_term = None
    if outside.any():
        g_mult = stage_global_multiplier(t, cfg.stage_weighting, sigmas=sigmas) if cfg.stage_weighting != "uniform" else 1.0
        residual = edit_loss(v, old, ref, x, clean, t, advantage, outside,
                             replace(cfg, objective="global", reference_weight=0., global_share=0.,
                                     stage_weighting="uniform", anomaly_guard=False))
        global_term = (cfg.global_share * g_mult) * residual
        loss = loss + global_term
    if not return_terms:
        return loss
    return loss, {
        "slots": slot_scale * terms["slots"],
        "weights": weights,
        "global": global_term,
        "reference": ref_term,
    }


def _reward_stats(rewards: torch.Tensor) -> dict:
    r = rewards.detach().double()
    within_stds = r.std(dim=1, correction=0).tolist()
    return {
        "prompts": int(r.size(0)),
        "candidates_per_prompt": int(r.size(1)),
        "mean": float(r.mean().item()),
        "std": float(r.std(correction=0).item()),
        "min": float(r.min().item()),
        "max": float(r.max().item()),
        "within_prompt_stds": within_stds,
        "zero_variance_prompts": int(sum(1 for s in within_stds if s == 0.0)),
        "low_variance_prompts": int(sum(1 for s in within_stds if s < 0.05)),
    }


def _merge_severe(a: Mapping[int, tuple[str, ...]] | None,
                  b: Mapping[int, tuple[str, ...]] | None,
                  seeds: tuple[int, ...]) -> dict[int, tuple[str, ...]]:
    first = normalize_severe_candidates(a, seeds)
    second = normalize_severe_candidates(b, seeds)
    merged = dict(first)
    for seed, reasons in second.items():
        if seed in merged:
            merged[seed] = tuple(dict.fromkeys((*merged[seed], *reasons)))
        else:
            merged[seed] = reasons
    return merged


def _region_receipt(regions: PreparedRegions):
    return dict(regions.diagnostics, region_ids=list(regions.region_ids),
                advantages=regions.advantages.tolist(), weights=regions.weights.tolist(),
                reserved_tokens=regions.reserved.sum(1).tolist())


def current_version(base: str, digest: str, step: int) -> str:
    return sha256_json({"base_manifest_sha256": base, "lora": digest, "step": step})


def rollout_version(base: str, digest: str, step: int) -> str:
    return sha256_json({"base": base, "old": digest, "step": step})


class EditNFT:
    """Single-device reference implementation. No implicit judge, network, or disk writes.

    Pass an already verified, LoRA-injected pipeline and calibrated per-position
    velocity MSE caps. Scoring receives a whole group and returns scores by seed.
    Only CPU conditions and final latents need to survive across prompt groups.
    """

    def __init__(self, pipe, recipe: EditRecipe, *, base_sha256: str,
                 reward_protocol: str, velocity_limits: Sequence[float]):
        if (len(base_sha256) != 64 or set(base_sha256) - set("0123456789abcdef")
                or not reward_protocol.strip()):
            raise ValueError("Pin the base manifest and reward protocol")
        if len(velocity_limits) != recipe.steps or not all(math.isfinite(x) and x > 0 for x in velocity_limits):
            raise ValueError("Calibrate one positive velocity MSE cap per schedule position")
        self.pipe, self.recipe, self.base = pipe, recipe, base_sha256
        self.protocol, self.velocity_limits = reward_protocol, tuple(float(x) for x in velocity_limits)
        model = pipe.transformer
        verify_freeze_integrity(model)
        named = {n: p for n, p in model.named_parameters() if p.requires_grad}
        self.state = PolicyState(named.values(), names=named.keys())
        self.optimizer = torch.optim.Adam(self.state.parameters, lr=recipe.lr)
        self.device = self.state.parameters[0].device
        self.initial_lora = lora_parameters_digest(model)
        self.last_rollout_version = None
        self.signature = self._signature()

    def _signature(self, *, parent: str | None = None):
        return sha256_json(dict(algorithm="edit_nft_v3", config=asdict(self.recipe), base=self.base,
                                parent=parent or self.initial_lora, reward=self.protocol,
                                limits=self.velocity_limits))

    def save_checkpoint(self, directory: Path | str, *, cfg, policy_version: str,
                        extra: dict | None = None) -> dict:
        """Persist LoRA weights, Adam state, Old/Reference snapshots, RNG, and EditNFT signature."""
        model = self.pipe.transformer
        verify_freeze_integrity(model, expected_lora_count=len(self.state.parameters))
        if self.signature != self._signature():
            raise ValueError("EditNFT recipe, thresholds or active parameters changed")
        if policy_version != current_version(self.base, lora_parameters_digest(model), self.state.updates):
            raise ValueError("Checkpoint policy must identify Current weights and accepted step")
        payload_extra = {
            **(extra or {}),
            "parent": self.initial_lora,
            "rollout_policy_version": self.last_rollout_version,
            "edit_nft_signature": self.signature,
            "edit_nft_recipe": asdict(self.recipe),
        }
        return _save_ckpt(
            Path(directory), model, self.optimizer, cfg=cfg, step=self.state.updates,
            base_sha256=self.base, policy_version=policy_version,
            reference=self.state.reference, extra=payload_extra, policy_state=self.state,
        )

    def load_checkpoint(self, directory: Path | str, *, cfg) -> dict:
        """Verify and restore full EditNFT training state without breaking parent signature."""
        directory = Path(directory)
        try:
            preview = json.loads((directory / COMMIT_FILENAME).read_bytes())
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError("EditNFT checkpoint requires a readable .commit.json record") from exc
        parent = preview.get("parent")
        extra = preview.get("extra") if isinstance(preview, dict) else None
        saved_sig = extra.get("edit_nft_signature") if isinstance(extra, dict) else None
        if not isinstance(parent, str) or saved_sig != self._signature(parent=parent):
            raise ValueError("Checkpoint EditNFT signature or recipe differs from trainer")
        if preview.get("policy_version") != current_version(self.base, preview.get("lora_digest"), preview.get("step")):
            raise ValueError("Checkpoint Current version differs from saved LoRA and step")
        record = _load_ckpt(
            directory, self.pipe.transformer, self.optimizer, cfg=cfg, base_sha256=self.base,
            reference=self.state.reference, policy_state=self.state,
        )
        with torch.no_grad(), self.state.reference.use():
            restored_parent = lora_parameters_digest(self.pipe.transformer)
        if restored_parent != parent:
            raise ValueError("Restored frozen reference digest differs from checkpoint parent")
        self.initial_lora = parent
        self.last_rollout_version = extra["rollout_policy_version"]
        self.signature = self._signature()
        return record

    @torch.no_grad()
    def _collect(self, tasks, score, seed, stored=None):
        cfg, state = self.recipe, self.state
        if stored is not None and (len(stored) != cfg.prompts or score is not None):
            raise ValueError("Restore exactly one complete batch without a live scorer")
        groups, rewards, seen = [], [], set()
        with state.old.use():
            version = rollout_version(self.base, lora_parameters_digest(self.pipe.transformer),
                                      state.updates - state.updates % cfg.old_interval)
            for i, (condition, canvas) in enumerate(tasks):
                if i >= cfg.prompts or condition.condition_sha256 in seen or condition.base_sha256 != self.base:
                    raise ValueError("Unexpected, repeated or foreign edit condition")
                if (canvas != native_pad(canvas.original_hw, center=canvas.offset_xy != (0, 0))
                        or condition.target_hw != canvas.canvas_hw):
                    raise ValueError("Expected original pixels padded to the bound target canvas")
                seen.add(condition.condition_sha256)
                cond = _move(condition, self.device)
                first = seed + (state.updates * cfg.prompts + i) * cfg.candidates
                if stored is None:
                    rows = tuple(sample_candidate(self.pipe, cond, seed=first+j, steps=cfg.steps,
                                                  policy_version=version, sde_steps=())
                                 for j in range(cfg.candidates))
                else:
                    rows, values = stored[i]
                    if len(rows) != cfg.candidates:
                        raise ValueError("Incomplete restored rollout")
                    from .sampler import prepare_schedule
                    scheduler, _ = prepare_schedule(self.pipe, canvas.token_count, cfg.steps, self.device, None)
                    for row in rows:
                        if (row.schedule["sigmas"] != scheduler.sigmas.tolist()
                                or row.schedule["timesteps"] != scheduler.timesteps.tolist()
                                or row.schedule.get("intervention")):
                            raise ValueError("Restored ODE scheduler differs from the live scheduler")
                for j, row in enumerate(rows):
                    _check_schedule(row, cfg.steps)
                    if (row.seed != first+j or row.condition_sha256 != cond.condition_sha256
                            or row.policy_version != version or not row.final_latent.isfinite().all()):
                        raise ValueError("Invalid or misbound ODE sample")
                if stored is None:
                    versions = [(r.final_latent._version, sha256_json(r.schedule)) for r in rows]
                    values = score(cond, canvas, rows)
                    if versions != [(r.final_latent._version, sha256_json(r.schedule)) for r in rows]:
                        raise ValueError("Scoring modified a rollout")
                seeds = tuple(r.seed for r in rows)
                regions = None
                severe_map: dict[int, tuple[str, ...]] = {}
                pending_map: dict[int, tuple[str, ...]] = {}
                if cfg.objective != "global":
                    if cfg.objective == "joint" and not isinstance(values, JointScores):
                        raise ValueError("Joint training requires both score channels in one call")
                    local = values.regions if cfg.objective == "joint" else values
                    severe_map = _merge_severe(
                        values.severe_candidates if cfg.objective == "joint" else None,
                        local.severe_candidates if isinstance(local, RegionScores) else None,
                        seeds,
                    )
                    pending_map = _merge_severe(
                        values.pending_count_candidates if cfg.objective == "joint" else None,
                        local.pending_count_candidates if isinstance(local, RegionScores) else None,
                        seeds,
                    )
                    regions = prepare_regions(
                        local, seeds, canvas.token_valid_coverage().flatten(), cfg.arm,
                        anomaly_guard=cfg.anomaly_guard, severe_override=severe_map,
                    )
                    if cfg.objective == "joint":
                        values = values.global_scores
                if cfg.objective != "spatial":
                    if (not isinstance(values, Mapping) or set(values) != set(seeds)
                            or any(type(k) is not int for k in values)
                            or any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v)
                                   for v in values.values())):
                        raise ValueError("Expected exactly one finite scalar score per candidate seed")
                    rewards.append([float(values[s]) for s in seeds])
                groups.append((_move(cond, "cpu"), canvas, rows, regions, severe_map, pending_map))
        if len(groups) != cfg.prompts:
            raise ValueError("Incomplete prompt batch")
        return version, groups, torch.tensor(rewards, dtype=torch.float64) if rewards else None

    def _backward(self, cond, valid, row, advantage, divisor, local,
                  *, region_ids=None, grad_audit=None, group_members=None):
        cfg, model = self.recipe, self.pipe.transformer
        # Independent noise from the rollout. A permutation samples positions without replacement.
        noise_seed = int(sha256_json(["edit_nft_noise_v1", row.seed])[:15], 16)
        generator = torch.Generator().manual_seed(noise_seed)
        indices = positions_from_generator(cfg.steps, cfg.times, generator, cfg.time_sampling)
        clean = row.final_latent.to(self.device, torch.float32)
        sigmas = row.schedule["sigmas"]
        # Stage one candidate at a time. Swap each LoRA once per candidate, not per time.
        inputs = []
        for i in indices:
            ts = row.schedule["timesteps"][i]
            t = ts / 1000.
            if cfg.time_sampling == "stratified":
                # Same seed + time index gives the same noise across time-budget ablations.
                generator.manual_seed(int(sha256_json(["nft_time_v2", row.seed, i])[:15], 16))
            noise = torch.randn(clean.shape, generator=generator, dtype=torch.float32).to(self.device)
            x = (1-t) * clean + t * noise
            xt = x.to(cond.reference_latents.dtype)
            inputs.append((xt, ts, x))

        def frozen_predictions(snapshot):
            with torch.no_grad(), snapshot.use():
                return [predict_velocity(model, cond, xt, ts).clone() for xt, ts, _ in inputs]

        olds = frozen_predictions(self.state.old)
        refs = frozen_predictions(self.state.reference)
        total = 0.
        for i, (xt, ts, x), old, ref in zip(indices, inputs, olds, refs, strict=True):
            v = predict_velocity(model, cond, xt, ts)
            if grad_audit is not None:
                raw_loss, terms = _candidate_loss(
                    v, old, ref, x, clean, ts / 1000., advantage, valid, cfg, local,
                    sigmas=sigmas, region_ids=region_ids, return_terms=True,
                )
                if terms["slots"] is not None and region_ids is not None:
                    for name, slot_val, slot_w in zip(
                        region_ids, terms["slots"].flatten(), terms["weights"].flatten(), strict=True,
                    ):
                        if region_kind(name) in ("face", "hand", "interaction"):
                            part = name.split(":")[-1]
                            if group_members is not None:
                                group_members.setdefault(part, set()).add(name)
                            if float(slot_w) > 0 and slot_val.requires_grad:
                                grad_audit.add(name, slot_val / divisor)
                            else:
                                grad_audit.add_zero(name)
                if terms["global"] is not None and terms["global"].requires_grad:
                    grad_audit.add("global", terms["global"] / divisor)
                elif cfg.objective in ("global", "joint"):
                    grad_audit.add_zero("global")
                if cfg.reference_weight > 0 and terms["reference"] is not None and terms["reference"].requires_grad:
                    grad_audit.add("reference", terms["reference"] / divisor)
                else:
                    grad_audit.add_zero("reference")
                loss = raw_loss / divisor
            else:
                loss = _candidate_loss(
                    v, old, ref, x, clean, ts / 1000., advantage, valid, cfg, local,
                    sigmas=sigmas, region_ids=region_ids,
                ) / divisor
            loss.backward()
            total += loss.item()
            if i == indices[0]:
                probe = (xt.cpu(), ts, v.detach().cpu(), indices, row.seed)
        return total, probe

    @torch.no_grad()
    def _audit(self, probes):
        # One preselected position per candidate. Never substitute the GRPO KL thresholds.
        checks = []
        for condition, canvas, group in probes:
            cond = _move(condition, self.device)
            valid = canvas.token_valid_coverage().reshape(1, -1).to(self.device)
            for x, ts, before, indices, seed in group:
                now = predict_velocity(self.pipe.transformer, cond, x.to(self.device), ts)
                err = (now.float() - before.to(self.device).float()).square().mean(-1)
                mse = weighted_mean(err, valid).item()
                if not math.isfinite(mse):
                    raise FloatingPointError("Nonfinite proposed policy")
                checks.append(dict(
                    seed=seed,
                    audited_position=indices[0],
                    indices=list(indices),
                    velocity_mse=mse,
                    limit=self.velocity_limits[indices[0]],
                    passed=mse <= self.velocity_limits[indices[0]],
                    condition=cond.condition_sha256,
                ))
        return {
            "accepted": all(c["passed"] for c in checks),
            "audit_positions_per_candidate": 1,
            "sampled_positions_per_candidate": self.recipe.times,
            "audit_coverage_rate": 1.0 / self.recipe.times,
            "checks": checks,
        }

    def step(self, tasks: Iterable[tuple[Condition, CanvasSpec]], score: Score | None, *, seed: int,
             audit_gradients: bool = False, stored=None):
        """Collect one fresh batch, normalize once, accumulate gradients, propose one step."""
        cfg, state = self.recipe, self.state
        if state.updates >= cfg.updates or type(seed) is not int or not 0 <= seed < 2**62 - (
                cfg.updates * cfg.prompts * cfg.candidates):
            raise ValueError("Invalid seed or exhausted update budget")
        model = self.pipe.transformer
        verify_freeze_integrity(model, expected_lora_count=len(state.parameters))
        if (self.signature != self._signature()
                or [id(p) for p in model.parameters() if p.requires_grad] != [id(p) for p in state.parameters]):
            raise ValueError("EditNFT recipe, thresholds or active parameters changed")
        if model.training or not torch.is_grad_enabled():
            raise RuntimeError("Require deterministic eval mode with gradients enabled")
        self.optimizer.zero_grad(set_to_none=True)
        try:
            version, groups, rewards = self._collect(tasks, score, seed, stored)
            a = advantages(rewards) if rewards is not None else None
            pending_count_receipt = {
                "flagged_candidates": 0,
                "truncated_candidates": 0,
                "suppressed_positive_mass": 0.0,
                "events": [],
            }
            if a is not None and cfg.objective == "joint":
                pending_maps = [g[5] for g in groups]
                if any(pending_maps):
                    a, pending_count_receipt = truncate_severe_advantages(
                        a, pending_maps, [tuple(r.seed for r in g[2]) for g in groups],
                    )
            anomaly_receipt = {"enabled": cfg.anomaly_guard, "flagged_candidates": 0,
                               "truncated_candidates": 0, "suppressed_positive_mass": 0.0, "events": []}
            if a is not None and cfg.anomaly_guard:
                a, gated_info = truncate_severe_advantages(
                    a, [g[4] for g in groups], [tuple(r.seed for r in g[2]) for g in groups],
                )
                anomaly_receipt = {"enabled": True, **gated_info}
            count = cfg.prompts * cfg.candidates * cfg.times
            grad_audit = GradientAudit(state.parameters) if audit_gradients else None
            group_members: dict[str, set[str]] = {}
            total, probes, regional = 0., [], []
            for i, (condition, canvas, rows, regions, _, _) in enumerate(groups):
                cond = _move(condition, self.device)
                valid = canvas.token_valid_coverage().reshape(1, -1).to(self.device)
                group = []
                if regions is not None:
                    regional.append(dict(_region_receipt(regions), condition=cond.condition_sha256,
                                         seeds=[r.seed for r in rows]))
                for j, row in enumerate(rows):
                    adv = a[i, j:j+1] if a is not None else None
                    local = None
                    if regions is not None:
                        local = tuple(x[j:j+1].to(self.device) for x in (
                            regions.masks, regions.advantages, regions.weights, regions.reserved))
                    loss, probe = self._backward(
                        cond, valid, row, adv, count, local,
                        region_ids=regions.region_ids if regions is not None else None,
                        grad_audit=grad_audit, group_members=group_members,
                    )
                    total += loss
                    group.append(probe)
                probes.append((condition, canvas, group))
            gradients = None
            if grad_audit is not None:
                for part, members in sorted(group_members.items()):
                    grad_audit.derive_group(f"group/{part}", sorted(members))
                gradients = grad_audit.report()
            norm = float(torch.nn.utils.clip_grad_norm_(state.parameters, cfg.max_grad, error_if_nonfinite=True))
            if not norm > 0:
                raise RuntimeError("No DiffusionNFT gradient")
            decay = old_decay(state.updates + 1, cfg.old_interval, cfg.old_schedule)
            result = state.propose(self.optimizer, lambda: self._audit(probes), decay=decay)
            current = current_version(self.base, lora_parameters_digest(model), state.updates)
            if result["accepted"]:
                self.last_rollout_version = version
            return dict(result, step=state.updates, signature=self.signature, policy_version=current,
                        current_policy_version=current, rollout_policy_version=version,
                        seed=seed, scores=rewards.tolist() if rewards is not None else None,
                        reward_stats=_reward_stats(rewards) if rewards is not None else None,
                        advantages=a.tolist() if a is not None else None, loss=total,
                        objective=cfg.objective, stage_weighting=cfg.stage_weighting,
                        pending_count_guard=pending_count_receipt,
                        anomaly_guard=anomaly_receipt, regional=regional,
                        gradients=gradients, score_groups=len(groups),
                        old_refreshed=result["accepted"] and decay is not None,
                        gradient_norm=norm, backward_calls=count)
        finally:
            self.optimizer.zero_grad(set_to_none=True)
