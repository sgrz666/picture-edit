"""Opt-in whole-image DiffusionNFT for Qwen-Image-2.1 edit conditions.

Budget: Qwen-Image-2.1 §5.2. Objective and defaults: NVlabs/DiffusionNFT
cbb14f84, scripts/train_nft_sd3.py and config/{base,nft}.py. Neither the
proprietary RGB expert nor its reward models are assumed to be available.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
import math
from numbers import Real

import torch

from src.data.canvas_contract import CanvasSpec, native_pad
from src.pose_control.rl_schedule import DENOISING_STEPS

from .conditioning import Condition, predict_velocity
from .config import sha256_json
from .lora import lora_parameters_digest, verify_freeze_integrity
from .nft_policy import PolicyState
from .sampler import Rollout, sample_candidate
from .spatial_nft import weighted_mean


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

    def __post_init__(self):
        counts = self.updates, self.prompts, self.candidates, self.steps, self.times
        if (any(type(n) is not int or n < 1 for n in counts) or self.candidates < 2
                or self.steps != 40 or self.times > self.steps):
            raise ValueError("Require 40 rollout steps, 1–40 times and complete groups of at least two")
        positive = self.lr, self.beta, self.clip, self.max_grad
        if (not all(math.isfinite(x) and x > 0 for x in positive)
                or not math.isfinite(self.reference_weight) or self.reference_weight < 0):
            raise ValueError("Invalid DiffusionNFT coefficients")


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


Score = Callable[[Condition, CanvasSpec, tuple[Rollout, ...]], Mapping[int, float]]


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
        self.signature = self._signature()

    def _signature(self):
        return sha256_json(dict(algorithm="edit_nft_v1", config=asdict(self.recipe), base=self.base,
                                parent=self.initial_lora, reward=self.protocol, limits=self.velocity_limits))

    @torch.no_grad()
    def _collect(self, tasks, score, seed):
        cfg, state = self.recipe, self.state
        groups, rewards, seen = [], [], set()
        with state.old.use():
            version = sha256_json({"base": self.base, "old": lora_parameters_digest(self.pipe.transformer),
                                   "step": state.updates})
            for i, (condition, canvas) in enumerate(tasks):
                if i >= cfg.prompts or condition.condition_sha256 in seen or condition.base_sha256 != self.base:
                    raise ValueError("Unexpected, repeated or foreign edit condition")
                if (canvas != native_pad(canvas.original_hw, center=canvas.offset_xy != (0, 0))
                        or condition.target_hw != canvas.canvas_hw):
                    raise ValueError("Expected original pixels padded to the bound target canvas")
                seen.add(condition.condition_sha256)
                cond = _move(condition, self.device)
                first = seed + (state.updates * cfg.prompts + i) * cfg.candidates
                rows = tuple(sample_candidate(self.pipe, cond, seed=first+j, steps=cfg.steps,
                                              policy_version=version, sde_steps=())
                             for j in range(cfg.candidates))
                for j, row in enumerate(rows):
                    _check_schedule(row, cfg.steps)
                    if (row.seed != first+j or row.condition_sha256 != cond.condition_sha256
                            or row.policy_version != version or not row.final_latent.isfinite().all()):
                        raise ValueError("Invalid or misbound ODE sample")
                versions = [(r.final_latent._version, sha256_json(r.schedule)) for r in rows]
                values = score(cond, canvas, rows)
                if versions != [(r.final_latent._version, sha256_json(r.schedule)) for r in rows]:
                    raise ValueError("Scoring modified a rollout")
                if (not isinstance(values, Mapping) or set(values) != {r.seed for r in rows}
                        or any(type(k) is not int for k in values)
                        or any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v)
                               for v in values.values())):
                    raise ValueError("Expected exactly one finite scalar score per candidate seed")
                rewards.append([float(values[r.seed]) for r in rows])
                groups.append((_move(cond, "cpu"), canvas, rows))
        if len(groups) != cfg.prompts:
            raise ValueError("Incomplete prompt batch")
        return version, groups, torch.tensor(rewards, dtype=torch.float64)

    def _backward(self, cond, valid, row, advantage, divisor):
        cfg, model = self.recipe, self.pipe.transformer
        # Independent noise from the rollout. A permutation samples positions without replacement.
        noise_seed = int(sha256_json(["edit_nft_noise_v1", row.seed])[:15], 16)
        generator = torch.Generator().manual_seed(noise_seed)
        indices = torch.randperm(cfg.steps, generator=generator)[:cfg.times].tolist()
        clean = row.final_latent.to(self.device, torch.float32)
        # Stage one candidate at a time. Swap each LoRA once per candidate, not per time.
        inputs = []
        for i in indices:
            ts = row.schedule["timesteps"][i]
            t = ts / 1000.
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
            loss = edit_loss(v, old, ref, x, clean, ts / 1000., advantage, valid, cfg) / divisor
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
                checks.append(dict(seed=seed, indices=indices, velocity_mse=mse,
                                   limit=self.velocity_limits[indices[0]], condition=cond.condition_sha256))
        return {"accepted": all(c["velocity_mse"] <= c["limit"] for c in checks), "checks": checks}

    def step(self, tasks: Iterable[tuple[Condition, CanvasSpec]], score: Score, *, seed: int):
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
            version, groups, rewards = self._collect(tasks, score, seed)
            a = advantages(rewards)
            count = cfg.prompts * cfg.candidates * cfg.times
            total, probes = 0., []
            for (condition, canvas, rows), group_adv in zip(groups, a, strict=True):
                cond = _move(condition, self.device)
                valid = canvas.token_valid_coverage().reshape(1, -1).to(self.device)
                group = []
                for row, adv in zip(rows, group_adv, strict=True):
                    loss, probe = self._backward(cond, valid, row, adv.view(1), count)
                    total += loss
                    group.append(probe)
                probes.append((condition, canvas, group))
            norm = float(torch.nn.utils.clip_grad_norm_(state.parameters, cfg.max_grad, error_if_nonfinite=True))
            if not norm > 0:
                raise RuntimeError("No DiffusionNFT gradient")
            result = state.propose(self.optimizer, lambda: self._audit(probes),
                                   decay=min(.5, .001 * (state.updates + 1)))
            return dict(result, step=state.updates, signature=self.signature, policy_version=version,
                        seed=seed, scores=rewards.tolist(), advantages=a.tolist(), loss=total,
                        gradient_norm=norm, backward_calls=count)
        finally:
            self.optimizer.zero_grad(set_to_none=True)
