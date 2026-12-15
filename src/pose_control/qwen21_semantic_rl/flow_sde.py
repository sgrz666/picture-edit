"""Token-level Flow-SDE transition and log-probability computation for packed Qwen2.1 latents."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class TokenReplay:
    """Stored stochastic transition for exact on-policy replay at token granularity."""

    state: torch.Tensor
    action: torch.Tensor
    old_log_prob_tokens: torch.Tensor
    step_index: int
    timestep: float
    sigma: float
    next_sigma: float
    condition_sha256: str
    policy_version: str
    noise_level: float = 0.7


def transition_moments(
    state: torch.Tensor, velocity: torch.Tensor, sigma: float, next_sigma: float, *, noise_level: float,
) -> tuple[torch.Tensor, float]:
    """Shared by sampling, replay and analytic transition distillation."""
    sigma, next_sigma, noise_level = float(sigma), float(next_sigma), float(noise_level)
    if not (0 < sigma < 1 and 0 <= next_sigma < sigma and math.isfinite(noise_level) and noise_level > 0):
        raise ValueError("Flow-SDE requires an interior sigma (0 < sigma < 1) and positive noise_level")
    if state.shape != velocity.shape or state.ndim != 3 or not state.numel():
        raise ValueError("Packed target state and velocity must have identical 3D shape [B, T, C]")
    dt = next_sigma - sigma
    diffusion_sq = sigma / (1.0 - sigma) * (noise_level ** 2)
    mean = state.float() * (1.0 + diffusion_sq / (2.0 * sigma) * dt)
    mean = mean + velocity.float() * (1.0 + diffusion_sq * (1.0 - sigma) / (2.0 * sigma)) * dt
    return mean, diffusion_sq * (-dt)


def transition_tokens(
    state: torch.Tensor,
    velocity: torch.Tensor,
    sigma: float,
    next_sigma: float,
    *,
    noise_level: float = 0.7,
    action: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Compute Flow-SDE step and per-token Gaussian log-density ``[B, T]``.

    Matches ``native_rl.objective.transition`` identically in mean and variance,
    but averages log-density only over the 64 latent channels rather than collapsing
    the spatial target token dimension ``T``.
    """
    mean, variance = transition_moments(state, velocity, sigma, next_sigma, noise_level=noise_level)

    if action is None:
        noise = torch.randn(state.shape, dtype=torch.float32, device=state.device, generator=generator)
        action = (mean.detach() + math.sqrt(variance) * noise).to(state.dtype)

    if action.shape != state.shape or action.dtype != state.dtype or action.device != state.device:
        raise ValueError("Replay action must preserve state shape, dtype, and device")

    density = -(action.detach().float() - mean).square() / (2.0 * variance) - 0.5 * math.log(
        2.0 * math.pi * variance
    )
    # Reduce over channel dimension only (dim=-1), preserving [B, T] spatial target tokens.
    log_density_tokens = density.to(torch.float64).mean(dim=-1).to(torch.float32)
    return action, log_density_tokens, mean, variance


def token_replay_parity_error(new_log_prob_tokens: torch.Tensor, old_log_prob_tokens: torch.Tensor) -> float:
    """Maximum per-token |ratio - 1| across [B, T] for strict replay parity checking."""
    if new_log_prob_tokens.shape != old_log_prob_tokens.shape:
        raise ValueError(f"Token log_prob shape mismatch: {new_log_prob_tokens.shape} vs {old_log_prob_tokens.shape}")
    diff = new_log_prob_tokens.detach().float() - old_log_prob_tokens.detach().float()
    return float(diff.expm1().abs().max())
