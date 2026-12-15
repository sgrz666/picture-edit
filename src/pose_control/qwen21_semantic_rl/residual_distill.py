"""Experimental SSCD targets on packed [1, T, C] target latents."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .flow_sde import transition_moments


@dataclass(frozen=True)
class SpatialWeights:
    error_mask: torch.Tensor
    preservation_mask: torch.Tensor
    confidence_weight: float = 1.0
    severity_weight: float = 1.0

    def normalized(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        masks = torch.stack((self.error_mask, self.preservation_mask)).detach().to(state.device, torch.float32)
        if (masks.shape != (2, state.size(1)) or not ((masks >= 0) & (masks <= 1)).all()
                or not masks.any() or not 0 <= self.confidence_weight <= 1 or not 0 <= self.severity_weight <= 1):
            raise ValueError("Invalid error/preservation masks or confidence/severity")
        error, keep = masks / masks.sum(0).clamp_min(1)
        return error, keep


@torch.no_grad()
def residual_target(reference, feedback, neutral, error, gamma=0.5):
    """The same target is used for image-space interventions and training."""
    if gamma <= 0 or not math.isfinite(gamma):
        raise ValueError("Expected positive finite residual gamma")
    return reference.float() + gamma * error[None, :, None] * (feedback.float() - neutral.float())


def _masked_mean(values, mask):
    # An empty side contributes no gradient. Fractional masks may sum to less than one.
    return (values * mask).sum() / mask.sum().clamp_min(torch.finfo(mask.dtype).tiny)


def regional_losses(prediction, target, reference, weights: SpatialWeights, *, transition=None):
    error, keep = weights.normalized(prediction)

    def distance(other):
        if transition:
            return transition_tokens_loss(prediction=prediction, target=other, **transition)
        return (prediction.float() - other.detach().float()).square().mean((0, 2))

    repair = weights.confidence_weight * weights.severity_weight * _masked_mean(distance(target), error)
    return repair, _masked_mean(distance(reference), keep)


def residual_loss(prediction, target, reference, weights: SpatialWeights, *, keep_weight=1.0):
    repair, keep = regional_losses(prediction, target, reference, weights)
    return repair + keep_weight * keep


def transition_tokens_loss(state, prediction, target, *, sigma, next_sigma, noise_level: float | None):
    """None selects Euler. Both SDE kernels use exactly the sampled diffusion law."""
    state, target = state.detach(), target.detach()
    if noise_level is None:
        if not 0 <= next_sigma < sigma < 1:
            raise ValueError("Expected a descending interior Euler step")
        dt = next_sigma - sigma
        student_next = state.float() + dt * prediction.float()
        teacher_next = state.float() + dt * target.float()
        return (student_next - teacher_next).square().mean((0, 2))
    student_mean, variance = transition_moments(state, prediction, sigma, next_sigma, noise_level=noise_level)
    teacher_mean, teacher_variance = transition_moments(state, target, sigma, next_sigma, noise_level=noise_level)
    if variance != teacher_variance or not 0 < variance < math.inf:
        raise ValueError("Analytic KL requires equal positive finite transition variances")
    return (student_mean - teacher_mean).square().mean((0, 2)) / (2 * variance)


def transition_loss(state, prediction, target, **transition):
    return transition_tokens_loss(state, prediction, target, **transition).mean()
