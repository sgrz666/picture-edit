"""Spatial DiffusionNFT on packed target tokens. No conditioning tokens enter the loss."""
from __future__ import annotations

import math
import torch


def weighted_mean(values, mask):
    """Normalize inside the region, including fractional tokens at crop boundaries."""
    mass = mask.sum(-1)
    return (values * mask).sum(-1) / mass.clamp_min(1e-8)


def spatial_nft_loss(current, old, reference, noisy, clean, t, masks, advantages, weights, valid,
                     *, beta=1., clip=1., preserve=1e-4, slot_multipliers=None):
    """One noise time per example. Weights already include group/owner/slot balancing.

    The per-example denominator follows NVlabs DiffusionNFT (train_nft_sd3.py,
    cbb14f84). Keep the token dimension until applying the credit masks.
    """
    if current.ndim != 3 or any(x.shape != current.shape for x in (old, reference, noisy, clean)):
        raise ValueError("Expected compatible [batch, target tokens, channels] velocities")
    if (masks.ndim != 3 or masks.shape[::2] != current.shape[:2] or valid.shape != current.shape[:2]
            or masks.shape[:2] != advantages.shape or weights.shape != advantages.shape):
        raise ValueError("Incompatible region masks or weights")
    if not all(math.isfinite(x) for x in (beta, clip, preserve)) or min(beta, clip) <= 0 or preserve < 0:
        raise ValueError("Invalid NFT coefficients")
    t = torch.as_tensor(t, device=current.device, dtype=torch.float32).reshape(-1, 1, 1)
    if t.size(0) not in (1, current.size(0)) or not ((t > 0) & (t < 1)).all():
        raise ValueError("NFT requires interior noise times")
    masks, valid, weights, advantages = [x.detach().float() for x in (masks, valid, weights, advantages)]
    if (not all(((x >= 0) & (x <= 1)).all() for x in (masks, valid, weights))
            or not advantages.isfinite().all() or (weights.sum(1) > 1.00001).any()):
        raise ValueError("Invalid spatial evidence")
    if (valid.sum(-1) <= 0).any():
        raise ValueError("Valid canvas mask cannot be all padding")
    if not all(x.isfinite().all() for x in (current, old, reference, noisy, clean)):
        raise FloatingPointError("Nonfinite tensor input to spatial NFT loss")
    active = weights > 0
    if (active & ((advantages == 0) | ((masks * valid[:, None]).sum(-1) <= 0))).any():
        raise ValueError("Inactive slots must have zero weight")
    old = old.detach().float()
    delta = current.float() - old
    clean, noisy = clean.detach().float(), noisy.detach().float()
    masks = masks * active[..., None]
    # Union by maximum avoids charging a shared token twice in preservation.
    outside = valid * (1. - masks.amax(1))
    support = masks * valid[:, None]

    def error(sign):
        residual = noisy - t * (old + sign * beta * delta) - clean
        with torch.no_grad():
            denom = weighted_mean(residual.double().abs().mean(-1), valid.double()).clamp_min(1e-5)
        token = residual.square().mean(-1) / denom.float()[:, None]
        return weighted_mean(token[:, None], support)

    positive, negative = error(1), error(-1)
    reward = .5 * (1. + (advantages / clip).clamp(-1., 1.))
    if slot_multipliers is not None:
        mult = torch.as_tensor(slot_multipliers, device=current.device, dtype=torch.float32).detach()
        if mult.ndim == 1:
            mult = mult.unsqueeze(0).expand_as(weights)
        if mult.shape != weights.shape or not mult.isfinite().all() or (mult <= 0).any():
            raise ValueError("Invalid spatial NFT slot multipliers")
        effective_weights = weights * mult
    else:
        effective_weights = weights
    contributions = effective_weights * (clip / beta) * (reward * positive + (1. - reward) * negative)
    ref_error = (current.float() - reference.detach().float()).square().mean(-1)
    protection = weighted_mean(ref_error, outside).mean()
    loss = contributions.sum(-1).mean() + preserve * protection
    if not loss.isfinite():
        raise FloatingPointError("Nonfinite NFT loss")
    return {"loss": loss, "slots": contributions, "preserve": protection,
            "positive": positive, "negative": negative, "reward": reward,
            "outside_mass": outside.sum(-1).detach(), "support_mass": support.sum(-1).detach()}


def renoise(rollout, device, seed):
    """Resample a uniformly selected interior scheduler position, independently of SDE."""
    clean = rollout.final_latent.detach().to(device).float()
    sigmas = rollout.schedule["sigmas"]
    times = rollout.schedule["timesteps"]
    if len(sigmas) != len(times) + 1 or not all(0 <= b < a <= 1 for a, b in zip(sigmas, sigmas[1:])):
        raise ValueError("Malformed scheduler")
    indices = [i for i, s in enumerate(sigmas[:-1]) if 0 < s < 1]
    if not indices:
        raise ValueError("No interior scheduler position")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    i = indices[torch.randint(len(indices), (1,), generator=generator).item()]
    t = float(sigmas[i])
    if abs(times[i] / 1000. - t) > 1e-5:
        raise ValueError("Qwen timestep and sigma disagree")
    noise = torch.randn(clean.shape, generator=generator).to(device)
    return clean, (1. - t) * clean + t * noise, t, times[i], i
