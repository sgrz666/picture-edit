"""Clipped policy surrogates and reference KL over target latent tokens."""

from __future__ import annotations

import math

import torch

from .config import RLConfigSpec


def _divide_nonempty(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    return numerator / torch.where(denominator > 0, denominator, 1.0)


def _clipped_policy(ratio: torch.Tensor, advantage: torch.Tensor, clip: float) -> torch.Tensor:
    return -torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)


def spatialflow_alpha(cfg: RLConfigSpec, update_index: int) -> float:
    if type(update_index) is not int or update_index < 0:
        raise ValueError("SpatialFlow needs a nonnegative optimizer index")
    warmup, maximum = cfg.spatialflow_warmup_steps, cfg.spatialflow_alpha_max
    if type(warmup) is not int or warmup < 0 or not 0 <= maximum <= 1:
        raise ValueError("Invalid SpatialFlow warmup or alpha")
    progress = min(update_index / warmup, 1.0) if warmup else 1.0
    return maximum * (1 - math.cos(math.pi * progress)) / 2


def _paper_contributions(
    ratios: torch.Tensor,
    positive_ratios: torch.Tensor,
    protected: torch.Tensor,
    mixed: torch.Tensor,
    areas: torch.Tensor,
    masks: torch.Tensor,
    cfg: RLConfigSpec,
) -> torch.Tensor:
    """SpatialFlow-GRPO Eq. 6–12 and the overlap rule in Appendix A.3.

    Region masks supply weighted area for both region means and power weights.
    At a covered slot, normalize mask memberships over regions to get a single
    mixed advantage. Average each covering ratio's clipped PPO contribution
    with the same memberships before reducing the slot loss within regions.
    Binary masks give cardinality areas and uniform overlap membership. For
    soft masks, the supplied weights replace the binary membership indicators.
    An explicit background mask can cover background slots. Uncovered slots
    get credit from the separate global surrogate.
    """
    beta, tau = cfg.spatialflow_beta, cfg.spatialflow_tau
    if not (0 <= beta <= 1 and math.isfinite(tau) and tau > 0):
        raise ValueError("Invalid SpatialFlow area weights")
    membership = _divide_nonempty(masks, masks.sum(dim=1, keepdim=True))
    # A positive overlapping neighbor must neither cancel a penalty nor promote a protected token.
    slot_credit = mixed[:, :, None].masked_fill(protected[:, None, :] & (mixed[:, :, None] > 0), 0.)
    slot_adv = (membership * slot_credit).sum(dim=1, keepdim=True)
    effective = torch.where(slot_adv > 0, positive_ratios[:, :, None], ratios[:, :, None])
    local_losses = _clipped_policy(effective, slot_adv, cfg.clip)
    slot_loss = (membership * local_losses).sum(dim=1, keepdim=True)
    region_loss = _divide_nonempty((masks * slot_loss).sum(dim=-1), areas)
    area_weights = torch.where(areas > 0, (areas + tau).pow(beta), 0.0)
    return _divide_nonempty(area_weights * region_loss, area_weights.sum(dim=-1, keepdim=True))


def spatial_policy_loss(
    new_tokens: torch.Tensor,
    old_tokens: torch.Tensor,
    masks: torch.Tensor,
    advantages: torch.Tensor,
    global_adv: torch.Tensor,
    *,
    cfg: RLConfigSpec,
    update_index: int = 0,
    diagnostics: dict | None = None,
    live_terms: dict | None = None,
    severe_regions: torch.Tensor | None = None,
    severe_tokens: torch.Tensor | None = None,
    region_ids: tuple[str, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return separate scalar regional and global PPO losses for target tokens.

    Inputs are ``[B,T]`` current and replay log-densities, ``[B,R,T]`` masks,
    ``[B,R]`` regional advantages, and ``[B]`` auxiliary advantages. Zero
    masks remove ineligible regions. The caller applies loss coefficients.
    Only ``new_tokens`` participates in the gradient graph. ``diagnostics``
    receives detached per-region ratios, losses and eligibility for reporting.
    """
    if new_tokens.ndim != 2 or not new_tokens.numel() or old_tokens.shape != new_tokens.shape:
        raise ValueError("Expected identical nonempty target token log-density tensors [B, T]")
    batch, tokens = new_tokens.shape
    if (masks.ndim != 3 or masks.shape[0] != batch or masks.shape[2] != tokens
            or advantages.shape != masks.shape[:2] or global_adv.shape != (batch,)):
        raise ValueError("Expected aligned masks [B, R, T] and advantages [B, R] and [B]")
    if not 0 < cfg.clip < 1 or type(update_index) is not int or update_index < 0:
        raise ValueError("Invalid PPO clipping bound or update index")

    dtype = torch.float64 if new_tokens.dtype == torch.float64 else torch.float32
    device = new_tokens.device
    delta = new_tokens.to(dtype) - old_tokens.detach().to(device=device, dtype=dtype)
    masks = masks.detach().to(device=device, dtype=dtype)
    advantages = advantages.detach().to(device=device, dtype=dtype)
    global_adv = global_adv.detach().to(device=device, dtype=dtype)
    if not delta.isfinite().all():
        raise ValueError("Non-finite target log-ratio")
    if not ((0 <= masks) & (masks <= 1)).all():
        raise ValueError("Target token masks must lie in [0, 1]")
    if not advantages.isfinite().all() or not global_adv.isfinite().all():
        raise ValueError("PPO advantages must be finite")

    blocked = torch.zeros_like(advantages, dtype=torch.bool)
    if severe_regions is not None:
        if severe_regions.shape != advantages.shape or severe_regions.dtype != torch.bool:
            raise ValueError("Invalid severe region flags")
        blocked = severe_regions.to(device)
    protected = (blocked[:, :, None] & (masks > 0)).any(dim=1)
    if severe_tokens is not None:
        if severe_tokens.shape != delta.shape or severe_tokens.dtype != torch.bool:
            raise ValueError("Invalid severe token flags")
        protected = protected | severe_tokens.to(device)

    alpha = spatialflow_alpha(cfg, update_index) if cfg.region_objective == "spatialflow_paper" else 1.
    # Once local rewards are active, exclude opposing global credit from both PPO paths.
    # A severe token always remains eligible for a negative global update.
    conflict = torch.zeros_like(blocked)
    global_delta = delta
    if cfg.preserve_local_direction and alpha > 0:
        conflict = (advantages * global_adv[:, None] < 0) & ~blocked & (masks > 0).any(-1)
        withheld = (conflict[:, :, None] & (masks > 0)).any(1) & ~protected
        # Keep the original denominator so outside tokens do not inherit more weight.
        global_delta = delta.masked_fill(withheld, 0.)

    # A shared location cannot move in opposite directions. Exclude it from
    # both ratio pools and the slot credit, keeping the original denominators.
    disputed = torch.zeros_like(protected)
    credit_masks = masks
    if cfg.neutralize_overlap and alpha > 0:
        signed = torch.where(conflict, alpha * advantages,
                             (1 - alpha) * global_adv[:, None] + alpha * advantages)
        support = masks > 0
        pos = (support & ((signed > 0) & ~blocked)[:, :, None]).any(1)
        neg = (support & (signed < 0)[:, :, None]).any(1)
        disputed = pos & neg & ~protected
        # A positive neighbor must not pool a protected slot's negative loss
        # back through the neighbor's entire ratio (e.g. a hand across a face).
        credit_masks = masks.masked_fill(disputed[:, None, :] |
            (protected[:, None, :] & (signed >= 0)[:, :, None] & ~blocked[:, :, None]), 0.)
        global_delta = global_delta.masked_fill(disputed, 0.)
        delta = delta.masked_fill(disputed, 0.)

    # Separate pooling for positive credit.
    areas = masks.sum(-1)
    safe_masks = masks.masked_fill(protected[:, None, :], 0.)
    safe_area = safe_masks.sum(-1)
    full = global_delta.mean(-1)
    safe = _divide_nonempty(global_delta.masked_fill(protected, 0.).sum(-1), (~protected).sum(-1))
    global_ratio = torch.where(global_adv > 0, safe, full).clamp(-20, 20).exp()
    global_terms = _clipped_policy(global_ratio, global_adv, cfg.clip)
    global_terms = global_terms.masked_fill((global_adv > 0) & protected.all(-1), 0.)
    if cfg.localize_rewards:
        negative_delta = _divide_nonempty((masks * delta[:, None, :]).sum(-1), areas)
        positive_delta = _divide_nonempty((safe_masks * delta[:, None, :]).sum(-1), safe_area)
    else:
        # Matched nonspatial control: change only the log-ratio support.
        negative_delta = full[:, None].expand_as(areas)
        positive_delta = safe[:, None].expand_as(areas)
    negative_ratios = negative_delta.clamp(-20, 20).exp()
    positive_ratios = positive_delta.clamp(-20, 20).exp()
    present = areas > 0
    mixed = (1 - alpha) * global_adv[:, None] + alpha * advantages
    mixed = torch.where(conflict, alpha * advantages, mixed)
    suppressed = (blocked | (safe_area == 0)) & (mixed > 0)
    mixed = mixed.masked_fill(suppressed, 0.)
    if cfg.severe_mix == "preserve_negative":
        negative = alpha * advantages.clamp_max(0) + (1 - alpha) * global_adv[:, None].clamp_max(0)
        mixed = torch.where(blocked, negative, mixed)
    elif cfg.severe_mix != "clip":
        raise ValueError("Unknown severe credit mixing rule")
    weights = None
    cost_mask = torch.zeros_like(present)
    if cfg.category_weights is not None:
        from .category_credit import category_weights, key
        weights = category_weights(areas, region_ids, cfg)
        cost_mask = present & torch.tensor([key(n)[1] == "anatomy" for n in region_ids],
                                          dtype=torch.bool, device=device)[None, :]
        if (cost_mask & (~blocked | (advantages != -1))).any():
            raise ValueError("Anatomy cost requires a confirmed local defect")
        # No global mixing, relative ranking or positive control term for anatomy.
        mixed = mixed.masked_fill(cost_mask, -1.)
    region_ratios = torch.where(mixed > 0, positive_ratios, negative_ratios)
    raw = _clipped_policy(negative_ratios, advantages, cfg.clip) * present
    if weights is not None:
        # Keep independent ROI ratios: cross-category slot averaging would change the budgets.
        contributions = weights * _clipped_policy(region_ratios, mixed, cfg.clip)
    elif cfg.region_objective == "region_proxy":
        terms = _clipped_policy(region_ratios, mixed, cfg.clip) * present
        contributions = _divide_nonempty(terms, present.sum(dim=-1, keepdim=True))
    elif cfg.region_objective == "spatialflow_paper":
        contributions = _paper_contributions(negative_ratios, positive_ratios, protected, mixed, areas, credit_masks, cfg)
    else:
        raise ValueError(f"Unknown region objective: {cfg.region_objective}")
    region_loss = contributions.sum(dim=-1).mean()
    if live_terms is not None:
        live_terms["global_ratio"] = global_ratio
        live_terms["contributions"] = contributions
    if diagnostics is not None:
        if weights is not None:
            diagnostics.update(region_weights=weights.detach(),
                               anatomy_cost=(contributions * cost_mask).sum(-1).detach())
        diagnostics.update(
            mixed_advantages=mixed.detach(), local_conflicts=conflict.detach(),
            disputed_tokens=disputed.sum(-1),
            effective_areas=credit_masks.sum(-1),
            post_mix_suppressed=(suppressed & present).detach(),
            protected_token_counts=protected.sum(-1), positive_ratios=positive_ratios.detach(),
            negative_ratios=negative_ratios.detach(), region_ratios=region_ratios.detach(), raw_region_losses=raw.detach(),
            region_losses=contributions.detach(), region_areas=areas.detach(),
            alpha=spatialflow_alpha(cfg, update_index) if cfg.region_objective == "spatialflow_paper" else None,
            region_present=present.detach(), global_losses=global_terms.detach(),
        )
    return region_loss, global_terms.mean()


def gaussian_reference_kl(
    mean: torch.Tensor, reference_mean: torch.Tensor, variance: float | torch.Tensor,
) -> torch.Tensor:
    """Exact same-variance Gaussian KL scaled by target tokens and latent width.

    The joint KL sums the per-channel terms. Dividing by channel count and
    averaging over samples and tokens matches the training loss convention.
    """
    if mean.shape != reference_mean.shape or mean.ndim < 2 or not mean.numel():
        raise ValueError("Expected identical nonempty current and reference latent means")
    dtype = torch.float64 if mean.dtype == torch.float64 else torch.float32
    var = torch.as_tensor(variance, dtype=dtype, device=mean.device).detach()
    if var.ndim != 0 or not (var.isfinite() & (var > 0)):
        raise ValueError("Reference KL requires a positive finite shared variance")
    difference = mean.to(dtype) - reference_mean.detach().to(device=mean.device, dtype=dtype)
    per_token_kl = (difference.square() / (2 * var)).sum(dim=-1)
    loss = per_token_kl.mean() / mean.shape[-1]
    if not loss.isfinite():
        raise ValueError("Non-finite Gaussian reference KL")
    return loss
