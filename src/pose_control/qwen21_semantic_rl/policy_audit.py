"""Read-only drift diagnostics on fixed old-policy samples, independent of reference KL."""

from statistics import mean

import torch

from .spatial_loss import gaussian_reference_kl


def measure_shift(new, old, new_mean, old_mean, variance, masks, names, clip):
    if new.shape != old.shape or new.shape != (1, masks.shape[1]) or len(names) != len(masks):
        raise ValueError("Unaligned post-update log probabilities")
    delta = (new.double() - old.double()).flatten()
    ratios = delta.exp()
    if not torch.isfinite(ratios).all() or not torch.isfinite(delta).all():
        raise RuntimeError("Nonfinite post-update likelihood ratio")
    kl = gaussian_reference_kl(new_mean, old_mean, variance)
    if not torch.isfinite(kl):
        raise RuntimeError("Nonfinite post-update KL")
    regions = {}
    for name, mask in zip(names, masks, strict=True):
        area = mask.double().sum()
        if area > 0:
            change = (mask * delta).sum() / area
            regions[name] = dict(
                mean_log_prob_delta=float(change),
                ratio=float(change.exp()),
                clip_fraction=float((mask * ((ratios - 1).abs() > clip)).double().sum() / area),
            )
    quantiles = torch.quantile(ratios, ratios.new_tensor([0.05, 0.5, 0.95]))
    return dict(
        kl=float(kl),
        tokens=delta.numel(),
        mean_log_prob_delta=float(delta.mean()),
        sequence_ratio=float(delta.mean().exp()),
        token_ratio_mean=float(ratios.mean()),
        token_ratio_min=float(ratios.min()),
        token_ratio_max=float(ratios.max()),
        token_ratio_quantiles=dict(zip(("p05", "p50", "p95"), quantiles.tolist(), strict=True)),
        token_clip_fraction=float(((ratios - 1).abs() > clip).double().mean()),
        regions=regions,
    )


def summarize(records, policy, clip):
    if not records:
        raise ValueError("Empty post-update audit")
    pooled = [region["ratio"] for r in records for region in r["regions"].values()]
    return dict(
        rollout_policy=policy,
        clip=clip,
        sequence_clip_fraction=mean(abs(r["sequence_ratio"] - 1) > clip for r in records),
        regional_clip_fraction=mean(abs(r - 1) > clip for r in pooled) if pooled else None,
        transitions=len(records),
        mean_kl=mean(r["kl"] for r in records),
        token_clip_fraction=sum(r["tokens"] * r["token_clip_fraction"] for r in records)
        / sum(r["tokens"] for r in records),
        records=records,
    )
