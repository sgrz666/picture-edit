"""Audit old-policy samples and optionally reject an excessive AdamW proposal."""

from statistics import mean
import math
from copy import deepcopy

import torch

from .spatial_loss import gaussian_reference_kl


def validate_limits(cfg):
    limits = cfg.trust_limits
    if (
        not isinstance(limits, dict)
        or not {"max_kl", "lr_factor"} <= limits.keys()
        or set(limits) - {"max_kl", "lr_factor", "max_ratio_fold", "max_clip_fraction", "max_kl_by_step"}
        or any(type(v) not in (int, float) or not math.isfinite(v)
               for k, v in limits.items() if k != "max_kl_by_step")
        or limits["max_kl"] <= 0
        or not 0 < limits["lr_factor"] < 1
        or limits.get("max_ratio_fold", 1) < 1
        or not 0 <= limits.get("max_clip_fraction", 1) <= 1
        or cfg.post_update_samples != cfg.group_size
        or cfg.replay_epochs != 1
    ):
        raise ValueError("Trust limits require explicit KL and LR factor, full audit and one replay")
    if "max_kl_by_step" in limits:
        caps = limits["max_kl_by_step"]
        if (cfg.sde_mode != "cycle" or not isinstance(caps, dict) or not caps
                or set(caps) != set(map(str, cfg.sde_steps))
                or any(type(v) not in (float, int) or not 0 < v <= limits["max_kl"] for v in caps.values())):
            raise ValueError("Each SDE step needs a positive KL limit within the absolute ceiling")


def _cpu_snapshot(value):
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {k: _cpu_snapshot(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_cpu_snapshot(v) for v in value]
    return deepcopy(value)


def guarded_step(optimizer, active, cfg, audit):
    """Run a single tentative AdamW update and restore moments and parameters on rejection."""
    validate_limits(cfg)
    limits = cfg.trust_limits
    parameters = [_cpu_snapshot(p) for p in active]
    state = _cpu_snapshot(optimizer.state_dict())

    def restore():
        with torch.no_grad():
            for param, old in zip(active, parameters, strict=True):
                param.copy_(old)
        optimizer.load_state_dict(state)
        optimizer.zero_grad(set_to_none=True)

    reasons = set()
    try:
        optimizer.step()
        if not all(p.isfinite().all() for p in active) or not all(
            t.isfinite().all()
            for state_row in optimizer.state.values()
            for t in state_row.values()
            if torch.is_tensor(t)
        ):
            raise RuntimeError("Nonfinite proposed weights")
        report = audit()
        if not report["records"]:
            raise RuntimeError("Incomplete trust audit")
        if "max_kl_by_step" in limits:
            expected = {(b, i) for b in range(cfg.groups_per_update) for i in range(cfg.group_size)}
            observed = {(r.get("batch"), r.get("candidate")) for r in report["records"]}
            if (observed != expected or len(report["records"]) != len(expected)
                    or any(type(r.get(k)) is not int for r in report["records"] for k in ("batch", "candidate"))):
                raise RuntimeError("Incomplete or duplicated per-step candidate audit")
            if any(len({r.get("step") for r in report["records"] if r["batch"] == b}) != 1
                   for b in range(cfg.groups_per_update)):
                raise RuntimeError("Inconsistent SDE step within group")
        for row in report["records"]:
            ratios = [
                row["token_ratio_min"],
                row["token_ratio_max"],
                row["sequence_ratio"],
                *(r["ratio"] for r in row["regions"].values()),
            ]
            if not all(math.isfinite(v) for v in (*ratios, row["kl"], row["token_clip_fraction"])):
                raise RuntimeError("Nonfinite trust audit")
            if row["kl"] < 0 or not 0 <= row["token_clip_fraction"] <= 1 or min(ratios) <= 0:
                raise RuntimeError("Invalid trust audit range")
            cap = limits["max_kl"]
            if "max_kl_by_step" in limits:
                if type(row.get("step")) is not int or str(row["step"]) not in limits["max_kl_by_step"]:
                    raise RuntimeError("Trust audit has an uncalibrated SDE step")
                cap = limits["max_kl_by_step"][str(row["step"])]
                row["kl_limit"] = cap
            if row["kl"] > cap:
                reasons.add("kl")
            if row["token_clip_fraction"] > limits.get("max_clip_fraction", 1):
                reasons.add("clip_fraction")
            fold = limits.get("max_ratio_fold")
            if fold and (max(ratios) > fold or min(ratios) < 1 / fold):
                reasons.add("ratio")
    except BaseException:
        restore()
        raise
    if reasons:
        restore()
        for group in optimizer.param_groups:
            group["lr"] *= limits["lr_factor"]
    return dict(
        accepted=not reasons,
        rejected_by=sorted(reasons),
        post_update=report,
        learning_rates=[g["lr"] for g in optimizer.param_groups],
    )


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
