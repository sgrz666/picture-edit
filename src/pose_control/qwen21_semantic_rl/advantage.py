"""Separate region-wise group advantages from global GDPO rewards."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import torch

from ..qwen21_full.native_rl.objective import advantages as native_advantages


def regional_advantages(
    scores: torch.Tensor,
    *,
    min_valid: int = 4,
    std_floor: float = 0.05,
) -> tuple[torch.Tensor, dict]:
    """Standardize finite [0, 1] scores within each region of one rollout group.

    NaN marks an ineligible sample. The caller should zero its mask and use
    ``active_regions`` to zero whole columns that fail the count or variance
    gate. An exactly zero advantage by itself does not invalidate a mask.
    """
    if scores.ndim != 2 or not scores.is_floating_point():
        raise ValueError("Regional scores must be a floating point [G, R] tensor")
    if type(min_valid) is not int or min_valid < 1 or not math.isfinite(std_floor) or std_floor < 0:
        raise ValueError("Invalid regional advantage count or standard deviation floor")
    values = scores.detach().to(torch.float64)
    if ((values < 0) | (values > 1)).any():
        raise ValueError("Regional scores must be normalized to [0, 1] or marked NaN")
    valid = ~values.isnan()
    count = valid.sum(dim=0)
    denominator = count.clamp_min(1)
    mean = torch.where(valid, values, 0.0).sum(dim=0) / denominator
    centered = torch.where(valid, values - mean, 0.0)
    std = (centered.square().sum(dim=0) / denominator).sqrt()
    active = (count >= min_valid) & (std > std_floor)
    scale = torch.where(active, std, 1.0)
    result = torch.where(valid & active, (centered / scale).clamp(-5, 5), 0.0).float()

    counts = count.tolist()
    return result, {
        "active_regions": active.tolist(),
        "valid_counts": counts,
        "mean": [value if n else None for n, value in zip(counts, mean.tolist(), strict=True)],
        "std": [value if n else None for n, value in zip(counts, std.tolist(), strict=True)],
        "min_valid": min_valid,
        "std_floor": std_floor,
    }


def global_advantages(
    groups: Sequence[Sequence[dict[str, float | None]]],
    weights: Mapping[str, float],
    *,
    mode: str = "gdpo-guarded",
    std_floor: float = 0.001,
) -> tuple[torch.Tensor, dict]:
    """Apply Native RL aggregation to complete reward dimensions per group.

    An absent or non-finite observation drops that dimension for the whole
    group. An observed zero remains a score. Groups without a positively
    weighted complete dimension receive zero outside GDPO normalization.
    """
    if mode not in ("gdpo", "gdpo-guarded", "sum") or not math.isfinite(std_floor) or std_floor < 0:
        raise ValueError("Invalid global advantage mode or standard deviation floor")
    if any(not math.isfinite(weight) or weight < 0 for weight in weights.values()):
        raise ValueError("Global reward weights must be finite and nonnegative")
    size = len(groups[0]) if groups else 0
    if groups and (size < 2 or any(len(group) != size for group in groups)):
        raise ValueError("Global reward groups must have an equal size of at least two")

    result = torch.zeros(len(groups), size, dtype=torch.float32)
    candidates, native_indices, traces = [], [], []
    for index, group in enumerate(groups):
        complete, counts = {}, {}
        for name in weights:
            scores = [item.get(name) for item in group]
            finite = [score for score in scores if score is not None and math.isfinite(score)]
            counts[name] = len(finite)
            if len(finite) == size:
                complete[name] = finite
        traces.append({
            "valid_counts": counts,
            "dropped_dimensions": [name for name in weights if name not in complete],
            "active_dimensions": [],
            "guarded_dimensions": [],
            "dimensions": {name: {"applicable": name in complete} for name in weights},
        })
        if any(weights[name] > 0 for name in complete):
            candidates.append(complete)
            native_indices.append(index)

    diagnostics = {}
    if candidates:
        normalized, native_stats = native_advantages(
            candidates, weights, mode=mode, std_floor=std_floor, diagnostics=diagnostics,
        )
        for index, row, dimensions in zip(native_indices, normalized, native_stats, strict=True):
            active, guarded = [], []
            for name, info in dimensions.items():
                if info["applicable"] and weights[name] > 0:
                    selections = guarded if mode == "gdpo-guarded" and info["low_variance"] else active
                    selections.append(name)
            if active:
                result[index] = row
            traces[index].update(active_dimensions=active, guarded_dimensions=guarded, dimensions=dimensions)
    return result, {
        "mode": mode,
        "std_floor": std_floor,
        "groups": traces,
        "native_group_indices": native_indices,
        "native_diagnostics": diagnostics,
    }
