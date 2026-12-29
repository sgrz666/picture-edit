"""Bind already-scored local advantages to freshly sampled NFT candidates.

The caller owns evaluator provenance, target eligibility and reward normalization.
Never re-standardize or collapse the region axis when preparing a spatial step.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
from itertools import combinations

import torch

from .face_hand_credit import allocate


_SLOTS = {"p1_p2:interaction", "scene:background"} | {
    f"{owner}:{part}" for owner in ("p1", "p2")
    for part in ("face", "left_hand", "right_hand", "body", "body_defect")
}
_WEAK_THRESHOLD = .05  # Diagnostics only, applied to absolute post-gate advantages.


@dataclass(frozen=True)
class RegionScores:
    seeds: tuple[int, ...]
    region_ids: tuple[str, ...]
    masks: torch.Tensor  # [candidate, region, packed target token]
    advantages: torch.Tensor  # [candidate, region], already gated by the scorer
    protected: torch.Tensor | None = None  # [candidate, token], forbid positive credit
    severe_candidates: Mapping[int, tuple[str, ...]] | None = None
    # Geometry before variance/rank gating. Never used to activate a local loss.
    ungated_masks: torch.Tensor | None = None
    # Pre-eligibility candidate geometry reservation [G, R, T]. Only restricts joint global loss;
    # never activates local scores, weights, or negative penalties.
    reserved_masks: torch.Tensor | None = None
    # Unresolved person-count disputes bound by candidate seed (v2). Clamps positive global
    # advantages to min(a, 0) in joint arms D/E/F without recentering or altering D vs E anomaly_guard.
    pending_count_candidates: Mapping[int, tuple[str, ...]] | None = None


@dataclass(frozen=True)
class JointScores:
    """One scoring pass produces both channels, bound to the same candidate seeds."""
    global_scores: Mapping[int, float]
    regions: RegionScores
    severe_candidates: Mapping[int, tuple[str, ...]] | None = None
    pending_count_candidates: Mapping[int, tuple[str, ...]] | None = None


@dataclass(frozen=True)
class PreparedRegions:
    masks: torch.Tensor
    weights: torch.Tensor
    advantages: torch.Tensor
    region_ids: tuple[str, ...]
    diagnostics: dict
    reserved: torch.Tensor  # union before conflict removal, including protected tokens


def _check_seeds(seeds):
    if (not isinstance(seeds, tuple) or len(seeds) < 2
            or any(type(s) is not int or not 0 <= s < 2**64 for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Expected a group of unique integer candidate seeds")


def _tensor(value, shape, name, *, binary=False, unit=False):
    if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
            or value.shape != shape):
        raise ValueError(f"Expected {name} shaped {shape}")
    if binary:
        if value.dtype != torch.bool:
            raise ValueError(f"{name} must be boolean")
        return value.detach().cpu()
    if not (value.is_floating_point() or (unit and value.dtype == torch.bool)):
        raise ValueError(f"Expected real-valued {name}")
    if unit and not ((value >= 0) & (value <= 1)).all():
        raise ValueError(f"Expected {name} in [0, 1]")
    value = value.detach().to(device="cpu", dtype=torch.float32)
    if not value.isfinite().all():
        raise ValueError(f"Nonfinite {name}")
    return value


def normalize_severe_candidates(
    severe: Mapping[int, tuple[str, ...]] | None,
    seeds: tuple[int, ...],
) -> dict[int, tuple[str, ...]]:
    """Validate and canonicalize seed -> non-empty severe defect reason tuples."""
    if not severe:
        return {}
    if not isinstance(severe, Mapping):
        raise ValueError("severe_candidates must be a mapping from candidate seed to reasons")
    seed_set = set(seeds)
    normalized: dict[int, tuple[str, ...]] = {}
    for key, reasons in severe.items():
        if type(key) is not int or key not in seed_set:
            raise ValueError("severe_candidates contains unknown or non-integer seed")
        if isinstance(reasons, (str, bytes)) or not hasattr(reasons, "__iter__"):
            raise ValueError("severe_candidates reasons must be a nonempty sequence of strings")
        items = tuple(reasons)
        if not items or any(not isinstance(r, str) or not r.strip() for r in items):
            raise ValueError("severe_candidates reasons must be nonempty strings")
        normalized[key] = items
    return normalized


def truncate_severe_advantages(
    global_adv: torch.Tensor,
    severe_by_group: list[dict[int, tuple[str, ...]]],
    seeds_by_group: list[tuple[int, ...]],
) -> tuple[torch.Tensor, dict]:
    """Post-normalization positive-advantage truncation on global advantages without recentering."""
    gated = global_adv.clone()
    events = []
    suppressed_mass = 0.0
    total_flagged = 0
    for i, (severe_map, seeds) in enumerate(zip(severe_by_group, seeds_by_group, strict=True)):
        for j, seed in enumerate(seeds):
            if seed in severe_map:
                total_flagged += 1
                before = float(gated[i, j].item())
                after = min(before, 0.0)
                if before > 0.0:
                    gated[i, j] = 0.0
                    suppressed_mass += before
                events.append({
                    "group": i,
                    "candidate": j,
                    "seed": seed,
                    "before": before,
                    "after": after,
                    "truncated": before > 0.0,
                    "reasons": list(severe_map[seed]),
                })
    return gated, {
        "flagged_candidates": total_flagged,
        "truncated_candidates": sum(1 for e in events if e["truncated"]),
        "suppressed_positive_mass": suppressed_mass,
        "events": events,
    }


def _diagnostics(ids, raw_masks, allocated_masks, weights, advantages, valid, protected, reserved,
                 *, severe_truncation=None, cand_reserved=None, base_reserved=None):
    """Report only processed signals, conditional on surviving allocation.

    Cancellation is the absolute mass lost *if* the active, weighted advantages
    were summed to a scalar within each candidate. It is not gradient cancellation.
    """
    active = weights > 0
    credit = advantages.double() * weights.double()
    good = active.any(1)
    mixed = (credit > 0).any(1) & (credit < 0).any(1)
    mass = credit.abs().sum()
    cancellation = (1 - credit.sum(1).abs().sum() / mass).clamp(0, 1)
    weak = active & (advantages.abs() <= _WEAK_THRESHOLD)
    opposed = torch.zeros_like(good)
    by_region, pairs = {}, []
    low_variance_regions = []
    valid_d = valid.double()
    valid_mass = float(valid_d.sum().clamp_min(1e-8))
    by_region_coverage = {}
    for i, name in enumerate(ids):
        if name.endswith(":face"):
            owner = name.split(":")[0]
            for j, other in enumerate(ids):
                if other in (f"{owner}:left_hand", f"{owner}:right_hand"):
                    opposed |= credit[:, i] * credit[:, j] < 0
        values = advantages[active[:, i], i].double()
        std_val = float(values.std(correction=0)) if len(values) >= 2 else None
        is_low_var = std_val is None or std_val < _WEAK_THRESHOLD
        if is_low_var:
            low_variance_regions.append(name)
        raw_cov = float(((raw_masks[:, i].double() * valid_d[None]).sum(-1) / valid_mass).mean())
        alloc_cov = float(((allocated_masks[:, i].double() * valid_d[None]).sum(-1) / valid_mass).mean())
        by_region_coverage[name] = {"raw": raw_cov, "allocated": alloc_cov}
        by_region[name] = {
            "active": len(values),
            "inactive": int(len(weights) - len(values)),
            "weak": int(weak[:, i].sum()),
            "std": std_val,
            "low_variance": is_low_var,
            "coverage": alloc_cov,
        }
    for i, j in combinations(range(len(ids)), 2):
        joint = active[:, i] & active[:, j]
        n = int(joint.sum())
        if not n:
            continue
        pearson = None
        if n >= 2:
            x, y = advantages[joint][:, [i, j]].double().T
            x, y = x - x.mean(), y - y.mean()
            denominator = x.norm() * y.norm()
            if denominator > 0:
                pearson = float((x.dot(y) / denominator).clamp(-1, 1))
        pairs.append(dict(slots=[ids[i], ids[j]], joint_active=n, pearson=pearson))

    local_idx = [i for i, name in enumerate(ids) if name.endswith((":face", "_hand", ":interaction"))]
    union_local = (raw_masks[:, local_idx] > 0).any(1).double() if local_idx else torch.zeros(len(weights), len(valid), dtype=torch.float64)
    active_union = allocated_masks.amax(1).double()
    raw_pos = ((advantages > 0).unsqueeze(-1) & (raw_masks > 0)).any(1)
    raw_neg = ((advantages < 0).unsqueeze(-1) & (raw_masks > 0)).any(1)
    conflict = (raw_pos & raw_neg).double()
    prot_rate = float(((protected.double() * valid_d[None]).sum(-1) / valid_mass).mean()) if protected is not None else 0.0
    cand_res_union = (
        (cand_reserved[:, local_idx] > 0).any(1)
        if cand_reserved is not None and local_idx
        else torch.zeros(len(weights), len(valid), dtype=torch.bool)
    )
    extra_reserved = (
        reserved & (~base_reserved)
        if base_reserved is not None
        else torch.zeros_like(reserved)
    )
    low_var_reserved = [
        name for name in low_variance_regions
        if name.endswith((":face", "_hand", ":interaction"))
        and bool(
            (raw_masks[:, ids.index(name)] > 0).any()
            or (cand_reserved is not None and (cand_reserved[:, ids.index(name)] > 0).any())
        )
    ]
    outside_valid = (~reserved) & (valid > 0)[None]
    all_canvas_reserved = int((~outside_valid.any(1)).sum().item())
    total_slots = int(len(weights) * len(ids))
    active_slots = int(active.sum())
    inactive_slots = total_slots - active_slots
    return {
        "basis": "active_post_gate_advantages_before_nft_clip",
        "candidates": len(weights),
        "active_candidates": int(good.sum()),
        "inactive_candidates": int(len(weights) - int(good.sum())),
        "total_slots": total_slots,
        "active_slots": active_slots,
        "inactive_slots": inactive_slots,
        "invalid_or_inactive_slot_rate": float(inactive_slots / total_slots) if total_slots else 0.0,
        "weak_threshold": _WEAK_THRESHOLD,
        "weak_slots": int(weak.sum()),
        "low_variance_regions": low_variance_regions,
        "low_variance_region_rate": float(len(low_variance_regions) / len(ids)) if ids else 0.0,
        "low_variance_reserved_regions": low_var_reserved,
        "all_canvas_reserved_candidates": all_canvas_reserved,
        "mixed_sign_candidates": int(mixed.sum()),
        "same_person_face_hand_opposed": int(opposed.sum()),
        "cancellation_ratio": float(cancellation),
        "coverage": {
            "valid_tokens": float(valid_d.sum()),
            "union_local_coverage": float(((union_local * valid_d[None]).sum(-1) / valid_mass).mean()),
            "active_support_coverage": float(((active_union * valid_d[None]).sum(-1) / valid_mass).mean()),
            "conflict_token_rate": float(((conflict * valid_d[None]).sum(-1) / valid_mass).mean()),
            "protected_token_rate": prot_rate,
            "reserved_coverage": float(((reserved.double() * valid_d[None]).sum(-1) / valid_mass).mean()),
            "candidate_geometry_reserved_coverage": float(((cand_res_union.double() * valid_d[None]).sum(-1) / valid_mass).mean()),
            "extra_reserved_tokens": int((extra_reserved & (valid > 0)[None]).sum().item()),
            "outside_coverage": float((((~reserved) * valid_d[None]).sum(-1) / valid_mass).mean()),
            "by_region": by_region_coverage,
        },
        "severe_truncation": severe_truncation or {"flagged_candidates": 0, "truncated_slots": 0, "suppressed_positive_mass": 0.0},
        "by_region": by_region,
        "paired_advantages": pairs,
    }


def prepare_regions(scores: RegionScores, seeds: tuple[int, ...], valid: torch.Tensor,
                    arm: str, *, anomaly_guard: bool = False,
                    severe_override: Mapping[int, tuple[str, ...]] | None = None) -> PreparedRegions:
    """Restore rollout order, isolate local signs and compute one budget per candidate.

    Inactive candidates keep zero slot weights. A fully inactive group must not
    advance the optimizer on reference preservation alone. Fractional coverage
    is consumed once by spatial_nft_loss, not folded into the raw mask here.
    """
    if not isinstance(scores, RegionScores) or arm not in ("B", "C", "D", "E"):
        raise ValueError("Expected RegionScores for spatial NFT arm B, C, D or E")
    _check_seeds(seeds)
    _check_seeds(scores.seeds)
    if set(scores.seeds) != set(seeds):
        raise ValueError("Region score seeds do not match the fresh rollout group")
    ids = scores.region_ids
    if (not isinstance(ids, tuple) or not ids
            or any(not isinstance(name, str) or name not in _SLOTS for name in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Unknown or repeated spatial region IDs")
    if not isinstance(valid, torch.Tensor) or valid.ndim != 1 or not valid.numel():
        raise ValueError("Expected a nonempty packed target coverage vector")
    g, r, t = len(seeds), len(ids), valid.numel()
    valid = _tensor(valid, (t,), "target coverage", unit=True)
    if not valid.any():
        raise ValueError("Empty valid canvas")
    positions = {s: i for i, s in enumerate(scores.seeds)}
    order = [positions[s] for s in seeds]
    eligible = _tensor(scores.masks, (g, r, t), "region masks", unit=True)[order]
    raw_masks = eligible
    if scores.ungated_masks is not None:
        original = _tensor(scores.ungated_masks, (g, r, t), "ungated masks", unit=True)[order]
        # Fallback/localization can add support. Reserve both geometries.
        raw_masks = torch.maximum(original, eligible)
    cand_reserved = None
    if scores.reserved_masks is not None:
        cand_reserved = _tensor(scores.reserved_masks, (g, r, t), "reserved masks", unit=True)[order]
    adv = _tensor(scores.advantages, (g, r), "region advantages")[order]
    protected = None
    if scores.protected is not None:
        protected = _tensor(scores.protected, (g, t), "protected tokens", binary=True)[order]
    severe_map = normalize_severe_candidates(
        severe_override if severe_override is not None else scores.severe_candidates, seeds,
    )
    severe_truncation = {"flagged_candidates": len(severe_map), "truncated_slots": 0, "suppressed_positive_mass": 0.0}
    if anomaly_guard and severe_map:
        severe_rows = torch.tensor([s in severe_map for s in seeds], dtype=torch.bool)
        suppressed = adv[severe_rows].clamp_min(0.0)
        severe_truncation["truncated_slots"] = int((suppressed > 0).sum().item())
        severe_truncation["suppressed_positive_mass"] = float(suppressed.double().sum().item())
        adv = torch.where(severe_rows[:, None], adv.clamp_max(0.0), adv)
    local = [i for i, name in enumerate(ids) if name.endswith((":face", "_hand", ":interaction"))]
    base_reserved = (raw_masks[:, local] > 0).any(1) if local else torch.zeros((g, t), dtype=torch.bool)
    if protected is not None:
        base_reserved = base_reserved | protected
    # Union: pre-eligibility candidate geometry | raw/ungated/conflict local regions | protected tokens.
    reserved = base_reserved.clone()
    if cand_reserved is not None and local:
        reserved = reserved | (cand_reserved[:, local] > 0).any(1)
    # Allocation consumes ONLY learnable `eligible` masks; `cand_reserved` never adds local weights or penalties.
    masks, weights = allocate(ids, eligible, adv, arm, protected=protected, valid=valid,
                              allow_interaction_only=False)
    if not weights.any():
        raise ValueError("No active local signal in the spatial NFT group")
    diag = _diagnostics(ids, raw_masks, masks, weights, adv, valid, protected, reserved,
                        severe_truncation=severe_truncation, cand_reserved=cand_reserved,
                        base_reserved=base_reserved)
    return PreparedRegions(masks, weights, adv, ids, diag, reserved)
