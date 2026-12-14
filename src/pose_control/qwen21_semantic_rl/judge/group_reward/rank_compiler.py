"""Ranking Reward Compiler and safe Score + Rank advantage fusion."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch

from ...advantage import regional_advantages
from .score_compiler import VALID_SCORE_MODES


def compile_ranking_dimension(
    ranking_entry: Mapping[str, Any],
    candidate_ids: Sequence[str],
) -> dict[str, Any]:
    """Compile one tie-aware ranking dimension into [0, 1] preference rewards.

    For m >= 2 evaluable candidates:
      rank_reward = 1 - (average_rank - 1) / (m - 1)
    For m < 2:
      rank_reward = None (no valid ranking advantage)
    When all m candidates tie in a single group, every valid candidate receives 0.5
    so group-centered rank advantage is identically 0.
    """
    expected_set = set(candidate_ids)
    rank_groups: list[list[str]] = [list(g) for g in ranking_entry["rank_groups"]]
    excluded: list[str] = list(ranking_entry["excluded"])

    flat_ranked = [cid for grp in rank_groups for cid in grp]
    combined = flat_ranked + excluded
    if len(combined) != len(candidate_ids) or set(combined) != expected_set:
        raise ValueError(f"Ranking dimension {ranking_entry['dimension']!r} does not partition all candidates")

    m = len(flat_ranked)
    avg_ranks: dict[str, float | None] = {cid: None for cid in candidate_ids}
    rank_rewards: dict[str, float | None] = {cid: None for cid in candidate_ids}

    pos = 1
    for grp in rank_groups:
        if not grp:
            raise ValueError(f"Empty tie group in ranking {ranking_entry['dimension']!r}")
        g = len(grp)
        avg_r = pos + (g - 1) / 2.0
        reward = None if m < 2 else 1.0 - (avg_r - 1.0) / (m - 1.0)
        for cid in grp:
            avg_ranks[cid] = avg_r
            rank_rewards[cid] = reward
        pos += g

    all_tied = (m >= 2 and len(rank_groups) == 1)
    return {
        "dimension": ranking_entry["dimension"],
        "valid_count": m,
        "all_tied": all_tied,
        "rank_groups": rank_groups,
        "excluded": excluded,
        "average_ranks": avg_ranks,
        "rank_rewards": rank_rewards,
        "evidence": ranking_entry["evidence"],
    }


def compile_group_rankings(
    validated_response: Mapping[str, Any],
    candidate_ids: Sequence[str],
) -> dict[str, Any]:
    """Compile every ranking dimension in a validated group response."""
    dimensions: dict[str, dict[str, Any]] = {}
    for entry in validated_response["rankings"]:
        compiled = compile_ranking_dimension(entry, candidate_ids)
        dimensions[compiled["dimension"]] = compiled
    return {
        "schema": "group_rankings_compiled_v1",
        "group_id": validated_response["group_id"],
        "candidate_ids": list(candidate_ids),
        "dimensions": dimensions,
    }


def rank_reward_tensor_for_regions(
    compiled_rankings: Mapping[str, Any],
    region_ids: Sequence[str],
    candidate_order_cids: Sequence[str],
) -> torch.Tensor:
    """Build a [G, R] float32 tensor of [0, 1] rank rewards aligned to candidate_order_cids and region_ids.

    Regions without a corresponding ranking dimension (e.g. scene:background or body controls
    not matched to a per-person ranking) receive NaN so they never fabricate rank credit.
    """
    dims = compiled_rankings["dimensions"]
    g = len(candidate_order_cids)
    r = len(region_ids)
    out = torch.full((g, r), math.nan, dtype=torch.float32)

    for j, rid in enumerate(region_ids):
        base_rid = rid.removesuffix("_defect")
        dim_entry = dims.get(base_rid)
        if dim_entry is None and base_rid.endswith(":interaction"):
            dim_entry = dims.get("interaction")
        if dim_entry is None:
            continue
        rewards_map = dim_entry["rank_rewards"]
        for i, cid in enumerate(candidate_order_cids):
            val = rewards_map.get(cid)
            if val is not None and math.isfinite(val):
                out[i, j] = float(val)
    return out


def fuse_score_and_rank_advantages(
    score_rewards: torch.Tensor,
    rank_rewards: torch.Tensor | None,
    *,
    score_mode: str = "expected",
    lambda_rank: float = 0.0,
    min_valid: int = 4,
    std_floor: float = 0.05,
    severe_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute regional advantages with optional safe Score + Rank fusion.

    Safety invariants preserved:
    1. Score and Rank operate on the EXACT SAME valid sample set when fused.
    2. Unevaluable (NaN) entries never participate in advantage normalization.
    3. All-tied / zero-variance rank dimensions produce identically 0 rank advantage.
    4. In `expected_rank` mode, if absolute scores have zero effective variance (`not score_active`),
       forced ranking CANNOT manufacture artificial gradient.
    5. Severe-defect suppression (`severe_mask & (A_final > 0) -> 0`) is ALWAYS re-applied
       AFTER score+rank fusion, so an all-severe group never receives positive credit from ranking.
    """
    if score_mode not in VALID_SCORE_MODES:
        raise ValueError(f"Unsupported score_mode: {score_mode!r}")
    if type(lambda_rank) not in (int, float) or not math.isfinite(lambda_rank) or not 0.0 <= float(lambda_rank) <= 1.0:
        raise ValueError(f"lambda_rank must lie in [0, 1], got {lambda_rank!r}")
    if severe_mask is not None and (severe_mask.shape != score_rewards.shape or severe_mask.dtype != torch.bool):
        raise ValueError("severe_mask must be a bool tensor matching score_rewards shape")

    a_score, score_stats = regional_advantages(score_rewards, min_valid=min_valid, std_floor=std_floor)

    rank_stats: dict[str, Any] | None = None
    a_rank = torch.zeros_like(a_score)

    if rank_rewards is not None:
        if rank_rewards.shape != score_rewards.shape:
            raise ValueError("rank_rewards must match score_rewards shape [G, R]")
        # Enforce identical valid sample set between Score and Rank.
        shared_valid = score_rewards.isfinite() & rank_rewards.isfinite()
        if score_mode == "expected_rank" and lambda_rank > 0:
            aligned_scores = torch.where(shared_valid, score_rewards, torch.full_like(score_rewards, math.nan))
            a_score, score_stats = regional_advantages(aligned_scores, min_valid=min_valid, std_floor=std_floor)
        aligned_rank = torch.where(shared_valid, rank_rewards, torch.full_like(rank_rewards, math.nan))
        a_rank, rank_stats = regional_advantages(aligned_rank, min_valid=min_valid, std_floor=std_floor)

    if score_mode in ("integer", "expected") or (score_mode == "expected_rank" and lambda_rank == 0.0):
        a_final = a_score.clone()
        active_regions = list(score_stats["active_regions"])
    elif score_mode == "rank":
        if rank_rewards is None or rank_stats is None:
            raise ValueError("score_mode='rank' requires compiled rank_rewards")
        a_final = a_rank.clone()
        active_regions = list(rank_stats["active_regions"])
    else:
        # expected_rank with lambda_rank > 0
        if rank_rewards is None or rank_stats is None:
            raise ValueError("score_mode='expected_rank' with lambda_rank > 0 requires compiled rank_rewards")
        score_active = torch.tensor(score_stats["active_regions"], dtype=torch.bool)
        rank_active = torch.tensor(rank_stats["active_regions"], dtype=torch.bool)
        # Never manufacture gradient from ranking when absolute scores have no effective variation.
        fused = torch.where(rank_active[None,:],
                            (1.0 - float(lambda_rank)) * a_score + float(lambda_rank) * a_rank, a_score)
        a_final = torch.where(score_active[None, :], fused, 0.0)
        active_regions = list(score_stats["active_regions"])

    post_fusion_suppressed = None
    if severe_mask is not None:
        post_fusion_suppressed = severe_mask & (a_final > 0)
        a_final = a_final.masked_fill(post_fusion_suppressed, 0.0)

    stats = {
        **score_stats,
        "active_regions": active_regions,
        "score_mode": score_mode,
        "lambda_rank": float(lambda_rank),
        "rank_statistics": rank_stats,
        "score_advantage": a_score.tolist(),
        "rank_advantage": a_rank.tolist(),
        "post_fusion_severe_suppressed": (
            post_fusion_suppressed.tolist() if post_fusion_suppressed is not None else None
        ),
    }
    return a_final, stats
