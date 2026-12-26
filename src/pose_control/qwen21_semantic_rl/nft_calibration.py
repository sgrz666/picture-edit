"""Training-side per-position velocity MSE calibration for DiffusionNFT & Spatial NFT.

Calibration strictly uses training-side samples (rejecting any validation or test IDs),
covers every reachable scheduler position (1..39 for stratified, 0..39 for uniform),
records per-position sample count, quantiles, derivation rule, applicable recipe, and SHA256,
and refuses to start on missing positions, signature mismatch, or placeholder flat limits.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
import json
import math
from pathlib import Path
from typing import Any

from .config import sha256_json
from .edit_nft import EditRecipe


CALIBRATION_SCHEMA = "nft_velocity_calibration_v1"


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("Cannot compute quantile of empty sequence")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def required_positions(time_sampling: str, steps: int = 40) -> list[int]:
    if time_sampling == "stratified":
        return list(range(1, steps))
    if time_sampling == "uniform":
        return list(range(0, steps))
    raise ValueError(f"Unsupported time_sampling: {time_sampling!r}")


def build_velocity_calibration(
    measurements_by_position: Mapping[int | str, Sequence[float]],
    *,
    recipe: EditRecipe,
    lora_rank: int,
    base_manifest_sha256: str,
    parent_lora_file_sha256: str,
    parent_lora_digest: str,
    training_pair_ids: Sequence[str],
    excluded_validation_ids: Sequence[str] = (),
    excluded_test_ids: Sequence[str] = (),
    p95_multiplier: float = 3.0,
    max_multiplier: float = 2.0,
    min_limit_floor: float = 1e-6,
    notes: str = "",
) -> dict[str, Any]:
    """Derive signed per-position velocity MSE limits exclusively from training-side measurements."""
    if not training_pair_ids:
        raise ValueError("Calibration requires nonempty training_pair_ids")
    train_set = set(training_pair_ids)
    leak_val = train_set & set(excluded_validation_ids)
    leak_test = train_set & set(excluded_test_ids)
    if leak_val or leak_test:
        raise ValueError(f"Calibration data leaked holdout samples: val={sorted(leak_val)}, test={sorted(leak_test)}")
    if not (math.isfinite(p95_multiplier) and p95_multiplier >= 1.0 and math.isfinite(max_multiplier) and max_multiplier >= 1.0):
        raise ValueError("Calibration multipliers must be finite and >= 1.0")

    req = required_positions(recipe.time_sampling, recipe.steps)
    norm_map: dict[int, list[float]] = {}
    for k, vals in measurements_by_position.items():
        idx = int(k)
        clean = [float(v) for v in vals]
        if not clean or any(not math.isfinite(v) or v < 0.0 for v in clean):
            raise ValueError(f"Invalid calibration MSE measurements at position {idx}")
        norm_map[idx] = sorted(clean)

    missing = [pos for pos in req if pos not in norm_map]
    if missing:
        raise ValueError(f"Calibration missing required reachable positions: {missing[:10]}")

    by_position: dict[str, dict[str, Any]] = {}
    limits_40: list[float] = []
    for pos in range(recipe.steps):
        if pos in norm_map:
            vals = norm_map[pos]
            p50 = _quantile(vals, 0.50)
            p95 = _quantile(vals, 0.95)
            vmax = vals[-1]
            limit = max(p95 * p95_multiplier, vmax * max_multiplier, min_limit_floor)
            by_position[str(pos)] = {
                "n": len(vals),
                "min": vals[0],
                "median": p50,
                "p95": p95,
                "max": vmax,
                "limit": limit,
            }
            limits_40.append(limit)
        else:
            # Position 0 is unreachable in stratified mode; store sentinel derived from position 1
            # while marking n=0 so uniform mode rejects it.
            ref_lim = by_position["1"]["limit"] if "1" in by_position else min_limit_floor
            limits_40.append(ref_lim)

    # Fix pos 0 sentinel if pos 0 was skipped before pos 1 was populated.
    if 0 not in norm_map and "1" in by_position:
        limits_40[0] = by_position["1"]["limit"]

    payload: dict[str, Any] = {
        "schema": CALIBRATION_SCHEMA,
        "source_split": "train_only",
        "base_manifest_sha256": base_manifest_sha256,
        "parent_lora_file_sha256": parent_lora_file_sha256,
        "parent_lora_digest": parent_lora_digest,
        "lora_rank": lora_rank,
        "applicable_recipe": {
            "objective": recipe.objective,
            "steps": recipe.steps,
            "times": recipe.times,
            "time_sampling": recipe.time_sampling,
            "lr": recipe.lr,
            "beta": recipe.beta,
            "clip": recipe.clip,
            "reference_weight": recipe.reference_weight,
            "max_grad": recipe.max_grad,
        },
        "training_pair_ids": list(training_pair_ids),
        "derivation_rule": {
            "formula": "max(p95 * p95_multiplier, max_observed * max_multiplier, min_limit_floor)",
            "p95_multiplier": p95_multiplier,
            "max_multiplier": max_multiplier,
            "min_limit_floor": min_limit_floor,
        },
        "covered_positions": sorted(norm_map.keys()),
        "by_position": by_position,
        "limits_by_index": limits_40,
        "notes": notes,
    }
    payload["calibration_sha256"] = sha256_json(payload)
    return payload


def load_and_verify_calibration(
    source: Path | str | Mapping[str, Any],
    *,
    recipe: EditRecipe,
    lora_rank: int,
    base_manifest_sha256: str,
    parent_lora_digest: str,
    expected_sha256: str | None = None,
    reject_placeholders: bool = True,
) -> tuple[tuple[float, ...], dict[str, Any]]:
    """Verify calibration SHA256, provenance, position coverage, and reject flat placeholders."""
    data = json.loads(Path(source).read_text(encoding="utf-8")) if isinstance(source, (str, Path)) else dict(source)
    if data.get("schema") != CALIBRATION_SCHEMA or data.get("source_split") != "train_only":
        raise ValueError("Invalid velocity calibration schema or non-training calibration source")
    stored = data.get("calibration_sha256")
    computed = sha256_json({k: v for k, v in data.items() if k != "calibration_sha256"})
    if stored != computed:
        raise ValueError(f"Velocity calibration SHA256 mismatch: stored={stored}, computed={computed}")
    if expected_sha256 is not None and computed != expected_sha256:
        raise ValueError("Velocity calibration SHA256 differs from locked manifest")
    if data.get("base_manifest_sha256") != base_manifest_sha256:
        raise ValueError("Velocity calibration base_manifest_sha256 mismatch")
    if data.get("parent_lora_digest") != parent_lora_digest:
        raise ValueError("Velocity calibration parent_lora_digest mismatch")
    if data.get("lora_rank") != lora_rank:
        raise ValueError("Velocity calibration lora_rank mismatch")

    app = data.get("applicable_recipe") or {}
    for field in ("steps", "lr", "beta", "clip", "reference_weight"):
        if app.get(field) != getattr(recipe, field):
            raise ValueError(f"Velocity calibration applicable_recipe.{field} mismatch")

    by_pos = data.get("by_position") or {}
    req = required_positions(recipe.time_sampling, recipe.steps)
    missing = [pos for pos in req if str(pos) not in by_pos or int(by_pos[str(pos)].get("n", 0)) < 1]
    if missing:
        raise ValueError(f"Velocity calibration missing required positions for {recipe.time_sampling}: {missing[:10]}")

    limits = data.get("limits_by_index")
    if not isinstance(limits, list) or len(limits) != recipe.steps:
        raise ValueError("Velocity calibration limits_by_index must have length 40")
    checked = tuple(float(x) for x in limits)
    if any(not math.isfinite(x) or x <= 0.0 for x in checked):
        raise ValueError("Velocity calibration contains nonfinite or nonpositive limits")
    for pos in req:
        if not math.isclose(checked[pos], float(by_pos[str(pos)]["limit"]), rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"limits_by_index[{pos}] disagrees with by_position['{pos}']['limit']")

    if reject_placeholders:
        reachable_vals = [checked[p] for p in req]
        if all(math.isclose(v, 1.0, abs_tol=1e-9) for v in reachable_vals) or all(
            math.isclose(v, 1e-12, abs_tol=1e-15) for v in reachable_vals
        ):
            raise ValueError("Flat placeholder velocity limits (1.0 or 1e-12) are forbidden outside unit tests")
        if len({round(v, 12) for v in reachable_vals}) == 1:
            raise ValueError("Constant uncalibrated velocity limits across all positions are forbidden")

    return checked, data
