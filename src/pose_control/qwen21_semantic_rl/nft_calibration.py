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
import torch

from .config import sha256_json
from .conditioning import predict_velocity
from .edit_nft import EditNFT, EditRecipe, _move
from .lora import lora_parameters_digest
from .spatial_nft import weighted_mean


CALIBRATION_SCHEMA = "nft_velocity_calibration_v2"
MIN_TRAIN_GROUPS = 4


def measure_proposal(pipe, recipe, base_sha, protocol, groups):
    """One temporary proposal on verified training banks. Never commit it or advance Old."""
    if len(groups) != recipe.prompts:
        raise ValueError("Calibration must use the intended prompt batch size")
    measurements = {p: [] for p in range(recipe.steps)}

    class Probe(EditNFT):
        @torch.no_grad()
        def _audit(self, probes):
            for condition, canvas, rows, _ in groups:
                cond = _move(condition, self.device)
                valid = canvas.token_valid_coverage().reshape(1, -1).to(self.device)
                for row in rows:
                    clean = row.final_latent.to(self.device, torch.float32)
                    for pos, ts in enumerate(row.schedule["timesteps"]):
                        seed = int(sha256_json(["nft_time_v2", row.seed, pos])[:15], 16)
                        eps = torch.randn(clean.shape, generator=torch.Generator().manual_seed(seed),
                                          dtype=torch.float32).to(self.device)
                        t = ts / 1000.
                        x = ((1. - t) * clean + t * eps).to(cond.reference_latents.dtype)
                        after = predict_velocity(pipe.transformer, cond, x, ts).float()
                        with self.state.reference.use():
                            before = predict_velocity(pipe.transformer, cond, x, ts).float()
                        err = weighted_mean((after - before).square().mean(-1), valid).item()
                        if not math.isfinite(err):
                            raise FloatingPointError("Nonfinite calibration observation")
                        measurements[pos].append(err)
            # PolicyState.propose restores the parent and optimizer in its finally block.
            return {"accepted": False}

    # Probe._audit has no threshold comparison. It always rolls back.
    probe = Probe(pipe, recipe, base_sha256=base_sha, reward_protocol=protocol,
                  velocity_limits=[torch.finfo(torch.float32).max] * recipe.steps)
    result = probe.step([(cond, cv) for cond, cv, _, _ in groups], None, seed=groups[0][2][0].seed,
                        stored=[(rows, scores) for _, _, rows, scores in groups])
    if (result["accepted"] or probe.state.updates or probe.optimizer.state
            or lora_parameters_digest(pipe.transformer) != probe.initial_lora):
        raise RuntimeError("Calibration failed to restore parent and optimizer")
    return measurements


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
    bank_shas: Sequence[str] = (),
    scoring_sha256: str | None = None,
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
        "applicable_recipe": asdict(recipe),
        "source": "verified_gemini_ode_banks" if bank_shas else "diagnostic_only",
        "bank_shas": list(bank_shas),
        "scoring_sha256": scoring_sha256,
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
    require_real: bool = False,
    scoring_sha256: str | None = None,
    parent_lora_file_sha256: str | None = None,
    allowed_train_ids: Sequence[str] = (),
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
    if app != asdict(recipe):
        raise ValueError("Calibration recipe does not match the proposed update")
    if require_real:
        pairs, banks = data.get("training_pair_ids") or [], data.get("bank_shas") or []
        if (data.get("source") != "verified_gemini_ode_banks" or not scoring_sha256
                or data.get("scoring_sha256") != scoring_sha256 or not parent_lora_file_sha256
                or data.get("parent_lora_file_sha256") != parent_lora_file_sha256):
            raise ValueError("Expected verified Gemini calibration bound to scorer and parent")
        if (len(pairs) < MIN_TRAIN_GROUPS or len(pairs) % recipe.prompts or len(set(pairs)) != len(pairs)
                or len(banks) != len(pairs) or len(set(banks)) != len(pairs)
                or any(len(h) != 64 or set(h) - set("0123456789abcdef") for h in banks)
                or not set(pairs).issubset(allowed_train_ids)):
            raise ValueError("Insufficient independent training groups or invalid bank provenance")
        expected_count = len(pairs) * recipe.candidates
        rule = data["derivation_rule"]
        if (recipe.candidates != 8 or rule["p95_multiplier"] < 1 or rule["max_multiplier"] < 1
                or not math.isfinite(rule["min_limit_floor"]) or rule["min_limit_floor"] <= 0):
            raise ValueError("Invalid calibration sample count or rule")
        for pos in range(recipe.steps):
            row = by_pos.get(str(pos), {})
            if row.get("n") != expected_count or row.get("max", 0) <= 0:
                raise ValueError(f"Insufficient real measurements at position {pos}")
            expected = max(row["p95"] * rule["p95_multiplier"], row["max"] * rule["max_multiplier"],
                           rule["min_limit_floor"])
            if not (0 <= row["min"] <= row["median"] <= row["p95"] <= row["max"]
                    and row["limit"] == expected):
                raise ValueError(f"Invalid measurement statistics at position {pos}")

    limits = data.get("limits_by_index")
    if not isinstance(limits, list) or len(limits) != recipe.steps:
        raise ValueError("Velocity calibration limits_by_index must have length 40")
    checked = tuple(float(x) for x in limits)
    if any(not math.isfinite(x) or x <= 0.0 for x in checked):
        raise ValueError("Velocity calibration contains nonfinite or nonpositive limits")
    for pos in range(recipe.steps) if require_real else req:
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
