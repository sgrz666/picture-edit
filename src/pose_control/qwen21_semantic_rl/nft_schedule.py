"""Deterministic NFT time sampling and accepted-update Old policy schedules."""
from __future__ import annotations

from collections.abc import Sequence
import math

import torch


STAGE_MODES = ("uniform", "phase_credit", "mid_low_local")
_STAGE_TABLES = {
    "phase_credit": {
        "face": (0.50, 1.15, 1.35),
        "hand": (0.70, 1.30, 1.00),
        "interaction": (0.70, 1.30, 1.00),
        "global": (1.35, 1.00, 0.65),
    },
    "mid_low_local": {
        "face": (0.25, 1.25, 1.50),
        "hand": (0.35, 1.35, 1.30),
        "interaction": (0.35, 1.35, 1.30),
        "global": (1.50, 1.00, 0.50),
    },
}


def validate_stage_weighting(mode: str) -> None:
    if mode not in STAGE_MODES:
        raise ValueError(f"NFT stage weighting must be one of {STAGE_MODES}")


def noise_stage(t: float) -> str:
    """Partition noise level t in (0, 1] into coarse/mid/fine denoising regimes."""
    if not isinstance(t, (int, float)) or isinstance(t, bool) or not math.isfinite(t) or not 0 < t <= 1:
        raise ValueError("Noise level t must be finite and in (0, 1]")
    if t >= 0.65:
        return "high"
    if t >= 0.30:
        return "mid"
    return "low"


def _stage_index(t: float) -> int:
    stage = noise_stage(t)
    return 0 if stage == "high" else (1 if stage == "mid" else 2)


def _category_from_region_id(region_id: str) -> str:
    part = region_id.split(":")[-1]
    if part in ("left_hand", "right_hand"):
        return "hand"
    return part


def _normalized_multiplier(t: float, category: str, mode: str, sigmas: Sequence[float] | None) -> float:
    validate_stage_weighting(mode)
    noise_stage(t)
    if mode == "uniform":
        return 1.0
    table = _STAGE_TABLES[mode]
    weights = table.get(category)
    if weights is None:
        return 1.0
    raw = weights[_stage_index(t)]
    if sigmas is None:
        return raw
    interior = [float(s) for s in sigmas if 0 < float(s) < 1]
    if not interior:
        raise ValueError("Stage normalization requires nonempty interior sigmas")
    mean_weight = sum(weights[_stage_index(s)] for s in interior) / len(interior)
    return raw / mean_weight


def stage_slot_multipliers(
    t: float,
    region_ids: Sequence[str],
    mode: str,
    *,
    sigmas: Sequence[float] | None = None,
) -> torch.Tensor:
    """Return [len(region_ids)] positive timestep multipliers normalized over interior sigmas."""
    validate_stage_weighting(mode)
    return torch.tensor(
        [_normalized_multiplier(t, _category_from_region_id(rid), mode, sigmas) for rid in region_ids],
        dtype=torch.float32,
    )


def stage_global_multiplier(
    t: float,
    mode: str,
    *,
    sigmas: Sequence[float] | None = None,
) -> float:
    """Return positive timestep multiplier for the global residual channel in joint NFT."""
    return _normalized_multiplier(t, "global", mode, sigmas)


def _validate_positions(steps: int, times: int, mode: str) -> None:
    if mode not in ("uniform", "stratified"):
        raise ValueError("NFT sampling mode must be uniform or stratified")
    if type(steps) is not int or steps < 1:
        raise ValueError("NFT steps must be a positive integer")
    available = steps if mode == "uniform" else steps - 1
    if type(times) is not int or not 1 <= times <= available:
        raise ValueError(f"NFT {mode} sampling requires 1–{available} time positions")


def _validate_old(interval: int, schedule: str) -> None:
    if type(interval) is not int or interval not in (1, 2):
        raise ValueError("Old policy refresh interval must be 1 or 2")
    if schedule not in ("linear", "verl"):
        raise ValueError("Old policy schedule must be linear or verl")


def validate_schedule(steps: int, times: int, mode: str, interval: int, schedule: str) -> None:
    """Validate a recipe before sampling or paying for any scores."""
    _validate_positions(steps, times, mode)
    _validate_old(interval, schedule)


def positions_from_generator(steps: int, times: int, generator: torch.Generator, mode: str) -> list[int]:
    """Advance a private CPU stream. Uniform preserves EditNFT v1's subsequent noise draws."""
    _validate_positions(steps, times, mode)
    if (not isinstance(generator, torch.Generator) or generator.device.type != "cpu"
            or generator is torch.default_generator):
        raise ValueError("NFT sampling requires a private CPU generator")
    if mode == "uniform":
        return torch.randperm(steps, generator=generator, device="cpu")[:times].tolist()

    # Divide the interior positions 1..steps-1 into disjoint strata whose sizes
    # differ by at most one. Shuffle so the first audit probe is not always early.
    positions = []
    for i in range(times):
        lo = 1 + i * (steps - 1) // times
        hi = 1 + (i + 1) * (steps - 1) // times
        positions.append(torch.randint(lo, hi, (), generator=generator, device="cpu").item())
    order = torch.randperm(times, generator=generator, device="cpu").tolist()
    return [positions[i] for i in order]


def sample_positions(steps: int, times: int, seed: int, mode: str) -> list[int]:
    """Sample without replacement from a derived seed, independent of the global RNG."""
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("NFT seed must be an unsigned 64-bit integer")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return positions_from_generator(steps, times, generator, mode)


def old_decay(next_update: int, interval: int, schedule: str) -> float | None:
    """Return None to hold Old, 0 to copy Current, or the EMA weight on Old.

    The clock is one-based accepted updates, not attempted batches or refreshes.
    Apply the result only after accepting the proposed optimizer step.
    """
    _validate_old(interval, schedule)
    if type(next_update) is not int or next_update < 1:
        raise ValueError("Old policy requires a positive integer update number")
    if next_update % interval:
        return None
    if schedule == "linear":
        return min(.5, .001 * next_update)
    # verl-omni 444bcabb: delayed_linear_to_0_999.
    return max(0., min(.999, (next_update - 75) * .0075))
