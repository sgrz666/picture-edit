"""Denoising defaults shared by Native and semantic RL, independent of optimizer budgets."""

DENOISING_STEPS = 40

# Nearest starting sigmas to the old nine intervention positions on both
# 736x960 and 736x1280 Qwen 2.1 schedules. Indices start at zero.
EARLY_SDE = (5, 9, 14)
SDE_WINDOWS = {
    "early": EARLY_SDE,
    "middle": (18, 22, 27),
    "late": (31, 35, 39),
    "spread": (9, 22, 35),
}
SDE_PRESETS = {
    "early": EARLY_SDE,
    "distributed": (5, 18, 31),
    "detail": (22, 27, 31),
}

# Explicit ten-step snapshots must keep their signed positions on readback.
LEGACY_WINDOWS = {"early": (1, 2, 3), "middle": (4, 5, 6), "late": (7, 8, 9), "spread": (2, 5, 8)}
LEGACY_PRESETS = {"early": (1, 2, 3), "distributed": (1, 4, 7), "detail": (5, 6, 7)}


def window_indices(window: str, steps: int) -> tuple[int, ...]:
    if steps not in (DENOISING_STEPS, 10) or window not in SDE_WINDOWS:
        raise ValueError("Expected a named 40-step SDE window or a historical ten-step schedule")
    return (LEGACY_WINDOWS if steps == 10 else SDE_WINDOWS)[window]
