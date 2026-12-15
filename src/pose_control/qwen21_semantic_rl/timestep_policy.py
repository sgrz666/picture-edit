"""Sigma windows shared by on-policy KD and paired Teacher interventions."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import random


WINDOWS = ("early", "middle", "late")


@dataclass(frozen=True)
class TimestepPolicy:
    window: str = "all"
    by_error: dict[str, str] = field(default_factory=dict)
    low: float = 1 / 3
    high: float = 2 / 3

    def __post_init__(self):
        if not 0 < self.low < self.high < 1 or not {self.window, *self.by_error.values()} <= {*WINDOWS, "all"}:
            raise ValueError("Expected ordered sigma boundaries and known windows")

    def phase(self, sigma: float) -> str:
        return "early" if sigma >= self.high else "middle" if sigma >= self.low else "late"

    def indices(self, schedule: dict, error: str, *, stochastic_only: bool = False) -> list[int]:
        sigmas, times = schedule["sigmas"], schedule["timesteps"]
        stochastic = schedule["sde_steps"]
        if (len(sigmas) != len(times) + 1 or not all(map(math.isfinite, times))
                or not all(0 <= b < a <= 1 for a, b in zip(sigmas, sigmas[1:]))
                or any(not 0 < i < len(times) for i in stochastic)):
            raise ValueError("Invalid scheduler trace")
        window = self.by_error.get(error, self.window)
        indices = [i for i in range(1, len(times)) if (not stochastic_only or i in stochastic)
                   and (window == "all" or self.phase(sigmas[i]) == window)]
        if not indices:
            raise ValueError(f"No eligible transition in sigma window {window}")
        return indices

    def sample(self, schedule: dict, error: str, rng: random.Random, *, stochastic_only=False) -> int:
        # Give each represented interval equal probability, even on shifted Qwen schedules.
        buckets = {}
        for i in self.indices(schedule, error, stochastic_only=stochastic_only):
            buckets.setdefault(self.phase(schedule["sigmas"][i]), []).append(i)
        return rng.choice(rng.choice(list(buckets.values())))
