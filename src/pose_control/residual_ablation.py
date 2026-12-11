"""Inference-only multipliers at Native V9.1's final residual writes."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class ResidualScales:
    global_scale: float = 1.0
    body_scale: float = 1.0
    poselink_scale: float = 1.0
    hand_scale: float = 1.0
    face_scale: float = 1.0

    def __post_init__(self):
        for value in vars(self).values():
            if not math.isfinite(value) or value < 0:
                raise ValueError("Residual scales must be finite and nonnegative")

    def for_branch(self, branch):
        return {
            'body': self.global_scale * self.body_scale,
            'poselink': self.global_scale * self.poselink_scale,
            'interaction': self.global_scale,
            'hand': self.hand_scale,
            'hand_prior': self.hand_scale,
            'face': self.face_scale,
        }[branch]


_ablation = ContextVar('native_residual_ablation', default=None)


@contextmanager
def residual_ablation(scales: ResidualScales, observer=None):
    token = _ablation.set((scales, observer))
    try:
        yield
    finally:
        _ablation.reset(token)


def residual_ablation_active():
    return _ablation.get() is not None


def residual_write_enabled(branch):
    active = _ablation.get()
    return active is None or active[0].for_branch(branch) != 0


def scale_residual(branch, raw, hidden, *, layer, positions=None):
    """Scale the routed, scheduled residual immediately before summation/write."""
    active = _ablation.get()
    if active is None:
        return raw
    scales, observer = active
    scale = scales.for_branch(branch)
    if scale == 0:
        actual = torch.zeros_like(raw)
    else:
        actual = raw if scale == 1 else raw * scale
    if observer is not None:
        observer(branch, layer, raw, actual, hidden, positions)
    return actual
