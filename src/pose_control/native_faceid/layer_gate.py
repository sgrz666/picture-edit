"""Inference-time per-Qwen-layer injection gate (ablation only).

Default state is ``None`` = every layer active, so installing this module never
changes production training or ordinary inference.  The gate is set only inside
``ablation_active_layers``, a context manager used by inference ablations that
need to restrict control injection to a subset of Qwen layers (shallow / middle /
deep thirds) WITHOUT rewriting per-layer adapter weights.

Why a gate instead of editing ``config.layers``:
    FaceID ``attention.output_heads`` are indexed by the *enumerate position* of
    ``config.layers`` (0..7), and Contact Hand / PoseLink heads by Qwen layer id.
    Replacing ``config.layers`` with a subset would silently misalign those heads.
    A gate keeps every weight and hook in place and simply zeroes the deltas of
    inactive layers.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

_ACTIVE_LAYERS: ContextVar[frozenset[int] | None] = ContextVar(
    'native_ablation_active_layers', default=None
)


def active_layers() -> frozenset[int] | None:
    """Return the active Qwen-layer set, or None when the gate is disabled."""
    return _ACTIVE_LAYERS.get()


def is_layer_active(qwen_layer: int) -> bool:
    """True when ``qwen_layer`` may inject a control delta.

    Returns True unconditionally when no gate is set (production default).
    """
    gate = _ACTIVE_LAYERS.get()
    return gate is None or int(qwen_layer) in gate


@contextmanager
def ablation_active_layers(layers):
    """Restrict control injection to ``layers`` for the duration of the block.

    Args:
        layers: iterable of Qwen layer indices that remain active. An empty
            iterable disables every injection layer (adapter fully bypassed).
    """
    token = _ACTIVE_LAYERS.set(frozenset(int(x) for x in layers))
    try:
        yield
    finally:
        _ACTIVE_LAYERS.reset(token)
