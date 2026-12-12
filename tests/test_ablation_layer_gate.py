"""Contract tests for the inference-time ablation layer gate.

The gate MUST be a no-op by default so that production training/inference and
all existing native_v9x tests remain bit-for-bit unaffected.
"""
from __future__ import annotations

import pytest

from src.pose_control.native_faceid.layer_gate import (
    ablation_active_layers,
    active_layers,
    is_layer_active,
)


def test_default_is_fully_open():
    assert active_layers() is None
    for layer in (0, 3, 7, 11, 15, 19, 21, 23, 26, 27, 31):
        assert is_layer_active(layer) is True


def test_subset_gate_only_allows_listed_layers():
    with ablation_active_layers([3, 7, 11]):
        assert active_layers() == frozenset({3, 7, 11})
        assert is_layer_active(3) and is_layer_active(7) and is_layer_active(11)
        assert not is_layer_active(15)
        assert not is_layer_active(31)
        assert not is_layer_active(0)  # non-injection layer also blocked
    assert active_layers() is None
    assert is_layer_active(15) is True


def test_empty_gate_bypasses_every_layer():
    with ablation_active_layers([]):
        for layer in range(32):
            assert not is_layer_active(layer)
    assert is_layer_active(0) is True


def test_gate_restores_previous_state_on_nesting_and_exception():
    with ablation_active_layers([5, 10]):
        with ablation_active_layers([21]):
            assert is_layer_active(21) and not is_layer_active(5)
        assert is_layer_active(5) and not is_layer_active(21)
    assert active_layers() is None

    with pytest.raises(RuntimeError):
        with ablation_active_layers([15]):
            raise RuntimeError('boom')
    assert active_layers() is None
    assert is_layer_active(15) is True


def test_thirds_partition_is_disjoint_and_complete():
    body_pose = (5, 10, 15, 21, 26, 31)
    hand_face = (3, 7, 11, 15, 19, 23, 27, 31)

    def thirds(seq):
        n = len(seq)
        return (seq[: n // 3], seq[n // 3 : 2 * n // 3], seq[2 * n // 3 :])

    bp = thirds(body_pose)
    hf = thirds(hand_face)
    for parts in (bp, hf):
        flat = [x for part in parts for x in part]
        assert len(flat) == len(set(flat))
        assert set(flat) == set(body_pose if parts is bp else hand_face)

    # body_pose thirds (n=6): (5,10) | (15,21) | (26,31)
    # hand_face thirds (n=8): (3,7) | (11,15,19) | (23,27,31)
    shallow = set(bp[0]) | set(hf[0])
    middle = set(bp[1]) | set(hf[1])
    deep = set(bp[2]) | set(hf[2])
    assert not (shallow & middle) and not (shallow & deep) and not (middle & deep)
    assert shallow == {3, 5, 7, 10}
    assert middle == {11, 15, 19, 21}
    assert deep == {23, 26, 27, 31}
