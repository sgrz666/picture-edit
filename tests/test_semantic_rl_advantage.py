"""Coverage and variance contracts for semantic and auxiliary advantages."""

import json

import pytest
import torch


def test_regional_advantages_keep_observed_zero_and_gate_each_column():
    from src.pose_control.qwen21_semantic_rl.advantage import regional_advantages

    missing = float("nan")
    scores = torch.tensor([
        [0.0, 0.0, 0.49, missing, 0.5],
        [0.5, 1.0, 0.51, missing, 0.0],
        [1.0, missing, 0.49, missing, 0.5],
        [0.5, missing, 0.51, missing, 1.0],
        [missing, missing, missing, missing, missing],
    ], requires_grad=True)
    result, stats = regional_advantages(scores)

    expected = (scores[:4, 0].detach() - 0.5) / scores[:4, 0].detach().std(unbiased=False)
    assert torch.allclose(result[:4, 0], expected)
    assert torch.equal(result[:, 2], torch.zeros(5))
    assert torch.equal(result[:, 1:4], torch.zeros(5, 3))
    assert torch.equal(result[4], torch.zeros(5))
    assert stats["active_regions"] == [True, False, False, False, True]
    assert stats["valid_counts"] == [4, 2, 4, 0, 4]
    assert stats["std"][3] is None
    assert stats["std"][2] == pytest.approx(0.01)
    assert not result.requires_grad
    json.dumps(stats, allow_nan=False)


def test_regional_floor_is_inclusive_and_empty_axis_is_supported():
    from src.pose_control.qwen21_semantic_rl.advantage import regional_advantages

    result, stats = regional_advantages(torch.tensor([[0.25], [0.75]]), min_valid=2, std_floor=0.25)
    assert result.eq(0).all()
    assert stats["active_regions"] == [False]

    result, stats = regional_advantages(torch.empty(4, 0))
    assert result.shape == (4, 0)
    assert stats["active_regions"] == []


def test_regional_advantage_clips_large_standardized_outlier():
    from src.pose_control.qwen21_semantic_rl.advantage import regional_advantages

    scores = torch.zeros(32, 1)
    scores[-1, 0] = 1
    result, stats = regional_advantages(scores, std_floor=0)
    assert stats["active_regions"] == [True]
    assert result[-1, 0].item() == 5
    assert result[0, 0].item() == pytest.approx(-(1 / 31) ** 0.5)


def test_global_advantages_drop_only_incomplete_group_dimensions_and_preserve_zero():
    from src.pose_control.qwen21_full.native_rl.objective import advantages as native_advantages
    from src.pose_control.qwen21_semantic_rl.advantage import global_advantages

    groups = [[{"pose": 0.0, "identity": 1.0}, {"pose": 1.0, "identity": None}],
              [{"pose": 0.25, "identity": 0.0}, {"pose": 0.75, "identity": 1.0}],
              [{"identity": None}, {"pose": float("nan")}]]
    weights = {"pose": 0.75, "identity": 0.25}
    result, stats = global_advantages(groups, weights)
    expected, _ = native_advantages([{"pose": [0.0, 1.0]},
                                     {"pose": [0.25, 0.75], "identity": [0.0, 1.0]}], weights)

    assert torch.equal(result[:2], expected)
    assert result[0, 0] < 0
    assert result[2].eq(0).all()
    assert [group["active_dimensions"] for group in stats["groups"]] == [["pose"], ["pose", "identity"], []]
    assert stats["groups"][0]["dropped_dimensions"] == ["identity"]
    assert stats["groups"][0]["dimensions"]["pose"]["std"] == 0.5
    assert stats["groups"][0]["valid_counts"] == {"pose": 2, "identity": 1}
    json.dumps(stats, allow_nan=False)


def test_global_advantages_record_low_variance_guard_and_neutralize_missing_groups():
    from src.pose_control.qwen21_semantic_rl.advantage import global_advantages

    groups = [[{"pose": 0.5, "identity": 0.0}, {"pose": 0.5, "identity": 1.0}],
              [{"pose": 0.1}, {"pose": 0.1}], [{}, {}]]
    result, stats = global_advantages(groups, {"pose": 1.0, "identity": 1.0})

    assert result[0, 0] < 0 and result[0, 1] > 0
    assert result[1:].eq(0).all()
    assert stats["groups"][0]["guarded_dimensions"] == ["pose"]
    assert stats["groups"][0]["active_dimensions"] == ["identity"]
    assert stats["groups"][1]["dimensions"]["pose"]["low_variance"] is True
    assert stats["groups"][2]["dropped_dimensions"] == ["pose", "identity"]
