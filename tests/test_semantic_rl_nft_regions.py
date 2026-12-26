"""The spatial NFT adapter must preserve both candidate identity and local credit."""
from dataclasses import replace
import json

import pytest
import torch

from src.pose_control.qwen21_semantic_rl.nft_regions import RegionScores, prepare_regions
from src.pose_control.qwen21_semantic_rl.spatial_nft import spatial_nft_loss


SEEDS = (7, 22)
SLOTS = ("p1:face", "p1:right_hand")


def _scores():
    return RegionScores(SEEDS, SLOTS, torch.eye(2).repeat(2, 1, 1),
                        torch.tensor([[.8, -.8], [-.8, .8]]))


def test_fresh_scores_reordered_by_seed_and_snapshot_is_detached():
    data = _scores()
    data.masks[1, 0, 0] = .25
    data.advantages.requires_grad_()
    data.masks.requires_grad_()
    protected = torch.tensor([[True, False], [False, False]])
    regions = prepare_regions(replace(data, protected=protected), (22, 7), torch.ones(2), "D")
    assert regions.region_ids == SLOTS
    torch.testing.assert_close(regions.advantages, data.advantages.flip(0))
    torch.testing.assert_close(regions.weights, torch.tensor([[.5, .5], [0., 1.]]))
    assert regions.masks[0, 0, 0] == .25 and regions.masks[1, 0, 0] == 0
    for t in (regions.masks, regions.advantages, regions.weights):
        assert t.device.type == "cpu" and t.dtype == torch.float32 and not t.requires_grad
    with torch.no_grad():
        data.advantages.zero_()
        data.masks.zero_()
    assert regions.advantages[0, 0] == pytest.approx(-.8)
    assert regions.masks[0, 0, 0] == .25


@pytest.mark.parametrize("arm", ["D", "E"])
def test_opposing_regions_survive_exact_scalar_cancellation(arm):
    regions = prepare_regions(_scores(), SEEDS, torch.ones(2), arm)
    v = torch.zeros(2, 2, 1, requires_grad=True)
    old = torch.zeros_like(v)
    terms = spatial_nft_loss(v, old, old, old + .5, old, .5, regions.masks,
                             regions.advantages, regions.weights, torch.ones(2, 2))
    terms["loss"].backward()
    torch.testing.assert_close(v.grad.squeeze(-1), torch.tensor([[-.2, .2], [.2, -.2]]))
    d = regions.diagnostics
    assert d["active_candidates"] == d["mixed_sign_candidates"] == 2
    assert d["same_person_face_hand_opposed"] == 2 and d["cancellation_ratio"] == 1
    assert d["active_slots"] == 4
    assert d["paired_advantages"][0]["pearson"] == pytest.approx(-1.)
    json.dumps(d, allow_nan=False)


@pytest.mark.parametrize(("arm", "column"), [("B", 0), ("C", 1)])
def test_face_or_hand_only_removes_other_sign_before_conflict_detection(arm, column):
    data = replace(_scores(), masks=torch.ones(2, 2, 2))
    regions = prepare_regions(data, SEEDS, torch.ones(2), arm)
    assert regions.weights[:, column].eq(1).all()
    assert not regions.masks[:, 1-column].any()
    assert regions.diagnostics["mixed_sign_candidates"] == 0
    assert regions.diagnostics["cancellation_ratio"] == 0


def test_conflict_and_padding_removed_without_double_discounting_boundary_tokens():
    masks = torch.tensor([[[1., 1., 0., 1.], [0., 1., 1., 1.]]]).repeat(2, 1, 1)
    data = replace(_scores(), masks=masks)
    regions = prepare_regions(data, SEEDS, torch.tensor([.25, 1., 1., 0.]), "D")
    torch.testing.assert_close(regions.masks[0], torch.tensor([[1., 0., 0., 0.], [0., 0., 1., 0.]]))
    assert regions.diagnostics["mixed_sign_candidates"] == 2


def test_sparse_and_weak_signals_are_reported_without_fabricating_correlation():
    data = replace(_scores(), advantages=torch.tensor([[.03, 0.], [0., 0.]]))
    regions = prepare_regions(data, SEEDS, torch.ones(2), "D")
    assert regions.weights.tolist() == [[1., 0.], [0., 0.]]
    d = regions.diagnostics
    assert d["active_candidates"] == d["active_slots"] == d["weak_slots"] == 1
    assert d["by_region"]["p1:right_hand"]["active"] == 0
    assert not any(pair["pearson"] is not None for pair in d["paired_advantages"])
    json.dumps(d, allow_nan=False)


def test_contact_shares_the_hand_budget_and_body_does_not_train():
    slots = ("p1:left_hand", "p2:right_hand", "p1_p2:interaction", "p1:body", "scene:background")
    data = RegionScores(SEEDS, slots, torch.eye(5).repeat(2, 1, 1), torch.ones(2, 5))
    regions = prepare_regions(data, SEEDS, torch.ones(5), "C")
    torch.testing.assert_close(regions.weights[0], torch.tensor([.4, .4, .2, 0., 0.]))
    assert not regions.masks[:, 3:].any()
    with pytest.raises(ValueError):
        prepare_regions(replace(data, advantages=torch.tensor([[0., 0., .5, .5, .5]]).repeat(2, 1)),
                        SEEDS, torch.ones(5), "C")


@pytest.mark.parametrize("bad", [
    {"seeds": (7, 7)}, {"seeds": (True, 22)}, {"seeds": (7, 23)}, {"seeds": (7,)},
    {"region_ids": ("p1:face", "p1:face")}, {"region_ids": ("p1:face", "p2:hand")},
    {"masks": torch.ones(2, 2, 3)}, {"masks": torch.full((2, 2, 2), 1.1)},
    {"masks": torch.full((2, 2, 2), float("nan"))}, {"masks": torch.ones(2, 2, 2)},
    {"advantages": torch.ones(2, 2, 1)}, {"advantages": torch.zeros(2, 2)},
    {"advantages": torch.full((2, 2), float("inf"))}, {"advantages": torch.ones(2, 2, dtype=torch.bool)},
    {"protected": torch.zeros(2, 2)}, {"protected": torch.zeros(2, 1, dtype=torch.bool)},
])
def test_bad_group_rejected(bad):
    with pytest.raises(ValueError):
        prepare_regions(replace(_scores(), **bad), SEEDS, torch.ones(2), "D")


def test_bad_call_rejected():
    data = _scores()
    for valid in (torch.zeros(2), torch.tensor([1., -1.]), torch.ones(1, 2), torch.tensor([1., float("nan")])):
        with pytest.raises(ValueError):
            prepare_regions(data, SEEDS, valid, "D")
    for arm in ("A", "F", ""):
        with pytest.raises(ValueError):
            prepare_regions(data, SEEDS, torch.ones(2), arm)
    with pytest.raises(ValueError):
        prepare_regions(data, (7, 7), torch.ones(2), "D")


def test_diagnostics_report_inactive_low_variance_coverage_and_severe_truncation():
    masks = torch.tensor([
        [[1., 1., 0., 0.], [0., 1., 1., 0.]],
        [[1., 0., 0., 0.], [0., 0., 1., 0.]],
    ])
    adv = torch.tensor([[0.9, -0.8], [0.5, 0.0]])
    protected = torch.tensor([[False, False, False, True], [False, False, False, False]])
    severe = {7: ("severe_anatomy",)}
    data = RegionScores(SEEDS, SLOTS, masks, adv, protected=protected, severe_candidates=severe)
    reg = prepare_regions(data, SEEDS, torch.ones(4), "D", anomaly_guard=True)
    d = reg.diagnostics
    assert d["total_slots"] == 4 and d["inactive_slots"] == 2
    assert d["invalid_or_inactive_slot_rate"] == pytest.approx(0.5)
    assert d["low_variance_region_rate"] == pytest.approx(1.0)
    assert d["severe_truncation"]["flagged_candidates"] == 1
    assert d["severe_truncation"]["truncated_slots"] == 1
    assert d["severe_truncation"]["suppressed_positive_mass"] == pytest.approx(0.9)
    cov = d["coverage"]
    assert cov["valid_tokens"] == pytest.approx(4.0)
    assert cov["protected_token_rate"] == pytest.approx(0.125)
    assert 0.0 < cov["union_local_coverage"] <= 1.0
    assert 0.0 <= cov["outside_coverage"] <= 1.0
    json.dumps(d, allow_nan=False)
