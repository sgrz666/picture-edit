"""Frozen signal invariants. No judge, model or network."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.pose_control.qwen21_semantic_rl.config import load_config
from src.pose_control.qwen21_semantic_rl.local_signals import adjust_pose, anatomy_coverage, endpoint_misses, face_fallback
from src.pose_control.qwen21_semantic_rl.anatomy_gate import gate_batch
from src.pose_control.qwen21_semantic_rl.study_pose import _target_poses


def person():
    return dict(points=np.full((134, 2), 50.), scores=np.ones(134), box_xyxy=[10., 10., 90., 90.])


@pytest.mark.parametrize("kind", ["exact", "miss", "shift", "out_of_bounds", "occluded", "none_visible"])
def test_endpoints_use_target_denominator(kind):
    gt, pred = person(), person()
    if kind == "miss":
        pred["scores"][10] = .29
    if kind == "shift":
        pred["points"][10, 1] += 35
    if kind == "out_of_bounds":
        pred["points"][10, 1] = 100.
    if kind in ("occluded", "none_visible"):
        gt["scores"][10] = pred["scores"][10] = .29
    if kind == "none_visible":
        gt["scores"][[4, 7, 13]] = 0.
    values, details = {"pose": .9}, {}
    adjust_pose(values, details, _target_poses([gt], (100, 100)), [pred], (100, 100), .5)
    assert details["body17_oks"] == .9
    if kind in ("miss", "out_of_bounds", "shift"):
        assert .45 <= values["pose"] < .46
        assert details["endpoint_scores"]["p1:right_ankle"] < .02
    else:
        assert values["pose"] == .9
        assert len(details["endpoint_scores"]) == {"exact": 4, "occluded": 3, "none_visible": 0}[kind]


@pytest.mark.parametrize("kind", ["active", "tied", "insufficient", "fallback"])
def test_face_fallback_only_on_observed_identity(kind):
    xs = [.1, .4, .6, .9, .3, None] if kind != "tied" else [.4] * 5 + [None]
    ids = list("abcdef")
    evidence = dict(ordered_ids=ids, failures={"e": ["wrong_person_count"]})
    details = [dict(global_details=dict(id_cosine=[x], identity_states={
        "p1": "observed" if x is not None else "source_unavailable"})) for x in xs]
    masks, scores = torch.ones(6, 1, 4), torch.ones(6, 1)
    if kind == "insufficient":
        scores[0, 0] = float("nan")
    stats = dict(active_regions=[kind == "active"], severe_regions=[[False]] * 6)
    adv = torch.full((6, 1), 1. if kind == "active" else 0.)
    original = adv.clone()
    face_fallback(["p1:face"], details, masks, scores, adv, stats, evidence,
                  SimpleNamespace(min_valid=4, std_floor=.05))
    if kind == "fallback":
        assert stats["active_regions"] == [True]
        assert adv[:, 0].tolist() == pytest.approx([-.25, -.1, .1, .25, 0., 0.])
        assert not masks[4:].any()
    else:
        assert torch.equal(adv, original)
        assert stats["active_regions"] == [kind == "active"]


def test_hand_miss_is_distinct_from_unscorable():
    refs = {key: dict(hand_plausibility=value, diagnostic={"hand_plausibility_status": key})
            for key, value in (("candidate_miss", 0.), ("hand_too_small_to_judge", None), ("measured", 1.))}
    result = anatomy_coverage(list(refs)[:2], refs)
    assert result["candidate_miss"]["score"] == 0.
    assert result["hand_too_small_to_judge"]["score"] is None
    assert "measured" not in result


def test_legacy_config_does_not_inherit_new_signals():
    cfg = load_config()
    assert not {"endpoint_weight", "face_identity_fallback"}.intersection(cfg.to_dict()["rl"])
    cfg.rl.endpoint_weight = float("nan")
    with pytest.raises(ValueError, match="endpoint_weight"):
        cfg.validate()


def test_absolute_miss_blocks_global_promotion_but_keeps_hand_signal():
    ids = list("abcd")
    items = [dict(global_details=dict(endpoint_scores={"p1:right_ankle": v})) for v in (.05, 0., .9, .02)]
    misses = endpoint_misses(items, ids)
    batch = SimpleNamespace(global_advantage=torch.tensor([1., -.4, 1., 2.]), advantages=torch.ones(4, 1))
    gate = gate_batch(batch, dict(ordered_ids=ids, failures={"d": ["severe_anatomy"]}, endpoint_misses=misses))
    assert gate["global_after"] == pytest.approx([0., -.4, 1., 0.])
    assert batch.advantages[:, 0].tolist() == [1., 1., 1., 0.]
