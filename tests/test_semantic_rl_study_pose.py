from copy import deepcopy
from importlib.util import find_spec

import numpy as np
import pytest

from src.pose_control.qwen21_semantic_rl.config import RegionConfigSpec


_HW = (600, 1000)
_CFG = RegionConfigSpec()
_LEFT = slice(92, 113)
_RIGHT = slice(113, 134)
_FACE = slice(24, 92)
_HAND = 0.8 * np.array([
    (0, 0),
    (-65, -30), (-85, -55), (-100, -75), (-112, -95),
    (-40, -95), (-40, -135), (-40, -160), (-40, -180),
    (0, -100), (0, -145), (0, -172), (0, -195),
    (28, -95), (28, -133), (28, -158), (28, -178),
    (52, -85), (52, -112), (52, -132), (52, -148),
])


def _person(center_x, *, left_x=None, right_x=None):
    points = np.zeros((134, 2))
    scores = np.zeros(134)
    points[:18] = np.array([(center_x + (i % 3 - 1) * 50, 170 + 11 * i) for i in range(18)])
    scores[:18] = 0.9
    points[24:27] = [(center_x - 8, 133), (center_x + 10, 138), (center_x + 6, 149)]
    scores[24:27] = 0.30
    left = (center_x + 80 if left_x is None else left_x, 400)
    right = (center_x - 80 if right_x is None else right_x, 400)
    points[7], points[4] = left, right
    points[_LEFT] = _HAND + left
    points[_RIGHT] = _HAND + right
    scores[92:134] = 0.9
    return {
        "box_xyxy": [center_x - 130, 100, center_x + 130, 560],
        "points": points.tolist(),
        "scores": scores.tolist(),
    }


def test_builds_geometry_anchors_for_left_to_right_target_people():
    assert find_spec("src.pose_control.qwen21_semantic_rl.study_pose") is not None
    from src.pose_control.qwen21_semantic_rl.study_pose import build_anchors

    targets = [_person(730), _person(260)]
    anchors = {spec.region_id: spec for spec in build_anchors(targets, hw=_HW, cfg=_CFG)}

    assert anchors["p1:body"].bbox == (130, 166, 390, 934)
    assert anchors["p2:body"].bbox == (600, 166, 860, 934)
    assert anchors["p1:face"].expected_visible
    assert anchors["p1:left_hand"].person_id == "p1"
    assert anchors["p1:left_hand"].bbox[0] > anchors["p1:right_hand"].bbox[0]
    assert anchors["scene:background"].body_part == "background"
    assert "p1_p2:interaction" not in anchors


def test_excludes_hands_and_face_without_target_side_evidence():
    from src.pose_control.qwen21_semantic_rl.study_pose import build_anchors

    person = _person(300)
    person["scores"][99:113] = [0.29] * 14
    person["points"][_RIGHT] = (np.linspace((215, 395), (225, 405), 21)).tolist()
    person["points"][25] = [1000, 120]
    anchors = {spec.region_id: spec for spec in build_anchors([person], hw=_HW, cfg=_CFG)}

    for part in ("left_hand", "right_hand", "face"):
        region = anchors.get(f"p1:{part}")
        assert region is None or not region.expected_visible
    assert anchors["p1:body"].expected_visible


def test_hungarian_keeps_target_ids_with_reverse_order_and_bystander():
    from src.pose_control.qwen21_semantic_rl.study_pose import build_anchors, match_candidate

    left, right = _person(260), _person(730)
    targets = [right, left]
    anchors = build_anchors(targets, hw=_HW, cfg=_CFG)
    predicted = [right, _person(490), left]
    rows = match_candidate(targets, predicted, anchors, hw=_HW, cfg=_CFG)
    for spec in anchors:
        if spec.body_part == "background":
            assert rows[spec.region_id]["bbox_1000"] is None
            assert rows[spec.region_id]["pose_oks"] is None
            continue
        assert rows[spec.region_id]["matched"]
        assert rows[spec.region_id]["detectable"]
        assert rows[spec.region_id]["pose_oks"] == pytest.approx(1)
        assert rows[spec.region_id]["bbox_1000"] == spec.bbox


def test_uses_body_wrist_anatomy_to_reconcile_swapped_hand_slots():
    from src.pose_control.qwen21_semantic_rl.study_pose import build_anchors, match_candidate

    target = _person(360)
    candidate = deepcopy(target)
    candidate["points"][_LEFT], candidate["points"][_RIGHT] = target["points"][_RIGHT], target["points"][_LEFT]
    anchors = build_anchors([target], hw=_HW, cfg=_CFG)
    boxes = {anchor.region_id: anchor.bbox for anchor in anchors}
    rows = match_candidate([target], [candidate], anchors, hw=_HW, cfg=_CFG)
    for part in ("left_hand", "right_hand"):
        assert rows[f"p1:{part}"]["bbox_1000"] == boxes[f"p1:{part}"]
        assert rows[f"p1:{part}"]["hand_plausibility"] == pytest.approx(1)


def test_corrects_target_hand_slots_before_freezing_anchors():
    from src.pose_control.qwen21_semantic_rl.study_pose import build_anchors, match_candidate

    anatomy = _person(360)
    target = deepcopy(anatomy)
    target["points"][_LEFT], target["points"][_RIGHT] = anatomy["points"][_RIGHT], anatomy["points"][_LEFT]
    anchors = build_anchors([target], hw=_HW, cfg=_CFG)
    rows = match_candidate([target], [anatomy], anchors, hw=_HW, cfg=_CFG)
    for anchor in anchors:
        if anchor.body_part in ("left_hand", "right_hand"):
            assert rows[anchor.region_id]["bbox_1000"] == anchor.bbox


def test_crosser_keeps_subject_anatomical_side_in_candidate():
    from src.pose_control.qwen21_semantic_rl.study_pose import build_anchors, match_candidate

    target = _person(360)
    candidate = _person(360, left_x=280, right_x=440)
    anchors = build_anchors([target], hw=_HW, cfg=_CFG)
    rows = match_candidate([target], [candidate], anchors, hw=_HW, cfg=_CFG)

    assert rows["p1:left_hand"]["bbox_1000"][0] < rows["p1:right_hand"]["bbox_1000"][0]
    assert 0 < rows["p1:body"]["pose_oks"] < 1


def test_interaction_requires_near_target_hands_even_when_people_overlap():
    from src.pose_control.qwen21_semantic_rl.study_pose import build_anchors, match_candidate

    target = [_person(390, left_x=100, right_x=150), _person(600, left_x=850, right_x=900)]
    assert not any(spec.body_part == "interaction" for spec in build_anchors(target, hw=_HW, cfg=_CFG))

    close = [_person(300, left_x=450), _person(700, right_x=470)]
    anchors = build_anchors(close, hw=_HW, cfg=_CFG)
    interaction = next(spec for spec in anchors if spec.body_part == "interaction")
    assert interaction.expected_visible
    rows = match_candidate(close, list(reversed(close)), anchors, hw=_HW, cfg=_CFG)
    assert rows[interaction.region_id]["bbox_1000"] == interaction.bbox


def test_candidate_miss_for_fixed_visible_target_counts_zero():
    from src.pose_control.qwen21_semantic_rl.study_pose import build_anchors, match_candidate

    target = _person(360)
    anchors = build_anchors([target], hw=_HW, cfg=_CFG)
    rows = match_candidate([target], [], anchors, hw=_HW, cfg=_CFG)

    assert rows["p1:body"]["pose_oks"] == 0
    assert rows["p1:left_hand"]["hand_plausibility"] == 0
    for part in ("body", "left_hand"):
        row = rows[f"p1:{part}"]
        assert row["expected_visible"] and not row["matched"] and not row["detectable"]
        assert row["bbox_1000"] is None


def test_hand_anatomy_proxy_penalizes_collapsed_tips_without_changing_confidence():
    from src.pose_control.qwen21_semantic_rl.study_pose import build_anchors, match_candidate

    target = _person(360)
    candidate = deepcopy(target)
    candidate["points"][92 + 8] = list(candidate["points"][92 + 12])
    anchors = build_anchors([target], hw=_HW, cfg=_CFG)
    rows = match_candidate([target], [candidate], anchors, hw=_HW, cfg=_CFG)

    assert rows["p1:left_hand"]["detectable"]
    assert 0 <= rows["p1:left_hand"]["hand_plausibility"] < 1
    assert rows["p1:right_hand"]["hand_plausibility"] == 1
    assert rows["p1:body"]["pose_oks"] == pytest.approx(1)


def test_detected_small_hand_has_no_palm_plausibility_evidence():
    from src.pose_control.qwen21_semantic_rl.study_pose import build_anchors, match_candidate

    target = _person(360)
    candidate = deepcopy(target)
    candidate["points"][_LEFT] = (np.asarray(target["points"][92]) + _HAND * 0.4).tolist()
    anchors = build_anchors([target], hw=_HW, cfg=_CFG)
    row = match_candidate([target], [candidate], anchors, hw=_HW, cfg=_CFG)["p1:left_hand"]

    assert row["detectable"]
    assert row["hand_plausibility"] is None
    assert row["diagnostic"]["hand_plausibility_status"] == "hand_too_small_to_judge"


def test_unavailable_target_or_worker_failure_do_not_become_misses():
    from src.pose_control.qwen21_semantic_rl.study_pose import build_anchors, match_candidate

    target = _person(360)
    target["scores"] = [0.0] * 134
    anchors = build_anchors([target], hw=_HW, cfg=_CFG)
    row = match_candidate([target], [], anchors, hw=_HW, cfg=_CFG)["p1:body"]
    assert not row["expected_visible"]
    assert row["pose_oks"] is None
    assert row["status"] == "target_unavailable"

    with pytest.raises(ValueError, match="SDPose"):
        match_candidate([target], [{"points": [[1, 1]], "scores": [1], "box_xyxy": [0, 0, 5, 5]}],
                        anchors, hw=_HW, cfg=_CFG)
