from types import SimpleNamespace

import pytest

from src.pose_control.qwen21_semantic_rl.judge import strict


def clean():
    example = {stage: {k: dict(evidence="clear", score=4, error="none") for k in names}
               for stage, names in strict.PARTS.items()}
    for person in example["structure"].values():
        person.update(legs=2, arms=2)
    example["structure"].update(orphan_legs=0, orphan_arms=0)
    example["preserve"]["overall"] = 4
    return example


@pytest.mark.parametrize("part", ["arm", "leg"])
def test_counts_override_perfect_scores_without_mutating_raw_observations(part):
    data = clean()
    assert strict.adjudicate(data)["decision"] == "pass"
    data["structure"]["p2_body"][part + "s"] = 3
    record = strict.adjudicate(data)
    assert record["structure_flags"] == ["extra_" + part]
    assert record["overall"] == 1 and record["decision"] == "reject"
    assert record["regions"]["p2_body"]["score"] == 1
    assert data["structure"]["p2_body"]["score"] == 4
    data = clean()
    data["structure"]["orphan_" + part + "s"] = 1
    assert strict.adjudicate(data)["severe_structure"]


def test_unassessable_is_not_a_pass_or_a_missing_limb():
    data = clean()
    data["structure"]["p1_body"].update(legs=1, error="occluded_normal", score=None)
    data["hands"]["p2_left_hand"].update(error="low_resolution")
    record = strict.adjudicate(data)
    assert not record["structure_flags"] and record["decision"] == "review"
    assert record["regions"]["p2_left_hand"]["score"] is None


@pytest.mark.parametrize("stage,part,error", [
    ("hands", "p1_left_hand", "fused_fingers"), ("hands", "interaction", "merged_hands"),
    ("face", "p2_face", "eye_deformation"), ("structure", "p1_body", "residual_limb"),
])
def test_obvious_anatomical_errors_cannot_get_high_scores(stage, part, error):
    data = clean()
    data[stage][part]["error"] = error
    result = strict.adjudicate(data)
    assert result["overall"] == 1 and result["regions"][part]["score"] == 1
    assert result["overall_raw"] == 4


@pytest.mark.parametrize("field,value", [("error", "wrist_disconnect"), ("score", True),
                                         ("arms", -1), ("legs", 2.0), ("evidence", "")])
def test_bad_structure_fields_are_invalid(field, value):
    data = clean()["structure"]
    data["p1_body"][field] = value
    with pytest.raises(ValueError):
        strict.validate("structure", data)


def test_candidate_context_covers_target_and_detection_even_at_edge():
    left, top, right, bottom = strict.context_box([(0, 959, 19, 990), (162, 852, 210, 996)], (736, 544), 112)
    assert left == 0 and right >= 210 and top <= 852 and 996 <= bottom <= 1000
    assert (bottom - top) * 736 / 1000 >= 112


def test_interaction_is_wider_than_individual_hands():
    anchors = [SimpleNamespace(region_id=f"p{i}:{side}_hand", body_part=side + "_hand",
                               bbox=(495, 357, 515, 390)) for i in (1, 2) for side in ("left", "right")]
    matched = {s.region_id: {"bbox_1000": None} for s in anchors}
    crops = strict.inputs("hands", object(), [], anchors, matched, (736, 544))[1:]
    assert len(crops) == 5
    assert all(c.box != crops[-1].box for c in crops[:-1])
    assert (crops[-1].box[2] - crops[-1].box[0]) * 544 / 1000 >= 224
