"""Stage 3 correction acceptance under comparable, independently scored evidence."""

from copy import deepcopy
import json

import pytest

from src.pose_control.qwen21_semantic_rl.config import CorrectionConfigSpec


TARGET = "p1:left_hand"


def _region(region_id, part, score, **changes):
    return {
        "region_id": region_id, "person_id": "p1", "body_part": part,
        "evaluable": True, "visibility": "visible", "score": score, "confidence": 0.9,
        "bbox": [40, 50, 400, 500], "error_type": "none", "visual_evidence": "Fixture evidence",
        "diagnosis": "", "correction_prompt": "", "preserve_constraints": [], **changes,
    }


@pytest.fixture
def evidence():
    before = {
        "regions": [_region(TARGET, "left_hand", 2, error_type="fused_fingers"),
                    _region("p1:right_hand", "right_hand", 4), _region("p1:face", "face", 3)],
        "preservation": {"pose": 3, "identity": 4, "clothing": 4, "background": 4},
        "overall": 3, "summary": "Correction gate fixture",
    }
    after = deepcopy(before)
    after["regions"][0].update(score=3, error_type="none")
    independent = {"pose_oks": 0.75, "identity_cosine": 0.52, "background": 0.95, "hand_plausibility": 0.9,
                   "background_reference": "source_a", "background_source_index": 0}
    return before, after, independent, dict(independent)


def _evaluate(evidence):
    from src.pose_control.qwen21_semantic_rl.gates import evaluate_correction_gate

    before, after, independent_before, independent_after = evidence
    return evaluate_correction_gate(
        before, after, region_id=TARGET, independent_before=independent_before,
        independent_after=independent_after, cfg=CorrectionConfigSpec(),
    )


def test_gate_uses_fractional_target_scores_and_inclusive_drop_boundaries(evidence):
    before, after, independent_before, independent_after = evidence
    before["regions"][0].update(score_value=2.4, score_source="logprob_expected", confidence=0.6)
    after["regions"][0].update(score_value=3.15, score_source="logprob_expected", confidence=0.6)
    independent_before["identity_cosine"] = -0.2
    independent_after.update(pose_oks=0.72, identity_cosine=-0.23, background=0.92)

    gate = _evaluate(evidence)
    assert gate["passed"] is True and gate["reasons"] == []
    assert gate["target"]["delta"] == pytest.approx(0.75)
    assert gate["target"]["before_raw_score"] == 2
    assert gate["independent"]["identity_cosine"]["before"] == -0.2
    assert gate["independent"]["identity_cosine"]["delta"] == pytest.approx(-0.03)
    assert gate["preservation"]["clothing"]["delta"] == 0
    json.dumps(gate, allow_nan=False)


def test_raw_gain_does_not_override_a_short_effective_gain(evidence):
    before, after, _, _ = evidence
    before["regions"][0].update(score_value=2.3, score_source="logprob_expected")
    after["regions"][0].update(score_value=3.0, score_source="logprob_expected", confidence=0.59)
    after["overall"] = 2

    gate = _evaluate(evidence)
    assert gate["passed"] is False
    assert "target_after_low_confidence" in gate["reasons"]
    assert "target_gain_below_minimum" in gate["reasons"]
    assert "overall_drop_exceeded" in gate["reasons"]


@pytest.mark.parametrize("error_type", ["missing_abnormal", "penetration", "fused_fingers", "face_structure"])
def test_new_severe_structural_error_blocks_a_target_improvement(evidence, error_type):
    _, after, _, _ = evidence
    region = after["regions"][2 if error_type == "face_structure" else 1]
    region.update(score=1, score_value=1.5, score_source="logprob_expected", error_type=error_type)
    if error_type == "missing_abnormal":
        region.update(visibility="missing_abnormal", bbox=None)

    gate = _evaluate(evidence)
    assert gate["passed"] is False
    assert "new_severe_region_error" in gate["reasons"]
    assert [row["region_id"] for row in gate["new_severe_regions"]] == [region["region_id"]]


def test_normal_secondary_occlusion_is_not_a_severe_error(evidence):
    _, after, _, _ = evidence
    after["regions"][1].update(score=None, evaluable=False, visibility="occluded_normal", error_type="normal_occlusion")
    gate = _evaluate(evidence)
    assert gate["passed"] is True
    assert gate["new_severe_regions"] == []


def test_normal_occlusion_of_target_cannot_count_as_a_gain(evidence):
    _, after, _, _ = evidence
    after["regions"][0].update(score=None, evaluable=False, visibility="occluded_normal", error_type="normal_occlusion")
    gate = _evaluate(evidence)
    assert gate["passed"] is False
    assert "target_after_ineligible" in gate["reasons"]
    assert gate["target"]["delta"] is None
    assert gate["new_severe_regions"] == []


@pytest.mark.parametrize(("metric", "value", "reason"), [
    ("pose_oks", None, "pose_oks_unavailable"),
    ("identity_cosine", float("nan"), "identity_cosine_invalid"),
    ("background", 0.90, "background_drop_exceeded"),
])
def test_required_independent_scores_fail_on_missing_invalid_or_degraded_evidence(evidence, metric, value, reason):
    _, _, _, independent_after = evidence
    independent_after[metric] = value
    gate = _evaluate(evidence)
    assert gate["passed"] is False
    assert reason in gate["reasons"]
    if value is None or metric == "identity_cosine":
        assert gate["independent"][metric]["delta"] is None
    json.dumps(gate, allow_nan=False)


def test_background_comparison_requires_source_a_when_provenance_is_recorded(evidence):
    _, _, _, independent_after = evidence
    independent_after.update(background_reference="source_b", background_source_index=1)
    gate = _evaluate(evidence)
    assert "background_reference_mismatch" in gate["reasons"]
    assert gate["passed"] is False
    assert gate["independent"]["background"]["delta"] is None


def test_preservation_requires_paired_identity_clothing_and_background_scores(evidence):
    _, after, _, _ = evidence
    after["preservation"].update(identity=3, clothing=None)
    gate = _evaluate(evidence)
    assert gate["passed"] is False
    assert "preservation_identity_degraded" in gate["reasons"]
    assert "preservation_clothing_unavailable" in gate["reasons"]


@pytest.mark.parametrize(("before", "after"), [(None, None), (None, 1.0)])
def test_hand_plausibility_unmeasurable_before_has_no_claimed_gain(evidence, before, after):
    _, _, independent_before, independent_after = evidence
    independent_before["hand_plausibility"] = before
    independent_after["hand_plausibility"] = after
    gate = _evaluate(evidence)
    assert gate["passed"] is True
    assert gate["independent"]["hand_plausibility"]["status"] == "not_applicable"
    assert gate["independent"]["hand_plausibility"]["delta"] is None


@pytest.mark.parametrize(("before", "after", "status", "reason"), [
    (0.9, 0.88, "measured", "hand_plausibility_degraded"),
    (0.9, None, "palm_joints_missing", "hand_plausibility_lost"),
    (0.0, 0.0, "candidate_miss", "hand_plausibility_lost"),
])
def test_hand_gate_rejects_degradation_and_new_misses(evidence, before, after, status, reason):
    _, _, independent_before, independent_after = evidence
    independent_before["hand_plausibility"] = before
    independent_after.update(hand_plausibility=after, hand_plausibility_status=status)
    gate = _evaluate(evidence)
    assert gate["passed"] is False
    assert reason in gate["reasons"]


def test_invalid_enriched_critique_fails_without_falling_back_to_raw_score(evidence):
    _, after, _, _ = evidence
    after["regions"][0].update(score_value=float("inf"), score_source="logprob_expected")
    gate = _evaluate(evidence)
    assert gate["passed"] is False
    assert "after_critique_invalid" in gate["reasons"]
    assert gate["target"]["delta"] is None
    json.dumps(gate, allow_nan=False)


def _arm_records(evidence):
    good = _evaluate(evidence)
    unchanged = deepcopy(evidence)
    unchanged[1]["regions"][0] = deepcopy(unchanged[0]["regions"][0])
    control = _evaluate(unchanged)
    return [{"case_id": f"case-{case}", "arm": arm, "gate": deepcopy(good if arm == "A4" else control)}
            for case in range(3) for arm in ("A0", "A1", "A4", "A5", "A6")]


def test_paired_teacher_rule_requires_majority_gain_and_higher_gate_rate(evidence):
    from src.pose_control.qwen21_semantic_rl.gates import paired_teacher_evidence

    records = _arm_records(evidence)
    summary = paired_teacher_evidence(records)
    assert summary["stable"] is True
    assert summary["stable_arms"] == ["A4"]
    assert summary["expected_cases"] == summary["complete_cases"] == 3
    pair = summary["comparisons"]["A4"]["A0"]
    assert pair["target"]["wins"] == 3
    assert pair["target"]["median_difference"] == 1
    assert pair["gate"]["teacher_pass_rate"] == 1
    assert pair["gate"]["control_pass_rate"] == 0
    assert summary["comparisons"]["A5"]["A0"]["stable"] is False


def test_paired_teacher_rule_retains_censored_cases_and_missing_arms(evidence):
    from src.pose_control.qwen21_semantic_rl.gates import paired_teacher_evidence

    records = _arm_records(evidence)
    censored = deepcopy(evidence)
    censored[3]["pose_oks"] = None
    records[0]["gate"] = _evaluate(censored)
    records.pop()
    summary = paired_teacher_evidence(records)

    assert summary["stable"] is False
    assert summary["expected_cases"] == 3
    assert summary["complete_cases"] == 1
    assert summary["incomplete_case_ids"] == ["case-0", "case-2"]
    assert summary["comparisons"]["A4"]["A0"]["gate"]["paired_cases"] == 2
    assert summary["comparisons"]["A4"]["A6"]["matched_cases"] == 2
