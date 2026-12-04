import pytest

from scripts.eval.score_contact_hand_blind_review import summarize_blind_reviews, unblind_reviews


def test_blind_review_unblinds_without_exposing_arm_in_input():
    review = [{"case": "p", "seed": 42, "label": "A", "finger_count_score": "0",
               "fusion_score": "1", "occlusion_score": "2", "identity_score": "1", "preference": "B"}]
    key = [{"case": "p", "seed": 42, "label": "A", "arm": "baseline"}]
    rows = unblind_reviews(review, key)
    assert rows[0]["arm"] == "baseline"
    summary = summarize_blind_reviews(rows)["baseline"]
    assert summary["reviews"] == 1 and summary["finger_count_mean"] == 0
    assert summary["severe_finger_error_rate"] == 1 and summary["preference_selected_rate"] == 0


def test_blind_review_rejects_incomplete_scores():
    with pytest.raises(ValueError, match="missing"):
        unblind_reviews([{"case": "p", "seed": 42, "label": "A"}],
                        [{"case": "p", "seed": 42, "label": "A", "arm": "baseline"}])
