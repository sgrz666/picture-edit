from src.pose_control.qwen21_semantic_rl.correction_runner import _bad_region


def _judged(score, correction="", confidence=.9):
    return {"regions": [{"region_id": "p1:left_hand", "body_part": "left_hand", "evaluable": True,
                          "score": score, "confidence": confidence, "correction_prompt": correction}]}


def test_repair_choice_uses_all_visible_votes_before_filtering_for_actionable_feedback():
    assert _bad_region([_judged(1, "Separate the fingers"), _judged(4), _judged(4)], .6) is None
    assert _bad_region([_judged(1, "Separate the fingers", .4), _judged(2, "Show five digits")], .6) is None
    selected, original = _bad_region([_judged(1, "Repair fingers"), _judged(2, "Show five digits"),
                                      _judged(2, "Show relaxed fingers")], .6)
    assert selected["score"] == 2 and selected["correction_prompt"]
    assert selected in original["regions"]
