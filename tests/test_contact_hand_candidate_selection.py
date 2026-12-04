from scripts.eval.select_contact_hand_candidate import rank_dual_gate_candidates


def test_candidate_ranking_requires_both_gates_then_uses_3d_and_wrist():
    candidates = [
        {"arm": "a", "gate_passed": True, "gate3d_passed": True, "relative_delta": .02, "wrist": .22},
        {"arm": "b", "gate_passed": True, "gate3d_passed": True, "relative_delta": .01, "wrist": .21},
        {"arm": "c", "gate_passed": False, "gate3d_passed": True, "relative_delta": -.5, "wrist": .9},
    ]
    ranked = rank_dual_gate_candidates(candidates)
    assert [row["arm"] for row in ranked] == ["b", "a"]
