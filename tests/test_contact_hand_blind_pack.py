from scripts.eval.build_contact_hand_blind_pack import assign_labels


def test_blind_labels_are_deterministic_balanced_and_keep_private_key():
    cases = [("pair-0", 42), ("pair-0", 43), ("pair-1", 42)]
    first = assign_labels(cases, seed=7)
    assert first == assign_labels(cases, seed=7)
    assert len(first) == 6
    for case, seed in cases:
        rows = [row for row in first if (row["case"], row["seed"]) == (case, seed)]
        assert {row["label"] for row in rows} == {"A", "B"}
        assert {row["arm"] for row in rows} == {"baseline", "lora"}
    assert {row["label"] for row in first}.issubset({"A", "B"})
