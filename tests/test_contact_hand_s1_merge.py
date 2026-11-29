from scripts.data.merge_contact_hand_s1 import stratified_sample


def test_s1_sampling_is_deduplicated_and_stratified():
    rows = []
    for category in ("left", "right", "interacting", "interacting_partial"):
        for motion in ("small", "medium", "large"):
            for index in range(4):
                rows.append({"key": f"{category}-{motion}-{index}", "category": category, "motion_bin": motion})
    rows.append(dict(rows[0]))
    chosen = stratified_sample(rows, {"left": 2, "right": 2, "interacting": 3, "interacting_partial": 3}, seed=42)
    assert len(chosen) == 10 and len({row["key"] for row in chosen}) == 10
    counts = {category: sum(row["category"] == category for row in chosen)
              for category in ("left", "right", "interacting", "interacting_partial")}
    assert counts == {"left": 2, "right": 2, "interacting": 3, "interacting_partial": 3}
    for category in counts:
        assert len({row["motion_bin"] for row in chosen if row["category"] == category}) >= 2
