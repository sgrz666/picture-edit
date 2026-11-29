from scripts.data.merge_contact_hand_mixed import merge_rows


def test_mixed_merge_deduplicates_global_and_keeps_local_contexts():
    rows = [
        {"id": "pair", "mode": "global", "condition": {"sha256": "a"}},
        {"id": "pair", "mode": "global", "condition": {"sha256": "a"}},
        {"id": "pair-local-source", "mode": "local", "context_kind": "source"},
        {"id": "pair-local-synthetic", "mode": "local", "context_kind": "synthetic"},
        {"id": "pair-local-coarse", "mode": "local", "context_kind": "coarse"},
    ]
    merged = merge_rows(rows)
    assert [row["id"] for row in merged] == [
        "pair", "pair-local-source", "pair-local-synthetic", "pair-local-coarse",
    ]
