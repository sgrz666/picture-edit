from scripts.audit.audit_contact_hand_feature_cache import compare_cache_keys


def test_feature_cache_audit_allows_unsampled_but_rejects_unexpected_keys():
    result = compare_cache_keys({"a", "b"}, {"a"})
    assert result["passed"] and result["unexpected_keys"] == [] and result["unsampled_expected_keys"] == 1
    result = compare_cache_keys({"a", "b"}, {"c"})
    assert not result["passed"] and result["unexpected_keys"] == ["c"]
