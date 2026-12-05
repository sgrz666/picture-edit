from scripts.eval.check_contact_hand_s1_admission import admission_checks


def _review(cases=2):
    rows = []
    for index in range(cases):
        for arm in ("baseline", "lora"):
            rows.append({"case": f"case-{index}", "seed": (42, 43, 44)[index % 3], "arm": arm,
                         "finger_count_score": 2, "fusion_score": 2,
                         "identity_score": 2, "occlusion_score": 2})
    return {"status": "scored", "results": rows}


def test_s1_admission_requires_both_gates_ablations_and_independent_reviews():
    receipts = [{"id": f"case-{index}", "seed": (42, 43, 44)[index % 3],
                 "interhand": {"quality": {"category": ("left", "right", "interacting", "interacting_partial")[index % 4]}}}
                for index in range(4)]
    checks, _ = admission_checks(
        {"passed": True, "adapter_sha256": "adapter"},
        {"passed": True, "adapter_sha256": "adapter"},
        {"passed": True}, _review(4), {"passed": True, "independently_labeled": True, "cases": 10},
        receipts, "adapter", min_review_cases=4,
    )
    assert all(checks.values()), checks
    assert checks["anonymous_identity_not_regressed"]
    assert checks["anonymous_occlusion_not_regressed"]


def test_s1_admission_blocks_missing_contact_labels_or_one_sided_review():
    receipts = [{"id": "case", "seed": 42,
                 "interhand": {"quality": {"category": "interacting_partial"}}}]
    checks, _ = admission_checks(
        {"passed": True, "adapter_sha256": "adapter"},
        {"passed": True, "adapter_sha256": "adapter"},
        {"passed": True}, _review(1), {"passed": False, "independently_labeled": False, "cases": 0},
        receipts, "adapter", min_review_cases=1,
    )
    assert not checks["independent_contact_subset_passed"]
