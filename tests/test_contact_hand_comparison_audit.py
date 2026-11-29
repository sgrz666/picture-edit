from scripts.eval.audit_contact_hand_comparisons import compare_receipts


def _receipt(arm, baseline, adapted):
    return {"id": "pair", "seed": 42, "arm": arm, "steps": 40, "mode": "global-local",
            "png_sha256": {"source": "source", "target": "target", "baseline": baseline, "lora": adapted}}


def test_comparison_audit_requires_identical_native_baseline():
    result = compare_receipts({"enhanced": [_receipt("lora", "native", "a")],
                               "control": [_receipt("lora", "native", "b")]})
    assert result["passed"] and result["cases"] == 1
    result = compare_receipts({"enhanced": [_receipt("lora", "native-a", "a")],
                               "control": [_receipt("lora", "native-b", "b")]})
    assert not result["passed"] and not result["checks"]["identical_native_inputs_and_baseline"]
