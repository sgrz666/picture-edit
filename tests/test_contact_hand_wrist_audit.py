import pytest

from scripts.audit.audit_contact_hand_wrist_regions import build_wrist_audit, summarize_wrist_rows


def test_wrist_audit_reports_coverage_floor_and_groups():
    rows = [
        {"id": "a", "mode": "global", "context_kind": None, "category": "left", "motion_bin": "small",
         "subject": "s1", "wrist_tokens": 2.},
        {"id": "b", "mode": "local", "context_kind": "source", "category": "both", "motion_bin": "large",
         "subject": "s1", "wrist_tokens": 0.},
        {"id": "c", "mode": "local", "context_kind": "synthetic", "category": "both", "motion_bin": "large",
         "subject": "s2", "wrist_tokens": .25},
    ]
    result = summarize_wrist_rows(rows)
    assert result["rows"] == 3 and result["nonzero_wrist_rows"] == 2
    assert result["coverage"] == pytest.approx(2 / 3)
    assert result["nonzero_below_half_token"] == 1
    assert result["groups"]["local/source/both/large/s1"]["rows"] == 1


def test_wrist_audit_output_keeps_count_separate_from_row_details():
    rows = [{"id": "a", "mode": "global", "context_kind": None, "category": "left", "motion_bin": "small",
             "subject": "s1", "wrist_tokens": 2.}]
    result = build_wrist_audit("manifest.jsonl", "a" * 64, rows)
    assert result["rows"] == 1 and result["row_details"] == rows
