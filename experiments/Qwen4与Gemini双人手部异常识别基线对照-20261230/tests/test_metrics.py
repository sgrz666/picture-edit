"""Offline tests for denominators, abstention, pairing and the frozen release."""

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import metrics as m  # noqa: E402


def test_unread_is_not_a_true_negative_or_a_recalled_case():
    rows = [
        dict(y=y, p=p)
        for y, p in [
            (True, True),
            (True, None),
            (False, None),
            (False, True),
            (None, True),
            (None, False),
        ]
    ]
    s = m.measure(rows, "y", lambda r: r["p"])
    assert (s["tp"], s["missed"], s["abstain_p"], s["abstain_n"]) == (1, 1, 1, 1)
    assert (s["recall"], s["normal_alarm_rate"], s["precision"], s["f1"]) == (
        0.5,
        0.5,
        0.5,
        0.5,
    )
    assert (s["total_alarms"], s["unknown"], s["unknown_alarms"]) == (3, 2, 1)


def test_empty_denominators():
    s = m.measure([], "gap", lambda r: True)
    assert s["recall"] is s["precision"] is s["normal_alarm_rate"] is s["f1"] is None


def test_incremental_reviews_do_not_recount_existing_image():
    rows = [
        dict(id=str(i), slot=str(j), gap=y, a=a, b=b)
        for i, j, y, a, b in [
            (1, 1, True, True, True),
            (1, 2, True, False, True),
            (2, 1, False, None, True),
            (3, 1, None, None, True),
        ]
    ]
    c = m.combinations(rows, "gap", "a", "b")
    assert c["added_hits"] == [["1", "2"]]
    assert c["added_normal"] == c["added_unknown"] == 1
    assert c["new_images"] == ["2", "3"]
    assert c["either"]["tp"] == 2 and c["both"]["tp"] == 1


def test_normal_closed_is_distinct_from_adhesion():
    assert [m.positive(x) for x in m.LABELS] == [False, False, True, True, None]
    with pytest.raises(ValueError):
        m.positive("other")


def test_intersection_excludes_touching_edges():
    assert not m.intersect([0, 0, 10, 20], [[10, 0, 21, 30]])
    assert m.intersect([0, 0, 10, 20], [[9, 0, 21, 30]])


def test_export():
    path = ROOT / "output"
    rows = m.read_rows(path / "decisions.csv")
    s = m.summarize(rows)
    assert s == json.loads((path / "summary.json").read_bytes())
    assert len({r["png"] for r in rows}) == 320 and len({r["full"] for r in rows}) == 80
    assert all(
        r["gs_fusion"] is None and r["qs_fusion"] is None
        for r in rows
        if r["severe"] is None
    )
    g = s["gap"]["paired"]["gs_fusion"]
    assert (g["p"], g["tp"], g["n"], g["fp"], g["abstain_p"] + g["abstain_n"]) == (
        10,
        8,
        91,
        8,
        8,
    )
    g = s["severe"]["paired"]["gs_severe"]
    assert (g["p"], g["tp"], g["n"], g["fp"]) == (7, 6, 153, 18)
    assert s["roi"]["all"]["unknown"] == 126
    assert s["roi"]["all"]["p"] == 22
    assert s["roi"]["all"]["n"] == 172
    assert (
        s["gap"]["paired"]["roi_fusion"]["tp"] + s["roi"]["extra_40"]["tp"]
        == s["roi"]["all"]["tp"]
    )
    assert all(
        m.summarize(list(reversed(rows)))[kind]["paired"] == s[kind]["paired"]
        for kind in ("gap", "severe")
    )
    with pytest.raises(ValueError):
        m.summarize(rows[:-1] + [rows[0]])


def test_bindings_and_score_ranges():
    rows = m.read_rows(ROOT / "output/decisions.csv")
    bad = [r for r in rows if r["severe"]]
    assert len(bad) == 7
    assert all(3.9 <= float(r["qs_score"]) <= 4 for r in bad)
    assert not any(r["qs_severe"] is True for r in rows)
    assert all(
        not r["qg_valid"] and r["qg_error"] != r["defect"]
        for r in bad
        if r["qg_severe"]
    )
    candidates = m.candidate_flags(rows[:160])
    assert len(candidates) == 40
    assert sum(bool(c["severe"]) for c in candidates) == 6
    assert sum(bool(c["gs_severe"]) and c["severe"] for c in candidates) == 6


def test_protocol_and_run_hashes():
    results = ROOT / "output"
    counts = json.loads((results / "protocol.json").read_bytes())
    assert [
        (counts[m]["valid"], counts[m]["n"])
        for m in ("gemini_group", "qwen_group", "gemini_single", "qwen_single")
    ] == [(6, 6), (2, 6), (37, 40), (40, 40)]
    audit = json.loads((results / "audit.json").read_bytes())
    assert sum(r["verified"] for r in audit.values()) == 774
    assert all(r["multimodal_loaded"] and not r["truncated"] for r in audit.values())
    rois = [r["batches"]["roi"] for r in audit.values() if "roi" in r["batches"]]
    assert len(rois) == 2 and rois[0]["request_hash"] == rois[1]["request_hash"]
    assert rois[0]["response_hash"] != rois[1]["response_hash"]
    assert rois[0]["prompt_max"] < rois[1]["prompt_min"]
    controls = json.loads((results / "controls.json").read_bytes())
    assert controls["whole"]["all"]["tp"] == 3
    assert controls["whole"]["posthoc_count"]["all"]["tp"] == 10
    assert (
        controls["whole"]["without_task9"]
        == controls["whole"]["posthoc_count"]["without_task9"]
    )
    assert controls["roi_1024"]["all"]["total_alarms"] == 0
    assert controls["group_variation"]["qg"]["eight_equal"] == 14


def test_relative_order_and_high_effort():
    import rank

    out = ROOT / "output"
    results = rank.evaluate(m.read_rows(out / "decisions.csv"))
    assert results == json.loads((out / "rank.json").read_bytes())
    assert all(sum(vals.values()) == 47 for vals in results["severe"].values())
    assert results["severe"]["qs"] == dict(
        correct=18, reversed=11, tied=18, unavailable=0
    )
    high = json.loads((out / "thinking.json").read_bytes())
    assert high["status"]["verified"] == high["status"]["reasoning_nonempty"] == 16
    assert high["status"]["valid"] == 15
    assert high["severe"]["all"]["high"]["tp"] == high["gap"]["all"]["high"]["tp"] == 0
    assert len(high["severe_examples"]) == 7
