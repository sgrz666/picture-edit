"""盲审选择与原生 ROI 契约；不创建或覆盖任何媒体 fixture。"""

import copy
import importlib.util
from pathlib import Path

import pytest


MODULE = Path(__file__).resolve().parents[1] / "scripts" / "v2_review.py"


def load_review():
    assert MODULE.is_file(), "v2_review.py has not been implemented"
    spec = importlib.util.spec_from_file_location("v2_review_under_test", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def frame(clip, number, *, main=False, face=True, a="visible_clear", b="visible_clear"):
    return {"frame_id": f"{clip}_{number:06d}", "clip_id": clip, "rgb_path": f"/rgb/{clip}/{number}.png",
            "quality": {"main_pass": main, "face": {"usable": face, "bbox_xyxy": [1, 2, 20, 30]},
                        "hands": {"hand_a": {"status": a}, "hand_b": {"status": b}}}}


def samples():
    rows = [frame(f"p{i}", 0, main=True) for i in range(5)]
    for index in range(12):
        for number in range(3):
            rows.append(frame(f"n{index}", number, face=index % 2 != 0,
                              a="visible_blurry" if index % 3 == 0 else "unknown"))
    rows.extend([frame("out", 0, a="out_of_frame", b="unknown"),
                 frame("occ", 0, a="occluded", b="unknown")])
    return rows


def test_selection_includes_all_main_and_balances_negative_strata_without_duplicates():
    review = load_review()
    rows = samples()
    selected, coverage = review.select_frames(rows, limit=20)
    assert len(selected) == len({row["frame_id"] for row in selected}) == 20
    assert {row["frame_id"] for row in rows if row["quality"]["main_pass"]} <= {row["frame_id"] for row in selected}
    assert coverage["selected_positive"] == 5
    assert coverage["selected_negative"] == 15
    assert all(coverage["negative_selected_tags"][tag] > 0 for tag in ("face_failed", "visible_blurry", "unknown", "out", "occluded"))
    assert max(coverage["negative_clip_counts"].values()) <= 2


def test_selection_is_order_independent_seeded_and_blindly_mixes_classes():
    review = load_review()
    rows = samples()
    selected, _ = review.select_frames(rows, limit=20, seed=4)
    reversed_selected, _ = review.select_frames(list(reversed(rows)), limit=20, seed=4)
    assert [r["frame_id"] for r in selected] == [r["frame_id"] for r in reversed_selected]
    changed, _ = review.select_frames(rows, limit=20, seed=5)
    assert [r["frame_id"] for r in selected] != [r["frame_id"] for r in changed]
    roles = [row["quality"]["main_pass"] for row in selected]
    assert roles != sorted(roles, reverse=True)


def test_selection_honestly_reports_insufficient_stratum_and_modes():
    review = load_review()
    rows = [frame("p", 0, main=True), frame("n", 0, face=False)]
    selected, coverage = review.select_frames(rows, limit=120)
    assert len(selected) == 2
    assert coverage["shortfall"] == 118
    assert coverage["negative_available_tags"]["occluded"] == 0
    main, _ = review.select_frames(rows, mode="main")
    rejected, _ = review.select_frames(rows, mode="rejected")
    assert [r["frame_id"] for r in main] == ["p_000000"]
    assert [r["frame_id"] for r in rejected] == ["n_000000"]


def test_selection_refuses_silent_loss_of_all_positive_requirement():
    with pytest.raises(ValueError, match="positives.*limit"):
        load_review().select_frames([frame(str(i), 0, main=True) for i in range(5)], limit=4)


def test_duplicate_ids_are_rejected_before_media_outputs_can_collide():
    row = frame("p", 0, main=True)
    with pytest.raises(ValueError, match="duplicate"):
        load_review().select_frames([row, copy.deepcopy(row)])


def test_missing_hand_bbox_prefers_expected_roi_over_other_fallbacks():
    review = load_review()
    row = frame("p", 0)
    row["quality"]["hands"]["hand_a"]["evidence"] = {"expected_roi": [5, 5, 40, 40]}
    row["independent_hands"] = {"hand_a": {"expected_roi": [-2, 3, 30, 31], "bbox_xyxy": [1, 1, 12, 12]}}
    box, origin = review.region_box(row, "hand_a")
    assert box == [-2, 3, 30, 31]
    assert origin == "independent_hands.expected_roi"
    assert review.clip_box(box, 20, 25) == [0, 3, 20, 25]


def test_actual_hand_roi_is_preferred_and_missing_crops_are_explicit():
    review = load_review()
    row = frame("p", 0)
    row["quality"]["hands"]["hand_b"]["bbox_xyxy"] = [1, 2, 10, 20]
    assert review.region_box(row, "hand_b") == ([1, 2, 10, 20], "quality.hands.bbox_xyxy")
    assert review.region_box(row, "hand_a") == (None, "missing")
    assert review.clip_box([30, 0, 40, 10], 20, 20) is None


def test_generator_refuses_existing_output_before_reading_or_writing_media(tmp_path):
    review = load_review()
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        review.generate_review(tmp_path / "missing_pool", existing)
