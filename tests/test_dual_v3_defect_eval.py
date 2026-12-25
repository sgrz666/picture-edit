"""Contract & regression unit tests for Dual-Person V3 Hand/Face Defect Evaluation (2026-12-25).

Covers every test case required by Section 5 of docs/双人V3手脸异常模型下载与离线评测任务书_20261225.md:
- Wrong person attribution (box falls on p2 when evaluating p1)
- Left/right hand swap detection
- Normal occlusion handling (abstention vs false penalty)
- Missing response / malformed JSON / truncated output -> technical_failure counted in end-to-end FN
- Duplicate overlapping boxes (1-to-1 Hungarian matching prevents TP double-counting)
- Transposed coordinates ([y0,x0,y1,x1] vs [x0,y0,x1,y1] on non-square image)
- Unexecuted arm -> N/A (never zero-filled)
- Free-text negation/uncertainty classifier (not naive keyword matching)
- Idempotent resume (no overwrite / no double counting)
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

EXP_SCRIPTS = Path(__file__).resolve().parent.parent / "experiments/双人手脸畸形检测与身份保持离线对照-20261225/scripts"


def _load(name: str, filename: str):
    p = EXP_SCRIPTS / filename
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


eval_mod = _load("eval_mod", "09_evaluate_all_arms.py")
sdg_mod = _load("sdg_mod", "03_run_sdg.py")
ma_mod = _load("ma_mod", "04_run_magicassessor.py")
s3_mod = _load("s3_mod", "11_evaluate_stage3_holdout.py")


def test_wrong_person_box_not_counted_as_hit():
    """A defect box on person 2's hand must NOT match person 1's hand."""
    gt_p1_hand = [{"box_xyxy": [100, 500, 220, 620], "category": "hand"}]
    pred_on_p2_hand = [{"box_xyxy": [700, 500, 820, 620], "category": "hand"}]
    res = eval_mod.match_one_to_one_iou(gt_p1_hand, pred_on_p2_hand, iou_thresh=0.50)
    assert res["tp"] == 0
    assert res["fp"] == 1
    assert res["fn"] == 1


def test_left_right_hand_swap_not_counted_as_hit():
    """Swapped left/right hand slots with disjoint boxes must not match each other."""
    gt_left = [{"box_xyxy": [120, 400, 240, 520], "category": "hand"}]
    pred_right = [{"box_xyxy": [320, 400, 440, 520], "category": "hand"}]
    res = eval_mod.match_one_to_one_iou(gt_left, pred_right, iou_thresh=0.50)
    assert res["tp"] == 0 and res["fp"] == 1 and res["fn"] == 1


def test_duplicate_boxes_one_to_one_prevents_double_tp():
    """Two nearly identical predicted boxes over 1 GT hand must yield TP=1, FP=1 (never TP=2)."""
    gt = [{"box_xyxy": [100, 100, 200, 200], "category": "hand"}]
    preds = [
        {"box_xyxy": [102, 98, 198, 202], "category": "hand"},
        {"box_xyxy": [101, 101, 199, 199], "category": "hand"},
    ]
    res = eval_mod.match_one_to_one_iou(gt, preds, iou_thresh=0.50)
    assert res["tp"] == 1
    assert res["fp"] == 1
    assert res["fn"] == 0


def test_normal_occlusion_separated_and_pos_abstain_counted_as_fn():
    """Occluded GT (gt_pos=None) is reported separately; positive abstention & tech_fail count in FN."""
    records = [
        {"task_id": "Task_002", "gt_pos": True, "gt_group": "fused_fingers", "pred_status": "abnormal"},
        {"task_id": "Task_002", "gt_pos": True, "gt_group": "fused_fingers", "pred_status": "unassessable"},
        {"task_id": "Task_002", "gt_pos": True, "gt_group": "narrow_adhesion", "pred_status": "technical_failure"},
        {"task_id": "Task_002", "gt_pos": False, "gt_group": "normal_closed_fingers", "pred_status": "normal"},
        {"task_id": "Task_002", "gt_pos": False, "gt_group": "natural_separated", "pred_status": "abnormal"},
        {"task_id": "Task_002", "gt_pos": None, "gt_group": "unassessable_occluded", "pred_status": "unassessable"},
        {"task_id": "Task_002", "gt_pos": None, "gt_group": "unassessable_occluded", "pred_status": "abnormal"},
    ]
    m = eval_mod.evaluate_binary_bucket(records)
    assert m["pos_total"] == 3
    assert m["tp"] == 1
    assert m["fn"] == 2
    assert m["fn_via_abstain"] == 1
    assert m["fn_via_tech_fail"] == 1
    assert m["neg_total"] == 2
    assert m["fp"] == 1
    assert m["occluded_total"] == 2
    assert m["occluded_abstain_rate"] == 0.5
    assert m["occluded_fp_rate"] == 0.5


def test_missing_or_malformed_response_is_technical_failure():
    """Missing record, missing <answer>, or invalid JSON must become technical_failure."""
    norm_missing = eval_mod.normalize_arm_item("4_缺陷框_SDG-GRPO", None, "hand", eval_mod.FROZEN_RULES)
    assert norm_missing["screen_status"] == "technical_failure"

    boxes, err = sdg_mod.parse_sdg_response("<think>cut off before answer", require_importance=True)
    assert boxes is None and err == "missing_complete_answer_block"

    boxes2, err2 = sdg_mod.parse_sdg_response("<answer>[{\"box_2d\": [900, 100, 100, 200], \"label\": \"artifact\", \"description\": \"bad\", \"importance\": 50}]</answer>", require_importance=True)
    assert boxes2 is None and "non_positive_area" in err2

    parsed_ma, err_ma = ma_mod.parse_magicassessor_response("<think>no boxed output here</think>")
    assert parsed_ma is None and err_ma == "missing_boxed_block"


def test_transposed_coordinate_detection_on_nonsquare_image():
    """On a 1000x2000 non-square image, transposed [y0,x0,y1,x1] must be distinguished from [x0,y0,x1,y1]."""
    wh = [1000, 2000]
    # True hand ROI in pixel coords: x=[100..250], y=[1200..1500] -> norm xyxy=[100, 600, 250, 750]
    gt_roi = [100, 1200, 250, 1500]
    priv_by_key = {
        ("Task_002", "C01", "p1:left_hand"): {"crop_xyxy": gt_roi},
        ("Task_002", "C01", "p1:right_hand"): {"crop_xyxy": [700, 1200, 850, 1500]},
        ("Task_002", "C01", "p2:left_hand"): {"crop_xyxy": [100, 200, 200, 300]},
        ("Task_002", "C01", "p2:right_hand"): {"crop_xyxy": [700, 200, 800, 300]},
        ("Task_002", "C01", "p1:face"): {"crop_xyxy": [150, 300, 300, 450]},
        ("Task_002", "C01", "p2:face"): {"crop_xyxy": [650, 300, 800, 450]},
    }
    # Case A: model emits [x0,y0,x1,y1]
    preds_xy = {
        ("Task_002", "C01", "full"): {
            "orig_wh": wh,
            "parse_error": None,
            "boxes": [{"box_2d_raw": [100, 600, 250, 750], "label": "artifact", "description": "malformed hand fingers"}],
        }
    }
    chk_xy = eval_mod.detect_sdg_coord_order(preds_xy, priv_by_key, ["Task_002"])
    assert chk_xy["verified_coord_order"] == "xyxy_0_1000"
    assert chk_xy["mean_best_roi_iou_as_xyxy"] > 0.95

    # Case B: model emits transposed [y0,x0,y1,x1]
    preds_yx = {
        ("Task_002", "C01", "full"): {
            "orig_wh": wh,
            "parse_error": None,
            "boxes": [{"box_2d_raw": [600, 100, 750, 250], "label": "artifact", "description": "malformed hand fingers"}],
        }
    }
    chk_yx = eval_mod.detect_sdg_coord_order(preds_yx, priv_by_key, ["Task_002"])
    assert chk_yx["verified_coord_order"] == "yxyx_0_1000"
    assert chk_yx["mean_best_roi_iou_as_yxyx"] > 0.95


def test_negation_aware_free_text_classifier():
    """Negated defect phrases like 'no fused fingers' must NOT trigger abnormal."""
    pat = eval_mod.FROZEN_RULES["sdg_grpo"]["finger_adhesion_desc_regex"]
    assert eval_mod.classify_free_text_verdict("There are no fused fingers and boundaries are clean.", pat) == "normal"
    assert eval_mod.classify_free_text_verdict("The index and middle fingers are fused together.", pat) == "abnormal"
    assert eval_mod.classify_free_text_verdict("The hand is too occluded to assess clearly.", pat) == "unassessable"


def test_unexecuted_glimmer_dir_returns_not_run_not_zero(tmp_path: Path):
    """Unexecuted arm directory must return status='not_run' with None metrics, never zero-filled."""
    res = eval_mod.evaluate_glimmer_dir(tmp_path / "does_not_exist", {}, ["Task_002"])
    assert res["status"] == "not_run"
    assert res["valid_files"] == 0


def test_idempotent_resume_does_not_double_count(tmp_path: Path):
    """load_completed_ids and load_jsonl_by_anon must ignore duplicate resume lines without overwriting."""
    p = tmp_path / "predictions.jsonl"
    p.write_text(
        json.dumps({"anon_id": "INP_0001", "score": 0.9}) + "\n"
        + json.dumps({"anon_id": "INP_0001", "score": 0.1}) + "\n"
        + json.dumps({"anon_id": "INP_0002", "score": 0.5}) + "\n",
        encoding="utf-8",
    )
    done = sdg_mod.load_completed_ids(p)
    assert done == {"INP_0001", "INP_0002"}
    loaded = eval_mod.load_jsonl_by_anon(p)
    assert len(loaded) == 2
    assert loaded["INP_0001"]["score"] == 0.9  # preserves first committed record


def test_stage3_credit_extraction_and_unexecuted_arm_returns_na():
    """Stage 3 credit parser separates severe historical errors and marks unexecuted strategies N/A."""
    dummy_credit = {
        "candidates": [
            {
                "global_rewards": {"pose": 0.9, "identity": 0.8, "background": 0.7, "judge_overall": 0.5, "judge_hand": 0.4, "judge_face": 0.9},
                "critique": {"data": {"regions": [{"region_id": "p1:left_hand", "error_type": "fused_fingers"}]}},
            },
            {
                "global_rewards": {"pose": 0.85, "identity": 0.8, "background": 0.7, "judge_overall": 0.9, "judge_hand": 0.9, "judge_face": 0.9},
                "critique": {"data": {"regions": [{"region_id": "p1:left_hand", "error_type": "normal_occlusion"}]}},
            },
        ]
    }
    refs = s3_mod.extract_credit_candidate_ref(dummy_credit)
    assert refs["C01"]["has_severe_hist_error"] is True
    assert refs["C02"]["has_severe_hist_error"] is False
    replay = s3_mod.compute_stage3_8_choose_1({"Holdout_01": refs}, {})
    assert replay["baseline_non_judge"]["status"] == "evaluated"
    assert replay["baseline_non_judge"]["per_group"]["Holdout_01"]["selected_candidate"] == "C01"
    assert replay["pure_vision_hadm"]["status"] == "N/A_missing_arm"
    assert replay["vision_hadm_plus_magicassessor_review"]["status"] == "N/A_missing_arm"
