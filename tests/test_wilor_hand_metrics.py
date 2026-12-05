import numpy as np
import pytest
import torch
from types import SimpleNamespace

from scripts.eval.score_contact_hand_wilor import _target_hands

from src.evaluation.wilor import match_hand_detections, wrist_relative_mpjpe
from scripts.eval.score_contact_hand_wilor import summarize_wilor_results


def test_wrist_relative_mpjpe_is_translation_invariant_and_in_mm():
    gt = np.zeros((21, 3), dtype=np.float32)
    gt[:, 0] = np.arange(21) * .01
    pred = gt.copy()
    pred[1:, 0] += .002
    pred += [1., 2., 3.]
    valid = np.ones(21, dtype=bool)
    assert wrist_relative_mpjpe(gt, pred, valid) == pytest.approx(2.0 * 20 / 21, abs=1e-3)


def test_target_hands_accept_receipt_two_list_shape():
    gt = torch.zeros(2, 21, 3)
    gt[..., 0] = torch.arange(21) * .01
    condition = SimpleNamespace(joints_3d=gt, joint_3d_valid=torch.ones(2, 21, dtype=torch.bool),
                                visible=torch.zeros(2, 21, dtype=torch.bool))
    hands = [[[10. + index, 20.] for index in range(21)],
             [[30. + index, 40.] for index in range(21)]]
    result = _target_hands(condition, hands)
    assert len(result) == 2 and result[0]["eligible"] and result[1]["eligible"]
    np.testing.assert_allclose(result[0]["wrist_2d"], [10., 20.])


def test_wilor_summary_counts_misses_in_normalized_mpjpe_denominator():
    rows = [
        {"case": "p", "seed": 42, "side": "left", "arm": "lora", "category": "interacting", "detected": True,
         "mpjpe_mm": 20., "nmpjpe": .2},
        {"case": "q", "seed": 42, "side": "left", "arm": "lora", "category": "interacting", "detected": False,
         "mpjpe_mm": None, "nmpjpe": None},
    ]
    summary = summarize_wilor_results(rows)["lora"]
    assert summary["eligible_hands"] == 2 and summary["hand_detection_rate"] == .5
    assert summary["nmpjpe_miss_inclusive"] == pytest.approx(.6)


def test_wilor_summary_reports_joint_coverage_including_misses():
    rows = [
        {"case": "p", "seed": 42, "side": "left", "arm": "lora", "category": "interacting", "detected": True,
         "mpjpe_mm": 20., "nmpjpe": .2, "visible_joints": 21, "all_3d_valid_joints": 18,
         "mpjpe_joints": 20, "all_3d_mpjpe_joints": 17},
        {"case": "q", "seed": 42, "side": "left", "arm": "lora", "category": "interacting", "detected": False,
         "mpjpe_mm": None, "nmpjpe": None, "visible_joints": 21, "all_3d_valid_joints": 18,
         "mpjpe_joints": 0, "all_3d_mpjpe_joints": 0},
    ]
    summary = summarize_wilor_results(rows)["lora"]
    assert summary["visible_joints"] == 42 and summary["all_3d_valid_joints"] == 36
    assert summary["mpjpe_joint_coverage"] == pytest.approx(20 / 42)
    assert summary["all_3d_mpjpe_joint_coverage"] == pytest.approx(17 / 36)


def test_wilor_summary_reports_common_detected_mpjpe_delta():
    rows = [
        {"case": "p", "seed": 42, "side": "left", "arm": "baseline", "category": "left",
         "detected": True, "mpjpe_mm": 40., "nmpjpe": .2},
        {"case": "p", "seed": 42, "side": "left", "arm": "lora", "category": "left",
         "detected": True, "mpjpe_mm": 44., "nmpjpe": .22},
    ]
    common = summarize_wilor_results(rows)["lora"]["common_detected"]
    assert common["hands"] == 1 and common["baseline_mpjpe_mm"] == 40.
    assert common["adapter_mpjpe_mm"] == 44. and common["delta_mm"] == 4.


def test_hand_detection_matching_uses_side_and_nearest_wrist():
    detections = [
        {"right": False, "wrist_2d": (90., 100.)},
        {"right": False, "wrist_2d": (10., 10.)},
        {"right": True, "wrist_2d": (200., 200.)},
    ]
    matched = match_hand_detections(detections, [(12., 10.), (190., 195.)])
    assert matched[0] is detections[1] and matched[1] is detections[2]
    assert match_hand_detections(detections, [(None, None), (190., 195.)])[0] is None
