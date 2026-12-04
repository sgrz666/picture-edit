from copy import deepcopy

from scripts.eval.check_contact_hand_validation_gate import metric_checks


def _reports():
    groups = {}
    for category in ("left", "right", "interacting", "interacting_partial"):
        groups[category] = {
            "cases": 10, "person_detected": 10, "eligible_hands": 15, "hand_detected": .8,
            "hand_pck_005": .3, "hand_pck_010": .4, "wrist_relative": .2,
            "target_mae_0_255": 4., "source_background_mae_0_255": .1,
            "ssim_target": .9, "lpips_target": .1,
        }
    baseline = {**groups["left"], "cases": 40, "person_detected": 40, "groups": deepcopy(groups)}
    adapted = deepcopy(baseline)
    adapted.update({"hand_detected": .85, "hand_pck_005": .31, "hand_pck_010": .45,
                    "wrist_relative": .21, "target_mae_0_255": 3.8,
                    "source_background_mae_0_255": .12, "ssim_target": .91, "lpips_target": .09})
    validation = {
        "pose_backend": "sdpose",
        "evaluator": {"estimator": "SDPose-Wholebody", "detector": "YOLO11x"},
        "variants": {"baseline": baseline, "lora": adapted},
    }
    groups_3d = {}
    for category in ("left", "right", "interacting", "interacting_partial"):
        groups_3d[category] = {"eligible_hands": 15, "hand_detection_rate": .8,
                               "nmpjpe_miss_inclusive": .3, "mpjpe_joint_coverage": .9,
                               "all_3d_mpjpe_joint_coverage": .8}
    baseline_3d = {**groups_3d["left"], "groups": deepcopy(groups_3d)}
    adapted_3d = deepcopy(baseline_3d)
    adapted_3d.update({"hand_detection_rate": .85, "nmpjpe_miss_inclusive": .28})
    adapted_3d["common_detected"] = {"hands": 12, "relative_delta": -.01}
    wilor = {
        "evaluator": {"backend": "wilor", "checkpoint_sha256": "a",
                      "detector_sha256": "b", "config_sha256": "c"},
        "variants": {"baseline": baseline_3d, "lora": adapted_3d},
    }
    return validation, wilor


def test_gate_normalizes_checkpoint_tuple_config_for_json_receipts():
    from scripts.eval.check_contact_hand_validation_gate import normalized_checkpoint_config

    config = normalized_checkpoint_config({"config": {"layers": (3, 7), "support_mode": "sqrt"}})
    assert config == {"layers": [3, 7], "support_mode": "sqrt"}


def test_quantitative_gate_accepts_matched_improved_reports():
    validation, wilor = _reports()
    checks, _ = metric_checks(validation, wilor, expected_cases=40, seeds=(42,))
    assert all(checks.values()), checks


def test_quantitative_gate_rejects_reversed_pck_and_excess_3d_regression():
    validation, wilor = _reports()
    validation["variants"]["lora"]["hand_pck_010"] = .39
    wilor["variants"]["lora"]["common_detected"]["relative_delta"] = .06
    checks, _ = metric_checks(validation, wilor, expected_cases=40, seeds=(42,))
    assert not checks["pck_010_improved"]
    assert not checks["wilor_common_detected_mpjpe_within_5_percent"]


def test_quantitative_gate_fails_closed_on_missing_metric():
    validation, wilor = _reports()
    validation["variants"]["lora"].pop("source_background_mae_0_255")
    checks, _ = metric_checks(validation, wilor, expected_cases=40, seeds=(42,))
    assert not checks["source_background_increase_at_most_0_10"]


def test_quantitative_gate_requires_3d_joint_coverage():
    validation, wilor = _reports()
    wilor["variants"]["lora"].pop("mpjpe_joint_coverage")
    checks, _ = metric_checks(validation, wilor, expected_cases=40, seeds=(42,))
    assert not checks["wilor_mpjpe_joint_coverage_positive"]


def test_quantitative_gate_checks_difficult_two_hand_subgroup():
    validation, wilor = _reports()
    validation["variants"]["lora"]["groups"]["interacting_partial"]["hand_detected"] = .7
    wilor["variants"]["lora"]["groups"]["interacting_partial"]["nmpjpe_miss_inclusive"] = .4
    checks, _ = metric_checks(validation, wilor, expected_cases=40, seeds=(42,))
    assert not checks["difficult_two_hand_detection_not_degraded"]
    assert not checks["difficult_two_hand_3d_nmpjpe_not_degraded"]
