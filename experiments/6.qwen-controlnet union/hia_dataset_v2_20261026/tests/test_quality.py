"""V2 可见部位质量契约；合成图只验证相对响应，不校准真实视频阈值。"""
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "v2_quality.py"


@pytest.fixture(scope="module")
def quality():
    spec = importlib.util.spec_from_file_location("v2_quality", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def scene():
    yy, xx = np.mgrid[:500, :500]
    gray = np.clip(128 + 45 * np.sin(xx * .7) + 40 * np.sin(yy * .6), 0, 255).astype(np.uint8)
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    candidate = np.zeros((134, 2), dtype=float)
    candidate[:18] = [(250, 100), (250, 160), (170, 170), (130, 240), (100, 300),
                      (330, 170), (370, 240), (400, 300), (210, 300), (210, 380),
                      (210, 470), (290, 300), (290, 380), (290, 470), (225, 80),
                      (275, 80), (190, 90), (310, 90)]
    detection = {"candidate": candidate, "confidence": np.full(134, 1.1),
                 "person_boxes": [[40, 20, 460, 490]], "primary_box": [40, 20, 460, 490],
                 "area_share": .7896, "second_to_primary_ratio": 0,
                 "face": {"bbox_xyxy": [190, 40, 310, 150], "landmarks5": [[225, 80], [275, 80], [250, 100], [232, 128], [268, 128]], "score": .95}}
    hands = {}
    for name, root_x, wrist in [("hand_a", 100, 4), ("hand_b", 400, 7)]:
        points = [[root_x, 300]]
        for finger in range(5):
            points.extend([[root_x - 26 + finger * 13, 286 - joint * 13] for joint in range(4)])
        hands[name] = {"landmarks21": points, "bbox_xyxy": [root_x - 26, 247, root_x + 27, 301], "matched_wrist": wrist,
                       "presence_evidence": {"method": "independent_mediapipe"}, "expected_roi": [root_x - 50, 230, root_x + 50, 330]}
    return image, detection, hands


def test_module_exists():
    assert MODULE_PATH.is_file(), "v2_quality.py 尚未实现"


def test_sharp_visible_hands_create_strict_subset_without_face68_requirement(quality, scene):
    image, detection, hands = scene
    detection["confidence"][24:] = 0  # DWPose face68/hand42 不作为清晰度门禁。
    result = quality.assess_frame(image, detection, hands)
    assert result["main_pass"], result["reasons"]
    assert result["strict_subset"]
    assert result["loss_mask"] == {"body": True, "face": True, "hand_a": True, "hand_b": True}
    assert result["threshold_status"] == "uncalibrated_initial"
    assert all(h["status"] == "visible_clear" and h["usable"] for h in result["hands"].values())
    assert result["face"]["metrics"]["support_type"] == "scrfd5_eye_mouth_patches"
    json.dumps(result, allow_nan=False)


def test_unknown_hand_is_not_inferred_occluded(quality, scene):
    image, detection, hands = scene
    hands["hand_a"] = {"visibility_evidence": {"detector_returned_zero": True}}
    result = quality.assess_frame(image, detection, hands)
    assert not result["main_pass"]
    assert result["hands"]["hand_a"]["status"] == "unknown"
    assert not any(result["loss_mask"].values())


def test_verified_occlusion_disables_supervision_and_strict_subset(quality, scene):
    image, detection, hands = scene
    hands["hand_a"] = {"visibility_evidence": {"verified_occlusion": True, "method": "explicit_evidence"}}
    result = quality.assess_frame(image, detection, hands)
    assert result["main_pass"], result["reasons"]
    assert result["hands"]["hand_a"]["status"] == "occluded"
    assert not result["strict_subset"] and not result["loss_mask"]["hand_a"]
    assert result["loss_mask"]["hand_b"]


def test_claimed_out_of_frame_requires_raw_wrist_and_elbow_evidence(quality, scene):
    image, detection, hands = scene
    hands["hand_a"] = {"visibility_evidence": {"status": "out_of_frame"}}
    assert not quality.assess_frame(image, detection, hands)["main_pass"]
    detection["candidate"][4] = (-30, 300)
    result = quality.assess_frame(image, detection, hands)
    assert result["main_pass"], result["reasons"]
    assert result["hands"]["hand_a"]["status"] == "out_of_frame"
    assert not result["loss_mask"]["hand_a"]
    detection["confidence"][3] = .1
    assert quality.assess_frame(image, detection, hands)["hands"]["hand_a"]["status"] == "unknown"


def test_visible_blurred_hand_rejects_whole_frame_despite_other_good_regions(quality, scene):
    image, detection, hands = scene
    image[230:320, 60:140] = cv2.GaussianBlur(image[230:320, 60:140], (0, 0), 4)
    result = quality.assess_frame(image, detection, hands)
    assert not result["main_pass"]
    assert result["hands"]["hand_a"]["status"] == "visible_blurry"
    assert result["face"]["usable"]
    assert result["hands"]["hand_b"]["status"] == "visible_clear"


def test_small_but_clear_hand_can_enter_main_but_not_strict(quality, scene):
    image, detection, hands = scene
    points = np.array(hands["hand_a"]["landmarks21"])
    points = points[0] + (points - points[0]) * .6
    hands["hand_a"]["landmarks21"] = points
    hands["hand_a"].pop("bbox_xyxy")
    result = quality.assess_frame(image, detection, hands)
    assert result["main_pass"], result["reasons"]
    assert result["hands"]["hand_a"]["status"] == "visible_clear"
    assert not result["hands"]["hand_a"]["usable"]
    assert not result["strict_subset"] and not result["loss_mask"]["hand_a"]


def test_visible_too_small_to_assess_is_unknown_not_clear_or_occluded(quality, scene):
    image, detection, hands = scene
    points = np.array(hands["hand_a"]["landmarks21"])
    hands["hand_a"]["landmarks21"] = points[0] + (points - points[0]) * .1
    hands["hand_a"].pop("bbox_xyxy")
    result = quality.assess_frame(image, detection, hands)
    assert not result["main_pass"]
    assert result["hands"]["hand_a"]["status"] == "unknown"


def test_raw_detection_confidence_is_not_sharpness(quality, scene):
    image, detection, hands = scene
    detection["confidence"][:] = 4
    blurred = cv2.GaussianBlur(image, (0, 0), 4)
    result = quality.assess_frame(blurred, detection, hands)
    assert not result["main_pass"]
    assert not result["face"]["usable"]
    assert result["hands"]["hand_a"]["status"] == "visible_blurry"


def test_blur_metrics_drop_and_masks_do_not_use_seven_pixel_erosion(quality, scene):
    gray = cv2.cvtColor(scene[0][200:320, 60:160], cv2.COLOR_BGR2GRAY)
    sharp = quality.roi_metrics(gray)
    blur = quality.roi_metrics(cv2.GaussianBlur(gray, (0, 0), 4))
    assert sharp["laplacian_var"] > 5 * blur["laplacian_var"]
    assert sharp["normalized_laplacian"] > blur["normalized_laplacian"]
    assert sharp["hf_ratio"] > blur["hf_ratio"]
    assert sharp["mask_erosion_px"] in (0, 1)
    for name in ("gradient_mean", "gradient_p90", "laplacian_retention_sigma1", "mask_retained_fraction"):
        assert name in sharp


@pytest.mark.parametrize("change,reason", [("small_body", "primary_person_too_small"), ("second_person", "second_foreground_person_too_large"), ("missing_face", "face_missing")])
def test_body_dominance_and_face_are_required(quality, scene, change, reason):
    image, detection, hands = scene
    if change == "small_body":
        detection["area_share"] = .04
    elif change == "second_person":
        detection["second_to_primary_ratio"] = .4
    else:
        detection["face"] = None
    result = quality.assess_frame(image, detection, hands)
    assert not result["main_pass"]
    assert reason in result["reasons"]


def test_matched_wrist_must_preserve_body4_body7_meaning(quality, scene):
    image, detection, hands = scene
    hands["hand_a"]["matched_wrist"] = 7
    result = quality.assess_frame(image, detection, hands)
    assert not result["main_pass"]
    assert result["hands"]["hand_a"]["status"] == "unknown"


@pytest.mark.parametrize("bad", ["nan_candidate", "shape_confidence", "nan_hand", "missing_landmarks5"])
def test_invalid_inputs_reject_without_nonfinite_json(quality, scene, bad):
    image, detection, hands = scene
    if bad == "nan_candidate":
        detection["candidate"][2, 0] = np.nan
    elif bad == "shape_confidence":
        detection["confidence"] = detection["confidence"][:133]
    elif bad == "nan_hand":
        hands["hand_a"]["landmarks21"][5][0] = np.nan
    else:
        detection["face"]["landmarks5"] = None
    result = quality.assess_frame(image, detection, hands)
    assert not result["main_pass"]
    json.dumps(result, allow_nan=False)


def test_config_override_does_not_mutate_initial_thresholds(quality, scene):
    result = quality.assess_frame(*scene, config={"face": {"min_width_px": 130}})
    assert not result["main_pass"]
    assert quality.DEFAULT_CONFIG["face"]["min_width_px"] == 80


def test_public_face_prefilter_matches_frame_face_and_rejects_blur(quality, scene):
    image, detection, hands = scene
    face = quality.assess_face(image, detection)
    assert face["usable"]
    assert face == quality.assess_frame(image, detection, hands)["face"]
    assert not quality.assess_face(cv2.GaussianBlur(image, (0, 0), 4), detection)["usable"]
    detection["face"] = None
    assert quality.assess_face(image, detection)["reasons"] == ["face_missing"]


def test_occlusion_rule_evidence_and_uncalibrated_stratum_are_preserved(quality, scene):
    image, detection, hands = scene
    hands["hand_a"] = {"verified_occlusion": True,
                       "occlusion_evidence": {"method": "conservative_torso_color", "human_verified": False,
                                              "torso_overlap": .9, "skin_fraction": .03}}
    result = quality.assess_frame(image, detection, hands)
    assert result["main_pass"]
    evidence = result["hands"]["hand_a"]["evidence"]["occlusion_evidence"]
    assert evidence["human_verified"] is False
    assert evidence["method"] == "conservative_torso_color"
    assert "conservative_torso_color" in result["audit_stratum"]
    assert result["required_calibration_strata"]


def test_occlusion_flag_never_skips_pixels_for_independent_visible_hand(quality, scene):
    image, detection, hands = scene
    hands["hand_a"]["verified_occlusion"] = True
    image[230:320, 60:140] = cv2.GaussianBlur(image[230:320, 60:140], (0, 0), 4)
    result = quality.assess_frame(image, detection, hands)
    assert result["hands"]["hand_a"]["status"] == "visible_blurry"
    assert not result["main_pass"]


def test_invalid_face_prefilter_input_is_json_safe(quality, scene):
    image, detection, _ = scene
    detection["confidence"][4] = np.nan
    result = quality.assess_face(image, detection)
    assert not result["usable"]
    json.dumps(result, allow_nan=False)


def test_anti_ghosting_multiscale_and_aspect_ratio_gates(quality, scene):
    image, detection, hands = scene
    config_path = Path(__file__).resolve().parents[1] / "configs" / "hia_v2_anti_ghosting_v1.json"
    assert config_path.is_file()
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    # Low-frequency sine wave has multiscale_ratio ~ 1.63 < 5.0 (simulates smooth motion trail).
    ghost_result = quality.assess_frame(image, detection, hands, config=cfg)
    assert not ghost_result["main_pass"]
    assert ghost_result["hands"]["hand_a"]["status"] == "visible_blurry"
    assert "low_multiscale_ratio" in ghost_result["hands"]["hand_a"]["reasons"]


def test_dwpose_fallback_hand_checks_sharpness_and_disables_strict_supervision(quality, scene):
    image, detection, hands = scene
    pts = hands["hand_a"].pop("landmarks21")
    hands["hand_a"].pop("bbox_xyxy", None)
    hands["hand_a"]["dwpose_fallback_points21"] = pts
    clear_res = quality.assess_frame(image, detection, hands)
    assert clear_res["main_pass"], clear_res["reasons"]
    assert clear_res["hands"]["hand_a"]["status"] == "visible_clear"
    assert not clear_res["hands"]["hand_a"]["usable"]
    assert clear_res["hands"]["hand_a"]["landmarks21"] is None
    assert not clear_res["strict_subset"]
    assert not clear_res["loss_mask"]["hand_a"]
    image[230:320, 60:140] = cv2.GaussianBlur(image[230:320, 60:140], (0, 0), 4)
    blur_res = quality.assess_frame(image, detection, hands)
    assert not blur_res["main_pass"]
    assert blur_res["hands"]["hand_a"]["status"] == "visible_blurry"

