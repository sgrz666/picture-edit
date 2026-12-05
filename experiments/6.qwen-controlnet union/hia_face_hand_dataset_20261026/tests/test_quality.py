"""原生像素质量门禁：合成输入覆盖失效模式，不代表 HIA 阈值已校准。"""

import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "hia_quality.py"


@pytest.fixture(scope="module")
def quality():
    assert MODULE_PATH.is_file(), "hia_quality.py 尚未实现"
    spec = importlib.util.spec_from_file_location("hia_quality", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def frame():
    """构造手腕相连的两只手及 68 点脸；高频纹理覆盖整个原图。"""
    yy, xx = np.mgrid[:900, :800]
    gray = np.clip(128 + 44 * np.sin(xx * 0.66) + 40 * np.sin(yy * 0.57), 0, 255).astype(np.uint8)
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    points = np.zeros((134, 2), dtype=np.float64)
    points[:18] = [
        (400, 150), (400, 255), (320, 260), (255, 340), (205, 430),
        (480, 260), (545, 340), (595, 430), (350, 490), (345, 650),
        (340, 830), (450, 490), (455, 650), (460, 830),
        (375, 130), (425, 130), (340, 142), (460, 142),
    ]
    points[18:24] = [(325, 845), (340, 845), (350, 835), (460, 845), (475, 845), (450, 835)]
    # 保留真实 face68 的鼻/眼区域拓扑，其他点形成脸部椭圆。
    angle = np.linspace(0, 2 * np.pi, 68, endpoint=False)
    points[24:92] = np.column_stack((400 + 63 * np.cos(angle), 148 + 76 * np.sin(angle)))
    points[24 + 27:24 + 36] = np.column_stack((np.linspace(390, 410, 9), np.linspace(137, 165, 9)))
    points[24 + 30] = (400, 150)
    for start, cx in [(36, 375), (42, 425)]:
        theta = np.linspace(0, 2 * np.pi, 6, endpoint=False)
        points[24 + start:24 + start + 6] = np.column_stack((cx + 10 * np.cos(theta), 130 + 5 * np.sin(theta)))
    for start, root_x, direction in [(92, 205, -1), (113, 595, 1)]:
        points[start] = (root_x, 430)
        # 伸展手势，未要求手指近似直线。
        for finger in range(5):
            for joint in range(4):
                points[start + 1 + 4 * finger + joint] = (
                    root_x + direction * (12 + 14 * joint),
                    400 + 15 * finger - 3 * joint,
                )
    return image, points, np.full(134, 0.95, dtype=np.float64)


def test_quality_module_exists():
    assert MODULE_PATH.is_file(), "hia_quality.py 尚未实现"


def test_sharp_frame_passes_and_is_strict_json(quality, frame):
    result = quality.analyze_frame(*frame, n_persons=1)
    assert result["strict_pass"], result["reject_reasons"]
    assert result["threshold_status"] == "uncalibrated_initial"
    assert set(result["regions"]) == {"face", "hand_a", "hand_b"}
    assert result["body"]["height_px"] == pytest.approx(700)
    assert result["body"]["person_bbox"] is not None
    for region in result["regions"].values():
        assert region["passed"] and region["geometry_pass"]
        assert region["bbox_xyxy"] is not None
        assert region["metrics"]["native_width_px"] > 0
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("mutation, expected", [
    ("missing_candidate", "invalid_candidate_shape"),
    ("wrong_candidate_shape", "invalid_candidate_shape"),
    ("missing_confidence", "invalid_confidence_shape"),
    ("nan_point", "nonfinite_candidate"),
    ("nan_confidence", "nonfinite_confidence"),
    ("invalid_image", "invalid_image"),
])
def test_invalid_inputs_reject_without_exception(quality, frame, mutation, expected):
    image, points, conf = frame
    if mutation == "missing_candidate":
        points = None
    elif mutation == "wrong_candidate_shape":
        points = points[:133]
    elif mutation == "missing_confidence":
        conf = None
    elif mutation == "nan_point":
        points[95, 0] = np.nan
    elif mutation == "nan_confidence":
        conf[95] = np.nan
    else:
        image = np.zeros((2, 2), dtype=np.uint8)
    result = quality.analyze_frame(image, points, conf, n_persons=1)
    assert not result["strict_pass"]
    assert expected in result["reject_reasons"]
    json.dumps(result, allow_nan=False)


def test_multiple_people_fail_even_with_good_regions(quality, frame):
    result = quality.analyze_frame(*frame, n_persons=2)
    assert not result["strict_pass"]
    assert "not_single_person" in result["reject_reasons"]


def test_high_detector_confidence_does_not_hide_blur(quality, frame):
    image, points, conf = frame
    blurred = cv2.GaussianBlur(image, (0, 0), 4)
    result = quality.analyze_frame(blurred, points, conf, 1)
    assert not result["strict_pass"]
    assert "low_laplacian" in result["regions"]["face"]["reasons"]
    assert "low_gradient" in result["regions"]["hand_a"]["reasons"]


def test_roi_metrics_drop_after_gaussian_blur(quality, frame):
    gray = cv2.cvtColor(frame[0][100:200, 300:500], cv2.COLOR_BGR2GRAY)
    sharp = quality.roi_metrics(gray)
    blurred = quality.roi_metrics(cv2.GaussianBlur(gray, (0, 0), 3))
    assert sharp["laplacian_var"] > 8 * blurred["laplacian_var"]
    assert sharp["gradient_mean"] > 3 * blurred["gradient_mean"]
    assert "laplacian_retention_sigma1" in sharp
    assert "laplacian_retention_sigma2" in sharp
    assert "saturation_fraction" in sharp


def test_mask_excludes_sharp_background_and_hull_border(quality):
    yy, xx = np.mgrid[:160, :160]
    gray = (((xx // 2 + yy // 2) % 2) * 255).astype(np.uint8)
    mask = np.zeros_like(gray)
    cv2.circle(mask, (80, 80), 52, 255, -1)
    gray[mask > 0] = 128
    masked = quality.roi_metrics(gray, mask)
    unmasked = quality.roi_metrics(gray)
    assert masked["laplacian_var"] == pytest.approx(0)
    assert masked["gradient_mean"] == pytest.approx(0)
    assert unmasked["laplacian_var"] > 100
    assert masked["evaluated_pixels"] < np.count_nonzero(mask)


def test_region_hull_excludes_textured_bbox_corners(quality, frame):
    image, points, conf = frame
    hull = cv2.convexHull(np.rint(points[24:92]).astype(np.int32))
    cv2.fillConvexPoly(image, hull, (128, 128, 128))
    result = quality.analyze_frame(image, points, conf, 1)
    face = result["regions"]["face"]
    assert face["geometry_pass"]
    assert not face["passed"]
    assert face["metrics"]["laplacian_var"] == pytest.approx(0)


def test_small_native_hands_fail_without_upscaling(quality, frame):
    image, points, conf = frame
    points[92:113] = points[92] + (points[92:113] - points[92]) * 0.35
    result = quality.analyze_frame(image, points, conf, 1)
    hand = result["regions"]["hand_a"]
    assert not hand["passed"]
    assert "native_roi_too_small" in hand["reasons"]
    assert hand["metrics"]["native_long_side_px"] < 48


def test_thresholds_override_face_size_and_do_not_mutate_defaults(quality, frame):
    baseline = quality.analyze_frame(*frame, 1)
    result = quality.analyze_frame(*frame, 1, thresholds={"face": {"min_width_px": 140}})
    assert baseline["strict_pass"]
    assert not result["regions"]["face"]["passed"]
    assert quality.DEFAULT_THRESHOLDS["face"]["min_width_px"] == 96
    assert result["effective_thresholds"]["face"]["min_width_px"] == 140


def test_hand_needs_twelve_confident_points(quality, frame):
    image, points, conf = frame
    conf[92 + 11:113] = 0.1
    result = quality.analyze_frame(image, points, conf, 1)
    assert "insufficient_confident_points" in result["regions"]["hand_a"]["reasons"]


def test_hand_must_attach_to_an_actual_body_wrist(quality, frame):
    image, points, conf = frame
    points[92:113] += (180, 120)
    result = quality.analyze_frame(image, points, conf, 1)
    assert not result["regions"]["hand_a"]["geometry_pass"]
    assert "hand_not_attached_to_wrist" in result["regions"]["hand_a"]["reasons"]


def test_two_hands_cannot_claim_one_body_wrist(quality, frame):
    image, points, conf = frame
    points[113:134] = points[92:113] + (2, 1)
    result = quality.analyze_frame(image, points, conf, 1)
    assert not result["strict_pass"]
    assert any("duplicate_wrist_assignment" in region["reasons"] for region in result["regions"].values())


def test_scattered_hand_points_fail_geometry(quality, frame):
    image, points, conf = frame
    rng = np.random.default_rng(5)
    points[93:113] = rng.uniform((20, 300), (700, 800), size=(20, 2))
    result = quality.analyze_frame(image, points, conf, 1)
    hand = result["regions"]["hand_a"]
    assert not hand["geometry_pass"]
    assert "hand_spread_implausible" in hand["reasons"]


def test_flexed_wrist_and_curled_fingers_are_not_rejected_for_angles(quality, frame):
    image, points, conf = frame
    root = points[92].copy()
    # 手掌向肘部折返、指尖回卷，依然贴合身体腕；不设置“手指必须直”的门禁。
    points[93:113] = [root + (dx, dy) for dx, dy in [
        (10, -8), (20, -12), (27, -8), (22, -3),
        (7, -24), (15, -38), (20, -32), (16, -24),
        (-5, -28), (-2, -50), (7, -44), (7, -33),
        (-16, -24), (-20, -43), (-9, -40), (-7, -29),
        (-27, -18), (-31, -31), (-20, -30), (-15, -23),
    ]]
    result = quality.analyze_frame(image, points, conf, 1)
    assert result["regions"]["hand_a"]["geometry_pass"], result["regions"]["hand_a"]["reasons"]


def test_face_landmarks_must_correspond_to_body_head(quality, frame):
    image, points, conf = frame
    points[24:92] += (0, 300)
    result = quality.analyze_frame(image, points, conf, 1)
    face = result["regions"]["face"]
    assert not face["geometry_pass"]
    assert "face_head_mismatch" in face["reasons"]


def test_face_requires_body_nose_and_eye_evidence(quality, frame):
    image, points, conf = frame
    conf[[0, 14, 15]] = 0.1
    result = quality.analyze_frame(image, points, conf, 1)
    assert "missing_body_head_anchors" in result["regions"]["face"]["reasons"]


@pytest.mark.parametrize("gray, mask", [
    (np.zeros((40, 40), dtype=np.uint8), np.full((40, 40), "bad", dtype="U3")),
    (np.zeros((40, 40), dtype=np.uint8), np.full((40, 40), np.nan)),
    (np.full((40, 40), np.nan), None),
    (np.zeros((40, 40), dtype=np.uint8), np.zeros((40, 40), dtype=np.uint8)),
])
def test_roi_metrics_bad_or_empty_support_is_json_safe(quality, gray, mask):
    metrics = quality.roi_metrics(gray, mask)
    assert not metrics["valid"]
    json.dumps(metrics, allow_nan=False)


def test_low_confidence_missing_hands_reject_instead_of_reusing_body_points(quality, frame):
    image, points, conf = frame
    conf[92:134] = 0
    result = quality.analyze_frame(image, points, conf, 1)
    assert not result["strict_pass"]
    for name in ("hand_a", "hand_b"):
        assert not result["regions"][name]["geometry_pass"]
        assert "insufficient_confident_points" in result["regions"][name]["reasons"]
    json.dumps(result, allow_nan=False)


def test_missing_body_wrist_is_not_inferred_from_hand_root(quality, frame):
    image, points, conf = frame
    conf[4] = 0.1
    result = quality.analyze_frame(image, points, conf, 1)
    assert not result["strict_pass"]
    assert any("missing_body_wrist_or_elbow" in result["regions"][name]["reasons"] for name in ("hand_a", "hand_b"))


@pytest.mark.parametrize("raw_response", [1.1, 1e308])
def test_dwpose_raw_response_above_one_is_accepted_without_clamping(quality, frame, raw_response):
    image, points, _ = frame
    raw_responses = np.full(134, raw_response, dtype=np.float64)
    original = raw_responses.copy()
    result = quality.analyze_frame(image, points, raw_responses, 1)
    assert result["strict_pass"], result["reject_reasons"]
    assert result["confidence_semantics"] == "dwpose_simcc_raw_response_not_probability"
    assert result["regions"]["face"]["metrics"]["confidence_mean"] == pytest.approx(raw_response)
    np.testing.assert_array_equal(raw_responses, original)
    json.dumps(result, allow_nan=False)


def test_negative_raw_responses_are_ignored_per_point_without_invalidating_frame(quality, frame):
    image, points, raw_responses = frame
    raw_responses[18:24] = -0.4  # feet 不参与本门禁；负响应不构成整帧输入错误。
    result = quality.analyze_frame(image, points, raw_responses, 1)
    assert result["strict_pass"], result["reject_reasons"]
    raw_responses[103:113] = -0.4
    result = quality.analyze_frame(image, points, raw_responses, 1)
    assert "invalid_confidence_range" not in result["reject_reasons"]
    assert "insufficient_confident_points" in result["regions"]["hand_a"]["reasons"]
    assert result["regions"]["face"]["passed"]


@pytest.mark.parametrize("bad_response", [np.inf, -np.inf, np.nan])
def test_nonfinite_raw_response_still_rejects_whole_frame(quality, frame, bad_response):
    image, points, raw_responses = frame
    raw_responses[18] = bad_response
    result = quality.analyze_frame(image, points, raw_responses, 1)
    assert not result["strict_pass"]
    assert "nonfinite_confidence" in result["reject_reasons"]
    assert result["confidence_semantics"] == "dwpose_simcc_raw_response_not_probability"
    json.dumps(result, allow_nan=False)
