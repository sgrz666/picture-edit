"""V2 原生局部质量与可见性契约。初始门尚未在真实 HIA 正负样本上校准。

脸使用 SCRFD5 眼/口特征区，手使用独立 MediaPipe21 的 bone capsules 与
掌部 polygon；后者不是分割真值。无 resize，不用检测响应代替清晰度。
只派生物理部位 usable/loss_mask，不修复 raw DWPose 标签或伪造 MP 点概率。
"""
from copy import deepcopy
from numbers import Real

import cv2
import numpy as np


DEFAULT_CONFIG = {
    "body": {"min_area_share": .08, "max_second_to_primary_ratio": .25,
             "confidence_min": .3, "min_trusted_points": 6, "outside_margin_px": 2},
    "face": {"min_score": .7, "min_width_px": 80, "min_height_px": 40,
             "min_eye_distance_px": 8, "min_metric_pixels": 24, "mask_erosion_px": 0,
             "min_laplacian_var": 8., "min_gradient_mean": 1.,
             "min_normalized_laplacian": .01, "min_hf_ratio": .001,
             "min_multiscale_ratio": 0.},
    "hand": {"min_long_side_px": 24, "min_short_side_px": 8,
             "strict_min_long_side_px": 48, "strict_min_short_side_px": 24,
             "min_metric_pixels": 12, "mask_erosion_px": 0,
             "min_laplacian_var": 5., "min_gradient_mean": .8,
             "min_normalized_laplacian": .01, "min_hf_ratio": .001,
             "min_multiscale_ratio": 0., "max_aspect_ratio": 0.,
             "min_handedness_score": 0.},
}
_EDGES = [(0, first) for first in (1, 5, 9, 13, 17)] + [
    (first + index, first + index + 1) for first in (1, 5, 9, 13, 17) for index in range(3)
]


def _plain(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (int, np.integer)):
        return int(value)
    return value


def _array(value, shape):
    try:
        result = np.asarray(value, dtype=np.float64)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("invalid_numeric_array") from exc
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError("invalid_numeric_array")
    return result


def _number(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError("invalid_numeric_value")
    return float(value)


def _configuration(config):
    result = deepcopy(DEFAULT_CONFIG)
    if config is None:
        return result
    if not isinstance(config, dict):
        raise ValueError("invalid_config")
    for section, settings in config.items():
        if section not in result or not isinstance(settings, dict):
            raise ValueError("invalid_config")
        for key, value in settings.items():
            if key not in result[section] or _number(value) < 0:
                raise ValueError("invalid_config")
            result[section][key] = float(value)
    if any(result[section]["mask_erosion_px"] not in (0, 1) for section in ("face", "hand")):
        raise ValueError("mask_erosion_must_be_zero_or_one")
    return result


def roi_metrics(gray, mask=None, erosion_px=0):
    """测量 native 灰度值：normalized Lap=Lap variance/(image variance+1)。

    HF ratio=Var(gray-Gaussian(sigma1))/(Var(gray)+1)。记录两个尺度，
    mask 仅允许侵蚀 0/1px；mask 边界不是图像人工边界，不把 mask 外置零。
    """
    result = {"valid": False, "mask_pixels": 0, "evaluated_pixels": 0,
              "mask_retained_fraction": 0., "mask_erosion_px": int(erosion_px),
              "laplacian_var": 0., "laplacian_mean_abs": 0., "gradient_mean": 0.,
              "gradient_p90": 0., "intensity_var": 0., "intensity_std": 0.,
              "normalized_laplacian": 0., "hf_ratio": 0.,
              "laplacian_retention_sigma1": 0., "laplacian_retention_sigma2": 0.,
              "multiscale_ratio": 0.}
    if erosion_px not in (0, 1):
        raise ValueError("mask_erosion_must_be_zero_or_one")
    if not isinstance(gray, np.ndarray) or gray.ndim != 2 or not gray.size:
        return result
    if not np.issubdtype(gray.dtype, np.number) or not np.isfinite(gray).all():
        return result
    if np.min(gray) < 0 or np.max(gray) > 255:
        return result
    if mask is None:
        support = np.full(gray.shape, 255, np.uint8)
    elif isinstance(mask, np.ndarray) and mask.shape == gray.shape and (np.issubdtype(mask.dtype, np.number) or mask.dtype == np.bool_) and np.isfinite(mask).all():
        support = (mask > 0).astype(np.uint8) * 255
    else:
        return result
    original = int(np.count_nonzero(support))
    result["mask_pixels"] = original
    if erosion_px:
        support = cv2.erode(support, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    selected = support > 0
    count = int(np.count_nonzero(selected))
    result.update(evaluated_pixels=count, mask_retained_fraction=float(count / original) if original else 0.)
    if not count:
        return result
    values = gray.astype(np.float64)
    lap = cv2.Laplacian(values, cv2.CV_64F, ksize=1)
    gx = cv2.Sobel(values, cv2.CV_64F, 1, 0, ksize=3) / 8.
    gy = cv2.Sobel(values, cv2.CV_64F, 0, 1, ksize=3) / 8.
    gradients = np.hypot(gx, gy)[selected]
    variance = float(np.var(values[selected]))
    lap_var = float(np.var(lap[selected]))
    sigma1 = cv2.GaussianBlur(values, (7, 7), 1.)
    sigma2 = cv2.GaussianBlur(values, (13, 13), 2.)
    smooth_lap1 = float(np.var(cv2.Laplacian(sigma1, cv2.CV_64F, ksize=1)[selected]))
    smooth_lap2 = float(np.var(cv2.Laplacian(sigma2, cv2.CV_64F, ksize=1)[selected]))
    result.update(valid=True, laplacian_var=lap_var, laplacian_mean_abs=float(np.mean(np.abs(lap[selected]))),
                  gradient_mean=float(np.mean(gradients)), gradient_p90=float(np.percentile(gradients, 90)),
                  intensity_var=variance, intensity_std=float(np.sqrt(variance)),
                  normalized_laplacian=float(lap_var / (variance + 1.)),
                  hf_ratio=float(np.var((values - sigma1)[selected]) / (variance + 1.)),
                  laplacian_retention_sigma1=float(smooth_lap1 / (lap_var + 1e-9)),
                  laplacian_retention_sigma2=float(smooth_lap2 / (lap_var + 1e-9)),
                  multiscale_ratio=float(lap_var / (smooth_lap1 + 1.)))
    return result


def _bounds(points, width, height):
    low = np.maximum(np.floor(points.min(axis=0)).astype(int), 0)
    high = np.minimum(np.ceil(points.max(axis=0)).astype(int) + 1, (width, height))
    if np.any(high <= low):
        raise ValueError("empty_native_roi")
    return [int(low[0]), int(low[1]), int(high[0]), int(high[1])]


def _sharpness(metrics, settings):
    if not metrics.get("valid") or metrics.get("evaluated_pixels", 0) < settings["min_metric_pixels"]:
        return False, ["roi_not_evaluable"], 0.
    reasons, ratios = [], []
    checks = [
        ("laplacian_var", "min_laplacian_var", "low_laplacian"),
        ("gradient_mean", "min_gradient_mean", "low_gradient"),
        ("normalized_laplacian", "min_normalized_laplacian", "low_normalized_laplacian"),
        ("hf_ratio", "min_hf_ratio", "low_hf_ratio"),
    ]
    if settings.get("min_multiscale_ratio", 0.) > 0.:
        checks.append(("multiscale_ratio", "min_multiscale_ratio", "low_multiscale_ratio"))
    for metric, threshold, code in checks:
        minimum = settings[threshold]
        if metrics[metric] < minimum:
            reasons.append(code)
        ratios.append(metrics[metric] / minimum if minimum else 4.)
    return not reasons, reasons, float(min(1., max(0., min(ratios) / 4.)))


def _face_assessment(image, face, primary, candidate, confidence, settings):
    result = {"usable": False, "passed": False, "bbox_xyxy": None, "landmarks5": None,
              "metrics": {}, "evidence": {}, "reasons": [], "quality_score": 0.}
    if not isinstance(face, dict):
        result["reasons"] = ["face_missing"]
        return result
    height, width = image.shape[:2]
    try:
        box = _array(face.get("bbox_xyxy"), (4,))
        landmarks = _array(face.get("landmarks5"), (5, 2))
        score = _number(face.get("score"))
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError("invalid_face_box")
        if np.any(landmarks < 0) or np.any(landmarks[:, 0] >= width) or np.any(landmarks[:, 1] >= height):
            raise ValueError("face_landmarks_outside_image")
        if np.any(landmarks < box[:2] - (box[2:] - box[:2]) * .25) or np.any(landmarks > box[2:] + (box[2:] - box[:2]) * .25):
            raise ValueError("face_landmarks_box_mismatch")
        center = (box[:2] + box[2:]) / 2
        if np.any(center < primary[:2]) or np.any(center > primary[2:]):
            raise ValueError("face_primary_person_mismatch")
        eyes = float(np.linalg.norm(landmarks[1] - landmarks[0]))
        if eyes < settings["min_eye_distance_px"] or np.linalg.norm(landmarks[4] - landmarks[3]) < 3:
            raise ValueError("face_feature_geometry_invalid")
        if confidence[0] >= .3 and np.linalg.norm(candidate[0] - landmarks[2]) > .6 * np.linalg.norm(box[2:] - box[:2]) + 20:
            raise ValueError("face_body_nose_mismatch")
        bbox = _bounds(np.array([box[:2], box[2:] - 1]), width, height)
    except (ValueError, TypeError, IndexError) as exc:
        result["reasons"] = ["invalid_face_geometry", str(exc)]
        return result
    result.update(bbox_xyxy=bbox, landmarks5=landmarks.tolist(), evidence={"scrfd_score": score, "eye_distance_px": eyes})
    x0, y0, x1, y1 = bbox
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    local = landmarks - (x0, y0)
    radius = max(3, int(round(eyes * .12)))
    for eye in local[:2]:
        cv2.ellipse(mask, tuple(np.rint(eye).astype(int)), (radius, max(2, radius * 2 // 3)), 0, 0, 360, 255, -1)
    mouth = (local[3] + local[4]) / 2
    cv2.ellipse(mask, tuple(np.rint(mouth).astype(int)), (max(4, int(np.linalg.norm(local[4] - local[3]) * .65)), max(3, int(eyes * .15))), 0, 0, 360, 255, -1)
    measured = roi_metrics(cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), mask, int(settings["mask_erosion_px"]))
    measured.update(support_type="scrfd5_eye_mouth_patches", native_width_px=x1 - x0, native_height_px=y1 - y0)
    passed, reasons, rank = _sharpness(measured, settings)
    if score < settings["min_score"]:
        reasons.append("face_detection_score_low")
    if x1 - x0 < settings["min_width_px"] or y1 - y0 < settings["min_height_px"]:
        reasons.append("face_native_roi_too_small")
    result.update(metrics=measured, usable=bool(passed and not reasons), passed=bool(passed and not reasons), reasons=reasons, quality_score=rank)
    return result


def _evaluate_hand_points(image, result, points, bbox, settings, support_type, allow_strict):
    x0, y0, x1, y1 = bbox
    short, long = min(x1 - x0, y1 - y0), max(x1 - x0, y1 - y0)
    aspect_ratio = float(long / max(1, short))
    max_aspect = settings.get("max_aspect_ratio", 0.)
    if long < settings["min_long_side_px"] or short < settings["min_short_side_px"]:
        result["reasons"].append("visible_hand_too_small_to_assess")
        result["metrics"] = {"native_long_side_px": long, "native_short_side_px": short, "aspect_ratio": aspect_ratio}
        return result
    if max_aspect > 0. and aspect_ratio > max_aspect:
        result["reasons"].append("hand_aspect_ratio_too_extreme")
        result["metrics"] = {"native_long_side_px": long, "native_short_side_px": short, "aspect_ratio": aspect_ratio}
        return result
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    local = np.rint(points - (x0, y0)).astype(np.int32)
    radius = max(1, min(6, int(round(np.linalg.norm(points[5] - points[17]) * .08))))
    palm = cv2.convexHull(local[[0, 1, 5, 9, 13, 17]])
    cv2.fillConvexPoly(mask, palm, 255)
    for left, right in _EDGES:
        cv2.line(mask, tuple(local[left]), tuple(local[right]), 255, radius * 2, cv2.LINE_8)
    for point in local:
        cv2.circle(mask, tuple(point), radius, 255, -1)
    measured = roi_metrics(cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), mask, int(settings["mask_erosion_px"]))
    measured.update(support_type=support_type, native_long_side_px=long,
                    native_short_side_px=short, native_width_px=x1 - x0, native_height_px=y1 - y0,
                    aspect_ratio=aspect_ratio, bone_radius_px=radius)
    passed, reasons, rank = _sharpness(measured, settings)
    min_hand_score = settings.get("min_handedness_score", 0.)
    handedness_score = result["evidence"].get("handedness_score")
    if allow_strict and min_hand_score > 0. and handedness_score is not None and handedness_score < min_hand_score:
        reasons.append("low_handedness_score")
        passed = False
    result.update(metrics=measured, reasons=reasons, quality_score=rank)
    if "roi_not_evaluable" in reasons:
        return result
    result["status"] = "visible_clear" if passed else "visible_blurry"
    result["usable"] = bool(allow_strict and passed and long >= settings["strict_min_long_side_px"] and short >= settings["strict_min_short_side_px"])
    return result


def _hand_assessment(image, entry, wrist, candidate, confidence, settings, body_settings):
    entry = entry if isinstance(entry, dict) else {}
    evidence = {"presence_evidence": _plain(entry.get("presence_evidence")),
                "visibility_evidence": _plain(entry.get("visibility_evidence")),
                "occlusion_evidence": _plain(entry.get("occlusion_evidence")),
                "expected_roi": _plain(entry.get("expected_roi")), "expected_body_wrist": wrist}
    result = {"status": "unknown", "usable": False, "metrics": {}, "bbox_xyxy": None,
              "landmarks21": None, "evidence": evidence, "reasons": [], "quality_score": 0.}
    height, width = image.shape[:2]
    landmarks_value = entry.get("landmarks21")
    if landmarks_value is None:
        elbow = 3 if wrist == 4 else 6
        trusted = bool(confidence[wrist] >= body_settings["confidence_min"] and confidence[elbow] >= body_settings["confidence_min"])
        margin = body_settings["outside_margin_px"]
        xy = candidate[wrist]
        outside = bool(xy[0] < -margin or xy[0] >= width + margin or xy[1] < -margin or xy[1] >= height + margin)
        evidence["raw_wrist_elbow"] = {"wrist_xy": xy.tolist(), "elbow_xy": candidate[elbow].tolist(),
                                       "wrist_response": float(confidence[wrist]), "elbow_response": float(confidence[elbow]),
                                       "trusted": trusted, "wrist_clearly_outside": outside}
        visibility = entry.get("visibility_evidence") or {}
        if (trusted and outside) or entry.get("verified_out_of_frame") is True:
            result["status"] = "out_of_frame"
            if entry.get("out_of_frame_evidence"):
                evidence["out_of_frame_evidence"] = _plain(entry.get("out_of_frame_evidence"))
            return result
        if entry.get("verified_occlusion") is True or isinstance(visibility, dict) and visibility.get("verified_occlusion") is True:
            result["status"] = "occluded"
            return result
        fallback_value = entry.get("dwpose_fallback_points21")
        if fallback_value is not None:
            try:
                fpoints = _array(fallback_value, (21, 2))
                if np.any(fpoints < 0) or np.any(fpoints[:, 0] >= width) or np.any(fpoints[:, 1] >= height):
                    raise ValueError("fallback_hand_landmarks_outside_image")
                fbbox = _bounds(fpoints, width, height)
            except (ValueError, TypeError, IndexError) as exc:
                result["reasons"].append(str(exc))
                return result
            result.update(bbox_xyxy=fbbox)
            evidence["fallback_source"] = "dwpose_hand21_no_supervision"
            return _evaluate_hand_points(image, result, fpoints, fbbox, settings,
                                         support_type="dwpose21_fallback_bone_capsules_and_palm", allow_strict=False)
        result["reasons"].append("no_independent_hand_or_verified_visibility")
        return result
    try:
        points = _array(landmarks_value, (21, 2))
        if entry.get("matched_wrist") != wrist:
            raise ValueError("matched_body_wrist_mismatch")
        if np.any(points < 0) or np.any(points[:, 0] >= width) or np.any(points[:, 1] >= height):
            raise ValueError("visible_hand_landmarks_outside_image")
        bbox = _bounds(points, width, height)
        diagonal = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
        if confidence[wrist] >= body_settings["confidence_min"]:
            elbow = 3 if wrist == 4 else 6
            allowed = max(24., .8 * diagonal, .8 * float(np.linalg.norm(candidate[wrist] - candidate[elbow])))
            distance = float(np.linalg.norm(points[0] - candidate[wrist]))
            evidence.update(root_body_wrist_distance_px=distance, allowed_root_distance_px=allowed)
            if distance > allowed:
                raise ValueError("independent_hand_body_wrist_mismatch")
    except (ValueError, TypeError, IndexError) as exc:
        result["reasons"].append(str(exc))
        return result
    if "handedness_score" in entry and entry["handedness_score"] is not None:
        evidence["handedness_score"] = float(entry["handedness_score"])
    result.update(bbox_xyxy=bbox, landmarks21=points.tolist())
    return _evaluate_hand_points(image, result, points, bbox, settings,
                                 support_type="independent_mediapipe21_bone_capsules_and_palm", allow_strict=True)


def assess_face(image_bgr, detection, config=None):
    """供流水线在调用 MediaPipe 前早退；返回与 assess_frame.face 相同的字典。"""
    failed = {"usable": False, "passed": False, "bbox_xyxy": None, "landmarks5": None,
              "metrics": {}, "evidence": {}, "reasons": [], "quality_score": 0.}
    try:
        settings = _configuration(config)
        if not isinstance(image_bgr, np.ndarray) or image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or not image_bgr.size or image_bgr.dtype != np.uint8:
            raise ValueError("invalid_native_bgr_image")
        if not isinstance(detection, dict):
            raise ValueError("invalid_detection")
        candidate = _array(detection.get("candidate"), (134, 2))
        confidence = _array(detection.get("confidence"), (134,))
        primary = _array(np.asarray(detection.get("primary_box"))[:4], (4,))
        if np.any(primary[2:] <= primary[:2]):
            raise ValueError("invalid_primary_box")
    except (ValueError, TypeError, IndexError) as exc:
        failed["reasons"] = [str(exc)]
        return failed
    return _face_assessment(image_bgr, detection.get("face"), primary, candidate, confidence, settings["face"])


def assess_frame(image_bgr, detection, hands, config=None):
    """可见糊手拒整帧；有明确遮挡/出画证据的手关闭监督；unknown 拒绝。

    每手 usable 只表示独立物理手部清晰且够大，不声明 raw DWPose 手块可信。
    loss_mask 受 main_pass 总开关控制，避免误用已拒帧进行任何部位训练。
    """
    result = {"main_pass": False, "strict_subset": False, "reasons": [], "face": {"usable": False},
              "hands": {}, "quality_score": 0., "audit_stratum": "invalid_input",
              "loss_mask": {"body": False, "face": False, "hand_a": False, "hand_b": False},
              "threshold_status": "uncalibrated_initial", "quality_score_semantics": "heuristic_not_probability",
              "required_calibration_strata": []}
    try:
        settings = _configuration(config)
        result["effective_config"] = settings
        if not isinstance(image_bgr, np.ndarray) or image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or not image_bgr.size or image_bgr.dtype != np.uint8:
            raise ValueError("invalid_native_bgr_image")
        if not isinstance(detection, dict):
            raise ValueError("invalid_detection")
        candidate = _array(detection.get("candidate"), (134, 2))
        confidence = _array(detection.get("confidence"), (134,))
        primary = _array(np.asarray(detection.get("primary_box"))[:4], (4,))
        if np.any(primary[2:] <= primary[:2]):
            raise ValueError("invalid_primary_box")
        area_share = _number(detection.get("area_share"))
        second_ratio = _number(detection.get("second_to_primary_ratio"))
    except (ValueError, TypeError, IndexError) as exc:
        result["reasons"] = [str(exc)]
        return result
    reasons = result["reasons"]
    if area_share < settings["body"]["min_area_share"]:
        reasons.append("primary_person_too_small")
    if second_ratio > settings["body"]["max_second_to_primary_ratio"]:
        reasons.append("second_foreground_person_too_large")
    height, width = image_bgr.shape[:2]
    inside = (candidate[:18, 0] >= 0) & (candidate[:18, 0] < width) & (candidate[:18, 1] >= 0) & (candidate[:18, 1] < height)
    body_points = int(np.sum(inside & (confidence[:18] >= settings["body"]["confidence_min"])))
    result["body"] = {"primary_box": primary.tolist(), "area_share": area_share, "second_to_primary_ratio": second_ratio, "trusted_inframe_body_points": body_points}
    if body_points < settings["body"]["min_trusted_points"]:
        reasons.append("insufficient_body_geometry")
    face = _face_assessment(image_bgr, detection.get("face"), primary, candidate, confidence, settings["face"])
    result["face"] = face
    reasons.extend(face["reasons"])
    hands = hands if isinstance(hands, dict) else {}
    for name, wrist in (("hand_a", 4), ("hand_b", 7)):
        hand = _hand_assessment(image_bgr, hands.get(name), wrist, candidate, confidence, settings["hand"], settings["body"])
        result["hands"][name] = hand
        if hand["status"] not in ("visible_clear", "occluded", "out_of_frame"):
            reasons.extend([f"{name}:{hand['status']}"] + [f"{name}:{reason}" for reason in hand["reasons"]])
    result["main_pass"] = bool(face["usable"] and not reasons)
    result["strict_subset"] = bool(result["main_pass"] and all(hand["usable"] for hand in result["hands"].values()))
    scores = [face["quality_score"]] + [hand["quality_score"] for hand in result["hands"].values() if hand["status"] in ("visible_clear", "visible_blurry")]
    result["quality_score"] = float(min(scores)) if result["main_pass"] else 0.
    strata = ["face_clear" if face["usable"] else "face_failed"]
    for name, hand in result["hands"].items():
        occlusion_method = ""
        if hand["status"] == "occluded":
            occlusion = hand["evidence"].get("occlusion_evidence") or {}
            method = str(occlusion.get("method", "explicit_verified_occlusion")) if isinstance(occlusion, dict) else "explicit_verified_occlusion"
            occlusion_method = ":" + method
            result["required_calibration_strata"].append("occlusion:" + method)
        strata.append(f"{name}:{hand['status']}{occlusion_method}:{'usable' if hand['usable'] else 'no_supervision'}")
    result["required_calibration_strata"] = sorted(set(result["required_calibration_strata"]))
    result["audit_stratum"] = "|".join(strata)
    for name in result["loss_mask"]:
        result["loss_mask"][name] = bool(result["main_pass"] and (name in ("body", "face") or result["hands"][name]["usable"]))
    return result
