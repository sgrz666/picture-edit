"""HIA 原生分辨率 face/hand 质量门禁，不初始化 DWPose 模型。

输入为 uint8 BGR 原图、像素坐标 candidate[134, 2]、confidence[134]。
confidence 是 DWPose SimCC 的原始响应，不是概率；有限值可超过 1 或低于 0，
只使用 >=confidence_min 的点，不截断、不做 softmax、不归一化原始响应。
布局为 body18 + foot6 + face68 + hand21 + hand21；手的左右名称不作为
身体腕关联依据，而是在身体腕 4/7 上求不同腕的最低距离分配。

DEFAULT_THRESHOLDS 是待人工校准的初始值，不是 HIA 上验证过的分类器。
可用 analyze_frame(..., thresholds={"face": {"min_width_px": 112}}) 覆盖。
尺寸始终来自原图；图像不会放大。ROI 的凸包内部再侵蚀 7 px，避免框边、
凸包边缘和外部背景污染梯度及 sigma=1/2 的尺度指标。指标无法单独证明
解剖正确或身份正确，仍应结合原生 ROI 人工抽查。
"""

from copy import deepcopy
from itertools import permutations
from numbers import Integral, Real

import cv2
import numpy as np


DEFAULT_THRESHOLDS = {
    "general": {"confidence_min": 0.3},
    "body": {"min_confident_points": 8, "min_height_px": 0.0},
    "face": {
        "min_confident_points": 48,
        "min_inframe_fraction": 0.95,
        "min_width_px": 96,
        "min_height_px": 64,
        "min_hull_fill": 0.25,
        "min_aspect_ratio": 0.4,
        "max_aspect_ratio": 2.0,
        "max_size_body_height_ratio": 0.45,
        "head_bbox_margin_ratio": 0.25,
        "max_nose_distance_diagonal_ratio": 0.3,
        "max_eye_distance_diagonal_ratio": 0.3,
        "min_face_nose_points": 3,
        "min_face_eye_points": 4,
        "min_evaluated_pixels": 64,
        "min_laplacian_var": 30.0,
        "min_gradient_mean": 8.0,
        "min_intensity_std": 8.0,
        "min_laplacian_retention_sigma1": 0.01,
        "max_saturation_fraction": 0.6,
    },
    "hand": {
        "min_confident_points": 12,
        "min_inframe_fraction": 0.95,
        "min_long_side_px": 48,
        "min_short_side_px": 24,
        "min_hull_fill": 0.08,
        "max_size_body_height_ratio": 0.4,
        "max_diagonal_forearm_ratio": 2.0,
        "max_root_distance_px_floor": 12.0,
        "max_root_distance_forearm_ratio": 0.45,
        "max_root_distance_hand_diagonal_ratio": 0.5,
        "max_median_bone_diagonal_ratio": 0.4,
        "max_bone_median_ratio": 8.0,
        "min_evaluated_pixels": 64,
        "min_laplacian_var": 30.0,
        "min_gradient_mean": 8.0,
        "min_intensity_std": 8.0,
        "min_laplacian_retention_sigma1": 0.01,
        "max_saturation_fraction": 0.6,
    },
}

_REGION_SLICES = {"face": slice(24, 92), "hand_a": slice(92, 113), "hand_b": slice(113, 134)}
_HAND_EDGES = [(0, start) for start in (1, 5, 9, 13, 17)] + [
    (start + joint, start + joint + 1) for start in (1, 5, 9, 13, 17) for joint in range(3)
]


def _empty_metrics():
    return {
        "valid": False,
        "mask_pixels": 0,
        "evaluated_pixels": 0,
        "mask_fraction": 0.0,
        "laplacian_var": 0.0,
        "gradient_mean": 0.0,
        "gradient_p90": 0.0,
        "edge_fraction": 0.0,
        "laplacian_sigma1_var": 0.0,
        "laplacian_sigma2_var": 0.0,
        "laplacian_retention_sigma1": 0.0,
        "laplacian_retention_sigma2": 0.0,
        "intensity_mean": 0.0,
        "intensity_std": 0.0,
        "dark_fraction": 0.0,
        "bright_fraction": 0.0,
        "saturation_fraction": 0.0,
        "support_erosion_px": 7,
    }


def roi_metrics(gray, mask=None):
    """在原生灰度 ROI 的侵蚀 mask 内测量；invalid/空 mask 返回 valid=False。

    Sobel 除以 8，gradient_mean 以灰度值/px 计。saturation_fraction 表示
    灰度 <=5 或 >=250 的裁切比例；BGR ROI 的 HSV 饱和度另由 analyze_frame
    记录为 hsv_saturation_mean。Laplacian 保留率为模糊后方差/原生方差，
    不将 detector confidence 参与任何清晰度计算。
    """
    metrics = _empty_metrics()
    if not isinstance(gray, np.ndarray) or gray.ndim != 2 or not gray.size:
        return metrics
    if not np.issubdtype(gray.dtype, np.number) or not np.isfinite(gray).all():
        return metrics
    if np.min(gray) < 0 or np.max(gray) > 255:
        return metrics
    if mask is None:
        support = np.full(gray.shape, 255, dtype=np.uint8)
    else:
        if not isinstance(mask, np.ndarray) or mask.shape != gray.shape:
            return metrics
        if not (np.issubdtype(mask.dtype, np.number) or mask.dtype == np.bool_) or not np.isfinite(mask).all():
            return metrics
        support = (mask > 0).astype(np.uint8) * 255
    metrics["mask_pixels"] = int(np.count_nonzero(support))
    # sigma2 的 13x13 核半径 6，再为 Laplacian/Sobel 留 1px 支持域。
    support = cv2.erode(support, np.ones((15, 15), dtype=np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    selected = support > 0
    count = int(np.count_nonzero(selected))
    metrics["evaluated_pixels"] = count
    metrics["mask_fraction"] = float(count / gray.size)
    if not count:
        return metrics
    values = gray.astype(np.float64)
    pixels = values[selected]
    laplacian = cv2.Laplacian(values, cv2.CV_64F, ksize=1, borderType=cv2.BORDER_REFLECT_101)
    grad_x = cv2.Sobel(values, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101) / 8.0
    grad_y = cv2.Sobel(values, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101) / 8.0
    gradient = np.hypot(grad_x, grad_y)[selected]
    lap_var = float(np.var(laplacian[selected]))
    metrics.update({
        "valid": True,
        "laplacian_var": lap_var,
        "gradient_mean": float(np.mean(gradient)),
        "gradient_p90": float(np.percentile(gradient, 90)),
        "edge_fraction": float(np.mean(gradient >= 8.0)),
        "intensity_mean": float(np.mean(pixels)),
        "intensity_std": float(np.std(pixels)),
        "dark_fraction": float(np.mean(pixels <= 5)),
        "bright_fraction": float(np.mean(pixels >= 250)),
        "saturation_fraction": float(np.mean((pixels <= 5) | (pixels >= 250))),
    })
    for label, sigma, kernel in (("sigma1", 1.0, 7), ("sigma2", 2.0, 13)):
        smooth = cv2.GaussianBlur(values, (kernel, kernel), sigmaX=sigma, borderType=cv2.BORDER_REFLECT_101)
        smooth_lap = cv2.Laplacian(smooth, cv2.CV_64F, ksize=1, borderType=cv2.BORDER_REFLECT_101)
        variance = float(np.var(smooth_lap[selected]))
        metrics[f"laplacian_{label}_var"] = variance
        metrics[f"laplacian_retention_{label}"] = float(variance / lap_var) if lap_var > 1e-12 else 0.0
    return metrics


def _merge_thresholds(overrides):
    settings = deepcopy(DEFAULT_THRESHOLDS)
    if overrides is None:
        return settings
    if not isinstance(overrides, dict):
        raise ValueError("thresholds must be a dictionary")
    for section, values in overrides.items():
        if section not in settings or not isinstance(values, dict):
            raise ValueError(f"unknown or invalid threshold section: {section}")
        for name, value in values.items():
            if name not in settings[section]:
                raise ValueError(f"unknown threshold: {section}.{name}")
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value) or value < 0:
                raise ValueError(f"invalid threshold: {section}.{name}")
            settings[section][name] = int(value) if isinstance(value, Integral) else float(value)
    return settings


def _empty_region():
    return {"bbox_xyxy": None, "evaluable": False, "geometry_pass": False, "metrics": {}, "passed": False, "reasons": []}


def _reason(region, reason, geometry=False):
    if reason not in region["reasons"]:
        region["reasons"].append(reason)
    if geometry:
        region["geometry_pass"] = False


def _valid_points(points, confidence, width, height, confidence_min):
    confident = confidence >= confidence_min
    inside = (points[:, 0] >= 0) & (points[:, 0] < width) & (points[:, 1] >= 0) & (points[:, 1] < height)
    return confident, confident & inside


def _prepare_region(image, points, confidence, config, confidence_min):
    height, width = image.shape[:2]
    confident, valid = _valid_points(points, confidence, width, height, confidence_min)
    n_confident, n_valid = int(np.sum(confident)), int(np.sum(valid))
    region = _empty_region()
    region["geometry_pass"] = True
    # 用缩放均值避免任意有限原始响应求和溢出；返回的仍是原始响应的均值。
    response_scale = float(np.max(confidence[confident])) if n_confident else 0.0
    response_mean = float(response_scale * np.mean(confidence[confident] / response_scale)) if response_scale > 0 else 0.0
    region["metrics"] = {"confident_points": n_confident, "inframe_points": n_valid, "confidence_mean": response_mean}
    if n_valid < config["min_confident_points"]:
        _reason(region, "insufficient_confident_points", geometry=True)
    if n_confident and n_valid / n_confident < config["min_inframe_fraction"]:
        _reason(region, "landmarks_outside_image", geometry=True)
    if n_valid < 3:
        _reason(region, "roi_not_evaluable", geometry=True)
        return region, valid
    visible = points[valid]
    lower = np.maximum(np.floor(np.min(visible, axis=0)).astype(int), 0)
    upper = np.minimum(np.ceil(np.max(visible, axis=0)).astype(int) + 1, (width, height))
    x0, y0 = map(int, lower)
    x1, y1 = map(int, upper)
    region["bbox_xyxy"] = [x0, y0, x1, y1]
    native_width, native_height = x1 - x0, y1 - y0
    hull = cv2.convexHull(np.rint(visible - lower).astype(np.int32))
    mask = np.zeros((native_height, native_width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    hull_area = float(cv2.contourArea(hull))
    hull_fill = float(hull_area / max(native_width * native_height, 1))
    if hull_fill < config["min_hull_fill"]:
        _reason(region, "degenerate_landmark_hull", geometry=True)
    roi = image[y0:y1, x0:x1]
    measured = roi_metrics(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), mask)
    region["metrics"].update(measured)
    region["metrics"].update({
        "native_width_px": native_width,
        "native_height_px": native_height,
        "native_long_side_px": max(native_width, native_height),
        "native_short_side_px": min(native_width, native_height),
        "native_diagonal_px": float(np.hypot(native_width, native_height)),
        "hull_area_px2": hull_area,
        "hull_fill": hull_fill,
        "hsv_saturation_mean": 0.0,
    })
    eroded = cv2.erode(mask, np.ones((15, 15), dtype=np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    if np.any(eroded):
        region["metrics"]["hsv_saturation_mean"] = float(np.mean(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1][eroded]))
    region["evaluable"] = bool(measured["valid"] and measured["evaluated_pixels"] >= config["min_evaluated_pixels"])
    if not region["evaluable"]:
        _reason(region, "roi_not_evaluable")
    return region, valid


def _face_geometry(region, points, valid, body, body_valid, body_height, config):
    if region["bbox_xyxy"] is None:
        return
    metrics = region["metrics"]
    width, height = metrics["native_width_px"], metrics["native_height_px"]
    if width < config["min_width_px"] or height < config["min_height_px"]:
        _reason(region, "native_roi_too_small")
    if not config["min_aspect_ratio"] <= width / max(height, 1) <= config["max_aspect_ratio"]:
        _reason(region, "face_shape_implausible", geometry=True)
    if body_height <= 0 or max(width, height) > body_height * config["max_size_body_height_ratio"]:
        _reason(region, "face_body_scale_implausible", geometry=True)
    eye_indices = [index for index in (14, 15) if body_valid[index]]
    if not body_valid[0] or not eye_indices:
        _reason(region, "missing_body_head_anchors", geometry=True)
        return
    if int(np.sum(valid[27:36])) < config["min_face_nose_points"] or int(np.sum(valid[36:48])) < config["min_face_eye_points"]:
        _reason(region, "missing_face_nose_eye_landmarks", geometry=True)
        return
    x0, y0, x1, y1 = region["bbox_xyxy"]
    margin = np.array([width, height]) * config["head_bbox_margin_ratio"]
    anchors = body[[0] + eye_indices]
    matching = bool(np.all(anchors >= np.array([x0, y0]) - margin) and np.all(anchors <= np.array([x1, y1]) + margin))
    nose_points = points[27:36][valid[27:36]]
    nose = points[30] if valid[30] else np.median(nose_points, axis=0)
    nose_distance = float(np.linalg.norm(nose - body[0]))
    metrics["body_nose_distance_px"] = nose_distance
    if nose_distance > config["max_nose_distance_diagonal_ratio"] * metrics["native_diagonal_px"]:
        matching = False
    eye_centers = [np.mean(points[start:start + 6][valid[start:start + 6]], axis=0) for start in (36, 42) if np.any(valid[start:start + 6])]
    eye_distances = [float(min(np.linalg.norm(body[index] - center) for center in eye_centers)) for index in eye_indices]
    metrics["body_eye_distances_px"] = eye_distances
    if max(eye_distances) > config["max_eye_distance_diagonal_ratio"] * metrics["native_diagonal_px"]:
        matching = False
    if not matching:
        _reason(region, "face_head_mismatch", geometry=True)


def _hand_attachment(region, points, valid, body, body_valid, wrist, config):
    region["metrics"]["assigned_body_wrist"] = int(wrist)
    elbow = 3 if wrist == 4 else 6
    if not valid[0]:
        _reason(region, "missing_hand_root", geometry=True)
        return False
    if not body_valid[wrist] or not body_valid[elbow]:
        _reason(region, "missing_body_wrist_or_elbow", geometry=True)
        return False
    forearm = float(np.linalg.norm(body[wrist] - body[elbow]))
    distance = float(np.linalg.norm(points[0] - body[wrist]))
    diagonal = region["metrics"].get("native_diagonal_px", 0.0)
    allowed = max(config["max_root_distance_px_floor"], forearm * config["max_root_distance_forearm_ratio"], diagonal * config["max_root_distance_hand_diagonal_ratio"])
    region["metrics"].update({"forearm_length_px": forearm, "root_wrist_distance_px": distance, "root_wrist_max_distance_px": float(allowed)})
    attached = bool(forearm > 1 and distance <= allowed)
    if not attached:
        _reason(region, "hand_not_attached_to_wrist", geometry=True)
    if forearm <= 1 or diagonal > forearm * config["max_diagonal_forearm_ratio"]:
        _reason(region, "hand_spread_implausible", geometry=True)
    return attached


def _hands_geometry(regions, hands, valid_hands, body, body_valid, body_height, config):
    costs = np.full((2, 2), 1e12, dtype=np.float64)
    for hand_index, (points, valid) in enumerate(zip(hands, valid_hands)):
        if valid[0]:
            for wrist_index, wrist in enumerate((4, 7)):
                if body_valid[wrist]:
                    costs[hand_index, wrist_index] = np.linalg.norm(points[0] - body[wrist])
    assignment = min(permutations((0, 1)), key=lambda choice: sum(costs[index, choice[index]] for index in range(2)))
    attachments = []
    for index, (region, points, valid) in enumerate(zip(regions, hands, valid_hands)):
        metrics = region["metrics"]
        if region["bbox_xyxy"] is None:
            attachments.append(False)
            continue
        if metrics["native_long_side_px"] < config["min_long_side_px"] or metrics["native_short_side_px"] < config["min_short_side_px"]:
            _reason(region, "native_roi_too_small")
        if body_height <= 0 or metrics["native_long_side_px"] > body_height * config["max_size_body_height_ratio"]:
            _reason(region, "hand_spread_implausible", geometry=True)
        lengths = [float(np.linalg.norm(points[a] - points[b])) for a, b in _HAND_EDGES if valid[a] and valid[b]]
        median = float(np.median(lengths)) if lengths else 0.0
        maximum = float(max(lengths)) if lengths else 0.0
        metrics.update({"visible_bones": len(lengths), "median_bone_length_px": median, "max_bone_length_px": maximum})
        if median > metrics["native_diagonal_px"] * config["max_median_bone_diagonal_ratio"] or (maximum > 12 and maximum > max(median, 1) * config["max_bone_median_ratio"]):
            _reason(region, "hand_spread_implausible", geometry=True)
        attachments.append(_hand_attachment(region, points, valid, body, body_valid, (4, 7)[assignment[index]], config))
    # 两个 root 都最靠近同一腕时，仅在另一腕也能合法连接时接受双射。
    if np.argmin(costs[0]) == np.argmin(costs[1]) and max(np.min(costs, axis=1)) < 1e12 and not all(attachments):
        for region in regions:
            _reason(region, "duplicate_wrist_assignment", geometry=True)


def _quality_gate(region, config):
    metrics = region["metrics"]
    if not region["evaluable"]:
        return
    for key, minimum, reason in (
        ("laplacian_var", "min_laplacian_var", "low_laplacian"),
        ("gradient_mean", "min_gradient_mean", "low_gradient"),
        ("intensity_std", "min_intensity_std", "low_local_contrast"),
        ("laplacian_retention_sigma1", "min_laplacian_retention_sigma1", "low_multiscale_retention"),
    ):
        if metrics[key] < config[minimum]:
            _reason(region, reason)
    if metrics["saturation_fraction"] > config["max_saturation_fraction"]:
        _reason(region, "excessive_intensity_clipping")


def analyze_frame(image, candidate, confidence, n_persons, thresholds=None):
    """返回可用 json.dumps(..., allow_nan=False) 序列化的严格质量判定。

    strict_pass 要求单人、有效 body、face 和两只不同腕的 hand 全部通过。
    bbox_xyxy 为裁剪用整数半开区间；body.height_px 为关键点 y 极差。
    confidence 为原始 SimCC 响应；接受任意有限值，仅按 confidence_min 筛点。
    输入缺失、非有限数、错误形状返回拒绝记录，不抛出数组运算异常。
    """
    report = {
        "strict_pass": False,
        "reject_reasons": [],
        "regions": {name: _empty_region() for name in _REGION_SLICES},
        "body": {"height_px": 0.0, "person_bbox": None, "confident_points": 0, "passed": False, "reasons": []},
        "threshold_status": "uncalibrated_initial",
        "confidence_semantics": "dwpose_simcc_raw_response_not_probability",
        "effective_thresholds": deepcopy(DEFAULT_THRESHOLDS),
    }
    try:
        settings = _merge_thresholds(thresholds)
    except (ValueError, TypeError):
        report["reject_reasons"].append("invalid_thresholds")
        return report
    report["effective_thresholds"] = settings
    errors = report["reject_reasons"]
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or not image.size or image.dtype != np.uint8:
        errors.append("invalid_image")
    try:
        points = np.asarray(candidate, dtype=np.float64)
    except (ValueError, TypeError, OverflowError):
        points = np.empty(0)
    try:
        conf = np.asarray(confidence, dtype=np.float64)
    except (ValueError, TypeError, OverflowError):
        conf = np.empty(0)
    if points.shape != (134, 2):
        errors.append("invalid_candidate_shape")
    elif not np.isfinite(points).all():
        errors.append("nonfinite_candidate")
    if conf.shape != (134,):
        errors.append("invalid_confidence_shape")
    elif not np.isfinite(conf).all():
        errors.append("nonfinite_confidence")
    if isinstance(n_persons, (bool, np.bool_)) or not isinstance(n_persons, Integral) or n_persons != 1:
        errors.append("not_single_person")
    if any(reason != "not_single_person" for reason in errors):
        for region in report["regions"].values():
            region["reasons"] = ["invalid_input"]
        return report
    height, width = image.shape[:2]
    confidence_min = settings["general"]["confidence_min"]
    _, body_valid = _valid_points(points[:18], conf[:18], width, height, confidence_min)
    body = report["body"]
    body["confident_points"] = int(np.sum(body_valid))
    if np.any(body_valid):
        visible = points[:18][body_valid]
        lower, upper = np.min(visible, axis=0), np.max(visible, axis=0)
        body["height_px"] = float(upper[1] - lower[1])
        body["person_bbox"] = [int(np.floor(lower[0])), int(np.floor(lower[1])), min(width, int(np.ceil(upper[0])) + 1), min(height, int(np.ceil(upper[1])) + 1)]
    if body["confident_points"] < settings["body"]["min_confident_points"]:
        body["reasons"].append("insufficient_confident_points")
    if body["height_px"] <= 0 or body["height_px"] < settings["body"]["min_height_px"]:
        body["reasons"].append("body_height_too_small")
    body["passed"] = not body["reasons"]
    valid_regions = {}
    for name, indices in _REGION_SLICES.items():
        config = settings["face" if name == "face" else "hand"]
        region, valid = _prepare_region(image, points[indices], conf[indices], config, confidence_min)
        report["regions"][name] = region
        valid_regions[name] = valid
    _face_geometry(report["regions"]["face"], points[24:92], valid_regions["face"], points[:18], body_valid, body["height_px"], settings["face"])
    _hands_geometry([report["regions"][name] for name in ("hand_a", "hand_b")], [points[92:113], points[113:134]], [valid_regions[name] for name in ("hand_a", "hand_b")], points[:18], body_valid, body["height_px"], settings["hand"])
    errors.extend(f"body:{reason}" for reason in body["reasons"])
    for name, region in report["regions"].items():
        _quality_gate(region, settings["face" if name == "face" else "hand"])
        region["passed"] = bool(region["geometry_pass"] and region["evaluable"] and not region["reasons"])
        errors.extend(f"{name}:{reason}" for reason in region["reasons"])
    report["strict_pass"] = bool(not errors and body["passed"] and all(region["passed"] for region in report["regions"].values()))
    return report
