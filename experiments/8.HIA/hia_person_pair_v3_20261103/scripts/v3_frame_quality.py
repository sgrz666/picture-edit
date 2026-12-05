"""V3 帧级判定：脸 presence-only、单手 trainable、无可见糊手、膝盖以上。

复用 v3_quality 的 ROI 度量与 hand/face 子判定；本模块只改组合策略与 loss_mask。
"""
from __future__ import annotations

import numpy as np

from v3_quality import (DEFAULT_CONFIG, _configuration, _face_assessment,
                        _sharpness, assess_frame)

HAND_ALLOWED = ("visible_clear", "occluded", "out_of_frame")


def _filter_config(config):
    """允许传入含 v3 body 扩展键/顶层元数据的完整配置；只保留 _configuration 认识的键。"""
    if config is None:
        return None
    result = {}
    for section in ("body", "face", "hand"):
        values = config.get(section) if isinstance(config, dict) else None
        if isinstance(values, dict):
            result[section] = {key: value for key, value in values.items()
                               if key in DEFAULT_CONFIG[section]}
    return result


def _array(value, shape):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError("invalid_numeric_array")
    return result


def assess_face_presence(image_bgr, detection, config=None):
    """V3 脸门：只判存在/几何，不判清晰度。config 需把 face 清晰度阈值设为 0。"""
    failed = {"usable": False, "passed": False, "bbox_xyxy": None, "landmarks5": None,
              "metrics": {}, "evidence": {}, "reasons": [], "quality_score": 0.,
              "support_type": "presence_only", "presence_only": True}
    try:
        settings = _configuration(_filter_config(config))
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
    result = _face_assessment(image_bgr, detection.get("face"), primary, candidate, confidence, settings["face"])
    result["support_type"] = "presence_only"
    result["presence_only"] = True
    return result


def _hand_reasons(hand):
    reasons = []
    for reason in hand.get("reasons", []) or []:
        if isinstance(reason, str) and reason not in reasons:
            reasons.append(reason)
    return reasons


def assess_frame_v3(image_bgr, detection, hands, body, face=None, config=None):
    """V3 帧门：膝盖以上 + 脸存在 + 至少一手 trainable + 无可见糊手。

    main_pass 为总开关；main_pass=False 时所有 loss_mask 强制关闭。
    """
    settings = _configuration(_filter_config(config))
    base = assess_frame(image_bgr, detection, hands, _filter_config(config))
    face = face if isinstance(face, dict) else base["face"]
    body = body if isinstance(body, dict) else {}
    reasons = list(body.get("reasons", []))
    for reason in face.get("reasons", []) or []:
        if reason not in reasons:
            reasons.append(reason)

    hands_evaluated = bool(isinstance(hands, dict) and hands)
    hand_quality = {}
    any_trainable = False
    hand_status_ok = True
    for name in ("hand_a", "hand_b"):
        hand = (base.get("hands") or {}).get(name, {}) or {}
        status = hand.get("status", "unknown")
        trainable = bool(hand.get("usable") is True and status == "visible_clear")
        hand_quality[name] = dict(hand)
        hand_quality[name]["trainable"] = trainable
        if not hands_evaluated:
            hand_quality[name]["status"] = "not_evaluated"
            hand_quality[name]["trainable"] = False
            continue
        any_trainable = any_trainable or trainable
        if status not in HAND_ALLOWED:
            hand_status_ok = False
            reasons.append(f"{name}:{status}")
            for reason in _hand_reasons(hand):
                code = f"{name}:{reason}"
                if code not in reasons:
                    reasons.append(code)
    if hands_evaluated and not any_trainable:
        reasons.append("no_hand_trainable")
    if not body.get("full_above_knee"):
        reasons.append("body_not_kneeup")
    if face.get("usable") is not True:
        reasons.append("face_not_present")

    main_pass = bool(body.get("full_above_knee") and face.get("usable") is True
                     and hand_status_ok and any_trainable and not body.get("reasons"))
    losses = {"body": bool(main_pass), "face": bool(main_pass and face.get("usable") is True),
              "hand_a": bool(main_pass and hand_quality["hand_a"].get("trainable")),
              "hand_b": bool(main_pass and hand_quality["hand_b"].get("trainable"))}
    strict = bool(main_pass and losses["hand_a"] and losses["hand_b"])
    scores = []
    if face.get("usable"):
        scores.append(face.get("quality_score", 0.))
    for name in ("hand_a", "hand_b"):
        if hand_quality[name].get("status") in ("visible_clear", "visible_blurry"):
            scores.append(hand_quality[name].get("quality_score", 0.))

    face_part = "face_present" if face.get("usable") else "face_missing"
    body_part = "body_kneeup" if body.get("full_above_knee") else "body_not_kneeup"
    hand_parts = []
    for name in ("hand_a", "hand_b"):
        hand = hand_quality[name]
        suffix = "trainable" if hand.get("trainable") else "no_supervision"
        hand_parts.append(f"{name}:{hand.get('status', 'unknown')}:{suffix}")

    result = dict(base)
    result.update(main_pass=main_pass, strict_subset=strict, reasons=reasons,
                  loss_mask=losses, body=body, face=face, hands=hand_quality,
                  hand_any_trainable=any_trainable,
                  hand_any_clear=any(hand_quality[name].get("status") == "visible_clear"
                                     for name in ("hand_a", "hand_b")),
                  hand_status_ok=hand_status_ok,
                  quality_score=float(min(scores)) if main_pass and scores else 0.,
                  audit_stratum="|".join([face_part, body_part, *hand_parts]),
                  effective_config=settings,
                  threshold_status="v3_strict_hand_one_trainable")
    return result


def replay_hand_decision(hand, config=None):
    """用存储的 ROI metrics 按当前 hand settings 重判旧帧；不调用模型。"""
    settings = _configuration(_filter_config(config))["hand"]
    hand = hand if isinstance(hand, dict) else {}
    stored_status = hand.get("status", "unknown")
    stored_usable = bool(hand.get("usable") is True)
    metrics = hand.get("metrics") or {}
    base = {"reasons": _hand_reasons(hand), "metrics": metrics,
            "bbox_xyxy": hand.get("bbox_xyxy"), "landmarks21": hand.get("landmarks21"),
            "evidence": hand.get("evidence") or {},
            "quality_score": hand.get("quality_score", 0.)}
    if stored_status in ("occluded", "out_of_frame"):
        return {**base, "status": stored_status, "usable": False, "trainable": False}
    long_side = metrics.get("native_long_side_px")
    short_side = metrics.get("native_short_side_px")
    aspect = metrics.get("aspect_ratio")
    if not metrics.get("valid") or long_side is None or short_side is None:
        return {**base, "status": stored_status, "usable": stored_usable, "trainable": stored_usable}
    reasons = []
    passed, sharp_reasons, rank = _sharpness(metrics, settings)
    reasons.extend(sharp_reasons)
    long_side, short_side = float(long_side), float(short_side)
    if long_side < settings["min_long_side_px"] or short_side < settings["min_short_side_px"]:
        reasons.append("visible_hand_too_small_to_assess")
        passed = False
    max_aspect = settings.get("max_aspect_ratio", 0.)
    if max_aspect > 0. and aspect is not None and float(aspect) > max_aspect:
        reasons.append("hand_aspect_ratio_too_extreme")
        passed = False
    handedness = ((hand.get("evidence") or {}).get("handedness_score"))
    min_hand = settings.get("min_handedness_score", 0.)
    if min_hand > 0. and handedness is not None and float(handedness) < min_hand:
        reasons.append("low_handedness_score")
        passed = False
    status = "visible_clear" if passed else "visible_blurry"
    trainable = bool(passed and long_side >= settings["strict_min_long_side_px"]
                     and short_side >= settings["strict_min_short_side_px"])
    return {**base, "status": status, "usable": trainable, "trainable": trainable,
            "reasons": reasons}
