#!/usr/bin/env python3
"""SDPose-Wholebody (134-slot geometry order) geometric consistency auditor and anchor builder
for dual-person Q4_K_M hand-interaction prompts.

Implements the d_3D >= d_2D geometric lower-bound principle:
- Whenever SDPose detects a hand and a claimed body anchor with high confidence (score >= 0.30)
  and their 2D distance normalized by torso length T is large, physical contact is impossible
  in 3D as well -> HIGH-severity conflict with near-zero false positives.
- People are always sorted left-to-right by torso X center (never assuming p0 is left).
- Outputs structured per-pair/per-target conflict diagnostics and factual spatial-only
  SDPose geometric anchor blocks for conflict-triggered regeneration.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path
import re
from typing import Any

SCORE_MIN = 0.30

# 134-slot geometry order (cocowholebody133_to_dwpose134, verified against SDPose-Wholebody)
IDX_NOSE = 0
IDX_NECK = 1
IDX_R_SHOULDER = 2
IDX_R_ELBOW = 3
IDX_R_WRIST = 4
IDX_L_SHOULDER = 5
IDX_L_ELBOW = 6
IDX_L_WRIST = 7
IDX_R_HIP = 8
IDX_R_KNEE = 9
IDX_R_ANKLE = 10
IDX_L_HIP = 11
IDX_L_KNEE = 12
IDX_L_ANKLE = 13
IDX_R_EYE = 14
IDX_R_EAR = 15
IDX_L_EYE = 16
IDX_L_EAR = 17
FACE_SLICE = slice(24, 92)
L_HAND_SLICE = slice(92, 113)
R_HAND_SLICE = slice(113, 134)


def _valid_pt(pts: list, scores: list, idx: int, w: float, h: float, thr: float = SCORE_MIN) -> tuple[float, float] | None:
    if idx >= len(pts) or idx >= len(scores):
        return None
    pt = pts[idx]
    sc = scores[idx]
    if pt is None or sc is None or len(pt) < 2:
        return None
    x, y = float(pt[0]), float(pt[1])
    s = float(sc)
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(s)):
        return None
    if s < thr:
        return None
    if x < -5.0 or x > w + 5.0 or y < -5.0 or y > h + 5.0:
        return None
    return (x, y)


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _pt_to_seg_dist(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    vx, vy = b[0] - a[0], b[1] - a[1]
    wx, wy = p[0] - a[0], p[1] - a[1]
    seg_len2 = vx * vx + vy * vy
    if seg_len2 <= 1e-9:
        return math.hypot(wx, wy)
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / seg_len2))
    proj_x = a[0] + t * vx
    proj_y = a[1] + t * vy
    return math.hypot(p[0] - proj_x, p[1] - proj_y)


def _min_pts_to_pts(a_pts: list[tuple[float, float]], b_pts: list[tuple[float, float]]) -> float | None:
    if not a_pts or not b_pts:
        return None
    best2 = float("inf")
    for px, py in a_pts:
        for qx, qy in b_pts:
            dx = px - qx
            dy = py - qy
            d2 = dx * dx + dy * dy
            if d2 < best2:
                best2 = d2
    return math.sqrt(best2)


def _min_pts_to_segs(
    pts: list[tuple[float, float]],
    segs: list[tuple[tuple[float, float], tuple[float, float]]],
    extra_pts: list[tuple[float, float]] | None = None,
) -> float | None:
    if not pts or (not segs and not extra_pts):
        return None
    best = float("inf")
    for p in pts:
        for a, b in segs:
            d = _pt_to_seg_dist(p, a, b)
            if d < best:
                best = d
        if extra_pts:
            for q in extra_pts:
                d = _dist(p, q)
                if d < best:
                    best = d
    return best if math.isfinite(best) else None


def _extract_person(p_dict: dict[str, Any], w: float, h: float, thr: float = SCORE_MIN) -> dict[str, Any] | None:
    if not isinstance(p_dict, dict):
        return None
    pts = p_dict.get("points134") or []
    scores = p_dict.get("scores134") or []
    if len(pts) < 134 or len(scores) < 134:
        return None

    gp = lambda i: _valid_pt(pts, scores, i, w, h, thr)
    nose = gp(IDX_NOSE)
    neck = gp(IDX_NECK)
    r_sh = gp(IDX_R_SHOULDER)
    l_sh = gp(IDX_L_SHOULDER)
    r_el = gp(IDX_R_ELBOW)
    l_el = gp(IDX_L_ELBOW)
    r_wr = gp(IDX_R_WRIST)
    l_wr = gp(IDX_L_WRIST)
    r_hip = gp(IDX_R_HIP)
    l_hip = gp(IDX_L_HIP)
    r_knee = gp(IDX_R_KNEE)
    l_knee = gp(IDX_L_KNEE)
    r_ank = gp(IDX_R_ANKLE)
    l_ank = gp(IDX_L_ANKLE)

    torso_xs = [p[0] for p in (neck, r_sh, l_sh, r_hip, l_hip) if p is not None]
    bbox = p_dict.get("bbox_xyxy")
    if torso_xs:
        torso_cx = sum(torso_xs) / len(torso_xs)
    elif bbox and len(bbox) == 4:
        torso_cx = 0.5 * (float(bbox[0]) + float(bbox[2]))
    else:
        return None

    sh_pts = [p for p in (r_sh, l_sh) if p is not None]
    hip_pts = [p for p in (r_hip, l_hip) if p is not None]
    sh_y = sum(p[1] for p in sh_pts) / len(sh_pts) if sh_pts else (neck[1] if neck else None)
    hip_y = sum(p[1] for p in hip_pts) / len(hip_pts) if hip_pts else None

    mid_sh = (sum(p[0] for p in sh_pts) / len(sh_pts), sh_y) if sh_pts else neck
    mid_hip = (sum(p[0] for p in hip_pts) / len(hip_pts), hip_y) if hip_pts else None

    # Torso scale T
    T = None
    if mid_sh and mid_hip:
        T = _dist(mid_sh, mid_hip)
    if (T is None or T < 20.0) and r_sh and l_sh:
        T = max(T or 0.0, 1.5 * _dist(r_sh, l_sh))
    if (T is None or T < 20.0) and bbox and len(bbox) == 4:
        T = max(T or 0.0, 0.30 * abs(float(bbox[3]) - float(bbox[1])))
    if T is None or T < 20.0:
        T = 0.22 * h

    # Head/face anchor points (including estimated crown above nose for hair/top-of-head touches)
    head_pts: list[tuple[float, float]] = []
    for idx in (IDX_NOSE, IDX_R_EYE, IDX_R_EAR, IDX_L_EYE, IDX_L_EAR):
        p = gp(idx)
        if p is not None:
            head_pts.append(p)
    for idx in range(24, 92, 4):
        p = gp(idx)
        if p is not None:
            head_pts.append(p)
    head_top_y = min(p[1] for p in head_pts) if head_pts else None
    if nose is not None:
        head_pts.append((nose[0], max(0.0, nose[1] - 0.38 * T)))
        head_pts.append((nose[0] - 0.18 * T, max(0.0, nose[1] - 0.25 * T)))
        head_pts.append((nose[0] + 0.18 * T, max(0.0, nose[1] - 0.25 * T)))
        head_pts.append((nose[0], min(h, nose[1] + 0.20 * T)))  # chin/jaw

    # Shoulder/neck segments
    sh_segs = []
    sh_extra = [p for p in (neck, r_sh, l_sh) if p is not None]
    if r_sh and l_sh:
        sh_segs.append((r_sh, l_sh))

    # Waist/hip segments (hips + slightly above hips for waist belt)
    hip_segs = []
    hip_extra = list(hip_pts)
    if r_hip and l_hip:
        hip_segs.append((r_hip, l_hip))
        # Waist line ~20% above hip toward shoulder
        w_r = (r_hip[0], r_hip[1] - 0.20 * T)
        w_l = (l_hip[0], l_hip[1] - 0.20 * T)
        hip_segs.append((w_r, w_l))
    elif mid_hip:
        hip_extra.append((mid_hip[0], mid_hip[1] - 0.20 * T))

    # Torso segments (shoulders + hips + sides)
    torso_segs = list(sh_segs) + list(hip_segs)
    if r_sh and r_hip:
        torso_segs.append((r_sh, r_hip))
    if l_sh and l_hip:
        torso_segs.append((l_sh, l_hip))
    if mid_sh and mid_hip:
        torso_segs.append((mid_sh, mid_hip))

    # Thigh / leg / knee segments (start thigh at t=0.25 from hip->knee to separate thigh from hip!)
    def _lerp(a: tuple[float, float], b: tuple[float, float], t: float) -> tuple[float, float]:
        return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))

    r_thigh_segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    l_thigh_segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    thigh_segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    leg_segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    thigh_extra: list[tuple[float, float]] = []
    if r_hip and r_knee:
        seg = (_lerp(r_hip, r_knee, 0.25), r_knee)
        r_thigh_segs.append(seg)
        thigh_segs.append(seg)
        leg_segs.append(seg)
    elif r_knee:
        thigh_extra.append(r_knee)
    if l_hip and l_knee:
        seg = (_lerp(l_hip, l_knee, 0.25), l_knee)
        l_thigh_segs.append(seg)
        thigh_segs.append(seg)
        leg_segs.append(seg)
    elif l_knee:
        thigh_extra.append(l_knee)
    if r_knee and r_ank:
        leg_segs.append((r_knee, r_ank))
    if l_knee and l_ank:
        leg_segs.append((l_knee, l_ank))

    # Detect whether one specific leg is clearly raised / lifted horizontally
    def _thigh_angle_from_down(hip_p: tuple[float, float], knee_p: tuple[float, float]) -> float:
        dx, dy = knee_p[0] - hip_p[0], knee_p[1] - hip_p[1]
        norm_v = math.hypot(dx, dy)
        if norm_v < 1e-6:
            return 0.0
        cos_a = max(-1.0, min(1.0, dy / norm_v))
        return math.degrees(math.acos(cos_a))

    lifted_thigh_segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    lifted_thigh_side: str | None = None
    if r_hip and r_knee and l_hip and l_knee:
        ang_r = _thigh_angle_from_down(r_hip, r_knee)
        ang_l = _thigh_angle_from_down(l_hip, l_knee)
        dy_knees = (r_knee[1] - l_knee[1]) / T  # positive => left knee higher
        if (dy_knees > 0.25 and ang_l > 35.0) or (ang_l > 50.0 and ang_r < 35.0):
            lifted_thigh_side = "left"
            lifted_thigh_segs = list(l_thigh_segs)
        elif (dy_knees < -0.25 and ang_r > 35.0) or (ang_r > 50.0 and ang_l < 35.0):
            lifted_thigh_side = "right"
            lifted_thigh_segs = list(r_thigh_segs)
    elif l_hip and l_knee and _thigh_angle_from_down(l_hip, l_knee) > 50.0:
        lifted_thigh_side = "left"
        lifted_thigh_segs = list(l_thigh_segs)
    elif r_hip and r_knee and _thigh_angle_from_down(r_hip, r_knee) > 50.0:
        lifted_thigh_side = "right"
        lifted_thigh_segs = list(r_thigh_segs)

    # Extract each hand
    hands: dict[str, dict[str, Any]] = {}
    for side, wr_idx, el_idx, sh_idx, h_start, h_end in (
        ("right", IDX_R_WRIST, IDX_R_ELBOW, IDX_R_SHOULDER, 113, 134),
        ("left", IDX_L_WRIST, IDX_L_ELBOW, IDX_L_SHOULDER, 92, 113),
    ):
        wr_pt = gp(wr_idx)
        wr_sc = float(scores[wr_idx]) if scores[wr_idx] is not None else 0.0
        el_pt = gp(el_idx)
        sh_pt = gp(sh_idx)
        h21_pts: list[tuple[float, float]] = []
        h21_scores: list[float] = []
        for idx in range(h_start, h_end):
            p = gp(idx)
            if p is not None:
                h21_pts.append(p)
                h21_scores.append(float(scores[idx]))

        all_pts = ([wr_pt] if wr_pt is not None else []) + h21_pts
        # Prefer hand21 centroid if >= 3 valid points, else wrist
        if len(h21_pts) >= 3:
            cx = sum(p[0] for p in h21_pts) / len(h21_pts)
            cy = sum(p[1] for p in h21_pts) / len(h21_pts)
            center = (cx, cy)
        elif wr_pt is not None:
            center = wr_pt
        elif h21_pts:
            center = (sum(p[0] for p in h21_pts) / len(h21_pts), sum(p[1] for p in h21_pts) / len(h21_pts))
        else:
            center = None

        if wr_pt is not None or len(h21_pts) >= 6:
            evidence = "strong"
        elif len(h21_pts) >= 1:
            evidence = "weak"
        else:
            evidence = "missing"

        # Relative elevation y_rel uses wrist when available (fingertips hang downward from wrist)
        elev_y = wr_pt[1] if wr_pt is not None else (center[1] if center is not None else None)
        y_rel = (elev_y - sh_y) / T if (elev_y is not None and sh_y is not None) else None
        above_nose = (elev_y is not None and nose is not None and elev_y < nose[1])
        # Classify height band
        if y_rel is None:
            band = "unknown"
        elif above_nose or y_rel < -0.18:
            band = "above_head_or_high"
        elif y_rel < 0.15:
            band = "shoulder_or_head_level"
        elif y_rel < 0.72:
            band = "chest_mid_torso"
        elif y_rel < 1.32:
            band = "waist_hip_level"
        else:
            band = "below_hip_low"

        hands[side] = {
            "side": side,
            "wrist": wr_pt,
            "wrist_score": round(wr_sc, 3),
            "elbow": el_pt,
            "shoulder": sh_pt,
            "hand21_valid": len(h21_pts),
            "hand21_mean_score": round(sum(h21_scores) / len(h21_scores), 3) if h21_scores else 0.0,
            "pts": all_pts,
            "center": center,
            "evidence": evidence,
            "y_rel": round(y_rel, 3) if y_rel is not None else None,
            "band": band,
        }

    return {
        "sdpose_key": p_dict.get("sdpose_key"),
        "bbox": bbox,
        "torso_cx": torso_cx,
        "T": T,
        "sh_y": sh_y,
        "hip_y": hip_y,
        "nose": nose,
        "neck": neck,
        "mid_sh": mid_sh,
        "mid_hip": mid_hip,
        "r_hip": r_hip,
        "l_hip": l_hip,
        "r_knee": r_knee,
        "l_knee": l_knee,
        "head_pts": head_pts,
        "head_top_y": head_top_y,
        "sh_segs": sh_segs,
        "sh_extra": sh_extra,
        "hip_segs": hip_segs,
        "hip_extra": hip_extra,
        "torso_segs": torso_segs,
        "thigh_segs": thigh_segs,
        "l_thigh_segs": l_thigh_segs,
        "r_thigh_segs": r_thigh_segs,
        "lifted_thigh_segs": lifted_thigh_segs,
        "lifted_thigh_side": lifted_thigh_side,
        "leg_segs": leg_segs,
        "thigh_extra": thigh_extra,
        "hands": hands,
    }


def extract_pose_facts(kp_data: dict[str, Any], score_min: float = SCORE_MIN) -> dict[str, Any] | None:
    """Extract normalized left/right person & 4-hand geometric facts from an SDPose keypoints JSON."""
    w = float(kp_data.get("width") or 720)
    h = float(kp_data.get("height") or 960)
    ppl = kp_data.get("people") or {}
    parsed = []
    for k in sorted(ppl.keys()):
        p = _extract_person(ppl[k], w, h, score_min)
        if p is not None:
            parsed.append(p)
    if len(parsed) != 2:
        return None

    parsed.sort(key=lambda x: x["torso_cx"])
    L, R = parsed[0], parsed[1]
    x_sep_norm = abs(R["torso_cx"] - L["torso_cx"]) / max(w, 1.0)
    ambiguous_lr = x_sep_norm < 0.05
    T_mean = 0.5 * (L["T"] + R["T"])
    mid_x = 0.5 * (L["torso_cx"] + R["torso_cx"])

    # Compute distance matrices for each hand
    people_map = {"L": L, "R": R}
    hand_dists: dict[tuple[str, str], dict[str, float | None]] = {}
    for pk, me in people_map.items():
        ok = "R" if pk == "L" else "L"
        other = people_map[ok]
        Tm = me["T"]
        for side in ("right", "left"):
            h_obj = me["hands"][side]
            hpts = h_obj["pts"]
            other_side = "left" if side == "right" else "right"
            own_other_pts = me["hands"][other_side]["pts"]
            d_own_head = _min_pts_to_pts(hpts, me["head_pts"])
            d_other_head = _min_pts_to_pts(hpts, other["head_pts"])
            d_own_sh = _min_pts_to_segs(hpts, me["sh_segs"], me["sh_extra"])
            d_other_sh = _min_pts_to_segs(hpts, other["sh_segs"], other["sh_extra"])
            d_own_hip = _min_pts_to_segs(hpts, me["hip_segs"], me["hip_extra"])
            d_other_hip = _min_pts_to_segs(hpts, other["hip_segs"], other["hip_extra"])
            d_own_torso = _min_pts_to_segs(hpts, me["torso_segs"], me["sh_extra"] + me["hip_extra"])
            d_other_torso = _min_pts_to_segs(hpts, other["torso_segs"], other["sh_extra"] + other["hip_extra"])
            d_own_thigh = _min_pts_to_segs(hpts, me["thigh_segs"], me["thigh_extra"])
            d_own_ipsi_thigh = _min_pts_to_segs(hpts, me["l_thigh_segs"] if side == "left" else me["r_thigh_segs"])
            d_own_lifted_thigh = _min_pts_to_segs(hpts, me["lifted_thigh_segs"])
            d_own_leg = _min_pts_to_segs(hpts, me["leg_segs"], me["thigh_extra"])
            d_other_thigh = _min_pts_to_segs(hpts, other["thigh_segs"], other["thigh_extra"])
            d_other_leg = _min_pts_to_segs(hpts, other["leg_segs"], other["thigh_extra"])
            d_own_other_hand = _min_pts_to_pts(hpts, own_other_pts)
            d_other_rh = _min_pts_to_pts(hpts, other["hands"]["right"]["pts"])
            d_other_lh = _min_pts_to_pts(hpts, other["hands"]["left"]["pts"])
            other_hands_valid = [d for d in (d_other_rh, d_other_lh) if d is not None]
            d_other_any_hand = min(other_hands_valid) if other_hands_valid else None

            def norm(val: float | None, scale: float) -> float | None:
                return round(val / scale, 3) if val is not None else None

            hand_dists[(pk, side)] = {
                "own_head": norm(d_own_head, Tm),
                "other_head": norm(d_other_head, T_mean),
                "own_shoulder": norm(d_own_sh, Tm),
                "other_shoulder": norm(d_other_sh, T_mean),
                "own_hip": norm(d_own_hip, Tm),
                "other_hip": norm(d_other_hip, T_mean),
                "own_torso": norm(d_own_torso, Tm),
                "other_torso": norm(d_other_torso, T_mean),
                "own_thigh": norm(d_own_thigh, Tm),
                "own_ipsi_thigh": norm(d_own_ipsi_thigh, Tm),
                "own_lifted_thigh": norm(d_own_lifted_thigh, Tm),
                "own_leg": norm(d_own_leg, Tm),
                "other_thigh": norm(d_other_thigh, T_mean),
                "other_leg": norm(d_other_leg, T_mean),
                "own_other_hand": norm(d_own_other_hand, Tm),
                "other_right_hand": norm(d_other_rh, T_mean),
                "other_left_hand": norm(d_other_lh, T_mean),
                "other_any_hand": norm(d_other_any_hand, T_mean),
                "own_thigh_px": round(d_own_thigh, 1) if d_own_thigh is not None else None,
                "own_lifted_thigh_px": round(d_own_lifted_thigh, 1) if d_own_lifted_thigh is not None else None,
                "other_any_hand_px": round(d_other_any_hand, 1) if d_other_any_hand is not None else None,
            }

    # Global minimum inter-person hand distance
    inter_pairs = {}
    inter_vals = []
    for hL in ("right", "left"):
        for hR in ("right", "left"):
            d = _min_pts_to_pts(L["hands"][hL]["pts"], R["hands"][hR]["pts"])
            if d is not None:
                dn = round(d / T_mean, 3)
                inter_pairs[f"L.{hL}-R.{hR}"] = dn
                inter_vals.append(dn)
    min_inter_hand = min(inter_vals) if inter_vals else None

    # Check if all 4 hands have strong geometry
    strong_hands_count = sum(
        1 for pk in ("L", "R") for sd in ("right", "left")
        if people_map[pk]["hands"][sd]["evidence"] == "strong"
    )

    return {
        "fid": kp_data.get("fid"),
        "width": w,
        "height": h,
        "x_sep_norm": round(x_sep_norm, 4),
        "ambiguous_lr": ambiguous_lr,
        "mid_x": mid_x,
        "T_mean": round(T_mean, 1),
        "people": people_map,
        "hand_dists": hand_dists,
        "inter_pairs": inter_pairs,
        "min_inter_hand": min_inter_hand,
        "strong_hands_count": strong_hands_count,
    }


# ---------------------------------------------------------------------------
# Clause-level claim parser for Q4_K_M hand descriptions
# ---------------------------------------------------------------------------

PERSON_LEFT_RE = re.compile(
    r"\b(?:the\s+person\s+on\s+the\s+left|the\s+left\s+(?:person|figure|individual|subject)(?:'s)?)\b",
    re.I,
)
PERSON_RIGHT_RE = re.compile(
    r"\b(?:the\s+person\s+on\s+the\s+right|the\s+right\s+(?:person|figure|individual|subject)(?:'s)?)\b",
    re.I,
)
BOTH_PEOPLE_RE = re.compile(
    r"\b(?:both\s+(?:people|figures|individuals)|the\s+two\s+(?:people|figures)?)\b",
    re.I,
)

# Explicit "<person> <hand>" e.g., "the right person's left hand", "left person's raised right hand"
EXPLICIT_PERSON_HAND_RE = re.compile(
    r"\bthe\s+(left|right)\s+(?:person|figure|individual)'?s\s+(?:[\w-]+\s+){0,2}?(left|right)\s+(?:hand|arm|wrist|fingers?|palm)\b",
    re.I,
)
# Possessive hand under active subject: "their left hand", "their raised right arm", "the left hand"
LOCAL_HAND_RE = re.compile(
    r"\b(?:their|the)\s+(?:own\s+)?(?:[\w-]+\s+){0,2}?(left|right)\s+(?:hand|arm|wrist|fingers?|palm)\b",
    re.I,
)
BOTH_HANDS_RE = re.compile(r"\bboth\s+(?:hands|arms)\b", re.I)

NEGATION_RE = re.compile(
    r"\b(?:no\s+hand|no\s+other\s+hand|not\s+touching|without\s+touching|without\s+contact|"
    r"no\s+contact|no\s+overlap|no\s+hand\s+interaction|neither\s+hand|never\s+touching|"
    r"clear\s+of|away\s+from|do\s+not\s+touch|don't\s+touch|remain\s+separate|"
    r"no\s+hand\s+involved|no\s+hand\s+overlaps?|without\s+making\s+contact|rather\s+than)\b",
    re.I,
)

# Action / location predicates
THIGH_LEG_OWN_RE = re.compile(
    r"\b(?:rests?|resting|placed|places?|lays?|lying|pressed|pressing|touches?|touching|"
    r"grips?|gripping|holds?|holding|supports?|supporting|lies?|settles?|settled|sits?|sitting|"
    r"curls?|curled|planted|tucked)\b[^.;,]{0,65}?"
    r"\b(?:on|against|upon|over|along|atop|around)\s+(?:their\s+)?(?:own\s+)?(?:[\w-]+\s+){0,3}?"
    r"(?:thigh|upper\s+thigh|knee|lap|leg|shin)\b",
    re.I,
)
THIGH_LEG_OTHER_RE = re.compile(
    r"\b(?:rests?|resting|placed|places?|touches?|touching|grips?|gripping|holds?|holding|"
    r"wraps?|wrapping|lies?|sits?)\b[^.;,]{0,65}?"
    r"\b(?:on|against|over|around)\s+the\s+(left|right|other)\s+(?:person|figure|individual)'?s\s+"
    r"(?:[\w-]+\s+){0,3}?(?:thigh|knee|lap|leg)\b",
    re.I,
)

HEAD_FACE_OWN_RE = re.compile(
    r"\b(?:touches?|touching|rests?|resting|cups?|cupping|places?|placed|holds?|holding|"
    r"presses?|pressed|brushes?|brushing|tucks?|tucked|gathers?|gathered|frames?|framing|"
    r"tilts?|supports?|supporting|pulls?|pulling|strokes?|stroking)\b[^.;,]{0,65}?"
    r"\b(?:against|on|to|at|under|behind|beside|into|through)\s+(?:the\s+side\s+of\s+)?"
    r"(?:their\s+)?(?:own\s+)?(?:[\w-]+\s+){0,2}?(?:face|cheek|chin|hair|head|temple|forehead|jaw|ear|nape)\b",
    re.I,
)
HEAD_FACE_OTHER_RE = re.compile(
    r"\b(?:touches?|touching|rests?|resting|cups?|cupping|places?|placed|holds?|holding|"
    r"strokes?|stroking|brushes?|brushing|caresses?|caressing|patting|pats?)\b[^.;,]{0,65}?"
    r"\b(?:against|on|around|under|behind|at)\s+the\s+(left|right|other)\s+(?:person|figure|individual)'?s\s+"
    r"(?:[\w-]+\s+){0,2}?(?:face|cheek|chin|hair|head|temple|forehead|jaw|ear|neck)\b",
    re.I,
)

OTHER_SHOULDER_RE = re.compile(
    r"\b(?:rests?|resting|placed|places?|drapes?|draped|wraps?|wrapped|clutches?|clutching|"
    r"grips?|gripping|holds?|holding|touches?|touching|lies?|sits?)\b[^.;,]{0,65}?"
    r"\b(?:on|over|around|across|against)\s+the\s+(left|right|other)\s+(?:person|figure|individual)'?s\s+"
    r"(?:[\w-]+\s+){0,2}?shoulder\b",
    re.I,
)

RAISED_HIGH_RE = re.compile(
    r"\b(?:raises?|raising|raised|lifts?|lifting|lifted|extends?|extending|extended|holds?|holding)\b"
    r"[^.;,]{0,50}?\b(?:high\s+overhead|overhead|high\s+in\s+the\s+air|high\s+up|high\s+above|"
    r"above\s+(?:their|the)\s+head|high\s+in\s+a\s+waving|up\s+high)\b",
    re.I,
)

LOW_SIDE_RE = re.compile(
    r"\b(?:hand|arm)\s+(?:is\s+)?(?:hangs?|hanging|rests?|resting|lowered|drops?|dropped)\s+"
    r"(?:low|down|naturally|loosely|relaxed)?\s*(?:down\s+)?(?:at|by|along|beside)\s+"
    r"(?:their|the)\s+(?:own\s+)?(?:side|hip|thigh|leg|lap)\b(?!\s+of\s+(?:the\s+)?(?:fist|handle|cup|phone|bottle|spoon|bag|head|face|jaw|palm|finger|hand|box|card|object|glass|plate|mug|umbrella|camera))",
    re.I,
)

# Inter-person hand holding / clasping (strict: NEVER match objects like "papers held by the right person",
# hyphenated "cup-holding hands", or solo self-clasped hands unless inter-person context is explicit)
INTER_HAND_GLOBAL_POS_RE = re.compile(
    r"(?<!-)\b(?:hold(?:s|ing)?\s+hands\b|"
    r"(?:left|right)\s+(?:hand|wrist)\s+(?:is|are)\s+(?:held|gripped|grasped|clasped)\s+by\s+the\s+(?:person|left|right|other)|"
    r"clasp(?:s|ed|ing)?\s+each\s+other'?s\s+hands|"
    r"clasp(?:s|ed|ing)?\s+the\s+(?:left|right|other)\s+(?:person|figure|individual)'?s\s+(?:left|right)?\s*(?:hand|wrist)|"
    r"interlock(?:s|ed|ing)?\s+fingers\s+(?:with\s+each\s+other|between\s+them|at\s+the\s+center\s+of\s+the\s+pair)|"
    r"interlac(?:e|es|ed|ing)\s+fingers\s+(?:with\s+each\s+other|between\s+them|at\s+the\s+center\s+of\s+the\s+pair)|"
    r"shak(?:e|es|ing)\s+hands|"
    r"wraps?\s+(?:their\s+)?(?:left|right)?\s*(?:hand|fingers)\s+around\s+the\s+(?:left|right|other)\s+(?:person|figure|individual)'?s\s+(?:left|right)?\s*(?:hand|wrist)|"
    r"(?:grips?|grasps?|holds?)\s+the\s+(?:left|right|other)\s+(?:person|figure|individual)'?s\s+(?:left|right)?\s*(?:hand|wrist))\b",
    re.I,
)

# Specific directed hand-to-hand contact: "<subject hand> ... <other person>'s <hand>"
SPECIFIC_HAND_TO_HAND_RE = re.compile(
    r"\b(?:wraps?|wrapping|holds?|holding|grips?|gripping|grasps?|grasping|clasps?|clasping|"
    r"interlocks?|interlocking|interlaces?|interlacing|touches?|touching|presses?|pressing)\b"
    r"[^.;,]{0,60}?\bthe\s+(left|right|other)\s+(?:person|figure|individual)'?s\s+"
    r"(?:[\w-]+\s+){0,2}?(left|right)?\s*(?:hand|wrist|fingers?|palm)\b",
    re.I,
)
PASSIVE_HELD_BY_RE = re.compile(
    r"\b(?:left|right)\s+(?:hand|wrist)\s+is\s+(?:held|gripped|grasped|clasped)\s+by\s+the\s+(?:person\s+on\s+the\s+(?:left|right)|(?:left|right|other)\s+person)\b",
    re.I,
)

NO_INTER_CONTACT_RE = re.compile(
    r"\b(?:no\s+hand\s+interaction\s+between\s+the\s+two|no\s+other\s+hand\s+interactions?|"
    r"hands?\s+(?:do\s+not|don't)\s+touch|without\s+touching\s+each\s+other|"
    r"no\s+overlap\s+between\s+the\s+two\s+people'?s\s+hands|"
    r"two\s+people'?s\s+(?:arms|hands)\s+remain\s+separate)\b",
    re.I,
)

OUT_OF_FRAME_RE = re.compile(r"\b(?:out\s+of\s+frame|outside\s+the\s+frame|cropped\s+out)\b", re.I)


PREPOSITION_OBJ_RE = re.compile(
    r"\b(?:by|of|on|around|over|against|toward|towards|to|from|behind|beside|near|with|into|"
    r"holding|touching|gripping|grasping|wrapping|hugging|embracing|supporting|clasping)\s+$",
    re.I,
)
LIFTED_LEG_WORD_RE = re.compile(r"\b(?:raised|lifted|elevated|extended|outstretched)\s+(?:[\w-]+\s+){0,2}?(?:thigh|leg|knee)\b", re.I)
OWN_HANDS_TOGETHER_RE = re.compile(
    r"\b(?:clasps?|clasping|interlaces?|interlacing|interlocks?|interlocking|presses?|pressing|"
    r"holds?|holding|brings?|bringing|joins?|joining|folds?|folding)\s+"
    r"(?:both\s+(?:of\s+)?their\s+hands|their\s+(?:own\s+)?hands|their\s+two\s+hands)\s+"
    r"(?:together|in\s+front|at\s+chest|at\s+waist)\b",
    re.I,
)


def _is_subject_mention(clause: str, match_start: int) -> bool:
    prefix = clause[:match_start].strip()
    if not prefix:
        return True
    # Allow only leading conjunctions/discourse markers before a subject
    if re.fullmatch(r"(?:and|while|whereas|but|then|as|meanwhile|simultaneously|next|furthermore|additionally)[,:]?", prefix, re.I):
        return True
    if PREPOSITION_OBJ_RE.search(clause[:match_start]):
        return False
    return match_start <= 22 and not re.search(r"\b(?:is|are|was|were|by|to|on|of|around|with|against)\b", prefix, re.I)


UNSPECIFIED_HAND_RE = re.compile(r"\b(?:one\s+(?:hand|arm)|the\s+other\s+(?:hand|arm))\b", re.I)


def _split_clauses(text: str) -> list[str]:
    # Split on sentence boundaries, semicolons, while/whereas (with or without comma),
    # and coordinating "and" when introducing a new person/hand/action clause
    parts = re.split(
        r"(?<=[.!?;])\s+|"
        r"(?:,\s*|\s+)(?=(?:while|whereas)\b)|"
        r",\s+and\s+(?=(?:the\s+(?:person|left|right)|their\s+(?:left|right|other)|one\s+(?:hand|arm)|"
        r"rests?|raises?|lifts?|extends?|holds?|wraps?|places?|hangs?|drops?|keeps?|brings?|reaches?)\b)|"
        r"\s+and\s+(?=(?:their\s+(?:left|right|other)\s+(?:hand|arm)|brings?\s+their\s+(?:left|right)|"
        r"rests?\s+their\s+(?:left|right)|places?\s+their\s+(?:left|right)|extends?\s+their\s+(?:left|right)|"
        r"raises?\s+their\s+(?:left|right)|holds?\s+their\s+(?:left|right))\b)",
        text.strip(),
    )
    return [p.strip() for p in parts if p.strip()]


def _resolve_hand_for_match(clause: str, match_start: int, default_person: str | None, default_hand: str | None) -> tuple[str | None, list[str]]:
    """Find the closest hand reference strictly before/around a predicate match to prevent cross-hand leakage."""
    window = clause[:match_start + 35]
    # Check all explicit hand mentions in window and pick the LAST one before match_start (or closest)
    candidates: list[tuple[int, str | None, str]] = []
    for m in EXPLICIT_PERSON_HAND_RE.finditer(window):
        if m.start() <= match_start + 15:
            p = "L" if m.group(1).lower() == "left" else "R"
            candidates.append((m.start(), p, m.group(2).lower()))
    for m in LOCAL_HAND_RE.finditer(window):
        if m.start() <= match_start + 25:
            prefix = window[:m.start()].lower()
            if not re.search(r"\b(?:other|left|right)\s+(?:person|figure|individual)'?s\s*$", prefix):
                candidates.append((m.start(), default_person, m.group(1).lower()))
    for m in BOTH_HANDS_RE.finditer(window):
        if m.start() <= match_start + 15:
            candidates.append((m.start(), default_person, "both"))
    for m in UNSPECIFIED_HAND_RE.finditer(window):
        if m.start() <= match_start + 15:
            candidates.append((m.start(), default_person, "unspecified"))

    if candidates:
        candidates.sort(key=lambda x: x[0])
        pos, p, h = candidates[-1]
        # Reject stale hand mentions far earlier in a long clause (>85 chars before predicate)
        if match_start - pos > 85:
            return (p, [])
        if h == "unspecified":
            return (p, [])
        if h == "both":
            return (p, ["left", "right"])
        return (p, [h])

    if match_start <= 60:
        if default_hand == "both":
            return (default_person, ["left", "right"])
        if default_hand in ("left", "right"):
            return (default_person, [default_hand])
    return (default_person, [])


def extract_prompt_claims(text: str) -> list[dict[str, Any]]:
    """Extract verifiable spatial/contact/elevation claims from a Q4_K_M hand description."""
    claims: list[dict[str, Any]] = []
    clauses = _split_clauses(text)
    active_person: str | None = None

    # First check global inter-person hand holding (only in non-negated clauses)
    for cl in clauses:
        cl_neg = bool(NEGATION_RE.search(cl))
        if not cl_neg and INTER_HAND_GLOBAL_POS_RE.search(cl):
            claims.append({
                "type": "inter_hand_global",
                "person": "BOTH",
                "hand": "any",
                "quote": cl[:180],
            })
            break

    for cl in clauses:
        # Update active_person ONLY when person mention is the grammatical subject of the clause
        m_left = PERSON_LEFT_RE.search(cl)
        m_right = PERSON_RIGHT_RE.search(cl)
        m_both = BOTH_PEOPLE_RE.search(cl)

        subj_candidates = []
        if m_left and _is_subject_mention(cl, m_left.start()):
            subj_candidates.append((m_left.start(), "L"))
        if m_right and _is_subject_mention(cl, m_right.start()):
            subj_candidates.append((m_right.start(), "R"))
        if m_both and _is_subject_mention(cl, m_both.start()):
            subj_candidates.append((m_both.start(), "BOTH"))
        if subj_candidates:
            subj_candidates.sort(key=lambda x: x[0])
            active_person = subj_candidates[0][1]

        # Identify subject (person, hand) for this clause
        subj_person = active_person
        subj_hand: str | None = None

        # Check explicit "<left|right> person's <left|right> hand" when in subject position
        m_eh = EXPLICIT_PERSON_HAND_RE.search(cl)
        if m_eh and _is_subject_mention(cl, m_eh.start()):
            subj_person = "L" if m_eh.group(1).lower() == "left" else "R"
            subj_hand = m_eh.group(2).lower()
            active_person = subj_person
        else:
            m_lh = LOCAL_HAND_RE.search(cl)
            if m_lh and subj_person in ("L", "R"):
                # Ensure this hand mention isn't the object of "around/on the other person's..."
                prefix = cl[:m_lh.start()].lower()
                if not re.search(r"\b(?:other|left|right)\s+(?:person|figure|individual)'?s\s*$", prefix):
                    subj_hand = m_lh.group(1).lower()
            elif BOTH_HANDS_RE.search(cl) and subj_person in ("L", "R"):
                subj_hand = "both"

        # Skip negated clauses for positive contact assertions
        is_neg = bool(NEGATION_RE.search(cl))
        if is_neg:
            continue

        hands_to_check = ["left", "right"] if subj_hand == "both" else ([subj_hand] if subj_hand in ("left", "right") else [])

        # 0. Own two hands clasped/held together
        if subj_person in ("L", "R") and OWN_HANDS_TOGETHER_RE.search(cl):
            claims.append({
                "type": "own_hands_together",
                "person": subj_person,
                "hand": "both",
                "quote": cl[:180],
            })

        # 1. Own thigh / leg / knee contact
        m_th = THIGH_LEG_OWN_RE.search(cl)
        if m_th and not THIGH_LEG_OTHER_RE.search(cl):
            p_res, h_res = _resolve_hand_for_match(cl, m_th.start(), subj_person, subj_hand)
            if p_res in ("L", "R") and h_res:
                refers_lifted = bool(LIFTED_LEG_WORD_RE.search(cl[max(0, m_th.start() - 10):m_th.end() + 20]))
                for h_side in h_res:
                    claims.append({
                        "type": "own_thigh_leg",
                        "person": p_res,
                        "hand": h_side,
                        "refers_lifted": refers_lifted,
                        "quote": cl[:180],
                    })

        # 2. Other person's thigh / leg / knee contact
        m_ot = THIGH_LEG_OTHER_RE.search(cl)
        if m_ot:
            p_res, h_res = _resolve_hand_for_match(cl, m_ot.start(), subj_person, subj_hand)
            if p_res in ("L", "R") and h_res:
                tgt_word = m_ot.group(1).lower()
                tgt_person = ("R" if p_res == "L" else "L") if tgt_word == "other" else ("L" if tgt_word == "left" else "R")
                if tgt_person != p_res:
                    for h_side in h_res:
                        claims.append({
                            "type": "other_thigh_leg",
                            "person": p_res,
                            "hand": h_side,
                            "target_person": tgt_person,
                            "quote": cl[:180],
                        })

        # 3. Own head / face / hair contact
        m_hf = HEAD_FACE_OWN_RE.search(cl)
        if m_hf and not HEAD_FACE_OTHER_RE.search(cl):
            p_res, h_res = _resolve_hand_for_match(cl, m_hf.start(), subj_person, subj_hand)
            if p_res in ("L", "R") and h_res:
                for h_side in h_res:
                    claims.append({
                        "type": "own_head_face",
                        "person": p_res,
                        "hand": h_side,
                        "quote": cl[:180],
                    })

        # 4. Other person's head / face / hair contact
        m_oh = HEAD_FACE_OTHER_RE.search(cl)
        if m_oh:
            p_res, h_res = _resolve_hand_for_match(cl, m_oh.start(), subj_person, subj_hand)
            if p_res in ("L", "R") and h_res:
                tgt_word = m_oh.group(1).lower()
                tgt_person = ("R" if p_res == "L" else "L") if tgt_word == "other" else ("L" if tgt_word == "left" else "R")
                if tgt_person != p_res:
                    for h_side in h_res:
                        claims.append({
                            "type": "other_head_face",
                            "person": p_res,
                            "hand": h_side,
                            "target_person": tgt_person,
                            "quote": cl[:180],
                        })

        # 5. Other person's shoulder contact
        m_os = OTHER_SHOULDER_RE.search(cl)
        if m_os:
            p_res, h_res = _resolve_hand_for_match(cl, m_os.start(), subj_person, subj_hand)
            if p_res in ("L", "R") and h_res:
                tgt_word = m_os.group(1).lower()
                tgt_person = ("R" if p_res == "L" else "L") if tgt_word == "other" else ("L" if tgt_word == "left" else "R")
                if tgt_person != p_res:
                    for h_side in h_res:
                        claims.append({
                            "type": "other_shoulder",
                            "person": p_res,
                            "hand": h_side,
                            "target_person": tgt_person,
                            "quote": cl[:180],
                        })

        # 6. Elevation: raised high overhead
        m_rh = RAISED_HIGH_RE.search(cl)
        if m_rh:
            p_res, h_res = _resolve_hand_for_match(cl, m_rh.start(), subj_person, subj_hand)
            if p_res in ("L", "R") and h_res:
                for h_side in h_res:
                    claims.append({
                        "type": "raised_high",
                        "person": p_res,
                        "hand": h_side,
                        "quote": cl[:180],
                    })

        # 7. Elevation: low / hanging at side
        m_ls = LOW_SIDE_RE.search(cl)
        if m_ls:
            p_res, h_res = _resolve_hand_for_match(cl, m_ls.start(), subj_person, subj_hand)
            if p_res in ("L", "R") and h_res:
                for h_side in h_res:
                    claims.append({
                        "type": "low_at_side",
                        "person": p_res,
                        "hand": h_side,
                        "quote": cl[:180],
                    })

        # 8. Specific hand holding other person's hand
        m_shh = SPECIFIC_HAND_TO_HAND_RE.search(cl)
        if m_shh:
            p_res, h_res = _resolve_hand_for_match(cl, m_shh.start(), subj_person, subj_hand)
            if p_res in ("L", "R") and h_res:
                tgt_word = m_shh.group(1).lower()
                tgt_hand = m_shh.group(2).lower() if m_shh.group(2) else "any"
                tgt_person = ("R" if p_res == "L" else "L") if tgt_word == "other" else ("L" if tgt_word == "left" else "R")
                if tgt_person != p_res:
                    for h_side in h_res:
                        claims.append({
                            "type": "specific_hand_to_hand",
                            "person": p_res,
                            "hand": h_side,
                            "target_person": tgt_person,
                            "target_hand": tgt_hand,
                            "quote": cl[:180],
                        })
        else:
            m_phb = PASSIVE_HELD_BY_RE.search(cl)
            if m_phb:
                p_res, h_res = _resolve_hand_for_match(cl, m_phb.start(), subj_person, subj_hand)
                if p_res in ("L", "R") and h_res:
                    for h_side in h_res:
                        claims.append({
                            "type": "specific_hand_to_hand",
                            "person": p_res,
                            "hand": h_side,
                            "target_person": "R" if p_res == "L" else "L",
                            "target_hand": "any",
                            "quote": cl[:180],
                        })

        # 9. Out of frame claim
        m_oof = OUT_OF_FRAME_RE.search(cl)
        if m_oof:
            p_res, h_res = _resolve_hand_for_match(cl, m_oof.start(), subj_person, subj_hand)
            if p_res in ("L", "R") and h_res:
                for h_side in h_res:
                    claims.append({
                        "type": "out_of_frame",
                        "person": p_res,
                        "hand": h_side,
                        "quote": cl[:180],
                    })

    return claims


# ---------------------------------------------------------------------------
# Geometric consistency evaluator (d_3D >= d_2D)
# ---------------------------------------------------------------------------

def _closest_regions_summary(dists: dict[str, float | None], top_k: int = 3) -> list[tuple[str, float]]:
    keys = (
        "other_left_hand", "other_right_hand", "own_other_hand",
        "own_head", "other_head", "own_shoulder", "other_shoulder",
        "own_hip", "other_hip", "own_thigh", "other_thigh",
    )
    items = [(k, dists[k]) for k in keys if dists.get(k) is not None]
    items.sort(key=lambda x: x[1])
    return items[:top_k]


def check_prompt_geometry(text: str, facts: dict[str, Any]) -> dict[str, Any]:
    """Compare extracted prompt claims against SDPose geometric facts.
    Returns structured report with conflicts list and overall status.
    """
    claims = extract_prompt_claims(text)
    conflicts: list[dict[str, Any]] = []
    seen_keys: set[tuple] = set()

    ambig_lr = facts["ambiguous_lr"]
    ppl = facts["people"]
    hdists = facts["hand_dists"]

    def add_conflict(severity: str, code: str, person: str, hand: str, detail: str, quote: str, extra: dict | None = None):
        key = (code, person, hand)
        if key in seen_keys:
            return
        seen_keys.add(key)
        item = {
            "severity": severity,
            "code": code,
            "person": person,
            "hand": hand,
            "detail": detail,
            "quote": quote,
        }
        if extra:
            item.update(extra)
        conflicts.append(item)

    for cl in claims:
        ctype = cl["type"]
        pk = cl["person"]
        hs = cl["hand"]
        quote = cl["quote"]

        # Global inter-person hand holding check (person-swap invariant!)
        if ctype == "inter_hand_global":
            min_d = facts["min_inter_hand"]
            if min_d is not None and facts["strong_hands_count"] >= 3 and min_d > 0.70:
                add_conflict(
                    "HIGH", "hallucinated_hand_holding", "BOTH", "any",
                    f"prompt claims inter-person hand holding/clasping, but min SDPose hand-to-hand distance is {min_d:.2f}*T (>0.70*T)",
                    quote, {"min_inter_hand_T": min_d},
                )
            continue

        # Skip person-attributed checks when left/right people horizontally overlap (<5% W)
        if ambig_lr:
            continue

        me = ppl[pk]
        if ctype == "own_hands_together":
            hl = me["hands"]["left"]
            hr = me["hands"]["right"]
            if hl["evidence"] == "strong" and hr["evidence"] == "strong":
                d_own = hdists[(pk, "left")]["own_other_hand"]
                if d_own is not None and d_own > 0.70:
                    add_conflict(
                        "HIGH", "hallucinated_own_hands_together", pk, "both",
                        f"prompt claims {pk} holds/clasps own hands together, but SDPose dist(L,R)={d_own:.2f}*T (>0.70*T)",
                        quote, {"dist_own_hands_T": d_own},
                    )
            continue

        h_obj = me["hands"][hs]
        if h_obj["evidence"] != "strong":
            continue
        dists = hdists[(pk, hs)]
        other_hs = "left" if hs == "right" else "right"
        other_h_obj = me["hands"][other_hs]
        other_dists = hdists[(pk, other_hs)]

        # 1. Own thigh / leg / knee contact (Pair 1344 failure mode!)
        if ctype == "own_thigh_leg":
            d_th = dists["own_thigh"]
            d_lifted = dists["own_lifted_thigh"]
            d_ipsi = dists["own_ipsi_thigh"]
            d_leg = dists["own_leg"]
            d_hip = dists["own_hip"]
            d_other_h = dists["other_any_hand"]

            # Case A: prompt explicitly specifies the raised/lifted thigh/leg and SDPose detects a lifted leg
            if cl.get("refers_lifted") and d_lifted is not None and d_lifted > 0.55:
                closest = _closest_regions_summary(dists)
                add_conflict(
                    "HIGH", "hallucinated_lifted_thigh_contact", pk, hs,
                    f"prompt places {pk}.{hs}_hand on own lifted/raised thigh, but dist_lifted_thigh={d_lifted:.2f}*T (px={dists['own_lifted_thigh_px']}), actual closest={closest}",
                    quote, {"dist_lifted_thigh_T": d_lifted, "closest": closest},
                )
            else:
                d_best = min(x for x in (d_th, d_leg) if x is not None) if (d_th is not None or d_leg is not None) else None
                # Case B: hand is genuinely far from BOTH thighs/legs
                far_both = (d_best is not None and d_best > 0.60 and (d_hip is None or d_hip > 0.45))
                # Case C: hand is right in the inter-person hand cluster (<0.12*T from other person's hand)
                # while far from its ipsilateral thigh (>0.55*T) and not on own thigh (>0.30*T)
                in_other_hand_cluster = (
                    d_other_h is not None and d_other_h < 0.12
                    and d_ipsi is not None and d_ipsi > 0.55
                    and (d_th is None or d_th > 0.30)
                )
                if far_both or in_other_hand_cluster:
                    od_th = other_dists["own_thigh"]
                    is_lr_swap = (other_h_obj["evidence"] == "strong" and od_th is not None and od_th < 0.30)
                    code = "lr_hand_swap_own_thigh" if is_lr_swap else "hallucinated_own_thigh_contact"
                    closest = _closest_regions_summary(dists)
                    add_conflict(
                        "HIGH", code, pk, hs,
                        f"prompt places {pk}.{hs}_hand on own thigh/leg, but dist_own_thigh={d_best}, dist_ipsi_thigh={d_ipsi}, dist_other_hand={d_other_h}, actual closest={closest}",
                        quote, {"dist_own_thigh_T": d_best, "dist_ipsi_thigh_T": d_ipsi, "closest": closest},
                    )

        # 2. Other person's thigh / leg contact
        elif ctype == "other_thigh_leg":
            d_th = dists["other_thigh"]
            d_leg = dists["other_leg"]
            d_best = min(x for x in (d_th, d_leg) if x is not None) if (d_th is not None or d_leg is not None) else None
            if d_best is not None and d_best > 0.70:
                closest = _closest_regions_summary(dists)
                add_conflict(
                    "HIGH", "hallucinated_other_thigh_contact", pk, hs,
                    f"prompt places {pk}.{hs}_hand on other person's thigh/leg, but dist={d_best:.2f}*T, actual closest={closest}",
                    quote, {"dist_other_thigh_T": d_best, "closest": closest},
                )

        # 3. Own head / face / hair contact
        elif ctype == "own_head_face":
            d_hd = dists["own_head"]
            y_rel = h_obj["y_rel"]
            if d_hd is not None and d_hd > 0.65 and (y_rel is None or y_rel > 0.20):
                od_hd = other_dists["own_head"]
                is_lr_swap = (other_h_obj["evidence"] == "strong" and od_hd is not None and od_hd < 0.30)
                code = "lr_hand_swap_own_head" if is_lr_swap else "hallucinated_own_head_contact"
                closest = _closest_regions_summary(dists)
                add_conflict(
                    "HIGH", code, pk, hs,
                    f"prompt places {pk}.{hs}_hand on own head/face/hair, but dist_own_head={d_hd:.2f}*T, y_rel={y_rel}, actual closest={closest}",
                    quote, {"dist_own_head_T": d_hd, "y_rel": y_rel, "closest": closest},
                )

        # 4. Other person's head / face / hair contact
        elif ctype == "other_head_face":
            d_hd = dists["other_head"]
            if d_hd is not None and d_hd > 0.75:
                od_hd = other_dists["other_head"]
                is_lr_swap = (other_h_obj["evidence"] == "strong" and od_hd is not None and od_hd < 0.35)
                code = "lr_hand_swap_other_head" if is_lr_swap else "hallucinated_other_head_contact"
                closest = _closest_regions_summary(dists)
                add_conflict(
                    "HIGH", code, pk, hs,
                    f"prompt places {pk}.{hs}_hand on other person's head/face, but dist_other_head={d_hd:.2f}*T, actual closest={closest}",
                    quote, {"dist_other_head_T": d_hd, "closest": closest},
                )

        # 5. Other person's shoulder contact
        elif ctype == "other_shoulder":
            d_sh = dists["other_shoulder"]
            if d_sh is not None and d_sh > 0.80:
                od_sh = other_dists["other_shoulder"]
                is_lr_swap = (other_h_obj["evidence"] == "strong" and od_sh is not None and od_sh < 0.35)
                code = "lr_hand_swap_other_shoulder" if is_lr_swap else "hallucinated_other_shoulder_contact"
                closest = _closest_regions_summary(dists)
                add_conflict(
                    "HIGH", code, pk, hs,
                    f"prompt places {pk}.{hs}_hand on other person's shoulder, but dist_other_shoulder={d_sh:.2f}*T, actual closest={closest}",
                    quote, {"dist_other_shoulder_T": d_sh, "closest": closest},
                )

        # 6. Elevation: raised high overhead vs actually low at waist/below
        elif ctype == "raised_high":
            y_rel = h_obj["y_rel"]
            if y_rel is not None and y_rel > 0.45:
                oy_rel = other_h_obj["y_rel"]
                is_lr_swap = (other_h_obj["evidence"] == "strong" and oy_rel is not None and oy_rel < 0.05)
                code = "lr_hand_swap_raised_high" if is_lr_swap else "elevation_raised_vs_low"
                add_conflict(
                    "HIGH", code, pk, hs,
                    f"prompt claims {pk}.{hs}_hand is raised high/overhead, but SDPose y_rel={y_rel:.2f}*T ({h_obj['band']}), other_hand y_rel={oy_rel}",
                    quote, {"y_rel": y_rel, "other_y_rel": oy_rel},
                )

        # 7. Elevation: low at side vs actually raised above shoulder
        elif ctype == "low_at_side":
            y_rel = h_obj["y_rel"]
            if y_rel is not None and y_rel < -0.20:
                oy_rel = other_h_obj["y_rel"]
                is_lr_swap = (other_h_obj["evidence"] == "strong" and oy_rel is not None and oy_rel > 0.55)
                code = "lr_hand_swap_low_side" if is_lr_swap else "elevation_low_vs_raised"
                add_conflict(
                    "HIGH", code, pk, hs,
                    f"prompt claims {pk}.{hs}_hand hangs low at side, but SDPose y_rel={y_rel:.2f}*T ({h_obj['band']}, above shoulder), other_hand y_rel={oy_rel}",
                    quote, {"y_rel": y_rel, "other_y_rel": oy_rel},
                )

        # 8. Specific hand holding other person's hand
        elif ctype == "specific_hand_to_hand":
            tgt_h = cl.get("target_hand", "any")
            d_any = dists["other_any_hand"]
            d_spec = dists[f"other_{tgt_h}_hand"] if tgt_h in ("left", "right") else d_any
            if d_any is not None and d_any > 0.65:
                od_any = other_dists["other_any_hand"]
                is_lr_swap = (other_h_obj["evidence"] == "strong" and od_any is not None and od_any < 0.30)
                code = "lr_hand_swap_hand_holding" if is_lr_swap else "hallucinated_specific_hand_contact"
                closest = _closest_regions_summary(dists)
                add_conflict(
                    "HIGH", code, pk, hs,
                    f"prompt claims {pk}.{hs}_hand holds other person's {tgt_h} hand, but dist_other_any_hand={d_any:.2f}*T, other_hand_dist={od_any}, closest={closest}",
                    quote, {"dist_other_any_hand_T": d_any, "other_hand_dist_T": od_any},
                )
            elif d_spec is not None and d_spec > 0.65 and d_any is not None and d_any < 0.30:
                # Right person's claimed target hand was swapped (e.g. said other's right hand when it's other's left hand)
                add_conflict(
                    "MEDIUM", "target_hand_lr_swap", pk, hs,
                    f"prompt claims {pk}.{hs}_hand holds other's {tgt_h} hand (dist={d_spec:.2f}*T), while other person's opposite hand is at {d_any:.2f}*T",
                    quote, {"dist_spec_T": d_spec, "dist_any_T": d_any},
                )

        # 9. Out of frame claim vs clearly inside image
        elif ctype == "out_of_frame":
            c = h_obj["center"]
            if c is not None and h_obj["hand21_valid"] >= 14:
                w, h = facts["width"], facts["height"]
                if 0.08 * w <= c[0] <= 0.92 * w and 0.08 * h <= c[1] <= 0.92 * h:
                    add_conflict(
                        "MEDIUM", "claimed_out_of_frame_but_visible", pk, hs,
                        f"prompt claims {pk}.{hs}_hand is out of frame, but SDPose detects {h_obj['hand21_valid']}/21 pts well inside canvas at ({c[0]:.0f},{c[1]:.0f})",
                        quote, {"hand21_valid": h_obj["hand21_valid"]},
                    )

    high_cnt = sum(1 for c in conflicts if c["severity"] == "HIGH")
    med_cnt = sum(1 for c in conflicts if c["severity"] == "MEDIUM")
    status = "CONFLICT_HIGH" if high_cnt > 0 else ("CONFLICT_MED" if med_cnt > 0 else "PASS")
    return {
        "status": status,
        "high_count": high_cnt,
        "medium_count": med_cnt,
        "claims_checked": len(claims),
        "ambiguous_lr": ambig_lr,
        "conflicts": conflicts,
    }


# ---------------------------------------------------------------------------
# Factual spatial-only SDPose geometric anchor builder (for repair/regeneration)
# ---------------------------------------------------------------------------

def build_geometry_anchor_block(facts: dict[str, Any], prior_conflicts: list[dict[str, Any]] | None = None) -> str:
    """Build a concise, strictly factual, gender-neutral SDPose geometric guide for Q4_K_M."""
    ppl = facts["people"]
    hdists = facts["hand_dists"]
    mid_x = facts["mid_x"]
    T_mean = facts["T_mean"]

    band_text = {
        "above_head_or_high": "raised high above shoulder/head level",
        "shoulder_or_head_level": "at shoulder or head height",
        "chest_mid_torso": "at chest/mid-torso height",
        "waist_hip_level": "at waist/hip height",
        "below_hip_low": "low below hip level",
        "unknown": "at an uncertain height",
    }

    lines = [
        "VERIFIED POSE GEOMETRY CONSTRAINTS (strictly follow these measured anatomical hand locations; "
        "do NOT contradict them, and omit detailed actions for any hand marked low-evidence/occluded):"
    ]

    for pk, label in (("L", "The person on the left"), ("R", "The person on the right")):
        me = ppl[pk]
        for side in ("right", "left"):
            h_obj = me["hands"][side]
            if h_obj["evidence"] != "strong":
                lines.append(
                    f"- {label}'s {side} hand: low visibility / occluded in skeleton "
                    f"(valid hand keypoints={h_obj['hand21_valid']}/21) -> do NOT invent specific fingers or contacts; "
                    f"describe briefly as partially occluded/unseen or omit."
                )
                continue

            d = hdists[(pk, side)]
            tags = [band_text.get(h_obj["band"], "visible")]
            c = h_obj["center"]
            if c is not None and abs(c[0] - mid_x) < 0.45 * T_mean:
                tags.append("positioned between the two people")

            # Report verified close anchors (<0.32 * T)
            near = []
            if d["other_right_hand"] is not None and d["other_right_hand"] < 0.30:
                near.append("very close to / contacting the other person's right hand")
            if d["other_left_hand"] is not None and d["other_left_hand"] < 0.30:
                near.append("very close to / contacting the other person's left hand")
            if d["own_other_hand"] is not None and d["own_other_hand"] < 0.28:
                near.append("close to their own other hand")
            if d["own_head"] is not None and d["own_head"] < 0.32:
                near.append("near their own head/face")
            if d["other_head"] is not None and d["other_head"] < 0.32:
                near.append("near the other person's head/face")
            if d["other_shoulder"] is not None and d["other_shoulder"] < 0.35:
                near.append("near the other person's shoulder")
            if d["own_thigh"] is not None and d["own_thigh"] < 0.25 and not (d["other_any_hand"] is not None and d["other_any_hand"] < 0.15):
                near.append("near their own thigh/leg")
            elif d["own_hip"] is not None and d["own_hip"] < 0.25 and not (d["other_any_hand"] is not None and d["other_any_hand"] < 0.15):
                near.append("near their own hip/waist")
            if d["other_hip"] is not None and d["other_hip"] < 0.30 and not (d["other_any_hand"] is not None and d["other_any_hand"] < 0.15):
                near.append("near the other person's waist/hip")

            if near:
                tags.append("; ".join(near[:3]))

            # Explicitly forbid clearly distant regions if prior conflict occurred on this hand
            if prior_conflicts:
                for cf in prior_conflicts:
                    if cf.get("person") == pk and cf.get("hand") == side:
                        if "thigh" in cf["code"]:
                            tags.append("NOT touching thigh or leg")
                        elif "head" in cf["code"]:
                            tags.append("NOT touching head or face")
                        elif "shoulder" in cf["code"]:
                            tags.append("NOT touching shoulder")
                        elif "hand_holding" in cf["code"] or "hand_contact" in cf["code"]:
                            tags.append("NOT holding the other person's hand")

            lines.append(f"- {label}'s {side} hand: " + ", ".join(tags) + ".")

    if facts["min_inter_hand"] is not None and facts["min_inter_hand"] > 0.70 and facts["strong_hands_count"] >= 3:
        lines.append("- Global hand contact: the two people's hands are clearly separated (NO hand-holding or interlocking fingers).")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Full-dataset audit CLI
# ---------------------------------------------------------------------------

def _build_kp_map(dataset_dir: Path) -> dict[str, Path]:
    geom_idx = dataset_dir / "pairs" / "pairs_index_geometry.jsonl"
    kp_by_rgb: dict[str, Path] = {}
    if geom_idx.is_file():
        with geom_idx.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                t = rec.get("target") or {}
                rgb = t.get("rgb")
                kpp = t.get("keypoints_json")
                if rgb and kpp and Path(kpp).is_file():
                    kp_by_rgb[rgb] = Path(kpp)
    return kp_by_rgb


BACKFILL_KP_DIR = Path("/data/shangguanrz/datasets/xiaohognshu(two-rl)/q4km_prompts_v2/sdpose_kp_backfill")


def resolve_kp_path(
    target_rgb_path: str,
    kp_by_rgb: dict[str, Path],
    fallback_dir: Path,
    backfill_dir: Path | None = BACKFILL_KP_DIR,
) -> Path | None:
    stem = Path(target_rgb_path).stem
    # Check backfill first if present (used for missing or invalid_lt2 targets)
    if backfill_dir is not None:
        bf = backfill_dir / f"{stem}_keypoints.json"
        if bf.is_file():
            return bf
    p = kp_by_rgb.get(target_rgb_path)
    if p is not None and p.is_file():
        return p
    cand = fallback_dir / f"{stem}_keypoints.json"
    return cand if cand.is_file() else None


def run_dataset_audit(
    dataset_dir: Path,
    results_dir: Path,
    out_json: Path | None = None,
    kp_fallback_dir: Path | None = None,
) -> dict[str, Any]:
    pairs_path = dataset_dir / "pairs" / "pairs.jsonl"
    rows = [json.loads(l) for l in pairs_path.open(encoding="utf-8") if l.strip()]
    by_target: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_target[r["target_rgb_path"]].append(r)

    kp_by_rgb = _build_kp_map(dataset_dir)
    if kp_fallback_dir is None:
        kp_fallback_dir = Path("/data/shangguanrz/datasets/xiaohongshu(two)/frames/geometry/skeleton/sdpose_2d_kp")

    stats = collections.Counter()
    code_counts_targets = collections.Counter()
    code_counts_pairs = collections.Counter()
    flagged_targets: list[dict[str, Any]] = []

    for tpath, recs in sorted(by_target.items()):
        lead_pid = recs[0]["pair_id"]
        hd_path = results_dir / lead_pid / "prompt" / "hand_description.txt"
        if not hd_path.is_file():
            stats["missing_prompt_targets"] += 1
            stats["missing_prompt_pairs"] += len(recs)
            continue
        desc = hd_path.read_text(encoding="utf-8").strip()

        kpp = resolve_kp_path(tpath, kp_by_rgb, kp_fallback_dir)
        if kpp is None:
            stats["no_geometry_targets"] += 1
            stats["no_geometry_pairs"] += len(recs)
            continue

        kp_data = json.loads(kpp.read_text(encoding="utf-8"))
        facts = extract_pose_facts(kp_data)
        if facts is None:
            stats["invalid_geometry_targets"] += 1
            stats["invalid_geometry_pairs"] += len(recs)
            continue

        res = check_prompt_geometry(desc, facts)
        stats["audited_targets"] += 1
        stats["audited_pairs"] += len(recs)
        if facts["ambiguous_lr"]:
            stats["ambiguous_lr_targets"] += 1
        stats[f"status_{res['status']}_targets"] += 1
        stats[f"status_{res['status']}_pairs"] += len(recs)

        if res["conflicts"]:
            for cf in res["conflicts"]:
                code_counts_targets[f"{cf['severity']}:{cf['code']}"] += 1
                code_counts_pairs[f"{cf['severity']}:{cf['code']}"] += len(recs)
            flagged_targets.append({
                "lead_pair_id": lead_pid,
                "pair_ids": [r["pair_id"] for r in recs],
                "pair_count": len(recs),
                "target_rgb_path": tpath,
                "keypoints_json": str(kpp),
                "status": res["status"],
                "high_count": res["high_count"],
                "medium_count": res["medium_count"],
                "conflicts": res["conflicts"],
                "hand_description": desc,
            })

    summary = {
        "total_pairs": len(rows),
        "total_unique_targets": len(by_target),
        "stats": dict(stats),
        "conflict_codes_by_targets": dict(code_counts_targets.most_common()),
        "conflict_codes_by_pairs": dict(code_counts_pairs.most_common()),
        "flagged_targets_count": len(flagged_targets),
        "flagged_high_targets": sum(1 for x in flagged_targets if x["high_count"] > 0),
        "flagged_high_pairs": sum(x["pair_count"] for x in flagged_targets if x["high_count"] > 0),
        "flagged_med_only_targets": sum(1 for x in flagged_targets if x["high_count"] == 0 and x["medium_count"] > 0),
        "flagged_med_only_pairs": sum(x["pair_count"] for x in flagged_targets if x["high_count"] == 0 and x["medium_count"] > 0),
    }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"summary": summary, "flagged_targets": flagged_targets}
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {"summary": summary, "flagged_targets": flagged_targets}


def main():
    ap = argparse.ArgumentParser(description="Audit XHS dual-RL Q4_K_M prompts against SDPose 134-keypoint geometry.")
    ap.add_argument("--dataset-dir", type=Path, default=Path("/data/shangguanrz/datasets/xiaohognshu(two-rl)"))
    ap.add_argument("--results-dir", type=Path, default=Path("/data/shangguanrz/datasets/xiaohognshu(two-rl)/q4km_prompts_v2/results"))
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--show-samples", type=int, default=15)
    args = ap.parse_args()

    report = run_dataset_audit(args.dataset_dir, args.results_dir, args.out_json)
    s = report["summary"]
    print("=== SDPose GEOMETRIC CONSISTENCY AUDIT SUMMARY ===")
    print(json.dumps(s, ensure_ascii=False, indent=2))
    print(f"\n--- Top {args.show_samples} HIGH-severity flagged targets ---")
    highs = [x for x in report["flagged_targets"] if x["high_count"] > 0]
    for item in highs[:args.show_samples]:
        print(f"\n[{item['lead_pair_id']}] pairs={item['pair_count']} high={item['high_count']}")
        for cf in item["conflicts"]:
            print(f"  * {cf['severity']} {cf['code']} ({cf['person']}.{cf['hand']}): {cf['detail']}")
            print(f"    quote: {cf['quote']!r}")


if __name__ == "__main__":
    main()
