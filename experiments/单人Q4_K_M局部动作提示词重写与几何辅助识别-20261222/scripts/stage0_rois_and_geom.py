#!/usr/bin/env python3
"""Stage 0: Target B ROI cropping (F1/F2, H1/H2/H3), Hand Quality Checks, and SDPose Geometry Extraction.

Runs on the remote server (reading original Target B RGBs and official SDPose-Wholebody 134-slot keypoints).
Strictly follows the experiment plan:
- Face F1 (1.3x tight face) & F2 (1.8x full head): original resolution, aspect-ratio preserved,
  real head rotation preserved, NO 5-point frontal alignment, NO beautify/sharpen/SR,
  pad when near boundary and record valid region.
- Hand H1 (1.5x tight), H2 (2.2x context), H3 (interaction ROI when hands are close or hand is near face):
  built strictly from SDPose-Wholebody 21 hand keypoints (geometry134 slots 92..112 & 113..133).
- 7-item Hand Crop Quality Check to flag false crops (e.g. pair_845) without discarding real occluded hands.
- SDPose 2D geometry helper: screen position, above_head, near_face, near_chest, hands_close,
  head_roll_deg, 2D finger-extension hints, and bystander risk (raw_persons_detected > 1).
- Renders annotated Target B overlay + saves all ROIs + writes data/stage0_rois_geom.json & data/model_lock.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

UPSTREAM_EXP_ROOT = Path(
    "/data/shangguanrz/pic-edit-experiments/one/原生Qwen高清人脸参考与单人提示词重写消融-20261222"
)
UPSTREAM_REUSE_ROOT = Path(
    "/data/shangguanrz/pic-edit-experiments/one/原生Qwen原图分辨率人脸参考与局部重绘消融-20261222"
)
SDPOSE_KP_ROOT = Path(
    "/data/shangguanrz/datasets/xiaohongshu(single-rl)/geometry/skeleton/sdpose_2d_kp"
)
DEFAULT_SERVER_EXP_ROOT = Path(
    "/data/shangguanrz/pic-edit-experiments/one/单人Q4_K_M局部动作提示词重写与几何辅助识别-20261222"
)
GLIMMER_DIR = Path("/data/shangguanrz/models/Muse-Glimmer-1.5-30B-Q8_0")
Q4_DIR = Path("/data/shangguanrz/pic-edit-models/Qwen-Image-2.1-PE-MTP-Q4_K_M")
LLAMA_Q4_BIN = Path("/data/shangguanrz/tools/llama-cpp/b11617-cuda12.8/llama-b11617/llama-server")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def estimate_qwen_visual_tokens(w: int, h: int, min_tokens: int = 1024, max_tokens: int = 4096) -> dict[str, int]:
    """Approximate Qwen2.5/3-VL visual token count (patch 14x14, 2x2 spatial merge -> 28px grid, or 32px grid)."""
    # llama.cpp Qwen3.5-VL uses 32x32 pixel blocks (patch 16 + 2x2 merge) for token estimation;
    # exact prompt_tokens will be recorded from llama-server usage during Stage 1.
    raw_grid = max(1, math.ceil(w / 32)) * max(1, math.ceil(h / 32))
    est = max(min_tokens, min(max_tokens, raw_grid))
    return {"raw_grid_32px": raw_grid, "est_tokens_min1024": est}


def crop_with_pad(
    im: Image.Image,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    pad_color: tuple[int, int, int] = (0, 0, 0),
) -> tuple[Image.Image, dict[str, Any]]:
    """Crop [x0, y0, x1, y1] from original resolution preserving exact 1:1 aspect ratio, padding OOB."""
    W, H = im.size
    ix0 = int(math.floor(x0))
    iy0 = int(math.floor(y0))
    ix1 = int(math.ceil(x1))
    iy1 = int(math.ceil(y1))
    cw = max(1, ix1 - ix0)
    ch = max(1, iy1 - iy0)

    # Overlap with valid canvas [0, W) x [0, H)
    sx0 = max(0, ix0)
    sy0 = max(0, iy0)
    sx1 = min(W, ix1)
    sy1 = min(H, iy1)

    pl = max(0, -ix0)
    pt = max(0, -iy0)
    pr = max(0, ix1 - W)
    pb = max(0, iy1 - H)

    if pl == 0 and pt == 0 and pr == 0 and pb == 0:
        crop = im.crop((sx0, sy0, sx1, sy1))
    else:
        crop = Image.new("RGB", (cw, ch), pad_color)
        if sx1 > sx0 and sy1 > sy0:
            crop.paste(im.crop((sx0, sy0, sx1, sy1)), (pl, pt))

    valid_w = max(0, sx1 - sx0)
    valid_h = max(0, sy1 - sy0)
    oob_ratio = round(1.0 - (valid_w * valid_h) / max(1.0, float(cw * ch)), 4)

    meta = {
        "box_xyxy_req": [ix0, iy0, ix1, iy1],
        "box_xyxy_clamped": [sx0, sy0, sx1, sy1],
        "wh": [cw, ch],
        "pad_ltrb": [pl, pt, pr, pb],
        "valid_box_in_crop": [pl, pt, pl + valid_w, pt + valid_h],
        "oob_ratio": oob_ratio,
        **estimate_qwen_visual_tokens(cw, ch),
    }
    return crop, meta


def expand_box_keep_aspect(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    expand: float,
    min_w: float = 0.0,
    min_h: float = 0.0,
    y_shift_frac: float = 0.0,
) -> tuple[float, float, float, float]:
    """Expand bbox around center keeping its own aspect ratio (zero pixel stretch)."""
    bw = max(1.0, x1 - x0)
    bh = max(1.0, y1 - y0)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1) + y_shift_frac * bh
    nw = max(bw * expand, min_w)
    nh = max(bh * expand, min_h)
    return (cx - 0.5 * nw, cy - 0.5 * nh, cx + 0.5 * nw, cy + 0.5 * nh)


def expand_box_square(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    expand: float,
    min_side: float = 128.0,
) -> tuple[float, float, float, float]:
    """Expand bbox to a square in original pixel coords (zero aspect distortion)."""
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    side = max(max(x1 - x0, y1 - y0) * expand, min_side)
    return (cx - 0.5 * side, cy - 0.5 * side, cx + 0.5 * side, cy + 0.5 * side)


def box_iou(a: list[int] | tuple[float, ...], b: list[int] | tuple[float, ...]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return round(inter / max(1.0, ua), 4)


def min_pt_dist(a_pts: list[tuple[float, float]], b_pts: list[tuple[float, float]]) -> float | None:
    if not a_pts or not b_pts:
        return None
    best = float("inf")
    for ax, ay in a_pts:
        for bx, by in b_pts:
            d = math.hypot(ax - bx, ay - by)
            if d < best:
                best = d
    return best if math.isfinite(best) else None


def angle_deg(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float | None:
    """Angle ABC in degrees (180 = perfectly straight)."""
    v1x, v1y = a[0] - b[0], a[1] - b[1]
    v2x, v2y = c[0] - b[0], c[1] - b[1]
    n1, n2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
    if n1 < 1e-3 or n2 < 1e-3:
        return None
    cosv = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
    return math.degrees(math.acos(cosv))


def compute_finger_2d_hints(
    pts134: list[list[float]],
    sc134: list[float],
    valid134: list[bool],
    hand_start: int,
    quality_tier: str,
) -> dict[str, Any]:
    """2D geometric finger extension hints (advisory only; 3D foreshortening still needs visual verification)."""
    names = ("thumb", "index", "middle", "ring", "little")
    if quality_tier != "high" or not valid134[hand_start]:
        return {"available": False, "reason": f"quality={quality_tier}"}
    wrist = (pts134[hand_start][0], pts134[hand_start][1])
    out: dict[str, Any] = {"available": True, "fingers": {}}
    ext_count = 0
    for d, name in enumerate(names):
        idxs = [hand_start + 1 + d * 4 + j for j in range(4)]
        if not all(valid134[i] and sc134[i] >= 0.30 for i in idxs):
            out["fingers"][name] = {"state_2d_hint": "unknown", "valid_joints": sum(1 for i in idxs if valid134[i])}
            continue
        p0, p1, p2, p3 = [(pts134[i][0], pts134[i][1]) for i in idxs]
        d_mcp = math.hypot(p0[0] - wrist[0], p0[1] - wrist[1])
        d_pip = math.hypot(p1[0] - wrist[0], p1[1] - wrist[1])
        d_tip = math.hypot(p3[0] - wrist[0], p3[1] - wrist[1])
        a1 = angle_deg(p0, p1, p2)
        a2 = angle_deg(p1, p2, p3)
        ratio = d_tip / max(1.0, d_mcp)
        if name == "thumb":
            straight = (a1 is not None and a1 >= 140) and (a2 is not None and a2 >= 145) and ratio >= 1.55
            folded = ratio < 1.25 or (a1 is not None and a1 < 120)
        else:
            straight = (
                (a1 is not None and a1 >= 145)
                and (a2 is not None and a2 >= 145)
                and d_tip > d_pip * 1.15
                and ratio >= 1.45
            )
            folded = d_tip <= d_pip * 1.02 or ratio < 1.15 or (a1 is not None and a1 < 110)
        state = "extended_hint" if straight else ("folded_hint" if folded else "curved_or_foreshortened")
        if straight:
            ext_count += 1
        out["fingers"][name] = {
            "state_2d_hint": state,
            "tip_to_mcp_ratio": round(ratio, 2),
            "pip_angle_deg": round(a1, 1) if a1 is not None else None,
            "dip_angle_deg": round(a2, 1) if a2 is not None else None,
        }
    out["extended_count_2d_hint"] = ext_count
    return out


def classify_screen_position(cx: float, cy: float, W: int, H: int, face_cy: float | None, sh_y: float | None, hip_y: float | None) -> tuple[str, str]:
    xn = cx / max(1.0, float(W))
    if xn < 0.42:
        hpos = "left"
        screen_side = "image_left"
    elif xn > 0.58:
        hpos = "right"
        screen_side = "image_right"
    else:
        hpos = "center"
        screen_side = "image_center"

    if face_cy is not None and cy < face_cy:
        vpos = "upper"
    elif hip_y is not None and cy > hip_y:
        vpos = "lower"
    elif sh_y is not None and cy < sh_y:
        vpos = "upper"
    else:
        vpos = "middle"

    if hpos == "center" and vpos == "middle":
        pos = "center"
    else:
        pos = f"{vpos}_{hpos}"
    return screen_side, pos


def draw_overlay(
    im: Image.Image,
    pts134: list[list[float]],
    valid134: list[bool],
    f1_box: list[int],
    f2_box: list[int],
    hands_info: list[dict[str, Any]],
    h3_info: dict[str, Any] | None,
) -> Image.Image:
    vis = im.copy()
    draw = ImageDraw.Draw(vis)
    W, H = vis.size
    lw = max(2, min(W, H) // 360)

    # Body edges
    body_edges = [
        (0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7),
        (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13), (2, 5), (8, 11),
    ]
    for a, b in body_edges:
        if valid134[a] and valid134[b]:
            draw.line((tuple(pts134[a]), tuple(pts134[b])), fill=(255, 220, 60), width=max(2, lw))

    # Hand skeletons
    for wrist, col in ((92, (255, 90, 90)), (113, (90, 220, 255))):
        for d in range(5):
            first = wrist + 1 + d * 4
            if valid134[wrist] and valid134[first]:
                draw.line((tuple(pts134[wrist]), tuple(pts134[first])), fill=col, width=max(2, lw))
            for j in range(3):
                if valid134[first + j] and valid134[first + j + 1]:
                    draw.line((tuple(pts134[first + j]), tuple(pts134[first + j + 1])), fill=col, width=max(2, lw))

    # Face dots
    r = max(2, min(W, H) // 450)
    for idx in range(24, 92):
        if valid134[idx]:
            x, y = pts134[idx]
            draw.ellipse((x - r, y - r, x + r, y + r), fill=(220, 255, 220))

    def draw_box(box: list[int], color: tuple[int, int, int], label: str, width_mul: int = 1) -> None:
        x0, y0, x1, y1 = [int(v) for v in box]
        cx0, cy0 = max(0, x0), max(0, y0)
        cx1, cy1 = min(W - 1, x1), min(H - 1, y1)
        draw.rectangle((cx0, cy0, cx1, cy1), outline=color, width=max(2, lw * width_mul))
        ty = max(2, cy0 - 18) if cy0 > 20 else min(H - 20, cy0 + 4)
        draw.rectangle((cx0, ty, min(W - 1, cx0 + len(label) * 7 + 8), ty + 16), fill=color)
        draw.text((cx0 + 4, ty + 2), label, fill=(0, 0, 0))

    draw_box(f2_box, (60, 150, 255), "F2 1.8x")
    draw_box(f1_box, (0, 240, 240), "F1 1.3x")
    for h in hands_info:
        hid = h["hand_id"]
        tier = h["quality"]["tier"]
        col_h2 = (90, 235, 90) if tier == "high" else ((255, 200, 60) if tier == "medium_occluded" else (255, 70, 70))
        draw_box(h["h2"]["box_xyxy_clamped"], col_h2, f"H{hid} 2.2x ({tier[:3]})")
        draw_box(h["h1"]["box_xyxy_clamped"], (255, 145, 0), f"H{hid} 1.5x")
    if h3_info is not None:
        draw_box(h3_info["box_xyxy_clamped"], (245, 70, 245), f"H3 {h3_info['kind']}", width_mul=2)

    return vis


def process_sample(
    sp: dict[str, Any],
    sd_gt_entry: dict[str, Any],
    kp_json_path: Path,
    rois_dir: Path,
) -> dict[str, Any]:
    pid = sp["pair_id"]
    t_path = Path(sp["target_rgb"]["path"])
    actual_sha = sha256_file(t_path)
    if actual_sha != sp["target_rgb"]["sha256"]:
        raise ValueError(f"SHA256 mismatch on {pid}: expected {sp['target_rgb']['sha256']}, got {actual_sha}")

    im = Image.open(t_path).convert("RGB")
    W, H = im.size

    kp = json.loads(kp_json_path.read_text(encoding="utf-8"))
    assert kp["pose_backend"] == "sdpose" and kp["slot_order"] == "geometry", f"Bad kp backend: {kp_json_path}"
    assert (kp["width"], kp["height"]) == (W, H), f"Size mismatch {pid}"

    pts134: list[list[float | None]] = kp["points134"]
    sc134: list[float | None] = kp["scores134"]

    def is_valid_pt(i: int, thr: float = 0.30) -> bool:
        p = pts134[i]
        s = sc134[i]
        if p is None or s is None or len(p) < 2 or p[0] is None or p[1] is None:
            return False
        x, y, sf = float(p[0]), float(p[1]), float(s)
        return math.isfinite(x) and math.isfinite(y) and math.isfinite(sf) and 0.0 <= x < W and 0.0 <= y < H and sf >= thr

    # Explicit validity check: finite + in-canvas + score >= 0.30
    valid134 = [is_valid_pt(i, 0.30) for i in range(134)]

    # Cross-check against sdpose_gt_targets.json
    gt_xy = sd_gt_entry["target"]["xy_norm"]
    gt_ok = sd_gt_entry["target"]["ok"]
    diffs = [
        math.hypot(pts134[i][0] - gt_xy[i][0] * W, pts134[i][1] - gt_xy[i][1] * H)
        for i in range(134)
        if valid134[i] and gt_ok[i]
    ]
    max_kp_diff = round(max(diffs), 2) if diffs else None

    def get_pt(i: int) -> tuple[float, float] | None:
        return (pts134[i][0], pts134[i][1]) if valid134[i] else None

    def get_pts(a: int, b: int) -> list[tuple[float, float]]:
        return [(pts134[i][0], pts134[i][1]) for i in range(a, b) if valid134[i]]

    # Torso scale T
    neck = get_pt(1)
    r_sh, l_sh = get_pt(2), get_pt(5)
    r_hip, l_hip = get_pt(8), get_pt(11)
    sh_pts = [p for p in (r_sh, l_sh) if p]
    hip_pts = [p for p in (r_hip, l_hip) if p]
    mid_sh = (sum(p[0] for p in sh_pts) / len(sh_pts), sum(p[1] for p in sh_pts) / len(sh_pts)) if sh_pts else neck
    mid_hip = (sum(p[0] for p in hip_pts) / len(hip_pts), sum(p[1] for p in hip_pts) / len(hip_pts)) if hip_pts else None
    T = math.hypot(mid_sh[0] - mid_hip[0], mid_sh[1] - mid_hip[1]) if (mid_sh and mid_hip) else 0.0
    if T < 20.0 and r_sh and l_sh:
        T = max(T, 1.5 * math.hypot(r_sh[0] - l_sh[0], r_sh[1] - l_sh[1]))
    if T < 20.0:
        T = 0.22 * H

    # Save full preview JPG
    rois_dir.mkdir(parents=True, exist_ok=True)
    full_preview = rois_dir / f"{pid}_target_full.jpg"
    im.save(full_preview, quality=92)

    # --- 1. Face ROIs: F1 (1.3x tight face) & F2 (1.8x full head) ---
    tb = [float(v) for v in sp["target_bbox_xyxy"]]
    raw_face_w = round(tb[2] - tb[0], 1)
    raw_face_h = round(tb[3] - tb[1], 1)
    face_pts = get_pts(24, 92)

    # F1: strictly 1.3x around face detector bbox, keeping original aspect ratio
    f1_req = expand_box_keep_aspect(tb[0], tb[1], tb[2], tb[3], expand=1.3)
    f1_img, f1_meta = crop_with_pad(im, *f1_req)
    f1_path = rois_dir / f"{pid}_face_f1_13x.png"
    f1_img.save(f1_path)
    f1_meta["path"] = str(f1_path)
    f1_meta["sha256"] = sha256_file(f1_path)
    f1_meta["raw_face_wh"] = [raw_face_w, raw_face_h]

    # F2: 1.8x full head around union(face bbox, SDPose 68 face pts), slight upward shift for hair/crown
    fxs = [tb[0], tb[2]] + [p[0] for p in face_pts]
    fys = [tb[1], tb[3]] + [p[1] for p in face_pts]
    f2_req = expand_box_keep_aspect(min(fxs), min(fys), max(fxs), max(fys), expand=1.8, y_shift_frac=-0.04)
    f2_img, f2_meta = crop_with_pad(im, *f2_req)
    f2_path = rois_dir / f"{pid}_face_f2_18x.png"
    f2_img.save(f2_path)
    f2_meta["path"] = str(f2_path)
    f2_meta["sha256"] = sha256_file(f2_path)
    f2_meta["raw_face_wh"] = [raw_face_w, raw_face_h]

    # Head geometry (roll & 2D yaw hint)
    lm5 = sp.get("target_landmarks5") or []
    eye_l_img = None
    eye_r_img = None
    if len(lm5) == 5:
        p_e0, p_e1 = (float(lm5[0][0]), float(lm5[0][1])), (float(lm5[1][0]), float(lm5[1][1]))
        eye_l_img, eye_r_img = (p_e0, p_e1) if p_e0[0] <= p_e1[0] else (p_e1, p_e0)
    else:
        e14, e16 = get_pt(14), get_pt(16)
        if e14 and e16:
            eye_l_img, eye_r_img = (e14, e16) if e14[0] <= e16[0] else (e16, e14)

    head_roll_deg = None
    head_tilt_geom = "unknown"
    if eye_l_img and eye_r_img:
        dx = eye_r_img[0] - eye_l_img[0]
        dy = eye_r_img[1] - eye_l_img[1]
        if dx > 2.0:
            # Positive roll = right eye lower in image -> head tilted toward image_right
            head_roll_deg = round(math.degrees(math.atan2(dy, dx)), 1)
            if abs(head_roll_deg) < 5.0:
                head_tilt_geom = "level"
            elif head_roll_deg > 0:
                head_tilt_geom = "image_right"
            else:
                head_tilt_geom = "image_left"

    head_yaw_geom_hint = "unknown"
    if len(lm5) == 5 and eye_l_img and eye_r_img:
        nose_x = float(lm5[2][0])
        eye_mid_x = 0.5 * (eye_l_img[0] + eye_r_img[0])
        eye_dist = max(4.0, eye_r_img[0] - eye_l_img[0])
        yaw_ratio = (nose_x - eye_mid_x) / eye_dist
        if abs(yaw_ratio) < 0.18:
            head_yaw_geom_hint = "frontal"
        elif yaw_ratio < 0:
            head_yaw_geom_hint = "image_left"
        else:
            head_yaw_geom_hint = "image_right"

    face_top_y = min(fys)
    face_cy = 0.5 * (min(fys) + max(fys))
    sh_y = mid_sh[1] if mid_sh else None
    hip_y = mid_hip[1] if mid_hip else None
    torso_x_min = min(p[0] for p in sh_pts + hip_pts) if (sh_pts or hip_pts) else 0.3 * W
    torso_x_max = max(p[0] for p in sh_pts + hip_pts) if (sh_pts or hip_pts) else 0.7 * W

    # --- 2. Hand Quality Check & H1/H2 Crops ---
    raw_hands: list[dict[str, Any]] = []
    for anat_name, start_idx, body_wrist_idx in (("anat_left", 92, 7), ("anat_right", 113, 4)):
        idxs = list(range(start_idx, start_idx + 21))
        valid_idxs = [i for i in idxs if valid134[i]]
        valid_010 = sum(1 for i in idxs if is_valid_pt(i, 0.10))
        n_valid = len(valid_idxs)
        if n_valid < 4:
            continue

        pts = [(pts134[i][0], pts134[i][1]) for i in valid_idxs]
        scs = [sc134[i] for i in valid_idxs]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        span_w = round(max_x - min_x, 1)
        span_h = round(max_y - min_y, 1)
        span_max = round(max(span_w, span_h), 1)
        span_diag = round(math.hypot(span_w, span_h), 1)
        cx = sum(xs) / len(xs)
        cy = sum(ys) / len(ys)

        mean_conf = round(sum(scs) / len(scs), 3)
        sorted_scs = sorted(scs)
        median_conf = round(sorted_scs[len(sorted_scs) // 2], 3)
        min_conf = round(sorted_scs[0], 3)
        wrist_body_pt = get_pt(body_wrist_idx)
        wrist_body_conf = round(float(sc134[body_wrist_idx]), 3) if sc134[body_wrist_idx] is not None else 0.0
        hand_root_pt = get_pt(start_idx)
        hand_root_conf = round(float(sc134[start_idx]), 3) if sc134[start_idx] is not None else 0.0

        # Wrist-to-hand continuity
        if wrist_body_pt and hand_root_pt:
            wrist_gap_px = round(math.hypot(wrist_body_pt[0] - hand_root_pt[0], wrist_body_pt[1] - hand_root_pt[1]), 1)
        elif wrist_body_pt:
            wrist_gap_px = round(min(math.hypot(wrist_body_pt[0] - px, wrist_body_pt[1] - py) for px, py in pts), 1)
        else:
            wrist_gap_px = None
        wrist_gap_over_T = round(wrist_gap_px / T, 3) if wrist_gap_px is not None else None
        wrist_continuous = (wrist_gap_over_T is not None and wrist_gap_over_T <= 0.30)

        # Preliminary H1 (1.5x) & H2 (2.2x) boxes
        h1_req = expand_box_square(min_x, min_y, max_x, max_y, expand=1.5, min_side=128.0)
        h2_req = expand_box_square(min_x, min_y, max_x, max_y, expand=2.2, min_side=200.0)
        h1_img, h1_meta = crop_with_pad(im, *h1_req)
        h2_img, h2_meta = crop_with_pad(im, *h2_req)

        # Center offset (after clamping vs hand centroid)
        h1_cb = h1_meta["box_xyxy_clamped"]
        h1_ccx, h1_ccy = 0.5 * (h1_cb[0] + h1_cb[2]), 0.5 * (h1_cb[1] + h1_cb[3])
        h1_center_offset = round(math.hypot(h1_ccx - cx, h1_ccy - cy) / max(1.0, float(h1_meta["wh"][0])), 3)

        h2_cb = h2_meta["box_xyxy_clamped"]
        h2_ccx, h2_ccy = 0.5 * (h2_cb[0] + h2_cb[2]), 0.5 * (h2_cb[1] + h2_cb[3])
        h2_center_offset = round(math.hypot(h2_ccx - cx, h2_ccy - cy) / max(1.0, float(h2_meta["wh"][0])), 3)

        d_face = min_pt_dist(pts, face_pts)
        d_face_over_T = round(d_face / T, 3) if d_face is not None else None
        overlap_face_iou = box_iou(h2_meta["box_xyxy_clamped"], f2_meta["box_xyxy_clamped"])

        # Quality tier logic (calibrated to catch pair_845 false crop while preserving occluded hands)
        flags: list[str] = []
        if n_valid < 15:
            flags.append(f"low_kpts({n_valid}<15)")
        if span_max < 30.0:
            flags.append(f"tiny_span({span_max}px<30)")
        if mean_conf < 0.45:
            flags.append(f"low_mean_conf({mean_conf}<0.45)")
        if not wrist_continuous:
            flags.append(f"wrist_discontinuous({wrist_gap_over_T})")
        if h1_meta["oob_ratio"] >= 0.35:
            flags.append(f"high_oob({h1_meta['oob_ratio']})")
        if h1_center_offset >= 0.25:
            flags.append(f"center_drift({h1_center_offset})")

        if n_valid >= 15 and span_max >= 30.0 and mean_conf >= 0.45 and wrist_continuous and h1_meta["oob_ratio"] < 0.35:
            tier = "high"
        elif (
            (n_valid < 15 and span_max < 30.0)
            or (not wrist_continuous and n_valid < 15)
            or (mean_conf < 0.35 and span_max < 60.0)
            or (n_valid < 8 and mean_conf < 0.50 and span_max < 40.0)
        ):
            tier = "low_suspected_false"
        else:
            tier = "medium_occluded"

        screen_side, screen_pos = classify_screen_position(cx, cy, W, H, face_cy, sh_y, hip_y)
        above_head = bool(cy < face_top_y or (wrist_body_pt and wrist_body_pt[1] < face_cy))
        near_face = bool(d_face_over_T is not None and d_face_over_T <= 0.38)
        far_from_face = bool(d_face_over_T is not None and d_face_over_T > 0.65)
        near_chest = bool(
            sh_y is not None
            and hip_y is not None
            and sh_y - 0.1 * T <= cy <= hip_y
            and (torso_x_min - 0.25 * T) <= cx <= (torso_x_max + 0.25 * T)
        )
        near_hip_or_lap = bool(hip_y is not None and cy >= hip_y - 0.15 * T)

        finger_hints = compute_finger_2d_hints(pts134, sc134, valid134, start_idx, tier)

        raw_hands.append({
            "anat": anat_name,
            "start_idx": start_idx,
            "pts": pts,
            "cx": round(cx, 1),
            "cy": round(cy, 1),
            "h1_img": h1_img,
            "h1_meta": h1_meta,
            "h2_img": h2_img,
            "h2_meta": h2_meta,
            "quality": {
                "tier": tier,
                "suspected_false_crop": tier == "low_suspected_false",
                "valid_kpts_030": n_valid,
                "valid_kpts_010": valid_010,
                "mean_conf": mean_conf,
                "median_conf": median_conf,
                "min_valid_conf": min_conf,
                "wrist_body_conf": wrist_body_conf,
                "hand_root_conf": hand_root_conf,
                "raw_span_wh": [span_w, span_h],
                "raw_span_max": span_max,
                "raw_span_diag": span_diag,
                "wrist_gap_px": wrist_gap_px,
                "wrist_gap_over_T": wrist_gap_over_T,
                "wrist_continuous": wrist_continuous,
                "oob_ratio_h1": h1_meta["oob_ratio"],
                "oob_ratio_h2": h2_meta["oob_ratio"],
                "overlap_face_iou_h2": overlap_face_iou,
                "center_offset_h1": h1_center_offset,
                "center_offset_h2": h2_center_offset,
                "flags": flags,
            },
            "geom": {
                "screen_side": screen_side,
                "screen_position": screen_pos,
                "x_norm": round(cx / W, 3),
                "y_norm": round(cy / H, 3),
                "above_head": above_head,
                "near_face": near_face,
                "far_from_face": far_from_face,
                "d_face_over_T": d_face_over_T,
                "near_chest": near_chest,
                "near_hip_or_lap": near_hip_or_lap,
                "visible_keypoints": n_valid,
                "finger_2d_hints": finger_hints,
            },
        })

    # Sort strictly in screen-left to screen-right order
    raw_hands.sort(key=lambda h: h["cx"])

    # Inter-hand metrics
    hands_min_dist_over_T = None
    hands_h2_iou = 0.0
    if len(raw_hands) == 2:
        dh = min_pt_dist(raw_hands[0]["pts"], raw_hands[1]["pts"])
        hands_min_dist_over_T = round(dh / T, 3) if dh is not None else None
        hands_h2_iou = box_iou(raw_hands[0]["h2_meta"]["box_xyxy_clamped"], raw_hands[1]["h2_meta"]["box_xyxy_clamped"])

    hands_out: list[dict[str, Any]] = []
    for idx, rh in enumerate(raw_hands):
        hid = idx + 1
        h1_p = rois_dir / f"{pid}_hand{hid}_h1_15x.png"
        h2_p = rois_dir / f"{pid}_hand{hid}_h2_22x.png"
        rh["h1_img"].save(h1_p)
        rh["h2_img"].save(h2_p)
        h1_m = dict(rh["h1_meta"], path=str(h1_p), sha256=sha256_file(h1_p))
        h2_m = dict(rh["h2_meta"], path=str(h2_p), sha256=sha256_file(h2_p))
        q = dict(rh["quality"], overlap_other_hand_iou_h2=hands_h2_iou if len(raw_hands) == 2 else 0.0)
        g = dict(rh["geom"], hand_id=hid)
        hands_out.append({
            "hand_id": hid,
            "anat_internal_only": rh["anat"],
            "quality": q,
            "geom": g,
            "h1": h1_m,
            "h2": h2_m,
        })

    # --- 3. H3 Interaction ROI (dynamic: only when reliable hands interact with each other or face) ---
    reliable_hands = [rh for rh in raw_hands if not rh["quality"]["suspected_false_crop"]]
    near_face_hands = [rh for rh in reliable_hands if rh["geom"]["near_face"]]
    hands_close = bool(
        len(reliable_hands) == 2
        and (
            (hands_min_dist_over_T is not None and hands_min_dist_over_T <= 0.45)
            or hands_h2_iou >= 0.15
        )
    )
    hands_far = bool(hands_min_dist_over_T is not None and hands_min_dist_over_T > 0.70)

    h3_out = None
    h3_kind = None
    h3_pts: list[tuple[float, float]] = []
    if len(near_face_hands) == 2 or (hands_close and len(near_face_hands) >= 1):
        h3_kind = "both_hands_face"
        h3_pts = face_pts + [(tb[0], tb[1]), (tb[2], tb[3])] + reliable_hands[0]["pts"] + reliable_hands[1]["pts"]
        h3_expand = 1.35
    elif hands_close and len(reliable_hands) == 2:
        h3_kind = "both_hands"
        h3_pts = reliable_hands[0]["pts"] + reliable_hands[1]["pts"]
        h3_expand = 1.65
    elif len(near_face_hands) == 1:
        h3_kind = "hand_face"
        h3_pts = face_pts + [(tb[0], tb[1]), (tb[2], tb[3])] + near_face_hands[0]["pts"]
        h3_expand = 1.35

    if h3_kind is not None and h3_pts:
        h3xs = [p[0] for p in h3_pts]
        h3ys = [p[1] for p in h3_pts]
        h3_req = expand_box_keep_aspect(min(h3xs), min(h3ys), max(h3xs), max(h3ys), expand=h3_expand, min_w=240.0, min_h=240.0)
        h3_img, h3_meta = crop_with_pad(im, *h3_req)
        h3_path = rois_dir / f"{pid}_h3_{h3_kind}.png"
        h3_img.save(h3_path)
        h3_out = dict(
            h3_meta,
            kind=h3_kind,
            path=str(h3_path),
            sha256=sha256_file(h3_path),
            involved_hand_ids=[
                idx + 1
                for idx, rh in enumerate(raw_hands)
                if (
                    (h3_kind in ("both_hands", "both_hands_face") and not rh["quality"]["suspected_false_crop"])
                    or (h3_kind == "hand_face" and rh in near_face_hands)
                )
            ],
        )

    # --- 4. On-demand routing plan (for Q4) ---
    reliable_ids = [h["hand_id"] for h in hands_out if not h["quality"]["suspected_false_crop"]]
    skipped_ids = [h["hand_id"] for h in hands_out if h["quality"]["suspected_false_crop"]]
    if len(reliable_ids) == 0:
        route_scenario = "face_only"
        planned_hand_calls = []
    elif h3_out is not None and h3_kind in ("both_hands", "both_hands_face"):
        route_scenario = f"face_plus_{h3_kind}_interaction"
        planned_hand_calls = [{"call_type": "h3_interaction", "kind": h3_kind, "hand_ids": h3_out["involved_hand_ids"], "roi_path": h3_out["path"]}]
    elif h3_out is not None and h3_kind == "hand_face":
        other_ids = [hid for hid in reliable_ids if hid not in h3_out["involved_hand_ids"]]
        route_scenario = "face_plus_hand_face_plus_single" if other_ids else "face_plus_hand_face"
        planned_hand_calls = [{"call_type": "h3_interaction", "kind": h3_kind, "hand_ids": h3_out["involved_hand_ids"], "roi_path": h3_out["path"]}]
        for oid in other_ids:
            ho = next(h for h in hands_out if h["hand_id"] == oid)
            planned_hand_calls.append({"call_type": "single_hand", "hand_ids": [oid], "roi_path": ho["h2"]["path"]})
    elif len(reliable_ids) == 1:
        route_scenario = "face_plus_one_hand"
        ho = next(h for h in hands_out if h["hand_id"] == reliable_ids[0])
        planned_hand_calls = [{"call_type": "single_hand", "hand_ids": [reliable_ids[0]], "roi_path": ho["h2"]["path"]}]
    else:
        route_scenario = "face_plus_two_independent_hands"
        planned_hand_calls = [
            {"call_type": "single_hand", "hand_ids": [h["hand_id"]], "roi_path": h["h2"]["path"]}
            for h in hands_out
            if h["hand_id"] in reliable_ids
        ]

    # Render overlay
    overlay_im = draw_overlay(im, pts134, valid134, f1_meta["box_xyxy_clamped"], f2_meta["box_xyxy_clamped"], hands_out, h3_out)
    overlay_path = rois_dir / f"{pid}_overlay.jpg"
    overlay_im.save(overlay_path, quality=90)

    min_hand_face_T = min((h["geom"]["d_face_over_T"] for h in hands_out if not h["quality"]["suspected_false_crop"] and h["geom"]["d_face_over_T"] is not None), default=None)

    return {
        "pair_id": pid,
        "short_id": pid.split("_")[1],
        "note_id": sp["note_id"],
        "tags": sp.get("tags", []),
        "target_path": str(t_path),
        "target_sha256": actual_sha,
        "target_hw": [H, W],
        "target_full_preview": str(full_preview),
        "overlay_path": str(overlay_path),
        "sdpose_kp_path": str(kp_json_path),
        "sdpose_cross_check_max_diff_px": max_kp_diff,
        "face_f1": f1_meta,
        "face_f2": f2_meta,
        "hands": hands_out,
        "h3_interaction": h3_out,
        "global_geom": {
            "raw_persons_detected": kp.get("raw_persons_detected"),
            "fg_persons_detected": kp.get("fg_persons_detected"),
            "bystander_risk": bool((kp.get("raw_persons_detected") or 1) > 1 or (kp.get("fg_persons_detected") or 1) > 1),
            "torso_T_px": round(T, 1),
            "face_pts_visible": len(face_pts),
            "head_roll_deg": head_roll_deg,
            "head_tilt_geom": head_tilt_geom,
            "head_yaw_geom_hint": head_yaw_geom_hint,
            "n_detected_hands": len(hands_out),
            "n_reliable_hands": len(reliable_ids),
            "skipped_false_hand_ids": skipped_ids,
            "min_hand_to_face_over_T": min_hand_face_T,
            "hands_min_dist_over_T": hands_min_dist_over_T,
            "hands_h2_iou": hands_h2_iou,
            "hands_close": hands_close,
            "hands_far": hands_far,
        },
        "routing_plan_q4": {
            "scenario": route_scenario,
            "n_face_calls": 1,
            "n_hand_calls": len(planned_hand_calls),
            "total_calls": 1 + len(planned_hand_calls),
            "hand_calls": planned_hand_calls,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-root", type=Path, default=DEFAULT_SERVER_EXP_ROOT)
    args = ap.parse_args()

    exp_root: Path = args.exp_root
    for sub in ("data", "output/rois", "output/results", "output/eval", "report", "logs", "prompts"):
        (exp_root / sub).mkdir(parents=True, exist_ok=True)

    samples_src = UPSTREAM_EXP_ROOT / "data/samples.json"
    up_samples = json.loads(samples_src.read_text(encoding="utf-8"))
    up_lock = json.loads((UPSTREAM_EXP_ROOT / "data/model_lock.json").read_text(encoding="utf-8"))
    sd_gt = json.loads((UPSTREAM_REUSE_ROOT / "output/metrics/sdpose_gt_targets.json").read_text(encoding="utf-8"))
    specs = up_samples["val_16"]

    # Build fresh model lock for this experiment
    glimmer_gguf = GLIMMER_DIR / "Muse-Glimmer-1.5-30B-Q8_0.gguf"
    glimmer_mmproj = GLIMMER_DIR / "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
    model_lock = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment": "单人Q4_K_M局部动作提示词重写与几何辅助识别-20261222",
        "scope": "Stage 0 + Stage 1 (Prompt rewrite & local visual understanding only; NO Qwen generation, NO training, NO V3)",
        "q4km_lock": up_lock["q4km_lock"],
        "glimmer_lock": {
            "model_alias": "glimmer",
            "port": 18302,
            "gguf_path": str(glimmer_gguf),
            "gguf_sha256": "96a42f913739867535d7d8ee2037ac74f7d2d8d858f08da9afb511af79459af5",
            "mmproj_path": str(glimmer_mmproj),
            "mmproj_sha256": "c4710bf65bd1434e801932207a8912944b0b00153c748949fd76b266f7e5eb48",
            "server_flags_observed": "--host 127.0.0.1 --port 18302 --alias glimmer -ngl 999 --parallel 1 -c 98304 --image-max-tokens 4096 --reasoning-effort low --jinja -t 8",
        },
        "sdpose_lock": sd_gt["lock"],
        "upstream_reuse_sources": {
            "F0_H0_pe_jsonl": str(UPSTREAM_EXP_ROOT / "report/pe.jsonl"),
            "G0_glimmer_jsonl": str(UPSTREAM_EXP_ROOT / "report/glimmer.jsonl"),
            "Q0_R1_dir": str(UPSTREAM_EXP_ROOT / "prompts/R1_整图重写"),
            "Q1_R2_dir": str(UPSTREAM_EXP_ROOT / "prompts/R2_局部增强重写"),
        },
    }
    atomic_write(exp_root / "data/model_lock.json", json.dumps(model_lock, ensure_ascii=False, indent=2) + "\n")
    atomic_write(exp_root / "data/samples.json", json.dumps(up_samples, ensure_ascii=False, indent=2) + "\n")

    records: list[dict[str, Any]] = []
    for sp in specs:
        pid = sp["pair_id"]
        t_path = Path(sp["target_rgb"]["path"])
        kp_path = SDPOSE_KP_ROOT / sp["note_id"] / f"{t_path.stem}_keypoints.json"
        rec = process_sample(sp, sd_gt["targets"][pid], kp_path, exp_root / "output/rois")
        records.append(rec)
        gg = rec["global_geom"]
        rp = rec["routing_plan_q4"]
        hand_summary = ", ".join(
            f"H{h['hand_id']}:{h['quality']['tier']}(k={h['quality']['valid_kpts_030']},span={h['quality']['raw_span_max']}px,conf={h['quality']['mean_conf']})"
            for h in rec["hands"]
        )
        print(
            f"[{rec['short_id']}] raw_p={gg['raw_persons_detected']} roll={gg['head_roll_deg']} "
            f"F1={rec['face_f1']['wh']} F2={rec['face_f2']['wh']} | {hand_summary} | "
            f"H3={rec['h3_interaction']['kind'] if rec['h3_interaction'] else 'none'} | Q4_calls={rp['total_calls']} ({rp['scenario']})",
            flush=True,
        )

    out = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_samples": len(records),
        "samples": records,
    }
    atomic_write(exp_root / "data/stage0_rois_geom.json", json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(f"\nSTAGE0_DONE total={len(records)} avg_q4_calls={sum(r['routing_plan_q4']['total_calls'] for r in records)/len(records):.2f}", flush=True)


if __name__ == "__main__":
    main()
