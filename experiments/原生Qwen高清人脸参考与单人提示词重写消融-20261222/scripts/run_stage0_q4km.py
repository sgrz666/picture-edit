#!/usr/bin/env python3
"""Stage 0: Q4_K_M single-person hand & facial-expression prompt rewrite (R1 vs R2) on val_16.

Strictly follows docs/V7_AND_PROMPT_GEN_SPEC.md (v2.2):
- Official llama-server (b11617-cuda12.8) + Qwen-Image-2.1-PE-MTP-Q4_K_M + mmproj bf16
- Flags: --mmproj-offload -ngl 99 -c 16384 --parallel 1 -fa on --image-min-tokens 1024
         --no-context-shift --spec-type draft-mtp --spec-draft-n-max 2
         --reasoning off --reasoning-format deepseek --no-webui
- Request: enable_thinking=False, stop=["\\n"], max_tokens=340, repeat_penalty=1.05,
           adaptive retry temperatures [0.2, 0.35, 0.5, 0.65, 0.8]
- Gates: v2.1 6-item text gates (80-150 target words, accepted 70-165; zero gender/age;
         zero think leak; zero CJK; single paragraph; balanced quotes; no 8-gram rep)
         + single-person SDPose 134-slot geometric consistency check (hand-face contact
         lower-bound & hand visibility) + appearance/clothing leakage audit.
- R1: Target B full original RGB only.
- R2: Target B full + Face ROI (1.8x context) + Visible Hand ROI(s) (SDPose conf>=0.30,
      >=5 visible pts, 2.2x context, smart-merged when hands overlap/touch).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

SERVER_EXP_ROOT = Path("/data/shangguanrz/pic-edit-experiments/one/原生Qwen高清人脸参考与单人提示词重写消融-20261222")
UPSTREAM_REUSE_ROOT = Path("/data/shangguanrz/pic-edit-experiments/one/原生Qwen原图分辨率人脸参考与局部重绘消融-20261222")
LLAMA_RUNTIME = Path("/data/shangguanrz/tools/llama-cpp/b11617-cuda12.8")
Q4_MODEL_DIR = Path("/data/shangguanrz/pic-edit-models/Qwen-Image-2.1-PE-MTP-Q4_K_M")
Q4_GGUF = Q4_MODEL_DIR / "qwen3.5_9b_qwen_image_2.1_pe_i2i.mtp.Q4_K_M.gguf"
Q4_MMPROJ = Q4_MODEL_DIR / "qwen3.5_9b_qwen_image_2.1_pe_i2i.mmproj.bf16.gguf"

MODEL_TAG = "qwen3.5_9b_qwen_image_2.1_pe_i2i.mtp.Q4_K_M"
INFERENCE_MODE = "q4km_single_gpu_mmproj_1024_nothink_stop_p1_c16384_v22"
RETRY_TEMPS = [0.2, 0.35, 0.5, 0.65, 0.8, 0.3, 0.6]

PILOT8_PLUS_1238 = [
    "pair_293_6846b316",
    "pair_1122_6aa38162",
    "pair_845_6857cfaa",
    "pair_847_690c877b",
    "pair_342_69e3542a",
    "pair_079_6aaf5958",
    "pair_228_6a61e37b",
    "pair_518_6acccb62",
    "pair_1238_6ad4db27",
]

# --- Text Gates (ported verbatim from scripts/data/xhs_full_v2.py, tuned for single-person face+hand) ---
GENDER_RE = re.compile(
    r"\b(he|she|his|her|him|himself|herself|man|woman|men|women|male|female|"
    r"older|younger|young|elderly|gentleman|lady|boy|girl|guy|guys|masculine|feminine|"
    r"husband|wife|boyfriend|girlfriend)\b",
    re.I,
)

THINK_LEAK_RE = re.compile(
    r"("
    r"\bwait\b|\blet\s+me\b|\bre-?examine\b|\bre-?check\b|\bre-?derive\b|"
    r"\blook(?:ing)?\s+(?:again|closely|carefully)\b|\bactually,|"
    r"\bword\s+counts?\b|\(\s*\d+(?:\s*[-–]\s*\d+)?\s*words?\s*\)|"
    r"\bfinal\s+paragraph\b|</?think>|\bdraft\s+versions?\b|"
    r"\bi\s+(?:will|should|need\s+to)\b|\bmust\s+be\s+english\s+only\b|"
    r"\bthe\s+output\s+must\s+contain\s+only\b|\bthe\s+entire\s+response\s+is\b|"
    r"\bkeep\s+it\s+concise\b|\bno\s+forbidden\s+words\b|\bno\s+gendered\s+pronouns\b|"
    r"\bimage\s+[1234]\b|\bclose-?up\s+crop\b|\bfull\s+original\s+photo\b|"
    r"\?\s*$|\?\s+[A-Z]"
    r")",
    re.I,
)

NON_EN_SCRIPT_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uac00-\ud7af\u3040-\u30ff]")

APPEARANCE_LEAK_RE = re.compile(
    r"\b(jacket|coat|sweater|shirt|dress|skirt|jeans|pants|trousers|sneakers|shoes|scarf|"
    r"necklace|earring|earrings|glasses|sunglasses|hat|cap|beret|beanie|hoodie|blazer|"
    r"background|trees?|leaves|forest|lake|fence|grass|sky|sunlight|outdoor|indoor|street|"
    r"blonde|brunette|black\s+hair|brown\s+hair|red\s+hair|long\s+hair|short\s+hair|bangs|ponytail|"
    r"round\s+face|oval\s+face|sharp\s+nose|big\s+eyes|small\s+nose|pale\s+skin|fair\s+skin)\b",
    re.I,
)

ACTION_WORD_RE = re.compile(
    r"\b(hand|hands|finger|fingers|palm|palms|wrist|wrists|thumb|thumbs|"
    r"eye|eyes|eyelid|eyelids|eyebrow|eyebrows|gaze|wink|squint|smile|smiling|"
    r"mouth|lips|teeth|head|chin|cheek|cheeks|expression)\b",
    re.I,
)

BOILERPLATE_SENT_RULES: list[tuple[re.Pattern[str], bool]] = [
    (re.compile(r"^Do\s+not\s+(?:describe|mention|include)\b.*$", re.I), True),
    (re.compile(r"^(?:Keep|Leave)\s+(?:all|every)\s+(?:other|remaining)\b.*\b(?:unchanged|identical|intact)\b\.?$", re.I), True),
    (re.compile(r"^Keep\s+(?:the\s+)?exact\s+(?:crop|cropping|framing|camera|composition|lighting|background)\b.*$", re.I), True),
    (re.compile(r"^Preserve\s+(?:all|every)\s+(?:other|remaining)\b.*$", re.I), True),
    (re.compile(r"^Do\s+not\s+(?:alter|change|modify|edit)\s+(?:any\s+)?(?:other|clothing|garments?|background|scene|identity)\b.*$", re.I), True),
    (re.compile(r"^All\s+(?:other|remaining)\s+(?:body\s+(?:parts?|regions?)|elements?|details?|features?)\b.*\b(?:remain\s+unchanged|unchanged|identical)\b\.?$", re.I), True),
    (re.compile(r"^\(\s*\d+(?:\s*[-–]\s*\d+)?\s*words?\s*\)\.?$", re.I), True),
]

TRAILING_CLAUSE_RES = [
    re.compile(r"[,;—–-]\s*(?:and\s+|while\s+)?(?:leave|leaving|keep|keeping|preserve|preserving)\s+(?:all|every)\s+(?:other|remaining)\s+[^.]*?\b(?:unchanged|identical|intact)\.?$", re.I),
    re.compile(r"\s*\(\s*\d+(?:\s*[-–]\s*\d+)?\s*words?\s*\)\s*$", re.I),
]

OPENING_PREFIX_RE = re.compile(r"^(?:Focus\s+on\s+[^:]+:\s*|Description\s*:\s*|Action\s*:\s*)", re.I)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def http_json(url: str, payload: dict | None = None, timeout: int = 180, max_net_retries: int = 3) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    last_err: Exception | None = None
    for i in range(max_net_retries):
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
            last_err = e
            if i + 1 < max_net_retries:
                time.sleep(2.0 * (i + 1))
    assert last_err is not None
    raise last_err


def image_part(path: Path) -> dict:
    ext = path.suffix.lower().lstrip(".") or "png"
    mime = "jpeg" if ext in ("jpg", "jpeg") else ext
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{b64}"}}


def extract_plain(content: str) -> str:
    s = (content or "").strip()
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            for k in ("output", "rewritten_prompt", "description", "action_description"):
                if isinstance(obj.get(k), str):
                    s = obj[k].strip()
                    break
        except (ValueError, TypeError):
            pass
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        s = s[1:-1].strip()
    s = OPENING_PREFIX_RE.sub("", s)
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    s = re.sub(r"[ \t]+", " ", s).strip()
    return s


def strip_boilerplate(text: str) -> tuple[str, bool]:
    if not text:
        return text, False
    original = text
    work = re.sub(r"\s*\(\s*\d+(?:\s*[-–]\s*\d+)?\s*words?\s*\)\s*$", "", text.strip())
    sents = re.split(r"(?<=[.!?])\s+", work.strip())
    kept: list[str] = []
    stripped = work != original
    for s in sents:
        st = s.strip()
        if not st:
            continue
        is_bp = False
        for pat, bypass in BOILERPLATE_SENT_RULES:
            if pat.match(st) and (bypass or not ACTION_WORD_RE.search(st)):
                is_bp = True
                break
        if is_bp:
            stripped = True
            continue
        cleaned = st
        for cpat in TRAILING_CLAUSE_RES:
            nc = cpat.sub(".", cleaned)
            if nc != cleaned:
                cleaned = re.sub(r"\.\.+", ".", nc).strip()
                stripped = True
        if cleaned and cleaned != ".":
            kept.append(cleaned)
    out = " ".join(kept).strip()
    out = re.sub(r"\s+([.,;!?])", r"\1", out)
    out = re.sub(r"\.\.+", ".", out)
    return out, (stripped or out != original)


def has_ngram_repetition(text: str, n: int = 8, max_count: int = 3) -> bool:
    words = text.lower().split()
    if len(words) < n * max_count:
        return False
    counts: dict[tuple[str, ...], int] = {}
    for i in range(len(words) - n + 1):
        ng = tuple(words[i : i + n])
        c = counts.get(ng, 0) + 1
        if c >= max_count:
            return True
        counts[ng] = c
    return False


def validate_description(
    cleaned: str,
    finish_reason: str = "stop",
    min_words: int = 70,
    max_words: int = 165,
) -> tuple[list[str], list[str], list[str]]:
    wc = len(cleaned.split())
    gh = GENDER_RE.findall(cleaned)
    app_leaks = sorted(set(m.lower() for m in APPEARANCE_LEAK_RE.findall(cleaned)))
    reasons: list[str] = []
    if not (min_words <= wc <= max_words):
        reasons.append(f"words={wc}")
    if "\n" in cleaned:
        reasons.append("multiline")
    if gh:
        reasons.append(f"gender={len(gh)}")
    if THINK_LEAK_RE.search(cleaned):
        reasons.append("think_leak")
    if NON_EN_SCRIPT_RE.search(cleaned):
        reasons.append("non_en_script")
    if not cleaned.endswith((".", "!", "?")):
        reasons.append("no_terminal_punct")
    if cleaned.count('"') % 2 == 1:
        reasons.append("unbalanced_quotes")
    if finish_reason == "length" and not cleaned.endswith((".", "!", "?")):
        reasons.append("truncated")
    if has_ngram_repetition(cleaned):
        reasons.append("repetition")
    return reasons, gh, app_leaks


# --- Single-person SDPose 134-slot ROI & Geometry Auditor ---
def _clamp_square_box(
    x0: float, y0: float, x1: float, y1: float, W: int, H: int, expand: float, min_side: int
) -> list[int]:
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    side = max(max(x1 - x0, y1 - y0) * expand, float(min_side))
    side = min(side, float(min(W, H)))
    half = 0.5 * side
    nx0 = int(round(max(0.0, min(W - side, cx - half))))
    ny0 = int(round(max(0.0, min(H - side, cy - half))))
    nx1 = int(round(min(float(W), nx0 + side)))
    ny1 = int(round(min(float(H), ny0 + side)))
    return [nx0, ny0, nx1, ny1]


def _box_iou(a: list[int], b: list[int]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1.0, float(ua))


def _min_pt_dist(a_pts: list[tuple[float, float]], b_pts: list[tuple[float, float]]) -> float | None:
    if not a_pts or not b_pts:
        return None
    best = float("inf")
    for ax, ay in a_pts:
        for bx, by in b_pts:
            d = math.hypot(ax - bx, ay - by)
            if d < best:
                best = d
    return best if math.isfinite(best) else None


def extract_target_rois_and_geom(
    sp: dict, sd_entry: dict, rois_dir: Path
) -> dict[str, Any]:
    """Crop Target B Face ROI and visible Hand ROI(s) strictly from official SDPose 134-slot keypoints."""
    pid = sp["pair_id"]
    t_path = Path(sp["target_rgb"]["path"])
    im = Image.open(t_path).convert("RGB")
    W, H = im.size
    sd_H, sd_W = sd_entry["gt_hw"]
    assert (W, H) == (sd_W, sd_H), f"Size mismatch {pid}: img={(W,H)} sd={(sd_W,sd_H)}"

    tgt = sd_entry["target"]
    xy = tgt["xy_norm"]
    ok = tgt["ok"]

    def get_pts(a: int, b: int) -> list[tuple[float, float]]:
        return [(xy[i][0] * W, xy[i][1] * H) for i in range(a, b) if ok[i]]

    def get_pt(i: int) -> tuple[float, float] | None:
        return (xy[i][0] * W, xy[i][1] * H) if ok[i] else None

    face_pts = get_pts(24, 92)
    lhand_pts = get_pts(92, 113)  # anatomical left hand
    rhand_pts = get_pts(113, 134)  # anatomical right hand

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

    # Save full Target B JPEG preview (for HTML viewing only; Q4_K_M reads original Target B path)
    rois_dir.mkdir(parents=True, exist_ok=True)
    full_thumb = rois_dir / f"{pid}_target_full.jpg"
    if not full_thumb.is_file():
        im.save(full_thumb, quality=92)

    # 1. Face ROI: union of SDPose 68 face pts + target_bbox_xyxy, 1.8x square context
    tb = sp["target_bbox_xyxy"]
    fxs = [tb[0], tb[2]] + [p[0] for p in face_pts]
    fys = [tb[1], tb[3]] + [p[1] for p in face_pts]
    face_box = _clamp_square_box(min(fxs), min(fys), max(fxs), max(fys), W, H, expand=1.8, min_side=224)
    face_roi_path = rois_dir / f"{pid}_face_roi.png"
    im.crop(tuple(face_box)).save(face_roi_path)

    # 2. Visible Hand ROI(s): strictly >= 5 visible SDPose keypoints (conf>=0.30)
    raw_hands: list[dict[str, Any]] = []
    for anat_name, pts in (("anat_left", lhand_pts), ("anat_right", rhand_pts)):
        if len(pts) >= 5:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            box = _clamp_square_box(min(xs), min(ys), max(xs), max(ys), W, H, expand=2.2, min_side=200)
            cx = sum(xs) / len(xs)
            cy = sum(ys) / len(ys)
            d_face = _min_pt_dist(pts, face_pts)
            raw_hands.append({
                "anat": anat_name,
                "n_pts": len(pts),
                "pts": pts,
                "cx": cx,
                "cy": cy,
                "box": box,
                "d_face_over_T": round(d_face / T, 3) if d_face is not None else None,
            })

    # Order screen-left to screen-right
    raw_hands.sort(key=lambda h: h["cx"])

    hand_rois: list[dict[str, Any]] = []
    if len(raw_hands) == 2:
        b0, b1 = raw_hands[0]["box"], raw_hands[1]["box"]
        iou = _box_iou(b0, b1)
        cdist = math.hypot(raw_hands[0]["cx"] - raw_hands[1]["cx"], raw_hands[0]["cy"] - raw_hands[1]["cy"])
        avg_side = 0.5 * ((b0[2] - b0[0]) + (b1[2] - b1[0]))
        if iou >= 0.25 or cdist < 1.05 * avg_side:
            # Hands are touching/overlapping/close -> merge into ONE coherent two-hand ROI
            all_pts = raw_hands[0]["pts"] + raw_hands[1]["pts"]
            xs = [p[0] for p in all_pts]
            ys = [p[1] for p in all_pts]
            mbox = _clamp_square_box(min(xs), min(ys), max(xs), max(ys), W, H, expand=1.9, min_side=240)
            hp = rois_dir / f"{pid}_hands_merged_roi.png"
            im.crop(tuple(mbox)).save(hp)
            hand_rois.append({
                "role": "both_hands_combined",
                "label": "双手合并近景 (邻近/接触)",
                "path": str(hp),
                "box_xyxy": mbox,
                "wh": [mbox[2] - mbox[0], mbox[3] - mbox[1]],
                "n_pts": [raw_hands[0]["n_pts"], raw_hands[1]["n_pts"]],
            })
        else:
            for idx, (rh, role, lbl) in enumerate(
                zip(
                    raw_hands,
                    ("screen_left_hand", "screen_right_hand"),
                    ("画面左侧手近景", "画面右侧手近景"),
                )
            ):
                hp = rois_dir / f"{pid}_hand_{idx+1}_{role}.png"
                im.crop(tuple(rh["box"])).save(hp)
                hand_rois.append({
                    "role": role,
                    "label": lbl,
                    "path": str(hp),
                    "box_xyxy": rh["box"],
                    "wh": [rh["box"][2] - rh["box"][0], rh["box"][3] - rh["box"][1]],
                    "n_pts": rh["n_pts"],
                })
    elif len(raw_hands) == 1:
        rh = raw_hands[0]
        side = "screen_left_hand" if rh["cx"] < 0.5 * W else "screen_right_hand"
        hp = rois_dir / f"{pid}_hand_1_{side}.png"
        im.crop(tuple(rh["box"])).save(hp)
        hand_rois.append({
            "role": side,
            "label": f"单可见手近景 ({'画面左侧' if 'left' in side else '画面右侧'})",
            "path": str(hp),
            "box_xyxy": rh["box"],
            "wh": [rh["box"][2] - rh["box"][0], rh["box"][3] - rh["box"][1]],
            "n_pts": rh["n_pts"],
        })

    # Geometry facts for single-person consistency check
    min_hand_face_T = min((h["d_face_over_T"] for h in raw_hands if h["d_face_over_T"] is not None), default=None)
    hands_dist_T = None
    if len(raw_hands) == 2:
        dh = _min_pt_dist(raw_hands[0]["pts"], raw_hands[1]["pts"])
        hands_dist_T = round(dh / T, 3) if dh is not None else None

    geom_facts = {
        "torso_T_px": round(T, 1),
        "n_visible_hands": len(raw_hands),
        "face_pts_visible": len(face_pts),
        "lhand_pts_visible": len(lhand_pts),
        "rhand_pts_visible": len(rhand_pts),
        "min_hand_to_face_over_T": min_hand_face_T,
        "hands_min_dist_over_T": hands_dist_T,
        "hands_merged_in_r2": (len(hand_rois) == 1 and hand_rois[0]["role"] == "both_hands_combined"),
        "hand_screen_positions": [
            {"anat": h["anat"], "x_norm": round(h["cx"] / W, 3), "y_norm": round(h["cy"] / H, 3), "d_face_over_T": h["d_face_over_T"]}
            for h in raw_hands
        ],
    }
    return {
        "pair_id": pid,
        "target_path": str(t_path),
        "target_hw": [H, W],
        "target_full_thumb": str(full_thumb),
        "face_roi": {
            "path": str(face_roi_path),
            "box_xyxy": face_box,
            "wh": [face_box[2] - face_box[0], face_box[3] - face_box[1]],
        },
        "hand_rois": hand_rois,
        "geom_facts": geom_facts,
    }


FACE_CONTACT_RE = re.compile(
    r"\b(?:touch(?:ing|es)?|rest(?:ing|s)?\s+(?:against|on|under)|cupp(?:ing|s)?|press(?:ing|ed)?\s+against|"
    r"hold(?:ing|s)?|support(?:ing|s)?|framed?\s+by)\s+(?:the\s+|their\s+)?(?:cheek|cheeks|chin|jaw|jawline|face|forehead|temple|lips|mouth)\b",
    re.I,
)
HAND_CLASP_RE = re.compile(
    r"\b(?:hands?\s+(?:are\s+)?(?:clasped|interlaced|interlocked|folded\s+together|touching\s+each\s+other|pressed\s+together)|"
    r"fingers?\s+(?:are\s+)?(?:interlaced|interlocked))\b",
    re.I,
)


def check_single_geom_consistency(text: str, facts: dict) -> dict:
    """Single-person SDPose 2D lower-bound geometry consistency check (d_3D >= d_2D)."""
    conflicts: list[dict] = []
    d_face = facts.get("min_hand_to_face_over_T")
    if d_face is not None and d_face > 0.65 and FACE_CONTACT_RE.search(text):
        conflicts.append({
            "severity": "HIGH",
            "code": "impossible_hand_face_contact",
            "detail": f"Claims hand-to-face contact, but SDPose min hand-to-face distance is {d_face:.2f}T (>0.65T).",
        })
    d_hh = facts.get("hands_min_dist_over_T")
    if d_hh is not None and d_hh > 0.70 and HAND_CLASP_RE.search(text):
        conflicts.append({
            "severity": "HIGH",
            "code": "impossible_hands_clasped",
            "detail": f"Claims hands clasped/touching, but SDPose min inter-hand distance is {d_hh:.2f}T (>0.70T).",
        })
    return {
        "status": "CONFLICT" if conflicts else "OK",
        "high_count": sum(1 for c in conflicts if c["severity"] == "HIGH"),
        "conflicts": conflicts,
    }


def build_single_geom_anchor(facts: dict, conflicts: list[dict]) -> str:
    lines = ["VERIFIED SPATIAL FACTS FROM POSE DETECTION (DO NOT CONTRADICT):"]
    d_face = facts.get("min_hand_to_face_over_T")
    if d_face is not None and d_face > 0.65:
        lines.append("- Neither hand is touching the face, cheek, chin, or jaw; keep the hands away from the face.")
    d_hh = facts.get("hands_min_dist_over_T")
    if d_hh is not None and d_hh > 0.70:
        lines.append("- The two hands are clearly separated in space and are NOT clasped, interlocked, or touching each other.")
    lines.append("Re-describe ONLY the clearly visible head posture, gaze, facial expression, and hand actions in ONE English paragraph of 80-150 words.")
    return "\n".join(lines)


def build_r2_roles_note(roi_bundle: dict) -> str:
    parts = ["Image 1 is the full original photo of the single person."]
    parts.append("Image 2 is a close-up face crop from Image 1 to inspect eye openness, gaze, mouth, and expression details.")
    hrois = roi_bundle["hand_rois"]
    if len(hrois) == 1:
        if hrois[0]["role"] == "both_hands_combined":
            parts.append("Image 3 is a close-up crop of both hands together from Image 1 to inspect finger positions, overlap, and contact.")
        else:
            side_txt = "left" if "left" in hrois[0]["role"] else "right"
            parts.append(f"Image 3 is a close-up crop of the visible hand on the {side_txt} side of Image 1.")
    elif len(hrois) == 2:
        parts.append("Image 3 is a close-up crop of the hand on the left side of Image 1.")
        parts.append("Image 4 is a close-up crop of the hand on the right side of Image 1.")
    parts.append("All close-up crops show the exact same person from Image 1; use them ONLY to read fine details, and do NOT mention 'Image 1/2/3/4' or 'close-up crop' in your output.")
    return " ".join(parts)


def pick_free_port(start: int = 18980) -> int:
    for p in range(start, start + 40):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise RuntimeError("No free TCP port")


def start_llama_server(port: int, log_path: Path, gpu: int):
    server_bin = LLAMA_RUNTIME / "llama-b11617" / "llama-server"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["LD_LIBRARY_PATH"] = ":".join([
        str(LLAMA_RUNTIME / "llama-b11617"),
        str(LLAMA_RUNTIME / "cudart-llama-b11617-bin-ubuntu-cuda-12.8-x64"),
        env.get("LD_LIBRARY_PATH", ""),
    ])
    cmd = [
        str(server_bin),
        "-m", str(Q4_GGUF),
        "--mmproj", str(Q4_MMPROJ),
        "--mmproj-offload",
        "-ngl", "99",
        "-c", "16384",
        "--parallel", "1",
        "-fa", "on",
        "--image-min-tokens", "1024",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--no-context-shift",
        "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "2",
        "--reasoning", "off",
        "--reasoning-format", "deepseek",
        "--no-webui",
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    t0 = time.perf_counter()
    while True:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early:\n{log_path.read_text(errors='replace')[-2000:]}")
        try:
            if http_json(f"http://127.0.0.1:{port}/health", timeout=5, max_net_retries=1).get("status") == "ok":
                break
        except (OSError, urllib.error.URLError):
            pass
        if time.perf_counter() - t0 > 600:
            raise TimeoutError("llama-server health timeout")
        time.sleep(1.0)
    print(f"Q4KM_SERVER_READY port={port} gpu={gpu} load_s={time.perf_counter()-t0:.1f}", flush=True)
    return proc, log_f


def infer_q4km(
    port: int,
    image_paths: list[Path],
    instruction: str,
    geom_facts: dict,
    retries: int = 7,
    max_tokens: int = 340,
    min_words: int = 70,
    max_words: int = 165,
    log_prefix: str = "",
) -> dict[str, Any]:
    img_parts = [image_part(p) for p in image_paths]
    attempts: list[dict] = []
    active_anchor: str | None = None
    best_fallback: dict | None = None

    for attempt in range(retries):
        temp = RETRY_TEMPS[min(attempt, len(RETRY_TEMPS) - 1)]
        prompt_text = instruction if active_anchor is None else (instruction + "\n\n" + active_anchor)
        payload = {
            "messages": [{"role": "user", "content": img_parts + [{"type": "text", "text": prompt_text}]}],
            "seed": 42 + attempt,
            "temperature": temp,
            "top_p": 0.9,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repeat_penalty": 1.05,
            "max_tokens": max_tokens,
            "stop": ["\n"],
            "chat_template_kwargs": {"enable_thinking": False},
        }
        t0 = time.perf_counter()
        body = http_json(f"http://127.0.0.1:{port}/v1/chat/completions", payload, timeout=240)
        dt = time.perf_counter() - t0
        choice = body["choices"][0]
        fin = choice.get("finish_reason", "")
        raw_content = (choice["message"].get("content") or "").strip()
        plain = extract_plain(raw_content)
        raw_wc = len(plain.split())
        cleaned, bp_stripped = strip_boilerplate(plain)
        wc = len(cleaned.split())
        reasons, gh, app_leaks = validate_description(cleaned, finish_reason=fin, min_words=min_words, max_words=max_words)
        geom_res = check_single_geom_consistency(cleaned, geom_facts)
        if geom_res["high_count"] > 0:
            for c in geom_res["conflicts"]:
                if c["severity"] == "HIGH":
                    reasons.append(f"geom_high:{c['code']}")
            active_anchor = build_single_geom_anchor(geom_facts, geom_res["conflicts"])

        status = "accepted" if not reasons else "rejected:" + ",".join(reasons)
        rec = {
            "attempt": attempt + 1,
            "seed": 42 + attempt,
            "temp": temp,
            "seconds": round(dt, 2),
            "finish_reason": fin,
            "raw_words": raw_wc,
            "words": wc,
            "boilerplate_stripped": bp_stripped,
            "gender_hits": gh,
            "appearance_leak_warnings": app_leaks,
            "geom_status": geom_res["status"],
            "geom_conflicts": geom_res["conflicts"],
            "status": status,
        }
        attempts.append(rec)
        print(
            f"{log_prefix} try={attempt+1} t={temp} rw={raw_wc}->w={wc} bp={int(bp_stripped)} "
            f"g={len(gh)} leak={len(app_leaks)} geom={geom_res['status']} {status} {dt:.2f}s",
            flush=True,
        )
        if status == "accepted":
            return {
                "accepted": True,
                "text": cleaned,
                "raw_words": raw_wc,
                "words": wc,
                "boilerplate_stripped": bp_stripped,
                "appearance_leak_warnings": app_leaks,
                "geom_res": geom_res,
                "attempts": attempts,
                "seconds_last": round(dt, 2),
                "seconds_total": round(sum(a["seconds"] for a in attempts), 2),
            }
        # Keep least-bad candidate in case all retries miss word range slightly
        if best_fallback is None or len(reasons) < len(best_fallback["reasons"]):
            best_fallback = {
                "accepted": False,
                "reasons": reasons,
                "text": cleaned,
                "raw_words": raw_wc,
                "words": wc,
                "boilerplate_stripped": bp_stripped,
                "appearance_leak_warnings": app_leaks,
                "geom_res": geom_res,
                "attempts": attempts,
                "seconds_last": round(dt, 2),
                "seconds_total": round(sum(a["seconds"] for a in attempts), 2),
            }
    assert best_fallback is not None
    return best_fallback


def build_roi_contact_sheets(roi_bundles: list[dict], out_dir: Path) -> list[Path]:
    """Build 2 compact visual-audit contact sheets (8 pairs each): Target B Full | Face ROI | Hand ROI 1 | Hand ROI 2."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    cell = 220
    pad = 6
    hdr_h = 34
    lbl_h = 22
    cols = 4
    col_names = ["Target B Full", "Face ROI (1.8x)", "Hand ROI 1", "Hand ROI 2"]
    for part_idx, chunk in enumerate((roi_bundles[:8], roi_bundles[8:]), start=1):
        rows = len(chunk)
        w = 130 + cols * (cell + pad) + pad
        h = hdr_h + rows * (cell + lbl_h + pad) + pad
        canvas = Image.new("RGB", (w, h), (18, 20, 26))
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 8), f"Stage 0 Target B ROIs Part {part_idx} (pairs {(part_idx-1)*8+1}-{part_idx*8})", fill=(235, 240, 245))
        for ci, cn in enumerate(col_names):
            x = 130 + pad + ci * (cell + pad)
            draw.text((x + 4, 14), cn, fill=(160, 210, 255))
        for ri, rb in enumerate(chunk):
            y = hdr_h + pad + ri * (cell + lbl_h + pad)
            pid = rb["pair_id"].replace("pair_", "")
            gf = rb["geom_facts"]
            draw.text((6, y + 6), pid, fill=(245, 245, 245))
            draw.text((6, y + 24), f"L={gf['lhand_pts_visible']} R={gf['rhand_pts_visible']}", fill=(180, 190, 200))
            draw.text((6, y + 40), f"dF={gf['min_hand_to_face_over_T']}", fill=(180, 190, 200))
            hrois = rb["hand_rois"]
            tiles = [
                (Path(rb["target_full_thumb"]), f"{rb['target_hw'][1]}x{rb['target_hw'][0]}"),
                (Path(rb["face_roi"]["path"]), f"face {rb['face_roi']['wh'][0]}x{rb['face_roi']['wh'][1]}"),
                (Path(hrois[0]["path"]) if len(hrois) >= 1 else None, hrois[0]["role"] if len(hrois) >= 1 else "none"),
                (Path(hrois[1]["path"]) if len(hrois) >= 2 else None, hrois[1]["role"] if len(hrois) >= 2 else "-"),
            ]
            for ci, (tp, lbl) in enumerate(tiles):
                x = 130 + pad + ci * (cell + pad)
                if tp and tp.is_file():
                    im = Image.open(tp).convert("RGB")
                    im.thumbnail((cell, cell), Image.Resampling.LANCZOS)
                    canvas.paste(im, (x + (cell - im.width) // 2, y + (cell - im.height) // 2))
                draw.text((x + 4, y + cell + 3), lbl[:26], fill=(210, 220, 230))
        out_jpg = out_dir / f"stage0_rois_p{part_idx}.jpg"
        canvas.save(out_jpg, quality=88)
        paths.append(out_jpg)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-root", type=Path, default=SERVER_EXP_ROOT)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--port", type=int, default=0, help="0 = auto-start and stop llama-server")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    exp_root: Path = args.exp_root
    for sub in ("data", "prompts/R1_整图重写", "prompts/R2_局部增强重写", "output/rois", "output/visual_sheets", "report", "logs"):
        (exp_root / sub).mkdir(parents=True, exist_ok=True)

    # 1. Load upstream samples.json & sdpose_gt_targets.json and lock metadata
    up_samples = json.loads((UPSTREAM_REUSE_ROOT / "data/samples.json").read_text(encoding="utf-8"))
    up_lock = json.loads((UPSTREAM_REUSE_ROOT / "data/model_lock.json").read_text(encoding="utf-8"))
    sd_gt = json.loads((UPSTREAM_REUSE_ROOT / "output/metrics/sdpose_gt_targets.json").read_text(encoding="utf-8"))
    specs = up_samples["val_16"]

    # Verify reusable P0/P2/P4 artifacts from previous experiment
    reuse_audit: dict[str, dict] = {}
    for pcode, src_folder in (("P0", "A0_原生原图基线"), ("P2", "A4_三图对齐人脸"), ("P4", "A5_三图高清放大人脸")):
        adir = UPSTREAM_REUSE_ROOT / "output" / src_folder
        entries = {}
        for sp in specs:
            pid = sp["pair_id"]
            rp = adir / f"{pid}.json"
            ip = adir / f"{pid}.png"
            if rp.is_file() and ip.is_file():
                r = json.loads(rp.read_text(encoding="utf-8"))
                entries[pid] = {
                    "image_path": str(ip),
                    "final_sha256": r.get("final_sha256"),
                    "w600k": (r.get("face") or {}).get("w600k"),
                    "glint": (r.get("face") or {}).get("glint"),
                }
        reuse_audit[pcode] = {
            "source_experiment": str(UPSTREAM_REUSE_ROOT),
            "source_folder": src_folder,
            "verified_count": len(entries),
            "per_pair": entries,
        }

    # Load prompt templates
    r1_inst = (exp_root / "prompts/单人重写指令_英文.txt").read_text(encoding="utf-8").strip()
    r2_inst_tmpl = (exp_root / "prompts/单人重写指令_R2局部增强_英文.txt").read_text(encoding="utf-8").strip()
    tmpl_2ref = (exp_root / "prompts/双图生成模板.txt").read_text(encoding="utf-8").strip()
    tmpl_3ref = (exp_root / "prompts/三图生成模板.txt").read_text(encoding="utf-8").strip()
    neutral_clause = (exp_root / "prompts/通用动作补全句_T对照.txt").read_text(encoding="utf-8").strip()

    model_lock = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment": "原生Qwen高清人脸参考与单人提示词重写消融-20261222",
        "stage": "Stage 0 (Q4_K_M R1/R2 prompt rewrite audit only; no Qwen generation)",
        "upstream_qwen_lock": {
            "qwen_model_dir": up_lock["qwen_model_dir"],
            "qwen_fingerprint_sha256": up_lock["qwen_fingerprint_sha256"],
            "diffusers_version": up_lock["diffusers_version"],
            "canvas_contract_sha256": up_lock["canvas_contract_sha256"],
        },
        "q4km_lock": {
            "model_dir": str(Q4_MODEL_DIR),
            "gguf_path": str(Q4_GGUF),
            "gguf_sha256": sha256_file(Q4_GGUF),
            "mmproj_path": str(Q4_MMPROJ),
            "mmproj_sha256": sha256_file(Q4_MMPROJ),
            "llama_server_bin": str(LLAMA_RUNTIME / "llama-b11617" / "llama-server"),
            "inference_mode": INFERENCE_MODE,
            "server_flags": [
                "--mmproj-offload", "-ngl", "99", "-c", "16384", "--parallel", "1",
                "-fa", "on", "--image-min-tokens", "1024", "--no-context-shift",
                "--spec-type", "draft-mtp", "--spec-draft-n-max", "2",
                "--reasoning", "off", "--reasoning-format", "deepseek", "--no-webui",
            ],
            "request_params": {
                "enable_thinking": False,
                "stop": ["\n"],
                "max_tokens": 340,
                "repeat_penalty": 1.05,
                "retry_temps": RETRY_TEMPS,
            },
        },
        "sdpose_lock": sd_gt["lock"],
        "prompt_template_sha256": {
            "r1_instruction_en": sha256_text(r1_inst),
            "r2_instruction_en": sha256_text(r2_inst_tmpl),
            "gen_2ref_template": sha256_text(tmpl_2ref),
            "gen_3ref_template": sha256_text(tmpl_3ref),
            "neutral_clause": sha256_text(neutral_clause),
        },
        "protocol": {
            "steps": 40,
            "sampling_method": "ODE",
            "main_seed": 42,
            "stability_seeds": [43, 44],
            "dtype": "bfloat16",
            "canvas_policy": "native_pad(pad_multiple=32, center=False)",
            "adapter": "disabled",
            "lora": "disabled",
            "local_inpaint": "disabled",
            "super_resolution": "disabled",
        },
    }
    atomic_write(exp_root / "data/model_lock.json", json.dumps(model_lock, ensure_ascii=False, indent=2) + "\n")
    atomic_write(exp_root / "data/samples.json", json.dumps(up_samples, ensure_ascii=False, indent=2) + "\n")

    # 2. Extract Target B ROIs + SDPose geometry facts for all 16 val_16 pairs
    roi_bundles: list[dict] = []
    roi_by_pid: dict[str, dict] = {}
    for sp in specs:
        pid = sp["pair_id"]
        rb = extract_target_rois_and_geom(sp, sd_gt["targets"][pid], exp_root / "output/rois")
        roi_bundles.append(rb)
        roi_by_pid[pid] = rb
    sheet_paths = build_roi_contact_sheets(roi_bundles, exp_root / "output/visual_sheets")
    print(f"[ROIs READY] 16 pairs cropped + {len(sheet_paths)} visual sheets built", flush=True)

    # Save manifest.json (including reuse audit & ROI metadata)
    manifest = {
        "experiment": "原生Qwen高清人脸参考与单人提示词重写消融-20261222",
        "stage": "Stage 0",
        "pilot8_plus_1238_ids": PILOT8_PLUS_1238,
        "val16_ids": [sp["pair_id"] for sp in specs],
        "reuse_audit_P0_P2_P4": reuse_audit,
        "target_roi_bundles": roi_by_pid,
    }
    atomic_write(exp_root / "data/manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

    # 3. Start llama-server (if port == 0) and run R1 + R2 for all 16 val_16 pairs
    proc = None
    log_f = None
    port = args.port
    if port == 0:
        port = pick_free_port(18980)
        proc, log_f = start_llama_server(port, exp_root / "logs/llama_server_stage0.log", gpu=args.gpu)

    try:
        cache: dict[tuple[str, str], dict] = {}
        summary_rows: list[dict] = []

        for mode, out_sub in (("R1", "prompts/R1_整图重写"), ("R2", "prompts/R2_局部增强重写")):
            print(f"\n================ RUNNING {mode} (16 targets) ================", flush=True)
            for idx, sp in enumerate(specs, start=1):
                pid = sp["pair_id"]
                rb = roi_by_pid[pid]
                t_path = Path(rb["target_path"])
                t_sha = sd_gt["targets"][pid]["gt_sha256"]
                pdir = exp_root / out_sub / pid
                desc_f = pdir / "action_description.txt"
                meta_f = pdir / "prompt_meta.json"

                if not args.force and desc_f.is_file() and meta_f.is_file():
                    m_old = json.loads(meta_f.read_text(encoding="utf-8"))
                    if m_old.get("target_sha256") == t_sha and m_old.get("accepted"):
                        print(f"[{mode} {idx:02d}/16 {pid}] SKIP existing accepted ({m_old.get('words')}w)", flush=True)
                        cache[(mode, t_sha)] = {"desc": desc_f.read_text(encoding="utf-8").strip(), "meta": m_old}
                        continue

                if (mode, t_sha) in cache:
                    c_hit = cache[(mode, t_sha)]
                    desc = c_hit["desc"]
                    meta = dict(c_hit["meta"])
                    meta["pair_id"] = pid
                    meta["cache_hit"] = True
                    meta["reused_from_pair_id"] = c_hit["meta"]["pair_id"]
                else:
                    if mode == "R1":
                        img_list = [t_path]
                        inst_text = r1_inst
                    else:
                        img_list = [t_path, Path(rb["face_roi"]["path"])] + [Path(hr["path"]) for hr in rb["hand_rois"]]
                        inst_text = r2_inst_tmpl.replace("{IMAGE_ROLES_NOTE}", build_r2_roles_note(rb))

                    res = infer_q4km(
                        port=port,
                        image_paths=img_list,
                        instruction=inst_text,
                        geom_facts=rb["geom_facts"],
                        retries=7,
                        max_tokens=340,
                        min_words=70,
                        max_words=165,
                        log_prefix=f"[{mode} {idx:02d}/16 {pid}]",
                    )
                    desc = res["text"]
                    meta = {
                        "pair_id": pid,
                        "mode": mode,
                        "model": MODEL_TAG,
                        "inference_mode": INFERENCE_MODE,
                        "target_rgb_path": str(t_path),
                        "target_sha256": t_sha,
                        "input_images": [str(p) for p in img_list],
                        "n_input_images": len(img_list),
                        "accepted": res["accepted"],
                        "raw_words": res["raw_words"],
                        "words": res["words"],
                        "boilerplate_stripped": res["boilerplate_stripped"],
                        "appearance_leak_warnings": res["appearance_leak_warnings"],
                        "geom_status": res["geom_res"]["status"],
                        "geom_conflicts": res["geom_res"]["conflicts"],
                        "geom_facts": rb["geom_facts"],
                        "seconds_last": res["seconds_last"],
                        "seconds_total": res["seconds_total"],
                        "n_attempts": len(res["attempts"]),
                        "attempts": res["attempts"],
                        "cache_hit": False,
                        "reused_from_pair_id": None,
                        "action_sha256": sha256_text(desc + "\n"),
                    }
                    cache[(mode, t_sha)] = {"desc": desc, "meta": meta}

                gen_2ref = tmpl_2ref.replace("{Q4KM_ACTION_DESCRIPTION}", desc)
                gen_3ref = tmpl_3ref.replace("{Q4KM_ACTION_DESCRIPTION}", desc)
                atomic_write(desc_f, desc + "\n")
                atomic_write(pdir / "gen_prompt_2ref.txt", gen_2ref + "\n")
                atomic_write(pdir / "gen_prompt_3ref.txt", gen_3ref + "\n")
                atomic_write(meta_f, json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
                summary_rows.append({"pair_id": pid, "mode": mode, "accepted": meta["accepted"], "words": meta["words"], "seconds_total": meta["seconds_total"], "leaks": meta["appearance_leak_warnings"], "geom": meta["geom_status"]})

        # Print Stage 0 summary
        print("\n=== STAGE 0 Q4_K_M REWRITE SUMMARY ===", flush=True)
        for m in ("R1", "R2"):
            rs = [r for r in summary_rows if r["mode"] == m]
            if not rs:
                continue
            acc = sum(1 for r in rs if r["accepted"])
            avg_w = sum(r["words"] for r in rs) / len(rs)
            avg_t = sum(r["seconds_total"] for r in rs) / len(rs)
            n_leak = sum(1 for r in rs if r["leaks"])
            print(f"  {m}: {acc}/{len(rs)} accepted | avg_words={avg_w:.1f} | avg_sec={avg_t:.2f}s | appearance_warn_pairs={n_leak}/{len(rs)}", flush=True)
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        if log_f is not None:
            log_f.close()


if __name__ == "__main__":
    main()
