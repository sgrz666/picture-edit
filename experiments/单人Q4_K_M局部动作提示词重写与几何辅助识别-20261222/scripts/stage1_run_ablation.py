#!/usr/bin/env python3
"""Stage 1: Q4_K_M Local Action Prompt Rewrite & Geometry-Assisted Recognition Ablation (val_16).

Executes all Stage 1 groups using ONE shared Q4_K_M llama-server instance on GPU 0 (no reloading):
- Group 1 (Face): F0 (verified reuse from pe.jsonl), F1 (1.3x NL), F2 (1.8x NL),
                  F3 (1.3x JSON), F4 (1.8x JSON), F5 (Full + optimal Face ROI JSON)
- Group 2 (Hand): H0 (verified reuse from pe.jsonl), H1 (1.5x NL), H2 (2.2x NL),
                  H3 (2.2x JSON), H4 (H3 interaction ROI NL on interacting samples),
                  H5 (Optimal crop + SDPose geometry assist; runs both H5_json & H5_nl for empirical selection)
- Group 3 (Full Pipeline): Q0 (verified reuse R1), Q1 (verified reuse R2),
                  Q2 (Split face+hand, no geometry), Q3 (Split + SDPose geometry),
                  Q4 (Split + SDPose geometry + on-demand routing + content-SHA cache + consistency checker),
                  G0 (verified reuse glimmer.jsonl),
                  G1 (Glimmer 30B on port 18302 using identical local ROIs as Q4!)
- Cost & Token Budget Sweep:
  - GPU 0 VRAM before load, resident after load, peak during inference
  - Per-call prompt_tokens, completion_tokens, timings (prompt_ms / predicted_ms), wall seconds, retries
  - Separate visual token budget sweep: --image-min-tokens 1024 vs 512 vs 256 on val_16 local ROIs

Strictly NO Qwen image generation, NO model training, NO V3, NO production modifications.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

SERVER_EXP_ROOT = Path(
    "/data/shangguanrz/pic-edit-experiments/one/单人Q4_K_M局部动作提示词重写与几何辅助识别-20261222"
)
UPSTREAM_EXP_ROOT = Path(
    "/data/shangguanrz/pic-edit-experiments/one/原生Qwen高清人脸参考与单人提示词重写消融-20261222"
)
LLAMA_RUNTIME = Path("/data/shangguanrz/tools/llama-cpp/b11617-cuda12.8")
Q4_MODEL_DIR = Path("/data/shangguanrz/pic-edit-models/Qwen-Image-2.1-PE-MTP-Q4_K_M")
Q4_GGUF = Q4_MODEL_DIR / "qwen3.5_9b_qwen_image_2.1_pe_i2i.mtp.Q4_K_M.gguf"
Q4_MMPROJ = Q4_MODEL_DIR / "qwen3.5_9b_qwen_image_2.1_pe_i2i.mmproj.bf16.gguf"

# --- Prompt Templates (English runtime, short, no min words, no thinking, no anatomy L/R, no appearance/objects) ---

PROMPT_FACE_NL = (
    "Carefully observe the person's facial actions in this image.\n"
    "Describe:\n"
    "1. Head orientation (turn direction, sideways tilt, and upward/downward pitch).\n"
    "2. Eye openness and gaze direction, distinguishing open, narrowed/squinting, closed, and single-eye wink (using viewer-left or viewer-right).\n"
    "3. Eyebrow movement, mouth corner lift, lip opening degree, and whether teeth are visible.\n"
    "4. Overall facial expression.\n"
    "Accurately distinguish a closed-lip smile, a toothy smile, and an open-mouth laugh. "
    "Mention visible teeth ONLY if distinct tooth enamel is clearly visible between the lips.\n"
    "Describe ONLY observable actions; omit appearance, age, gender, hair, clothing, accessories, background, and identity. "
    "Output a single concise English action paragraph with no explanations or reasoning."
)

PROMPT_HAND_SINGLE_NL = (
    "Carefully observe the target hand's action in this crop.\n"
    "Describe palm orientation, wrist bend direction, thumb position, the extension or curling state of each finger, and the arrangement between fingers.\n"
    "If there is a clear gesture (such as a peace sign, pointing index finger, open palm, fist, or pinching), state it directly.\n"
    "Describe any contact with body parts or surfaces and any occlusion relationships.\n"
    "Describe ONLY clearly visible hand actions; omit uncertain details for occluded or hidden fingers. "
    "If no hand or fingers are clearly visible (e.g., hidden behind clothing, hair, or an object), state briefly that the hand is occluded or not clearly visible.\n"
    "Do NOT use anatomical 'left hand' or 'right hand', and do NOT mention clothing, objects, props, background, gender, or identity. "
    "Output a single concise English action paragraph with no explanations or reasoning."
)

PROMPT_HAND_INTERACTION_NL = (
    "Observe the interactive action between the hand(s) and surrounding body parts in this crop.\n"
    "Describe the relative positions of the hands (using viewer coordinates: image left/right, upper/lower), finger arrangement, palm orientation, exact contact area, contact manner, and front-to-back occlusion relationships.\n"
    "If a hand contacts the face, accurately specify whether it touches the cheek, chin, jaw, forehead, eye area, mouth, or another specific region.\n"
    "Prioritize clearly visible interactive actions and omit unverifiable occluded fingers. "
    "Do NOT use anatomical 'left hand' or 'right hand', and do NOT mention clothing, props, objects, background, gender, or identity. "
    "Output a single concise English action paragraph with no explanations or reasoning."
)

FACE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "head_turn": {"type": "string", "enum": ["frontal", "image_left", "image_right", "unknown"]},
        "head_pitch": {"type": "string", "enum": ["level", "slightly_up", "up", "slightly_down", "down", "unknown"]},
        "head_tilt": {"type": "string", "enum": ["level", "image_left", "image_right", "unknown"]},
        "gaze": {
            "type": "string",
            "enum": ["camera", "image_left", "image_right", "up", "down", "upper_left", "upper_right", "lower_left", "lower_right", "unknown"],
        },
        "eye_image_left": {"type": "string", "enum": ["open", "narrowed", "closed", "unknown"]},
        "eye_image_right": {"type": "string", "enum": ["open", "narrowed", "closed", "unknown"]},
        "eyebrows": {"type": "string", "enum": ["relaxed", "raised", "furrowed", "unknown"]},
        "lips": {"type": "string", "enum": ["closed", "slightly_parted", "parted", "wide_open", "unknown"]},
        "mouth_corners": {"type": "string", "enum": ["neutral", "slightly_raised", "raised", "lowered", "unknown"]},
        "teeth": {"type": "string", "enum": ["hidden", "slightly_visible", "visible", "unknown"]},
        "expression": {"type": "string", "enum": ["neutral", "smile", "big_smile", "laugh", "playful", "pout", "calm", "other", "unknown"]},
    },
    "required": [
        "head_turn", "head_pitch", "head_tilt", "gaze",
        "eye_image_left", "eye_image_right", "eyebrows",
        "lips", "mouth_corners", "teeth", "expression",
    ],
    "additionalProperties": False,
}

PROMPT_FACE_JSON = (
    "Inspect the person's face in this image and report ONLY clearly observable facial actions as a single JSON object in viewer coordinates.\n"
    "Rules:\n"
    "- head_turn: direction the nose points (frontal / image_left / image_right / unknown).\n"
    "- head_pitch: vertical chin angle (level / slightly_up / up / slightly_down / down / unknown).\n"
    "- head_tilt: sideways roll of the head toward image_left or image_right (or level).\n"
    "- eye_image_left / eye_image_right: openness of the eye on the viewer's left / right side (open / narrowed / closed / unknown). Distinguish squinted smiling eyes (narrowed) from closed eyes.\n"
    "- lips: closed if upper and lower lips seal together; slightly_parted/parted/wide_open only if an opening is clearly seen.\n"
    "- teeth: visible or slightly_visible ONLY if distinct tooth enamel is clearly seen between parted lips; never infer teeth from smiling.\n"
    "- Use 'unknown' for any occluded or ambiguous detail. Return strictly JSON."
)

PROMPT_FACE_F5_JSON = (
    "Image 1 is the full photo; Image 2 is a close-up head/face crop of the same person.\n"
    "Use Image 1 for global head_turn, head_pitch, head_tilt, and overall gaze direction, and use Image 2 for fine eye openness, eyebrows, lips, teeth visibility, and expression.\n"
    "Rules:\n"
    "- Viewer coordinates only (image_left / image_right).\n"
    "- Distinguish narrowed/squinted smiling eyes from closed eyes.\n"
    "- lips='closed' if sealed together; teeth='visible'/'slightly_visible' ONLY if distinct tooth enamel is clearly visible between the lips.\n"
    "- Use 'unknown' for any occluded or ambiguous detail. Return strictly JSON."
)

HAND_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "gesture": {
            "type": "string",
            "enum": [
                "peace_sign", "pointing_index", "open_palm", "relaxed_open",
                "curled_grip", "pinch", "loose_fist", "salute_flat",
                "cupping_face", "supporting_press", "resting_flat", "other", "unknown",
            ],
        },
        "palm_direction": {
            "type": "string",
            "enum": ["toward_camera", "away_from_camera", "inward_toward_body", "upward", "downward", "sideways", "unknown"],
        },
        "thumb": {"type": "string", "enum": ["extended", "curved", "folded", "tucked", "occluded", "unknown"]},
        "index": {"type": "string", "enum": ["extended", "curved", "folded", "occluded", "unknown"]},
        "middle": {"type": "string", "enum": ["extended", "curved", "folded", "occluded", "unknown"]},
        "ring": {"type": "string", "enum": ["extended", "curved", "folded", "occluded", "unknown"]},
        "little": {"type": "string", "enum": ["extended", "curved", "folded", "occluded", "unknown"]},
        "contact": {
            "type": "string",
            "enum": ["none", "cheek", "chin_jaw", "forehead", "other_hand", "torso_waist_hip", "lap_thigh", "surface_support", "held_item", "unknown"],
        },
        "occlusion": {
            "type": "string",
            "enum": ["none", "partial_self", "partial_body_or_sleeve", "partial_foreground", "mostly_occluded", "unknown"],
        },
    },
    "required": ["gesture", "palm_direction", "thumb", "index", "middle", "ring", "little", "contact", "occlusion"],
    "additionalProperties": False,
}

PROMPT_HAND_JSON = (
    "Inspect ONLY the hand in this crop and report clearly observable hand actions as a single JSON object.\n"
    "Rules:\n"
    "- Report gesture, palm_direction, individual finger states (thumb, index, middle, ring, little), contact, and occlusion.\n"
    "- For fingers that are hidden, blurred, sleeved, or out of frame, output 'occluded' or 'unknown' — NEVER fabricate unseen fingers.\n"
    "- If the crop shows mostly clothing/hair/sleeve with no clear hand, set gesture='unknown', palm_direction='unknown', fingers='occluded'/'unknown', occlusion='mostly_occluded'.\n"
    "- Return strictly JSON."
)


# --- Utility Helpers ---

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def image_part(path: Path) -> dict[str, Any]:
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


def http_json(url: str, payload: dict | None = None, timeout: int = 240, retries: int = 3) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    last_err: Exception | None = None
    for i in range(retries):
        req = urllib.request.Request(url, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            last_err = e
            if i + 1 < retries:
                time.sleep(1.5 * (i + 1))
    assert last_err is not None
    raise last_err


def pick_free_port(start: int = 18950) -> int:
    for p in range(start, start + 60):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise RuntimeError("No free TCP port")


def gpu_mem_used_gb(gpu_idx: int) -> float:
    free_b, total_b = torch.cuda.mem_get_info(gpu_idx)
    return round((total_b - free_b) / 1e9, 3)


def start_q4km_server(port: int, log_path: Path, gpu: int, image_min_tokens: int = 1024) -> tuple[subprocess.Popen, Any, float]:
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
        "--image-min-tokens", str(image_min_tokens),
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
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    while True:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early:\n{log_path.read_text(errors='replace')[-2000:]}")
        try:
            if http_json(f"http://127.0.0.1:{port}/health", timeout=5, retries=1).get("status") == "ok":
                break
        except Exception:
            pass
        if time.perf_counter() - t0 > 300:
            raise TimeoutError("llama-server health timeout")
        time.sleep(0.5)
    load_s = round(time.perf_counter() - t0, 2)
    print(f"Q4KM_READY port={port} gpu={gpu} min_tok={image_min_tokens} load_s={load_s}", flush=True)
    return proc, log_f, load_s


def stop_server(proc: subprocess.Popen | None, log_f: Any) -> None:
    if proc is not None:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
    if log_f is not None:
        log_f.close()


# --- Post-processing / Cleaning / Consistency Check / Deterministic Compiler ---

BOILERPLATE_CLEAN_RE = [
    re.compile(r"(?:^|\s)(?:Keep|Leave|Preserve)\s+(?:all|every)\s+(?:other|remaining)\b.*$", re.I),
    re.compile(r"\b(?:in\s+the\s+close-?up\s+crops?|from\s+the\s+close-?up\s+crops?|in\s+image\s+[1234])\b", re.I),
    re.compile(r"</?think>.*?</?think>", re.I | re.S),
]

ANAT_SIDE_CLEAN_RE = [
    (re.compile(r"\b(?:the\s+person's\s+|her\s+|his\s+)?(?:left|right)\s+hand\b", re.I), "the hand"),
    (re.compile(r"\b(?:the\s+person's\s+|her\s+|his\s+)?(?:left|right)\s+arm\b", re.I), "the arm"),
    (re.compile(r"\b(?:her|his)\b", re.I), "the"),
    (re.compile(r"\b(?:she|he)\b", re.I), "the person"),
]


def clean_nl_text(raw: str, strip_anat: bool = False) -> str:
    txt = " ".join((raw or "").strip().split())
    for pat in BOILERPLATE_CLEAN_RE:
        txt = pat.sub("", txt).strip()
    if strip_anat:
        for pat, rep in ANAT_SIDE_CLEAN_RE:
            txt = pat.sub(rep, txt)
    txt = re.sub(r"\s+([,.;:])", r"\1", txt)
    txt = re.sub(r"\s{2,}", " ", txt).strip()
    return txt


def call_vlm(
    endpoint: str,
    model: str,
    image_paths: list[Path],
    prompt_text: str,
    schema: dict[str, Any] | None = None,
    is_glimmer: bool = False,
    gpu_monitor_idx: int | None = None,
    max_retries: int = 3,
) -> dict[str, Any]:
    parts = [image_part(p) for p in image_paths] + [{"type": "text", "text": prompt_text}]
    temps = [0.0, 0.25, 0.45]
    attempts = []
    peak_vram = 0.0
    for att in range(max_retries):
        temp = temps[min(att, len(temps) - 1)]
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": parts}],
            "temperature": temp,
            "seed": 42 + att,
            "max_tokens": 2048 if is_glimmer else (260 if schema else 220),
            "chat_template_kwargs": {"reasoning_effort": "low"} if is_glimmer else {"enable_thinking": False},
        }
        if not is_glimmer:
            payload["repeat_penalty"] = 1.05
            if schema is None:
                payload["stop"] = ["\n"]
        if schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "action_struct", "strict": True, "schema": schema},
            }
        t0 = time.perf_counter()
        res = http_json(f"{endpoint}/chat/completions", payload, timeout=240)
        dt = round(time.perf_counter() - t0, 3)
        if gpu_monitor_idx is not None:
            peak_vram = max(peak_vram, gpu_mem_used_gb(gpu_monitor_idx))
        choice = res["choices"][0]
        finish = choice.get("finish_reason", "")
        raw = (choice["message"].get("content") or "").strip()
        usage = res.get("usage") or {}
        timings = res.get("timings") or {}
        parsed = None
        ok = False
        err = None
        if finish == "stop" and raw:
            if schema is not None:
                try:
                    parsed = json.loads(raw)
                    ok = isinstance(parsed, dict)
                except Exception as e:
                    err = f"json_error:{e}"
            else:
                ok = len(clean_nl_text(raw).split()) >= 4
                if not ok:
                    err = "too_short"
        else:
            err = f"finish={finish}"
        attempts.append({
            "attempt": att + 1,
            "temp": temp,
            "seconds": dt,
            "finish": finish,
            "error": err,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
            "prompt_ms": timings.get("prompt_ms"),
            "predicted_ms": timings.get("predicted_ms"),
        })
        if ok:
            return {
                "ok": True,
                "raw": raw,
                "cleaned": raw if schema is not None else clean_nl_text(raw),
                "parsed": parsed,
                "seconds_total": round(sum(a["seconds"] for a in attempts), 3),
                "seconds_last": dt,
                "prompt_ms": timings.get("prompt_ms"),
                "predicted_ms": timings.get("predicted_ms"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                "retries": len(attempts) - 1,
                "attempts": attempts,
                "peak_vram_gb": peak_vram,
            }
    return {
        "ok": False,
        "raw": raw,
        "cleaned": clean_nl_text(raw),
        "parsed": parsed,
        "seconds_total": round(sum(a["seconds"] for a in attempts), 3),
        "seconds_last": attempts[-1]["seconds"],
        "prompt_ms": attempts[-1]["prompt_ms"],
        "predicted_ms": attempts[-1]["predicted_ms"],
        "prompt_tokens": attempts[-1]["prompt_tokens"],
        "completion_tokens": attempts[-1]["completion_tokens"],
        "cached_tokens": attempts[-1]["cached_tokens"],
        "retries": len(attempts) - 1,
        "attempts": attempts,
        "peak_vram_gb": peak_vram,
    }


def build_hand_geom_context(hand: dict[str, Any], global_geom: dict[str, Any]) -> str:
    g = hand["geom"]
    q = hand["quality"]
    pos_map = {
        "upper_left": "upper-left of the image",
        "middle_left": "middle-left of the image",
        "lower_left": "lower-left of the image",
        "upper_center": "upper-center of the image",
        "center": "center of the image",
        "lower_center": "lower-center of the image",
        "upper_right": "upper-right of the image",
        "middle_right": "middle-right of the image",
        "lower_right": "lower-right of the image",
    }
    lines = [
        "VERIFIED 2D POSE GEOMETRY CONTEXT (do NOT contradict hard spatial bounds; verify 3D contact/occlusion visually):",
        f"- Screen position: {pos_map.get(g['screen_position'], g['screen_position'])}.",
        f"- Raised above head: {'yes' if g['above_head'] else 'no'}.",
    ]
    if g["far_from_face"]:
        lines.append(f"- Distance to face: FAR ({g['d_face_over_T']}T > 0.65T) — this hand is NOT touching the cheek, chin, jaw, or forehead.")
    elif g["near_face"]:
        lines.append(f"- Distance to face: NEAR ({g['d_face_over_T']}T) — verify visually whether it actually contacts cheek, chin/jaw, or forehead.")
    if global_geom.get("hands_far"):
        lines.append("- Inter-hand distance: FAR — hands are separated and NOT clasping or touching each other.")
    elif global_geom.get("hands_close"):
        lines.append("- Inter-hand distance: CLOSE — verify visually whether hands overlap or touch each other.")
    if q["tier"] == "medium_occluded":
        lines.append("- Keypoint quality warning: partial occlusion suspected; output 'occluded'/'unknown' for any unseen fingers.")
    fh = g.get("finger_2d_hints") or {}
    if fh.get("available"):
        hints = ", ".join(f"{fn}={fv['state_2d_hint'].replace('_hint','')}" for fn, fv in fh["fingers"].items())
        lines.append(f"- 2D skeleton finger hints (advisory only, verify visually): {hints}.")
    return "\n".join(lines)


def check_and_reconcile_consistency(
    face_struct: dict[str, str],
    hand_entries: list[dict[str, Any]],
    global_geom: dict[str, Any],
) -> tuple[dict[str, str], list[dict[str, Any]], dict[str, Any]]:
    """Action consistency check (Rule-based + SDPose 2D lower bounds) + hard-case escalation flag."""
    face = dict(face_struct)
    flags: list[str] = []
    fixes: list[str] = []

    # 1. Face internal consistency
    if face.get("teeth") in ("visible", "slightly_visible") and face.get("lips") == "closed":
        flags.append("face_teeth_vs_closed_lips")
        face["lips"] = "slightly_parted"
        fixes.append("promoted lips closed->slightly_parted because teeth marked visible")
    if face.get("eye_image_left") == "closed" and face.get("eye_image_right") == "closed" and face.get("gaze") not in ("unknown", "down"):
        flags.append("face_closed_eyes_with_active_gaze")
        face["gaze"] = "unknown"
        fixes.append("set gaze=unknown because both eyes closed")

    # 2. SDPose head tilt calibration when roll is clear (>10 deg) and model said unknown or opposite
    roll_deg = global_geom.get("head_roll_deg")
    geom_tilt = global_geom.get("head_tilt_geom")
    if roll_deg is not None and abs(roll_deg) >= 10.0 and geom_tilt in ("image_left", "image_right"):
        if face.get("head_tilt") != geom_tilt:
            flags.append(f"head_tilt_calibrated({face.get('head_tilt')}->{geom_tilt},roll={roll_deg}deg)")
            face["head_tilt"] = geom_tilt
            fixes.append(f"calibrated head_tilt to {geom_tilt} from eye-line roll {roll_deg} deg")

    # 3. Hand consistency against SDPose 2D lower bounds
    cleaned_hands: list[dict[str, Any]] = []
    for he in hand_entries:
        he_copy = dict(he)
        st = dict(he["struct"]) if he.get("struct") else None
        geom = he.get("geom") or {}
        if st is not None:
            if geom.get("far_from_face") and st.get("contact") in ("cheek", "chin_jaw", "forehead"):
                flags.append(f"hand{he.get('hand_id')}_impossible_face_contact")
                st["contact"] = "none"
                fixes.append(f"cleared impossible face contact on hand {he.get('hand_id')} (d_face={geom.get('d_face_over_T')}T)")
            if global_geom.get("hands_far") and st.get("contact") == "other_hand":
                flags.append(f"hand{he.get('hand_id')}_impossible_hand_clasp")
                st["contact"] = "none"
                fixes.append(f"cleared impossible other_hand contact on hand {he.get('hand_id')}")
            he_copy["struct"] = st
        cleaned_hands.append(he_copy)

    # 4. Escalation criteria (for Glimmer offline review in Q4 architecture §13)
    unknown_face_fields = sum(1 for v in face.values() if v == "unknown")
    escalation_reasons: list[str] = []
    if global_geom.get("bystander_risk"):
        escalation_reasons.append("bystander_risk")
    if unknown_face_fields >= 3:
        escalation_reasons.append(f"face_unknown_fields={unknown_face_fields}")
    if any(f.startswith("face_teeth_vs") or f.endswith("impossible_face_contact") for f in flags):
        escalation_reasons.append("hard_consistency_conflict")
    if any((he.get("quality_tier") == "medium_occluded") for he in cleaned_hands):
        escalation_reasons.append("heavy_hand_occlusion")
    if global_geom.get("skipped_false_hand_ids"):
        escalation_reasons.append("skipped_low_conf_hand_crop")

    report = {
        "flags": flags,
        "fixes": fixes,
        "unknown_face_fields": unknown_face_fields,
        "needs_glimmer_review": len(escalation_reasons) > 0,
        "escalation_reasons": escalation_reasons,
    }
    return face, cleaned_hands, report


# --- Deterministic Prompt Compiler (§2, §6) ---

def compile_face_sentence(face: dict[str, str]) -> str:
    parts: list[str] = []
    # Head pose
    turn_map = {
        "frontal": "Face the camera",
        "image_left": "Turn the head toward image left",
        "image_right": "Turn the head toward image right",
    }
    head_s = turn_map.get(face.get("head_turn", "unknown"), "Keep the head orientation natural")
    pitch_map = {
        "slightly_up": "with the chin slightly raised",
        "up": "with the chin tilted upward",
        "slightly_down": "with the chin slightly lowered",
        "down": "with the chin tilted downward",
        "level": "with the chin level",
    }
    if face.get("head_pitch") in pitch_map:
        head_s += " " + pitch_map[face["head_pitch"]]
    tilt_map = {
        "image_left": ", tilted toward image left",
        "image_right": ", tilted toward image right",
    }
    if face.get("head_tilt") in tilt_map:
        head_s += tilt_map[face["head_tilt"]]
    parts.append(head_s + ".")

    # Eyes & gaze
    el, er = face.get("eye_image_left", "unknown"), face.get("eye_image_right", "unknown")
    if el == er and el != "unknown":
        eye_map = {
            "open": "Keep both eyes open",
            "narrowed": "Narrow both eyes in a gentle squint",
            "closed": "Keep both eyes closed",
        }
        eye_s = eye_map.get(el, "Keep the eyes natural")
    elif el == "closed" and er in ("open", "narrowed"):
        eye_s = "Wink with the eye at image left closed and the eye at image right open"
    elif er == "closed" and el in ("open", "narrowed"):
        eye_s = "Wink with the eye at image right closed and the eye at image left open"
    elif "open" in (el, er):
        eye_s = "Keep the visible eye open"
    elif "narrowed" in (el, er):
        eye_s = "Narrow the visible eye slightly"
    else:
        eye_s = ""

    gaze_map = {
        "camera": "looking toward the camera",
        "image_left": "gazing toward image left",
        "image_right": "gazing toward image right",
        "up": "gazing upward",
        "down": "looking downward",
        "upper_left": "gazing toward upper image left",
        "upper_right": "gazing toward upper image right",
        "lower_left": "looking toward lower image left",
        "lower_right": "looking toward lower image right",
    }
    if eye_s:
        if face.get("gaze") in gaze_map and not (el == "closed" and er == "closed"):
            eye_s += ", " + gaze_map[face["gaze"]]
        if face.get("eyebrows") in ("raised", "furrowed"):
            eye_s += f" with {face['eyebrows']} eyebrows"
        parts.append(eye_s + ".")

    # Mouth & expression
    expr = face.get("expression", "unknown")
    lips = face.get("lips", "unknown")
    teeth = face.get("teeth", "unknown")
    corners = face.get("mouth_corners", "unknown")

    expr_map = {
        "smile": "a gentle smile",
        "big_smile": "a bright smile",
        "laugh": "an open laugh",
        "playful": "a playful expression",
        "neutral": "a calm neutral expression",
        "calm": "a calm relaxed expression",
        "pout": "a light pout",
    }
    mouth_bits: list[str] = []
    if lips == "closed":
        mouth_bits.append("lips closed")
    elif lips == "slightly_parted":
        mouth_bits.append("lips slightly parted")
    elif lips == "parted":
        mouth_bits.append("lips parted")
    elif lips == "wide_open":
        mouth_bits.append("mouth wide open")

    if teeth == "visible":
        mouth_bits.append("teeth clearly visible")
    elif teeth == "slightly_visible":
        mouth_bits.append("a hint of upper teeth visible")
    elif teeth == "hidden" and lips == "closed":
        mouth_bits.append("no teeth showing")

    if corners in ("raised", "slightly_raised") and expr not in ("smile", "big_smile", "laugh"):
        mouth_bits.append("mouth corners gently lifted")

    if expr in expr_map and mouth_bits:
        parts.append(f"Show {expr_map[expr]} with {', '.join(mouth_bits)}.")
    elif expr in expr_map:
        parts.append(f"Show {expr_map[expr]}.")
    elif mouth_bits:
        parts.append(f"Keep {', '.join(mouth_bits)}.")
    return " ".join(parts)


def compile_single_hand_sentence(struct: dict[str, str], geom: dict[str, Any] | None, use_geom: bool) -> str:
    if struct.get("occlusion") == "mostly_occluded" and struct.get("gesture") == "unknown":
        if use_geom and geom:
            pos = geom.get("screen_position", "").replace("_", " ")
            return f"Keep the hand at {pos} mostly occluded with unseen fingers omitted."
        return "Keep the occluded hand partially hidden without inventing unseen fingers."

    # Location prefix
    if use_geom and geom:
        pos = geom.get("screen_position", "center").replace("_", " ")
        loc = f"At {pos}"
        if geom.get("above_head"):
            loc = f"Raise the hand at {pos} above the head"
        elif geom.get("near_face"):
            loc = f"Raise the hand at {pos} near the face"
        elif geom.get("near_hip_or_lap"):
            loc = f"Position the hand at {pos} near the hip or lap"
        else:
            loc = f"Position the hand at {pos}"
    else:
        loc = "Position one hand"

    gesture_map = {
        "peace_sign": "forming a V peace sign",
        "pointing_index": "pointing with the index finger extended",
        "open_palm": "with an open palm",
        "relaxed_open": "relaxed and lightly open",
        "curled_grip": "with fingers curled in a light grip",
        "pinch": "with fingertips brought together in a gentle pinch",
        "loose_fist": "loosely curled into a soft fist",
        "salute_flat": "held flat with fingers together",
        "cupping_face": "cupping the side of the face",
        "supporting_press": "pressing down for support",
        "resting_flat": "resting flat",
    }
    palm_map = {
        "toward_camera": "palm facing the camera",
        "away_from_camera": "back of the hand facing the camera",
        "inward_toward_body": "palm facing inward",
        "upward": "palm facing upward",
        "downward": "palm facing downward",
        "sideways": "palm angled sideways",
    }
    contact_map = {
        "cheek": "lightly contacting the cheek",
        "chin_jaw": "resting against the chin and jawline",
        "forehead": "held across the forehead above the eyebrows",
        "other_hand": "close to the other hand",
        "torso_waist_hip": "resting near the waist or hip",
        "lap_thigh": "resting on the lap or thigh",
        "surface_support": "pressing lightly against the supporting surface",
        "held_item": "gently holding its contact point",
    }

    bits: list[str] = []
    if struct.get("gesture") in gesture_map:
        bits.append(gesture_map[struct["gesture"]])
    if struct.get("palm_direction") in palm_map:
        bits.append(palm_map[struct["palm_direction"]])

    # Summarize visible extended vs curled/folded fingers cleanly
    f_names = ("thumb", "index", "middle", "ring", "little")
    ext = [f for f in f_names if struct.get(f) == "extended"]
    curled = [f for f in f_names if struct.get(f) in ("curved", "folded", "tucked")]
    if len(ext) == 5:
        bits.append("all fingers extended")
    elif ext and len(ext) <= 3:
        bits.append(f"{' and '.join(ext)} finger{'s' if len(ext)>1 else ''} extended")
        if curled:
            bits.append("remaining visible fingers curled inward")
    elif len(curled) >= 4:
        bits.append("fingers naturally curled")

    if struct.get("contact") in contact_map:
        bits.append(contact_map[struct["contact"]])
    if struct.get("occlusion") in ("partial_self", "partial_body_or_sleeve", "partial_foreground"):
        bits.append("partially occluded")

    if bits:
        return f"{loc}, {', '.join(bits)}."
    return f"{loc} naturally."


def compile_pipeline_prompt(
    face_struct: dict[str, str],
    hand_entries: list[dict[str, Any]],
    interaction_nl: str | None,
    use_geom: bool,
) -> str:
    sents = [compile_face_sentence(face_struct)]
    if interaction_nl:
        sents.append(clean_nl_text(interaction_nl, strip_anat=True))
    for he in hand_entries:
        if he.get("covered_by_interaction"):
            continue
        if he.get("struct"):
            sents.append(compile_single_hand_sentence(he["struct"], he.get("geom"), use_geom=use_geom))
        elif he.get("nl"):
            prefix = ""
            if use_geom and he.get("geom"):
                pos = he["geom"]["screen_position"].replace("_", " ")
                prefix = f"At {pos}: "
            sents.append(prefix + clean_nl_text(he["nl"], strip_anat=True))
    out = " ".join(s for s in sents if s).strip()
    return clean_nl_text(out, strip_anat=True)


# --- Main Orchestration ---

def run_token_budget_sweep(
    samples: list[dict[str, Any]],
    gpu: int,
    out_path: Path,
    logs_dir: Path,
) -> dict[str, Any]:
    """Test --image-min-tokens in [1024, 512, 256] on val_16 local Face F2 (F4 JSON) + primary Hand H2 (H3 JSON)."""
    sweep_results: dict[str, Any] = {}
    for min_tok in (1024, 512, 256):
        port = pick_free_port(18960)
        vram_before = gpu_mem_used_gb(gpu)
        proc, log_f, load_s = start_q4km_server(port, logs_dir / f"llama_sweep_{min_tok}.log", gpu, image_min_tokens=min_tok)
        vram_resident = gpu_mem_used_gb(gpu)
        peak_vram = vram_resident
        try:
            endpoint = f"http://127.0.0.1:{port}/v1"
            model_id = http_json(f"{endpoint}/models")["data"][0]["id"]
            face_rows = []
            hand_rows = []
            for s in samples:
                pid = s["pair_id"]
                f_res = call_vlm(endpoint, model_id, [Path(s["face_f2"]["path"])], PROMPT_FACE_JSON, schema=FACE_SCHEMA, gpu_monitor_idx=gpu)
                peak_vram = max(peak_vram, f_res["peak_vram_gb"])
                face_rows.append({"pair_id": pid, **f_res})

                # Primary reliable hand
                rel_hands = [h for h in s["hands"] if not h["quality"]["suspected_false_crop"]]
                if rel_hands:
                    h0 = rel_hands[0]
                    h_res = call_vlm(endpoint, model_id, [Path(h0["h2"]["path"])], PROMPT_HAND_JSON, schema=HAND_SCHEMA, gpu_monitor_idx=gpu)
                    peak_vram = max(peak_vram, h_res["peak_vram_gb"])
                    hand_rows.append({"pair_id": pid, "hand_id": h0["hand_id"], **h_res})

            sweep_results[str(min_tok)] = {
                "image_min_tokens": min_tok,
                "load_s": load_s,
                "vram_before_gb": vram_before,
                "vram_resident_gb": vram_resident,
                "vram_peak_gb": peak_vram,
                "vram_delta_resident_gb": round(vram_resident - vram_before, 3),
                "vram_delta_peak_gb": round(peak_vram - vram_before, 3),
                "face_rows": face_rows,
                "hand_rows": hand_rows,
            }
            f_avg_s = sum(r["seconds_total"] for r in face_rows) / len(face_rows)
            f_avg_pt = sum(r["prompt_tokens"] or 0 for r in face_rows) / len(face_rows)
            h_avg_s = sum(r["seconds_total"] for r in hand_rows) / len(hand_rows)
            h_avg_pt = sum(r["prompt_tokens"] or 0 for r in hand_rows) / len(hand_rows)
            print(
                f"[SWEEP min_tok={min_tok}] face: {f_avg_s:.2f}s / {f_avg_pt:.0f}pt | hand: {h_avg_s:.2f}s / {h_avg_pt:.0f}pt | vram_delta={vram_resident-vram_before:.2f}GB",
                flush=True,
            )
        finally:
            stop_server(proc, log_f)
            time.sleep(2.0)

    atomic_write(out_path, json.dumps(sweep_results, ensure_ascii=False, indent=2) + "\n")
    return sweep_results


def load_verified_upstream(samples: list[dict[str, Any]], exp_root: Path) -> dict[str, Any]:
    """Load & SHA256-verify F0/H0 (pe.jsonl), G0 (glimmer.jsonl), Q0 (R1), Q1 (R2)."""
    sha_by_pid = {s["pair_id"]: s["target_sha256"] for s in samples}

    def read_jsonl(path: Path) -> dict[str, dict]:
        out = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            pid = r["pair"]
            if r["sha256"] != sha_by_pid[pid] or r["finish"] != "stop":
                raise ValueError(f"Upstream verification failed: {path} {pid}")
            r["parsed"] = json.loads(r["raw"])
            out[pid] = r
        assert set(out.keys()) == set(sha_by_pid.keys())
        return out

    pe_path = exp_root / "data/upstream/pe.jsonl"
    gl_path = exp_root / "data/upstream/glimmer.jsonl"
    if not pe_path.is_file():
        pe_path = UPSTREAM_EXP_ROOT / "report/pe.jsonl"
    if not gl_path.is_file():
        gl_path = UPSTREAM_EXP_ROOT / "report/glimmer.jsonl"
    pe_map = read_jsonl(pe_path)
    gl_map = read_jsonl(gl_path)

    def read_q_dir(subdir: str) -> dict[str, dict]:
        out = {}
        for pid, sha in sha_by_pid.items():
            pdir = UPSTREAM_EXP_ROOT / "prompts" / subdir / pid
            desc = (pdir / "action_description.txt").read_text(encoding="utf-8").strip()
            meta = json.loads((pdir / "prompt_meta.json").read_text(encoding="utf-8"))
            if meta.get("target_sha256") != sha:
                raise ValueError(f"SHA mismatch in {subdir}/{pid}")
            out[pid] = {"pair_id": pid, "text": desc, "meta": meta}
        return out

    q0_map = read_q_dir("R1_整图重写")
    q1_map = read_q_dir("R2_局部增强重写")
    return {"pe": pe_map, "glimmer": gl_map, "q0": q0_map, "q1": q1_map}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-root", type=Path, default=SERVER_EXP_ROOT)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--glimmer-port", type=int, default=18302)
    ap.add_argument("--skip-sweep", action="store_true")
    args = ap.parse_args()

    exp_root: Path = args.exp_root
    res_dir = exp_root / "output/results"
    logs_dir = exp_root / "logs"
    res_dir.mkdir(parents=True, exist_ok=True)

    stage0 = json.loads((exp_root / "data/stage0_rois_geom.json").read_text(encoding="utf-8"))
    samples: list[dict[str, Any]] = stage0["samples"]
    upstream = load_verified_upstream(samples, exp_root)
    print(f"[UPSTREAM VERIFIED] F0/H0/G0/Q0/Q1 all 16/16 SHA256 verified.", flush=True)

    # Save runtime prompt templates & SHA256s
    prompts_dir = exp_root / "prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)
    template_map = {
        "face_nl_en.txt": PROMPT_FACE_NL,
        "hand_single_nl_en.txt": PROMPT_HAND_SINGLE_NL,
        "hand_interaction_nl_en.txt": PROMPT_HAND_INTERACTION_NL,
        "face_json_en.txt": PROMPT_FACE_JSON,
        "face_f5_json_en.txt": PROMPT_FACE_F5_JSON,
        "hand_json_en.txt": PROMPT_HAND_JSON,
    }
    for fname, content in template_map.items():
        atomic_write(prompts_dir / fname, content + "\n")
    atomic_write(prompts_dir / "face_schema.json", json.dumps(FACE_SCHEMA, indent=2) + "\n")
    atomic_write(prompts_dir / "hand_schema.json", json.dumps(HAND_SCHEMA, indent=2) + "\n")

    # --- Start ONE shared Q4_K_M llama-server instance on GPU 0 ---
    q4_port = pick_free_port(18950)
    vram_before = gpu_mem_used_gb(args.gpu)
    proc, log_f, q4_load_s = start_q4km_server(q4_port, logs_dir / "llama_stage1_q4km.log", args.gpu, image_min_tokens=1024)
    vram_resident = gpu_mem_used_gb(args.gpu)
    peak_vram = vram_resident

    try:
        q4_ep = f"http://127.0.0.1:{q4_port}/v1"
        q4_model = http_json(f"{q4_ep}/models")["data"][0]["id"]

        # =====================================================================
        # GROUP 1: FACE ABLATION (F0 - F5)
        # =====================================================================
        print("\n=== GROUP 1: FACE RECOGNITION (F1, F2, F3, F4, F5) ===", flush=True)
        face_results: dict[str, dict[str, Any]] = {g: {} for g in ("F0", "F1", "F2", "F3", "F4", "F5")}
        for idx, s in enumerate(samples, start=1):
            pid, sid = s["pair_id"], s["short_id"]
            t_path = Path(s["target_path"])
            f1_path = Path(s["face_f1"]["path"])
            f2_path = Path(s["face_f2"]["path"])

            # F0: verified reuse
            pe_r = upstream["pe"][pid]
            face_results["F0"][pid] = {
                "pair_id": pid,
                "reused_from": "pe.jsonl",
                "raw": pe_r["raw"],
                "parsed": {k: v for k, v in pe_r["parsed"].items() if k != "hands"},
                "seconds_total": pe_r["seconds"],
                "prompt_tokens": (pe_r.get("usage") or {}).get("prompt_tokens"),
                "completion_tokens": (pe_r.get("usage") or {}).get("completion_tokens"),
                "retries": 0,
            }

            # F1: 1.3x NL
            r_f1 = call_vlm(q4_ep, q4_model, [f1_path], PROMPT_FACE_NL, schema=None, gpu_monitor_idx=args.gpu)
            # F2: 1.8x NL
            r_f2 = call_vlm(q4_ep, q4_model, [f2_path], PROMPT_FACE_NL, schema=None, gpu_monitor_idx=args.gpu)
            # F3: 1.3x JSON
            r_f3 = call_vlm(q4_ep, q4_model, [f1_path], PROMPT_FACE_JSON, schema=FACE_SCHEMA, gpu_monitor_idx=args.gpu)
            # F4: 1.8x JSON
            r_f4 = call_vlm(q4_ep, q4_model, [f2_path], PROMPT_FACE_JSON, schema=FACE_SCHEMA, gpu_monitor_idx=args.gpu)
            # F5: Full image + 1.8x Head ROI JSON (preserves global pitch/turn + close-up eyes/lips/teeth)
            r_f5 = call_vlm(q4_ep, q4_model, [t_path, f2_path], PROMPT_FACE_F5_JSON, schema=FACE_SCHEMA, gpu_monitor_idx=args.gpu)

            for gname, rr in (("F1", r_f1), ("F2", r_f2), ("F3", r_f3), ("F4", r_f4), ("F5", r_f5)):
                peak_vram = max(peak_vram, rr["peak_vram_gb"])
                face_results[gname][pid] = {"pair_id": pid, **rr}

            p3 = r_f3["parsed"] or {}
            p4 = r_f4["parsed"] or {}
            p5 = r_f5["parsed"] or {}
            print(
                f"[FACE {idx:02d}/16 {sid}] "
                f"F3(1.3J):t={p3.get('teeth')}/l={p3.get('lips')}/e={p3.get('eye_image_left')},{p3.get('eye_image_right')} | "
                f"F4(1.8J):t={p4.get('teeth')}/l={p4.get('lips')}/p={p4.get('head_pitch')} | "
                f"F5(Full+1.8J):t={p5.get('teeth')}/l={p5.get('lips')}/p={p5.get('head_pitch')} "
                f"({r_f1['seconds_total']:.1f}/{r_f2['seconds_total']:.1f}/{r_f3['seconds_total']:.1f}/{r_f4['seconds_total']:.1f}/{r_f5['seconds_total']:.1f}s)",
                flush=True,
            )

        atomic_write(res_dir / "face_F0_F5.json", json.dumps(face_results, ensure_ascii=False, indent=2) + "\n")

        # =====================================================================
        # GROUP 2: HAND ABLATION (H0 - H5)
        # =====================================================================
        print("\n=== GROUP 2: HAND RECOGNITION (H1, H2, H3, H4, H5_json, H5_nl) ===", flush=True)
        hand_results: dict[str, dict[str, Any]] = {g: {} for g in ("H0", "H1", "H2", "H3", "H4", "H5_json", "H5_nl")}
        for idx, s in enumerate(samples, start=1):
            pid, sid = s["pair_id"], s["short_id"]
            gg = s["global_geom"]

            # H0: verified reuse from pe.jsonl
            pe_r = upstream["pe"][pid]
            hand_results["H0"][pid] = {
                "pair_id": pid,
                "reused_from": "pe.jsonl",
                "raw": pe_r["parsed"]["hands"],
                "cleaned": pe_r["parsed"]["hands"],
                "seconds_total": pe_r["seconds"],
                "prompt_tokens": (pe_r.get("usage") or {}).get("prompt_tokens"),
                "completion_tokens": (pe_r.get("usage") or {}).get("completion_tokens"),
                "retries": 0,
            }

            h1_list, h2_list, h3_list, h5j_list, h5n_list = [], [], [], [], []
            for h in s["hands"]:
                hid = h["hand_id"]
                p_h1 = Path(h["h1"]["path"])
                p_h2 = Path(h["h2"]["path"])
                geom_ctx = build_hand_geom_context(h, gg)

                r_h1 = call_vlm(q4_ep, q4_model, [p_h1], PROMPT_HAND_SINGLE_NL, schema=None, gpu_monitor_idx=args.gpu)
                r_h2 = call_vlm(q4_ep, q4_model, [p_h2], PROMPT_HAND_SINGLE_NL, schema=None, gpu_monitor_idx=args.gpu)
                r_h3 = call_vlm(q4_ep, q4_model, [p_h2], PROMPT_HAND_JSON, schema=HAND_SCHEMA, gpu_monitor_idx=args.gpu)
                r_h5j = call_vlm(q4_ep, q4_model, [p_h2], PROMPT_HAND_JSON + "\n\n" + geom_ctx, schema=HAND_SCHEMA, gpu_monitor_idx=args.gpu)
                r_h5n = call_vlm(q4_ep, q4_model, [p_h2], PROMPT_HAND_SINGLE_NL + "\n\n" + geom_ctx, schema=None, gpu_monitor_idx=args.gpu)

                for rr in (r_h1, r_h2, r_h3, r_h5j, r_h5n):
                    peak_vram = max(peak_vram, rr["peak_vram_gb"])
                base_meta = {"hand_id": hid, "quality_tier": h["quality"]["tier"], "geom": h["geom"]}
                h1_list.append({**base_meta, **r_h1})
                h2_list.append({**base_meta, **r_h2})
                h3_list.append({**base_meta, **r_h3})
                h5j_list.append({**base_meta, **r_h5j})
                h5n_list.append({**base_meta, **r_h5n})

            hand_results["H1"][pid] = {"pair_id": pid, "hands": h1_list}
            hand_results["H2"][pid] = {"pair_id": pid, "hands": h2_list}
            hand_results["H3"][pid] = {"pair_id": pid, "hands": h3_list}
            hand_results["H5_json"][pid] = {"pair_id": pid, "hands": h5j_list}
            hand_results["H5_nl"][pid] = {"pair_id": pid, "hands": h5n_list}

            # H4: Interaction ROI (only on samples with H3 interaction crop)
            h3_crop = s["h3_interaction"]
            if h3_crop is not None:
                # Include compact geometry context for interaction crop too? Keep H4 pure visual NL per §7,
                # and also run H4_geom for Q4!
                r_h4 = call_vlm(q4_ep, q4_model, [Path(h3_crop["path"])], PROMPT_HAND_INTERACTION_NL, schema=None, gpu_monitor_idx=args.gpu)
                peak_vram = max(peak_vram, r_h4["peak_vram_gb"])
                hand_results["H4"][pid] = {
                    "pair_id": pid,
                    "kind": h3_crop["kind"],
                    "involved_hand_ids": h3_crop["involved_hand_ids"],
                    "roi_path": h3_crop["path"],
                    **r_h4,
                }
            else:
                hand_results["H4"][pid] = None

            print(
                f"[HAND {idx:02d}/16 {sid}] n_hands={len(s['hands'])} "
                f"H3_gestures={[x['parsed']['gesture'] for x in h3_list if x['parsed']]} "
                f"H5J_gestures={[x['parsed']['gesture'] for x in h5j_list if x['parsed']]} "
                f"H4={'yes(' + h3_crop['kind'] + ')' if h3_crop else 'none'}",
                flush=True,
            )

        atomic_write(res_dir / "hand_H0_H5.json", json.dumps(hand_results, ensure_ascii=False, indent=2) + "\n")

        # =====================================================================
        # GROUP 3: FULL PIPELINE COMPARISON (Q0 - Q4, G0, G1)
        # =====================================================================
        print("\n=== GROUP 3: FULL PIPELINE (Q2, Q3, Q4 + Content-SHA Cache + Glimmer G1) ===", flush=True)
        pipeline_results: dict[str, dict[str, Any]] = {g: {} for g in ("Q0", "Q1", "Q2", "Q3", "Q4", "G0", "G1")}

        # Connect to existing Glimmer 30B server on port 18302 for G1
        gl_ep = f"http://127.0.0.1:{args.glimmer_port}/v1"
        gl_model = http_json(f"{gl_ep}/models")["data"][0]["id"]
        assert gl_model == "glimmer", f"Expected glimmer on port {args.glimmer_port}, got {gl_model}"
        print(f"[GLIMMER READY] alias={gl_model} port={args.glimmer_port}", flush=True)

        q4_sha_cache: dict[str, dict[str, Any]] = {}

        for idx, s in enumerate(samples, start=1):
            pid, sid = s["pair_id"], s["short_id"]
            t_sha = s["target_sha256"]
            gg = s["global_geom"]
            rp = s["routing_plan_q4"]

            # Q0 & Q1: verified historical R1/R2 reuse
            pipeline_results["Q0"][pid] = {
                "pair_id": pid,
                "reused_from": "R1_整图重写",
                "final_prompt": upstream["q0"][pid]["text"],
                "seconds_total": upstream["q0"][pid]["meta"]["seconds_total"],
                "calls": 1,
                "retries": upstream["q0"][pid]["meta"]["n_attempts"] - 1,
                "prompt_tokens": None,
                "completion_tokens": None,
            }
            pipeline_results["Q1"][pid] = {
                "pair_id": pid,
                "reused_from": "R2_局部增强重写",
                "final_prompt": upstream["q1"][pid]["text"],
                "seconds_total": upstream["q1"][pid]["meta"]["seconds_total"],
                "calls": 1,
                "retries": upstream["q1"][pid]["meta"]["n_attempts"] - 1,
                "prompt_tokens": None,
                "completion_tokens": None,
            }

            # G0: verified historical Glimmer full-image reuse
            g0_r = upstream["glimmer"][pid]
            g0_p = g0_r["parsed"]
            g0_face_compat = {
                "head_turn": "image_left" if g0_p["turn"] == "left" else ("image_right" if g0_p["turn"] == "right" else g0_p["turn"]),
                "head_pitch": g0_p["chin"],
                "head_tilt": "unknown",
                "gaze": "image_left" if g0_p["gaze"] == "left" else ("image_right" if g0_p["gaze"] == "right" else g0_p["gaze"]),
                "eye_image_left": "closed" if g0_p["eyes"] == "wink_left" else ("open" if g0_p["eyes"] == "wink_right" else g0_p["eyes"]),
                "eye_image_right": "closed" if g0_p["eyes"] == "wink_right" else ("open" if g0_p["eyes"] == "wink_left" else g0_p["eyes"]),
                "eyebrows": "unknown",
                "lips": "wide_open" if g0_p["lips"] == "wide" else g0_p["lips"],
                "mouth_corners": "unknown",
                "teeth": g0_p["teeth"],
                "expression": g0_p["expression"],
            }
            g0_compiled = compile_face_sentence(g0_face_compat) + " " + clean_nl_text(g0_p["hands"], strip_anat=False)
            pipeline_results["G0"][pid] = {
                "pair_id": pid,
                "reused_from": "glimmer.jsonl",
                "raw": g0_r["raw"],
                "parsed": g0_p,
                "final_prompt": g0_compiled.strip(),
                "seconds_total": g0_r["seconds"],
                "calls": 1,
                "retries": 0,
                "prompt_tokens": (g0_r.get("usage") or {}).get("prompt_tokens"),
                "completion_tokens": (g0_r.get("usage") or {}).get("completion_tokens"),
            }

            # Q2: Split independent rewrite (Face F4 1.8x JSON + ALL detected hands H3 2.2x JSON, NO geometry assist)
            f4_r = face_results["F4"][pid]
            h3_rs = hand_results["H3"][pid]["hands"]
            q2_hands = [{"hand_id": x["hand_id"], "struct": x["parsed"], "geom": None, "quality_tier": x["quality_tier"]} for x in h3_rs]
            q2_prompt = compile_pipeline_prompt(f4_r["parsed"], q2_hands, interaction_nl=None, use_geom=False)
            pipeline_results["Q2"][pid] = {
                "pair_id": pid,
                "face_source": "F4_1.8x_json",
                "hand_source": "H3_2.2x_json_all_hands",
                "face_struct": f4_r["parsed"],
                "hand_structs": [x["parsed"] for x in h3_rs],
                "final_prompt": q2_prompt,
                "calls": 1 + len(h3_rs),
                "seconds_total": round(f4_r["seconds_total"] + sum(x["seconds_total"] for x in h3_rs), 3),
                "prompt_tokens": (f4_r["prompt_tokens"] or 0) + sum((x["prompt_tokens"] or 0) for x in h3_rs),
                "completion_tokens": (f4_r["completion_tokens"] or 0) + sum((x["completion_tokens"] or 0) for x in h3_rs),
                "retries": f4_r["retries"] + sum(x["retries"] for x in h3_rs),
            }

            # Q3: Split rewrite + SDPose geometry assist (Face F5 Full+1.8x JSON + ALL detected hands H5_json + consistency check)
            f5_r = face_results["F5"][pid]
            h5_rs = hand_results["H5_json"][pid]["hands"]
            q3_hands_in = [{"hand_id": x["hand_id"], "struct": x["parsed"], "geom": x["geom"], "quality_tier": x["quality_tier"]} for x in h5_rs]
            q3_face_ok, q3_hands_ok, q3_cons = check_and_reconcile_consistency(f5_r["parsed"], q3_hands_in, gg)
            q3_prompt = compile_pipeline_prompt(q3_face_ok, q3_hands_ok, interaction_nl=None, use_geom=True)
            pipeline_results["Q3"][pid] = {
                "pair_id": pid,
                "face_source": "F5_full_plus_1.8x_json",
                "hand_source": "H5_json_all_hands_with_geom",
                "face_struct": q3_face_ok,
                "hand_structs": [x["struct"] for x in q3_hands_ok],
                "consistency": q3_cons,
                "final_prompt": q3_prompt,
                "calls": 1 + len(h5_rs),
                "seconds_total": round(f5_r["seconds_total"] + sum(x["seconds_total"] for x in h5_rs), 3),
                "prompt_tokens": (f5_r["prompt_tokens"] or 0) + sum((x["prompt_tokens"] or 0) for x in h5_rs),
                "completion_tokens": (f5_r["completion_tokens"] or 0) + sum((x["completion_tokens"] or 0) for x in h5_rs),
                "retries": f5_r["retries"] + sum(x["retries"] for x in h5_rs),
            }

            # Q4: Split + SDPose geometry + ON-DEMAND ROUTING + Content-SHA cache + Consistency check
            # Uses F5 (Full + 1.8x Face JSON) + planned hand calls (skips suspected false crops, merges H3 interaction!)
            if t_sha in q4_sha_cache:
                q4_rec = dict(q4_sha_cache[t_sha], pair_id=pid, cache_hit=True)
            else:
                q4_calls_count = 1  # Face F5
                q4_sec = f5_r["seconds_total"]
                q4_pt = f5_r["prompt_tokens"] or 0
                q4_ct = f5_r["completion_tokens"] or 0
                q4_ret = f5_r["retries"]

                inter_nl = None
                covered_ids: set[int] = set()
                q4_hand_entries: list[dict[str, Any]] = []

                for hc in rp["hand_calls"]:
                    if hc["call_type"] == "h3_interaction":
                        # Fresh geometry-grounded interaction NL call on H3 crop
                        h3_geom_note = (
                            f"\n\nVERIFIED 2D POSE CONTEXT: interaction type={hc['kind']}, "
                            f"hands_close={gg['hands_close']}, bystander_risk={gg['bystander_risk']}. "
                            "Describe ONLY the single main subject's clearly visible hands and face contact in viewer coordinates (image left/right); "
                            "omit any unseen/sleeved fingers, objects, clothing, or background."
                        )
                        r_inter = call_vlm(
                            q4_ep, q4_model, [Path(hc["roi_path"])],
                            PROMPT_HAND_INTERACTION_NL + h3_geom_note, schema=None, gpu_monitor_idx=args.gpu,
                        )
                        peak_vram = max(peak_vram, r_inter["peak_vram_gb"])
                        inter_nl = r_inter["cleaned"]
                        covered_ids.update(hc["hand_ids"])
                        q4_calls_count += 1
                        q4_sec += r_inter["seconds_total"]
                        q4_pt += r_inter["prompt_tokens"] or 0
                        q4_ct += r_inter["completion_tokens"] or 0
                        q4_ret += r_inter["retries"]
                    else:
                        hid = hc["hand_ids"][0]
                        h5_match = next(x for x in h5_rs if x["hand_id"] == hid)
                        q4_hand_entries.append({
                            "hand_id": hid,
                            "struct": h5_match["parsed"],
                            "geom": h5_match["geom"],
                            "quality_tier": h5_match["quality_tier"],
                            "covered_by_interaction": False,
                        })
                        q4_calls_count += 1
                        q4_sec += h5_match["seconds_total"]
                        q4_pt += h5_match["prompt_tokens"] or 0
                        q4_ct += h5_match["completion_tokens"] or 0
                        q4_ret += h5_match["retries"]

                # Also record skipped false hand crops cleanly in metadata (zero calls spent!)
                q4_face_ok, q4_hands_ok, q4_cons = check_and_reconcile_consistency(f5_r["parsed"], q4_hand_entries, gg)
                q4_prompt = compile_pipeline_prompt(q4_face_ok, q4_hands_ok, interaction_nl=inter_nl, use_geom=True)
                q4_rec = {
                    "pair_id": pid,
                    "target_sha256": t_sha,
                    "cache_hit": False,
                    "scenario": rp["scenario"],
                    "skipped_false_hand_ids": gg["skipped_false_hand_ids"],
                    "face_struct": q4_face_ok,
                    "hand_structs": [x["struct"] for x in q4_hands_ok],
                    "interaction_nl": inter_nl,
                    "consistency": q4_cons,
                    "final_prompt": q4_prompt,
                    "calls": q4_calls_count,
                    "seconds_total": round(q4_sec, 3),
                    "prompt_tokens": q4_pt,
                    "completion_tokens": q4_ct,
                    "retries": q4_ret,
                }
                q4_sha_cache[t_sha] = q4_rec
            pipeline_results["Q4"][pid] = q4_rec

            # G1: Glimmer 30B with IDENTICAL local ROI inputs & routing as Q4!
            t_path = Path(s["target_path"])
            f2_path = Path(s["face_f2"]["path"])
            gl_face = call_vlm(gl_ep, gl_model, [t_path, f2_path], PROMPT_FACE_F5_JSON, schema=FACE_SCHEMA, is_glimmer=True)
            g1_calls = 1
            g1_sec = gl_face["seconds_total"]
            g1_pt = gl_face["prompt_tokens"] or 0
            g1_ct = gl_face["completion_tokens"] or 0
            g1_ret = gl_face["retries"]
            g1_inter_nl = None
            g1_hand_entries = []

            for hc in rp["hand_calls"]:
                if hc["call_type"] == "h3_interaction":
                    h3_geom_note = (
                        f"\n\nVERIFIED 2D POSE CONTEXT: interaction type={hc['kind']}, "
                        f"hands_close={gg['hands_close']}, bystander_risk={gg['bystander_risk']}. "
                        "Describe ONLY the single main subject's clearly visible hands and face contact in viewer coordinates (image left/right); "
                        "omit any unseen/sleeved fingers, objects, clothing, or background."
                    )
                    gl_inter = call_vlm(
                        gl_ep, gl_model, [Path(hc["roi_path"])],
                        PROMPT_HAND_INTERACTION_NL + h3_geom_note, schema=None, is_glimmer=True,
                    )
                    g1_inter_nl = gl_inter["cleaned"]
                    g1_calls += 1
                    g1_sec += gl_inter["seconds_total"]
                    g1_pt += gl_inter["prompt_tokens"] or 0
                    g1_ct += gl_inter["completion_tokens"] or 0
                    g1_ret += gl_inter["retries"]
                else:
                    hid = hc["hand_ids"][0]
                    h_obj = next(h for h in s["hands"] if h["hand_id"] == hid)
                    geom_ctx = build_hand_geom_context(h_obj, gg)
                    gl_h = call_vlm(
                        gl_ep, gl_model, [Path(hc["roi_path"])],
                        PROMPT_HAND_JSON + "\n\n" + geom_ctx, schema=HAND_SCHEMA, is_glimmer=True,
                    )
                    g1_hand_entries.append({
                        "hand_id": hid,
                        "struct": gl_h["parsed"],
                        "geom": h_obj["geom"],
                        "quality_tier": h_obj["quality"]["tier"],
                        "covered_by_interaction": False,
                    })
                    g1_calls += 1
                    g1_sec += gl_h["seconds_total"]
                    g1_pt += gl_h["prompt_tokens"] or 0
                    g1_ct += gl_h["completion_tokens"] or 0
                    g1_ret += gl_h["retries"]

            g1_face_ok, g1_hands_ok, g1_cons = check_and_reconcile_consistency(gl_face["parsed"], g1_hand_entries, gg)
            g1_prompt = compile_pipeline_prompt(g1_face_ok, g1_hands_ok, interaction_nl=g1_inter_nl, use_geom=True)
            pipeline_results["G1"][pid] = {
                "pair_id": pid,
                "scenario": rp["scenario"],
                "face_struct": g1_face_ok,
                "face_raw": gl_face["raw"],
                "hand_structs": [x["struct"] for x in g1_hands_ok],
                "interaction_nl": g1_inter_nl,
                "consistency": g1_cons,
                "final_prompt": g1_prompt,
                "calls": g1_calls,
                "seconds_total": round(g1_sec, 3),
                "prompt_tokens": g1_pt,
                "completion_tokens": g1_ct,
                "retries": g1_ret,
            }

            print(
                f"[PIPE {idx:02d}/16 {sid}] Q4: {q4_rec['calls']} calls / {q4_rec['seconds_total']:.2f}s (esc={q4_rec['consistency']['needs_glimmer_review']}) | "
                f"G1: {g1_calls} calls / {g1_sec:.2f}s",
                flush=True,
            )

        atomic_write(res_dir / "pipeline_Q0_Q4_G0_G1.json", json.dumps(pipeline_results, ensure_ascii=False, indent=2) + "\n")

        runtime_cost = {
            "gpu_index": args.gpu,
            "q4km_load_s": q4_load_s,
            "vram_before_gb": vram_before,
            "vram_resident_gb": vram_resident,
            "vram_peak_gb": peak_vram,
            "vram_q4km_resident_delta_gb": round(vram_resident - vram_before, 3),
            "vram_q4km_peak_delta_gb": round(peak_vram - vram_before, 3),
            "glimmer_port": args.glimmer_port,
            "glimmer_model_size_gb": 31.65,
            "content_sha_cache_demo": {
                "unique_targets": len(q4_sha_cache),
                "total_pairs": len(samples),
            },
        }
        atomic_write(res_dir / "runtime_cost_main.json", json.dumps(runtime_cost, ensure_ascii=False, indent=2) + "\n")
    finally:
        stop_server(proc, log_f)
        time.sleep(2.0)

    # =====================================================================
    # VISUAL TOKEN BUDGET SWEEP (--image-min-tokens: 1024 vs 512 vs 256)
    # =====================================================================
    if not args.skip_sweep:
        print("\n=== VISUAL TOKEN BUDGET SWEEP (1024 vs 512 vs 256) ===", flush=True)
        run_token_budget_sweep(samples, args.gpu, res_dir / "token_budget_sweep.json", logs_dir)

    print("\nSTAGE1_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
