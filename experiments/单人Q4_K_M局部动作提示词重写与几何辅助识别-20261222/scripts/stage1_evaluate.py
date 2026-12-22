#!/usr/bin/env python3
"""Stage 1 Comprehensive Quantitative Evaluation, Error Case Mining & Translation Export."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from statistics import mean, median
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RES = ROOT / "output/results"
EVAL = ROOT / "output/eval"
UPSTREAM_AUDIT = ROOT.parent / "原生Qwen高清人脸参考与单人提示词重写消融-20261222/report/stage0_prompt_audit.json"

# --- Strict Text Quality Dictionaries (§10) ---
CLOTHING_BG_RE = re.compile(
    r"\b(?:coat|jacket|sweater|shirt|dress|skirt|jeans|pants|trousers|sleeve|sleeves|cuff|cuffs|hoodie|blazer|collar|garment|clothing|fabric|tulle|lace|fleece|knit|denim|"
    r"beanie|hat|cap|scarf|glove|gloves|"
    r"background|sky|forest|tree|trees|trunk|bark|grass|lake|water|dock|street|building|brick|sunlight|outdoor|indoor|foliage|floor|wall|railing|ledge)\b",
    re.I,
)
APPEARANCE_ID_RE = re.compile(
    r"\b(?:woman|man|girl|boy|lady|gentleman|female|male|young|older|elderly|\bshe\b|\bhe\b|\bher\b|\bhis\b|"
    r"long\s+hair|dark\s+hair|black\s+hair|brown\s+hair|hair\s+bow|bangs|ponytail|manicured\s+nails|pale\s+skin|fair\s+skin)\b",
    re.I,
)
PROP_OBJ_RE = re.compile(
    r"\b(?:cup|tumbler|canister|flashlight|straw|device|metal\s+rod|handle|bouquet|flower|flowers|stem|stems|"
    r"leaf|leaves|ginkgo|maple|branch|seagull|bird|book|pages|spine|bracelet|ring|earring|earrings|bag|strap|clip|butterfly\s+clip|easel|scooter|bench)\b",
    re.I,
)
ANAT_LR_RE = re.compile(r"\b(?:left|right)\s+(?:hand|arm|wrist|forearm|leg)\b", re.I)
META_LEAK_RE = re.compile(r"\b(?:close-?up\s+crops?|in\s+this\s+crop|in\s+the\s+crop|image\s+[1234]|original\s+photo|keep\s+(?:all|every)\s+other)\b", re.I)


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(s[int(k)], 3)
    return round(s[f] * (c - k) + s[c] * (k - f), 3)


def parse_face_nl(text: str) -> dict[str, str]:
    """Extract normalized facial action fields from natural language output for quantitative comparison."""
    t = text.lower()
    # Teeth: check explicit negation FIRST, then explicit positive visibility
    neg_teeth = bool(re.search(
        r"\b(?:no\s+teeth(?:\s+(?:are\s+)?(?:visible|showing))?|teeth\s+(?:are\s+)?(?:not\s+visible|hidden|covered|not\s+showing)|"
        r"without\s+(?:showing\s+)?(?:any\s+)?teeth|showing\s+no\s+teeth)\b",
        t,
    ))
    pos_teeth = bool(re.search(
        r"(?<!no\s)(?<!not\s)\b(?:(?:upper\s+|lower\s+|distinct\s+|slight\s+)?teeth\s+(?:are\s+)?(?:clearly\s+|slightly\s+|partially\s+|faintly\s+)?(?:visible|showing|exposed)|"
        r"(?:revealing|exposing|showing)\s+(?:distinct\s+|slight\s+|the\s+)?(?:upper\s+)?teeth|toothy\s+smile)\b",
        t,
    ))
    if pos_teeth and not neg_teeth:
        teeth = "visible"
    elif neg_teeth:
        teeth = "hidden"
    elif re.search(r"\b(?:closed-?lip\s+smile|lips\s+(?:are\s+|remain\s+)?(?:gently\s+|firmly\s+|softly\s+)?(?:closed|sealed|pressed\s+together))\b", t):
        teeth = "hidden"
    else:
        teeth = "unknown"

    # Lips
    if re.search(r"\b(?:wide\s+open|mouth\s+open\s+wide|open-?mouth\s+laugh)\b", t):
        lips = "wide_open"
    elif re.search(r"\b(?:slightly\s+parted|barely\s+parted|slightly\s+open|softly\s+parted)\b", t):
        lips = "slightly_parted"
    elif re.search(r"\b(?:lips\s+(?:are\s+)?parted|parted\s+lips|mouth\s+(?:is\s+)?open|open-?mouth|open\s+toothy\s+smile|open\s+smile)\b", t):
        lips = "parted"
    elif re.search(r"\b(?:closed-?lip|lips\s+(?:are\s+|remain\s+|stay\s+)?(?:gently\s+|softly\s+|firmly\s+|lightly\s+)?(?:closed|sealed|together|pressed\s+together)|closed\s+mouth|closed-?mouth)\b", t):
        lips = "closed"
    else:
        lips = "unknown"

    # Eyes (careful: "neither narrowed nor widened" is NOT narrowed!)
    t_no_neither = re.sub(r"\bneither\s+[^.,;]+", "", t)
    if re.search(r"\bwink(?:ing|s)?\b", t_no_neither) and not re.search(r"\bno\s+wink", t_no_neither):
        eyes = "wink"
    elif re.search(r"\b(?:both\s+eyes\s+(?:are\s+)?(?:tightly\s+|gently\s+)?closed|eyes\s+(?:are\s+)?(?:tightly\s+|gently\s+)?closed|eyes\s+shut)\b", t_no_neither):
        eyes = "closed"
    elif re.search(r"\b(?:narrowed\s+into|squint(?:ing|ed|s)?|crescent)\b", t_no_neither):
        eyes = "narrowed"
    elif re.search(r"\b(?:eyes?\s+(?:are\s+|is\s+|remain\s+)?(?:wide\s+|fully\s+|softly\s+)?open|open\s+eyes?|soft,\s+relaxed\s+openness|eyelids\s+are\s+half-lowered)\b", t_no_neither):
        eyes = "open"
    else:
        eyes = "unknown"

    # Expression
    if re.search(r"\bopen-?mouth\s+laugh|\blaugh(?:ing|ter)\b", t) and not re.search(r"rather\s+than[^.,;]*laugh", t):
        expr = "laugh"
    elif re.search(r"\bplayful\b", t):
        expr = "playful"
    elif re.search(r"\b(?:smile|smiling|cheerful|joyful|grin)\b", t) and not re.search(r"\bno\s+smile", t):
        expr = "smile"
    elif re.search(r"\bpout\b", t):
        expr = "pout"
    elif re.search(r"\b(?:neutral|calm|serene|relaxed|composed|thoughtful|pensive|wistful|gentle\s+expression|closed-mouth\s+expression)\b", t):
        expr = "neutral"
    else:
        expr = "unknown"

    # Head turn
    if re.search(r"\b(?:frontal|nearly\s+frontal|facing\s+(?:forward\s+)?toward\s+the\s+camera|faces\s+forward)\b", t):
        turn = "frontal"
    elif re.search(r"\b(?:turned?\s+(?:slightly\s+|strongly\s+)?toward\s+(?:the\s+)?(?:viewer'?s\s+|image\s+)?left|left\s+profile|facing\s+(?:toward\s+)?(?:the\s+)?(?:viewer'?s\s+|image\s+)?left)\b", t):
        turn = "image_left"
    elif re.search(r"\b(?:turned?\s+(?:slightly\s+|strongly\s+)?toward\s+(?:the\s+)?(?:viewer'?s\s+|image\s+)?right|right\s+profile|facing\s+(?:toward\s+)?(?:the\s+)?(?:viewer'?s\s+|image\s+)?right)\b", t):
        turn = "image_right"
    else:
        turn = "unknown"

    # Head pitch
    if re.search(r"\b(?:chin\s+(?:is\s+)?(?:slightly\s+)?(?:lifted|raised)|tilted?\s+(?:slightly\s+)?upward|upward\s+pitch|angled\s+upward|subtle\s+upward\s+pitch)\b", t):
        pitch = "slightly_up"
    elif re.search(r"\b(?:chin\s+(?:is\s+)?(?:slightly\s+)?lowered|tilted?\s+(?:slightly\s+)?downward|downward\s+pitch|head\s+lowered|angled\s+downward)\b", t):
        pitch = "slightly_down"
    elif re.search(r"\b(?:level|upright|neutral\s+pitch|horizontal)\b", t):
        pitch = "level"
    else:
        pitch = "unknown"

    # Gaze
    if re.search(r"\b(?:gaze|looking|gazing|eyes)\b[^.]{0,50}\b(?:camera|viewer|directly\s+forward|straight\s+ahead)\b", t) and not re.search(r"away\s+from\s+the\s+camera|off-camera", t):
        gaze = "camera"
    elif re.search(r"\b(?:upper[- ]left|upward\s+and\s+(?:to\s+the\s+)?(?:viewer'?s\s+)?left|up[- ]left)\b", t):
        gaze = "upper_left"
    elif re.search(r"\b(?:upper[- ]right|upward\s+and\s+(?:to\s+the\s+)?(?:viewer'?s\s+)?right|up[- ]right)\b", t):
        gaze = "upper_right"
    elif re.search(r"\b(?:downward|looking\s+down|gazing\s+down|downcast|lower[- ]left|lower[- ]right|further\s+down)\b", t):
        gaze = "down"
    elif re.search(r"\b(?:gaze|looking|gazing|directed)\b[^.]{0,45}\b(?:viewer'?s\s+left|to\s+the\s+left|image\s+left)\b", t):
        gaze = "image_left"
    elif re.search(r"\b(?:gaze|looking|gazing|directed)\b[^.]{0,45}\b(?:viewer'?s\s+right|to\s+the\s+right|image\s+right)\b", t):
        gaze = "image_right"
    elif re.search(r"\b(?:gaze|looking|gazing|directed)\b[^.]{0,45}\b(?:upward|up)\b", t):
        gaze = "up"
    else:
        gaze = "unknown"

    return {
        "teeth": teeth, "lips": lips, "eyes": eyes, "expression": expr,
        "head_turn": turn, "head_pitch": pitch, "gaze": gaze,
    }


def eval_face_group(group_name: str, group_data: dict[str, dict], gt: dict[str, dict], is_nl: bool = False, is_f0: bool = False) -> dict[str, Any]:
    counts = {k: 0 for k in ("teeth", "lips", "eyes", "wink_ok", "expression", "head_turn", "head_pitch", "gaze")}
    evaluable = {k: 0 for k in counts}
    unk_total = 0
    fields_total = 0
    secs = []
    ptoks = []
    ctoks = []
    pms = []
    gms = []
    retries = 0
    per_pair: dict[str, dict] = {}

    for pid, gts in gt.items():
        r = group_data[pid]
        fg = gts["face"]
        secs.append(r.get("seconds_total") or 0.0)
        if r.get("prompt_tokens") is not None:
            ptoks.append(r["prompt_tokens"])
        if r.get("completion_tokens") is not None:
            ctoks.append(r["completion_tokens"])
        if r.get("prompt_ms") is not None:
            pms.append(r["prompt_ms"])
        if r.get("predicted_ms") is not None:
            gms.append(r["predicted_ms"])
        retries += r.get("retries", 0)

        if is_nl:
            p = parse_face_nl(r["cleaned"])
            n_fields = len(p)
            n_unk = sum(1 for v in p.values() if v == "unknown")
            t_val, l_val, e_val, ex_val, tu_val, pi_val, gz_val = (
                p["teeth"], p["lips"], p["eyes"], p["expression"], p["head_turn"], p["head_pitch"], p["gaze"]
            )
            wink_pred = (e_val == "wink")
        elif is_f0:
            p = r["parsed"]
            n_fields = len(p)
            n_unk = sum(1 for v in p.values() if v == "unknown")
            t_val = p["teeth"]
            l_val = "wide_open" if p["lips"] == "wide" else p["lips"]
            e_val = p["eyes"]
            wink_pred = e_val in ("wink_left", "wink_right")
            ex_val = p["expression"]
            tu_val = "frontal" if p["turn"] == "frontal" else ("image_" + p["turn"] if p["turn"] in ("left", "right") else p["turn"])
            pi_val = p["chin"]
            gz_val = "image_" + p["gaze"] if p["gaze"] in ("left", "right") else p["gaze"]
        else:
            p = r["parsed"]
            n_fields = len(p)
            n_unk = sum(1 for v in p.values() if v == "unknown")
            t_val = p["teeth"]
            l_val = p["lips"]
            el, er = p["eye_image_left"], p["eye_image_right"]
            wink_pred = (el == "closed" and er in ("open", "narrowed")) or (er == "closed" and el in ("open", "narrowed"))
            e_val = el if el == er else (el if el != "unknown" else er)
            ex_val = p["expression"]
            tu_val = p["head_turn"]
            pi_val = p["head_pitch"]
            gz_val = p["gaze"]

        unk_total += n_unk
        fields_total += n_fields

        def pitch_match(v: str, allowed: list[str]) -> bool:
            if v in allowed:
                return True
            if v in ("up", "slightly_up") and any(x in ("up", "slightly_up") for x in allowed):
                return True
            if v in ("down", "slightly_down") and any(x in ("down", "slightly_down") for x in allowed):
                return True
            return False

        def gaze_match(v: str, allowed: list[str]) -> bool:
            if v in allowed:
                return True
            if v == "up" and any(x in ("up", "upper_left", "upper_right") for x in allowed):
                return True
            if v == "down" and any(x in ("down", "lower_left", "lower_right") for x in allowed):
                return True
            return False

        checks = {
            "teeth": (t_val == fg["teeth"]) or (fg["teeth"] == "visible" and t_val == "slightly_visible"),
            "lips": (l_val in fg["lips"]) or (fg["lips"] == ["parted", "wide_open"] and l_val == "slightly_parted"),
            "eyes": (e_val in fg["eyes"]) and not wink_pred,
            "wink_ok": (wink_pred == fg["wink"]),
            "expression": ex_val in fg["expression"],
            "head_turn": tu_val in fg["head_turn"],
            "head_pitch": pitch_match(pi_val, fg["head_pitch"]),
            "gaze": gaze_match(gz_val, fg["gaze"]),
        }
        raw_vals = {
            "teeth": t_val, "lips": l_val, "eyes": e_val, "wink_ok": str(wink_pred),
            "expression": ex_val, "head_turn": tu_val, "head_pitch": pi_val, "gaze": gz_val,
        }
        for k, ok in checks.items():
            if raw_vals[k] != "unknown":
                evaluable[k] += 1
            if ok:
                counts[k] += 1
        per_pair[pid] = {"checks": checks, "vals": raw_vals, "n_unknown": n_unk}

    n = len(gt)
    return {
        "group": group_name,
        "n_samples": n,
        "correct": counts,
        "evaluable_non_unknown": evaluable,
        "accuracy_overall": {k: round(counts[k] / n, 4) for k in counts},
        "accuracy_on_non_unknown": {k: round(counts[k] / max(1, evaluable[k]), 4) for k in counts},
        "unknown_rate": round(unk_total / max(1, fields_total), 4),
        "unknown_fields": unk_total,
        "total_fields": fields_total,
        "mean_sec": round(mean(secs), 3),
        "p50_sec": percentile(secs, 0.5),
        "p95_sec": percentile(secs, 0.95),
        "mean_prompt_tokens": round(mean(ptoks), 1) if ptoks else None,
        "mean_completion_tokens": round(mean(ctoks), 1) if ctoks else None,
        "mean_prompt_ms": round(mean(pms), 1) if pms else None,
        "mean_predicted_ms": round(mean(gms), 1) if gms else None,
        "retry_rate": round(retries / n, 4),
        "per_pair": per_pair,
    }


def eval_hand_group(group_name: str, group_data: dict[str, Any], gt: dict[str, dict], mode: str) -> dict[str, Any]:
    """Evaluate hand groups: H0 (full text), H1/H2/H5_nl (per-hand NL), H3/H5_json (per-hand JSON), H4 (interaction NL)."""
    vis_total = 0
    vis_gesture_ok = 0
    vis_contact_ok = 0
    vis_palm_ok = 0
    occ_total = 0
    occ_no_halluc = 0  # Correctly reported occluded/unknown without fabricating gesture/fingers
    impossible_contact = 0
    anat_lr_hits = 0
    leak_hits = 0
    total_calls = 0
    secs_per_pair = []
    ptoks_per_pair = []
    retries = 0
    unk_fields = 0
    tot_fields = 0

    for pid, gts in gt.items():
        gt_hands = gts["hands"]["per_hand"]
        if mode == "h0":
            r = group_data[pid]
            txt = r["cleaned"].lower()
            secs_per_pair.append(r["seconds_total"])
            ptoks_per_pair.append(r.get("prompt_tokens") or 0)
            total_calls += 1
            if ANAT_LR_RE.search(txt):
                anat_lr_hits += 1
            if CLOTHING_BG_RE.search(txt) or PROP_OBJ_RE.search(txt):
                leak_hits += 1
            # Check key gestures in H0
            for gh in gt_hands:
                if gh["expected_visible"]:
                    vis_total += 1
                    g_ok = (
                        ("peace_sign" in gh["gesture"] and ("v-sign" in txt or "peace" in txt))
                        or ("pointing_index" in gh["gesture"] and "pointing" in txt)
                        or ("cupping_face" in gh["gesture"] and any(w in txt for w in ("cheek", "chin", "jaw")))
                        or ("salute_flat" in gh["gesture"] and ("salut" in txt or "forehead" in txt))
                        or ("open_palm" in gh["gesture"] and any(w in txt for w in ("palm open", "fingers extended", "spread")))
                        or ("supporting_press" in gh["gesture"] and any(w in txt for w in ("railing", "ledge", "trunk", "flat")))
                        or ("curled_grip" in gh["gesture"] and any(w in txt for w in ("grip", "hold", "curl", "fist")))
                        or ("pinch" in gh["gesture"] and any(w in txt for w in ("hold", "curled", "together")))
                        or ("resting_flat" in gh["gesture"] and any(w in txt for w in ("rest", "flat", "lap")))
                        or ("relaxed_open" in gh["gesture"] and any(w in txt for w in ("relax", "rest", "hang")))
                    )
                    vis_gesture_ok += int(g_ok)
                else:
                    occ_total += 1
                    if any(w in txt for w in ("hidden", "occlud", "out of frame", "not visible", "behind")):
                        occ_no_halluc += 1
            continue

        if mode == "h4":
            r = group_data.get(pid)
            if r is None:
                continue
            txt = r["cleaned"].lower()
            secs_per_pair.append(r["seconds_total"])
            ptoks_per_pair.append(r.get("prompt_tokens") or 0)
            total_calls += 1
            retries += r.get("retries", 0)
            if ANAT_LR_RE.search(txt):
                anat_lr_hits += 1
            if CLOTHING_BG_RE.search(txt) or PROP_OBJ_RE.search(txt):
                leak_hits += 1
            vis_total += 1
            # Check interaction accuracy
            sid = pid.split("_")[1]
            inter_ok = (
                (sid == "342" and any(w in txt for w in ("cheek", "chin", "jaw")))
                or (sid == "847" and any(w in txt for w in ("both hands", "two hands")))
                or (sid == "228" and any(w in txt for w in ("forehead", "brow", "eyebrow")))
                or (sid == "518" and any(w in txt for w in ("chin", "jaw", "cheek")))
                or (sid == "349" and any(w in txt for w in ("both hands", "cheek", "symmetr")))
                or (sid == "469" and any(w in txt for w in ("spread", "extended", "raised", "fingers")))
                or (sid == "1247" and any(w in txt for w in ("pinch", "close together", "fingertips", "two hands", "both hands")))
                or (sid == "1238" and any(w in txt for w in ("cheek", "jaw", "chin")))
            )
            vis_gesture_ok += int(inter_ok)
            vis_contact_ok += int(inter_ok)
            continue

        # Per-hand modes: nl or json
        h_rows = group_data[pid]["hands"]
        pair_sec = 0.0
        pair_pt = 0
        for hr, gh in zip(h_rows, gt_hands):
            total_calls += 1
            pair_sec += hr["seconds_total"]
            pair_pt += hr.get("prompt_tokens") or 0
            retries += hr.get("retries", 0)
            geom = hr.get("geom") or {}

            if mode == "json":
                p = hr["parsed"]
                tot_fields += len(p)
                unk_fields += sum(1 for v in p.values() if v in ("unknown", "occluded"))
                if geom.get("far_from_face") and p["contact"] in ("cheek", "chin_jaw", "forehead"):
                    impossible_contact += 1
                if gh["expected_visible"]:
                    vis_total += 1
                    vis_gesture_ok += int(p["gesture"] in gh["gesture"])
                    vis_contact_ok += int(p["contact"] in gh["contact"])
                    vis_palm_ok += int(p["palm_direction"] in gh["palm"])
                else:
                    occ_total += 1
                    if p["occlusion"] in ("mostly_occluded", "partial_body_or_sleeve", "partial_foreground") or p["gesture"] == "unknown":
                        occ_no_halluc += 1
            else:
                txt = hr["cleaned"].lower()
                if ANAT_LR_RE.search(txt):
                    anat_lr_hits += 1
                if CLOTHING_BG_RE.search(txt) or PROP_OBJ_RE.search(txt):
                    leak_hits += 1
                if geom.get("far_from_face") and re.search(r"\b(?:touch|rest|cup|press)\w*\s+(?:the\s+|against\s+the\s+)?(?:cheek|chin|jaw|forehead)\b", txt):
                    impossible_contact += 1
                if gh["expected_visible"]:
                    vis_total += 1
                    g_ok = (
                        ("peace_sign" in gh["gesture"] and ("peace" in txt or "v sign" in txt or "v-sign" in txt))
                        or ("pointing_index" in gh["gesture"] and "point" in txt and "index" in txt)
                        or ("cupping_face" in gh["gesture"] and any(w in txt for w in ("cheek", "chin", "jaw", "face")))
                        or ("salute_flat" in gh["gesture"] and any(w in txt for w in ("forehead", "brow", "flat", "salute", "straight")))
                        or ("open_palm" in gh["gesture"] and any(w in txt for w in ("open", "spread", "extended", "flat")))
                        or ("supporting_press" in gh["gesture"] and any(w in txt for w in ("press", "rest", "rail", "ledge", "surface", "bark", "flat", "support")))
                        or ("curled_grip" in gh["gesture"] and any(w in txt for w in ("grip", "curled", "hold", "wrap", "bent", "fist")))
                        or ("pinch" in gh["gesture"] and any(w in txt for w in ("pinch", "thumb", "index", "hold", "curled", "together")))
                        or ("resting_flat" in gh["gesture"] and any(w in txt for w in ("rest", "flat", "downward", "extended", "relax")))
                        or ("relaxed_open" in gh["gesture"] and any(w in txt for w in ("relax", "rest", "curl", "open", "downward", "hang")))
                    )
                    vis_gesture_ok += int(g_ok)
                    c_ok = (
                        ("none" in gh["contact"] and not re.search(r"touching\s+the\s+(?:cheek|chin|forehead)", txt))
                        or ("cheek" in gh["contact"] and any(w in txt for w in ("cheek", "face", "jaw")))
                        or ("chin_jaw" in gh["contact"] and any(w in txt for w in ("chin", "jaw", "cheek", "face")))
                        or ("forehead" in gh["contact"] and any(w in txt for w in ("forehead", "brow", "eyebrow")))
                        or ("lap_thigh" in gh["contact"] and any(w in txt for w in ("lap", "thigh", "knee", "skirt", "stem", "dress", "flower")))
                        or ("torso_waist_hip" in gh["contact"] and any(w in txt for w in ("waist", "hip", "torso", "body", "pocket", "side")))
                        or ("surface_support" in gh["contact"] and any(w in txt for w in ("rail", "ledge", "bark", "trunk", "surface", "wood", "stone", "press")))
                        or ("held_item" in gh["contact"] and any(w in txt for w in ("grip", "hold", "stem", "leaf", "leaves", "book", "object", "canister", "cup")))
                        or ("other_hand" in gh["contact"] and any(w in txt for w in ("both hands", "other hand", "two hands", "together")))
                    )
                    vis_contact_ok += int(c_ok)
                    p_ok = (
                        ("toward_camera" in gh["palm"] and any(w in txt for w in ("toward the camera", "facing the camera", "facing forward", "facing outward")))
                        or ("away_from_camera" in gh["palm"] and any(w in txt for w in ("back of the hand", "away from", "inward")))
                        or ("inward_toward_body" in gh["palm"] and any(w in txt for w in ("inward", "toward the body", "toward the cheek", "toward the face", "toward the torso", "back of the hand")))
                        or ("upward" in gh["palm"] and any(w in txt for w in ("upward", "facing up", "palm up")))
                        or ("downward" in gh["palm"] and any(w in txt for w in ("downward", "facing down", "palm down")))
                        or ("sideways" in gh["palm"] and any(w in txt for w in ("sideways", "inward", "angled", "toward")))
                    )
                    vis_palm_ok += int(p_ok)
                else:
                    occ_total += 1
                    if any(w in txt for w in ("not clearly visible", "occluded", "hidden", "cannot be", "behind", "tucked", "partially visible", "obscured", "inside")):
                        occ_no_halluc += 1
        secs_per_pair.append(round(pair_sec, 3))
        ptoks_per_pair.append(pair_pt)

    return {
        "group": group_name,
        "mode": mode,
        "total_calls": total_calls,
        "visible_hands_evaluated": vis_total,
        "gesture_acc": round(vis_gesture_ok / max(1, vis_total), 4),
        "gesture_ok": vis_gesture_ok,
        "contact_acc": round(vis_contact_ok / max(1, vis_total), 4) if mode != "h0" else None,
        "contact_ok": vis_contact_ok if mode != "h0" else None,
        "palm_acc": round(vis_palm_ok / max(1, vis_total), 4) if mode in ("nl", "json") else None,
        "palm_ok": vis_palm_ok if mode in ("nl", "json") else None,
        "occluded_hands_evaluated": occ_total,
        "occluded_no_hallucination_rate": round(occ_no_halluc / max(1, occ_total), 4) if occ_total else None,
        "occluded_no_halluc_ok": occ_no_halluc,
        "impossible_contact_count": impossible_contact,
        "anat_lr_leak_count": anat_lr_hits,
        "clothing_or_prop_leak_count": leak_hits,
        "unknown_rate": round(unk_fields / max(1, tot_fields), 4) if tot_fields else None,
        "mean_pair_sec": round(mean(secs_per_pair), 3) if secs_per_pair else 0.0,
        "p50_pair_sec": percentile(secs_per_pair, 0.5),
        "p95_pair_sec": percentile(secs_per_pair, 0.95),
        "mean_pair_prompt_tokens": round(mean(ptoks_per_pair), 1) if ptoks_per_pair else 0.0,
        "retry_rate": round(retries / max(1, total_calls), 4),
    }


def eval_pipeline_group(group_name: str, group_data: dict[str, dict], gt: dict[str, dict], stage0_by_pid: dict[str, dict]) -> dict[str, Any]:
    n = len(gt)
    secs = []
    calls = []
    ptoks = []
    ctoks = []
    retries = 0
    words = []
    cloth_bg_pairs = 0
    cloth_bg_terms = 0
    app_id_pairs = 0
    prop_pairs = 0
    prop_terms = 0
    anat_lr_pairs = 0
    meta_leak_pairs = 0
    contradiction_pairs = 0
    action_cov_sum = 0.0
    face_teeth_ok = 0
    face_lips_ok = 0
    false_crop_halluc = 0
    esc_count = 0
    per_pair_audit: dict[str, dict] = {}

    for pid, gts in gt.items():
        r = group_data[pid]
        txt = r["final_prompt"]
        tl = txt.lower()
        secs.append(r.get("seconds_total") or 0.0)
        calls.append(r.get("calls") or 1)
        if r.get("prompt_tokens") is not None:
            ptoks.append(r["prompt_tokens"])
        if r.get("completion_tokens") is not None:
            ctoks.append(r["completion_tokens"])
        retries += r.get("retries") or 0
        words.append(len(txt.split()))

        c_hits = sorted({m.group(0).lower() for m in CLOTHING_BG_RE.finditer(txt)})
        a_hits = sorted({m.group(0).lower() for m in APPEARANCE_ID_RE.finditer(txt)})
        p_hits = sorted({m.group(0).lower() for m in PROP_OBJ_RE.finditer(txt)})
        lr_hits = sorted({m.group(0).lower() for m in ANAT_LR_RE.finditer(txt)})
        m_hits = sorted({m.group(0).lower() for m in META_LEAK_RE.finditer(txt)})

        cloth_bg_pairs += int(len(c_hits) > 0)
        cloth_bg_terms += len(c_hits)
        app_id_pairs += int(len(a_hits) > 0)
        prop_pairs += int(len(p_hits) > 0)
        prop_terms += len(p_hits)
        anat_lr_pairs += int(len(lr_hits) > 0)
        meta_leak_pairs += int(len(m_hits) > 0)

        # Internal contradictions
        contradictions = []
        if ("teeth clearly visible" in tl or "teeth visible" in tl or "showing teeth" in tl) and ("lips closed" in tl or "closed lips" in tl or "sealed lips" in tl):
            contradictions.append("teeth_visible_with_closed_lips")
        if ("both eyes closed" in tl) and ("looking toward" in tl or "gazing toward" in tl):
            contradictions.append("closed_eyes_with_active_gaze")
        gg = stage0_by_pid[pid]["global_geom"]
        if gg.get("min_hand_to_face_over_T") is not None and gg["min_hand_to_face_over_T"] > 0.65:
            if re.search(r"\b(?:touch(?:ing)?|rest(?:ing)?\s+against|cupp(?:ing)?)\s+(?:the\s+)?(?:cheek|chin|jaw|forehead)\b", tl):
                contradictions.append("sdpose_impossible_face_contact")
        contradiction_pairs += int(len(contradictions) > 0)

        # Action coverage: head + eyes/gaze + mouth/expr + hands (4 pillars)
        cov = (
            int(bool(re.search(r"\b(?:head|chin|face\s+the\s+camera|turn)\b", tl)))
            + int(bool(re.search(r"\b(?:eye|eyes|gaze|gazing|look|looking|squint|narrow)\b", tl)))
            + int(bool(re.search(r"\b(?:lip|lips|mouth|teeth|smile|laugh|neutral|calm|expression)\b", tl)))
            + int(bool(re.search(r"\b(?:hand|hands|finger|fingers|palm|wrist|thumb)\b", tl)))
        ) / 4.0
        action_cov_sum += cov

        # Teeth & lips check
        fg = gts["face"]
        if r.get("face_struct"):
            fs = r["face_struct"]
            t_ok = (fs["teeth"] == fg["teeth"]) or (fg["teeth"] == "visible" and fs["teeth"] == "slightly_visible")
            l_ok = fs["lips"] in fg["lips"]
        else:
            pf = parse_face_nl(txt)
            t_ok = (pf["teeth"] == fg["teeth"])
            l_ok = (pf["lips"] in fg["lips"]) or (fg["lips"] == ["parted", "wide_open"] and pf["lips"] == "slightly_parted")
        face_teeth_ok += int(t_ok)
        face_lips_ok += int(l_ok)

        # False-crop hallucination check on 845 & 1290
        if pid == "pair_845_6857cfaa" and ("both hands" in tl and ("bouquet" in tl or "stems" in tl or "flowers" in tl)):
            false_crop_halluc += 1
        if pid == "pair_1290_6789f52b" and tl.count("palm facing upward") >= 2:
            false_crop_halluc += 1

        esc = bool((r.get("consistency") or {}).get("needs_glimmer_review"))
        esc_count += int(esc)

        per_pair_audit[pid] = {
            "words": len(txt.split()),
            "clothing_bg_hits": c_hits,
            "appearance_id_hits": a_hits,
            "prop_obj_hits": p_hits,
            "anat_lr_hits": lr_hits,
            "meta_leak_hits": m_hits,
            "contradictions": contradictions,
            "action_coverage": cov,
            "teeth_ok": t_ok,
            "lips_ok": l_ok,
            "needs_glimmer_review": esc,
        }

    mean_s = mean(secs)
    gpu_hrs_10k = round(mean_s * 10000.0 / 3600.0, 2)
    return {
        "group": group_name,
        "n_samples": n,
        "mean_words": round(mean(words), 1),
        "face_teeth_ok": face_teeth_ok,
        "face_lips_ok": face_lips_ok,
        "clothing_bg_leak_pairs": cloth_bg_pairs,
        "clothing_bg_leak_terms_avg": round(cloth_bg_terms / n, 2),
        "appearance_id_leak_pairs": app_id_pairs,
        "prop_obj_leak_pairs": prop_pairs,
        "prop_obj_leak_terms_avg": round(prop_terms / n, 2),
        "anat_lr_conflict_pairs": anat_lr_pairs,
        "meta_leak_pairs": meta_leak_pairs,
        "contradiction_pairs": contradiction_pairs,
        "false_crop_hallucinations": false_crop_halluc,
        "action_coverage_avg": round(action_cov_sum / n, 4),
        "escalation_count": esc_count,
        "mean_calls": round(mean(calls), 2),
        "mean_sec": round(mean_s, 3),
        "p50_sec": percentile(secs, 0.5),
        "p95_sec": percentile(secs, 0.95),
        "mean_prompt_tokens": round(mean(ptoks), 1) if ptoks else None,
        "mean_completion_tokens": round(mean(ctoks), 1) if ctoks else None,
        "retry_rate": round(retries / max(1, sum(calls)), 4),
        "gpu_hours_per_10k_pairs": gpu_hrs_10k,
        "gpu_hours_per_10k_with_3x_sha_cache": round(gpu_hrs_10k / 3.0, 2),
        "per_pair": per_pair_audit,
    }


def eval_token_sweep(sweep: dict[str, Any], gt: dict[str, dict]) -> dict[str, Any]:
    out = {}
    for tok_k, blk in sweep.items():
        f_map = {r["pair_id"]: r for r in blk["face_rows"]}
        f_ev = eval_face_group(f"F4_min{tok_k}", f_map, gt, is_nl=False)
        h_rows = blk["hand_rows"]
        h_secs = [r["seconds_total"] for r in h_rows]
        h_pts = [r["prompt_tokens"] or 0 for r in h_rows]
        h_pms = [r["prompt_ms"] for r in h_rows if r.get("prompt_ms") is not None]
        h_gms = [r["predicted_ms"] for r in h_rows if r.get("predicted_ms") is not None]
        out[tok_k] = {
            "image_min_tokens": int(tok_k),
            "load_s": blk["load_s"],
            "vram_delta_resident_gb": blk["vram_delta_resident_gb"],
            "vram_delta_peak_gb": blk["vram_delta_peak_gb"],
            "face_teeth_ok": f_ev["correct"]["teeth"],
            "face_lips_ok": f_ev["correct"]["lips"],
            "face_eyes_ok": f_ev["correct"]["eyes"],
            "face_turn_ok": f_ev["correct"]["head_turn"],
            "face_pitch_ok": f_ev["correct"]["head_pitch"],
            "face_mean_sec": f_ev["mean_sec"],
            "face_prompt_tokens": f_ev["mean_prompt_tokens"],
            "face_prompt_ms": f_ev["mean_prompt_ms"],
            "face_predicted_ms": f_ev["mean_predicted_ms"],
            "hand_mean_sec": round(mean(h_secs), 3),
            "hand_prompt_tokens": round(mean(h_pts), 1),
            "hand_prompt_ms": round(mean(h_pms), 1) if h_pms else None,
            "hand_predicted_ms": round(mean(h_gms), 1) if h_gms else None,
            "est_q4_pair_sec": round(f_ev["mean_sec"] + 1.56 * mean(h_secs), 2),
            "est_q4_gpu_hours_10k": round((f_ev["mean_sec"] + 1.56 * mean(h_secs)) * 10000.0 / 3600.0, 2),
        }
    return out


def main() -> None:
    EVAL.mkdir(parents=True, exist_ok=True)
    stage0 = json.loads((DATA / "stage0_rois_geom.json").read_text(encoding="utf-8"))
    stage0_by_pid = {s["pair_id"]: s for s in stage0["samples"]}
    gt = json.loads((DATA / "gt_val16.json").read_text(encoding="utf-8"))["samples"]
    face = json.loads((RES / "face_F0_F5.json").read_text(encoding="utf-8"))
    hand = json.loads((RES / "hand_H0_H5.json").read_text(encoding="utf-8"))
    pipe = json.loads((RES / "pipeline_Q0_Q4_G0_G1.json").read_text(encoding="utf-8"))
    sweep = json.loads((RES / "token_budget_sweep.json").read_text(encoding="utf-8"))
    rt_cost = json.loads((RES / "runtime_cost_main.json").read_text(encoding="utf-8"))

    # 1. Face Evaluation (F0-F5 + G0_face + G1_face)
    face_eval = {
        "F0": eval_face_group("F0", face["F0"], gt, is_f0=True),
        "F1": eval_face_group("F1", face["F1"], gt, is_nl=True),
        "F2": eval_face_group("F2", face["F2"], gt, is_nl=True),
        "F3": eval_face_group("F3", face["F3"], gt, is_nl=False),
        "F4": eval_face_group("F4", face["F4"], gt, is_nl=False),
        "F5": eval_face_group("F5", face["F5"], gt, is_nl=False),
        "G0_face": eval_face_group("G0_face", pipe["G0"], gt, is_f0=True),
        "G1_face": eval_face_group("G1_face", {pid: {"parsed": r["face_struct"], "seconds_total": r["seconds_total"] / max(1, r["calls"]), "retries": 0} for pid, r in pipe["G1"].items()}, gt, is_nl=False),
    }

    # 2. Hand Evaluation (H0-H5_nl/json)
    hand_eval = {
        "H0": eval_hand_group("H0", hand["H0"], gt, mode="h0"),
        "H1": eval_hand_group("H1", hand["H1"], gt, mode="nl"),
        "H2": eval_hand_group("H2", hand["H2"], gt, mode="nl"),
        "H3": eval_hand_group("H3", hand["H3"], gt, mode="json"),
        "H4": eval_hand_group("H4", hand["H4"], gt, mode="h4"),
        "H5_json": eval_hand_group("H5_json", hand["H5_json"], gt, mode="json"),
        "H5_nl": eval_hand_group("H5_nl", hand["H5_nl"], gt, mode="nl"),
    }

    # 3. Pipeline Evaluation (Q0-Q4, G0, G1)
    pipe_eval = {
        g: eval_pipeline_group(g, pipe[g], gt, stage0_by_pid)
        for g in ("Q0", "Q1", "Q2", "Q3", "Q4", "G0", "G1")
    }

    # 4. Token Sweep Evaluation
    sweep_eval = eval_token_sweep(sweep, gt)

    summary = {
        "face_eval": face_eval,
        "hand_eval": hand_eval,
        "pipeline_eval": pipe_eval,
        "token_sweep_eval": sweep_eval,
        "runtime_cost": rt_cost,
    }
    (EVAL / "eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Print crisp console tables
    print("=== FACE EVALUATION (val_16) ===")
    for k, v in face_eval.items():
        c = v["correct"]
        print(
            f"  {k:8s} | teeth={c['teeth']:2d}/16 lips={c['lips']:2d}/16 eyes={c['eyes']:2d}/16 winkOK={c['wink_ok']:2d}/16 "
            f"expr={c['expression']:2d}/16 turn={c['head_turn']:2d}/16 pitch={c['head_pitch']:2d}/16 gaze={c['gaze']:2d}/16 "
            f"| unk={100*v['unknown_rate']:4.1f}% | {v['mean_sec']:.2f}s (P95 {v['p95_sec']:.2f}s) | ptok={v['mean_prompt_tokens']}"
        )

    print("\n=== HAND EVALUATION (val_16) ===")
    for k, v in hand_eval.items():
        print(
            f"  {k:8s} | calls={v['total_calls']:2d} | gest={v['gesture_ok']}/{v['visible_hands_evaluated']} ({100*v['gesture_acc']:.1f}%) "
            f"| contact={v['contact_ok']}/{v['visible_hands_evaluated']} | palm={v['palm_ok']}/{v['visible_hands_evaluated']} "
            f"| occNoHalluc={v['occluded_no_halluc_ok']}/{v['occluded_hands_evaluated']} | impContact={v['impossible_contact_count']} "
            f"| anatLR={v['anat_lr_leak_count']} | leak={v['clothing_or_prop_leak_count']} | {v['mean_pair_sec']:.2f}s/pair"
        )

    print("\n=== FULL PIPELINE EVALUATION (Q0-Q4, G0, G1) ===")
    for k, v in pipe_eval.items():
        print(
            f"  {k:4s} | calls={v['mean_calls']:.2f} | {v['mean_sec']:5.2f}s (P50 {v['p50_sec']:5.2f} / P95 {v['p95_sec']:5.2f}) "
            f"| 10k={v['gpu_hours_per_10k_pairs']:5.1f}h | words={v['mean_words']:5.1f} "
            f"| teeth={v['face_teeth_ok']:2d}/16 lips={v['face_lips_ok']:2d}/16 "
            f"| clothBG={v['clothing_bg_leak_pairs']:2d} id={v['appearance_id_leak_pairs']:2d} prop={v['prop_obj_leak_pairs']:2d} "
            f"anatLR={v['anat_lr_conflict_pairs']:2d} contra={v['contradiction_pairs']:2d} | esc={v['escalation_count']:2d}/16"
        )

    print("\n=== TOKEN BUDGET SWEEP (1024 vs 512 vs 256) ===")
    for k, v in sweep_eval.items():
        print(
            f"  min_tok={k:4s} | face: teeth={v['face_teeth_ok']}/16 lips={v['face_lips_ok']}/16 eyes={v['face_eyes_ok']}/16 "
            f"turn={v['face_turn_ok']}/16 pitch={v['face_pitch_ok']}/16 {v['face_mean_sec']:.2f}s ({v['face_prompt_tokens']:.0f}pt, enc={v['face_prompt_ms']}ms, dec={v['face_predicted_ms']}ms) "
            f"| hand: {v['hand_mean_sec']:.2f}s ({v['hand_prompt_tokens']:.0f}pt) | peakVRAM={v['vram_delta_peak_gb']}GB | estQ4_10k={v['est_q4_gpu_hours_10k']}h"
        )

    # Export translation batches (reuse Q0/Q1 zh from upstream audit!)
    up_audit = json.loads(UPSTREAM_AUDIT.read_text(encoding="utf-8"))["per_pair"]
    reuse_zh: dict[str, str] = {}
    part1: dict[str, str] = {}
    part2: dict[str, str] = {}

    for pid in gt:
        reuse_zh[f"Q0::{pid}"] = up_audit[pid]["r1_zh"]
        reuse_zh[f"Q1::{pid}"] = up_audit[pid]["r2_zh"]
        part1[f"F1::{pid}"] = face["F1"][pid]["cleaned"]
        part1[f"F2::{pid}"] = face["F2"][pid]["cleaned"]
        for g in ("Q2", "Q3", "Q4", "G0", "G1"):
            part1[f"{g}::{pid}"] = pipe[g][pid]["final_prompt"]
        part2[f"H0::{pid}"] = hand["H0"][pid]["cleaned"]
        for g in ("H1", "H2", "H5_nl"):
            for hr in hand[g][pid]["hands"]:
                part2[f"{g}::{pid}::H{hr['hand_id']}"] = hr["cleaned"]
        if hand["H4"][pid] is not None:
            part2[f"H4::{pid}"] = hand["H4"][pid]["cleaned"]

    (EVAL / "zh_reused_q0_q1.json").write_text(json.dumps(reuse_zh, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (EVAL / "to_translate_part1.json").write_text(json.dumps(part1, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (EVAL / "to_translate_part2.json").write_text(json.dumps(part2, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nExported translation batches: part1={len(part1)} items, part2={len(part2)} items, reused Q0/Q1={len(reuse_zh)} items.")


if __name__ == "__main__":
    main()
