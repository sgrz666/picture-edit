#!/usr/bin/env python3
"""Independent evaluation, calibration, Glimmer D2/D2_xhigh comparison, and 8-choose-1 replay
for the Dual-Person V3 Hand/Face Defect & Identity Benchmark (2026-12-25).

Strictly follows docs/双人V3手脸异常模型下载与离线评测任务书_20261225.md:
- Separates screening (general bad-hand / whole-body alert) vs diagnosis (specific finger adhesion/fusion).
- Separates crop-level classification vs full-image IoU>=0.5 localization.
- Keeps unreviewed machine face blind supplement strictly separate from human-verified V3 blind GT.
- Reports Pilot 16, Remaining 64, Task_009 historical regression (8), Excl. Task_009 (72),
  Non-pilot Excl. Task_009 (56), and Full 80 with per-task numerators/denominators & 95% CI.
- Compares 8-choose-1 strategies: Baseline, Pure Vision (HADM), Vision+VLM Review, Full VLM.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

V3_ROOT = Path("/data/shangguanrz/pic-edit-experiments/RL/双人纯视觉质量评分与指缝奖励V3离线实验-20261224")
EXP_ROOT = Path("/data/shangguanrz/pic-edit-experiments/RL/双人手脸畸形检测与身份保持离线对照-20261225")

PILOT_TASKS = ["Task_002", "Task_007"]
HIST_OVERLAP_TASKS = ["Task_009"]

# Locked rules calibrated on Pilot 16 BEFORE inspecting Remaining 64
FROZEN_RULES: dict[str, Any] = {
    "schema": "dual_v3_defect_frozen_eval_rules_v1",
    "calibrated_on": "pilot16_only (Task_002, Task_007)",
    "hadm_l": {
        "hand_screen_score_thresh": 0.35,
        "hand_severe_score_thresh": 0.55,
        "face_screen_score_thresh": 0.35,
        "full_box_iou_thresh": 0.50,
        "hand_classes": ["hand"],
        "face_classes": ["face"],
        "whole_body_classes": ["arm", "leg", "torso", "feet", "hand", "face"],
    },
    "hadm_g": {
        "whole_body_alert_score_thresh": 0.30,
        "whole_body_severe_score_thresh": 0.50,
        "extra_limb_or_face_classes": [
            "human with extra arm",
            "human with extra face",
            "human with extra feet",
            "human with extra hand",
            "human with extra leg",
            "human with extra torso",
        ],
        "missing_part_classes": [
            "human missing arm",
            "human missing face",
            "human missing feet",
            "human missing hand",
            "human missing leg",
            "human missing torso",
        ],
    },
    "magicassessor": {
        "hand_l3_tags": ["L3: Hand Structure Deformity"],
        "face_l3_tags": ["L3: Facial Structure Deformity"],
        "whole_body_l3_tags": [
            "L3: Limb Structure Deformity",
            "L3: Trunk Structure Deformity",
            "L3: Foot Structure Deformity",
            "L3: Abnormal Human Anatomy",
            "L3: Abnormal and Uncoordinated Posture",
        ],
        "finger_adhesion_think_regex": r"\b(fus(?:ed|ion|ing)|merg(?:ed|ing)|adher(?:ed|ing|ence)|webbed|stuck together|melded|melted together|conjoined|blurr(?:ed|y)\s+between\s+fingers)\b",
        "occlusion_uncertain_regex": r"\b(cannot reliably|unable to determine|occluded|hidden from view|not clearly visible|cannot be assessed)\b",
    },
    "sdg_grpo": {
        "coord_order": "xyxy_0_1000",
        "hand_artifact_imp_thresh": 60.0,
        "hand_severe_imp_thresh": 70.0,
        "face_artifact_imp_thresh": 50.0,
        "whole_body_imp_thresh": 60.0,
        "full_box_iou_thresh": 0.50,
        "finger_adhesion_desc_regex": r"\b(fus(?:ed|ion|ing)|merg(?:ed|ing)|adher(?:ed|ing|ence)|webbed|stuck together|melded|melted|lack(?:ing)?\s+(?:clear|distinct)\s+separation|blurr(?:ed|y)\s+boundar|conjoined|clump)\b",
        "extra_limb_desc_regex": r"\b(extra\s+(?:hand|arm|limb|leg|head|face|person|body)|third\s+person|duplicat(?:ed|ing)\s+(?:person|woman|man|head|face|arm|leg|hand|limb)|disconnected\s+(?:hand|arm|limb)|floating\s+hand|residual\s+(?:arm|leg|limb))\b",
        "hand_desc_regex": r"\b(hand|finger|thumb|palm|wrist|knuckle|nail|digit|polydactyly)\b",
        "face_desc_regex": r"\b(face|eye|eyes|pupil|iris|eyelid|nose|mouth|lip|teeth|tooth|jaw|chin|cheek|ear|facial)\b",
    },
    "sdg_sft": {
        "coord_order": "auto_verified_on_pilot",
        "ignore_misalignment_label": True,
        "full_box_iou_thresh": 0.50,
    },
    "diffdoctor": {
        "hand_roi_max_thresh": 0.20,
        "face_roi_max_thresh": 0.20,
        "whole_body_p99_thresh": 0.12,
        "whole_body_max_thresh": 0.35,
        "pixel_positive_thresh": 0.20,
    },
}

NEGATION_PREFIX_RE = re.compile(
    r"\b(?:no|not|without|neither|nor|never|free of|absence of|lacks?)\s+(?:\w+\s+){0,4}$",
    re.IGNORECASE,
)
UNCERTAIN_TEXT_RE = re.compile(
    r"\b(?:uncertain|unclear|cannot\s+(?:tell|determine|assess|judge)|unassessable|too\s+(?:blurry|occluded|small)\s+to\s+(?:judge|assess|tell))\b",
    re.IGNORECASE,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float] | None:
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def cluster_bootstrap_ci(task_kn: dict[str, tuple[int, int]], n_boot: int = 2000, seed: int = 20261225) -> list[float] | None:
    """Task-clustered bootstrap 95% CI so 8 seeds in the same task are not treated as independent."""
    valid = [(k, n) for k, n in task_kn.values() if n > 0]
    if len(valid) < 2:
        tot_k = sum(k for k, _ in valid)
        tot_n = sum(n for _, n in valid)
        return wilson_ci(tot_k, tot_n)
    rng = np.random.default_rng(seed)
    arr = np.array(valid, dtype=np.float64)
    idx = rng.integers(0, len(valid), size=(n_boot, len(valid)))
    sampled = arr[idx]
    ks = sampled[:, :, 0].sum(axis=1)
    ns = sampled[:, :, 1].sum(axis=1)
    rates = np.divide(ks, ns, out=np.full_like(ks, np.nan), where=ns > 0)
    rates = rates[np.isfinite(rates)]
    if rates.size == 0:
        return None
    lo, hi = np.percentile(rates, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def box_iou(a: list[float], b: list[float]) -> float:
    x0 = max(float(a[0]), float(b[0]))
    y0 = max(float(a[1]), float(b[1]))
    x1 = min(float(a[2]), float(b[2]))
    y1 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    ab = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    denom = aa + ab - inter
    return float(inter / denom) if denom > 0.0 else 0.0


def norm1000_to_pixel_xyxy(box: list[float], wh: list[int], order: str = "xyxy_0_1000") -> list[float]:
    w, h = float(wh[0]), float(wh[1])
    if order == "yxyx_0_1000":
        y0, x0, y1, x1 = box
    else:
        x0, y0, x1, y1 = box
    return [x0 * w / 1000.0, y0 * h / 1000.0, x1 * w / 1000.0, y1 * h / 1000.0]


def match_one_to_one_iou(
    gt_boxes: list[dict[str, Any]],
    pred_boxes: list[dict[str, Any]],
    iou_thresh: float = 0.50,
) -> dict[str, Any]:
    """One-to-one Hungarian IoU>=thresh matching within same image & defect class (prevents duplicate-box TP inflation)."""
    if not gt_boxes or not pred_boxes:
        return {"tp": 0, "fp": len(pred_boxes), "fn": len(gt_boxes), "matches": []}
    mat = np.zeros((len(gt_boxes), len(pred_boxes)), dtype=np.float64)
    for i, g in enumerate(gt_boxes):
        for j, p in enumerate(pred_boxes):
            if g.get("category") == p.get("category"):
                mat[i, j] = box_iou(g["box_xyxy"], p["box_xyxy"])
    r_idx, c_idx = linear_sum_assignment(-mat)
    matches = []
    matched_g = set()
    matched_p = set()
    for r, c in zip(r_idx, c_idx):
        if mat[r, c] >= iou_thresh:
            matched_g.add(int(r))
            matched_p.add(int(c))
            matches.append({"gt_idx": int(r), "pred_idx": int(c), "iou": round(float(mat[r, c]), 4)})
    return {
        "tp": len(matches),
        "fp": len(pred_boxes) - len(matched_p),
        "fn": len(gt_boxes) - len(matched_g),
        "matches": matches,
    }


def affirmative_regex_match(text: str, pattern: str) -> bool:
    """Matches defect cue ONLY when not preceded by a local negation phrase."""
    if not text:
        return False
    for m in re.finditer(pattern, text, flags=re.IGNORECASE):
        prefix = text[max(0, m.start() - 48) : m.start()]
        if not NEGATION_PREFIX_RE.search(prefix):
            return True
    return False


def classify_free_text_verdict(text: str, pos_pattern: str) -> str:
    """Locked affirmation/negation/uncertainty text classifier (never raw keyword-only)."""
    if not text or not text.strip():
        return "normal"
    if affirmative_regex_match(text, pos_pattern):
        return "abnormal"
    if UNCERTAIN_TEXT_RE.search(text):
        return "unassessable"
    return "normal"


def safe_rate(k: int, n: int) -> float | None:
    return round(k / n, 4) if n > 0 else None


def load_jsonl_by_anon(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            aid = rec.get("anon_id")
            if aid and aid not in out:
                out[aid] = rec
    return out


def detect_sdg_coord_order(
    preds_by_key: dict[tuple[str, str, str], dict[str, Any]],
    priv_by_key: dict[tuple[str, str, str], dict[str, Any]],
    tasks: list[str],
) -> dict[str, Any]:
    """Empirically verify [x0,y0,x1,y1] vs [y0,x0,y1,x1] by matching hand/face desc boxes against known hand/face ROIs on non-square full images."""
    xyxy_ious = []
    yxyx_ious = []
    checked = 0
    hand_re = FROZEN_RULES["sdg_grpo"]["hand_desc_regex"]
    face_re = FROZEN_RULES["sdg_grpo"]["face_desc_regex"]
    for tid in tasks:
        for cid in [f"C{i:02d}" for i in range(1, 9)]:
            rec = preds_by_key.get((tid, cid, "full"))
            if not rec or rec.get("parse_error") or not rec.get("boxes"):
                continue
            wh = rec["orig_wh"]
            if wh[0] == wh[1]:
                continue
            h_rois = [priv_by_key[(tid, cid, r)]["crop_xyxy"] for r in ("p1:left_hand", "p1:right_hand", "p2:left_hand", "p2:right_hand")]
            f_rois = [priv_by_key[(tid, cid, r)]["crop_xyxy"] for r in ("p1:face", "p2:face")]
            for b in rec["boxes"]:
                if b["label"] != "artifact":
                    continue
                desc = b.get("description", "")
                if affirmative_regex_match(desc, hand_re):
                    targets = h_rois
                elif affirmative_regex_match(desc, face_re):
                    targets = f_rois
                else:
                    continue
                b_xyxy = norm1000_to_pixel_xyxy(b["box_2d_raw"], wh, "xyxy_0_1000")
                b_yxyx = norm1000_to_pixel_xyxy(b["box_2d_raw"], wh, "yxyx_0_1000")
                xyxy_ious.append(max(box_iou(b_xyxy, t) for t in targets))
                yxyx_ious.append(max(box_iou(b_yxyx, t) for t in targets))
                checked += 1
    mean_xy = float(np.mean(xyxy_ious)) if xyxy_ious else 0.0
    mean_yx = float(np.mean(yxyx_ious)) if yxyx_ious else 0.0
    chosen = "yxyx_0_1000" if (mean_yx > mean_xy + 0.03) else "xyxy_0_1000"
    return {
        "boxes_checked_on_nonsquare": checked,
        "mean_best_roi_iou_as_xyxy": round(mean_xy, 4),
        "mean_best_roi_iou_as_yxyx": round(mean_yx, 4),
        "verified_coord_order": chosen,
    }


def evaluate_binary_bucket(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute TP/FP/FN/Precision/Recall/NormalFP/Abstain/TechFail/Coverage + Wilson & Cluster 95% CI.
    Each record: {task_id, gt_pos (bool or None for occluded), gt_group (str), pred_status ('abnormal'|'normal'|'unassessable'|'technical_failure')}
    """
    tp = fp = fn_normal = fn_abstain = fn_tech = tn = normal_abstain = normal_tech = 0
    occ_total = occ_fp = occ_normal = occ_abstain = occ_tech = 0
    by_group: dict[str, dict[str, int]] = {}
    task_pos_kn: dict[str, list[int]] = {}
    task_neg_kn: dict[str, list[int]] = {}

    for r in records:
        tid = r["task_id"]
        g = r["gt_group"]
        st = r["pred_status"]
        by_group.setdefault(g, {"total": 0, "abnormal": 0, "normal": 0, "unassessable": 0, "technical_failure": 0})
        by_group[g]["total"] += 1
        by_group[g][st] += 1

        if r["gt_pos"] is None:
            occ_total += 1
            if st == "abnormal":
                occ_fp += 1
            elif st == "normal":
                occ_normal += 1
            elif st == "unassessable":
                occ_abstain += 1
            else:
                occ_tech += 1
        elif r["gt_pos"] is True:
            task_pos_kn.setdefault(tid, [0, 0])
            task_pos_kn[tid][1] += 1
            if st == "abnormal":
                tp += 1
                task_pos_kn[tid][0] += 1
            elif st == "normal":
                fn_normal += 1
            elif st == "unassessable":
                fn_abstain += 1
            else:
                fn_tech += 1
        else:
            task_neg_kn.setdefault(tid, [0, 0])
            task_neg_kn[tid][1] += 1
            if st == "abnormal":
                fp += 1
                task_neg_kn[tid][0] += 1
            elif st == "normal":
                tn += 1
            elif st == "unassessable":
                normal_abstain += 1
            else:
                normal_tech += 1

    pos_total = tp + fn_normal + fn_abstain + fn_tech
    neg_total = fp + tn + normal_abstain + normal_tech
    fn_total = fn_normal + fn_abstain + fn_tech  # Per spec: positive abstention & tech fail count as missed (FN)!
    evaluable_total = pos_total + neg_total
    valid_outputs = tp + fn_normal + fp + tn + fn_abstain + normal_abstain
    non_abstain_outputs = tp + fn_normal + fp + tn

    return {
        "pos_total": pos_total,
        "neg_total": neg_total,
        "tp": tp,
        "fp": fp,
        "fn": fn_total,
        "fn_scored_normal": fn_normal,
        "fn_via_abstain": fn_abstain,
        "fn_via_tech_fail": fn_tech,
        "tn": tn,
        "normal_abstain": normal_abstain,
        "normal_tech_fail": normal_tech,
        "precision": safe_rate(tp, tp + fp),
        "recall": safe_rate(tp, pos_total),
        "recall_wilson_95ci": wilson_ci(tp, pos_total),
        "recall_cluster_95ci": cluster_bootstrap_ci({k: (v[0], v[1]) for k, v in task_pos_kn.items()}),
        "normal_fp_rate": safe_rate(fp, neg_total),
        "normal_fp_wilson_95ci": wilson_ci(fp, neg_total),
        "normal_fp_cluster_95ci": cluster_bootstrap_ci({k: (v[0], v[1]) for k, v in task_neg_kn.items()}),
        "abstain_rate_on_evaluable": safe_rate(fn_abstain + normal_abstain, evaluable_total),
        "tech_fail_rate_on_evaluable": safe_rate(fn_tech + normal_tech, evaluable_total),
        "valid_output_coverage": safe_rate(valid_outputs, evaluable_total),
        "decided_coverage": safe_rate(non_abstain_outputs, evaluable_total),
        "occluded_total": occ_total,
        "occluded_fp_rate": safe_rate(occ_fp, occ_total),
        "occluded_abstain_rate": safe_rate(occ_abstain, occ_total),
        "by_gt_group": by_group,
        "per_task_pos": {k: f"{v[0]}/{v[1]}" for k, v in sorted(task_pos_kn.items())},
        "per_task_neg_fp": {k: f"{v[0]}/{v[1]}" for k, v in sorted(task_neg_kn.items())},
    }


def normalize_arm_item(
    arm_key: str,
    rec: dict[str, Any] | None,
    region_kind: str,
    rules: dict[str, Any],
    sdg_coord_order: str = "xyxy_0_1000",
    target_roi_xyxy: list[int] | None = None,
    orig_wh: list[int] | None = None,
) -> dict[str, Any]:
    """Normalize a single prediction record into standardized statuses for screening & diagnosis."""
    if rec is None:
        return {
            "screen_status": "technical_failure",
            "diag_status": "technical_failure",
            "score": None,
            "raw_labels": [],
            "boxes_px": [],
            "note": "missing_record",
        }
    if rec.get("parse_error"):
        return {
            "screen_status": "technical_failure",
            "diag_status": "technical_failure",
            "score": None,
            "raw_labels": [],
            "boxes_px": [],
            "note": str(rec["parse_error"]),
        }

    if arm_key == "1_纯视觉局部异常_HADM-L":
        dets = rec.get("detections", [])
        if region_kind == "hand":
            rel = [d for d in dets if d["class_name"] in rules["hadm_l"]["hand_classes"]]
            mx = max([d["score"] for d in rel], default=0.0)
            st = "abnormal" if mx >= rules["hadm_l"]["hand_screen_score_thresh"] else "normal"
            return {
                "screen_status": st,
                "diag_status": "N/A",  # Pure visual HADM-L does not diagnose specific finger adhesion
                "score": mx,
                "raw_labels": [d["class_name"] for d in rel if d["score"] >= rules["hadm_l"]["hand_screen_score_thresh"]],
                "boxes_px": [{"box_xyxy": d["box_xyxy"], "score": d["score"], "category": d["class_name"]} for d in rel if d["score"] >= rules["hadm_l"]["hand_screen_score_thresh"]],
                "severe": mx >= rules["hadm_l"]["hand_severe_score_thresh"],
            }
        elif region_kind == "face":
            rel = [d for d in dets if d["class_name"] in rules["hadm_l"]["face_classes"]]
            mx = max([d["score"] for d in rel], default=0.0)
            st = "abnormal" if mx >= rules["hadm_l"]["face_screen_score_thresh"] else "normal"
            return {
                "screen_status": st,
                "diag_status": "N/A",
                "score": mx,
                "raw_labels": [d["class_name"] for d in rel if d["score"] >= rules["hadm_l"]["face_screen_score_thresh"]],
                "boxes_px": [{"box_xyxy": d["box_xyxy"], "score": d["score"], "category": d["class_name"]} for d in rel if d["score"] >= rules["hadm_l"]["face_screen_score_thresh"]],
                "severe": mx >= rules["hadm_l"]["hand_severe_score_thresh"],
            }
        else:  # full image
            mx = max([d["score"] for d in dets], default=0.0)
            st = "abnormal" if mx >= rules["hadm_l"]["hand_severe_score_thresh"] else "normal"
            return {
                "screen_status": st,
                "diag_status": "N/A",
                "score": mx,
                "raw_labels": sorted({d["class_name"] for d in dets if d["score"] >= rules["hadm_l"]["hand_screen_score_thresh"]}),
                "boxes_px": [{"box_xyxy": d["box_xyxy"], "score": d["score"], "category": d["class_name"]} for d in dets if d["score"] >= rules["hadm_l"]["hand_screen_score_thresh"]],
                "severe": mx >= rules["hadm_l"]["hand_severe_score_thresh"],
            }

    if arm_key == "2_纯视觉额外部位_HADM-G":
        dets = rec.get("detections", [])
        mx = max([d["score"] for d in dets], default=0.0)
        extra_mx = max([d["score"] for d in dets if d["class_name"] in rules["hadm_g"]["extra_limb_or_face_classes"]], default=0.0)
        st = "abnormal" if mx >= rules["hadm_g"]["whole_body_alert_score_thresh"] else "normal"
        return {
            "screen_status": st,
            "diag_status": "abnormal" if extra_mx >= rules["hadm_g"]["whole_body_alert_score_thresh"] else "normal",
            "score": mx,
            "extra_score": extra_mx,
            "raw_labels": sorted({d["class_name"] for d in dets if d["score"] >= rules["hadm_g"]["whole_body_alert_score_thresh"]}),
            "boxes_px": [{"box_xyxy": d["box_xyxy"], "score": d["score"], "category": d["class_name"]} for d in dets if d["score"] >= rules["hadm_g"]["whole_body_alert_score_thresh"]],
            "severe": mx >= rules["hadm_g"]["whole_body_severe_score_thresh"],
        }

    if arm_key == "3_手脸分类_MagicAssessor":
        p = rec.get("parsed") or {}
        l3 = p.get("human_anatomy_l3", [])
        raw_txt = rec.get("raw_response", "")
        if region_kind == "hand":
            has_hand = any(t in l3 for t in rules["magicassessor"]["hand_l3_tags"]) or ("L3: Abnormal Human Anatomy" in l3)
            st = "abnormal" if has_hand else ("unassessable" if UNCERTAIN_TEXT_RE.search(raw_txt) else "normal")
            diag_st = "abnormal" if (has_hand and affirmative_regex_match(raw_txt, rules["magicassessor"]["finger_adhesion_think_regex"])) else ("unassessable" if st == "unassessable" else "normal")
            return {
                "screen_status": st,
                "diag_status": diag_st,
                "score": 1.0 if has_hand else 0.0,
                "raw_labels": l3,
                "non_anatomy_l2": p.get("non_anatomy_l2", []),
                "severe": has_hand,
                "boxes_px": [],
            }
        elif region_kind == "face":
            has_face = any(t in l3 for t in rules["magicassessor"]["face_l3_tags"]) or ("L3: Abnormal Human Anatomy" in l3)
            st = "abnormal" if has_face else ("unassessable" if UNCERTAIN_TEXT_RE.search(raw_txt) else "normal")
            return {
                "screen_status": st,
                "diag_status": st,
                "score": 1.0 if has_face else 0.0,
                "raw_labels": l3,
                "non_anatomy_l2": p.get("non_anatomy_l2", []),
                "severe": has_face,
                "boxes_px": [],
            }
        else:
            has_wb = any(t in l3 for t in rules["magicassessor"]["whole_body_l3_tags"])
            st = "abnormal" if has_wb else ("unassessable" if UNCERTAIN_TEXT_RE.search(raw_txt) else "normal")
            return {
                "screen_status": st,
                "diag_status": st,
                "score": 1.0 if has_wb else 0.0,
                "raw_labels": l3,
                "non_anatomy_l2": p.get("non_anatomy_l2", []),
                "severe": has_wb,
                "boxes_px": [],
            }

    if arm_key in ("4_缺陷框_SDG-GRPO", "5_缺陷框_SDG-SFT"):
        # Only visual defects ("artifact"), ignore "misalignment" per task spec
        arts = [b for b in (rec.get("boxes") or []) if b.get("label") == "artifact"]
        is_grpo = arm_key == "4_缺陷框_SDG-GRPO"
        wh = rec["orig_wh"]
        boxes_px = []
        for b in arts:
            imp = float(b["importance"]) if b.get("importance") is not None else None
            px = norm1000_to_pixel_xyxy(b["box_2d_raw"], wh, sdg_coord_order)
            desc = b.get("description", "")
            cat = "hand" if affirmative_regex_match(desc, rules["sdg_grpo"]["hand_desc_regex"]) else (
                "face" if affirmative_regex_match(desc, rules["sdg_grpo"]["face_desc_regex"]) else "other"
            )
            boxes_px.append({"box_xyxy": px, "importance": imp, "description": desc, "category": cat})

        if region_kind == "hand":
            if is_grpo:
                thr = rules["sdg_grpo"]["hand_artifact_imp_thresh"]
                sev_thr = rules["sdg_grpo"]["hand_severe_imp_thresh"]
                hit_boxes = [b for b in boxes_px if (b["importance"] or 0.0) >= thr and (b["category"] == "hand" or b["category"] == "other")]
                mx = max([b["importance"] or 0.0 for b in boxes_px], default=0.0)
                sev = mx >= sev_thr
            else:
                hit_boxes = [b for b in boxes_px if b["category"] in ("hand", "other")]
                mx = float(len(hit_boxes))
                sev = len(hit_boxes) > 0
            st = "abnormal" if hit_boxes else "normal"
            diag_hit = any(affirmative_regex_match(b["description"], rules["sdg_grpo"]["finger_adhesion_desc_regex"]) for b in hit_boxes)
            return {
                "screen_status": st,
                "diag_status": "abnormal" if diag_hit else "normal",
                "score": mx,
                "raw_labels": [b["description"][:80] for b in hit_boxes[:3]],
                "boxes_px": hit_boxes,
                "severe": sev,
            }
        elif region_kind == "face":
            if is_grpo:
                thr = rules["sdg_grpo"]["face_artifact_imp_thresh"]
                hit_boxes = [b for b in boxes_px if (b["importance"] or 0.0) >= thr and (b["category"] == "face" or b["category"] == "other")]
                mx = max([b["importance"] or 0.0 for b in boxes_px], default=0.0)
                sev = mx >= rules["sdg_grpo"]["hand_severe_imp_thresh"]
            else:
                hit_boxes = [b for b in boxes_px if b["category"] in ("face", "other")]
                mx = float(len(hit_boxes))
                sev = len(hit_boxes) > 0
            st = "abnormal" if hit_boxes else "normal"
            return {
                "screen_status": st,
                "diag_status": st,
                "score": mx,
                "raw_labels": [b["description"][:80] for b in hit_boxes[:3]],
                "boxes_px": hit_boxes,
                "severe": sev,
            }
        else:  # full image
            extra_hits = [b for b in boxes_px if affirmative_regex_match(b["description"], rules["sdg_grpo"]["extra_limb_desc_regex"])]
            if is_grpo:
                thr = rules["sdg_grpo"]["whole_body_imp_thresh"]
                mx = max([b["importance"] or 0.0 for b in extra_hits], default=0.0)
                all_mx = max([b["importance"] or 0.0 for b in boxes_px], default=0.0)
                st = "abnormal" if len(extra_hits) > 0 else "normal"
                sev = len(extra_hits) > 0 and mx >= 40.0
            else:
                mx = float(len(extra_hits))
                all_mx = float(len(boxes_px))
                st = "abnormal" if len(extra_hits) > 0 else "normal"
                sev = len(extra_hits) > 0
            return {
                "screen_status": st,
                "diag_status": st,
                "score": mx,
                "all_artifact_max": all_mx,
                "raw_labels": [b["description"][:80] for b in extra_hits[:3]],
                "boxes_px": boxes_px,
                "severe": sev,
            }

    if arm_key == "6_异常热图_DiffDoctor":
        hm = np.load(rec["heatmap_path"]).astype(np.float32)
        if region_kind in ("hand", "face") and target_roi_xyxy is not None and orig_wh is not None:
            fw, fh = orig_wh
            x0, y0, x1, y1 = target_roi_xyxy
            hx0 = max(0, min(511, int(x0 * 512 / fw)))
            hx1 = max(hx0 + 1, min(512, int(math.ceil(x1 * 512 / fw))))
            hy0 = max(0, min(511, int(y0 * 512 / fh)))
            hy1 = max(hy0 + 1, min(512, int(math.ceil(y1 * 512 / fh))))
            patch = hm[hy0:hy1, hx0:hx1]
            mx = float(patch.max()) if patch.size else 0.0
            mean_v = float(patch.mean()) if patch.size else 0.0
            cov = float((patch >= rules["diffdoctor"]["pixel_positive_thresh"]).mean()) if patch.size else 0.0
            thr = rules["diffdoctor"]["hand_roi_max_thresh"] if region_kind == "hand" else rules["diffdoctor"]["face_roi_max_thresh"]
            return {
                "screen_status": "abnormal" if mx >= thr else "normal",
                "diag_status": "N/A",  # Heatmap does not classify defect types
                "score": round(mx, 5),
                "roi_mean": round(mean_v, 5),
                "roi_area_ge_thr": round(cov, 5),
                "raw_labels": [],
                "boxes_px": [],
                "severe": mx >= 0.45,
            }
        else:
            p99 = float(rec["stats"]["p99"])
            mx = float(rec["stats"]["max"])
            st = "abnormal" if (p99 >= rules["diffdoctor"]["whole_body_p99_thresh"] and mx >= rules["diffdoctor"]["whole_body_max_thresh"]) else "normal"
            return {
                "screen_status": st,
                "diag_status": "N/A",
                "score": round(p99, 5),
                "global_max": round(mx, 5),
                "raw_labels": [],
                "boxes_px": [],
                "severe": st == "abnormal",
            }

    raise ValueError(f"Unknown arm_key: {arm_key}")


def evaluate_glimmer_dir(result_dir: Path, bref: dict[str, Any], tasks: list[str]) -> dict[str, Any]:
    """Independently re-compute Glimmer D2 or D2_xhigh metrics from real JSON files (never reading dry_run_audit)."""
    if not result_dir.is_dir():
        return {"status": "not_run", "valid_files": 0}
    hand_recs = []
    wb_recs = []
    valid_n = 0
    invalid_n = 0
    sigs = set()
    efforts = set()
    elapseds = []
    tokens = []
    for tid in tasks:
        for cid in [f"C{i:02d}" for i in range(1, 9)]:
            p = result_dir / tid / f"{cid}_run1.json"
            if not p.is_file():
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            if d.get("status") != "ok" or not d.get("protocol_valid", True) or not isinstance(d.get("parsed"), dict):
                invalid_n += 1
                continue
            valid_n += 1
            if d.get("eval_signature_sha256"):
                sigs.add(d["eval_signature_sha256"])
            if d.get("reasoning_effort"):
                efforts.add(d["reasoning_effort"])
            if isinstance(d.get("elapsed_s"), (int, float)):
                elapseds.append(float(d["elapsed_s"]))
            usage = d.get("usage") or {}
            if isinstance(usage.get("total_tokens"), (int, float)):
                tokens.append(float(usage["total_tokens"]))

            parsed = d["parsed"]
            # Whole body
            wb = parsed.get("overall_naturalness", {})
            wb_gt = bref[tid]["whole_body"][cid]
            wb_pred_abn = bool(wb.get("severe_whole_body_defect") or wb.get("decision") == "eliminate")
            wb_recs.append(
                {
                    "task_id": tid,
                    "gt_pos": wb_gt == "confirmed_whole_body_deformity",
                    "gt_group": wb_gt,
                    "pred_status": "abnormal" if wb_pred_abn else ("unassessable" if wb.get("decision") == "hold_uncertain" else "normal"),
                }
            )
            # Hands
            hands_by_reg = {h["region_id"]: h for h in parsed.get("hands", []) if isinstance(h, dict) and "region_id" in h}
            for reg in ("p1:left_hand", "p1:right_hand", "p2:left_hand", "p2:right_hand"):
                flbl = bref[tid]["finger_separation"][f"{cid}_{reg}"]
                gt_pos = True if flbl in ("fused_fingers", "narrow_adhesion") else (False if flbl in ("normal_closed_fingers", "natural_separated") else None)
                h = hands_by_reg.get(reg)
                if not h:
                    pst = "technical_failure"
                else:
                    fs = (h.get("attributes") or {}).get("finger_separation") or {}
                    fs_eval = fs.get("evaluable")
                    fs_score = fs.get("score")
                    if fs_eval is False or fs_score is None:
                        pst = "unassessable"
                    elif fs_score <= 2:
                        pst = "abnormal"
                    else:
                        pst = "normal"
                hand_recs.append({"task_id": tid, "gt_pos": gt_pos, "gt_group": flbl, "pred_status": pst})

    return {
        "status": "evaluated" if valid_n > 0 else "not_run",
        "dir": str(result_dir),
        "valid_files": valid_n,
        "invalid_files": invalid_n,
        "unique_signatures": sorted(sigs),
        "reasoning_efforts": sorted(efforts),
        "mean_elapsed_s": round(float(np.mean(elapseds)), 2) if elapseds else None,
        "mean_tokens": round(float(np.mean(tokens)), 1) if tokens else None,
        "finger_separation": evaluate_binary_bucket(hand_recs) if hand_recs else None,
        "whole_body": evaluate_binary_bucket(wb_recs) if wb_recs else None,
    }


def compute_baseline_ordering(tid: str, v3_root: Path) -> tuple[list[str] | None, str]:
    """Deterministic baseline 8-candidate ordering from V3 specialist_signals.json (0.5*mean_face_cos + 0.5*mean_hand_gesture)."""
    sp = v3_root / f"dataset/{tid}/specialist_signals.json"
    if not sp.is_file():
        return None, "missing_specialist_signals"
    data = json.loads(sp.read_text(encoding="utf-8"))
    if not data.get("available"):
        return None, "specialist_signals_unavailable"
    by_cid = data.get("by_cid", {})
    if len(by_cid) != 8:
        return None, f"incomplete_cids_{len(by_cid)}"
    scored = []
    for cid, c in by_cid.items():
        f_vals = [v for v in (c.get("face_cosine_mapped_01") or {}).values() if isinstance(v, (int, float))]
        h_vals = [v for v in (c.get("hand_gesture_01") or {}).values() if isinstance(v, (int, float))]
        f_mean = float(np.mean(f_vals)) if f_vals else None
        h_mean = float(np.mean(h_vals)) if h_vals else None
        if f_mean is not None and h_mean is not None:
            sc = 0.5 * f_mean + 0.5 * h_mean
        elif h_mean is not None:
            sc = h_mean
        elif f_mean is not None:
            sc = f_mean
        else:
            sc = -1.0
        scored.append((sc, cid))
    if all(sc < 0 for sc, _ in scored):
        return None, "no_scorable_specialist_signals"
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [cid for _, cid in scored], "specialist_signals_face_hand_avg"


def run_8_choose_1_replay(
    tasks: list[str],
    bref: dict[str, Any],
    norm_preds: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    v3_root: Path,
) -> dict[str, Any]:
    """Replay 8-choose-1 selection strategies on identical frozen baseline ranking:
    0) Baseline (no new gate)
    1) Pure Vision (HADM-L + HADM-G severe threshold)
    2) Pure Vision + Local VLM Review (HADM alerts confirmed by MagicAssessor on same region; disagreements -> human_review)
    3) Full Local VLM Scan (MagicAssessor on all candidates/regions without HADM primary screener)
    4) Pure Vision + SDG-SFT Review (if SDG-SFT available)
    """
    has_hadm_l = bool(norm_preds.get("1_纯视觉局部异常_HADM-L"))
    has_hadm_g = bool(norm_preds.get("2_纯视觉额外部位_HADM-G"))
    has_magic = bool(norm_preds.get("3_手脸分类_MagicAssessor"))
    has_sft = bool(norm_preds.get("5_缺陷框_SDG-SFT"))
    has_diff = bool(norm_preds.get("6_异常热图_DiffDoctor"))

    def is_gt_severe_cand(tid: str, cid: str) -> bool:
        if bref[tid]["whole_body"][cid] == "confirmed_whole_body_deformity":
            return True
        for reg in ("p1:left_hand", "p1:right_hand", "p2:left_hand", "p2:right_hand"):
            if bref[tid]["finger_separation"][f"{cid}_{reg}"] == "fused_fingers":
                return True
        return False

    def is_gt_clean_cand(tid: str, cid: str) -> bool:
        if bref[tid]["whole_body"][cid] != "normal_body":
            return False
        for reg in ("p1:left_hand", "p1:right_hand", "p2:left_hand", "p2:right_hand"):
            if bref[tid]["finger_separation"][f"{cid}_{reg}"] in ("fused_fingers", "narrow_adhesion"):
                return False
        return True

    def vision_alert_regions(tid: str, cid: str) -> list[str]:
        alerts = []
        if has_hadm_g:
            g = norm_preds["2_纯视觉额外部位_HADM-G"].get((tid, cid, "full"))
            if g and g.get("severe"):
                alerts.append("full")
        if has_hadm_l:
            for reg in ("p1:left_hand", "p1:right_hand", "p2:left_hand", "p2:right_hand", "p1:face", "p2:face"):
                hl = norm_preds["1_纯视觉局部异常_HADM-L"].get((tid, cid, reg))
                if hl and hl.get("severe"):
                    alerts.append(reg)
        return alerts

    def diffdoctor_alert_regions(tid: str, cid: str) -> list[str]:
        alerts = []
        if has_diff:
            df = norm_preds["6_异常热图_DiffDoctor"].get((tid, cid, "full"))
            if df and df.get("severe"):
                alerts.append("full")
            for reg in ("p1:left_hand", "p1:right_hand", "p2:left_hand", "p2:right_hand", "p1:face", "p2:face"):
                dl = norm_preds["6_异常热图_DiffDoctor"].get((tid, cid, reg))
                if dl and dl.get("severe"):
                    alerts.append(reg)
        return alerts

    def vlm_confirms_region(vlm_arm: str, tid: str, cid: str, reg: str) -> bool:
        r = norm_preds.get(vlm_arm, {}).get((tid, cid, reg))
        return bool(r and r.get("severe"))

    strategies = ["0_基线_无新增拦截"]
    if has_hadm_l or has_hadm_g:
        strategies.append("1_纯视觉拦截_HADM")
    if (has_hadm_l or has_hadm_g) and has_magic:
        strategies.append("2_纯视觉初筛加VLM复核_HADM+MagicAssessor")
    if has_magic:
        strategies.append("3_全量VLM扫描_MagicAssessor")
    if (has_hadm_l or has_hadm_g) and has_sft:
        strategies.append("4_纯视觉初筛加VLM复核_HADM+SDG-SFT")
    if has_diff and has_magic:
        strategies.append("5_纯视觉热图初筛加VLM复核_DiffDoctor+MagicAssessor")

    summary: dict[str, Any] = {}
    skipped_tasks = []
    task_orders: dict[str, list[str]] = {}
    for tid in tasks:
        order, reason = compute_baseline_ordering(tid, v3_root)
        if order is None:
            skipped_tasks.append({"task_id": tid, "reason": reason})
        else:
            task_orders[tid] = order

    for strat in strategies:
        top1_severe = 0
        top1_clean = 0
        good_killed = 0
        all_rejected_groups = 0
        vlm_review_calls = 0
        human_review_disagreements = 0
        per_task_out = {}

        for tid, order in sorted(task_orders.items()):
            chosen = None
            killed_good_this = 0
            disagree_this = 0
            calls_this = 0
            for cid in order:
                reject = False
                if strat == "0_基线_无新增拦截":
                    reject = False
                elif strat == "1_纯视觉拦截_HADM":
                    reject = len(vision_alert_regions(tid, cid)) > 0
                elif strat == "2_纯视觉初筛加VLM复核_HADM+MagicAssessor":
                    alerts = vision_alert_regions(tid, cid)
                    if alerts:
                        calls_this += len(alerts)
                        confirmed = [reg for reg in alerts if vlm_confirms_region("3_手脸分类_MagicAssessor", tid, cid, reg)]
                        if confirmed:
                            reject = True
                        else:
                            disagree_this += 1
                            reject = False  # Disagreement sent to human review; do not auto-kill
                elif strat == "3_全量VLM扫描_MagicAssessor":
                    regs = ["full", "p1:left_hand", "p1:right_hand", "p2:left_hand", "p2:right_hand", "p1:face", "p2:face"]
                    calls_this += len(regs)
                    reject = any(vlm_confirms_region("3_手脸分类_MagicAssessor", tid, cid, reg) for reg in regs)
                elif strat == "4_纯视觉初筛加VLM复核_HADM+SDG-SFT":
                    alerts = vision_alert_regions(tid, cid)
                    if alerts:
                        calls_this += len(alerts)
                        confirmed = [reg for reg in alerts if vlm_confirms_region("5_缺陷框_SDG-SFT", tid, cid, reg)]
                        if confirmed:
                            reject = True
                        else:
                            disagree_this += 1
                            reject = False
                elif strat == "5_纯视觉热图初筛加VLM复核_DiffDoctor+MagicAssessor":
                    alerts = diffdoctor_alert_regions(tid, cid)
                    if alerts:
                        calls_this += len(alerts)
                        confirmed = [reg for reg in alerts if vlm_confirms_region("3_手脸分类_MagicAssessor", tid, cid, reg)]
                        if confirmed:
                            reject = True
                        else:
                            disagree_this += 1
                            reject = False

                if reject:
                    if is_gt_clean_cand(tid, cid):
                        killed_good_this += 1
                    continue
                chosen = cid
                break

            if chosen is None:
                all_rejected_groups += 1
                chosen_severe = False
                chosen_clean = False
            else:
                chosen_severe = is_gt_severe_cand(tid, chosen)
                chosen_clean = is_gt_clean_cand(tid, chosen)
                if chosen_severe:
                    top1_severe += 1
                if chosen_clean:
                    top1_clean += 1
            good_killed += killed_good_this
            vlm_review_calls += calls_this
            human_review_disagreements += disagree_this
            per_task_out[tid] = {
                "baseline_top1": order[0],
                "selected": chosen,
                "selected_has_severe_gt": chosen_severe,
                "selected_is_clean_gt": chosen_clean,
                "good_killed_before_pick": killed_good_this,
                "vlm_review_calls": calls_this,
                "human_review_disagreements": disagree_this,
            }

        summary[strat] = {
            "tasks_evaluated": len(task_orders),
            "top1_still_severe": top1_severe,
            "top1_clean": top1_clean,
            "good_candidates_falsely_killed": good_killed,
            "all_8_rejected_groups": all_rejected_groups,
            "total_vlm_review_calls": vlm_review_calls,
            "human_review_disagreements": human_review_disagreements,
            "per_task": per_task_out,
        }

    # Audit unalerted severe samples (HADM misses caught by Full VLM)
    unalerted_severe = []
    if (has_hadm_l or has_hadm_g) and has_magic:
        for tid in sorted(task_orders.keys()):
            for cid in task_orders[tid]:
                if is_gt_severe_cand(tid, cid) and len(vision_alert_regions(tid, cid)) == 0:
                    vlm_regs = [
                        reg
                        for reg in ("full", "p1:left_hand", "p1:right_hand", "p2:left_hand", "p2:right_hand")
                        if vlm_confirms_region("3_手脸分类_MagicAssessor", tid, cid, reg)
                    ]
                    unalerted_severe.append({"task_id": tid, "candidate_id": cid, "magicassessor_caught_regions": vlm_regs})

    return {
        "tasks_with_ordering": sorted(task_orders.keys()),
        "skipped_tasks": skipped_tasks,
        "strategies": summary,
        "unalerted_severe_spot_check": unalerted_severe,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-tag", default="20261225")
    parser.add_argument("--out-json", type=Path, default=EXP_ROOT / "output/20261225/evaluation_summary_all_arms.json")
    args = parser.parse_args()

    out_root = EXP_ROOT / "output" / args.run_tag
    priv_map = json.loads((EXP_ROOT / "private/anon_mapping.json").read_text(encoding="utf-8"))
    by_anon = priv_map["by_anon_id"]
    priv_by_key = {(v["task_id"], v["candidate_id"], v["region_id"]): v for v in by_anon.values()}
    bref = json.loads((V3_ROOT / "data/v3_blind_visual_reference.json").read_text(encoding="utf-8"))["tasks"]

    # Unreviewed machine face blind supplement (kept strictly separate!)
    face_sup_path = EXP_ROOT / "data/machine_blind_face_supplement_unreviewed.json"
    face_sup = json.loads(face_sup_path.read_text(encoding="utf-8"))
    face_label_to_anon = priv_map["face_sheet_label_to_anon_id"]
    face_gt_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for flbl, info in face_sup["by_sheet_label"].items():
        aid = face_label_to_anon[flbl]
        m = by_anon[aid]
        face_gt_by_key[(m["task_id"], m["candidate_id"], m["region_id"])] = info

    arm_names = [
        "1_纯视觉局部异常_HADM-L",
        "2_纯视觉额外部位_HADM-G",
        "3_手脸分类_MagicAssessor",
        "4_缺陷框_SDG-GRPO",
        "5_缺陷框_SDG-SFT",
        "6_异常热图_DiffDoctor",
    ]
    all_tasks = [f"Task_{i:03d}" for i in range(1, 11)]
    splits = {
        "pilot_16": ["Task_002", "Task_007"],
        "rest_64": [t for t in all_tasks if t not in PILOT_TASKS],
        "task009_hist_regression_8": ["Task_009"],
        "excl_task009_72": [t for t in all_tasks if t != "Task_009"],
        "non_pilot_excl_task009_56": [t for t in all_tasks if t not in PILOT_TASKS and t != "Task_009"],
        "full_80": all_tasks,
    }

    # Save frozen rules
    (EXP_ROOT / "data/frozen_eval_rules.json").write_text(
        json.dumps(FROZEN_RULES, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    raw_preds_by_arm: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {}
    run_metas: dict[str, Any] = {}
    sdg_coord_checks: dict[str, Any] = {}
    norm_preds: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {}

    for arm in arm_names:
        arm_dir = out_root / arm
        preds_anon = load_jsonl_by_anon(arm_dir / "predictions.jsonl")
        if (arm_dir / "run_meta.json").is_file():
            run_metas[arm] = json.loads((arm_dir / "run_meta.json").read_text(encoding="utf-8"))
        by_key = {}
        for aid, rec in preds_anon.items():
            if aid in by_anon:
                m = by_anon[aid]
                by_key[(m["task_id"], m["candidate_id"], m["region_id"])] = rec
        raw_preds_by_arm[arm] = by_key

        coord_order = "xyxy_0_1000"
        if arm in ("4_缺陷框_SDG-GRPO", "5_缺陷框_SDG-SFT") and by_key:
            chk = detect_sdg_coord_order(by_key, priv_by_key, PILOT_TASKS)
            sdg_coord_checks[arm] = chk
            coord_order = chk["verified_coord_order"]

        arm_norm: dict[tuple[str, str, str], dict[str, Any]] = {}
        if by_key:
            for tid in all_tasks:
                for cid in [f"C{i:02d}" for i in range(1, 9)]:
                    # Full image
                    if (tid, cid, "full") in by_key:
                        arm_norm[(tid, cid, "full")] = normalize_arm_item(
                            arm, by_key[(tid, cid, "full")], "full", FROZEN_RULES, sdg_coord_order=coord_order
                        )
                    # Local hands & faces
                    for reg in ("p1:left_hand", "p1:right_hand", "p2:left_hand", "p2:right_hand", "p1:face", "p2:face"):
                        kind = "hand" if "hand" in reg else "face"
                        if arm == "6_异常热图_DiffDoctor":
                            frec = by_key.get((tid, cid, "full"))
                            if frec is not None:
                                m = priv_by_key[(tid, cid, reg)]
                                arm_norm[(tid, cid, reg)] = normalize_arm_item(
                                    arm, frec, kind, FROZEN_RULES, target_roi_xyxy=m["crop_xyxy"], orig_wh=m["orig_wh"]
                                )
                        elif (tid, cid, reg) in by_key:
                            arm_norm[(tid, cid, reg)] = normalize_arm_item(
                                arm, by_key[(tid, cid, reg)], kind, FROZEN_RULES, sdg_coord_order=coord_order
                            )
        norm_preds[arm] = arm_norm

    # Compute full metrics per arm & split
    arms_report: dict[str, Any] = {}
    fused_4_cases = []
    for tid in all_tasks:
        for hk, lbl in bref[tid]["finger_separation"].items():
            if lbl == "fused_fingers":
                cid, reg = hk.split("_", 1)
                fused_4_cases.append((tid, cid, reg))

    for arm in arm_names:
        arm_norm = norm_preds[arm]
        n_loaded = len(raw_preds_by_arm[arm])
        if n_loaded == 0:
            arms_report[arm] = {"status": "not_run", "predictions_count": 0}
            continue

        arm_splits_out: dict[str, Any] = {}
        for sname, stasks in splits.items():
            hand_screen_recs = []
            hand_diag_recs = []
            wb_recs = []
            face_unrev_recs = []
            full_loc_tp = full_loc_fp = full_loc_fn = 0
            sent_to_review_22_hit = 0
            sent_to_review_22_tot = 0

            for tid in stasks:
                for cid in [f"C{i:02d}" for i in range(1, 9)]:
                    # Whole body
                    wb_gt = bref[tid]["whole_body"][cid]
                    wb_pred = arm_norm.get((tid, cid, "full"))
                    if wb_pred is not None:
                        wb_recs.append(
                            {
                                "task_id": tid,
                                "gt_pos": wb_gt == "confirmed_whole_body_deformity",
                                "gt_group": wb_gt,
                                "pred_status": wb_pred["screen_status"],
                            }
                        )

                    # Full-image box localization (IoU>=0.5) for hand positives (arms that emit boxes on full images)
                    if wb_pred is not None and arm in ("1_纯视觉局部异常_HADM-L", "4_缺陷框_SDG-GRPO", "5_缺陷框_SDG-SFT"):
                        gt_hand_boxes = []
                        for reg in ("p1:left_hand", "p1:right_hand", "p2:left_hand", "p2:right_hand"):
                            if bref[tid]["finger_separation"][f"{cid}_{reg}"] in ("fused_fingers", "narrow_adhesion"):
                                gt_hand_boxes.append({"box_xyxy": priv_by_key[(tid, cid, reg)]["crop_xyxy"], "category": "hand"})
                        pred_hand_boxes = [b for b in wb_pred.get("boxes_px", []) if b.get("category") == "hand"]
                        m_res = match_one_to_one_iou(gt_hand_boxes, pred_hand_boxes, iou_thresh=0.50)
                        full_loc_tp += m_res["tp"]
                        full_loc_fp += m_res["fp"]
                        full_loc_fn += m_res["fn"]

                    # Local Hands
                    if arm != "2_纯视觉额外部位_HADM-G":
                        for reg in ("p1:left_hand", "p1:right_hand", "p2:left_hand", "p2:right_hand"):
                            flbl = bref[tid]["finger_separation"][f"{cid}_{reg}"]
                            gt_pos = True if flbl in ("fused_fingers", "narrow_adhesion") else (False if flbl in ("normal_closed_fingers", "natural_separated") else None)
                            hp = arm_norm.get((tid, cid, reg))
                            if hp is not None:
                                hand_screen_recs.append({"task_id": tid, "gt_pos": gt_pos, "gt_group": flbl, "pred_status": hp["screen_status"]})
                                if hp["diag_status"] != "N/A":
                                    hand_diag_recs.append({"task_id": tid, "gt_pos": gt_pos, "gt_group": flbl, "pred_status": hp["diag_status"]})
                                if gt_pos is True:
                                    sent_to_review_22_tot += 1
                                    if hp["screen_status"] == "abnormal":
                                        sent_to_review_22_hit += 1

                        # Local Faces (STRICTLY tagged as unreviewed agent blind supplement!)
                        for reg in ("p1:face", "p2:face"):
                            fgt = face_gt_by_key[(tid, cid, reg)]
                            fp = arm_norm.get((tid, cid, reg))
                            if fp is not None:
                                face_unrev_recs.append(
                                    {
                                        "task_id": tid,
                                        "gt_pos": bool(fgt["is_deformed"]),
                                        "gt_group": fgt["label"],
                                        "pred_status": fp["screen_status"],
                                    }
                                )

            arm_splits_out[sname] = {
                "whole_body": evaluate_binary_bucket(wb_recs) if wb_recs else "N/A",
                "hand_crop_screening": evaluate_binary_bucket(hand_screen_recs) if hand_screen_recs else "N/A",
                "hand_crop_finger_diagnosis": evaluate_binary_bucket(hand_diag_recs) if hand_diag_recs else "N/A",
                "finger_pos_sent_to_review": {
                    "hit": sent_to_review_22_hit,
                    "total": sent_to_review_22_tot,
                    "rate": safe_rate(sent_to_review_22_hit, sent_to_review_22_tot),
                }
                if sent_to_review_22_tot > 0
                else "N/A",
                "full_image_hand_box_iou05": {
                    "tp": full_loc_tp,
                    "fp": full_loc_fp,
                    "fn": full_loc_fn,
                    "precision": safe_rate(full_loc_tp, full_loc_tp + full_loc_fp),
                    "recall": safe_rate(full_loc_tp, full_loc_tp + full_loc_fn),
                }
                if arm in ("1_纯视觉局部异常_HADM-L", "4_缺陷框_SDG-GRPO", "5_缺陷框_SDG-SFT")
                else "N/A",
                "face_crop_unreviewed_machine_blind": evaluate_binary_bucket(face_unrev_recs) if face_unrev_recs else "N/A",
            }

        # Detailed 4 fused_fingers showcase
        fused_detail = {}
        for tid, cid, reg in fused_4_cases:
            hp = arm_norm.get((tid, cid, reg))
            fused_detail[f"{tid}_{cid}_{reg}"] = hp if hp is not None else "N/A"

        # Runtime & resource summary
        elaps = [float(r["elapsed_s"]) for r in raw_preds_by_arm[arm].values() if isinstance(r.get("elapsed_s"), (int, float))]
        fails = sum(1 for r in raw_preds_by_arm[arm].values() if r.get("parse_error"))
        arms_report[arm] = {
            "status": "evaluated",
            "predictions_count": n_loaded,
            "technical_failures": fails,
            "technical_failure_rate": safe_rate(fails, n_loaded),
            "mean_elapsed_s_per_input": round(float(np.mean(elaps)), 4) if elaps else None,
            "run_meta": run_metas.get(arm),
            "coord_order_check": sdg_coord_checks.get(arm),
            "splits": arm_splits_out,
            "fused_4_cases": fused_detail,
        }

    # Repeatability & JPEG sensitivity audit for SDG-GRPO
    sdg_png = raw_preds_by_arm.get("4_缺陷框_SDG-GRPO", {})
    sdg_rep_anon = load_jsonl_by_anon(out_root / "4_缺陷框_SDG-GRPO_一致性复测/predictions.jsonl")
    sdg_jpg_anon = load_jsonl_by_anon(out_root / "4_缺陷框_SDG-GRPO_JPEG敏感性对照/predictions.jsonl")
    rep_check = {"available": False}
    if sdg_rep_anon:
        exact_txt = 0
        exact_box_cnt = 0
        same_decision = 0
        n_cmp = 0
        for aid, r2 in sdg_rep_anon.items():
            m = by_anon[aid]
            r1 = sdg_png.get((m["task_id"], m["candidate_id"], m["region_id"]))
            if not r1:
                continue
            n_cmp += 1
            if r1.get("raw_response") == r2.get("raw_response"):
                exact_txt += 1
            b1 = [b for b in (r1.get("boxes") or []) if b.get("label") == "artifact"]
            b2 = [b for b in (r2.get("boxes") or []) if b.get("label") == "artifact"]
            if len(b1) == len(b2):
                exact_box_cnt += 1
            m1 = max([b.get("importance") or 0 for b in b1], default=0) >= 60
            m2 = max([b.get("importance") or 0 for b in b2], default=0) >= 60
            if m1 == m2:
                same_decision += 1
        rep_check = {
            "available": True,
            "n_compared": n_cmp,
            "exact_raw_text_match": f"{exact_txt}/{n_cmp}",
            "exact_artifact_count_match": f"{exact_box_cnt}/{n_cmp}",
            "same_imp60_decision": f"{same_decision}/{n_cmp}",
        }

    jpg_check = {"available": False}
    if sdg_jpg_anon:
        exact_txt = 0
        same_decision = 0
        n_cmp = 0
        imp_diffs = []
        for aid, rj in sdg_jpg_anon.items():
            m = by_anon[aid]
            rp = sdg_png.get((m["task_id"], m["candidate_id"], m["region_id"]))
            if not rp:
                continue
            n_cmp += 1
            if rp.get("raw_response") == rj.get("raw_response"):
                exact_txt += 1
            bp = [b for b in (rp.get("boxes") or []) if b.get("label") == "artifact"]
            bj = [b for b in (rj.get("boxes") or []) if b.get("label") == "artifact"]
            mp = max([b.get("importance") or 0 for b in bp], default=0.0)
            mj = max([b.get("importance") or 0 for b in bj], default=0.0)
            imp_diffs.append(abs(mp - mj))
            if (mp >= 60) == (mj >= 60):
                same_decision += 1
        jpg_check = {
            "available": True,
            "n_compared": n_cmp,
            "exact_raw_text_match": f"{exact_txt}/{n_cmp}",
            "same_imp60_decision": f"{same_decision}/{n_cmp}",
            "same_imp60_rate": safe_rate(same_decision, n_cmp),
            "mean_abs_max_imp_diff": round(float(np.mean(imp_diffs)), 3) if imp_diffs else None,
        }

    # HADM-L format & color-order sensitivity controls (PNG+BGR and JPG+RGB)
    hadm_controls: dict[str, Any] = {}
    for cname, cdir in [
        ("hadm_l_png_bgr_control", out_root / "1_纯视觉局部异常_HADM-L_PNG对照/predictions.jsonl"),
        ("hadm_l_jpg_rgb_control", out_root / "1_纯视觉局部异常_HADM-L_RGB对照/predictions.jsonl"),
    ]:
        c_anon = load_jsonl_by_anon(cdir)
        if not c_anon:
            continue
        pos_s, neg_s, full_s = [], [], []
        for aid, rec in c_anon.items():
            if aid not in by_anon:
                continue
            m = by_anon[aid]
            reg = m["region_id"]
            if reg == "full":
                full_s.append(float(rec.get("max_score", 0.0)))
            elif "hand" in reg:
                mx = max([float(d["score"]) for d in rec.get("detections", []) if d["class_name"] == "hand"], default=0.0)
                flbl = bref[m["task_id"]]["finger_separation"][f"{m['candidate_id']}_{reg}"]
                if flbl in ("fused_fingers", "narrow_adhesion"):
                    pos_s.append(mx)
                elif flbl in ("normal_closed_fingers", "natural_separated"):
                    neg_s.append(mx)
        by_th = {}
        for th in (0.10, 0.20, 0.35, 0.55):
            tp = sum(s >= th for s in pos_s)
            fp = sum(s >= th for s in neg_s)
            by_th[f"th_{th:.2f}"] = {
                "hand_tp": tp,
                "hand_pos_total": len(pos_s),
                "hand_recall": safe_rate(tp, len(pos_s)),
                "norm_fp": fp,
                "norm_neg_total": len(neg_s),
                "norm_fp_rate": safe_rate(fp, len(neg_s)),
            }
        hadm_controls[cname] = {
            "n_records": len(c_anon),
            "full_max_score": max(full_s) if full_s else 0.0,
            "thresholds": by_th,
        }

    # Glimmer D2 & D2_xhigh independent verification on Pilot 16
    glimmer_d2 = evaluate_glimmer_dir(V3_ROOT / "results/D2", bref, PILOT_TASKS)
    glimmer_d2_xhigh = evaluate_glimmer_dir(V3_ROOT / "results/D2_xhigh", bref, PILOT_TASKS)

    # Face ID summary
    face_id_path = EXP_ROOT / "output/face_id_comparison/face_id_comparison_80.json"
    face_id_summary = json.loads(face_id_path.read_text(encoding="utf-8")) if face_id_path.is_file() else None

    # 8-choose-1 replay on all 10 tasks (80 imgs) and on excl Task_009 (72 imgs)
    replay_80 = run_8_choose_1_replay(all_tasks, bref, norm_preds, V3_ROOT)
    replay_72 = run_8_choose_1_replay([t for t in all_tasks if t != "Task_009"], bref, norm_preds, V3_ROOT)

    final_report = {
        "schema": "dual_v3_defect_full_evaluation_v1",
        "script_sha256": sha256_file(Path(__file__)),
        "frozen_rules": FROZEN_RULES,
        "arms": arms_report,
        "sdg_grpo_repeatability_check": rep_check,
        "sdg_grpo_jpeg_sensitivity_check": jpg_check,
        "hadm_l_format_and_color_controls": hadm_controls,
        "glimmer_d2_pilot16_recheck": glimmer_d2,
        "glimmer_d2_xhigh_pilot16_recheck": glimmer_d2_xhigh,
        "face_id_comparison_summary": {
            "summary": face_id_summary["summary"],
            "v2_blind_identity_agreement": face_id_summary["v2_blind_identity_agreement"],
        }
        if face_id_summary
        else None,
        "eight_choose_one_replay_full80": replay_80,
        "eight_choose_one_replay_excl_task009_72": replay_72,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(final_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Compact console summary
    print("=== EVALUATION SUMMARY WRITTEN ->", args.out_json, "===")
    for arm, info in arms_report.items():
        if info["status"] != "evaluated":
            print(f"  {arm}: NOT RUN")
            continue
        sp80 = info["splits"]["full_80"]
        hc = sp80["hand_crop_screening"]
        wb = sp80["whole_body"]
        hc_str = f"hand_rec={hc['recall']}({hc['tp']}/{hc['pos_total']}) normFP={hc['normal_fp_rate']}({hc['fp']}/{hc['neg_total']})" if isinstance(hc, dict) else "N/A"
        wb_str = f"wb_rec={wb['recall']}({wb['tp']}/{wb['pos_total']}) wbFP={wb['normal_fp_rate']}({wb['fp']}/{wb['neg_total']})" if isinstance(wb, dict) else "N/A"
        print(f"  {arm} (n={info['predictions_count']}): {hc_str} | {wb_str}")
    print("  Glimmer D2 (pilot16):", glimmer_d2["valid_files"], "finger_rec=", glimmer_d2["finger_separation"]["recall"] if glimmer_d2.get("finger_separation") else None, "wb_rec=", glimmer_d2["whole_body"]["recall"] if glimmer_d2.get("whole_body") else None)
    print("  Glimmer D2_xhigh (pilot16):", glimmer_d2_xhigh["valid_files"], "finger_rec=", glimmer_d2_xhigh["finger_separation"]["recall"] if glimmer_d2_xhigh.get("finger_separation") else None, "wb_rec=", glimmer_d2_xhigh["whole_body"]["recall"] if glimmer_d2_xhigh.get("whole_body") else None)
    print("  SDG repeatability:", rep_check)
    print("  SDG JPEG sensitivity:", jpg_check)


if __name__ == "__main__":
    main()
