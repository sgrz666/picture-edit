#!/usr/bin/env python3
"""V3 Stage 3 Reward Fusion, Whole-Image Disqualification, Spatial Budget Allocation & 11-Metric Benchmark Evaluator.

Remediated for Gate 1 Review:
- P0-1: Re-verifies ALL 6 validity gates (`evaluate_stage1_job_validity` / `evaluate_stage2_job_validity`)
  before any candidate may enter group stats, rankings, fusion, or loss. Invalid scorer outputs are
  strictly separated (`record_state="invalid"`, `eligibility.status="invalid_scorer"`) from bad images.
- P0-2: Loads per-arm isolated Stage 2 rankings (`S2_{layout}_{arm}`) and records exact board path,
  board SHA256, and `excluded_before_stage2` provenance.
- P1-1: Explicit candidate states (`not_run`, `invalid`, `eliminated`, `hold_uncertain`, `evaluated`)
  and per-region `unevaluable`. Unrun arms return `arm_status="not_run"` and `None` (`N/A`) for quality
  metrics rather than bogus FN/TN confusion matrix numbers!
- P1-2: Preserves BOTH archived V2 `protocol_valid` (e.g. 39/40) AND locked V2 revalidation (40/40)
  with revalidator version, SHA256, and per-sample discrepancy explanations (zero silent mutation).
- P1-3: Supports curated hard-sample pool evaluation (`v3_blind_visual_reference.json`), reporting
  independent image counts AND region counts separately across all categories.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Mapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import v3_protocol as proto

DEFAULT_OUT_ROOT = Path("/data/shangguanrz/pic-edit-experiments/RL/双人纯视觉质量评分与指缝奖励V3离线实验-20261224")

ARMS_META: dict[str, dict[str, Any]] = {
    "A1": {"model": "gemini", "variant": "V2_C1", "uses_finger_sep": False, "uses_elimination": False, "source": "v2_archive"},
    "A2": {"model": "glimmer", "variant": "V2_C2", "uses_finger_sep": False, "uses_elimination": False, "source": "v2_archive"},
    "B1": {"model": "gemini", "variant": "B", "uses_finger_sep": False, "uses_elimination": False, "source": "v3_run"},
    "B2": {"model": "glimmer", "variant": "B", "uses_finger_sep": False, "uses_elimination": False, "source": "v3_run"},
    "C1": {"model": "gemini", "variant": "C", "uses_finger_sep": True, "uses_elimination": False, "source": "v3_run"},
    "C2": {"model": "glimmer", "variant": "C", "uses_finger_sep": True, "uses_elimination": False, "source": "v3_run"},
    "D1": {"model": "gemini", "variant": "D", "uses_finger_sep": True, "uses_elimination": True, "source": "v3_run"},
    "D2": {"model": "glimmer", "variant": "D", "uses_finger_sep": True, "uses_elimination": True, "source": "v3_run"},
}
ALL_ARMS = tuple(ARMS_META.keys())

FACE_WEIGHTS = {"identity": 0.40, "structure": 0.25, "detail": 0.15, "cosine": 0.20}
HAND_WEIGHTS_V2 = {"topology": 0.30, "wrist": 0.20, "shape": 0.20, "texture": 0.10, "gesture": 0.20}
HAND_WEIGHTS_V3 = {
    "topology": 0.20,
    "finger_separation": 0.20,
    "wrist": 0.15,
    "shape": 0.15,
    "texture": 0.10,
    "gesture": 0.20,
}
INTERACTION_WEIGHTS = {"contact": 1.0}

FUSION_SCHEMES = {
    "R0_100_0": (1.0, 0.0),
    "R1_80_20": (0.8, 0.2),
    "R2_70_30": (0.7, 0.3),
    "R3_50_50": (0.5, 0.5),
}

FACE_AND_HAND_REGIONS = proto.FACE_REGIONS + proto.HAND_REGIONS
ALL_REGIONS_WITH_INTER = FACE_AND_HAND_REGIONS + ("p1_p2:interaction",)

# Locked V2 validator definition for transparent A1/A2 dual-check (P1-2)
V2_REVALIDATOR_VERSION = "v2_protocol_locked_20261222"
_V2_UNCONDITIONAL_SEVERE = frozenset((
    "extra_finger", "missing_finger", "fused_fingers", "wrist_disconnect",
    "hand_blob", "missing_hand", "double_features", "merged_hands",
))


def revalidate_v2_stage1_locked(parsed: Mapping[str, Any] | None, *, orig_task_id: str, candidate_id: str) -> tuple[bool, list[str]]:
    """Locked V2 Stage 1 validator matching V2's final `v2_protocol.validate_stage1_response`."""
    if not isinstance(parsed, Mapping):
        return False, ["missing_parsed"]
    errors: list[str] = []
    if parsed.get("schema_version") != "rl_reward_v2_stage1":
        errors.append(f"bad schema_version={parsed.get('schema_version')!r}")
    if parsed.get("task_id") != orig_task_id:
        errors.append(f"bad task_id={parsed.get('task_id')!r}")
    if parsed.get("candidate_id") != candidate_id:
        errors.append(f"bad candidate_id={parsed.get('candidate_id')!r}")
    faces = parsed.get("faces")
    hands = parsed.get("hands")
    if not isinstance(faces, list) or {f.get("region_id") for f in faces if isinstance(f, Mapping)} != set(proto.FACE_REGIONS):
        errors.append("faces missing required region_ids")
    if not isinstance(hands, list) or {h.get("region_id") for h in hands if isinstance(h, Mapping)} != set(proto.HAND_REGIONS):
        errors.append("hands missing required region_ids")

    def _is_sev_v2(row: Mapping[str, Any]) -> bool:
        diag = row.get("diagnosis") or row
        return bool(
            diag.get("severe_defect") is True
            or row.get("visibility") == "missing_abnormal"
            or diag.get("error_type") in _V2_UNCONDITIONAL_SEVERE
            or diag.get("severity") in ("severe", "critical")
        )

    def _chk(row: Mapping[str, Any], kind: str) -> None:
        rid = str(row.get("region_id", kind))
        ev = row.get("evaluable")
        if type(ev) is not bool:
            errors.append(f"{rid}: evaluable must be bool")
            return
        score = row.get("score")
        dist = row.get("score_distribution")
        if not ev:
            if score is not None or dist is not None:
                errors.append(f"{rid}: unevaluable must have null score & distribution")
            return
        if type(score) is not int or not 0 <= score <= 4:
            errors.append(f"{rid}: invalid score {score!r}")
        exp = proto.expected_score_from_dist(dist)
        if exp is None:
            errors.append(f"{rid}: invalid score_distribution")
        else:
            mx = max(dist[str(k)] for k in range(5))
            if score is not None and dist.get(str(score)) != mx:
                errors.append(f"{rid}: score not argmax")
        if _is_sev_v2(row):
            if score is not None and score > 1:
                errors.append(f"{rid}: severe defect score {score} > 1 cap")
            if isinstance(dist, Mapping) and any((dist.get(str(k)) or 0) > 0 for k in (2, 3, 4)):
                errors.append(f"{rid}: severe defect nonzero mass on 2/3/4")

    for f in (faces or []):
        if isinstance(f, Mapping):
            _chk(f, "face")
    for h in (hands or []):
        if isinstance(h, Mapping):
            _chk(h, "hand")
    inter = parsed.get("interaction")
    if isinstance(inter, Mapping):
        _chk(inter, "interaction")
    else:
        errors.append("missing interaction")
    return len(errors) == 0, errors


def _revalidator_sha256() -> str:
    import inspect
    return hashlib.sha256(inspect.getsource(revalidate_v2_stage1_locked).encode("utf-8")).hexdigest()


def zscore_channel(
    vals: Sequence[float | None],
    *,
    min_valid: int = 4,
    std_floor: float = 0.05,
) -> tuple[list[float], dict[str, Any]]:
    valid_idx = [i for i, v in enumerate(vals) if v is not None and math.isfinite(v)]
    n = len(valid_idx)
    out = [0.0] * len(vals)
    if n < min_valid:
        return out, {"active": False, "valid_count": n, "mean": None, "std": None}
    xs = [float(vals[i]) for i in valid_idx]
    mu = sum(xs) / n
    var = sum((x - mu) ** 2 for x in xs) / n
    sd = math.sqrt(var)
    if sd < std_floor or sd <= 1e-12:
        return out, {"active": False, "valid_count": n, "mean": mu, "std": sd}
    for i, x in zip(valid_idx, xs):
        out[i] = (x - mu) / sd
    return out, {"active": True, "valid_count": n, "mean": mu, "std": sd}


def allocate_spatial_budgets(
    region_advantages: Mapping[str, float],
    *,
    participates: bool,
) -> dict[str, float]:
    """Allocate per-candidate spatial loss weights (Face 50% / Hand 50%, or 50/40/10 with interaction)."""
    weights = {r: 0.0 for r in ALL_REGIONS_WITH_INTER}
    if not participates:
        return weights

    active_faces = [r for r in proto.FACE_REGIONS if abs(region_advantages.get(r, 0.0)) > 1e-6]
    active_hands = [r for r in proto.HAND_REGIONS if abs(region_advantages.get(r, 0.0)) > 1e-6]
    active_inter = ["p1_p2:interaction"] if abs(region_advantages.get("p1_p2:interaction", 0.0)) > 1e-6 else []

    if active_faces:
        face_budget = 0.5 if (active_hands or active_inter) else 1.0
        for r in active_faces:
            weights[r] = round(face_budget / len(active_faces), 6)

    hand_budget = 0.5 if active_faces else 1.0
    if active_inter:
        inter_frac = 0.2 if active_hands else 1.0
        weights["p1_p2:interaction"] = round(hand_budget * inter_frac, 6)
        hand_budget *= (1.0 - inter_frac)

    if active_hands:
        owners = sorted({r.split(":")[0] for r in active_hands})
        for owner in owners:
            cols = [r for r in active_hands if r.split(":")[0] == owner]
            per_hand = hand_budget / (len(owners) * len(cols))
            for r in cols:
                weights[r] = round(per_hand, 6)

    return weights


def normalize_stage1_and_stage2(
    cand_results: Mapping[str, Mapping[str, Any]],
    s2_results: Mapping[str, Mapping[str, Any]],
    cids: Sequence[str],
    *,
    arm: str,
    anon_task_id: str = "Task_001",
    orig_task_id: str | None = None,
) -> dict[str, Any]:
    """Normalize Stage 1 & Stage 2 results with strict P0-1 validity gating and explicit P1-1 states."""
    meta = ARMS_META[arm]
    variant = meta["variant"]
    is_v3 = meta["source"] == "v3_run"
    uses_v3_elim = meta["uses_elimination"]

    per_cand: dict[str, dict[str, Any]] = {c: {} for c in cids}
    eligibility: dict[str, dict[str, Any]] = {}
    record_states: dict[str, str] = {}
    validation_errors_by_cid: dict[str, list[str]] = {}
    severe_reviews: dict[str, Any] = {}
    finger_sep_present = 0
    finger_sep_total = 0
    v2_discrepancies: list[dict[str, Any]] = []

    for cid in cids:
        rec = cand_results.get(cid) or {}
        if not rec:
            record_states[cid] = "not_run"
            validation_errors_by_cid[cid] = []
            eligibility[cid] = {
                "status": "not_run", "eliminated": False, "held_uncertain": False,
                "invalid": False, "participates": False, "overall_score": None,
                "reason": "stage1_not_run", "severe_review_status": None,
            }
            severe_reviews[cid] = None
            continue

        parsed = rec.get("parsed")
        if is_v3:
            is_valid, verrs = proto.evaluate_stage1_job_validity(
                rec, variant=variant, anon_task_id=anon_task_id, candidate_id=cid, require_leakage_audit=True
            )
            validation_errors_by_cid[cid] = verrs
            if not is_valid:
                record_states[cid] = "invalid"
                eligibility[cid] = proto.classify_candidate_eligibility(parsed, variant=variant, protocol_valid=False)
                eligibility[cid]["reason"] = "; ".join(verrs[:3])
                severe_reviews[cid] = None
                continue
            elig = proto.classify_candidate_eligibility(parsed, variant=variant, protocol_valid=True)
            eligibility[cid] = elig
            if elig["eliminated"]:
                record_states[cid] = "eliminated"
            elif elig["held_uncertain"]:
                record_states[cid] = "hold_uncertain"
            else:
                record_states[cid] = "evaluated"
            severe_reviews[cid] = {
                "primary": parsed.get("severe_review"),
                "items": parsed.get("severe_review_items") or [],
            } if uses_v3_elim else None
        else:
            # Historical V2 archive (A1/A2): preserve BOTH archived & locked revalidated status (P1-2)
            archived_valid = bool(rec.get("protocol_valid"))
            reval_valid, reval_errs = revalidate_v2_stage1_locked(
                parsed, orig_task_id=orig_task_id or anon_task_id, candidate_id=cid
            )
            validation_errors_by_cid[cid] = reval_errs
            if archived_valid != reval_valid:
                v2_discrepancies.append({
                    "anon_task_id": anon_task_id,
                    "orig_task_id": orig_task_id or anon_task_id,
                    "candidate_id": cid,
                    "archived_protocol_valid": archived_valid,
                    "revalidated_protocol_valid": reval_valid,
                    "archived_errors": rec.get("validation_errors") or [],
                    "revalidated_errors": reval_errs,
                    "explanation": (
                        "Archived V2 run used an earlier severe-error rule that flagged conditional "
                        "joint_deformation(severity='obvious', severe_defect=False) as severe; locked final "
                        "v2_protocol validator only caps unconditional errors or severe/critical/severe_defect=True."
                    ),
                })
            if not reval_valid or not isinstance(parsed, Mapping):
                record_states[cid] = "invalid"
                eligibility[cid] = {
                    "status": "invalid_scorer", "eliminated": False, "held_uncertain": False,
                    "invalid": True, "participates": False, "overall_score": None,
                    "reason": "; ".join(reval_errs[:3]), "severe_review_status": None,
                }
                severe_reviews[cid] = None
                continue
            bd = parsed.get("body_diagnosis") or {}
            record_states[cid] = "evaluated"
            eligibility[cid] = {
                "status": "keep", "eliminated": False, "held_uncertain": False,
                "invalid": False, "participates": True, "overall_score": bd.get("overall_score"),
                "reason": "v2_archive_baseline", "severe_review_status": None,
            }
            severe_reviews[cid] = None

        # Only valid (evaluated / eliminated / hold_uncertain) records reach region parsing
        for row in (parsed.get("faces") or []) + (parsed.get("hands") or []):
            rid = row.get("region_id")
            if rid not in FACE_AND_HAND_REGIONS:
                continue
            is_hand = rid.endswith("_hand")
            ev = bool(row.get("evaluable"))
            score = row.get("score")
            dist = row.get("score_distribution")
            exp_s = proto.expected_score_from_dist(dist) if ev else None
            if exp_s is None and ev and isinstance(score, int):
                exp_s = float(score)
            diag = row.get("diagnosis") or {}
            obs = row.get("observation") or {}
            is_sev = proto.is_local_severe_v3(row)
            attrs_raw = row.get("attributes") or {}
            attrs_01: dict[str, float | None] = {}

            for ak, av in attrs_raw.items():
                if ak == "finger_separation":
                    continue
                if isinstance(av, Mapping) and isinstance(av.get("score"), (int, float)):
                    conf = av.get("confidence", 1.0)
                    if conf is None or float(conf) >= 0.5:
                        attrs_01[ak] = float(av["score"]) / 4.0

            fs_entry = None
            if is_hand:
                finger_sep_total += 1
                raw_fs = attrs_raw.get("finger_separation")
                if isinstance(raw_fs, Mapping) and "evaluable" in raw_fs and "score" in raw_fs:
                    finger_sep_present += 1
                    fs_ev = bool(raw_fs.get("evaluable"))
                    fs_sc = raw_fs.get("score")
                    fs_conf = float(raw_fs.get("confidence", 1.0)) if raw_fs.get("confidence") is not None else 1.0
                    fs_entry = {
                        "evaluable": fs_ev,
                        "score": fs_sc if fs_ev else None,
                        "confidence": fs_conf,
                        "evidence": raw_fs.get("evidence", ""),
                    }
                    if ev and fs_ev and isinstance(fs_sc, (int, float)) and fs_conf >= 0.5:
                        attrs_01["finger_separation"] = float(fs_sc) / 4.0
                    else:
                        attrs_01["finger_separation"] = None

            per_cand[cid][rid] = {
                "evaluable": ev,
                "region_state": "evaluated" if ev else "unevaluable",
                "visibility": row.get("visibility", "visible"),
                "score": score,
                "expected_score": exp_s,
                "expected_01": (exp_s / 4.0) if exp_s is not None else None,
                "score_distribution": dist,
                "confidence": row.get("confidence", 1.0),
                "is_severe": is_sev,
                "error_type": diag.get("error_type", "none"),
                "severity": diag.get("severity", "none"),
                "finger_count": obs.get("extended_long_finger_count") if is_hand else None,
                "finger_separation": fs_entry,
                "attributes_01": attrs_01,
                "attributes_raw": attrs_raw,
                "evidence": row.get("evidence", ""),
                "observation": obs,
                "diagnosis": diag,
            }

        inter = parsed.get("interaction")
        if isinstance(inter, Mapping):
            ev = bool(inter.get("evaluable"))
            score = inter.get("score")
            dist = inter.get("score_distribution")
            exp_s = proto.expected_score_from_dist(dist) if ev else None
            if exp_s is None and ev and isinstance(score, int):
                exp_s = float(score)
            cs = inter.get("contact_score")
            attrs_01 = {}
            if ev and isinstance(cs, Mapping) and isinstance(cs.get("score"), (int, float)):
                conf = cs.get("confidence", 1.0)
                if conf is None or float(conf) >= 0.5:
                    attrs_01["contact"] = float(cs["score"]) / 4.0
            elif ev and exp_s is not None:
                attrs_01["contact"] = exp_s / 4.0
            per_cand[cid]["p1_p2:interaction"] = {
                "evaluable": ev,
                "region_state": "evaluated" if ev else "unevaluable",
                "visibility": inter.get("visibility", "insufficient_evidence"),
                "score": score,
                "expected_score": exp_s,
                "expected_01": (exp_s / 4.0) if exp_s is not None else None,
                "score_distribution": dist,
                "confidence": inter.get("confidence", 1.0),
                "is_severe": proto.is_local_severe_v3(inter),
                "error_type": inter.get("error_type", "none"),
                "severity": inter.get("severity", "none"),
                "attributes_01": attrs_01,
                "evidence": inter.get("evidence", ""),
            }

    surviving_cids = [c for c in cids if eligibility[c]["participates"]]
    rankings_filtered: dict[str, Any] = {}
    for dim in FACE_AND_HAND_REGIONS:
        s2_rec = s2_results.get(dim) or {}
        parsed_s2 = s2_rec.get("parsed") or {}
        cids_in_s2 = s2_rec.get("candidate_ids") or list(cids)
        if is_v3:
            s2_valid, s2_errs = (
                proto.evaluate_stage2_job_validity(
                    s2_rec, anon_task_id=anon_task_id, dimension=dim, candidate_ids=cids_in_s2, require_leakage_audit=True
                )
                if s2_rec and s2_rec.get("status") != "skipped_insufficient_candidates"
                else (False, ["not_run_or_skipped"])
            )
        else:
            s2_valid = bool(s2_rec.get("protocol_valid")) and bool(parsed_s2)
            s2_errs = []

        if s2_valid and parsed_s2:
            filt_comp = proto.compile_stage2_rank_rewards(
                parsed_s2["rank_groups"], parsed_s2["excluded"], cids, surviving_cids=surviving_cids
            )
            filt_comp.update(
                evidence=parsed_s2.get("evidence", ""),
                tier_notes=parsed_s2.get("tier_notes", []),
                valid=True,
                board_path=s2_rec.get("board_path"),
                board_sha256=s2_rec.get("board_sha256"),
                board_layout=s2_rec.get("board_layout"),
                is_filtered_board=bool(s2_rec.get("is_filtered_board")),
                sent_candidate_ids=list(cids_in_s2),
                excluded_before_stage2=s2_rec.get("excluded_before_stage2") or {},
                eval_signature_sha256=s2_rec.get("eval_signature_sha256"),
            )
            rankings_filtered[dim] = filt_comp
        else:
            rankings_filtered[dim] = {
                "valid": False, "all_tied": False, "rank_groups": [], "excluded": list(cids),
                "dropped_non_surviving": [c for c in cids if c not in surviving_cids],
                "rank_rewards": {c: None for c in cids},
                "status": s2_rec.get("status", "not_run"),
                "validation_errors": s2_errs,
                "board_path": s2_rec.get("board_path"),
                "board_sha256": s2_rec.get("board_sha256"),
                "board_layout": s2_rec.get("board_layout"),
                "is_filtered_board": bool(s2_rec.get("is_filtered_board")),
                "sent_candidate_ids": list(cids_in_s2) if s2_rec else [],
                "excluded_before_stage2": s2_rec.get("excluded_before_stage2") or {},
            }

    return {
        "arm": arm,
        "variant": variant,
        "per_cand": per_cand,
        "eligibility": eligibility,
        "record_states": record_states,
        "validation_errors_by_cid": validation_errors_by_cid,
        "severe_reviews": severe_reviews,
        "rankings": rankings_filtered,
        "finger_separation_fields_present": finger_sep_present,
        "finger_separation_fields_total": finger_sep_total,
        "v2_discrepancies": v2_discrepancies,
    }


def classify_group_coverage(n_surviving: int, n_total: int = 8) -> dict[str, Any]:
    if n_surviving <= 3:
        return {"status": "skipped_insufficient_candidates", "skip_group": True, "low_coverage_warning": True,
                "n_surviving": n_surviving, "n_total": n_total}
    if n_surviving <= 5:
        return {"status": "low_coverage_warning", "skip_group": False, "low_coverage_warning": True,
                "n_surviving": n_surviving, "n_total": n_total}
    if n_surviving < n_total:
        return {"status": "normal_filtered", "skip_group": False, "low_coverage_warning": False,
                "n_surviving": n_surviving, "n_total": n_total}
    return {"status": "normal", "skip_group": False, "low_coverage_warning": False,
            "n_surviving": n_surviving, "n_total": n_total}


def compute_stage3_v3_for_task(
    norm_arm: Mapping[str, Any],
    specialist: Mapping[str, Any],
    cids: Sequence[str],
    *,
    arm: str,
) -> dict[str, Any]:
    meta = ARMS_META[arm]
    uses_fs = meta["uses_finger_sep"]
    per_cand = norm_arm["per_cand"]
    elig = norm_arm["eligibility"]
    rankings = norm_arm["rankings"]
    spec_by_cid = specialist.get("by_cid", {})

    surviving_cids = [c for c in cids if elig[c]["participates"]]
    eliminated_cids = [c for c in cids if elig[c]["eliminated"]]
    held_cids = [c for c in cids if elig[c]["held_uncertain"]]
    invalid_cids = [c for c in cids if elig[c].get("invalid")]
    not_run_cids = [c for c in cids if elig[c].get("status") == "not_run"]
    surv_set = set(surviving_cids)

    coverage = classify_group_coverage(len(surviving_cids), len(cids))
    group_skipped = coverage["skip_group"]

    region_results: dict[str, Any] = {}
    for rid in ALL_REGIONS_WITH_INTER:
        is_face = rid.endswith(":face")
        is_hand = rid.endswith("_hand")
        is_inter = rid == "p1_p2:interaction"
        weights = FACE_WEIGHTS if is_face else ((HAND_WEIGHTS_V3 if uses_fs else HAND_WEIGHTS_V2) if is_hand else INTERACTION_WEIGHTS)

        channels: dict[str, list[float | None]] = {k: [] for k in weights}
        raw_exp: list[float | None] = []
        severe_flags: list[bool] = []
        evaluable_surviving_flags: list[bool] = []

        for cid in cids:
            survives = (cid in surv_set) and (not group_skipped)
            row = per_cand.get(cid, {}).get(rid) or {}
            ev = survives and bool(row.get("evaluable")) and (row.get("confidence") or 0.0) >= 0.5
            evaluable_surviving_flags.append(ev)
            raw_exp.append(row.get("expected_score") if ev else None)
            severe_flags.append(bool(row.get("is_severe")) if survives else False)

            for k in weights:
                if not ev:
                    channels[k].append(None)
                elif k == "cosine":
                    channels[k].append(spec_by_cid.get(cid, {}).get("face_cosine_mapped_01", {}).get(rid))
                elif k == "gesture":
                    channels[k].append(spec_by_cid.get(cid, {}).get("hand_gesture_01", {}).get(rid))
                else:
                    channels[k].append((row.get("attributes_01") or {}).get(k))

        a_abs = [0.0] * len(cids)
        vlm_active_any = False
        chan_stats = {}
        for k, w in weights.items():
            floor = 0.025 if k == "cosine" else 0.05
            z_col, st = zscore_channel(channels[k], min_valid=4, std_floor=floor)
            chan_stats[k] = {**st, "weight": w}
            if st["active"]:
                for i in range(len(cids)):
                    a_abs[i] += w * z_col[i]
                if k not in ("cosine", "gesture"):
                    vlm_active_any = True

        if not vlm_active_any or group_skipped:
            a_abs = [0.0] * len(cids)
        abs_active = (not group_skipped) and vlm_active_any and any(abs(v) > 1e-6 for v in a_abs)

        valid_exps = [x for x in raw_exp if x is not None]
        exp_std_04 = statistics.pstdev(valid_exps) if len(valid_exps) >= 2 else 0.0

        if not is_inter and not group_skipped:
            rank_entry = rankings.get(rid) or {}
            rank_map = rank_entry.get("rank_rewards") or {}
            aligned_ranks = [
                rank_map.get(cid) if (evaluable_surviving_flags[i] and raw_exp[i] is not None) else None
                for i, cid in enumerate(cids)
            ]
            a_rank, rank_st = zscore_channel(aligned_ranks, min_valid=4, std_floor=0.05)
            all_tied = bool(rank_entry.get("all_tied")) or (
                not rank_st["active"] and len([x for x in aligned_ranks if x is not None]) >= 2
            )
        else:
            rank_entry = {}
            a_rank = [0.0] * len(cids)
            rank_st = {"active": False, "valid_count": 0, "mean": None, "std": None}
            all_tied = False

        fused_by_scheme: dict[str, Any] = {}
        for scheme_name, (w_abs, w_rank) in FUSION_SCHEMES.items():
            before_gate: dict[str, float] = {}
            after_gate: dict[str, float] = {}
            suppressed = []
            for i, cid in enumerate(cids):
                if group_skipped or cid not in surv_set or not evaluable_surviving_flags[i] or raw_exp[i] is None:
                    raw_a = 0.0
                    final_a = 0.0
                else:
                    if not abs_active:
                        raw_a = 0.0
                    elif rank_st["active"] and w_rank > 0.0:
                        raw_a = w_abs * a_abs[i] + w_rank * a_rank[i]
                    else:
                        raw_a = a_abs[i]
                    low_abs = raw_exp[i] <= 1.0
                    unsafe = severe_flags[i] or low_abs
                    final_a = min(0.0, raw_a) if unsafe else raw_a
                    if raw_a > 1e-6 and final_a <= 0.0:
                        suppressed.append({
                            "cid": cid, "before": round(raw_a, 4), "after": round(final_a, 4),
                            "severe": severe_flags[i], "low_abs": low_abs,
                        })
                before_gate[cid] = round(raw_a, 6)
                after_gate[cid] = round(final_a, 6)

            fused_by_scheme[scheme_name] = {
                "before_gate": before_gate,
                "after_gate": after_gate,
                "suppressed": suppressed,
            }

        region_results[rid] = {
            "abs_active": abs_active,
            "rank_active": bool(rank_st["active"]),
            "all_tied": all_tied,
            "expected_score_std_04": round(exp_std_04, 4),
            "expected_scores": {c: (round(v, 3) if v is not None else None) for c, v in zip(cids, raw_exp)},
            "a_absolute": {c: round(v, 6) for c, v in zip(cids, a_abs)},
            "a_rank": {c: round(v, 6) for c, v in zip(cids, a_rank)},
            "rank_groups": rank_entry.get("rank_groups", []),
            "channel_stats": chan_stats,
            "schemes": fused_by_scheme,
        }

    spatial_budgets: dict[str, dict[str, dict[str, float]]] = {}
    for sc in FUSION_SCHEMES:
        spatial_budgets[sc] = {}
        for cid in cids:
            participates = (not group_skipped) and (cid in surv_set)
            reg_advs = {rid: region_results[rid]["schemes"][sc]["after_gate"][cid] for rid in ALL_REGIONS_WITH_INTER}
            spatial_budgets[sc][cid] = allocate_spatial_budgets(reg_advs, participates=participates)

    return {
        "group_coverage": coverage,
        "surviving_cids": surviving_cids,
        "eliminated_cids": eliminated_cids,
        "held_cids": held_cids,
        "invalid_cids": invalid_cids,
        "not_run_cids": not_run_cids,
        "regions": region_results,
        "spatial_budgets": spatial_budgets,
    }


def verify_eliminated_zero_interference(
    norm_arm: Mapping[str, Any],
    specialist: Mapping[str, Any],
    cids: Sequence[str],
    *,
    arm: str,
) -> bool:
    """Counterfactual audit: mutating non-surviving (eliminated/held/invalid) candidates MUST produce 0.0 delta."""
    base = compute_stage3_v3_for_task(norm_arm, specialist, cids, arm=arm)
    non_surv = set(base["eliminated_cids"]) | set(base["held_cids"]) | set(base["invalid_cids"])
    if not non_surv:
        return True

    mut_per_cand = json.loads(json.dumps(norm_arm["per_cand"]))
    for cid in non_surv:
        for rid in ALL_REGIONS_WITH_INTER:
            mut_per_cand.setdefault(cid, {})[rid] = {
                "evaluable": True, "visibility": "visible", "score": 4, "expected_score": 4.0,
                "expected_01": 1.0, "confidence": 1.0, "is_severe": False,
                "attributes_01": {
                    "identity": 1.0, "structure": 1.0, "detail": 1.0,
                    "topology": 1.0, "finger_separation": 1.0, "wrist": 1.0, "shape": 1.0, "texture": 1.0,
                    "contact": 1.0,
                },
            }
    mut_norm = {**norm_arm, "per_cand": mut_per_cand}
    mut = compute_stage3_v3_for_task(mut_norm, specialist, cids, arm=arm)

    for rid in ALL_REGIONS_WITH_INTER:
        for sc in FUSION_SCHEMES:
            for cid in base["surviving_cids"]:
                if abs(base["regions"][rid]["schemes"][sc]["after_gate"][cid]
                       - mut["regions"][rid]["schemes"][sc]["after_gate"][cid]) > 1e-9:
                    return False
                if abs(base["spatial_budgets"][sc][cid][rid] - mut["spatial_budgets"][sc][cid][rid]) > 1e-9:
                    return False
        for k, st in base["regions"][rid]["channel_stats"].items():
            st2 = mut["regions"][rid]["channel_stats"][k]
            if st["valid_count"] != st2["valid_count"] or st["mean"] != st2["mean"] or st["std"] != st2["std"]:
                return False
    return True


def pairwise_rank_agreement(
    ref_groups: Sequence[Sequence[str]],
    pred_scores_or_ranks: Mapping[str, float | None],
) -> tuple[int, int, int]:
    ref_tier: dict[str, int] = {}
    for t_idx, grp in enumerate(ref_groups):
        for cid in grp:
            ref_tier[cid] = t_idx
    conc = disc = tied = 0
    cids = sorted(ref_tier.keys())
    for a, b in itertools.combinations(cids, 2):
        if ref_tier[a] == ref_tier[b]:
            continue
        pa, pb = pred_scores_or_ranks.get(a), pred_scores_or_ranks.get(b)
        if pa is None or pb is None:
            continue
        ref_diff = ref_tier[b] - ref_tier[a]
        pred_diff = pa - pb
        if abs(pred_diff) <= 1e-9:
            tied += 1
        elif ref_diff * pred_diff > 0:
            conc += 1
        else:
            disc += 1
    return conc, disc, tied


def _load_arm_records_for_task(
    *,
    arm: str,
    anon_tid: str,
    priv_entry: Mapping[str, Any],
    cids: Sequence[str],
    out_root: Path,
    s2_layout: str = "3x3",
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    meta = ARMS_META[arm]
    res_root = out_root / "results"
    cand_map: dict[str, Any] = {}
    s2_map: dict[str, Any] = {}
    usage = {
        "s1_elapsed_s": 0.0, "s2_elapsed_s": 0.0, "s1_tokens": 0, "s2_tokens": 0,
        "jobs_total": 0, "jobs_ok": 0, "archived_protocol_valid": 0,
        "leakage_violations": 0, "target_pose_inputs": 0, "extra_review_sessions": 0,
    }

    if meta["source"] == "v2_archive":
        # V2 archive only exists for the core 5 V2 tasks
        s1_dir_str = priv_entry.get("v2_a1_results_dir" if arm == "A1" else "v2_a2_results_dir")
        s2_dir_str = priv_entry.get("v2_s2_gemini_dir" if arm == "A1" else "v2_s2_glimmer_dir")
        s1_dir = Path(s1_dir_str) if s1_dir_str else None
        s2_dir = Path(s2_dir_str) if s2_dir_str else None
    else:
        s1_dir = res_root / arm / anon_tid
        # Per-arm isolated Stage 2 directory (P0-2)
        s2_dir = res_root / f"S2_{s2_layout}_{arm}" / anon_tid

    for cid in cids:
        p = (s1_dir / f"{cid}_run1.json") if s1_dir else None
        rec = json.loads(p.read_text(encoding="utf-8")) if (p and p.exists()) else {}
        cand_map[cid] = rec
        if rec:
            usage["jobs_total"] += 1
            usage["jobs_ok"] += int(rec.get("status") == "ok")
            usage["archived_protocol_valid"] += int(bool(rec.get("protocol_valid")))
            usage["s1_elapsed_s"] += float(rec.get("elapsed_s") or 0.0)
            usage["s1_tokens"] += int((rec.get("usage") or {}).get("total_tokens") or 0)
            usage["extra_review_sessions"] += int(rec.get("extra_review_sessions") or 0)
            if meta["source"] == "v3_run" and rec.get("leakage_audit_passed") is not True:
                usage["leakage_violations"] += 1
            sent_keys = rec.get("sent_image_keys") or []
            if any("target_pose" in k or "02_target" in k for k in sent_keys):
                usage["target_pose_inputs"] += 1
            elif meta["source"] == "v2_archive":
                usage["target_pose_inputs"] += 1

    for dim in FACE_AND_HAND_REGIONS:
        p = (s2_dir / f"{dim.replace(':', '_')}_run1.json") if s2_dir else None
        rec = json.loads(p.read_text(encoding="utf-8")) if (p and p.exists()) else {}
        s2_map[dim] = rec
        if rec:
            usage["s2_elapsed_s"] += float(rec.get("elapsed_s") or 0.0)
            usage["s2_tokens"] += int((rec.get("usage") or {}).get("total_tokens") or 0)
            usage["extra_review_sessions"] += int(rec.get("extra_review_sessions") or 0)
            if meta["source"] == "v3_run" and rec.get("status") == "ok" and rec.get("leakage_audit_passed") is not True:
                usage["leakage_violations"] += 1

    return cand_map, s2_map, usage


def summarize_v3_reference_coverage(v3_ref: Mapping[str, Any]) -> dict[str, Any]:
    """Report independent image count & annotated region counts separately for blind reference (P1-3)."""
    tasks = v3_ref.get("tasks") or {}
    indep_images: set[str] = set()
    wb_counts: dict[str, int] = {}
    fs_counts: dict[str, int] = {}
    for tid, tdata in tasks.items():
        for cid, lbl in (tdata.get("whole_body") or {}).items():
            indep_images.add(f"{tid}/{cid}")
            wb_counts[lbl] = wb_counts.get(lbl, 0) + 1
        for rkey, lbl in (tdata.get("finger_separation") or {}).items():
            cid = rkey.split("_", 1)[0]
            indep_images.add(f"{tid}/{cid}")
            fs_counts[lbl] = fs_counts.get(lbl, 0) + 1
    return {
        "independent_images": len(indep_images),
        "whole_body_regions": sum(wb_counts.values()),
        "hand_regions": sum(fs_counts.values()),
        "total_annotated_regions": sum(wb_counts.values()) + sum(fs_counts.values()),
        "whole_body_by_label": wb_counts,
        "finger_separation_by_label": fs_counts,
    }


def evaluate_all_arms(
    *,
    out_root: Path,
    v2_ref_path: Path | None = None,
    v3_ref_path: Path | None = None,
    s2_layout: str = "3x3",
) -> dict[str, Any]:
    idx = json.loads((out_root / "dataset/index_anon.json").read_text(encoding="utf-8"))
    priv_map = json.loads((out_root / "private/task_anonymization_map.json").read_text(encoding="utf-8"))["by_anon_id"]

    v2_ref = json.loads(v2_ref_path.read_text(encoding="utf-8")) if (v2_ref_path and v2_ref_path.exists()) else {}
    v3_ref = json.loads(v3_ref_path.read_text(encoding="utf-8")) if (v3_ref_path and v3_ref_path.exists()) else {}
    v3_ref_tasks = v3_ref.get("tasks", {})
    reval_sha = _revalidator_sha256()

    tasks_data: dict[str, Any] = {}
    for t in idx["tasks"]:
        anon_tid = t["anon_task_id"]
        tm = json.loads(Path(t["manifest_path"]).read_text(encoding="utf-8"))
        spec = json.loads((out_root / "dataset" / anon_tid / "specialist_signals.json").read_text(encoding="utf-8"))
        tasks_data[anon_tid] = {"manifest": tm, "specialist": spec, "private": priv_map[anon_tid]}

    arm_task_data: dict[str, dict[str, Any]] = {a: {} for a in ALL_ARMS}
    fusion_all: dict[str, dict[str, Any]] = {a: {} for a in ALL_ARMS}
    metrics_by_arm: dict[str, Any] = {}

    for arm in ALL_ARMS:
        meta = ARMS_META[arm]
        state_counts = {"not_run": 0, "invalid": 0, "eliminated": 0, "hold_uncertain": 0, "evaluated": 0}
        region_uneval_count = 0
        prompt_leaks = 0
        target_pose_cnt = 0
        extra_review_cnt = 0
        fs_present = fs_total = 0
        elim_in_training = 0
        elim_affect_stats = 0
        local_sev_pos_by_scheme = {sc: 0 for sc in FUSION_SCHEMES}
        ref_sev_pos_by_scheme = {sc: {"pos": 0, "total": 0} for sc in FUSION_SCHEMES}

        adhesion_tp = adhesion_fn = adhesion_null = 0
        closed_fp = closed_tn = closed_null = 0
        sev_tp = sev_fp = sev_fn = sev_tn = 0
        wb_ref_tp = wb_ref_fp = wb_ref_fn = wb_ref_tn = 0

        active_region_slots = total_evaluated_region_slots = 0
        hand_fs_null_slots = hand_fs_total_slots = 0
        face_s2_conc = face_s2_disc = face_s2_tied = 0
        face_s1_conc = face_s1_disc = face_s1_tied = 0

        group_el_list, group_tok_list = [], []
        jobs_total = archived_valid_total = revalidated_valid_total = 0
        v2_discrepancies_all: list[dict[str, Any]] = []

        for anon_tid, td in tasks_data.items():
            tm = td["manifest"]
            priv = td["private"]
            orig_tid = priv["orig_task_id"]
            cids = tm["read_order"]

            cand_map, s2_map, u = _load_arm_records_for_task(
                arm=arm, anon_tid=anon_tid, priv_entry=priv, cids=cids, out_root=out_root, s2_layout=s2_layout
            )
            prompt_leaks += u["leakage_violations"]
            target_pose_cnt += u["target_pose_inputs"]
            extra_review_cnt += u["extra_review_sessions"]
            jobs_total += u["jobs_total"]
            archived_valid_total += u["archived_protocol_valid"]
            if u["jobs_total"] > 0:
                group_el_list.append(round(u["s1_elapsed_s"] + u["s2_elapsed_s"], 2))
                group_tok_list.append(u["s1_tokens"] + u["s2_tokens"])

            norm = normalize_stage1_and_stage2(
                cand_map, s2_map, cids, arm=arm, anon_task_id=anon_tid, orig_task_id=orig_tid
            )
            fus = compute_stage3_v3_for_task(norm, td["specialist"], cids, arm=arm)
            arm_task_data[arm][anon_tid] = norm
            fusion_all[arm][anon_tid] = fus
            v2_discrepancies_all.extend(norm["v2_discrepancies"])

            for cid in cids:
                st = norm["record_states"][cid]
                state_counts[st] = state_counts.get(st, 0) + 1
                if st in ("evaluated", "eliminated", "hold_uncertain"):
                    revalidated_valid_total += 1

            fs_present += norm["finger_separation_fields_present"]
            fs_total += norm["finger_separation_fields_total"]

            if not verify_eliminated_zero_interference(norm, td["specialist"], cids, arm=arm):
                elim_affect_stats += 1

            for cid in fus["eliminated_cids"] + fus["invalid_cids"]:
                for sc in FUSION_SCHEMES:
                    for rid in ALL_REGIONS_WITH_INTER:
                        if abs(fus["regions"][rid]["schemes"][sc]["after_gate"][cid]) > 1e-9 or abs(fus["spatial_budgets"][sc][cid][rid]) > 1e-9:
                            elim_in_training += 1

            # Coverage & local severe checks ONLY on tasks that actually have valid records
            task_has_valid = any(norm["record_states"][c] in ("evaluated", "eliminated", "hold_uncertain") for c in cids)
            if task_has_valid:
                for rid in FACE_AND_HAND_REGIONS:
                    total_evaluated_region_slots += 1
                    if fus["regions"][rid]["abs_active"]:
                        active_region_slots += 1
                    for cid in cids:
                        if norm["record_states"][cid] not in ("evaluated", "eliminated", "hold_uncertain"):
                            continue
                        row = norm["per_cand"].get(cid, {}).get(rid) or {}
                        if not row.get("evaluable"):
                            region_uneval_count += 1
                        if row.get("is_severe"):
                            for sc in FUSION_SCHEMES:
                                if fus["regions"][rid]["schemes"][sc]["after_gate"][cid] > 1e-6:
                                    local_sev_pos_by_scheme[sc] += 1
                        if rid.endswith("_hand") and meta["uses_finger_sep"]:
                            hand_fs_total_slots += 1
                            fs = row.get("finger_separation")
                            if not isinstance(fs, Mapping) or not fs.get("evaluable") or fs.get("score") is None:
                                hand_fs_null_slots += 1

            ref_v2_t = v2_ref.get(orig_tid) or {}
            ref_v3_t = v3_ref_tasks.get(anon_tid) or v3_ref_tasks.get(orig_tid) or {}

            # Whole-body reference (skip not_run / invalid candidates!)
            for cid, wb_label in (ref_v3_t.get("whole_body") or {}).items():
                if wb_label == "unassessable_body" or norm["record_states"].get(cid) in ("not_run", "invalid"):
                    continue
                pred_elim = cid in fus["eliminated_cids"]
                ref_elim = wb_label == "confirmed_whole_body_deformity"
                if ref_elim and pred_elim:
                    wb_ref_tp += 1
                elif ref_elim and not pred_elim:
                    wb_ref_fn += 1
                elif not ref_elim and pred_elim:
                    wb_ref_fp += 1
                else:
                    wb_ref_tn += 1

            # Finger separation reference (skip not_run / invalid!)
            for rkey, fs_label in (ref_v3_t.get("finger_separation") or {}).items():
                cid, rid = rkey.split("_", 1)
                if norm["record_states"].get(cid) in ("not_run", "invalid"):
                    continue
                row = norm["per_cand"].get(cid, {}).get(rid) or {}
                fs = row.get("finger_separation") or {}
                fs_ev = bool(fs.get("evaluable")) and fs.get("score") is not None
                pred_adhered = fs_ev and int(fs["score"]) <= 2
                if fs_label in ("narrow_adhesion", "fused_fingers"):
                    if not fs_ev:
                        adhesion_null += 1
                    elif pred_adhered:
                        adhesion_tp += 1
                    else:
                        adhesion_fn += 1
                elif fs_label == "normal_closed_fingers":
                    if not fs_ev:
                        closed_null += 1
                    elif pred_adhered:
                        closed_fp += 1
                    else:
                        closed_tn += 1

            # V2 blind visual reference (STRICTLY skip not_run / invalid candidates — fixes P1-1!)
            if ref_v2_t:
                for cid in cids:
                    if norm["record_states"].get(cid) in ("not_run", "invalid"):
                        continue
                    for rid in proto.HAND_REGIONS:
                        ref_h = (ref_v2_t.get("hands") or {}).get(f"{cid}_{rid}") or {}
                        pred_h = norm["per_cand"].get(cid, {}).get(rid) or {}
                        ref_sev = bool(ref_h.get("is_severe_deformity"))
                        pred_sev = bool(pred_h.get("is_severe")) or (
                            pred_h.get("expected_score") is not None and pred_h["expected_score"] <= 1.0
                        )
                        if ref_sev and pred_sev:
                            sev_tp += 1
                        elif ref_sev and not pred_sev:
                            sev_fn += 1
                        elif not ref_sev and pred_sev:
                            sev_fp += 1
                        else:
                            sev_tn += 1
                        if ref_sev:
                            for sc in FUSION_SCHEMES:
                                ref_sev_pos_by_scheme[sc]["total"] += 1
                                if fus["regions"][rid]["schemes"][sc]["after_gate"][cid] > 1e-6:
                                    ref_sev_pos_by_scheme[sc]["pos"] += 1

                for rid in proto.FACE_REGIONS:
                    ref_f = (ref_v2_t.get("faces") or {}).get(rid)
                    if not ref_f:
                        continue
                    sev_set = set(ref_f.get("severe_cids") or [])
                    for cid in cids:
                        if norm["record_states"].get(cid) in ("not_run", "invalid"):
                            continue
                        pred_f = norm["per_cand"].get(cid, {}).get(rid) or {}
                        ref_sev = cid in sev_set
                        pred_sev = bool(pred_f.get("is_severe")) or (
                            pred_f.get("expected_score") is not None and pred_f["expected_score"] <= 1.0
                        )
                        if ref_sev and pred_sev:
                            sev_tp += 1
                        elif ref_sev and not pred_sev:
                            sev_fn += 1
                        elif not ref_sev and pred_sev:
                            sev_fp += 1
                        else:
                            sev_tn += 1

                    rk_rewards = (norm["rankings"].get(rid) or {}).get("rank_rewards") or {}
                    c1, d1, t1_ = pairwise_rank_agreement(ref_f["identity_rank_groups"], rk_rewards)
                    face_s2_conc += c1; face_s2_disc += d1; face_s2_tied += t1_
                    sc_map = {
                        cid: (norm["per_cand"].get(cid, {}).get(rid) or {}).get("expected_score")
                        for cid in cids if norm["record_states"].get(cid) not in ("not_run", "invalid")
                    }
                    c2, d2, t2_ = pairwise_rank_agreement(ref_f["identity_rank_groups"], sc_map)
                    face_s1_conc += c2; face_s1_disc += d2; face_s1_tied += t2_

        valid_scored_cands = state_counts["evaluated"] + state_counts["eliminated"] + state_counts["hold_uncertain"]
        arm_status = "not_run" if jobs_total == 0 else ("all_invalid" if valid_scored_cands == 0 else "evaluated")
        sev_total_eval = sev_tp + sev_fp + sev_fn + sev_tn
        adh_den = adhesion_tp + adhesion_fn + adhesion_null
        cls_den = closed_fp + closed_tn + closed_null
        fr_den = face_s2_conc + face_s2_disc + face_s2_tied
        fs_den = face_s1_conc + face_s1_disc + face_s1_tied

        metrics_by_arm[arm] = {
            "meta": meta,
            "arm_status": arm_status,
            "state_counts": state_counts,
            "region_unevaluable_count": region_uneval_count,
            "prompt_leakage_count": prompt_leaks if jobs_total > 0 else None,
            "target_pose_input_count": target_pose_cnt if jobs_total > 0 else None,
            "extra_review_sessions_count": extra_review_cnt if jobs_total > 0 else None,
            "finger_separation_completeness": {
                "rate": round(fs_present / fs_total, 4) if fs_total else None,
                "present": fs_present, "total": fs_total,
            },
            "eliminated_in_training_count": elim_in_training if valid_scored_cands > 0 else None,
            "eliminated_affecting_group_stats_count": elim_affect_stats if valid_scored_cands > 0 else None,
            "local_severe_positive_advantage_by_scheme": (
                local_sev_pos_by_scheme if valid_scored_cands > 0 else {sc: None for sc in FUSION_SCHEMES}
            ),
            "ref_severe_positive_advantage_by_scheme": {
                sc: {**v, "rate": round(v["pos"] / v["total"], 4) if v["total"] else None}
                for sc, v in ref_sev_pos_by_scheme.items()
            },
            "finger_adhesion_metrics": {
                "recall_incl_null_as_miss": round(adhesion_tp / adh_den, 4) if adh_den else None,
                "tp": adhesion_tp if adh_den else None,
                "fn": adhesion_fn if adh_den else None,
                "unevaluable_null": adhesion_null if adh_den else None,
                "total_pos": adh_den,
            },
            "normal_closed_fingers_metrics": {
                "fp_rate": round(closed_fp / cls_den, 4) if cls_den else None,
                "fp": closed_fp if cls_den else None,
                "tn": closed_tn if cls_den else None,
                "unevaluable_null": closed_null if cls_den else None,
                "total_ctrl": cls_den,
            },
            "severe_error_metrics": {
                "evaluated_regions": sev_total_eval,
                "precision": round(sev_tp / (sev_tp + sev_fp), 4) if (sev_total_eval and (sev_tp + sev_fp)) else None,
                "recall": round(sev_tp / (sev_tp + sev_fn), 4) if (sev_total_eval and (sev_tp + sev_fn)) else None,
                "tp": sev_tp if sev_total_eval else None,
                "fp": sev_fp if sev_total_eval else None,
                "fn": sev_fn if sev_total_eval else None,
                "tn": sev_tn if sev_total_eval else None,
            },
            "whole_body_elimination_metrics": {
                "eliminated_total": state_counts["eliminated"],
                "held_uncertain_total": state_counts["hold_uncertain"],
                "invalid_scorer_total": state_counts["invalid"],
                "not_run_total": state_counts["not_run"],
                "evaluated_candidates_total": valid_scored_cands,
                "elimination_rate": round(state_counts["eliminated"] / valid_scored_cands, 4) if valid_scored_cands else None,
                "hold_null_rate": round(state_counts["hold_uncertain"] / valid_scored_cands, 4) if valid_scored_cands else None,
                "ref_tp": wb_ref_tp if (wb_ref_tp + wb_ref_fp + wb_ref_fn + wb_ref_tn) else None,
                "ref_fp": wb_ref_fp if (wb_ref_tp + wb_ref_fp + wb_ref_fn + wb_ref_tn) else None,
                "ref_fn": wb_ref_fn if (wb_ref_tp + wb_ref_fp + wb_ref_fn + wb_ref_tn) else None,
                "ref_tn": wb_ref_tn if (wb_ref_tp + wb_ref_fp + wb_ref_fn + wb_ref_tn) else None,
            },
            "effective_training_region_coverage": {
                "rate": round(active_region_slots / total_evaluated_region_slots, 4) if total_evaluated_region_slots else None,
                "active": active_region_slots, "total": total_evaluated_region_slots,
            },
            "finger_separation_null_rate": {
                "rate": round(hand_fs_null_slots / hand_fs_total_slots, 4) if hand_fs_total_slots else None,
                "null_count": hand_fs_null_slots, "total": hand_fs_total_slots,
            },
            "face_rank_agreement_s2": round(face_s2_conc / fr_den, 4) if fr_den else None,
            "face_rank_agreement_s1": round(face_s1_conc / fs_den, 4) if fs_den else None,
            "archived_protocol_valid_n": f"{archived_valid_total}/{jobs_total}" if jobs_total else "N/A",
            "revalidated_protocol_valid_n": f"{revalidated_valid_total}/{jobs_total}" if jobs_total else "N/A",
            "revalidator_version": V2_REVALIDATOR_VERSION if meta["source"] == "v2_archive" else "v3_protocol_6gate",
            "revalidator_sha256": reval_sha if meta["source"] == "v2_archive" else proto.sha256_file_if_exists(SCRIPT_DIR / "v3_protocol.py"),
            "protocol_valid_discrepancies": v2_discrepancies_all,
            "mean_group_elapsed_s_serial": round(sum(group_el_list) / len(group_el_list), 1) if group_el_list else None,
            "mean_group_tokens": round(sum(group_tok_list) / len(group_tok_list)) if group_tok_list else None,
        }

    return {
        "schema": "dual_rl_reward_v3_benchmark_summary_v2",
        "s2_layout": s2_layout,
        "arms": list(ALL_ARMS),
        "tasks": [t["anon_task_id"] for t in idx["tasks"]],
        "fusion_schemes": list(FUSION_SCHEMES.keys()),
        "v3_reference_coverage": summarize_v3_reference_coverage(v3_ref) if v3_ref else None,
        "metrics_by_arm": metrics_by_arm,
        "arms_data": arm_task_data,
        "fusion_data": fusion_all,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate V3 8-arm offline visual reward benchmark.")
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--v2-ref", type=Path, default=None)
    ap.add_argument("--v3-ref", type=Path, default=None)
    ap.add_argument("--s2-layout", choices=["3x3", "1x9"], default="3x3")
    args = ap.parse_args()

    res = evaluate_all_arms(
        out_root=args.out_root, v2_ref_path=args.v2_ref, v3_ref_path=args.v3_ref, s2_layout=args.s2_layout
    )
    eval_dir = args.out_root / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    summary_only = {k: v for k, v in res.items() if k not in ("arms_data", "fusion_data")}
    (eval_dir / f"benchmark_summary_{args.s2_layout}.json").write_text(
        json.dumps(summary_only, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (eval_dir / f"full_fusion_and_arm_data_{args.s2_layout}.json").write_text(
        json.dumps({"arms": res["arms_data"], "fusion": res["fusion_data"]}, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[OK] Wrote V3 benchmark summary ({args.s2_layout}) -> {eval_dir}", flush=True)


if __name__ == "__main__":
    main()
