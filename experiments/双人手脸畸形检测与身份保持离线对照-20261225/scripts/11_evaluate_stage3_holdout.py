#!/usr/bin/env python3
"""Stage 3 Independent Holdout Pool Evaluation & 8-Choose-1 Replay (32 unseen full images).

Important methodological boundaries (per docs/双人V3手脸异常模型下载与离线评测任务书_20261225.md):
1. All 4 Stage 3 groups (32 full images) are strictly deduplicated against V3's 10 tasks
   (zero image SHA overlap, zero group ID overlap, zero pair_key overlap).
2. Because the deduplicated historical pool only contains 6 unseen groups (4 selected for
   Stage 3 = 32 candidates; historical defects: fused_fingers=1, face_defects=6,
   pose_det_not_two=0), this stage does NOT meet the production-gate sample-size requirement
   (>=30 fused hands, >=30 severe face deformities, >=30 extra/missing limbs, >=100 clean).
3. Candidate defect tags & scalar rewards in `credit.json` come from the historical rollout
   judge (`gemini-helium-high`), NOT human blind GT; they are reported strictly as
   `historical_rl_judge_ref` alongside pure-vision + local-VLM 8-choose-1 replay.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np

EXP_ROOT = Path("/data/shangguanrz/pic-edit-experiments/RL/双人手脸畸形检测与身份保持离线对照-20261225")

ARM_NAMES = [
    "1_纯视觉局部异常_HADM-L",
    "2_纯视觉额外部位_HADM-G",
    "3_手脸分类_MagicAssessor",
    "4_缺陷框_SDG-GRPO",
    "5_缺陷框_SDG-SFT",
    "6_异常热图_DiffDoctor",
]

SEVERE_HIST_ERROR_TYPES = {
    "fused_fingers",
    "hand_blob",
    "joint_deformation",
    "eye_deformation",
    "mouth_teeth",
    "face_structure",
}


def load_eval_module():
    mod_path = Path(__file__).resolve().parent / "09_evaluate_all_arms.py"
    spec = importlib.util.spec_from_file_location("eval09", mod_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def extract_credit_candidate_ref(credit_json: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Map candidate_id ('C01'..'C08') -> historical RL judge reference summary."""
    out: dict[str, dict[str, Any]] = {}
    for idx, c in enumerate(credit_json.get("candidates", [])):
        cid = f"C{idx + 1:02d}"
        gr = c.get("global_rewards") or {}
        regions = ((c.get("critique") or {}).get("data") or {}).get("regions") or []
        err_types: list[str] = []
        severe_errs: list[str] = []
        hand_err_regions: list[dict[str, Any]] = []
        face_err_regions: list[dict[str, Any]] = []
        for reg in regions:
            et = str(reg.get("error_type") or "").strip()
            rid = str(reg.get("region_id") or "")
            if et and et not in ("none", "normal", "ok"):
                err_types.append(et)
            if et in SEVERE_HIST_ERROR_TYPES:
                severe_errs.append(f"{rid}:{et}")
                if "hand" in rid:
                    hand_err_regions.append(reg)
                elif "face" in rid:
                    face_err_regions.append(reg)
        pose_s = float(gr.get("pose") or 0.0)
        id_s = float(gr.get("identity") or 0.0)
        bg_s = float(gr.get("background") or 0.0)
        # Non-judge pure baseline score (identical structure to V3 baseline: pose + id + bg)
        non_judge_base = round(0.45 * pose_s + 0.35 * id_s + 0.20 * bg_s, 6)
        out[cid] = {
            "non_judge_base_score": non_judge_base,
            "pose": pose_s,
            "identity": id_s,
            "background": bg_s,
            "judge_overall": float(gr["judge_overall"]) if gr.get("judge_overall") is not None else None,
            "judge_hand": float(gr["judge_hand"]) if gr.get("judge_hand") is not None else None,
            "judge_face": float(gr["judge_face"]) if gr.get("judge_face") is not None else None,
            "all_error_types": sorted(set(err_types)),
            "severe_errors": severe_errs,
            "has_severe_hist_error": len(severe_errs) > 0,
            "has_severe_hand_error": len(hand_err_regions) > 0,
            "has_severe_face_error": len(face_err_regions) > 0,
            "n_severe_errors": len(severe_errs),
        }
    return out


def compute_stage3_8_choose_1(
    groups_meta: dict[str, dict[str, dict[str, Any]]],
    norm_by_arm: dict[str, dict[tuple[str, str], dict[str, Any]]],
) -> dict[str, Any]:
    """Compare 8-choose-1 strategies across the 4 unseen Stage 3 groups."""
    hadml = norm_by_arm.get("1_纯视觉局部异常_HADM-L", {})
    hadmg = norm_by_arm.get("2_纯视觉额外部位_HADM-G", {})
    ma = norm_by_arm.get("3_手脸分类_MagicAssessor", {})
    sdg = norm_by_arm.get("4_缺陷框_SDG-GRPO", {})
    diff = norm_by_arm.get("6_异常热图_DiffDoctor", {})

    def penalty_for(strategy: str, htid: str, cid: str) -> tuple[float, int]:
        key = (htid, cid)
        if strategy == "baseline_non_judge":
            return 0.0, 0
        if strategy == "pure_vision_hadm":
            p = 0.0
            r = hadml.get(key)
            g = hadmg.get(key)
            if r and r["screen_status"] == "abnormal":
                p += 0.30 if (r.get("max_score", 0.0) >= 0.55) else 0.15
            if g and g["screen_status"] == "abnormal":
                p += 0.35
            return p, 0
        if strategy == "pure_vision_diffdoctor":
            d = diff.get(key)
            return (0.25 if (d and d["screen_status"] == "abnormal") else 0.0), 0
        if strategy == "vision_hadm_plus_magicassessor_review":
            r = hadml.get(key)
            g = hadmg.get(key)
            flagged = bool((r and r["screen_status"] == "abnormal") or (g and g["screen_status"] == "abnormal"))
            if not flagged:
                return 0.0, 0
            m = ma.get(key)
            vlm_calls = 1
            p = 0.10 if (g and g["screen_status"] == "abnormal") else 0.0
            if m and m["screen_status"] == "abnormal":
                p += 0.35
            return p, vlm_calls
        if strategy == "full_vlm_magicassessor":
            m = ma.get(key)
            return (0.35 if (m and m["screen_status"] == "abnormal") else 0.0), 1
        if strategy == "full_vlm_sdg_grpo":
            s = sdg.get(key)
            return (0.35 if (s and s["screen_status"] == "abnormal") else 0.0), 1
        raise ValueError(strategy)

    strategies = [
        ("baseline_non_judge", True),
        ("pure_vision_hadm", bool(hadml) and bool(hadmg)),
        ("pure_vision_diffdoctor", bool(diff)),
        ("vision_hadm_plus_magicassessor_review", bool(hadml) and bool(hadmg) and bool(ma)),
        ("full_vlm_magicassessor", bool(ma)),
        ("full_vlm_sdg_grpo", bool(sdg)),
    ]

    results: dict[str, Any] = {}
    for sname, ready in strategies:
        if not ready:
            results[sname] = {"status": "N/A_missing_arm"}
            continue
        picks = {}
        j_overall_list: list[float] = []
        j_hand_list: list[float] = []
        j_face_list: list[float] = []
        severe_picks = 0
        total_vlm_calls = 0
        for htid in sorted(groups_meta):
            cands = groups_meta[htid]
            scored = []
            for cid, ref in cands.items():
                pen, calls = penalty_for(sname, htid, cid)
                total_vlm_calls += calls
                scored.append((ref["non_judge_base_score"] - pen, ref["non_judge_base_score"], cid))
            scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
            best_cid = scored[0][2]
            best_ref = cands[best_cid]
            picks[htid] = {
                "selected_candidate": best_cid,
                "judge_overall": best_ref["judge_overall"],
                "judge_hand": best_ref["judge_hand"],
                "judge_face": best_ref["judge_face"],
                "has_severe_hist_error": best_ref["has_severe_hist_error"],
                "severe_errors": best_ref["severe_errors"],
            }
            if best_ref["judge_overall"] is not None:
                j_overall_list.append(best_ref["judge_overall"])
            if best_ref["judge_hand"] is not None:
                j_hand_list.append(best_ref["judge_hand"])
            if best_ref["judge_face"] is not None:
                j_face_list.append(best_ref["judge_face"])
            if best_ref["has_severe_hist_error"]:
                severe_picks += 1
        results[sname] = {
            "status": "evaluated",
            "n_groups": len(groups_meta),
            "severe_hist_error_picks": f"{severe_picks}/{len(groups_meta)}",
            "mean_judge_overall": round(float(np.mean(j_overall_list)), 4) if j_overall_list else None,
            "mean_judge_hand": round(float(np.mean(j_hand_list)), 4) if j_hand_list else None,
            "mean_judge_face": round(float(np.mean(j_face_list)), 4) if j_face_list else None,
            "total_vlm_full_calls": total_vlm_calls,
            "vlm_calls_per_group": round(total_vlm_calls / max(1, len(groups_meta)), 2),
            "per_group": picks,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-tag", default="20261225")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=EXP_ROOT / "output/20261225/stage3_holdout/stage3_holdout_evaluation.json",
    )
    args = parser.parse_args()

    eval09 = load_eval_module()
    s3_root = EXP_ROOT / "output" / args.run_tag / "stage3_holdout"
    audit = json.loads((EXP_ROOT / "data/stage3_holdout_pool_audit.json").read_text(encoding="utf-8"))
    s3_map = json.loads((EXP_ROOT / "private/stage3_holdout_mapping.json").read_text(encoding="utf-8"))["by_anon_id"]

    # Load historical RL judge reference per holdout group (explicitly marked non-human-GT)
    group_paths: dict[str, Path] = {}
    for rec in s3_map.values():
        group_paths[rec["holdout_task_id"]] = Path(rec["group_abs_path"])

    groups_ref: dict[str, dict[str, dict[str, Any]]] = {}
    for htid, gpath in sorted(group_paths.items()):
        cj = json.loads((gpath / "credit.json").read_text(encoding="utf-8"))
        groups_ref[htid] = extract_credit_candidate_ref(cj)

    # Load & normalize all available Stage 3 arm predictions
    arms_summary: dict[str, Any] = {}
    norm_by_arm: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}

    for arm in ARM_NAMES:
        arm_dir = s3_root / arm
        preds = eval09.load_jsonl_by_anon(arm_dir / "predictions.jsonl")
        if not preds:
            arms_summary[arm] = {"status": "not_run", "predictions_count": 0}
            continue
        run_meta = json.loads((arm_dir / "run_meta.json").read_text(encoding="utf-8")) if (arm_dir / "run_meta.json").is_file() else None
        norm_map: dict[tuple[str, str], dict[str, Any]] = {}
        tp = fp = fn = tn = tech_fail = 0
        flagged_total = 0
        elaps: list[float] = []

        for aid, rec in preds.items():
            if aid not in s3_map:
                continue
            m = s3_map[aid]
            htid, cid = m["holdout_task_id"], m["candidate_id"]
            if isinstance(rec.get("elapsed_s"), (int, float)):
                elaps.append(float(rec["elapsed_s"]))
            norm = eval09.normalize_arm_item(arm, rec, "full", eval09.FROZEN_RULES)
            norm_map[(htid, cid)] = norm
            ref = groups_ref[htid][cid]
            gt_hist_pos = ref["has_severe_hist_error"]
            st = norm["screen_status"]
            if st == "technical_failure":
                tech_fail += 1
            elif st == "abnormal":
                flagged_total += 1
                if gt_hist_pos:
                    tp += 1
                else:
                    fp += 1
            else:
                if gt_hist_pos:
                    fn += 1
                else:
                    tn += 1

        norm_by_arm[arm] = norm_map
        n_pos = tp + fn
        n_neg = fp + tn
        arms_summary[arm] = {
            "status": "evaluated",
            "predictions_count": len(norm_map),
            "flagged_abnormal": flagged_total,
            "flag_rate": eval09.safe_rate(flagged_total, len(norm_map)),
            "technical_failures": tech_fail,
            "mean_elapsed_s_per_input": round(float(np.mean(elaps)), 4) if elaps else None,
            "peak_vram_gb": run_meta.get("peak_vram_gb") if run_meta else None,
            "vs_historical_rl_judge_severe_ref": {
                "warning": "historical_rl_judge_ref_only_NOT_human_blind_GT",
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "hist_severe_total": n_pos,
                "hist_non_severe_total": n_neg,
                "recall_vs_hist_severe": eval09.safe_rate(tp, n_pos),
                "flag_rate_on_hist_non_severe": eval09.safe_rate(fp, n_neg),
            },
        }

    replay = compute_stage3_8_choose_1(groups_ref, norm_by_arm)

    report = {
        "schema": "dual_v3_stage3_holdout_evaluation_v1",
        "script_sha256": eval09.sha256_file(Path(__file__)),
        "pool_audit_gate_summary": {
            "deduplicated_unseen_groups_total": audit.get("deduplicated_unseen_groups"),
            "stage3_evaluated_groups": len(groups_ref),
            "stage3_evaluated_candidates": sum(len(v) for v in groups_ref.values()),
            "meets_production_gate_sample_size": False,
            "production_gate_target_check": audit.get("production_gate_target_check"),
        },
        "arms": arms_summary,
        "stage3_8_choose_1_replay_vs_hist_judge": replay,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=== STAGE 3 HOLDOUT EVALUATION WRITTEN ->", args.out_json, "===")
    for arm, info in arms_summary.items():
        if info["status"] != "evaluated":
            print(f"  {arm}: NOT RUN")
        else:
            hv = info["vs_historical_rl_judge_severe_ref"]
            print(
                f"  {arm} (n={info['predictions_count']}): flag={info['flagged_abnormal']}/{info['predictions_count']} "
                f"| vs_hist_severe rec={hv['recall_vs_hist_severe']}({hv['tp']}/{hv['hist_severe_total']}) "
                f"non_sev_flag={hv['flag_rate_on_hist_non_severe']}({hv['fp']}/{hv['hist_non_severe_total']})"
            )


if __name__ == "__main__":
    main()
