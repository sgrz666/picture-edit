"""Offline reward & severe-error positive-advantage truncation calibration audit.

Zero network calls, zero paid VLM judge calls, zero training updates.
Reads frozen V3 (80 images) and Stage-3 holdout (32 images) offline artifacts
and verifies severe-error truncation contracts for Joint/Spatial NFT (Exp E).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.pose_control.qwen21_semantic_rl.edit_nft import advantages
from src.pose_control.qwen21_semantic_rl.nft_regions import (
    RegionScores,
    prepare_regions,
    truncate_severe_advantages,
)


V3_ROOT = Path(__file__).resolve().parents[2] / "experiments" / "双人手脸畸形检测与身份保持离线对照-20261225"


def _verify_severe_truncation_regression() -> dict:
    """Verify author5_pair_469_653cfa4c-like extra-face failure gets zero positive credit."""
    seeds = tuple(range(100, 108))
    # Candidate 0 mimics an extra-face catastrophic failure with deceptively high raw score.
    raw_global = torch.tensor([[0.95, 0.72, 0.68, 0.65, 0.60, 0.55, 0.45, 0.30]])
    adv_before = advantages(raw_global)
    assert float(adv_before[0, 0]) > 1.0

    severe = {100: ("extra_face_severe_anatomy", "diffdoctor_whole_image_alert")}
    adv_after, global_receipt = truncate_severe_advantages(adv_before, [severe], [seeds])
    assert float(adv_after[0, 0]) == 0.0
    # Non-severe candidates must not be recentered or altered.
    torch.testing.assert_close(adv_after[0, 1:], adv_before[0, 1:])

    # Regional channel: candidate 0 has high hand advantage (+0.9) and positive face (+0.4),
    # candidate 1 has normal opposing face/hand (+0.6, -0.6).
    masks = torch.zeros(8, 2, 8)
    masks[:, 0, :4] = 1.0
    masks[:, 1, 4:] = 1.0
    reg_adv = torch.tensor([
        [0.4, 0.9],
        [0.6, -0.6],
        [-0.3, 0.5],
        [0.2, -0.2],
        [-0.5, 0.3],
        [0.3, -0.4],
        [-0.2, 0.2],
        [-0.5, -0.7],
    ])
    scores = RegionScores(
        seeds=seeds,
        region_ids=("p1:face", "p1:right_hand"),
        masks=masks,
        advantages=reg_adv,
        severe_candidates=severe,
    )
    ungated = prepare_regions(scores, seeds, torch.ones(8), "D", anomaly_guard=False)
    gated = prepare_regions(scores, seeds, torch.ones(8), "D", anomaly_guard=True)
    assert float(ungated.advantages[0].max()) > 0.0
    assert float(gated.advantages[0].max()) == 0.0
    assert float(gated.weights[0].sum()) == 0.0
    torch.testing.assert_close(gated.advantages[1:], ungated.advantages[1:])
    return {
        "regression_case": "extra_face_high_hand_score_suppression",
        "global_before_candidate0": float(adv_before[0, 0]),
        "global_after_candidate0": float(adv_after[0, 0]),
        "non_severe_unchanged": True,
        "regional_suppressed_slots": gated.diagnostics["severe_truncation"]["truncated_slots"],
        "regional_suppressed_mass": gated.diagnostics["severe_truncation"]["suppressed_positive_mass"],
        "global_suppressed_mass": global_receipt["suppressed_positive_mass"],
    }


def audit() -> dict:
    v3_eval = json.loads((V3_ROOT / "output" / "evaluation_summary_all_arms.json").read_text(encoding="utf-8"))
    face_eval = json.loads((V3_ROOT / "output" / "face_id_comparison_80.json").read_text(encoding="utf-8"))
    holdout_audit = json.loads((V3_ROOT / "data" / "stage3_holdout_pool_audit.json").read_text(encoding="utf-8"))
    holdout_eval = json.loads((V3_ROOT / "output" / "stage3_holdout_evaluation.json").read_text(encoding="utf-8"))

    replay = v3_eval.get("selection_replay_8_choose_1", v3_eval.get("replay_8_choose_1", {}))
    truncation_check = _verify_severe_truncation_regression()

    # Enforce Section 4.12 admission gate strictly.
    gate_check = holdout_audit.get("production_gate_target_check", {})
    unseen_groups = int(holdout_audit.get("deduplicated_unseen_groups", 0))
    unseen_candidates = int(holdout_audit.get("deduplicated_unseen_candidates", 0))
    meets_gate = bool(gate_check.get("meets_production_gate_sample_size", False))

    return {
        "mode": "offline_reward_calibration_audit_no_api",
        "truncation_regression": truncation_check,
        "v3_offline_benchmarks": {
            "source_dir": str(V3_ROOT),
            "arms_present": list(v3_eval.get("arms", {}).keys()) if isinstance(v3_eval.get("arms"), dict) else [],
            "replay_keys": list(replay.keys()) if isinstance(replay, dict) else [],
            "face_id_models": list(face_eval.keys())[:10] if isinstance(face_eval, dict) else [],
        },
        "stage3_holdout_gate": {
            "unseen_groups": unseen_groups,
            "unseen_candidates": unseen_candidates,
            "gate_check": gate_check,
            "meets_production_gate": meets_gate,
            "holdout_eval_keys": list(holdout_eval.keys())[:10] if isinstance(holdout_eval, dict) else [],
            "online_rl_admission": "APPROVED" if meets_gate else "OFFLINE_REVIEW_ONLY_BLOCKED_FOR_ONLINE_RL",
        },
        "editscore_status": {
            "local_weights_present": False,
            "online_rl_admission": "NOT_ADMITTED_REQUIRES_OFFLINE_BENCHMARK",
        },
    }


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
