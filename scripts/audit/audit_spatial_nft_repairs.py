"""Read-only offline acceptance audit for Spatial DiffusionNFT count review, independent reservation, and A1/C1 per-hand comparison.

Never modifies historical server directories, never calls online Gemini, never starts live training,
and never touches independent test sets.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import replace
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tarfile
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.audit import audit_hand_quality_judges as old
from scripts.audit import audit_hand_spatial_nft as base_audit
from src.data.canvas_contract import native_pad
from src.pose_control.qwen21_semantic_rl.anatomy_gate import (
    DUPLICATE_BOX_REVIEW_POLICY,
    DUPLICATE_BOX_REVIEW_V2_POLICY,
    count_guard,
    diagnosis,
)
from src.pose_control.qwen21_semantic_rl.config import RegionConfigSpec, load_config, sha256_json
from src.pose_control.qwen21_semantic_rl.edit_nft import EditRecipe, _candidate_loss, advantages as global_advantages
from src.pose_control.qwen21_semantic_rl.face_hand_credit import allocate, compile_credit
from src.pose_control.qwen21_semantic_rl.judge.group_reward.rank_compiler import compile_group_rankings
from src.pose_control.qwen21_semantic_rl.judge.group_reward.response_validator import validate_group_response
from src.pose_control.qwen21_semantic_rl.judge.group_reward.reward_adapter import (
    adapt_group_to_critiques,
    resolve_candidate_mapping,
)
from src.pose_control.qwen21_semantic_rl.judge.group_reward.score_compiler import compile_expected_scores
from src.pose_control.qwen21_semantic_rl.nft_regions import RegionScores, prepare_regions, truncate_severe_advantages
from src.pose_control.qwen21_semantic_rl.nft_scoring import (
    GLOBAL_SCORE_WEIGHTS_DEFAULT,
    _anchors_from_rubric,
    compute_global_scores,
    extract_pending_count_candidates,
    extract_severe_candidates,
    scorer_signature,
)
from src.pose_control.qwen21_semantic_rl.output_image import rollout_canvas_asset
from src.pose_control.qwen21_semantic_rl.regions import (
    PRE_ELIGIBILITY_RESERVATION_POLICY,
    build_spatial_credit,
    severe_protection_tokens,
)
from src.pose_control.qwen21_semantic_rl.rewards import severe_regions
from src.pose_control.qwen21_semantic_rl.study_pose import _target_poses, match_candidate


TASK4_DIR = "DiffusionNFT与SpatialNFT整改验收-20261226/results/task4_arm_d_u01_isolated_v2"
TASK4_REPORT = f"{TASK4_DIR}/task4_acceptance_report.json"
TASK4_REPORT_SHA = "d4fad87d60e9f4bf31fb07c7f72512718646b245efe27fbd618414b81a5c0cff"
TASK4_CREDIT_DIR = f"{TASK4_DIR}/rollout_scoring/group_0001_author5_pair_715_65b38376"


import time


def _tar_read(paths: list[str], *, chunk_size: int = 160) -> dict[str, bytes]:
    """Read pinned regular files from sg:/data/shangguanrz/pic-edit-experiments/RL in memory."""
    unique_paths = list(dict.fromkeys(paths))
    for p in unique_paths:
        old.require(".." not in p and not p.startswith("/"), f"Unsafe path: {p}")
    out: dict[str, bytes] = {}
    for start in range(0, len(unique_paths), chunk_size):
        chunk = unique_paths[start:start + chunk_size]
        payload = ("\n".join(chunk) + "\n").encode("utf-8")
        last_exc: Exception | None = None
        data: bytes | None = None
        for attempt in range(4):
            try:
                data = subprocess.check_output(
                    [
                        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
                        "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4",
                        "sg", f"cd {old.REMOTE} && tar -czf - -T -",
                    ],
                    input=payload,
                    timeout=240,
                )
                break
            except subprocess.CalledProcessError as exc:
                last_exc = exc
                if exc.returncode != 255:
                    raise
                time.sleep(1.5 * (attempt + 1))
        if data is None:
            assert last_exc is not None
            raise last_exc
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
            for p in chunk:
                member = tf.getmember(p)
                old.require(member.isfile(), f"Not a regular file: {p}")
                out[p] = tf.extractfile(member).read()
    return out


def _box_cov(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    return inter / area_a if area_a > 0 else 0.0


def _tokens_in_box1000(box1000: list[int] | tuple[int, int, int, int], hw: tuple[int, int], valid_flat: torch.Tensor) -> torch.Tensor:
    """Boolean mask of valid (non-padding) tokens whose token center falls inside box1000."""
    height, width = hw
    th, tw = height // 16, width // 16
    x1 = box1000[0] / 1000.0 * width
    y1 = box1000[1] / 1000.0 * height
    x2 = box1000[2] / 1000.0 * width
    y2 = box1000[3] / 1000.0 * height
    ys = (np.arange(th) + 0.5) * 16.0
    xs = (np.arange(tw) + 0.5) * 16.0
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    inside = torch.from_numpy(((xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2)).reshape(-1))
    return inside & (valid_flat > 0)


def _probe_candidate_direct_gradients(
    prep,
    cand_idx: int,
    valid_flat: torch.Tensor,
    global_adv_val: float,
    recipe_d: EditRecipe,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact per-token L1 direct gradients of the global and local terms on differentiable v."""
    t_count = valid_flat.numel()
    v = torch.full((1, t_count, 2), 0.35, dtype=torch.float32, requires_grad=True)
    old_v = torch.zeros_like(v)
    ref_v = torch.zeros_like(v)
    noisy = torch.full_like(v, 0.85)
    clean = torch.zeros_like(v)
    local = (
        prep.masks[cand_idx:cand_idx + 1],
        prep.advantages[cand_idx:cand_idx + 1],
        prep.weights[cand_idx:cand_idx + 1],
        prep.reserved[cand_idx:cand_idx + 1],
    )
    _, terms = _candidate_loss(
        v, old_v, ref_v, noisy, clean, 0.5,
        torch.tensor([float(global_adv_val)], dtype=torch.float32),
        valid_flat.unsqueeze(0), recipe_d, local, return_terms=True,
    )
    if terms["global"] is not None and terms["global"].requires_grad:
        g_global = torch.autograd.grad(terms["global"], v, retain_graph=True)[0][0].abs().sum(-1)
    else:
        g_global = torch.zeros(t_count, dtype=torch.float32)
    slot_sum = terms["slots"].sum()
    if slot_sum.requires_grad:
        g_local = torch.autograd.grad(slot_sum, v)[0][0].abs().sum(-1)
    else:
        g_local = torch.zeros(t_count, dtype=torch.float32)
    return g_global, g_local


def _replay_one_bank_variants(
    *,
    bank_rel_path: str,
    bank_sha: str,
    arms_used: list[str],
    commit: dict[str, Any],
    blobs: dict[str, bytes],
    cond_manifest: dict[str, Any],
    base_rcfg: RegionConfigSpec,
) -> dict[str, Any]:
    """Read-only recomputation of one committed bank under all 4 policy combinations from raw response."""
    files = commit["files"]

    def _checked_json(rel: str) -> Any:
        raw = blobs[f"{bank_rel_path}/{rel}"]
        old.pinned(raw, files[rel])
        return json.loads(raw)

    ws_manifest = _checked_json("judge_workspace/manifest.json")
    mapping_doc = _checked_json("private/candidate_mapping.json")
    policy_binding = _checked_json("private/policy_binding.json")
    rubric = _checked_json("rubric.json")
    metrics = _checked_json("judge_results/metrics.json")
    raw_response = _checked_json("judge_results/response_validated.json")
    credit_ref = _checked_json("credit.json")
    credit_pt_raw = blobs[f"{bank_rel_path}/credit.pt"]
    old.pinned(credit_pt_raw, files["credit.pt"])
    credit_pt = torch.load(io.BytesIO(credit_pt_raw), map_location="cpu", weights_only=True)

    old.require(metrics.get("status") == "ok" and metrics.get("required_files_read_count") == 20, "Judge audit mismatch")
    n = 8
    seeds, canvas_shas, rollout_recs = [], [], []
    for idx in range(n):
        rec = _checked_json(f"{idx:04d}/rollout.json")
        asset = rollout_canvas_asset(rec)
        rel_img = f"{idx:04d}/{asset['path']}"
        old.require(rel_img in files and files[rel_img] == asset["sha256"], f"Image SHA mismatch {bank_rel_path}/{rel_img}")
        seeds.append(int(rec["seed"]))
        canvas_shas.append(asset["sha256"])
        rollout_recs.append(rec)

    ordered_cids = resolve_candidate_mapping(
        mapping_doc["mapping"], expected_count=n, expected_asset_shas=canvas_shas,
    )
    for idx, cid in enumerate(ordered_cids):
        entry = mapping_doc["mapping"][cid]
        old.require(int(entry["seed"]) == seeds[idx] and entry["candidate_dir"] == f"{idx:04d}", "Candidate mapping mismatch")

    hw = tuple(credit_ref["hw"])
    group_id = credit_ref["group_id"]
    target_people = cond_manifest["groups"][0]["target_people"]
    target_poses = tuple(_target_poses(target_people, hw))

    rollout0 = rollout_recs[0]
    if "canvas" in rollout0:
        orig_hw = tuple(rollout0["canvas"]["original_hw"])
        offset_xy = tuple(rollout0["canvas"].get("offset_xy", (0, 0)))
        canvas = native_pad(orig_hw, center=offset_xy != (0, 0))
        if canvas.canvas_hw != hw:
            canvas = native_pad(orig_hw)
    else:
        canvas = native_pad(hw)
    valid_flat = canvas.token_valid_coverage().flatten()

    # Re-validate raw Gemini response & compile critiques from scratch
    protocol = ws_manifest["protocol_version"]
    validate_group_response(
        raw_response, ws_manifest,
        require_evidence=True, require_bbox=True, allow_null_bbox=True,
        require_score_distribution=True, require_overall_ranking=True,
        require_regional_rankings=True, allow_ties=True, strict_anatomy_gate=True,
    )
    compiled_scores = compile_expected_scores(
        raw_response, score_mode="expected", strict_anatomy_gate=True, protocol_version=protocol,
    )
    compiled_rankings = compile_group_rankings(raw_response, ws_manifest["read_order"])
    anchors = tuple(_anchors_from_rubric(rubric))
    preserve_constraints = rubric.get("criteria", {}).get("preserve_constraints", [])
    critiques, adapted_cids = adapt_group_to_critiques(
        compiled_scores, compiled_rankings,
        candidate_mapping=mapping_doc["mapping"], anchors=anchors,
        rubric_sha256=policy_binding["rubric_sha256"], cache_key=metrics["cache_key"],
        cache_hit=True, latency_s=0.0, attempts=1, usage=None,
        expected_asset_shas=canvas_shas, preserve_constraints=preserve_constraints,
    )
    old.require(adapted_cids == ordered_cids, "Adapted cids mismatch")

    global_rewards = [c["global_rewards"] for c in credit_ref["candidates"]]
    detections = [c["pose_detections"] for c in credit_ref["candidates"]]
    seed_tuple = tuple(seeds)
    target_id_elig = any(c["global_details"].get("id_eligible", 0) > 0 for c in credit_ref["candidates"])
    target_bg_align = all(c["global_details"].get("background_status") == "aligned" for c in credit_ref["candidates"])
    g_scores_map, _ = compute_global_scores(
        global_rewards, seed_tuple, weights=GLOBAL_SCORE_WEIGHTS_DEFAULT,
        target_identity_eligible=target_id_elig, target_background_aligned=target_bg_align,
    )
    r_vec = torch.tensor([[g_scores_map[s] for s in seed_tuple]], dtype=torch.float64)
    g_denom = float(r_vec.std(correction=0).item() + 1e-4)
    g_adv = global_advantages(r_vec)[0]  # [8]

    variants_spec = (
        ("legacy", "legacy", "legacy"),
        ("count_only", DUPLICATE_BOX_REVIEW_V2_POLICY, "legacy"),
        ("reservation_only", "legacy", PRE_ELIGIBILITY_RESERVATION_POLICY),
        ("both_repairs", DUPLICATE_BOX_REVIEW_V2_POLICY, PRE_ELIGIBILITY_RESERVATION_POLICY),
    )

    ref_adv = torch.tensor(credit_ref["advantage"], dtype=torch.float32)
    ref_masks_active = credit_pt["masks"]
    recipe_d = EditRecipe.pilot("joint", updates=1, prompts=1, candidates=8, reference_weight=1e-4)

    variant_out: dict[str, Any] = {}
    preps: dict[str, Any] = {}
    advs: dict[str, torch.Tensor] = {}
    details_by_var: dict[str, list[dict]] = {}
    anatomies: dict[str, dict] = {}
    region_ids: tuple[str, ...] = ()

    for label, c_pol, r_pol in variants_spec:
        rcfg = replace(base_rcfg, count_dispute_policy=c_pol, reservation_policy=r_pol)
        credits, details = [], []
        for idx, critique in enumerate(critiques):
            cand_ref = credit_ref["candidates"][idx]
            refs = match_candidate(target_people, detections[idx]["people"], anchors, hw=hw, cfg=rcfg)
            credit = build_spatial_credit(anchors, refs, critique.data, hw=hw, cfg=rcfg, background_support=None)
            credits.append(credit)
            details.append({
                "candidate": f"{idx:04d}",
                "critique": critique.record(),
                "pose_detections": detections[idx],
                "reference_regions": refs,
                "global_rewards": cand_ref["global_rewards"],
                "global_details": cand_ref["global_details"],
                "region_eligibility": credit.reasons,
                "reservation_states": credit.reservation_states,
            })
        region_ids = tuple(credits[0].region_ids)
        scores_t = torch.stack([c.scores for c in credits])
        ungated_t = torch.stack([c.masks for c in credits])
        reserved_t = (
            torch.stack([c.reserved_masks for c in credits])
            if r_pol != "legacy"
            else None
        )
        blocked = torch.tensor([severe_regions(c.data, region_ids) for c in critiques], dtype=torch.bool)
        severe = blocked & scores_t.isfinite() & (ungated_t.sum(-1) > 0)
        extra_prot = torch.stack([
            severe_protection_tokens(anchors, details[i]["reference_regions"], c.data, hw=hw, cfg=rcfg)
            for i, c in enumerate(critiques)
        ])
        protected = (severe[:, :, None] & (ungated_t > 0)).any(1) | extra_prot

        anat = diagnosis(raw_response, ordered_cids, n)
        if ws_manifest["person_count"] == 2:
            if c_pol == "legacy":
                anat = count_guard(anat, global_rewards, 0.0)
            else:
                anat = count_guard(
                    anat, global_rewards, 0.0,
                    policy=c_pol, target_people=target_people,
                    detections=detections, hw=hw, image_shas=canvas_shas,
                )
        failed = torch.tensor([cid in anat["failures"] for cid in ordered_cids], dtype=torch.bool)
        adv_t, attrs, _ = compile_credit(
            region_ids, scores_t, details, target_poses, hw, rcfg, severe, failed,
            anatomy=anat if c_pol != "legacy" else None,
        )
        active_mask = torch.tensor([attrs.get(k, {}).get("active", False) for k in region_ids], dtype=torch.bool)
        masks_active = ungated_t * active_mask.view(1, -1, 1)

        if label == "legacy":
            max_adv_diff = float((adv_t - ref_adv).abs().max().item())
            max_mask_diff = float((masks_active - ref_masks_active).abs().max().item())
            old.require(max_adv_diff <= 1e-6, f"Legacy replay adv mismatch {bank_sha}: {max_adv_diff}")
            old.require(max_mask_diff <= 1e-6, f"Legacy replay mask mismatch {bank_sha}: {max_mask_diff}")

        severe_map = extract_severe_candidates(anat, ordered_cids, seed_tuple, require_review=False)
        rs = RegionScores(
            seeds=seed_tuple, region_ids=region_ids, masks=masks_active, advantages=adv_t,
            protected=protected, severe_candidates=severe_map if severe_map else None,
            ungated_masks=ungated_t, reserved_masks=reserved_t,
        )
        prep = prepare_regions(rs, seed_tuple, valid_flat, "D")
        preps[label] = prep
        advs[label] = adv_t
        details_by_var[label] = details
        anatomies[label] = anat

        hand_cols = [j for j, name in enumerate(region_ids) if name.endswith("_hand")]
        face_cols = [j for j, name in enumerate(region_ids) if name.endswith(":face")]
        cg = anat.get("count_guard") or {}
        variant_out[label] = {
            "d_pos_hand_slots": int(sum(
                1 for i in range(n) for j in hand_cols if prep.weights[i, j] > 0 and adv_t[i, j] > 1e-6
            )),
            "d_neg_hand_slots": int(sum(
                1 for i in range(n) for j in hand_cols if prep.weights[i, j] > 0 and adv_t[i, j] < -1e-6
            )),
            "d_pos_face_slots": int(sum(
                1 for i in range(n) for j in face_cols if prep.weights[i, j] > 0 and adv_t[i, j] > 1e-6
            )),
            "d_neg_face_slots": int(sum(
                1 for i in range(n) for j in face_cols if prep.weights[i, j] > 0 and adv_t[i, j] < -1e-6
            )),
            "cleared_duplicate_boxes": list(cg.get("cleared_duplicate_boxes", ())),
            "pending_review": list(cg.get("pending_review", ())),
            "confirmed_count_errors": list(cg.get("confirmed", ())),
            "reserved_coverage_mean": prep.diagnostics["coverage"]["reserved_coverage"],
            "outside_coverage_mean": prep.diagnostics["coverage"]["outside_coverage"],
            "extra_reserved_tokens": prep.diagnostics["coverage"]["extra_reserved_tokens"],
            "all_canvas_reserved_candidates": prep.diagnostics["all_canvas_reserved_candidates"],
            "suppressed_hand_only_failed": sum(
                1 for rname, rstat in attrs.items() if rname.endswith("_hand")
                for sup in rstat.get("suppressions", ()) if sup["reasons"] == ["failed_candidate"]
            ),
            "suppressed_face_only_failed": sum(
                1 for rname, rstat in attrs.items() if rname.endswith(":face")
                for sup in rstat.get("suppressions", ()) if sup["reasons"] == ["failed_candidate"]
            ),
        }

    # Check reservation-only invariance of local advantages, weights, and active masks
    res_only_local_diffs = {
        "max_adv_diff": float((advs["reservation_only"] - advs["legacy"]).abs().max().item()),
        "max_weight_diff": float((preps["reservation_only"].weights - preps["legacy"].weights).abs().max().item()),
        "max_mask_diff": float((preps["reservation_only"].masks - preps["legacy"].masks).abs().max().item()),
    }
    old.require(max(res_only_local_diffs.values()) <= 1e-6, f"Reservation-only mutated local credit: {res_only_local_diffs}")

    # Probe gradients on every bbox_outside_prior face/hand region across all 4 variants
    outside_prior_records = []
    grad_cache: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_grad(var_label: str, c_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        key = (var_label, c_idx)
        if key not in grad_cache:
            grad_cache[key] = _probe_candidate_direct_gradients(
                preps[var_label], c_idx, valid_flat, float(g_adv[c_idx].item()), recipe_d,
            )
        return grad_cache[key]

    for i in range(n):
        cid = ordered_cids[i]
        cand_det = details_by_var["legacy"][i]
        for j, rid in enumerate(region_ids):
            if not rid.endswith((":face", "_hand")):
                continue
            if cand_det["region_eligibility"].get(rid) != "bbox_outside_prior":
                continue
            ref = cand_det["reference_regions"].get(rid, {})
            box = ref.get("bbox_1000")
            old.require(box is not None, f"Missing SDPose box for bbox_outside_prior {bank_sha} {cid} {rid}")
            in_box = _tokens_in_box1000(box, hw, valid_flat)
            n_in = int(in_box.sum().item())
            per_var_grad = {}
            for label in ("legacy", "count_only", "reservation_only", "both_repairs"):
                g_glob, g_loc = _get_grad(label, i)
                outside_mask = (~preps[label].reserved[i]) & (valid_flat > 0)
                n_out_in_box = int((in_box & outside_mask).sum().item())
                n_glob_grad_in_box = int((in_box & (g_glob > 0)).sum().item())
                n_loc_grad_in_box = int((in_box & (g_loc > 0)).sum().item())
                n_outside_grad_nonzero = int((outside_mask & (g_glob > 0)).sum().item())
                per_var_grad[label] = {
                    "own_slot_weight": float(preps[label].weights[i, j].item()),
                    "own_slot_mask_tokens": int((preps[label].masks[i, j] > 0).sum().item()),
                    "in_box_outside_tokens": n_out_in_box,
                    "in_box_global_grad_tokens": n_glob_grad_in_box,
                    "in_box_local_grad_tokens": n_loc_grad_in_box,
                    "outside_valid_tokens": int(outside_mask.sum().item()),
                    "outside_global_grad_tokens": n_outside_grad_nonzero,
                    "all_exposed": n_in > 0 and n_out_in_box == n_in,
                }
                old.require(
                    per_var_grad[label]["own_slot_weight"] == 0.0
                    and per_var_grad[label]["own_slot_mask_tokens"] == 0,
                    f"bbox_outside_prior slot unexpectedly received own local credit: {bank_sha} {cid} {rid} {label}",
                )
            outside_prior_records.append({
                "bank_path": bank_rel_path,
                "bank_sha256": bank_sha,
                "arms": arms_used,
                "group_id": group_id,
                "candidate_dir": f"{i:04d}",
                "anonymous_cid": cid,
                "seed": seeds[i],
                "image_canvas_sha256": canvas_shas[i],
                "region_id": rid,
                "sdpose_bbox_1000": list(box),
                "valid_tokens_in_box": n_in,
                "global_advantage_replay": round(float(g_adv[i].item()), 6),
                "global_norm_denom": round(g_denom, 6),
                "reservation_state_new": details_by_var["both_repairs"][i]["reservation_states"].get(rid),
                "by_variant": per_var_grad,
            })

    # Pair 089 specific evidence & controlled lift check
    count_dispute_records = []
    controlled_089 = None
    if group_id == "author6_pair_089_6944dc24":
        cg_old = anatomies["legacy"]["count_guard"]
        cg_new = anatomies["both_repairs"]["count_guard"]
        disputed_set = set(cg_old["disputed"])
        # Controlled lift: lift ONLY the 20 disputed sdpose_wrong_person_count flags, keep all else fixed
        ctrl_failures = {}
        for cid, reasons in anatomies["legacy"]["failures"].items():
            if cid in disputed_set:
                rem = [r for r in reasons if r != "sdpose_wrong_person_count"]
                if rem:
                    ctrl_failures[cid] = rem
            else:
                ctrl_failures[cid] = list(reasons)
        ctrl_failed = torch.tensor([cid in ctrl_failures for cid in ordered_cids], dtype=torch.bool)
        adv_ctrl, _, _ = compile_credit(
            region_ids, credit_pt["scores"], details_by_var["legacy"], target_poses, hw, base_rcfg,
            credit_pt["severe_regions"], ctrl_failed,
        )
        # Active masks using ungated from legacy
        ungated_leg = torch.stack([
            build_spatial_credit(
                anchors, details_by_var["legacy"][i]["reference_regions"], critiques[i].data, hw=hw, cfg=base_rcfg,
            ).masks
            for i in range(n)
        ])
        _, w_ctrl = allocate(
            region_ids, ungated_leg, adv_ctrl, "D",
            protected=credit_pt["severe_tokens"], valid=valid_flat, allow_interaction_only=False,
        )
        hand_cols = [j for j, name in enumerate(region_ids) if name.endswith("_hand")]
        controlled_089 = {
            "d_pos_hand_before": variant_out["legacy"]["d_pos_hand_slots"],
            "d_pos_hand_after_controlled_lift": int(sum(
                1 for i in range(n) for j in hand_cols if w_ctrl[i, j] > 0 and adv_ctrl[i, j] > 1e-6
            )),
            "d_neg_hand_before": variant_out["legacy"]["d_neg_hand_slots"],
            "d_neg_hand_after_controlled_lift": int(sum(
                1 for i in range(n) for j in hand_cols if w_ctrl[i, j] > 0 and adv_ctrl[i, j] < -1e-6
            )),
        }
        for i, cid in enumerate(ordered_cids):
            ppl = detections[i]["people"]
            max_cov = 0.0
            if len(ppl) >= 2:
                boxes = [p["box_xyxy"] for p in ppl]
                for a_i in range(len(boxes)):
                    for b_i in range(len(boxes)):
                        if a_i != b_i:
                            max_cov = max(max_cov, _box_cov(boxes[a_i], boxes[b_i]))
            rec_new = cg_new["candidates"][cid]
            count_dispute_records.append({
                "bank_path": bank_rel_path,
                "bank_sha256": bank_sha,
                "arms": arms_used,
                "candidate_dir": f"{i:04d}",
                "anonymous_cid": cid,
                "seed": seeds[i],
                "image_canvas_sha256": canvas_shas[i],
                "raw_person_count": len(ppl),
                "judge_person_count_correct": rec_new["judge_person_count_correct"],
                "max_pair_box_coverage": round(max_cov, 6),
                "old_in_failures": cid in anatomies["legacy"]["failures"],
                "new_disposition": rec_new["disposition"],
                "new_in_failures": cid in anatomies["both_repairs"]["failures"],
                "target_people_matched": rec_new["target_people_matched"],
                "matched_pair_separation": rec_new["review_evidence"].get("matched_pair_separation"),
                "extra_boxes": rec_new["review_evidence"]["extra_boxes"],
            })

    section05a_probe = None
    if group_id == "author6_pair_089_6944dc24" and any(a.startswith("D_") for a in arms_used):
        # Section 05a counterexample: mutate ONLY C03 (0005, seed 20664242) person_count_correct -> False in memory.
        c03_idx = ordered_cids.index("C03")
        old.require(c03_idx == 5 and seeds[c03_idx] == 20664242, "Expected C03 -> 0005 seed 20664242")
        mut_resp = deepcopy(raw_response)
        for cand_row in mut_resp["candidates"]:
            if cand_row["candidate_id"] == "C03":
                cand_row["preservation"]["person_count_correct"] = False
        validate_group_response(
            mut_resp, ws_manifest,
            require_evidence=True, require_bbox=True, allow_null_bbox=True,
            require_score_distribution=True, require_overall_ranking=True,
            require_regional_rankings=True, allow_ties=True, strict_anatomy_gate=True,
        )
        mut_comp_s = compile_expected_scores(mut_resp, score_mode="expected", strict_anatomy_gate=True, protocol_version=protocol)
        mut_comp_r = compile_group_rankings(mut_resp, ws_manifest["read_order"])
        mut_critiques, _ = adapt_group_to_critiques(
            mut_comp_s, mut_comp_r, candidate_mapping=mapping_doc["mapping"], anchors=anchors,
            rubric_sha256=policy_binding["rubric_sha256"], cache_key=metrics["cache_key"],
            cache_hit=True, latency_s=0.0, attempts=1, usage=None,
            expected_asset_shas=canvas_shas, preserve_constraints=preserve_constraints,
        )
        sigmas_40 = [1.0 - s / 40.0 for s in range(41)]
        rcfg_res = replace(base_rcfg, reservation_policy=PRE_ELIGIBILITY_RESERVATION_POLICY)
        mut_credits, mut_details = [], []
        for idx, critique in enumerate(mut_critiques):
            cand_ref = credit_ref["candidates"][idx]
            refs = match_candidate(target_people, detections[idx]["people"], anchors, hw=hw, cfg=rcfg_res)
            cred = build_spatial_credit(anchors, refs, critique.data, hw=hw, cfg=rcfg_res, background_support=None)
            mut_credits.append(cred)
            mut_details.append({
                "candidate": f"{idx:04d}", "critique": critique.record(),
                "pose_detections": detections[idx], "reference_regions": refs,
                "global_rewards": cand_ref["global_rewards"], "global_details": cand_ref["global_details"],
                "region_eligibility": cred.reasons, "reservation_states": cred.reservation_states,
            })
        mut_rids = tuple(mut_credits[0].region_ids)
        mut_scores = torch.stack([c.scores for c in mut_credits])
        mut_ungated = torch.stack([c.masks for c in mut_credits])
        mut_reserved = torch.stack([c.reserved_masks for c in mut_credits])
        mut_blocked = torch.tensor([severe_regions(c.data, mut_rids) for c in mut_critiques], dtype=torch.bool)
        mut_severe = mut_blocked & mut_scores.isfinite() & (mut_ungated.sum(-1) > 0)
        mut_extra_prot = torch.stack([
            severe_protection_tokens(anchors, mut_details[i]["reference_regions"], c.data, hw=hw, cfg=rcfg_res)
            for i, c in enumerate(mut_critiques)
        ])
        mut_prot = (mut_severe[:, :, None] & (mut_ungated > 0)).any(1) | mut_extra_prot

        probe_by_policy = {}
        for p_label, p_name in (("v1_before", DUPLICATE_BOX_REVIEW_POLICY), ("v2_after", DUPLICATE_BOX_REVIEW_V2_POLICY)):
            anat_m = count_guard(
                diagnosis(mut_resp, ordered_cids, n), global_rewards, 0.0,
                policy=p_name, target_people=target_people,
                detections=detections, hw=hw, image_shas=canvas_shas,
            )
            failed_m = torch.tensor([cid in anat_m["failures"] for cid in ordered_cids], dtype=torch.bool)
            adv_m, attrs_m, _ = compile_credit(
                mut_rids, mut_scores, mut_details, target_poses, hw, rcfg_res, mut_severe, failed_m, anatomy=anat_m,
            )
            act_m = torch.tensor([attrs_m.get(k, {}).get("active", False) for k in mut_rids], dtype=torch.bool)
            masks_m = mut_ungated * act_m.view(1, -1, 1)
            sev_map_m = extract_severe_candidates(anat_m, ordered_cids, seed_tuple, require_review=False)
            pend_map_m = extract_pending_count_candidates(anat_m, ordered_cids, seed_tuple, count_dispute_policy=p_name)
            rs_m = RegionScores(
                seeds=seed_tuple, region_ids=mut_rids, masks=masks_m, advantages=adv_m,
                protected=mut_prot, severe_candidates=sev_map_m if sev_map_m else None,
                ungated_masks=mut_ungated, reserved_masks=mut_reserved,
                pending_count_candidates=pend_map_m if pend_map_m else None,
            )
            prep_m = prepare_regions(rs_m, seed_tuple, valid_flat, "D")
            c03_pos_local_weights = int(sum(
                1 for j in range(len(mut_rids)) if prep_m.weights[c03_idx, j] > 0 and adv_m[c03_idx, j] > 1e-6
            ))
            outside_m = (~prep_m.reserved[c03_idx]) & (valid_flat > 0)
            n_outside = int(outside_m.sum().item())

            arms_05a = {}
            for arm_name, rec_obj in (
                ("D", EditRecipe.pilot("joint", updates=1, prompts=1, candidates=8, reference_weight=1e-4)),
                ("E", EditRecipe.pilot("joint", updates=1, prompts=1, candidates=8, reference_weight=1e-4, anomaly_guard=True)),
                ("F", EditRecipe.pilot("joint", updates=1, prompts=1, candidates=8, reference_weight=1e-4, stage_weighting="phase_credit")),
            ):
                a_mat = global_advantages(r_vec).clone()
                if pend_map_m:
                    a_mat, pend_rcpt = truncate_severe_advantages(a_mat, [pend_map_m], [seed_tuple])
                else:
                    pend_rcpt = {"flagged_candidates": 0, "truncated_candidates": 0, "suppressed_positive_mass": 0.0, "events": []}
                if rec_obj.anomaly_guard:
                    a_mat, anom_rcpt = truncate_severe_advantages(a_mat, [sev_map_m], [seed_tuple])
                else:
                    anom_rcpt = {"flagged_candidates": 0, "truncated_candidates": 0, "suppressed_positive_mass": 0.0, "events": []}
                # Probe at current == old with non-zero residual as specified in Section 05a
                v_p = torch.full((1, valid_flat.numel(), 2), 0.35, dtype=torch.float32, requires_grad=True)
                old_p = v_p.detach().clone()
                ref_p = old_p.clone()
                noisy_p = torch.full_like(v_p, 0.85)
                clean_p = torch.zeros_like(v_p)
                _, terms_p = _candidate_loss(
                    v_p, old_p, ref_p, noisy_p, clean_p, 0.5, a_mat[0, c03_idx:c03_idx + 1],
                    valid_flat.unsqueeze(0), rec_obj,
                    (prep_m.masks[c03_idx:c03_idx + 1], prep_m.advantages[c03_idx:c03_idx + 1],
                     prep_m.weights[c03_idx:c03_idx + 1], prep_m.reserved[c03_idx:c03_idx + 1]),
                    sigmas=sigmas_40, region_ids=mut_rids, return_terms=True,
                )
                g_glob_p = torch.autograd.grad(terms_p["global"], v_p)[0][0].abs().sum(-1)
                n_out_grad = int((outside_m & (g_glob_p > 0)).sum().item())
                other_unchanged = all(
                    abs(float(a_mat[0, k].item()) - float(g_adv[k].item())) <= 1e-6
                    for k in range(n) if k != c03_idx
                )
                arms_05a[arm_name] = {
                    "c03_global_advantage": round(float(a_mat[0, c03_idx].item()), 6),
                    "outside_valid_tokens": n_outside,
                    "outside_global_grad_tokens_at_current_eq_old": n_out_grad,
                    "other_7_candidates_unrecentered": other_unchanged,
                    "pending_count_truncated": pend_rcpt["truncated_candidates"],
                    "anomaly_guard_truncated": anom_rcpt["truncated_candidates"],
                }
            probe_by_policy[p_label] = {
                "policy": p_name,
                "c03_disposition": anat_m["count_guard"]["candidates"]["C03"]["disposition"],
                "c03_raw_sdpose_person_count": global_rewards[c03_idx]["person_count"],
                "c03_positive_local_weight_slots": c03_pos_local_weights,
                "arms": arms_05a,
            }
        old.require(probe_by_policy["v1_before"]["arms"]["D"]["outside_global_grad_tokens_at_current_eq_old"] == 6632, "05a v1 D repro mismatch")
        old.require(probe_by_policy["v1_before"]["arms"]["E"]["outside_global_grad_tokens_at_current_eq_old"] == 0, "05a v1 E repro mismatch")
        for arm_name in ("D", "E", "F"):
            old.require(probe_by_policy["v2_after"]["arms"][arm_name]["c03_global_advantage"] == 0.0, f"05a v2 {arm_name} adv != 0")
            old.require(probe_by_policy["v2_after"]["arms"][arm_name]["outside_global_grad_tokens_at_current_eq_old"] == 0, f"05a v2 {arm_name} grad != 0")
            old.require(probe_by_policy["v2_after"]["arms"][arm_name]["other_7_candidates_unrecentered"], f"05a v2 {arm_name} recentered!")
        section05a_probe = {
            "bank_path": bank_rel_path, "bank_sha256": bank_sha,
            "candidate_dir": "0005", "anonymous_cid": "C03", "seed": 20664242,
            "image_canvas_sha256": canvas_shas[c03_idx],
            "original_c03_global_advantage": round(float(g_adv[c03_idx].item()), 6),
            "by_policy": probe_by_policy,
        }

    return {
        "bank_path": bank_rel_path,
        "bank_sha256": bank_sha,
        "arms": arms_used,
        "group_id": group_id,
        "hw": list(hw),
        "global_norm_denom": round(g_denom, 6),
        "legacy_max_adv_diff": float((advs["legacy"] - ref_adv).abs().max().item()),
        "reservation_only_local_diffs": res_only_local_diffs,
        "variants": variant_out,
        "outside_prior_records": outside_prior_records,
        "controlled_089": controlled_089,
        "count_dispute_records": count_dispute_records,
        "section05a_probe": section05a_probe,
    }


def _audit_isolated_u01(blobs: dict[str, bytes]) -> dict[str, Any]:
    """Read-only verification of isolated Arm D U01 (task 715), including C08 (0003) P2 right_hand occluded probe."""
    rep_raw = blobs[TASK4_REPORT]
    old.pinned(rep_raw, TASK4_REPORT_SHA)
    rep = json.loads(rep_raw)
    score_receipt = rep["score_receipt"]
    credit_json_raw = blobs[f"{TASK4_CREDIT_DIR}/credit.json"]
    credit_pt_raw = blobs[f"{TASK4_CREDIT_DIR}/credit.pt"]
    old.pinned(credit_json_raw, score_receipt["credit_json_sha256"])
    old.pinned(credit_pt_raw, score_receipt["credit_pt_sha256"])
    credit = json.loads(credit_json_raw)
    credit_pt = torch.load(io.BytesIO(credit_pt_raw), map_location="cpu", weights_only=True)
    rubric = json.loads(blobs[f"{TASK4_CREDIT_DIR}/rubric.json"])
    rollout3 = json.loads(blobs[f"{TASK4_CREDIT_DIR}/0003/rollout.json"])

    r0 = rep["step_receipt"]["regional"][0]
    rids = tuple(r0["region_ids"])
    ws = r0["weights"]
    hand_nonzero = sum(w[j] > 0 for w in ws for j, rid in enumerate(rids) if rid.endswith("_hand"))
    hand_total = sum(1 for _ in ws for rid in rids if rid.endswith("_hand"))
    face_nonzero = sum(w[j] > 0 for w in ws for j, rid in enumerate(rids) if rid.endswith(":face"))
    face_total = sum(1 for _ in ws for rid in rids if rid.endswith(":face"))
    fh = credit["region_statistics"]["face_hand"]
    hand_topo_active = {k: bool(v["per_channel"]["topology"]["active"]) for k, v in fh.items() if k.endswith("_hand")}
    elig_counts = Counter(
        (rid, reason)
        for cand in credit["candidates"]
        for rid, reason in cand["region_eligibility"].items()
        if rid.endswith((":face", "_hand", ":interaction"))
    )
    anat = credit.get("anatomy") or {}
    cg = anat.get("count_guard") or {}

    # Probe C08 (0003) P2 right_hand normal-occlusion box under legacy vs pre_eligibility_union_v1
    hw = tuple(credit["hw"])
    anchors = tuple(_anchors_from_rubric(rubric))
    if rollout3.get("output_hw"):
        orig_hw = tuple(rollout3["output_hw"])
        vr = rollout3.get("valid_rect")
        centered = bool(vr and (vr[0] != 0 or vr[1] != 0))
        canvas = native_pad(orig_hw, center=centered)
        if canvas.canvas_hw != hw:
            canvas = native_pad(orig_hw)
    else:
        canvas = native_pad(hw)
    valid_flat = canvas.token_valid_coverage().flatten()
    seeds = tuple(int(b["seed"]) for b in score_receipt["candidate_bindings"])
    g_rewards = [c["global_rewards"] for c in credit["candidates"]]
    g_map, _ = compute_global_scores(
        g_rewards, seeds, weights=GLOBAL_SCORE_WEIGHTS_DEFAULT,
        target_identity_eligible=any(c["global_details"].get("id_eligible", 0) > 0 for c in credit["candidates"]),
        target_background_aligned=all(c["global_details"].get("background_status") == "aligned" for c in credit["candidates"]),
    )
    g_adv = global_advantages(torch.tensor([[g_map[s] for s in seeds]], dtype=torch.float64))[0]
    c08_idx = anat["ordered_ids"].index("C08")
    old.require(c08_idx == 3, f"Expected C08 at index 3 in task 715, got {c08_idx}")
    c08_rh_ref = credit["candidates"][c08_idx]["reference_regions"]["p2:right_hand"]
    c08_box = list(c08_rh_ref["bbox_1000"])
    in_c08_box = _tokens_in_box1000(c08_box, hw, valid_flat)
    n_in_c08 = int(in_c08_box.sum().item())

    rcfg_leg = RegionConfigSpec(
        credit_protocol="separated", visibility_policy="review",
        min_valid=4, std_floor=0.05, min_confidence=0.5, dilate=0.15, soft_sigma_px=8.0,
    )
    rcfg_res = replace(rcfg_leg, reservation_policy=PRE_ELIGIBILITY_RESERVATION_POLICY)
    ungated_715 = torch.stack([
        build_spatial_credit(anchors, c["reference_regions"], c["critique"]["data"], hw=hw, cfg=rcfg_leg).masks
        for c in credit["candidates"]
    ])
    reserved_715 = torch.stack([
        build_spatial_credit(anchors, c["reference_regions"], c["critique"]["data"], hw=hw, cfg=rcfg_res).reserved_masks
        for c in credit["candidates"]
    ])
    adv_715 = torch.tensor(credit["advantage"], dtype=torch.float32)
    recipe_d = EditRecipe.pilot("joint", updates=1, prompts=1, candidates=8, reference_weight=1e-4)
    c08_probe_by_var = {}
    for v_label, res_tensor in (("legacy", None), ("reservation_fixed", reserved_715)):
        rs = RegionScores(
            seeds=seeds, region_ids=rids, masks=credit_pt["masks"], advantages=adv_715,
            protected=credit_pt.get("severe_tokens"), ungated_masks=ungated_715, reserved_masks=res_tensor,
        )
        prep = prepare_regions(rs, seeds, valid_flat, "D")
        g_glob, g_loc = _probe_candidate_direct_gradients(prep, c08_idx, valid_flat, float(g_adv[c08_idx].item()), recipe_d)
        c08_probe_by_var[v_label] = {
            "in_box_global_grad_tokens": int((in_c08_box & (g_glob > 0)).sum().item()),
            "in_box_local_grad_tokens": int((in_c08_box & (g_loc > 0)).sum().item()),
            "own_slot_weight": float(prep.weights[c08_idx, rids.index("p2:right_hand")].item()),
        }
    old.require(c08_probe_by_var["legacy"]["in_box_global_grad_tokens"] == 49, f"Task 715 C08 legacy != 49: {c08_probe_by_var}")
    old.require(c08_probe_by_var["reservation_fixed"]["in_box_global_grad_tokens"] == 0, "Task 715 C08 fixed != 0")
    old.require(c08_probe_by_var["legacy"]["in_box_local_grad_tokens"] == 0 and c08_probe_by_var["reservation_fixed"]["in_box_local_grad_tokens"] == 0, "Task 715 C08 local != 0")

    return {
        "note": "Historical snapshot predating current repairs; reported separately.",
        "report_path": TASK4_REPORT,
        "report_sha256": TASK4_REPORT_SHA,
        "credit_json_sha256": score_receipt["credit_json_sha256"],
        "credit_pt_sha256": score_receipt["credit_pt_sha256"],
        "pair_id": rep["pair_id"],
        "group_id": credit["group_id"],
        "hw": credit["hw"],
        "credit_pt_shapes": {k: list(v.shape) for k, v in credit_pt.items() if isinstance(v, torch.Tensor)},
        "hand_nonzero_weights": f"{hand_nonzero}/{hand_total}",
        "hand_nonzero_count": hand_nonzero,
        "hand_total_count": hand_total,
        "face_nonzero_weights": f"{face_nonzero}/{face_total}",
        "face_nonzero_count": face_nonzero,
        "face_total_count": face_total,
        "hand_topology_active_by_slot": hand_topo_active,
        "hand_topology_active_count": sum(hand_topo_active.values()),
        "count_guard_disputed": list(cg.get("disputed", ())),
        "count_guard_confirmed": list(cg.get("confirmed", ())),
        "bbox_outside_prior_count": sum(v for (_, reason), v in elig_counts.items() if reason == "bbox_outside_prior"),
        "region_eligibility_summary": {f"{rid}:{reason}": cnt for (rid, reason), cnt in sorted(elig_counts.items())},
        "c08_0003_p2_right_hand_occluded_probe": {
            "candidate_dir": "0003", "anonymous_cid": "C08", "seed": seeds[c08_idx],
            "region_id": "p2:right_hand", "eligibility": "occluded_normal",
            "sdpose_bbox_1000": c08_box, "valid_tokens_in_box": n_in_c08,
            "global_advantage_replay": round(float(g_adv[c08_idx].item()), 6),
            "by_variant": c08_probe_by_var,
        },
    }


def _audit_per_hand_a1_c1(data: dict[str, Any]) -> dict[str, Any]:
    """Offline A1 vs C1 per-hand comparison with blind labels strictly as external reference."""
    # Verify whole-image & crop SHA alignment across V2 and V3
    hand_sha_map = old.common_inputs(data[old.MAPPING]["by_anon_id"])
    v3_raw = (old.EXP / old.V3 / "data/v3_blind_visual_reference.json").read_bytes().replace(b"\r\n", b"\n")
    old.pinned(v3_raw, "3679d8fb9e9bc91a0c7ba400577f310067a9c92553268eb708dca6a8e2d286b4")
    v3_tasks = json.loads(v3_raw)["tasks"]
    v2_ref = data[old.V2_REF]
    archive = data[old.ARM_DATA]

    # 1. Analyze overlap between V2 severe (7) and V3 finger_separation abnormal (10)
    v2_severe_keys = set()
    v3_gap_keys = set()
    v3_normal_keys = set()
    v3_unclear_keys = set()
    for i, task in enumerate(old.TASKS, 1):
        t_v3 = f"Task_{i:03}"
        gap_map = v3_tasks[t_v3]["finger_separation"]
        for key, truth in v2_ref[task]["hands"].items():
            full_key = f"{task}/{key}"
            if truth["is_severe_deformity"]:
                v2_severe_keys.add(full_key)
            glab = gap_map[key]
            if glab in old.POS:
                v3_gap_keys.add(full_key)
            elif glab in old.NEG:
                v3_normal_keys.add(full_key)
            else:
                v3_unclear_keys.add(full_key)

    label_overlap = {
        "total_hand_slots": 160,
        "v2_severe_total": len(v2_severe_keys),
        "v3_gap_abnormal_total": len(v3_gap_keys),
        "overlap_both_v2_severe_and_v3_gap": len(v2_severe_keys & v3_gap_keys),
        "overlap_keys": sorted(v2_severe_keys & v3_gap_keys),
        "v2_severe_only_keys": sorted(v2_severe_keys - v3_gap_keys),
        "v3_gap_only_keys": sorted(v3_gap_keys - v2_severe_keys),
        "v3_confirmed_normal_fingers_total": len(v3_normal_keys),
        "v3_unassessable_occluded_total": len(v3_unclear_keys),
        "caution": "Unlabeled-as-severe hands (153/160 in V2) MUST NOT be treated as confirmed normal.",
    }

    # 2. Separate statistics for finger topology, wrist-relative gesture, and contact evidence
    contact_coverage_v2 = Counter()
    gesture_signal_coverage_v2 = Counter()
    for task in old.TASKS:
        spec = data[f"{old.V2}/dataset/{task}/specialist_signals.json"]["by_cid"]
        for cid, row in spec.items():
            elig = row.get("region_eligibility", {})
            if "p1_p2:interaction" in elig:
                contact_coverage_v2["tasks_x_cands_with_interaction_anchor"] += 1
                contact_coverage_v2[f"eligibility:{elig['p1_p2:interaction']}"] += 1
            for slot, gval in row.get("hand_gesture_01", {}).items():
                gesture_signal_coverage_v2["total_hand_slots"] += 1
                if gval is not None:
                    gesture_signal_coverage_v2["measurable_sdpose_gesture"] += 1
                else:
                    gesture_signal_coverage_v2["missing_sdpose_gesture"] += 1

    arms_report = {}
    for arm in ("A1", "C1"):
        st = Counter()
        unpassed_severe_pos = []
        unpassed_gap_pos = []
        unpassed_severe_missed_alert = []
        normal_false_alerts = []
        normal_neg_adv_list = []

        topo_active_group_slots = 0
        gesture_active_group_slots = 0
        total_group_hand_slots = 0
        arm_has_interaction_slot = False

        for i, task in enumerate(old.TASKS, 1):
            t_v3 = f"Task_{i:03}"
            per_cand = archive["arms"][arm][task]["per_cand"]
            fusion = archive["fusion"][arm][task]
            gap_map = v3_tasks[t_v3]["finger_separation"]
            if "p1_p2:interaction" in fusion:
                arm_has_interaction_slot = True

            for slot in ("p1:left_hand", "p1:right_hand", "p2:left_hand", "p2:right_hand"):
                total_group_hand_slots += 1
                cstats = fusion[slot]["channel_stats"]
                if cstats["topology"]["active"]:
                    topo_active_group_slots += 1
                if cstats["gesture"]["active"]:
                    gesture_active_group_slots += 1

                for cid in sorted(per_cand):
                    key = f"{cid}_{slot}"
                    full_key = f"{task}/{key}"
                    row = per_cand[cid][slot]
                    r0 = float(fusion[slot]["schemes"]["R0_100_0"]["after_gate"][cid])
                    raw_exp = row["expected_score"]
                    evaluable = bool(row["evaluable"] and (row["confidence"] or 0.0) >= 0.5 and raw_exp is not None)
                    alert = bool(row["is_severe"] or (raw_exp is not None and raw_exp <= 1.0))
                    topo_val = (row.get("attributes_01") or {}).get("topology")

                    st["total_slots"] += 1
                    if not evaluable:
                        st["unevaluable_or_low_conf"] += 1
                    else:
                        st["evaluable_slots"] += 1
                    if evaluable and topo_val is not None:
                        st["evaluable_with_topology"] += 1
                    if r0 > 1e-6:
                        st["r0_positive_total"] += 1
                    elif r0 < -1e-6:
                        st["r0_negative_total"] += 1
                    else:
                        st["r0_zero_total"] += 1

                    # External blind-label checks
                    is_v2_sev = bool(v2_ref[task]["hands"][key]["is_severe_deformity"])
                    v3_lab = gap_map[key]
                    is_v3_gap = v3_lab in old.POS
                    is_v3_norm = v3_lab in old.NEG
                    is_v3_unclear = v3_lab == old.UNKNOWN

                    if is_v2_sev:
                        st["v2_severe_total"] += 1
                        if alert:
                            st["v2_severe_alert_hit"] += 1
                        else:
                            unpassed_severe_missed_alert.append({"slot": full_key, "expected_score": raw_exp, "r0": round(r0, 6)})
                        if r0 > 1e-6:
                            st["v2_severe_r0_positive"] += 1
                            unpassed_severe_pos.append({"slot": full_key, "expected_score": raw_exp, "r0": round(r0, 6)})
                        elif r0 < -1e-6:
                            st["v2_severe_r0_negative"] += 1
                    else:
                        if alert:
                            st["v2_non_severe_alert"] += 1

                    if is_v3_gap:
                        st["v3_gap_total"] += 1
                        if alert:
                            st["v3_gap_alert_hit"] += 1
                        if r0 > 1e-6:
                            st["v3_gap_r0_positive"] += 1
                            unpassed_gap_pos.append({"slot": full_key, "v3_label": v3_lab, "expected_score": raw_exp, "r0": round(r0, 6)})
                        elif r0 < -1e-6:
                            st["v3_gap_r0_negative"] += 1
                    elif is_v3_norm:
                        st["v3_confirmed_normal_total"] += 1
                        if alert:
                            st["v3_confirmed_normal_severe_alert"] += 1
                            normal_false_alerts.append({"slot": full_key, "v3_label": v3_lab, "expected_score": raw_exp, "r0": round(r0, 6)})
                        if r0 < -1e-6:
                            st["v3_confirmed_normal_r0_negative"] += 1
                            if r0 <= -0.5:
                                st["v3_confirmed_normal_r0_strong_negative_le_m05"] += 1
                                normal_neg_adv_list.append({"slot": full_key, "v3_label": v3_lab, "expected_score": raw_exp, "r0": round(r0, 6)})
                        elif r0 > 1e-6:
                            st["v3_confirmed_normal_r0_positive"] += 1
                    elif is_v3_unclear:
                        st["v3_unassessable_total"] += 1
                        if alert:
                            st["v3_unassessable_severe_alert"] += 1

        arms_report[arm] = {
            "total_slots": st["total_slots"],
            "evaluable_slots": st["evaluable_slots"],
            "unevaluable_or_low_conf": st["unevaluable_or_low_conf"],
            "finger_topology_channel": {
                "evaluable_slots_with_topology": st["evaluable_with_topology"],
                "active_group_hand_slots": topo_active_group_slots,
                "total_group_hand_slots": total_group_hand_slots,
            },
            "wrist_relative_gesture_channel": {
                "active_group_hand_slots": gesture_active_group_slots,
                "total_group_hand_slots": total_group_hand_slots,
            },
            "contact_channel": {
                "present_in_arm_archive": arm_has_interaction_slot,
                "note": "Offline A1/C1 V2 archive contains face/hand slots only; no independent interaction crop/slot.",
            },
            "v2_severe_7_external_check": {
                "total": st["v2_severe_total"],
                "severe_alert_hit": st["v2_severe_alert_hit"],
                "r0_positive_count": st["v2_severe_r0_positive"],
                "r0_negative_count": st["v2_severe_r0_negative"],
                "unpassed_positive_cases": unpassed_severe_pos,
                "missed_alert_cases": unpassed_severe_missed_alert,
            },
            "v3_gap_10_external_check": {
                "total": st["v3_gap_total"],
                "severe_alert_hit": st["v3_gap_alert_hit"],
                "r0_positive_count": st["v3_gap_r0_positive"],
                "r0_negative_count": st["v3_gap_r0_negative"],
                "unpassed_positive_cases": unpassed_gap_pos,
            },
            "confirmed_normal_hand_harm_external_check": {
                "v3_confirmed_normal_total": st["v3_confirmed_normal_total"],
                "severe_alert_false_positives_on_confirmed_normal": st["v3_confirmed_normal_severe_alert"],
                "severe_alert_false_positive_rate": round(
                    st["v3_confirmed_normal_severe_alert"] / max(st["v3_confirmed_normal_total"], 1), 4
                ),
                "r0_negative_on_confirmed_normal": st["v3_confirmed_normal_r0_negative"],
                "r0_strong_negative_le_m05_on_confirmed_normal": st["v3_confirmed_normal_r0_strong_negative_le_m05"],
                "r0_positive_on_confirmed_normal": st["v3_confirmed_normal_r0_positive"],
                "v2_non_severe_total_alerts_incl_unclear_and_gap": st["v2_non_severe_alert"],
                "v3_unassessable_severe_alerts": st["v3_unassessable_severe_alert"],
                "false_alert_examples_on_confirmed_normal": normal_false_alerts,
            },
        }

    # 3. Bouquet C01 (T2_open_palm_bouquet_164 / C01 -> 0006) sign transition
    t_bouq = "T2_open_palm_bouquet_164"
    bouquet_trace = {}
    for slot in ("p1:left_hand", "p1:right_hand"):
        bouquet_trace[slot] = {
            "v2_blind_severe": v2_ref[t_bouq]["hands"][f"C01_{slot}"]["is_severe_deformity"],
            "v2_blind_defect_type": v2_ref[t_bouq]["hands"][f"C01_{slot}"].get("defect_type"),
            "v3_finger_separation": v3_tasks["Task_002"]["finger_separation"][f"C01_{slot}"],
            "A1_group_judge": {
                "visibility": archive["arms"]["A1"][t_bouq]["per_cand"]["C01"][slot]["visibility"],
                "evaluable": archive["arms"]["A1"][t_bouq]["per_cand"]["C01"][slot]["evaluable"],
                "expected_score": archive["arms"]["A1"][t_bouq]["per_cand"]["C01"][slot]["expected_score"],
                "is_severe": archive["arms"]["A1"][t_bouq]["per_cand"]["C01"][slot]["is_severe"],
                "r0_after_gate": round(float(archive["fusion"]["A1"][t_bouq][slot]["schemes"]["R0_100_0"]["after_gate"]["C01"]), 6),
            },
            "C1_independent_crop": {
                "visibility": archive["arms"]["C1"][t_bouq]["per_cand"]["C01"][slot]["visibility"],
                "evaluable": archive["arms"]["C1"][t_bouq]["per_cand"]["C01"][slot]["evaluable"],
                "expected_score": archive["arms"]["C1"][t_bouq]["per_cand"]["C01"][slot]["expected_score"],
                "is_severe": archive["arms"]["C1"][t_bouq]["per_cand"]["C01"][slot]["is_severe"],
                "error_type": archive["arms"]["C1"][t_bouq]["per_cand"]["C01"][slot]["error_type"],
                "r0_after_gate": round(float(archive["fusion"]["C1"][t_bouq][slot]["schemes"]["R0_100_0"]["after_gate"]["C01"]), 6),
            },
        }

    # Verify required acceptance invariants from Task 04
    old.require(arms_report["A1"]["v2_severe_7_external_check"]["r0_positive_count"] == 2, "A1 severe R0+ mismatch")
    old.require(arms_report["C1"]["v2_severe_7_external_check"]["r0_positive_count"] == 0, "C1 severe R0+ mismatch")
    old.require(arms_report["A1"]["v3_gap_10_external_check"]["r0_positive_count"] == 3, "A1 gap R0+ mismatch")
    old.require(arms_report["C1"]["v3_gap_10_external_check"]["r0_positive_count"] == 2, "C1 gap R0+ mismatch")

    return {
        "aligned_inputs": {"tasks": 5, "candidates": 40, "hand_crops_sha_verified": len(hand_sha_map)},
        "label_overlap": label_overlap,
        "v2_specialist_gesture_coverage": dict(gesture_signal_coverage_v2),
        "v2_specialist_contact_coverage": dict(contact_coverage_v2),
        "arms": arms_report,
        "bouquet_C01_sign_transition": bouquet_trace,
    }


def _audit_05b_same_skeleton_counterexample() -> dict[str, Any]:
    """Reproduce Section 05b same-skeleton triple-box counterexample under v1 vs v2."""
    from tests.test_spatial_nft_repair_contracts import _diag_row, _make_person, _sha_tag

    hw = (512, 512)
    t1 = _make_person(220.0, 260.0, w=120.0, h=340.0)
    t2 = _make_person(280.0, 260.0, w=120.0, h=340.0)

    def _dup(width: float) -> dict:
        return _make_person(
            250.0, 260.0, w=120.0, h=340.0,
            box_override=[250.0 - width * 0.5, 260.0 - 170.0, 250.0 + width * 0.5, 260.0 + 170.0],
        )

    triple = [_dup(120.0), _dup(190.0), _dup(300.0)]
    ids = ["C01", "C02"]
    resp = {"candidates": [_diag_row("C01"), _diag_row("C02")]}
    rewards = [{"person_count": 0.0}, {"person_count": 1.0}]
    shas = [_sha_tag("audit-05b-same-skeleton"), _sha_tag("audit-05b-clean")]

    out = {}
    for label, pol in (("v1_before", DUPLICATE_BOX_REVIEW_POLICY), ("v2_after", DUPLICATE_BOX_REVIEW_V2_POLICY)):
        ev = count_guard(
            diagnosis(resp, ids, 2), deepcopy(rewards), 0.0,
            policy=pol, target_people=[t1, t2],
            detections=[{"people": triple}, {"people": [t1, t2]}], hw=hw, image_shas=shas,
        )
        sev = extract_severe_candidates(ev, ids, (1, 2), require_review=True)
        pend = extract_pending_count_candidates(ev, ids, (1, 2), count_dispute_policy=pol)
        rec = ev["count_guard"]["candidates"]["C01"]
        out[label] = {
            "policy": pol,
            "disposition": rec["disposition"],
            "in_failures": "C01" in ev["failures"],
            "e_arm_receives_failure": 1 in sev,
            "pending_count_seed_flagged": 1 in pend,
            "matched_pose_oks": rec["target_people_matched"]["matched_pose_oks"],
            "matched_pair_separation": rec["review_evidence"].get("matched_pair_separation"),
            "extra_boxes": rec["review_evidence"]["extra_boxes"],
        }
    old.require(out["v1_before"]["disposition"] == "duplicate_box_cleared", "05b v1 repro mismatch")
    old.require(out["v2_after"]["disposition"] == "pending_review" and out["v2_after"]["e_arm_receives_failure"] and out["v2_after"]["pending_count_seed_flagged"], "05b v2 fix mismatch")
    return out


def _policy_signatures() -> dict[str, dict[str, Any]]:
    cfg_base = load_config(REPO_ROOT / "configs/semantic_feedback_rl_face_hand.yaml")
    cli_ver = "agy-1.5.30"
    cli_sha_placeholder = "0" * 64
    out = {}
    for label, c_pol, r_pol in (
        ("legacy", "legacy", "legacy"),
        ("count_v1_only", DUPLICATE_BOX_REVIEW_POLICY, "legacy"),
        ("both_repairs_v1", DUPLICATE_BOX_REVIEW_POLICY, PRE_ELIGIBILITY_RESERVATION_POLICY),
        ("count_only", DUPLICATE_BOX_REVIEW_V2_POLICY, "legacy"),
        ("reservation_only", "legacy", PRE_ELIGIBILITY_RESERVATION_POLICY),
        ("both_repairs", DUPLICATE_BOX_REVIEW_V2_POLICY, PRE_ELIGIBILITY_RESERVATION_POLICY),
    ):
        cfg = deepcopy(cfg_base)
        cfg.region.count_dispute_policy = c_pol
        cfg.region.reservation_policy = r_pol
        cfg.validate()
        sig = scorer_signature(cfg, "joint", cli_ver, cli_sha_placeholder)
        out[label] = {
            "config_signature": cfg.signature(),
            "scorer_schema": sig["schema"],
            "reservation_tag": sig["reservation"],
            "count_dispute_policy": c_pol,
            "reservation_policy": r_pol,
            "scorer_signature_sha256": sig["signature_sha256"],
        }
    return out


def run_repair_audit() -> dict[str, Any]:
    data = base_audit.archived(base_audit.PINS)
    index = data[f"{base_audit.RUN}/Rollout数据池/index.jsonl"]
    prefix = old.REMOTE + "/"
    by_sha = {item["sha256"]: item["path"].removeprefix(prefix) for item in index if item["status"] == "eligible"}
    old.require(len(by_sha) == 31, f"Expected 31 eligible banks, got {len(by_sha)}")

    updates_all = [row for k, batch in data.items() if k.endswith("/updates.jsonl") for row in batch]
    cde_unique: dict[str, dict] = {}
    cde_arms: dict[str, list[str]] = {}
    for row in updates_all:
        if row["arm"] in ("C", "D", "E"):
            sha = row["bank_sha256"]
            cde_arms.setdefault(sha, []).append(f"{row['arm']}_U{row.get('update_index', row.get('step', '?')):02d}")
            cde_unique.setdefault(sha, row)
    old.require(len(cde_unique) == 15, f"Expected 15 deduplicated CDE banks, got {len(cde_unique)}")

    # Fetch bank commits first and verify SHA256
    commit_paths = [f"{by_sha[sha]}/bank.commit.json" for sha in cde_unique]
    raw_commits = _tar_read(commit_paths)
    commits: dict[str, dict] = {}
    for sha in cde_unique:
        p = by_sha[sha]
        rec = json.loads(raw_commits[f"{p}/bank.commit.json"])
        old.require(
            rec.pop("sha256") == sha256_json(rec) == sha
            and rec["status"] == "eligible" and rec["schema"] == "face_hand_bank_v1",
            f"Bank commit verification failed: {sha}",
        )
        commits[sha] = rec

    # Fetch all required read-only files for the 15 CDE banks + conditions + isolated U01 in one tar stream
    fetch_paths = []
    cond_ids = set()
    pool_train = {r["id"]: r for r in data[f"{base_audit.POOL}/pool.json"]["train"]}
    for sha, row in cde_unique.items():
        p = by_sha[sha]
        fetch_paths.extend([
            f"{p}/judge_workspace/manifest.json",
            f"{p}/private/candidate_mapping.json",
            f"{p}/private/policy_binding.json",
            f"{p}/rubric.json",
            f"{p}/judge_results/metrics.json",
            f"{p}/judge_results/response_validated.json",
            f"{p}/credit.json",
            f"{p}/credit.pt",
        ])
        for i in range(8):
            fetch_paths.append(f"{p}/{i:04d}/rollout.json")
        cond_ids.add(row["group_id"])
    for gid in sorted(cond_ids):
        fetch_paths.append(f"{base_audit.POOL}/conditions/{gid}/manifest.json")
    fetch_paths.extend([
        TASK4_REPORT,
        f"{TASK4_CREDIT_DIR}/credit.json",
        f"{TASK4_CREDIT_DIR}/credit.pt",
        f"{TASK4_CREDIT_DIR}/rubric.json",
        f"{TASK4_CREDIT_DIR}/0003/rollout.json",
    ])
    blobs = _tar_read(fetch_paths)

    # Verify condition manifests against pool.json pins
    cond_manifests = {}
    for gid in sorted(cond_ids):
        raw_m = blobs[f"{base_audit.POOL}/conditions/{gid}/manifest.json"]
        old.pinned(raw_m, pool_train[gid]["manifest_sha"])
        cond_manifests[gid] = json.loads(raw_m)

    base_rcfg = RegionConfigSpec(
        credit_protocol="separated", visibility_policy="review",
        min_valid=4, std_floor=0.05, min_confidence=0.5, dilate=0.15, soft_sigma_px=8.0,
    )

    bank_results = []
    for sha, row in cde_unique.items():
        bank_results.append(_replay_one_bank_variants(
            bank_rel_path=by_sha[sha],
            bank_sha=sha,
            arms_used=cde_arms[sha],
            commit=commits[sha],
            blobs=blobs,
            cond_manifest=cond_manifests[row["group_id"]],
            base_rcfg=base_rcfg,
        ))

    # Aggregate 4-column comparison across all 15 CDE banks
    four_col = {}
    all_outside_records = [rec for b in bank_results for rec in b["outside_prior_records"]]
    all_089_records = [rec for b in bank_results for rec in b["count_dispute_records"]]
    old.require(len(all_outside_records) == 44, f"Expected 44 bbox_outside_prior face/hand regions, got {len(all_outside_records)}")
    old.require(len(all_089_records) == 24, f"Expected 24 pair-089 candidates, got {len(all_089_records)}")

    # Find task 089 D U03 C03 -> 0005 p2:right_hand probe
    probe_089_d_c03 = next(
        rec for rec in all_outside_records
        if rec["group_id"] == "author6_pair_089_6944dc24"
        and any(a.startswith("D_") for a in rec["arms"])
        and rec["anonymous_cid"] == "C03"
        and rec["candidate_dir"] == "0005"
        and rec["region_id"] == "p2:right_hand"
    )
    old.require(probe_089_d_c03["sdpose_bbox_1000"] == [342, 485, 382, 521], "Unexpected 089 C03 p2:right_hand bbox")
    old.require(probe_089_d_c03["valid_tokens_in_box"] == 12, "Expected 12 valid tokens in 089 C03 p2:right_hand box")
    old.require(probe_089_d_c03["by_variant"]["legacy"]["in_box_global_grad_tokens"] == 12, "Legacy should leak 12 tokens")
    old.require(probe_089_d_c03["by_variant"]["reservation_only"]["in_box_global_grad_tokens"] == 0, "Fixed must drop to 0")
    old.require(probe_089_d_c03["by_variant"]["both_repairs"]["in_box_global_grad_tokens"] == 0, "Both must drop to 0")
    old.require(probe_089_d_c03["by_variant"]["both_repairs"]["in_box_local_grad_tokens"] == 0, "Local must stay 0")
    old.require(probe_089_d_c03["by_variant"]["both_repairs"]["outside_global_grad_tokens"] > 0, "Outside must retain grad")

    for label in ("legacy", "count_only", "reservation_only", "both_repairs"):
        orig_33_exposed = [r for r in all_outside_records if r["by_variant"]["legacy"]["all_exposed"]]
        old.require(len(orig_33_exposed) == 33, f"Expected 33 all-exposed baseline regions, got {len(orig_33_exposed)}")
        four_col[label] = {
            "banks": len(bank_results),
            "candidates": len(bank_results) * 8,
            "all15_d_pos_hand_slots": sum(b["variants"][label]["d_pos_hand_slots"] for b in bank_results),
            "all15_d_neg_hand_slots": sum(b["variants"][label]["d_neg_hand_slots"] for b in bank_results),
            "all15_d_pos_face_slots": sum(b["variants"][label]["d_pos_face_slots"] for b in bank_results),
            "all15_d_neg_face_slots": sum(b["variants"][label]["d_neg_face_slots"] for b in bank_results),
            "pair089_d_pos_hand_slots": sum(
                b["variants"][label]["d_pos_hand_slots"]
                for b in bank_results if b["group_id"] == "author6_pair_089_6944dc24"
            ),
            "pair089_d_neg_hand_slots": sum(
                b["variants"][label]["d_neg_hand_slots"]
                for b in bank_results if b["group_id"] == "author6_pair_089_6944dc24"
            ),
            "pair089_suppressed_hand_only_failed": sum(
                b["variants"][label]["suppressed_hand_only_failed"]
                for b in bank_results if b["group_id"] == "author6_pair_089_6944dc24"
            ),
            "pair089_suppressed_face_only_failed": sum(
                b["variants"][label]["suppressed_face_only_failed"]
                for b in bank_results if b["group_id"] == "author6_pair_089_6944dc24"
            ),
            "count_dispute_cleared": sum(len(b["variants"][label]["cleared_duplicate_boxes"]) for b in bank_results),
            "count_dispute_confirmed": sum(len(b["variants"][label]["confirmed_count_errors"]) for b in bank_results),
            "count_dispute_pending_review": sum(len(b["variants"][label]["pending_review"]) for b in bank_results),
            "outside_prior_44_total": len(all_outside_records),
            "outside_prior_all_exposed_count": sum(1 for r in all_outside_records if r["by_variant"][label]["all_exposed"]),
            "outside_prior_all_exposed_pos_global_count": sum(
                1 for r in all_outside_records
                if r["by_variant"][label]["all_exposed"] and r["global_advantage_replay"] > 0
            ),
            "orig_33_exposed_with_any_residual_global_grad": sum(
                1 for r in orig_33_exposed if r["by_variant"][label]["in_box_global_grad_tokens"] > 0
            ),
            "orig_33_exposed_in_box_local_grad_tokens": sum(
                r["by_variant"][label]["in_box_local_grad_tokens"] for r in orig_33_exposed
            ),
            "all_44_outside_prior_own_slot_nonzero_weights": sum(
                1 for r in all_outside_records if r["by_variant"][label]["own_slot_weight"] > 0
            ),
            "all_44_outside_prior_in_box_global_grad_tokens": sum(
                r["by_variant"][label]["in_box_global_grad_tokens"] for r in all_outside_records
            ),
            "all_44_outside_prior_in_box_local_grad_tokens_incl_neighbor_overlap": sum(
                r["by_variant"][label]["in_box_local_grad_tokens"] for r in all_outside_records
            ),
            "mean_reserved_coverage": round(
                float(np.mean([b["variants"][label]["reserved_coverage_mean"] for b in bank_results])), 6
            ),
            "mean_outside_coverage": round(
                float(np.mean([b["variants"][label]["outside_coverage_mean"] for b in bank_results])), 6
            ),
            "total_extra_reserved_tokens": sum(b["variants"][label]["extra_reserved_tokens"] for b in bank_results),
            "all_canvas_reserved_candidates": sum(b["variants"][label]["all_canvas_reserved_candidates"] for b in bank_results),
            "probe_089_D_U03_C03_p2_rh_global_grad_tokens": probe_089_d_c03["by_variant"][label]["in_box_global_grad_tokens"],
            "probe_089_D_U03_C03_p2_rh_local_grad_tokens": probe_089_d_c03["by_variant"][label]["in_box_local_grad_tokens"],
        }

    # Verify key acceptance numbers
    old.require(four_col["legacy"]["outside_prior_all_exposed_count"] == 33, "Baseline exposed count != 33")
    old.require(four_col["legacy"]["outside_prior_all_exposed_pos_global_count"] == 13, "Baseline pos global != 13")
    old.require(four_col["reservation_only"]["orig_33_exposed_with_any_residual_global_grad"] == 0, "Residual grad in reservation_only")
    old.require(four_col["both_repairs"]["orig_33_exposed_with_any_residual_global_grad"] == 0, "Residual grad in both_repairs")
    old.require(four_col["both_repairs"]["all_44_outside_prior_in_box_global_grad_tokens"] == 0, "Residual grad across 44 boxes")

    # Pair 089 controlled check aggregation
    ctrl_089_rows = [b["controlled_089"] for b in bank_results if b["controlled_089"] is not None]
    pair089_controlled = {
        "banks": len(ctrl_089_rows),
        "candidates": len(all_089_records),
        "sdpose_reported_3_people": sum(1 for r in all_089_records if r["raw_person_count"] == 3),
        "gemini_judged_2_people": sum(1 for r in all_089_records if r["judge_person_count_correct"]),
        "sdpose_3_and_box_cov_gt_95pct": sum(
            1 for r in all_089_records if r["raw_person_count"] == 3 and r["max_pair_box_coverage"] > 0.95
        ),
        "legacy_suppressed_hand_only_failed": four_col["legacy"]["pair089_suppressed_hand_only_failed"],
        "legacy_suppressed_face_only_failed": four_col["legacy"]["pair089_suppressed_face_only_failed"],
        "controlled_lift_d_pos_hand_before": sum(r["d_pos_hand_before"] for r in ctrl_089_rows),
        "controlled_lift_d_pos_hand_after": sum(r["d_pos_hand_after_controlled_lift"] for r in ctrl_089_rows),
        "controlled_lift_d_neg_hand_before": sum(r["d_neg_hand_before"] for r in ctrl_089_rows),
        "controlled_lift_d_neg_hand_after": sum(r["d_neg_hand_after_controlled_lift"] for r in ctrl_089_rows),
        "new_rule_cleared_duplicate_boxes": four_col["both_repairs"]["count_dispute_cleared"],
        "new_rule_confirmed_count_errors": four_col["both_repairs"]["count_dispute_confirmed"],
        "new_rule_pending_review": four_col["both_repairs"]["count_dispute_pending_review"],
        "new_rule_d_pos_hand_after": four_col["both_repairs"]["pair089_d_pos_hand_slots"],
        "new_rule_d_neg_hand_after": four_col["both_repairs"]["pair089_d_neg_hand_slots"],
    }
    old.require(pair089_controlled["controlled_lift_d_pos_hand_before"] == 5, "089 baseline pos hands != 5")
    old.require(pair089_controlled["controlled_lift_d_pos_hand_after"] == 38, "089 controlled lift pos hands != 38")
    old.require(pair089_controlled["controlled_lift_d_neg_hand_before"] == 19, "089 baseline neg hands != 19")
    old.require(pair089_controlled["controlled_lift_d_neg_hand_after"] == 19, "089 controlled lift neg hands != 19")

    # Max diffs across all 15 banks
    max_legacy_replay_diff = max(b["legacy_max_adv_diff"] for b in bank_results)
    max_res_only_local_diff = {
        k: max(b["reservation_only_local_diffs"][k] for b in bank_results)
        for k in ("max_adv_diff", "max_weight_diff", "max_mask_diff")
    }

    # Compute CDE 15-bank baseline summary directly from the already-verified in-memory blobs (no redundant SSH calls)
    cde_summary = Counter(banks=len(cde_unique))
    for sha, row in cde_unique.items():
        credit = json.loads(blobs[f"{by_sha[sha]}/credit.json"])
        ids = row["regions"]
        old.require(
            credit["region_ids"] == ids and credit["group_id"] == row["group_id"]
            and len(row["transitions"]) == len(credit["advantage"]) == 8,
            "CDE baseline region binding mismatch",
        )
        for i, name in enumerate(ids):
            if not name.endswith(("_hand", ":interaction")):
                continue
            counts = credit["region_statistics"]["face_hand"][name]
            active = sum(abs(v[i]) > 1e-6 for v in credit["advantage"])
            used = sum(t["weights"][i] > 0 for t in row["transitions"])
            if name.endswith("_hand"):
                cde_summary.update(
                    slots=1, active_slots=int(active > 0), hand_adv=active, hand_used=used,
                    active_without_topology=int(active > 0 and not counts["per_channel"]["topology"]["active"]),
                )
                continue
            reasons = Counter(r["region_eligibility"][name] for r in credit["candidates"])
            cde_summary.update(
                interaction_banks=1, missing_evidence=reasons["no_contact_evidence"],
                judged=counts["valid_counts"][0], interaction_adv=active, interaction_used=used,
                nonzero_interaction_gradient=int(row["gradients"]["norms"].get(name, 0) > 0),
            )
    old.require(
        (cde_summary["slots"], cde_summary["active_slots"], cde_summary["active_without_topology"],
         cde_summary["interaction_banks"], cde_summary["nonzero_interaction_gradient"]) == (56, 40, 12, 4, 1),
        f"Unexpected CDE baseline counts: {dict(cde_summary)}",
    )

    isolated_u01 = _audit_isolated_u01(blobs)
    per_hand_a1_c1 = _audit_per_hand_a1_c1(data)
    section05a_probes = [b["section05a_probe"] for b in bank_results if b.get("section05a_probe") is not None]
    old.require(len(section05a_probes) == 1, "Expected 1 Section 05a 089 D U03 C03 probe")
    section05b_counterexample = _audit_05b_same_skeleton_counterexample()

    return {
        "schema": "spatial_nft_repair_offline_audit_v2",
        "mode": "readonly_historical_offline_verification",
        "note_on_replay": "Recomputed global advantages are centered over each task's 8 candidates with denom=std(correction=0)+1e-4 for offline diagnosis only; they are NOT historical actual optimizer updates.",
        "policy_signatures": _policy_signatures(),
        "baseline_five_arms_cde": dict(cde_summary),
        "legacy_replay_max_abs_diff_vs_credit_json": max_legacy_replay_diff,
        "reservation_only_local_invariance_max_diffs": max_res_only_local_diff,
        "four_column_comparison_15_cde_banks": four_col,
        "task02_pair089_controlled_and_new_rule": pair089_controlled,
        "task03_probe_089_D_U03_C03_0005_p2_right_hand": probe_089_d_c03,
        "isolated_u01_task715": isolated_u01,
        "section05_post_review_verification": {
            "05a_real_089_D_U03_C03_judge_only": section05a_probes[0],
            "05b_same_skeleton_triple_counterexample": section05b_counterexample,
        },
        "task04_per_hand_offline_a1_vs_c1": per_hand_a1_c1,
        "evidence_pair089_candidates": all_089_records,
        "evidence_44_bbox_outside_prior": all_outside_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON file path to save the full audit output")
    parser.add_argument("--summary-only", action="store_true", help="Omit verbose per-candidate evidence lists from stdout")
    args = parser.parse_args()
    result = run_repair_audit()
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    to_print = dict(result)
    if args.summary_only:
        to_print.pop("evidence_pair089_candidates", None)
        to_print.pop("evidence_44_bbox_outside_prior", None)
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(to_print, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
