"""Real 7B Qwen-Image-2.1 verification for Gates 5 & 6 (isolated, zero paid API calls).

Verifies on real Qwen-Image-2.1 weights + locked parent LoRA (semantic_rl_step16):
- Gate 5: single-group Global NFT, Joint+Spatial+Staged+AnomalyGuard NFT with GradientAudit,
  velocity-drift rollback restoration, checkpoint save/load round-trip, and 40-step velocity MSE profile.
- Gate 6: multi-prompt (default 8x8) native-resolution CPU condition caching, peak VRAM,
  end-to-end throughput breakdown, and Phase-1 (640/arm, 3,840 total) compute/cost projection.

All temporary artifacts stay inside --work-dir. Never writes production checkpoints or calls paid APIs.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import json
import math
from pathlib import Path
import shutil
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.canvas_contract import CanvasSpec, native_pad
from src.pose_control.qwen21_semantic_rl.conditioning import Condition, encode_condition, predict_velocity
from src.pose_control.qwen21_semantic_rl.config import load_config, sha256_bytes
from src.pose_control.qwen21_semantic_rl.edit_nft import EditNFT, EditRecipe, _move
from src.pose_control.qwen21_semantic_rl.lora import lora_parameters_digest
from src.pose_control.qwen21_semantic_rl.nft_regions import JointScores, RegionScores
from src.pose_control.qwen21_semantic_rl.runtime import load_pipeline


DEFAULT_COMMON_CFG = Path(
    "/data/shangguanrz/pic-edit-experiments/RL/人脸手部空间强化学习五组消融-20261220"
    "/phase1-run-20261221T0825Z/configs/common.json"
)
DEFAULT_POOL = Path(
    "/data/shangguanrz/pic-edit-experiments/RL/人脸手部空间强化学习五组消融-20261220"
    "/phase1-data-20261221T0350Z/pool.json"
)


def _gpu_mem_gb() -> dict[str, float]:
    return {
        "allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 3),
        "reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 3),
        "max_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "max_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3),
    }


def _cond_cpu_mb(cond: Condition) -> float:
    total = 0
    for name in ("reference_latents", "prompt_embeds", "img_mask", "prompt_mask"):
        t = getattr(cond, name)
        if t is not None:
            total += t.numel() * t.element_size()
    return round(total / (1024 * 1024), 3)


def _boxes_from_target_people(manifest: dict, canvas: CanvasSpec) -> dict[str, list[float]]:
    """Derive deterministic non-empty face/hand token boxes from SDPose target_people in manifest."""
    group = manifest["groups"][0]
    people = group.get("target_people") or []
    h, w = canvas.canvas_hw
    boxes: dict[str, list[float]] = {}
    for idx, person in enumerate(people[:2]):
        pid = f"p{idx + 1}"
        pts = person.get("points") or []
        scores = person.get("scores") or []

        def _box_from_indices(indices, pad_frac):
            xs, ys = [], []
            for k in indices:
                if k < len(pts) and k < len(scores) and float(scores[k]) >= 0.30:
                    x, y = float(pts[k][0]), float(pts[k][1])
                    if math.isfinite(x) and math.isfinite(y) and 0 <= x <= w and 0 <= y <= h:
                        xs.append(x)
                        ys.append(y)
            if not xs:
                return None
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)
            side = max(x2 - x1, y2 - y1, 48.0)
            pad = side * pad_frac
            return [max(0.0, x1 - pad), max(0.0, y1 - pad), min(float(w), x2 + pad), min(float(h), y2 + pad)]

        # Geometry 134 layout: 0..4 head/eyes/ears, 23..90 face; 91..111 left hand; 112..132 right hand.
        face_b = _box_from_indices(list(range(23, 91)) + [0, 1, 2, 3, 4], 0.25)
        lh_b = _box_from_indices(list(range(91, 112)) + [9], 0.35)
        rh_b = _box_from_indices(list(range(112, 133)) + [10], 0.35)
        if face_b:
            boxes[f"{pid}:face"] = face_b
        if lh_b:
            boxes[f"{pid}:left_hand"] = lh_b
        if rh_b:
            boxes[f"{pid}:right_hand"] = rh_b
    return boxes


def _box_to_token_mask(box: list[float], canvas: CanvasSpec) -> torch.Tensor:
    th, tw = canvas.token_hw
    stride = canvas.stride
    x1, y1, x2, y2 = box
    tx1 = max(0, min(tw - 1, int(math.floor(x1 / stride))))
    ty1 = max(0, min(th - 1, int(math.floor(y1 / stride))))
    tx2 = max(tx1 + 1, min(tw, int(math.ceil(x2 / stride))))
    ty2 = max(ty1 + 1, min(th, int(math.ceil(y2 / stride))))
    grid = torch.zeros(th, tw, dtype=torch.float32)
    grid[ty1:ty2, tx1:tx2] = 1.0
    return grid.flatten()


def _load_real_tasks(pipe, base_sha: str, pool_path: Path, count: int) -> list[dict]:
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    items = pool["train"][:count]
    loaded = []
    for item in items:
        mpath = Path(item["manifest"])
        mdir = mpath.parent
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        group = manifest["groups"][0]
        src_path = mdir / group["source"]["path"]
        pose_path = mdir / group["pose"]["path"]
        assert sha256_bytes(src_path.read_bytes()) == group["source"]["sha256"]
        assert sha256_bytes(pose_path.read_bytes()) == group["pose"]["sha256"]
        target_meta = manifest["canvas"]["target"]
        canvas = native_pad(tuple(target_meta["original_hw"]), center=tuple(target_meta["offset_xy"]) != (0, 0))
        assert tuple(canvas.canvas_hw) == tuple(target_meta["canvas_hw"])
        t0 = time.perf_counter()
        cond = encode_condition(
            pipe, group["prompt"], {"source": src_path, "pose": pose_path},
            target_hw=canvas.canvas_hw, base_sha256=base_sha,
        )
        cond_cpu = _move(cond, "cpu")
        encode_sec = time.perf_counter() - t0
        boxes = _boxes_from_target_people(manifest, canvas)
        loaded.append({
            "id": item["id"],
            "condition": cond_cpu,
            "canvas": canvas,
            "boxes": boxes,
            "encode_sec": round(encode_sec, 3),
            "cpu_mb": _cond_cpu_mb(cond_cpu),
            "original_hw": list(canvas.original_hw),
            "canvas_hw": list(canvas.canvas_hw),
            "tokens": int(canvas.token_count),
        })
    return loaded


def _make_offline_joint_scorer(task_by_sha: dict[str, dict], *, severe_first: bool = True):
    """Deterministic zero-API offline scorer using real SDPose face/hand masks and latent energy proxy."""
    def _score(cond: Condition, canvas: CanvasSpec, rows):
        meta = task_by_sha[cond.condition_sha256]
        seeds = tuple(r.seed for r in rows)
        boxes = meta["boxes"]
        region_ids = tuple(sorted(boxes.keys()))
        if not region_ids:
            region_ids = ("p1:face", "p1:right_hand")
            t = canvas.token_count
            base_masks = torch.zeros(2, t, dtype=torch.float32)
            base_masks[0, : t // 8] = 1.0
            base_masks[1, t // 8 : t // 4] = 1.0
        else:
            base_masks = torch.stack([_box_to_token_mask(boxes[rid], canvas) for rid in region_ids], dim=0)

        # Deterministic latent-derived scores so every candidate gets finite, distinct scores with zero API calls.
        raw_global = {}
        reg_adv = torch.zeros(len(rows), len(region_ids), dtype=torch.float32)
        for i, row in enumerate(rows):
            lat = row.final_latent.float()
            # Global score from latent norm spread
            raw_global[row.seed] = float(0.8 - 0.1 * i + 0.01 * math.tanh(float(lat.mean().item())))
            for j, rid in enumerate(region_ids):
                sign = 1.0 if (i + j) % 2 == 0 else -1.0
                mag = 0.35 + 0.15 * ((i + 1) / len(rows))
                reg_adv[i, j] = sign * mag
        if severe_first:
            # Make candidate 0 positive in both global and first region to verify anomaly_guard truncation.
            raw_global[seeds[0]] = 0.99
            reg_adv[0, 0] = 0.85
            severe = {seeds[0]: ("offline_calibration_severe_test",)}
        else:
            severe = None
        masks = base_masks.unsqueeze(0).expand(len(rows), -1, -1).clone()
        regions = RegionScores(seeds=seeds, region_ids=region_ids, masks=masks, advantages=reg_adv,
                               severe_candidates=severe)
        return JointScores(global_scores=raw_global, regions=regions, severe_candidates=severe)
    return _score


def _make_offline_global_scorer():
    def _score(cond: Condition, canvas: CanvasSpec, rows):
        return {
            r.seed: float(0.9 - 0.12 * i + 0.01 * math.tanh(float(r.final_latent.float().mean().item())))
            for i, r in enumerate(rows)
        }
    return _score


@torch.no_grad()
def _profile_40_positions_velocity_mse(pipe, before_weights, cond_cpu: Condition, canvas: CanvasSpec, clean_latent: torch.Tensor) -> dict:
    """Measure post-step velocity MSE across all 40 scheduler positions on real 7B."""
    from src.pose_control.qwen21_semantic_rl.sampler import prepare_schedule
    from src.pose_control.qwen21_semantic_rl.spatial_nft import weighted_mean

    device = next(pipe.transformer.parameters()).device
    cond = _move(cond_cpu, device)
    valid = canvas.token_valid_coverage().reshape(1, -1).to(device)
    th, tw = cond.target_token_hw
    scheduler, _ = prepare_schedule(pipe, th * tw, 40, device, None)
    clean = clean_latent.to(device, torch.float32)
    params = [p for p in pipe.transformer.parameters() if p.requires_grad]
    after_weights = [p.detach().cpu().clone() for p in params]

    by_pos = {}
    for idx in range(40):
        ts = float(scheduler.timesteps[idx].item())
        t = ts / 1000.0
        gen = torch.Generator(device="cpu").manual_seed(20261226 + idx)
        eps = torch.randn(clean.shape, generator=gen, dtype=torch.float32).to(device)
        xt = ((1.0 - t) * clean + t * eps).to(cond.reference_latents.dtype)

        for p, w in zip(params, before_weights, strict=True):
            p.copy_(w.to(device))
        v_before = predict_velocity(pipe.transformer, cond, xt, ts).float()
        for p, w in zip(params, after_weights, strict=True):
            p.copy_(w.to(device))
        v_after = predict_velocity(pipe.transformer, cond, xt, ts).float()
        err = (v_after - v_before).square().mean(-1)
        by_pos[str(idx)] = float(weighted_mean(err, valid).item())
    return by_pos


def run_verification(args) -> dict:
    work_dir = Path(args.work_dir)
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.common_cfg)
    t_load0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    pipe, base_sha, initial_policy, load_report = load_pipeline(cfg, "cuda", train_lora=True)
    if cfg.rl.gradient_checkpointing:
        pipe.transformer.enable_gradient_checkpointing()
    load_sec = round(time.perf_counter() - t_load0, 3)
    parent_digest = lora_parameters_digest(pipe.transformer)
    load_mem = _gpu_mem_gb()
    print(f"[INFO] Loaded 7B Qwen-Image-2.1 in {load_sec}s, parent_lora={parent_digest[:16]}..., mem={load_mem}", flush=True)

    # Encode tasks up front (CPU-cached like Flow-Factory condition caching).
    n_encode = max(1, args.gate6_prompts)
    t_enc0 = time.perf_counter()
    tasks = _load_real_tasks(pipe, base_sha, args.pool, n_encode)
    encode_total_sec = round(time.perf_counter() - t_enc0, 3)
    task_by_sha = {t["condition"].condition_sha256: t for t in tasks}

    # Offload text_encoder and vae to CPU once conditions are cached to measure clean DiT-only training VRAM!
    offload_report = {}
    if args.offload_encoders:
        for attr in ("text_encoder", "vae"):
            mod = getattr(pipe, attr, None)
            if mod is not None:
                mod.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        offload_report = {"enabled": True, "mem_after_offload": _gpu_mem_gb()}
    else:
        offload_report = {"enabled": False}
    print(f"[INFO] Encoded {len(tasks)} real native-res conditions in {encode_total_sec}s, offload={offload_report}", flush=True)

    params = [p for p in pipe.transformer.parameters() if p.requires_grad]
    parent_weights = [p.detach().cpu().clone() for p in params]

    def _reset_to_parent():
        with torch.no_grad():
            for p, w in zip(params, parent_weights, strict=True):
                p.copy_(w.to(p.device))
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # ---------------- GATE 5: Full 7B Single-Group Real Verification ----------------
    t0_meta = tasks[0]
    t0_pair = [(t0_meta["condition"], t0_meta["canvas"])]

    # 5a: Global DiffusionNFT (1 prompt x gate5_candidates x 4 stratified times)
    _reset_to_parent()
    g_recipe = EditRecipe.pilot("global", prompts=1, candidates=args.gate5_candidates, times=4)
    g_trainer = EditNFT(pipe, g_recipe, base_sha256=base_sha, reward_protocol="gate5-global-offline",
                        velocity_limits=[1.0] * 40)
    tg0 = time.perf_counter()
    g_receipt = g_trainer.step(t0_pair, _make_offline_global_scorer(), seed=20261226)
    g_sec = round(time.perf_counter() - tg0, 3)
    g_mem = _gpu_mem_gb()
    g_after_digest = lora_parameters_digest(pipe.transformer)
    assert g_receipt["accepted"] and g_after_digest != parent_digest
    print(f"[PASS] Gate 5a Global NFT 7B: {g_sec}s, delta_l2={g_receipt['delta_l2']:.6f}, mem={g_mem}", flush=True)

    # 5b: Joint + Spatial + Staged + AnomalyGuard + GradientAudit + Rollback + Checkpoint Resume
    _reset_to_parent()
    j_recipe = EditRecipe.pilot(
        "joint", prompts=1, candidates=args.gate5_candidates, times=4,
        stage_weighting="phase_credit", anomaly_guard=True,
    )
    j_trainer = EditNFT(pipe, j_recipe, base_sha256=base_sha, reward_protocol="gate5-joint-offline",
                        velocity_limits=[1.0] * 40)
    scorer = _make_offline_joint_scorer(task_by_sha, severe_first=True)
    tj0 = time.perf_counter()
    j_receipt = j_trainer.step(t0_pair, scorer, seed=20261226, audit_gradients=True)
    j_sec = round(time.perf_counter() - tj0, 3)
    j_mem = _gpu_mem_gb()
    j_step1_digest = lora_parameters_digest(pipe.transformer)
    assert j_receipt["accepted"] and j_step1_digest != parent_digest
    assert j_receipt["anomaly_guard"]["truncated_candidates"] == 1
    assert j_receipt["gradients"] is not None
    print(f"[PASS] Gate 5b Joint+Staged+Guard+GradAudit 7B: {j_sec}s, delta_l2={j_receipt['delta_l2']:.6f}, mem={j_mem}", flush=True)

    # 5c: 40-position Velocity MSE profile after real 7B step
    from src.pose_control.qwen21_semantic_rl.sampler import sample_candidate
    probe_row = sample_candidate(pipe, _move(t0_meta["condition"], "cuda"), seed=99999, steps=40,
                                 policy_version=j_receipt["policy_version"], sde_steps=())
    mse_40 = _profile_40_positions_velocity_mse(pipe, parent_weights, t0_meta["condition"], t0_meta["canvas"], probe_row.final_latent)
    mse_vals = list(mse_40.values())
    print(f"[PASS] Gate 5c 40-pos Velocity MSE profile: min={min(mse_vals):.2e}, median={sorted(mse_vals)[20]:.2e}, max={max(mse_vals):.2e}", flush=True)

    # 5d: Checkpoint Save & Resume bit-exactness on real 7B
    ckpt_dir = work_dir / "gate5_ckpt_step1"
    ckpt_marker = j_trainer.save_checkpoint(ckpt_dir, cfg=cfg, policy_version=j_receipt["policy_version"])
    # Perturb weights, then restore via fresh EditNFT + load_checkpoint
    with torch.no_grad():
        for p in params:
            p.add_(0.01)
    assert lora_parameters_digest(pipe.transformer) != j_step1_digest
    j_resumed = EditNFT(pipe, j_recipe, base_sha256=base_sha, reward_protocol="gate5-joint-offline",
                        velocity_limits=[1.0] * 40)
    loaded_marker = j_resumed.load_checkpoint(ckpt_dir, cfg=cfg)
    restored_digest = lora_parameters_digest(pipe.transformer)
    assert restored_digest == j_step1_digest
    assert j_resumed.state.updates == 1
    assert j_resumed.signature == j_trainer.signature
    assert j_resumed.initial_lora == parent_digest
    print(f"[PASS] Gate 5d 7B Checkpoint Save/Resume bit-exact: digest={restored_digest[:16]}...", flush=True)

    # 5e: Velocity Drift Rollback on real 7B (impossibly tight limit 1e-12 -> reject & restore)
    _reset_to_parent()
    rb_recipe = EditRecipe.pilot("global", prompts=1, candidates=2, times=2)
    rb_trainer = EditNFT(pipe, rb_recipe, base_sha256=base_sha, reward_protocol="gate5-rollback",
                         velocity_limits=[1e-12] * 40)
    rb_receipt = rb_trainer.step(t0_pair, _make_offline_global_scorer(), seed=777)
    assert rb_receipt["accepted"] is False
    assert rb_trainer.state.updates == 0
    assert lora_parameters_digest(pipe.transformer) == parent_digest
    assert not rb_trainer.optimizer.state
    print("[PASS] Gate 5e 7B Velocity Drift Rollback verified (weights + Adam + Old intact)", flush=True)

    # ---------------- GATE 6: Multi-Prompt Memory, Throughput & Cost Audit ----------------
    _reset_to_parent()
    g6_tasks = [(t["condition"], t["canvas"]) for t in tasks[:args.gate6_prompts]]
    g6_recipe = EditRecipe.pilot(
        "joint",
        prompts=args.gate6_prompts,
        candidates=args.gate6_candidates,
        times=4,
        stage_weighting="phase_credit",
        anomaly_guard=True,
    )
    g6_trainer = EditNFT(pipe, g6_recipe, base_sha256=base_sha, reward_protocol="gate6-multiprompt-offline",
                         velocity_limits=[1.0] * 40)
    orig_collect = g6_trainer._collect
    orig_backward = g6_trainer._backward
    orig_audit = g6_trainer._audit
    phase_sec = {"collect_ode": 0.0, "backward": 0.0, "audit": 0.0}

    def _timed_collect(*a, **kw):
        ts = time.perf_counter()
        out = orig_collect(*a, **kw)
        phase_sec["collect_ode"] += time.perf_counter() - ts
        return out

    def _timed_backward(*a, **kw):
        ts = time.perf_counter()
        out = orig_backward(*a, **kw)
        phase_sec["backward"] += time.perf_counter() - ts
        return out

    def _timed_audit(*a, **kw):
        ts = time.perf_counter()
        out = orig_audit(*a, **kw)
        phase_sec["audit"] += time.perf_counter() - ts
        return out

    g6_trainer._collect = _timed_collect
    g6_trainer._backward = _timed_backward
    g6_trainer._audit = _timed_audit
    t6_0 = time.perf_counter()
    g6_receipt = g6_trainer.step(g6_tasks, _make_offline_joint_scorer(task_by_sha, severe_first=True), seed=20261227)
    g6_sec = round(time.perf_counter() - t6_0, 3)
    g6_mem = _gpu_mem_gb()
    assert g6_receipt["accepted"] and g6_receipt["score_groups"] == args.gate6_prompts
    total_cands = args.gate6_prompts * args.gate6_candidates
    sec_per_cand_end2end = g6_sec / total_cands
    phase_breakdown = {k: round(v, 3) for k, v in phase_sec.items()}
    phase_breakdown["collect_sec_per_cand"] = round(phase_sec["collect_ode"] / total_cands, 3)
    phase_breakdown["backward_sec_per_cand"] = round(phase_sec["backward"] / total_cands, 3)
    phase_breakdown["backward_sec_per_call"] = round(phase_sec["backward"] / g6_receipt["backward_calls"], 3)
    phase_breakdown["audit_sec_per_cand"] = round(phase_sec["audit"] / total_cands, 3)
    # Phase-1 projections: 8 prompts x 8 candidates x 10 updates = 640 cands/arm, 6 arms = 3,840 cands
    proj_step_8x8_min = (sec_per_cand_end2end * 64.0) / 60.0
    proj_arm_640_hr = (sec_per_cand_end2end * 640.0) / 3600.0
    proj_6arms_3840_hr = proj_arm_640_hr * 6.0
    print(
        f"[PASS] Gate 6 Multi-Prompt ({args.gate6_prompts}x{args.gate6_candidates}x4): "
        f"{g6_sec}s ({sec_per_cand_end2end:.2f}s/cand, phases={phase_breakdown}), peak_vram={g6_mem['max_allocated_gb']}GB, "
        f"proj_8x8_step={proj_step_8x8_min:.2f}min, proj_arm_640={proj_arm_640_hr:.2f}h",
        flush=True,
    )

    summary = {
        "schema": "nft_7b_gates56_verification_v1",
        "device": torch.cuda.get_device_name(0),
        "base_manifest_sha256": base_sha,
        "parent_lora_digest": parent_digest,
        "load_sec": load_sec,
        "load_mem_gb": load_mem,
        "offload_encoders": offload_report,
        "encoded_conditions": [
            {k: v for k, v in t.items() if k not in ("condition", "canvas", "boxes")} | {"regions": sorted(t["boxes"].keys())}
            for t in tasks
        ],
        "total_condition_cpu_mb": round(sum(t["cpu_mb"] for t in tasks), 3),
        "encode_total_sec": encode_total_sec,
        "gate5": {
            "global_nft": {
                "candidates": args.gate5_candidates,
                "times": 4,
                "wall_sec": g_sec,
                "mem_gb": g_mem,
                "accepted": g_receipt["accepted"],
                "loss": g_receipt["loss"],
                "gradient_norm": g_receipt["gradient_norm"],
                "delta_l2": g_receipt["delta_l2"],
                "max_velocity_mse": max(c["velocity_mse"] for c in g_receipt["checks"]),
            },
            "joint_staged_guarded_nft": {
                "candidates": args.gate5_candidates,
                "times": 4,
                "wall_sec": j_sec,
                "mem_gb": j_mem,
                "accepted": j_receipt["accepted"],
                "loss": j_receipt["loss"],
                "gradient_norm": j_receipt["gradient_norm"],
                "delta_l2": j_receipt["delta_l2"],
                "anomaly_guard": j_receipt["anomaly_guard"],
                "regional_diagnostics": j_receipt["regional"][0],
                "gradients": j_receipt["gradients"],
                "max_velocity_mse": max(c["velocity_mse"] for c in j_receipt["checks"]),
            },
            "velocity_mse_40pos": {
                "min": min(mse_vals),
                "median": sorted(mse_vals)[20],
                "p95": sorted(mse_vals)[38],
                "max": max(mse_vals),
                "by_position": mse_40,
            },
            "checkpoint_roundtrip": {
                "verified_bit_exact": True,
                "optimizer_kind": ckpt_marker["optimizer_kind"],
                "step": loaded_marker["step"],
                "lora_digest": restored_digest,
                "parent_digest": j_resumed.initial_lora,
            },
            "rollback_guard": {
                "rejected_as_expected": not rb_receipt["accepted"],
                "weights_restored_exact": True,
                "optimizer_restored_empty": True,
                "max_velocity_mse": max(c["velocity_mse"] for c in rb_receipt["checks"]),
            },
        },
        "gate6": {
            "prompts": args.gate6_prompts,
            "candidates": args.gate6_candidates,
            "times": 4,
            "total_candidates": total_cands,
            "backward_calls": g6_receipt["backward_calls"],
            "wall_sec": g6_sec,
            "sec_per_candidate_end2end": round(sec_per_cand_end2end, 3),
            "phase_breakdown": phase_breakdown,
            "mem_gb": g6_mem,
            "accepted": g6_receipt["accepted"],
            "delta_l2": g6_receipt["delta_l2"],
            "gradient_norm": g6_receipt["gradient_norm"],
            "reward_stats": g6_receipt["reward_stats"],
            "phase1_projections": {
                "step_8x8x4_minutes": round(proj_step_8x8_min, 2),
                "arm_640_candidates_hours": round(proj_arm_640_hr, 2),
                "six_arms_3840_candidates_hours": round(proj_6arms_3840_hr, 2),
            },
        },
    }
    out_path = work_dir / "gates56_report.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--common-cfg", type=Path, default=DEFAULT_COMMON_CFG)
    parser.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--gate5-candidates", type=int, default=4)
    parser.add_argument("--gate6-prompts", type=int, default=8)
    parser.add_argument("--gate6-candidates", type=int, default=4)
    parser.add_argument("--offload-encoders", action="store_true", default=True)
    result = run_verification(parser.parse_args())
    print(json.dumps({
        "gate5_global_sec": result["gate5"]["global_nft"]["wall_sec"],
        "gate5_joint_sec": result["gate5"]["joint_staged_guarded_nft"]["wall_sec"],
        "gate5_peak_gb": result["gate5"]["joint_staged_guarded_nft"]["mem_gb"]["max_allocated_gb"],
        "gate6_wall_sec": result["gate6"]["wall_sec"],
        "gate6_peak_gb": result["gate6"]["mem_gb"]["max_allocated_gb"],
        "gate6_projections": result["gate6"]["phase1_projections"],
    }, indent=2))
