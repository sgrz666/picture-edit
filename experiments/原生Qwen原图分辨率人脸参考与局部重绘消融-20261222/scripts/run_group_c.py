#!/usr/bin/env python3
"""Group C: Historical Face-ID Adapter V2 (sft4000) Native-Resolution Diagnostic (C0..C6).

Strictly diagnostic only (zero retraining):
- Locks exact V2 sft4000 checkpoint (update_04000.pt, SHA256 32b9abca..., step=4000) with readback verification.
- Maps SMPL-X/v4 face support mask from 512 canvas -> original target pixels -> native_pad(pad_multiple=32) token grid,
  auditing exact ROI token count, coordinate normalization, and IoU with target face box.
- Runs full 16-pair offline residual diagnostic at native resolution (per-layer RMS, cross-ID cosine cos(correct, donor),
  cos(correct, zero), relative residual difference).
- Runs 40-step native-res ODE inference for C0..C6 reusing locked upstream D caches, recording per-layer delta RMS,
  attn RMS, write call count, swap-ID causal shift, inside/outside face pixel diffs, and official SDPose scores.

Usage:
  CUDA_VISIBLE_DEVICES=2 /home/shangguanrz/nihaochen/envs/qwen21/bin/python run_group_c.py \
      --offline-audit --arms C0 C1 C2 C3 C4 C5 C6 --pairs pilot8 --seed 42
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import partial
import gc
import json
import math
import os
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_config import (  # noqa: E402
    DATA_10K_DIR,
    EXPECTED_V2_SHA,
    GROUP_A_BY_CODE,
    GROUP_C_BY_CODE,
    QWEN_MODEL_DIR,
    REPO_ROOT,
    SDPOSE_PYTHON,
    SERVER_EXP_ROOT,
    UPSTREAM_HR_ROOT,
    V2_CKPT_PATH,
    V2_TRAIN_V1_DIR,
    load_val16_specs,
    sha256_bytes,
    sha256_file,
    write_json,
)
from run_group_a import (  # noqa: E402
    eval_face_extended,
    load_face_evaluators,
    nonface_pixel_diff,
    prepare_reference_crops_and_embeddings,
)

HR_SCRIPTS = UPSTREAM_HR_ROOT / "scripts"
if not HR_SCRIPTS.is_dir():
    HR_SCRIPTS = REPO_ROOT / "experiments/原生Qwen高分辨率姿态编辑与人脸身份保持-20261221/scripts"

sys.path.insert(0, str(V2_TRAIN_V1_DIR))
from src.data.canvas_contract import CanvasSpec, native_pad  # noqa: E402
from src.pose_control.contact_hand_adapter.integration import _target_positions  # noqa: E402
from src.pose_control.faceid_v2.adapter import Config, StaticFaceID, Writes  # noqa: E402
from src.pose_control.native_faceid.contracts import FaceIDConfig  # noqa: E402
from src.pose_control.native_faceid.routing import (  # noqa: E402
    _resolve_person_ownership_conflict,
    _support_constrained_inner_feather,
    build_faceid_routing_from_native,
)
from src.pose_control.qwen21_full.native_full_assets import read_record  # noqa: E402
from src.pose_control.qwen21_full.native_local_condition import LOCAL_SCHEMA  # noqa: E402
from src.pose_control.qwen21_full.native_v5.conditioning import reference_inputs  # noqa: E402
from src.pose_control.qwen21_full.native_v5.losses import decode_qwen64  # noqa: E402

ALL_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31)


def load_v2_adapter(device: str) -> StaticFaceID:
    actual_sha = sha256_file(V2_CKPT_PATH)
    assert actual_sha == EXPECTED_V2_SHA, f"V2 checkpoint SHA mismatch: {actual_sha}"
    state = torch.load(V2_CKPT_PATH, map_location="cpu", weights_only=True)
    assert state.get("step") == 4000, f"Unexpected V2 step: {state.get('step')}"
    adapter = StaticFaceID(Config())
    adapter.load_state_dict(state["model"], strict=True)
    assert all(torch.equal(t, state["model"][k]) for k, t in adapter.state_dict().items()), "V2 state readback failed"
    return adapter.eval().requires_grad_(False).to(device)


def build_native_roi_and_audit(val_row: dict, sp: dict) -> tuple[torch.Tensor, dict]:
    """Map v4 local face support from 512 canvas onto native_pad(pad_multiple=32) token grid with full audit."""
    v4 = json.loads(Path(val_row["v4_manifest"]["path"]).read_text(encoding="utf8"))
    cond512 = json.loads(Path(val_row["qwen_condition"]["path"]).read_text(encoding="utf8"))
    can512 = CanvasSpec.from_record(cond512["images"][1]["canvas"])
    local = read_record(v4["local"], schema=LOCAL_SCHEMA).validate()
    cfg = FaceIDConfig()

    # Exact 512 routing (reference comparison)
    hw512 = tuple(can512.token_hw)
    cov512 = can512.token_valid_coverage().reshape(1, -1)
    roi512 = build_faceid_routing_from_native(local, token_hw=hw512, valid_mask=cov512, config=cfg).person_weights[:, 0]
    n_tok_512 = int((roi512 > 0).sum().item())

    # Extract pixel-space legal face support on 512 canvas (exact routing.py L113-148)
    face_region = local.region_masks[:, :1].float().clamp(0.0, 1.0)
    vis_raw = local.visibility[:, :1].float().clamp(0.0, 1.0)
    vis_flag = vis_raw[:, :, None, None] if vis_raw.ndim == 2 else vis_raw
    roi_ok = (local.person_valid[:, :1] & local.face_roi_valid[:, :1]).float()[:, :, None, None]
    local_z_valid = local.local_z_valid[:, :1]
    scene_z_valid = local.scene_z_valid if local.scene_z_valid.ndim == 4 else local.scene_z_valid[:, None]
    scene_z = local.scene_z if local.scene_z.ndim == 4 else local.scene_z[:, None]
    tol = local.body_height[:, :1, None, None] * 1e-4
    behind = local_z_valid & scene_z_valid & (local.local_z[:, :1] > scene_z + tol)
    vis_px = (face_region * vis_flag * (~behind).float() * roi_ok).clamp(0.0, 1.0)
    own_raw = local.person_owner[:, :1].float().clamp(0.0, 1.0) * roi_ok
    has_owner = (own_raw.flatten(2).sum(-1) > 0)[:, :, None, None]
    own_base = torch.where(has_owner, own_raw * (face_region > 0).float(), face_region * roi_ok)
    resolved_own, _ = _resolve_person_ownership_conflict(own_base, cfg.ambiguity_threshold)
    legal_512 = ((face_region > 0) & (vis_px > 0) & (resolved_own > 0)).float()
    joint_512 = (torch.minimum(vis_px, resolved_own) * legal_512).clamp(0.0, 1.0)  # [1, 1, H512, W512]

    # Unpad 512 valid content -> resize to original target HW -> pad onto native_pad(32) canvas
    x0, y0, x1, y1 = can512.valid_rect
    valid_512 = joint_512[:, :, y0:y1, x0:x1]
    tgt_h, tgt_w = sp["target_rgb"]["hw"]
    native_can = native_pad((tgt_h, tgt_w), pad_multiple=32, center=False)
    ch, cw = native_can.canvas_hw
    th, tw = native_can.token_hw

    orig_px = F.interpolate(valid_512, size=(tgt_h, tgt_w), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
    canvas_px = torch.zeros((1, 1, ch, cw), dtype=torch.float32)
    nx0, ny0, nx1, ny1 = native_can.valid_rect
    canvas_px[:, :, ny0:ny1, nx0:nx1] = orig_px

    # Pool once to native (th, tw) token grid & apply exact inner feathering
    pooled = F.avg_pool2d(canvas_px, kernel_size=16, stride=16).reshape(1, 1, th * tw)
    # Apply valid canvas coverage mask
    cov_nat = native_can.token_valid_coverage().reshape(1, 1, th * tw)
    pooled = (pooled * (cov_nat > 0).float()).clamp(0.0, 1.0)
    # Remove negligible sub-0.01 edge dust before support-constrained inner feather
    pooled = torch.where(pooled >= 0.05, pooled, torch.zeros_like(pooled))
    roi_nat = _support_constrained_inner_feather(pooled, (th, tw), kernel=cfg.mask_feather_kernel)[:, 0]  # [1, th*tw]
    if roi_nat.sum() <= 0:
        # Fallback from target_bbox_xyxy strictly if 512 local mask was empty
        bx1, by1, bx2, by2 = sp["target_bbox_xyxy"]
        canvas_fb = torch.zeros((1, 1, ch, cw), dtype=torch.float32)
        canvas_fb[:, :, max(0, int(by1)):min(tgt_h, int(by2)), max(0, int(bx1)):min(tgt_w, int(bx2))] = 1.0
        pooled_fb = F.avg_pool2d(canvas_fb, kernel_size=16, stride=16).reshape(1, 1, th * tw)
        roi_nat = _support_constrained_inner_feather(pooled_fb, (th, tw), kernel=cfg.mask_feather_kernel)[:, 0]

    # Audit alignment against target face bbox in native pixel space
    idx = torch.where(roi_nat[0] > 0)[0]
    xs = (idx % tw).float() * 16.0 + 8.0
    ys = (idx // tw).float() * 16.0 + 8.0
    roi_box = [float(xs.min() - 8.0), float(ys.min() - 8.0), float(xs.max() + 8.0), float(ys.max() + 8.0)]
    tb = [float(v) for v in sp["target_bbox_xyxy"]]
    inter_x = max(0.0, min(roi_box[2], tb[2]) - max(roi_box[0], tb[0]))
    inter_y = max(0.0, min(roi_box[3], tb[3]) - max(roi_box[1], tb[1]))
    inter = inter_x * inter_y
    a1 = max(1e-6, (roi_box[2] - roi_box[0]) * (roi_box[3] - roi_box[1]))
    a2 = max(1e-6, (tb[2] - tb[0]) * (tb[3] - tb[1]))
    iou = inter / (a1 + a2 - inter)

    audit = {
        "hw_512": list(hw512),
        "hw_native": [th, tw],
        "n_roi_tokens_512": n_tok_512,
        "n_roi_tokens_native": int(idx.numel()),
        "token_area_ratio_native_over_512": round(float(idx.numel()) / max(1, n_tok_512), 2),
        "roi_weight_sum_native": round(float(roi_nat.sum().item()), 3),
        "roi_bbox_native_px": [round(v, 1) for v in roi_box],
        "target_bbox_native_px": [round(v, 1) for v in tb],
        "roi_vs_target_bbox_iou": round(float(iou), 4),
    }
    return roi_nat, audit


class InstrumentedWriter:
    def __init__(self, model, layers=ALL_LAYERS):
        self.layers = tuple(layers)
        self.active = ContextVar("c_writes", default=None)
        self.handles = []
        self.telemetry = None
        for i, layer in enumerate(self.layers):
            self.handles.append(
                model.transformer_blocks[layer].attn.register_forward_hook(partial(self._inject, i, layer))
            )

    def reset_telemetry(self):
        self.telemetry = {
            "write_calls": 0,
            "active_layers": set(),
            "per_layer_delta_rms": {l: [] for l in self.layers},
            "per_layer_attn_rms": {l: [] for l in self.layers},
            "per_layer_ratio": {l: [] for l in self.layers},
        }

    def finalize_telemetry(self):
        t = self.telemetry
        per_layer = {}
        for l in self.layers:
            d_vals = t["per_layer_delta_rms"][l]
            a_vals = t["per_layer_attn_rms"][l]
            r_vals = t["per_layer_ratio"][l]
            per_layer[str(l)] = {
                "calls": len(d_vals),
                "delta_rms_mean": round(float(mean(d_vals)), 5) if d_vals else 0.0,
                "attn_rms_mean": round(float(mean(a_vals)), 5) if a_vals else 0.0,
                "delta_to_attn_ratio_mean": round(float(mean(r_vals)), 5) if r_vals else 0.0,
            }
        return {
            "actual_write_calls": int(t["write_calls"]),
            "actual_active_layers": sorted(t["active_layers"]),
            "per_layer": per_layer,
        }

    def _inject(self, i, layer, module, args, output):
        ctx = self.active.get()
        if ctx is None:
            return output
        writes, active_set = ctx
        attn_slice = output[:, writes.indices, :].float()
        attn_rms = float(attn_slice.pow(2).mean().sqrt().item())
        self.telemetry["per_layer_attn_rms"][layer].append(attn_rms)
        if layer not in active_set:
            return output
        delta = writes.deltas[i]
        delta_rms = float(delta.float().pow(2).mean().sqrt().item())
        self.telemetry["write_calls"] += 1
        self.telemetry["active_layers"].add(layer)
        self.telemetry["per_layer_delta_rms"][layer].append(delta_rms)
        self.telemetry["per_layer_ratio"][layer].append(delta_rms / max(attn_rms, 1e-8))
        return output.index_add(1, writes.indices, delta.to(output.dtype))

    @contextmanager
    def bind(self, writes, target_positions, strength: float, active_layers):
        if writes is None or strength <= 0.0 or not active_layers:
            tok = self.active.set(None)
        else:
            scaled = Writes(target_positions[writes.indices], tuple(d * strength for d in writes.deltas))
            tok = self.active.set((scaled, set(active_layers)))
        try:
            yield
        finally:
            self.active.reset(tok)


@torch.no_grad()
def run_offline_native_residual_audit(exp_root: Path, all_specs: list[dict], val_rows: dict, adapter: StaticFaceID, device: str):
    """Measure exact per-layer V2 residual RMS & cos(correct, donor) / cos(correct, zero) on ALL val_16 at native res."""
    fids = {}
    for sp in all_specs:
        pid = sp["pair_id"]
        fc = torch.load(val_rows[pid]["faceid_cache"]["path"], map_location="cpu", weights_only=True)
        fids[pid] = (
            fc["global_id"].reshape(1, 512).to(device),
            fc["local_features"].reshape(1, 49, 512).to(device),
        )

    per_pair = {}
    layer_cos_cd = {l: [] for l in ALL_LAYERS}
    layer_cos_cz = {l: [] for l in ALL_LAYERS}
    layer_rel_cd = {l: [] for l in ALL_LAYERS}
    layer_rms_c = {l: [] for l in ALL_LAYERS}

    for sp in all_specs:
        pid = sp["pair_id"]
        did = sp["donor_id"]
        roi_nat, roi_audit = build_native_roi_and_audit(val_rows[pid], sp)
        hw_nat = tuple(roi_audit["hw_native"])
        roi_dev = roi_nat.to(device)

        g_c, l_c = fids[pid]
        g_d, l_d = fids[did]
        g_z, l_z = torch.zeros_like(g_c), torch.zeros_like(l_c)

        w_c = adapter(g_c, l_c, roi_dev, hw_nat)
        w_d = adapter(g_d, l_d, roi_dev, hw_nat)
        w_z = adapter(g_z, l_z, roi_dev, hw_nat)

        layers_out = {}
        for i, layer in enumerate(ALL_LAYERS):
            dc = w_c.deltas[i].float().reshape(-1)
            dd = w_d.deltas[i].float().reshape(-1)
            dz = w_z.deltas[i].float().reshape(-1)
            rms_c = float(dc.pow(2).mean().sqrt().item())
            rms_d = float(dd.pow(2).mean().sqrt().item())
            rms_z = float(dz.pow(2).mean().sqrt().item())
            cos_cd = float(F.cosine_similarity(dc[None], dd[None]).item())
            cos_cz = float(F.cosine_similarity(dc[None], dz[None]).item())
            rel_cd = float((dc - dd).norm().item() / max(dc.norm().item(), 1e-8))
            layers_out[str(layer)] = {
                "rms_correct": round(rms_c, 5),
                "rms_donor": round(rms_d, 5),
                "rms_zero": round(rms_z, 5),
                "cos_correct_vs_donor": round(cos_cd, 6),
                "cos_correct_vs_zero": round(cos_cz, 6),
                "rel_l2_correct_vs_donor": round(rel_cd, 6),
            }
            layer_cos_cd[layer].append(cos_cd)
            layer_cos_cz[layer].append(cos_cz)
            layer_rel_cd[layer].append(rel_cd)
            layer_rms_c[layer].append(rms_c)

        per_pair[pid] = {
            "pair_id": pid,
            "donor_id": did,
            "roi_audit": roi_audit,
            "layers": layers_out,
        }

    layer_summary = {}
    for l in ALL_LAYERS:
        layer_summary[str(l)] = {
            "rms_correct_mean": round(float(mean(layer_rms_c[l])), 5),
            "cos_correct_vs_donor_mean": round(float(mean(layer_cos_cd[l])), 6),
            "cos_correct_vs_zero_mean": round(float(mean(layer_cos_cz[l])), 6),
            "rel_l2_correct_vs_donor_mean": round(float(mean(layer_rel_cd[l])), 6),
        }

    doc = {
        "v2_checkpoint": str(V2_CKPT_PATH),
        "v2_checkpoint_sha256": EXPECTED_V2_SHA,
        "v2_step": 4000,
        "n_pairs": len(all_specs),
        "layer_summary": layer_summary,
        "per_pair": per_pair,
    }
    write_json(exp_root / "output/metrics/v2_native_residual_audit.json", doc)
    print("=== V2 Native-Res Offline Residual Audit (val_16 mean) ===", flush=True)
    for l in ALL_LAYERS:
        s = layer_summary[str(l)]
        print(
            f"  L{l:2d}: rms={s['rms_correct_mean']:.4f} | cos(corr,donor)={s['cos_correct_vs_donor_mean']:.6f} "
            f"| cos(corr,zero)={s['cos_correct_vs_zero_mean']:.6f} | relL2={s['rel_l2_correct_vs_donor_mean']:.5f}",
            flush=True,
        )
    return doc


@torch.no_grad()
def run_group_c(exp_root: Path, specs: list[dict], arm_codes: list[str], seed: int = 42, offline_audit: bool = False, force: bool = False):
    from diffusers import FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_shift, retrieve_timesteps

    all_specs = load_val16_specs()
    val_rows = {
        r["pair_id"]: r
        for r in [json.loads(l) for l in (DATA_10K_DIR / "val_40.jsonl").read_text(encoding="utf8").splitlines() if l.strip()]
    }
    enc, w600k = load_face_evaluators()
    ref_embs, _ = prepare_reference_crops_and_embeddings(exp_root, all_specs, enc, w600k)
    adapter = load_v2_adapter("cuda")

    if offline_audit or not (exp_root / "output/metrics/v2_native_residual_audit.json").is_file():
        run_offline_native_residual_audit(exp_root, all_specs, val_rows, adapter, "cuda")

    # Handle C0 reuse from A0
    a0_folder = GROUP_A_BY_CODE["A0"]["folder"] if seed == 42 else f"{GROUP_A_BY_CODE['A0']['folder']}_seed{seed}"
    a0_dir = exp_root / "output" / a0_folder
    if "C0" in arm_codes:
        c0_arm = GROUP_C_BY_CODE["C0"]
        c0_dir = exp_root / "output" / (c0_arm["folder"] if seed == 42 else f"{c0_arm['folder']}_seed{seed}")
        c0_dir.mkdir(parents=True, exist_ok=True)
        for sp in specs:
            pid = sp["pair_id"]
            if not (c0_dir / f"{pid}.json").is_file():
                shutil.copy2(a0_dir / f"{pid}.png", c0_dir / f"{pid}.png")
                rec = json.loads((a0_dir / f"{pid}.json").read_text(encoding="utf8"))
                rec["arm"] = c0_arm
                rec["reused_from"] = str(a0_dir / f"{pid}.png")
                rec["final_image_path"] = str(c0_dir / f"{pid}.png")
                write_json(c0_dir / f"{pid}.json", rec)
        if (a0_dir / "pose.json").is_file() and not (c0_dir / "pose.json").is_file():
            shutil.copy2(a0_dir / "pose.json", c0_dir / "pose.json")

    jobs = []
    for code in [c for c in arm_codes if c != "C0"]:
        arm = GROUP_C_BY_CODE[code]
        folder = arm["folder"] if seed == 42 else f"{arm['folder']}_seed{seed}"
        arm_dir = exp_root / "output" / folder
        arm_dir.mkdir(parents=True, exist_ok=True)
        for sp in specs:
            pid = sp["pair_id"]
            if (arm_dir / f"{pid}.json").is_file() and (arm_dir / f"{pid}.png").is_file() and not force:
                continue
            jobs.append((sp, arm, arm_dir, folder))

    if not jobs:
        print(f"All requested Group C jobs for {arm_codes} seed={seed} already done.", flush=True)
        return

    print(f"=== Loading Qwen-Image-2.1 (transformer+vae) for {len(jobs)} Group C jobs ===", flush=True)
    pipe = QwenImage21Pipeline.from_pretrained(str(QWEN_MODEL_DIR), text_encoder=None, dtype=torch.bfloat16, local_files_only=True)
    pipe.transformer.requires_grad_(False).eval().to("cuda")
    pipe.vae.requires_grad_(False).eval().to("cuda")
    writer = InstrumentedWriter(pipe.transformer, ALL_LAYERS)

    # Preload faceid caches & native ROIs
    fid_map = {}
    roi_map = {}
    for sp in all_specs:
        pid = sp["pair_id"]
        fc = torch.load(val_rows[pid]["faceid_cache"]["path"], map_location="cpu", weights_only=True)
        fid_map[pid] = (
            fc["global_id"].reshape(1, 512).to("cuda"),
            fc["local_features"].reshape(1, 49, 512).to("cuda"),
        )
    for sp in specs:
        pid = sp["pair_id"]
        roi_map[pid] = build_native_roi_and_audit(val_rows[pid], sp)

    touched_dirs = set()
    for sp, arm, arm_dir, folder in jobs:
        pid = sp["pair_id"]
        did = sp["donor_id"]
        # Reuse locked upstream D cache directly!
        up_cache = UPSTREAM_HR_ROOT / "cache" / f"{pid}__D.pt"
        assert up_cache.is_file(), f"Missing locked upstream native cache: {up_cache}"
        pair_cpu = torch.load(up_cache, map_location="cpu", weights_only=False)
        pair_cpu.pop("audit", None)
        pair_dev = {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in pair_cpu.items()}

        roi_nat, roi_audit = roi_map[pid]
        tgt_hw = tuple(sp["target_rgb"]["hw"])
        out_can = native_pad(tgt_hw, pad_multiple=32, center=False)
        th, tw = out_can.token_hw
        assert tuple(pair_dev["target_token_hw"]) == (th, tw), f"Token HW mismatch {pid}"

        if arm["mode"] == "correct":
            gid, loc = fid_map[pid]
        elif arm["mode"] == "donor":
            gid, loc = fid_map[did]
        elif arm["mode"] == "zero":
            g0, l0 = fid_map[pid]
            gid, loc = torch.zeros_like(g0), torch.zeros_like(l0)
        else:
            raise ValueError(arm["mode"])

        writes = adapter(gid, loc, roi_nat.to("cuda"), (th, tw))
        writer.reset_telemetry()
        dtype = pair_dev["prompt_embeds"].dtype

        torch.cuda.reset_peak_memory_stats()
        gen = torch.Generator(device="cuda").manual_seed(seed)
        noise = torch.randn((1, 1, 64, th, tw), device="cuda", dtype=dtype, generator=gen)
        noise_sha = sha256_bytes(np.ascontiguousarray(noise.float().cpu().numpy()).tobytes())
        latent = pipe._pack_latents(noise, 1, 64, th, tw)

        sched = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config)
        cfg = sched.config
        mu = calculate_shift(
            th * tw, cfg.get("base_image_seq_len", 256), cfg.get("max_image_seq_len", 4096),
            cfg.get("base_shift", 0.5), cfg.get("max_shift", 1.15),
        )
        ts, _ = retrieve_timesteps(sched, 40, "cuda", sigmas=np.linspace(1.0, 1.0 / 40, 40), mu=mu)
        sched.set_begin_index(0)

        t0 = time.monotonic()
        for t in ts:
            sigma = float(t) / 1000.0
            values = reference_inputs(pair_dev, latent, latent.new_tensor([sigma]))
            pos = _target_positions(pipe.transformer, values, (th, tw))
            with writer.bind(writes, pos, arm["strength"], arm["layers"]), torch.autocast("cuda", dtype=torch.bfloat16):
                vel = pipe.transformer(**values)[0][:, -th * tw :]
            latent = sched.step(vel, t, latent, return_dict=False)[0].to(dtype)
            del values, vel, pos
        del noise
        torch.cuda.empty_cache()
        pixels = decode_qwen64(pipe, latent, out_can.canvas_hw)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - t0
        peak_alloc = round(torch.cuda.max_memory_allocated() / 1024**3, 3)

        padded_pil = Image.fromarray((pixels[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy())
        x0, y0, x1, y1 = out_can.valid_rect
        final_pil = padded_pil.crop((x0, y0, x1, y1))
        final_p = arm_dir / f"{pid}.png"
        final_pil.save(final_p)

        gs, ws = ref_embs[pid]
        d_gs, d_ws = ref_embs[did]
        fe = eval_face_extended(
            enc, w600k, final_pil, sp["target_bbox_xyxy"], sp["target_landmarks5"], gs, ws, d_gs, d_ws, exp_root / "output/人脸ROI" / folder, pid
        )
        a0_pil = Image.open(a0_dir / f"{pid}.png").convert("RGB")
        nf = nonface_pixel_diff(final_pil, a0_pil, sp["target_bbox_xyxy"])
        telem = writer.finalize_telemetry()

        rec = {
            "pair_id": pid,
            "donor_id": did,
            "arm": arm,
            "v2_checkpoint": str(V2_CKPT_PATH),
            "v2_checkpoint_sha256": EXPECTED_V2_SHA,
            "seed": seed,
            "steps": 40,
            "noise_sha256": noise_sha,
            "final_image_path": str(final_p),
            "final_sha256": sha256_file(final_p),
            "final_unpadded_hw": [final_pil.height, final_pil.width],
            "roi_audit": roi_audit,
            "telemetry": telem,
            "resources": {
                "denoise_and_decode_sec": round(elapsed, 3),
                "peak_allocated_gib": peak_alloc,
            },
            "face": fe,
            "nonface_vs_a0": nf,
        }
        write_json(arm_dir / f"{pid}.json", rec)
        touched_dirs.add(arm_dir)
        print(
            f"[{arm['code']}/s{seed}] {pid} w600k={fe['w600k']} donor_w={fe['w600k_vs_donor']} "
            f"inL1={nf['inside_face_l1']:.4f} outL1={nf['outside_face_l1']:.4f} "
            f"writes={telem['actual_write_calls']} t={elapsed:.1f}s",
            flush=True,
        )
        del pair_dev
        torch.cuda.empty_cache()

    pipe.transformer.to("cpu")
    pipe.vae.to("cpu")
    torch.cuda.empty_cache()

    if touched_dirs:
        env = os.environ.copy()
        env["CUDA_HOME"] = "/home/shangguanrz/nihaochen/envs/qwen21"
        hr_pose_script = HR_SCRIPTS / "hr_pose.py"
        for arm_dir in sorted(touched_dirs):
            subprocess.run(
                [str(SDPOSE_PYTHON), str(hr_pose_script), str(exp_root), "--arm-dir", str(arm_dir)],
                check=True,
                env=env,
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=SERVER_EXP_ROOT)
    ap.add_argument("--offline-audit", action="store_true")
    ap.add_argument("--arms", nargs="*", default=["C0", "C1", "C2", "C3", "C4", "C5", "C6"])
    ap.add_argument("--pairs", nargs="*", default=["pilot8"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    all_specs = load_val16_specs()
    if args.pairs == ["pilot8"]:
        specs = [sp for sp in all_specs if sp["is_pilot8"]]
    elif args.pairs == ["val16"]:
        specs = all_specs
    elif args.pairs == ["rest8"]:
        specs = [sp for sp in all_specs if not sp["is_pilot8"]]
    else:
        wanted = set(args.pairs)
        specs = [sp for sp in all_specs if sp["pair_id"] in wanted]

    run_group_c(args.out, specs, args.arms, seed=args.seed, offline_audit=args.offline_audit, force=args.force)


if __name__ == "__main__":
    main()
