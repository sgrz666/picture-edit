"""Instrumented P0 V2 diagnostic & ablation runner (non-destructive, read-only on V2 assets).

Usage:
  # Step 1: prepare fixed val_16 targets, SDPose targets, and offline residual audit
  python p0_run.py --out <OUT_DIR> --prepare --residual-audit

  # Step 2: run specific arms (can shard across GPUs with CUDA_VISIBLE_DEVICES=0 / 2)
  python p0_run.py --out <OUT_DIR> --arms 01A_关闭Adapter 01B_正确全局与局部 ...

  # Step 3: aggregate all completed arms into summary.json + face/non-face diffs vs OFF
  python p0_run.py --out <OUT_DIR> --aggregate
"""

import argparse
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import partial
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image
import torch

from p0_manifest import (
    ALL_LAYERS,
    ARMS,
    ARM_BY_ID,
    V2_CKPT_PATH,
    V2_CKPT_SHA256,
    V2_SFT4000_VAL_DIR,
    V2_TRAIN_V1_DIR,
    VAL16_SPECS,
)

# Read-only import from locked V2 runtime snapshot (never modifies train_v1)
sys.path.insert(0, V2_TRAIN_V1_DIR)
from assets import ANTELOPE, MODEL, W600, digest, read, require, rows, verify  # noqa: E402
from engine import sample, to_device  # noqa: E402
from evaluate import Evaluation, avg, balanced, iou, select  # noqa: E402
from src.evaluation.sdpose import SDPOSE_PYTHON  # noqa: E402
from src.pose_control.contact_hand_adapter.integration import _target_positions  # noqa: E402
from src.pose_control.faceid_v2.adapter import Config, StaticFaceID, Writes  # noqa: E402
from src.pose_control.qwen21_full.native_v5.conditioning import reference_inputs  # noqa: E402
from src.pose_control.qwen21_full.native_v5.losses import decode_qwen64  # noqa: E402


def write_json(path: Path, data, overwrite: bool = False):
    mode = "w" if overwrite else "x"
    with path.open(mode, encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def sharpness_metrics(face_pil: Image.Image) -> dict:
    """Compute unenhanced 112x112 face ROI sharpness / clarity metrics."""
    gray = cv2.cvtColor(np.asarray(face_pil.convert("RGB")), cv2.COLOR_RGB2GRAY).astype(np.float64)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx * gx + gy * gy))
    # High-frequency FFT energy ratio (outside central radius 12)
    f = np.fft.fftshift(np.fft.fft2(gray - gray.mean()))
    mag2 = np.abs(f) ** 2
    h, w = gray.shape
    yy, xx = np.ogrid[:h, :w]
    r2 = (yy - h / 2.0) ** 2 + (xx - w / 2.0) ** 2
    hf_ratio = float(mag2[r2 >= 12.0 ** 2].sum() / max(mag2.sum(), 1e-12))
    return dict(laplacian_var=lap_var, tenengrad=tenengrad, hf_energy_ratio=hf_ratio)


def load_v2_adapter(device: str) -> StaticFaceID:
    ckpt_path = Path(V2_CKPT_PATH)
    actual_sha = digest(ckpt_path)
    require(actual_sha == V2_CKPT_SHA256, f"V2 checkpoint SHA mismatch: {actual_sha} != {V2_CKPT_SHA256}")
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    require(state.get("step") == 4000, f"Unexpected step: {state.get('step')}")
    adapter = StaticFaceID(Config())
    adapter.load_state_dict(state["model"], strict=True)
    require(
        all(torch.equal(t, state["model"][k]) for k, t in adapter.state_dict().items()),
        "Adapter state readback failed",
    )
    return adapter.eval().requires_grad_(False).to(device)


class InstrumentedWriter:
    """Exact same additive hook semantics as StaticWriter, plus per-step/layer RMS telemetry."""

    def __init__(self, model, layers=ALL_LAYERS):
        self.layers = tuple(layers)
        self.active = ContextVar("p0_writes", default=None)
        self.handles = []
        self.telemetry = None
        for i, layer in enumerate(self.layers):
            self.handles.append(
                model.transformer_blocks[layer].attn.register_forward_hook(partial(self._inject, i, layer))
            )

    def reset_telemetry(self):
        self.telemetry = {
            "write_calls": 0,
            "active_steps": set(),
            "active_layers": set(),
            "per_layer_delta_rms": {l: [] for l in self.layers},
            "per_layer_attn_rms": {l: [] for l in self.layers},
            "per_layer_ratio": {l: [] for l in self.layers},
            "step_sigmas": [],
            "cumulative_delta_rms_sum": 0.0,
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
                "delta_rms_mean": float(mean(d_vals)) if d_vals else 0.0,
                "attn_rms_mean": float(mean(a_vals)) if a_vals else 0.0,
                "delta_to_attn_ratio_mean": float(mean(r_vals)) if r_vals else 0.0,
            }
        return {
            "actual_write_calls": int(t["write_calls"]),
            "actual_active_step_count": len(t["active_steps"]),
            "actual_active_steps": sorted(t["active_steps"]),
            "actual_active_layers": sorted(t["active_layers"]),
            "cumulative_delta_rms_sum": float(t["cumulative_delta_rms_sum"]),
            "per_layer": per_layer,
        }

    def _inject(self, i, layer, module, args, output):
        ctx = self.active.get()
        if ctx is None:
            return output
        writes, active_set, step_idx = ctx
        # Always measure native attn RMS on target face indices for clean diagnostics
        attn_slice = output[:, writes.indices, :].float()
        attn_rms = float(attn_slice.pow(2).mean().sqrt().item())
        self.telemetry["per_layer_attn_rms"][layer].append(attn_rms)
        if layer not in active_set:
            return output
        delta = writes.deltas[i]
        delta_rms = float(delta.float().pow(2).mean().sqrt().item())
        self.telemetry["write_calls"] += 1
        self.telemetry["active_steps"].add(step_idx)
        self.telemetry["active_layers"].add(layer)
        self.telemetry["per_layer_delta_rms"][layer].append(delta_rms)
        self.telemetry["per_layer_ratio"][layer].append(delta_rms / max(attn_rms, 1e-8))
        self.telemetry["cumulative_delta_rms_sum"] += delta_rms
        return output.index_add(1, writes.indices, delta.to(output.dtype))

    @contextmanager
    def bind(self, writes, target_positions, strength: float, active_layers, step_idx: int, enabled: bool):
        if (not enabled) or writes is None or strength <= 0.0 or not active_layers:
            token = self.active.set(None)
        else:
            scaled = Writes(target_positions[writes.indices], tuple(d * strength for d in writes.deltas))
            token = self.active.set((scaled, set(active_layers), step_idx))
        try:
            yield
        finally:
            self.active.reset(token)


class P0Harness:
    def __init__(self, device="cuda"):
        from diffusers import QwenImage21Pipeline

        self.device = device
        self.adapter = load_v2_adapter(device)
        self.pipe = QwenImage21Pipeline.from_pretrained(
            str(MODEL), text_encoder=None, dtype=torch.bfloat16, local_files_only=True
        )
        self.model = self.pipe.transformer.requires_grad_(False).eval().to(device)
        self.vae = self.pipe.vae.requires_grad_(False).eval().to(device)
        self.writer = InstrumentedWriter(self.model, ALL_LAYERS)

    def make_inputs(self, d, donor_d, arm):
        if arm.global_mode == "off":
            return None, None
        if arm.global_mode == "correct":
            gid = d["identity"]
        elif arm.global_mode == "zero":
            gid = torch.zeros_like(d["identity"])
        elif arm.global_mode == "donor":
            gid = donor_d["identity"]
        else:
            raise ValueError(arm.global_mode)

        if arm.local_mode == "correct":
            loc = d["local"]
        elif arm.local_mode == "zero":
            loc = torch.zeros_like(d["local"])
        elif arm.local_mode == "donor":
            loc = donor_d["local"]
        elif arm.local_mode == "permute":
            gen = torch.Generator(device="cpu").manual_seed(arm.perm_seed)
            perm = torch.randperm(d["local"].shape[1], generator=gen).to(d["local"].device)
            loc = d["local"][:, perm, :]
        else:
            raise ValueError(arm.local_mode)
        return gid, loc

    @torch.no_grad()
    def generate(self, d, donor_d, arm):
        from diffusers import FlowMatchEulerDiscreteScheduler
        from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_shift, retrieve_timesteps

        self.writer.reset_telemetry()
        th, tw = d["hw"]
        dtype = d["pair"]["prompt_embeds"].dtype
        generator = torch.Generator(device=self.device).manual_seed(arm.seed)
        noise = torch.randn((1, 1, 64, th, tw), device=self.device, dtype=dtype, generator=generator)
        latent = self.pipe._pack_latents(noise, 1, 64, th, tw)
        sched = FlowMatchEulerDiscreteScheduler.from_config(self.pipe.scheduler.config)
        cfg = sched.config
        mu = calculate_shift(
            th * tw,
            cfg.get("base_image_seq_len", 256),
            cfg.get("max_image_seq_len", 4096),
            cfg.get("base_shift", 0.5),
            cfg.get("max_shift", 1.15),
        )
        ts, _ = retrieve_timesteps(
            sched, arm.steps, self.device, sigmas=np.linspace(1.0, 1.0 / arm.steps, arm.steps), mu=mu
        )
        sched.set_begin_index(0)

        writes = None
        if arm.strength > 0.0 and arm.global_mode != "off" and d["roi"].sum() > 0:
            gid, loc = self.make_inputs(d, donor_d, arm)
            writes = self.adapter(gid, loc, d["roi"], d["hw"])

        t0 = time.monotonic()
        for i, t in enumerate(ts):
            sigma = float(t) / 1000.0
            self.writer.telemetry["step_sigmas"].append(round(sigma, 5))
            enabled = (writes is not None) and (arm.step_start <= i < arm.step_end)
            values = reference_inputs(d["pair"], latent, latent.new_tensor([sigma]))
            if enabled:
                pos = _target_positions(self.model, values, d["hw"])
                scope = self.writer.bind(writes, pos, arm.strength, arm.active_layers, i, True)
            else:
                scope = nullcontext()
            with scope, torch.autocast("cuda", dtype=torch.bfloat16, enabled=latent.is_cuda):
                vel = self.model(**values)[0][:, -math.prod(d["hw"]) :]
            latent = sched.step(vel, t, latent, return_dict=False)[0].to(dtype)

        elapsed = time.monotonic() - t0
        pixels = decode_qwen64(self.pipe, latent, d["can"].canvas_hw)
        im = Image.fromarray((pixels[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy())
        telem = self.writer.finalize_telemetry()
        telem["elapsed_sec"] = round(elapsed, 3)
        telem["step_sigmas_window"] = {
            "first_active_sigma": self.writer.telemetry["step_sigmas"][arm.step_start] if arm.step_start < arm.steps else None,
            "last_active_sigma": self.writer.telemetry["step_sigmas"][arm.step_end - 1] if arm.step_end > 0 else None,
        }
        return im, telem


@torch.no_grad()
def run_residual_audit(out_dir: Path, val16_data: dict, device: str):
    """Exact mechanistic decomposition of StaticFaceID residuals across all 16x16 (id, geo) combos."""
    adapter = load_v2_adapter(device)
    pids = [s["pair_id"] for s in VAL16_SPECS]
    donor_map = {s["pair_id"]: s["donor_id"] for s in VAL16_SPECS}

    # Pre-move tensors
    gids = {p: val16_data[p]["identity"].to(device) for p in pids}
    locs = {p: val16_data[p]["local"].to(device) for p in pids}
    rois = {p: val16_data[p]["roi"].to(device) for p in pids}
    hws = {p: val16_data[p]["hw"] for p in pids}

    gen = torch.Generator(device="cpu").manual_seed(20261221)
    perm = torch.randperm(49, generator=gen).to(device)

    # 1) Compare B vs C/D/E/F/G/H residuals on each sample
    per_sample_modes = {}
    mode_summary = {m: {str(l): {"cos": [], "rel_diff": [], "rms_ratio": [], "max_abs_diff": []} for l in ALL_LAYERS}
                    for m in ("C_zero_local", "D_zero_global", "E_donor_both", "F_donor_local", "G_donor_global", "H_perm_local")}

    # 2) Across all 16 distinct identities for FIXED target geometry geo_k:
    #    measure pairwise cos(delta(id_a, geo_k), delta(id_b, geo_k)) and variance decomposition
    cross_id_cos = {str(l): [] for l in ALL_LAYERS}
    id_var_fraction = {str(l): [] for l in ALL_LAYERS}
    fusion_token_cos = []
    fusion_token_var_frac = []

    for p in pids:
        dp = donor_map[p]
        roi, hw = rois[p], hws[p]
        w_B = adapter(gids[p], locs[p], roi, hw)
        variants = {
            "C_zero_local": adapter(gids[p], torch.zeros_like(locs[p]), roi, hw),
            "D_zero_global": adapter(torch.zeros_like(gids[p]), locs[p], roi, hw),
            "E_donor_both": adapter(gids[dp], locs[dp], roi, hw),
            "F_donor_local": adapter(gids[p], locs[dp], roi, hw),
            "G_donor_global": adapter(gids[dp], locs[p], roi, hw),
            "H_perm_local": adapter(gids[p], locs[p][:, perm, :], roi, hw),
        }
        per_sample_modes[p] = {}
        for m, w_m in variants.items():
            per_sample_modes[p][m] = {}
            for li, l in enumerate(ALL_LAYERS):
                a = w_B.deltas[li].float().reshape(-1)
                b = w_m.deltas[li].float().reshape(-1)
                cos = float(torch.nn.functional.cosine_similarity(a[None], b[None]).item())
                diff_norm = float((a - b).norm().item())
                base_norm = float(a.norm().clamp_min(1e-8).item())
                rel_diff = diff_norm / base_norm
                rms_ratio = float(b.norm().item() / base_norm)
                max_abs = float((a - b).abs().max().item())
                mode_summary[m][str(l)]["cos"].append(cos)
                mode_summary[m][str(l)]["rel_diff"].append(rel_diff)
                mode_summary[m][str(l)]["rms_ratio"].append(rms_ratio)
                mode_summary[m][str(l)]["max_abs_diff"].append(max_abs)
                per_sample_modes[p][m][str(l)] = dict(cos=cos, rel_diff=rel_diff, rms_ratio=rms_ratio, max_abs=max_abs)

        # All 16 identities injected into THIS fixed target geometry (roi, hw)
        layer_stack = [[] for _ in ALL_LAYERS]
        for q in pids:
            wq = adapter(gids[q], locs[q], roi, hw)
            for li in range(len(ALL_LAYERS)):
                layer_stack[li].append(wq.deltas[li].float().reshape(-1))
        for li, l in enumerate(ALL_LAYERS):
            mat = torch.stack(layer_stack[li], dim=0)  # [16, N*4096]
            normed = mat / mat.norm(dim=1, keepdim=True).clamp_min(1e-8)
            cmat = (normed @ normed.T).cpu().numpy()
            off_diag = cmat[~np.eye(len(pids), dtype=bool)]
            cross_id_cos[str(l)].append(float(off_diag.mean()))
            # Variance across identities vs total mean squared energy
            mean_vec = mat.mean(dim=0, keepdim=True)
            id_var = float((mat - mean_vec).pow(2).mean().item())
            total_pow = float(mat.pow(2).mean().item())
            id_var_fraction[str(l)].append(id_var / max(total_pow, 1e-12))

    # Fusion token space (16x512) diversity across the 16 identities
    ftoks = []
    for q in pids:
        tok = adapter.fusion(gids[q].float(), locs[q].float(), shortcut=True, scale=adapter.config.local_scale)
        ftoks.append(tok.reshape(-1))
    fmat = torch.stack(ftoks, dim=0)
    fnorm = fmat / fmat.norm(dim=1, keepdim=True).clamp_min(1e-8)
    fcmat = (fnorm @ fnorm.T).cpu().numpy()
    fusion_token_cos = float(fcmat[~np.eye(len(pids), dtype=bool)].mean())
    f_var = float((fmat - fmat.mean(dim=0, keepdim=True)).pow(2).mean().item())
    f_tot = float(fmat.pow(2).mean().item())
    fusion_token_var_frac = f_var / max(f_tot, 1e-12)

    # Also measure adapter parameter & head norms
    head_stats = {}
    for li, l in enumerate(ALL_LAYERS):
        h = adapter.heads[li]
        head_stats[str(l)] = {
            "down_fro": float(h.down.weight.float().norm().item()),
            "up_fro": float(h.up.weight.float().norm().item()),
        }

    summary = {
        "checkpoint": V2_CKPT_PATH,
        "checkpoint_sha256": V2_CKPT_SHA256,
        "num_pairs": len(pids),
        "fusion_token_cross_id_cos_mean": fusion_token_cos,
        "fusion_token_id_variance_fraction": fusion_token_var_frac,
        "fixed_geometry_cross_id_residual": {
            str(l): {
                "pairwise_cos_mean": float(mean(cross_id_cos[str(l)])),
                "id_variance_fraction_mean": float(mean(id_var_fraction[str(l)])),
                "geometry_template_fraction_mean": float(1.0 - mean(id_var_fraction[str(l)])),
            }
            for l in ALL_LAYERS
        },
        "ablation_vs_B_mean": {
            m: {
                str(l): {k: float(mean(v)) for k, v in stats.items()}
                for l, stats in per_l.items()
            }
            for m, per_l in mode_summary.items()
        },
        "head_weight_norms": head_stats,
        "per_sample": per_sample_modes,
    }
    write_json(out_dir / "residual_audit.json", summary, overwrite=True)
    print("=== RESIDUAL AUDIT SUMMARY ===", flush=True)
    print(f"Fusion tokens (16x512) cross-ID cos={fusion_token_cos:.4f}, ID var frac={fusion_token_var_frac:.4f}", flush=True)
    for l in ALL_LAYERS:
        r = summary["fixed_geometry_cross_id_residual"][str(l)]
        e = summary["ablation_vs_B_mean"]["E_donor_both"][str(l)]
        h = summary["ablation_vs_B_mean"]["H_perm_local"][str(l)]
        print(
            f"  L{l:02d}: crossID_cos={r['pairwise_cos_mean']:.4f} "
            f"id_var_frac={r['id_variance_fraction_mean']:.4f} | "
            f"B_vs_E cos={e['cos']:.4f} rel={e['rel_diff']:.4f} | "
            f"B_vs_H(perm) max_abs={h['max_abs_diff']:.2e}",
            flush=True,
        )


def prepare_val16(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    all_val = {r["pair_id"]: r for r in rows("val_40")}
    frames = read(Path("/data/shangguanrz/pic-edit-experiments/one/native-v911-single-faceid-xhs-10k/data/frame_faceid_index.json"))
    ev = Evaluation()

    fixed_out = {}
    donor_map = {s["pair_id"]: s["donor_id"] for s in VAL16_SPECS}
    tags_map = {s["pair_id"]: s["tags"] for s in VAL16_SPECS}

    for spec in VAL16_SPECS:
        pid = spec["pair_id"]
        row = all_val[pid]
        d = sample(row, False)
        rec = d["v"]["source_rgb"]
        with Image.open(verify(rec)) as im:
            src = im.convert("RGB")
        entry = frames[Path(rec["path"]).stem]
        require(entry["rgb_sha256"] == rec["sha256"] and entry["valid"], pid)
        gs, ws, aligned_src = ev.features(src, entry["landmarks5"])
        aligned_src.save(out_dir / f"{pid}-source.png")
        src_sharp = sharpness_metrics(aligned_src)

        with Image.open(verify(d["v"]["target_rgb"])) as im:
            gt = d["can"].image(im.convert("RGB"), fill=(128, 128, 128))
        gt.save(out_dir / f"{pid}-target.png")
        box = (np.array(d["box"]) * np.array([*gt.size, *gt.size])).tolist()
        anchor = select(ev.enc.detect_faces(gt), box)
        gt_sharp = None
        if anchor is not None:
            _, _, aligned_gt = ev.features(gt, anchor["landmarks5"])
            aligned_gt.save(out_dir / f"{pid}-gt-face.png")
            gt_sharp = sharpness_metrics(aligned_gt)

        fixed_out[pid] = dict(
            pair_id=pid,
            note=row["note_id"],
            donor_id=donor_map[pid],
            tags=tags_map[pid],
            box=box,
            valid_rect=d["can"].valid_rect,
            support=int((d["roi"] > 0).sum()),
            source=rec,
            target_sha=digest(out_dir / f"{pid}-target.png"),
            source_sharpness=src_sharp,
            gt_sharpness=gt_sharp,
            anchor_box=np.asarray(anchor["box"], dtype=float).tolist() if anchor is not None else None,
            anchor_lm5=np.asarray(anchor["landmarks5"], dtype=float).tolist() if anchor is not None else None,
            gs=gs.tolist(),
            ws=ws.tolist(),
        )

    write_json(out_dir / "fixed.json", fixed_out, overwrite=True)
    write_json(
        out_dir / "manifest.json",
        dict(
            checkpoint=V2_CKPT_PATH,
            checkpoint_sha256=V2_CKPT_SHA256,
            val16=VAL16_SPECS,
            arms=[a.to_dict() for a in ARMS],
        ),
        overwrite=True,
    )
    torch.cuda.empty_cache()
    env = os.environ.copy()
    env["CUDA_HOME"] = "/home/shangguanrz/nihaochen/envs/qwen21"
    env["PYTHONPATH"] = f"{V2_TRAIN_V1_DIR}:{env.get('PYTHONPATH', '')}"
    subprocess.run(
        [SDPOSE_PYTHON, str(Path(V2_TRAIN_V1_DIR) / "pose.py"), str(out_dir), "--prepare"],
        check=True,
        env=env,
    )
    print(f"Prepared val_16 fixed targets and pose_targets.json in {out_dir}", flush=True)


def run_arms(out_dir: Path, arm_ids: list):
    fixed = read(out_dir / "fixed.json")
    all_val = {r["pair_id"]: r for r in rows("val_40")}
    val16_cpu = {s["pair_id"]: sample(all_val[s["pair_id"]], False) for s in VAL16_SPECS}
    donor_map = {s["pair_id"]: s["donor_id"] for s in VAL16_SPECS}

    harness = P0Harness(device="cuda")
    ev = Evaluation()

    for arm_id in arm_ids:
        arm = ARM_BY_ID[arm_id]
        dest = out_dir / arm_id
        if (dest / "metrics.json").is_file() and (dest / "pose.json").is_file():
            print(f"[SKIP] {arm_id} already complete", flush=True)
            continue
        dest.mkdir(parents=True, exist_ok=True)
        torch.cuda.reset_peak_memory_stats()
        t_arm = time.monotonic()
        records = []

        for spec in VAL16_SPECS:
            pid = spec["pair_id"]
            did = donor_map[pid]
            ref = fixed[pid]
            dref = fixed[did]

            d_dev = to_device(val16_cpu[pid], harness.device)
            donor_dev = to_device(val16_cpu[did], harness.device)
            require("target_latent" not in d_dev["pair"], pid)

            im, telem = harness.generate(d_dev, donor_dev, arm)
            img_path = dest / f"{pid}.png"
            im.save(img_path)
            img_sha = digest(img_path)

            dets = ev.enc.detect_faces(im)
            face = select(dets, ref["box"])
            glint = w = nme = glint_donor = w_donor = None
            sharp = None
            if face is not None:
                g, vec, crop = ev.features(im, face["landmarks5"])
                gs = np.asarray(ref["gs"], dtype=np.float32)
                ws = np.asarray(ref["ws"], dtype=np.float32)
                dgs = np.asarray(dref["gs"], dtype=np.float32)
                dws = np.asarray(dref["ws"], dtype=np.float32)
                glint = float(g @ gs)
                w = float(vec @ ws)
                glint_donor = float(g @ dgs)
                w_donor = float(vec @ dws)
                crop.save(dest / f"{pid}-face.png")
                sharp = sharpness_metrics(crop)
                if ref["anchor_lm5"] is not None:
                    abox = ref["anchor_box"]
                    alm = np.asarray(ref["anchor_lm5"], dtype=np.float32)
                    nme = float(
                        np.linalg.norm(face["landmarks5"] - alm, axis=1).mean()
                        / max(1.0, math.hypot(abox[2] - abox[0], abox[3] - abox[1]))
                    )

            # Check bit-exact match against historical sft4000 val_40 if applicable
            hist_match = None
            if arm_id == "01A_关闭Adapter":
                hp = Path(V2_SFT4000_VAL_DIR) / "原生Qwen" / f"{pid}.png"
                if hp.is_file():
                    hist_match = (digest(hp) == img_sha)
            elif arm_id == "01B_正确全局与局部":
                hp = Path(V2_SFT4000_VAL_DIR) / "静态身份第4000步" / f"{pid}.png"
                if hp.is_file():
                    hist_match = (digest(hp) == img_sha)

            rec = dict(
                pair=pid,
                note=ref["note"],
                donor=did,
                w600k=w,
                glint=glint,
                w600k_donor=w_donor,
                glint_donor=glint_donor,
                nme=nme,
                sharpness=sharp,
                assigned=face is not None,
                detected=len(dets),
                support=ref["support"],
                sha256=img_sha,
                hist_sft4000_exact_match=hist_match,
                telemetry=telem,
            )
            write_json(dest / f"{pid}.json", rec, overwrite=True)
            records.append(rec)
            print(
                f"[{arm_id}] {len(records):02d}/16 {pid} w600k={w} glint={glint} "
                f"donor_w={w_donor} nme={nme} writes={telem['actual_write_calls']} t={telem['elapsed_sec']}s",
                flush=True,
            )

        peak_gib = torch.cuda.max_memory_allocated() / (2 ** 30)
        arm_sec = time.monotonic() - t_arm

        # Run official SDPose evaluation
        torch.cuda.empty_cache()
        env = os.environ.copy()
        env["CUDA_HOME"] = "/home/shangguanrz/nihaochen/envs/qwen21"
        env["PYTHONPATH"] = f"{V2_TRAIN_V1_DIR}:{env.get('PYTHONPATH', '')}"
        subprocess.run(
            [SDPOSE_PYTHON, str(Path(V2_TRAIN_V1_DIR) / "pose.py"), str(dest)],
            check=True,
            env=env,
        )
        pose_data = read(dest / "pose.json")

        metrics = dict(
            arm=arm.to_dict(),
            checkpoint=V2_CKPT_PATH,
            checkpoint_sha256=V2_CKPT_SHA256,
            score=balanced(records),
            raw_w600k=avg(x["w600k"] for x in records),
            glint=avg(x["glint"] for x in records),
            w600k_donor=avg(x["w600k_donor"] for x in records),
            glint_donor=avg(x["glint_donor"] for x in records),
            nme=avg(x["nme"] for x in records),
            laplacian_var=avg(x["sharpness"]["laplacian_var"] for x in records if x["sharpness"]),
            tenengrad=avg(x["sharpness"]["tenengrad"] for x in records if x["sharpness"]),
            hf_energy_ratio=avg(x["sharpness"]["hf_energy_ratio"] for x in records if x["sharpness"]),
            misses=sum(not x["assigned"] for x in records),
            count=len(records),
            write_calls_mean=avg(x["telemetry"]["actual_write_calls"] for x in records),
            cumulative_delta_rms_mean=avg(x["telemetry"]["cumulative_delta_rms_sum"] for x in records),
            peak_gib=round(peak_gib, 3),
            total_sec=round(arm_sec, 2),
            mean_sec_per_img=round(arm_sec / len(records), 2),
            pose=pose_data["summary"],
            rows=records,
        )
        write_json(dest / "metrics.json", metrics, overwrite=True)
        print(
            f"=== DONE {arm_id}: w600k={metrics['raw_w600k']:.4f} glint={metrics['glint']:.4f} "
            f"donor_w={metrics['w600k_donor']:.4f} nme={metrics['nme']:.4f} lap={metrics['laplacian_var']:.1f} "
            f"body17={metrics['pose']['body17']['mean']:.4f} bg_l1={metrics['pose']['bg_box_l1']['mean']:.4f} ===",
            flush=True,
        )


def aggregate_all(out_dir: Path):
    fixed = read(out_dir / "fixed.json")
    off_dir = out_dir / "01A_关闭Adapter"
    require((off_dir / "metrics.json").is_file(), "01A_关闭Adapter missing")

    off_imgs = {pid: np.asarray(Image.open(off_dir / f"{pid}.png").convert("RGB"), dtype=np.float32) / 255.0
                for pid in fixed}
    b_dir = out_dir / "01B_正确全局与局部"
    b_imgs = ({pid: np.asarray(Image.open(b_dir / f"{pid}.png").convert("RGB"), dtype=np.float32) / 255.0
               for pid in fixed} if (b_dir / "metrics.json").is_file() else {})

    summary = {"checkpoint": V2_CKPT_PATH, "checkpoint_sha256": V2_CKPT_SHA256, "arms": {}}
    for arm in ARMS:
        mpath = out_dir / arm.arm_id / "metrics.json"
        if not mpath.is_file():
            continue
        m = read(mpath)
        face_l1_off, nonface_l1_off, face_l1_b, nonface_l1_b = [], [], [], []
        per_layer_delta = {str(l): [] for l in ALL_LAYERS}
        per_layer_attn = {str(l): [] for l in ALL_LAYERS}
        per_layer_ratio = {str(l): [] for l in ALL_LAYERS}

        for r in m["rows"]:
            pid = r["pair"]
            im = np.asarray(Image.open(out_dir / arm.arm_id / f"{pid}.png").convert("RGB"), dtype=np.float32) / 255.0
            vx1, vy1, vx2, vy2 = fixed[pid]["valid_rect"]
            bx1, by1, bx2, by2 = [int(round(v)) for v in fixed[pid]["box"]]
            H, W = im.shape[:2]
            fmask = np.zeros((H, W), dtype=bool)
            fmask[max(0, by1):min(H, by2), max(0, bx1):min(W, bx2)] = True
            vmask = np.zeros((H, W), dtype=bool)
            vmask[vy1:vy2, vx1:vx2] = True
            nfmask = vmask & (~fmask)

            diff_off = np.abs(im - off_imgs[pid])
            fl1 = float(diff_off[fmask].mean()) if fmask.any() else None
            nfl1 = float(diff_off[nfmask].mean()) if nfmask.any() else None
            r["face_l1_vs_off"] = fl1
            r["nonface_l1_vs_off"] = nfl1
            if fl1 is not None:
                face_l1_off.append(fl1)
            if nfl1 is not None:
                nonface_l1_off.append(nfl1)

            if b_imgs:
                diff_b = np.abs(im - b_imgs[pid])
                r["face_l1_vs_B"] = float(diff_b[fmask].mean()) if fmask.any() else None
                r["nonface_l1_vs_B"] = float(diff_b[nfmask].mean()) if nfmask.any() else None
                if r["face_l1_vs_B"] is not None:
                    face_l1_b.append(r["face_l1_vs_B"])
                if r["nonface_l1_vs_B"] is not None:
                    nonface_l1_b.append(r["nonface_l1_vs_B"])

            for l in ALL_LAYERS:
                pl = r["telemetry"]["per_layer"][str(l)]
                per_layer_delta[str(l)].append(pl["delta_rms_mean"])
                per_layer_attn[str(l)].append(pl["attn_rms_mean"])
                per_layer_ratio[str(l)].append(pl["delta_to_attn_ratio_mean"])

        summary["arms"][arm.arm_id] = {
            "label": arm.label,
            "task": arm.task,
            "config": arm.to_dict(),
            "score": m["score"],
            "raw_w600k": m["raw_w600k"],
            "glint": m["glint"],
            "w600k_donor": m["w600k_donor"],
            "glint_donor": m["glint_donor"],
            "nme": m["nme"],
            "laplacian_var": m["laplacian_var"],
            "tenengrad": m["tenengrad"],
            "hf_energy_ratio": m["hf_energy_ratio"],
            "body17": m["pose"]["body17"]["mean"],
            "hands42": m["pose"]["hands42"]["mean"],
            "head5": m["pose"]["head5"]["mean"],
            "bg_box_l1": m["pose"]["bg_box_l1"]["mean"],
            "misses": m["misses"],
            "write_calls_mean": m["write_calls_mean"],
            "cumulative_delta_rms_mean": m["cumulative_delta_rms_mean"],
            "face_l1_vs_off": avg(face_l1_off),
            "nonface_l1_vs_off": avg(nonface_l1_off),
            "face_l1_vs_B": avg(face_l1_b),
            "nonface_l1_vs_B": avg(nonface_l1_b),
            "peak_gib": m["peak_gib"],
            "mean_sec_per_img": m["mean_sec_per_img"],
            "per_layer_telemetry_mean": {
                str(l): {
                    "delta_rms": avg(per_layer_delta[str(l)]),
                    "attn_rms": avg(per_layer_attn[str(l)]),
                    "ratio": avg(per_layer_ratio[str(l)]),
                }
                for l in ALL_LAYERS
            },
            "rows": m["rows"],
        }

    # Reference sharpness of Source and GT
    summary["source_sharpness_mean"] = {
        k: avg(v["source_sharpness"][k] for v in fixed.values()) for k in ("laplacian_var", "tenengrad", "hf_energy_ratio")
    }
    summary["gt_sharpness_mean"] = {
        k: avg(v["gt_sharpness"][k] for v in fixed.values() if v["gt_sharpness"]) for k in ("laplacian_var", "tenengrad", "hf_energy_ratio")
    }
    write_json(out_dir / "p0_summary.json", summary, overwrite=True)
    print(f"Wrote aggregated summary to {out_dir / 'p0_summary.json'} ({len(summary['arms'])} arms)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--residual-audit", action="store_true")
    parser.add_argument("--arms", nargs="*", default=[])
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()

    if args.prepare:
        prepare_val16(args.out)
    if args.residual_audit:
        all_val = {r["pair_id"]: r for r in rows("val_40")}
        val16_cpu = {s["pair_id"]: sample(all_val[s["pair_id"]], False) for s in VAL16_SPECS}
        run_residual_audit(args.out, val16_cpu, device="cuda")
    if args.arms:
        run_arms(args.out, args.arms)
    if args.aggregate:
        aggregate_all(args.out)


if __name__ == "__main__":
    main()
