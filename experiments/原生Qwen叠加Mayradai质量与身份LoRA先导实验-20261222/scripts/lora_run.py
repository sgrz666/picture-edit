#!/usr/bin/env python3
"""Native Qwen-Image-2.1 + Mayradai Quality & ID LoRA pilot on locked pilot6 samples.

Zero project Adapters, frozen Qwen-Image-2.1 (SHA256 ee172712...), 40-step ODE, seed=42, bfloat16.
Reuses exact locked VLM/VAE condition caches from:
  /data/shangguanrz/pic-edit-experiments/one/原生Qwen高分辨率姿态编辑与人脸身份保持-20261221/cache/
so condition tensors & initial noise SHA256 match Base-512 (A), Base-1024 (E), Base-Native (D) bit-for-bit.

LoRA injection faithfully reproduces `mayradai_sweep.py` (176 linear projections, rank/alpha exact check,
non-zero delta verification, and frozen base parameter version invariant check).
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image
from safetensors import safe_open
import torch
from torch.nn.functional import linear

sys.path.insert(0, "/home/shangguanrz/project/pic-edit")
HR_EXP_ROOT = Path(
    "/data/shangguanrz/pic-edit-experiments/one/原生Qwen高分辨率姿态编辑与人脸身份保持-20261221"
)
HR_SCRIPTS_DIR = Path(
    "/home/shangguanrz/project/pic-edit/experiments/原生Qwen高分辨率姿态编辑与人脸身份保持-20261221/scripts"
)
if not HR_SCRIPTS_DIR.is_dir():
    HR_SCRIPTS_DIR = HR_EXP_ROOT / "scripts"
sys.path.insert(0, str(HR_SCRIPTS_DIR))

from hr_config import (  # noqa: E402
    EXPECTED_QWEN_FP,
    QWEN_MODEL_DIR,
    V2_TRAIN_V1_DIR,
    build_canvas,
    sha256_file,
)
from hr_metrics import (  # noqa: E402
    align_crop_direct,
    raw_box_crop,
    sharpness_metrics,
)

sys.path.insert(0, str(V2_TRAIN_V1_DIR))
from assets import ANTELOPE, W600  # noqa: E402
from evaluate import select  # noqa: E402
from src.evaluation.sdpose import SDPOSE_PYTHON  # noqa: E402
from src.pose_control.native_faceid.encoder import FrozenMultiLevelFaceIDEncoder  # noqa: E402
from src.pose_control.qwen21_full.native_v5.conditioning import reference_inputs  # noqa: E402
from src.pose_control.qwen21_full.native_v5.losses import decode_qwen64  # noqa: E402
from scripts.train.train_qwen21_native_full_v911_faceid_10k import _load_w600k  # noqa: E402

DEFAULT_OUT_ROOT = Path(
    "/data/shangguanrz/pic-edit-experiments/one/原生Qwen叠加Mayradai质量与身份LoRA先导实验-20261222"
)
LORA_WEIGHTS_DIR = Path(
    "/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v911-xiaohongshu-dual-sft-rl-20261208-v1/probe-20261219T0800Z/mayradai-20261219T1346Z/weights"
)
LORA_REV = "698288b45ee689cc37aa207f1b562e6df431753b"
LORA_FILES = {
    "Q2.1_Quality_lora.safetensors": (
        32,
        "f057cb05c9c16e6370d860e5ced8db4f920bd4b6d86435c51b3e3ec92d966dd4",
    ),
    "Q2.1_id_lora.safetensors": (
        16,
        "e51caf407d6661bca05f9e0e606f53e2a97c14e7d01bd0ea305a877a6e85a9a7",
    ),
}

PILOT6_IDS = [
    "pair_1122_6aa38162",
    "pair_293_6846b316",
    "pair_349_6aec48bf",
    "pair_518_6acccb62",
    "pair_847_690c877b",
    "pair_079_6aaf5958",
]

ARMS = [
    {
        "code": "M1",
        "folder": "1_512_Quality1_ID06",
        "label": "M1: 512 + Q1.0 + ID0.6",
        "base_arm": "A",
        "canvas_mode": "512",
        "quality_scale": 1.0,
        "id_scale": 0.6,
    },
    {
        "code": "M2",
        "folder": "2_1024_仅Quality1",
        "label": "M2: 1024 + Q1.0 + ID0.0",
        "base_arm": "E",
        "canvas_mode": "1024",
        "quality_scale": 1.0,
        "id_scale": 0.0,
    },
    {
        "code": "M3",
        "folder": "3_1024_仅ID06",
        "label": "M3: 1024 + Q0.0 + ID0.6",
        "base_arm": "E",
        "canvas_mode": "1024",
        "quality_scale": 0.0,
        "id_scale": 0.6,
    },
    {
        "code": "M4",
        "folder": "4_1024_Quality1_ID06",
        "label": "M4: 1024 + Q1.0 + ID0.6",
        "base_arm": "E",
        "canvas_mode": "1024",
        "quality_scale": 1.0,
        "id_scale": 0.6,
    },
    {
        "code": "M5",
        "folder": "5_1024_Quality1_ID04",
        "label": "M5: 1024 + Q1.0 + ID0.4",
        "base_arm": "E",
        "canvas_mode": "1024",
        "quality_scale": 1.0,
        "id_scale": 0.4,
    },
    {
        "code": "M6",
        "folder": "6_原图_Quality1_ID06",
        "label": "M6: 原图 + Q1.0 + ID0.6",
        "base_arm": "D",
        "canvas_mode": "native",
        "quality_scale": 1.0,
        "id_scale": 0.6,
    },
]
ARM_BY_CODE = {a["code"]: a for a in ARMS}


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def bytes_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def load_mayradai_banks(transformer, weights_dir: Path):
    """Load and SHA-verify both Mayradai LoRAs onto transformer device (exact parity with mayradai_sweep.py)."""
    banks = []
    for fname, (rank, expected_sha) in LORA_FILES.items():
        path = weights_dir / fname
        actual_sha = sha256_file(path)
        assert actual_sha == expected_sha, f"LoRA SHA mismatch for {fname}: {actual_sha} != {expected_sha}"
        tensors = {}
        with safe_open(path, framework="pt", device="cpu") as f:
            meta = json.loads(f.metadata()["lora_adapter_metadata"])
            assert meta["transformer.r"] == meta["transformer.lora_alpha"] == rank, f"rank/alpha mismatch in {fname}: {meta}"
            keys = set(f.keys())
            for key in sorted(f.keys()):
                if not key.endswith(".lora_A.weight"):
                    continue
                assert key.startswith("transformer.transformer_blocks."), f"Unexpected key {key}"
                other = key.replace(".lora_A.", ".lora_B.")
                name = key.removeprefix("transformer.").removesuffix(".lora_A.weight")
                layer = transformer.get_submodule(name)
                a, b = f.get_tensor(key), f.get_tensor(other)
                assert a.shape == (rank, layer.in_features) and b.shape == (layer.out_features, rank), f"Shape mismatch {name}"
                assert torch.isfinite(a).all() and torch.isfinite(b).all(), f"Non-finite LoRA tensor {name}"
                tensors[name] = (a.to(layer.weight.device), b.to(layer.weight.device))
                keys.remove(key)
                keys.remove(other)
            assert not keys and len(tensors) == 176, f"Missing/unexpected tensors in {fname}: left={len(keys)} loaded={len(tensors)}"
        banks.append(tensors)
    assert banks[0].keys() == banks[1].keys(), "Module sets differ between Quality and ID LoRAs"
    return banks


@contextmanager
def inject_lora(transformer, banks, scales):
    """Dynamically attach LoRA residual hooks to all 176 linear projections without mutating base weights."""
    calls, energy, handles = {}, {}, []

    def bind(name):
        mats = [(a, b, s) for bank, s in zip(banks, scales) if s for a, b in [bank[name]]]

        def hook(module, inputs, output):
            result = output.float()
            for a, b, scale in mats:
                result = result + linear(linear(inputs[0].to(a.dtype), a), b).float() * scale
            result = result.to(output.dtype)
            if name not in calls:
                energy[name] = (result - output).float().abs().amax().detach()
            calls[name] = calls.get(name, 0) + 1
            return result

        return hook

    try:
        if any(scales):
            for name in banks[0]:
                handles.append(transformer.get_submodule(name).register_forward_hook(bind(name), prepend=True))
        yield calls, energy
    finally:
        for h in handles:
            h.remove()


def eval_face_on_rgb(enc, w600k, rgb_pil: Image.Image, target_box_xyxy, target_lm5, ref_gs, ref_ws, roi_dir: Path, prefix: str):
    roi_dir.mkdir(parents=True, exist_ok=True)
    rgb_np = np.asarray(rgb_pil.convert("RGB"))
    h, w = rgb_np.shape[:2]

    fixed_crop = raw_box_crop(rgb_np, target_box_xyxy, pad_scale=1.45)
    fixed_crop_p = roi_dir / f"{prefix}_fixedbox.png"
    fixed_crop.save(fixed_crop_p)

    dets = enc.detect_faces(rgb_pil)
    face = select(dets, target_box_xyxy)
    out = {
        "detected_count": len(dets),
        "assigned": face is not None,
        "glint": None,
        "w600k": None,
        "nme": None,
        "center_err_norm": None,
        "face_w_px": None,
        "face_h_px": None,
        "face_area_px2": None,
        "sharpness_raw_roi": None,
        "sharpness_std256": None,
        "sharpness_112": None,
        "fixedbox_sharpness": sharpness_metrics(fixed_crop),
        "roi_paths": {"fixedbox": str(fixed_crop_p)},
    }
    if face is not None:
        lm5 = np.asarray(face["landmarks5"], dtype=np.float32)
        box = [float(v) for v in face["box"]]
        fw, fh = box[2] - box[0], box[3] - box[1]

        raw_c = raw_box_crop(rgb_np, box, pad_scale=1.45)
        raw_p = roi_dir / f"{prefix}_raw.png"
        raw_c.save(raw_p)

        face112_bgr = enc.face_align.norm_crop(rgb_np[:, :, ::-1].copy(), landmark=lm5, image_size=112)
        g, _ = enc.encode_aligned_bgr(face112_bgr)
        wv = w600k(face112_bgr)
        face112_pil = Image.fromarray(face112_bgr[:, :, ::-1])
        p112 = roi_dir / f"{prefix}_aligned112.png"
        face112_pil.save(p112)

        face256_pil = align_crop_direct(rgb_np, lm5, size=256)
        p256 = roi_dir / f"{prefix}_aligned256.png"
        face256_pil.save(p256)

        tbox = [float(v) for v in target_box_xyxy]
        tdiag = max(1.0, math.hypot(tbox[2] - tbox[0], tbox[3] - tbox[1]))
        tlm = np.asarray(target_lm5, dtype=np.float32)
        nme = float(np.linalg.norm(lm5 - tlm, axis=1).mean() / tdiag)
        fcx, fcy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
        tcx, tcy = 0.5 * (tbox[0] + tbox[2]), 0.5 * (tbox[1] + tbox[3])
        cerr = float(math.hypot(fcx - tcx, fcy - tcy) / max(1.0, math.hypot(h, w)))

        out.update(
            glint=float(g @ ref_gs),
            w600k=float(wv @ ref_ws),
            nme=nme,
            center_err_norm=cerr,
            face_w_px=round(fw, 2),
            face_h_px=round(fh, 2),
            face_area_px2=round(fw * fh, 1),
            sharpness_raw_roi=sharpness_metrics(raw_c),
            sharpness_std256=sharpness_metrics(face256_pil),
            sharpness_112=sharpness_metrics(face112_pil),
            roi_paths={
                "raw": str(raw_p),
                "fixedbox": str(fixed_crop_p),
                "aligned112": str(p112),
                "aligned256": str(p256),
            },
        )
    return out


def compute_face_token_count(canvas, box_orig_xyxy) -> int:
    x1, y1, x2, y2 = [float(v) for v in box_orig_xyxy]
    sx, sy = canvas.scale_xy
    ox, oy = canvas.offset_xy
    cx1, cy1 = x1 * sx + ox, y1 * sy + oy
    cx2, cy2 = x2 * sx + ox, y2 * sy + oy
    tx1 = max(0, int(math.floor(cx1 / 16.0)))
    ty1 = max(0, int(math.floor(cy1 / 16.0)))
    tx2 = min(canvas.token_hw[1], int(math.ceil(cx2 / 16.0)))
    ty2 = min(canvas.token_hw[0], int(math.ceil(cy2 / 16.0)))
    return max(0, tx2 - tx1) * max(0, ty2 - ty1)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--arms", nargs="*", default=["M1", "M2", "M3", "M4", "M5", "M6"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-sdpose", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_root = args.out_root
    (out_root / "data").mkdir(parents=True, exist_ok=True)
    (out_root / "output/metrics").mkdir(parents=True, exist_ok=True)

    # Load locked pilot6 specs from HR experiment
    hr_samples = json.loads((HR_EXP_ROOT / "data/samples.json").read_text(encoding="utf8"))
    by_id = {s["pair_id"]: s for s in hr_samples["val_16"]}
    specs = [by_id[pid] for pid in PILOT6_IDS]
    write_json(out_root / "data/pilot6_samples.json", specs)
    write_json(out_root / "data/samples.json", {"val_16": specs, "special_test6": []})

    # Verify locked Qwen fingerprint
    fp_log = Path(
        "/data/shangguanrz/pic-edit-experiments/one/单人面部身份V2静态注入微调-20261219/20261219T1643Z/logs/fingerprint.log"
    )
    actual_fp = fp_log.read_text().strip() if fp_log.is_file() else None
    assert actual_fp == EXPECTED_QWEN_FP, f"Qwen fingerprint mismatch: {actual_fp}"

    write_json(
        out_root / "data/lora_lock.json",
        {
            "experiment": "原生Qwen叠加Mayradai质量与身份LoRA先导实验-20261222",
            "qwen_model_dir": str(QWEN_MODEL_DIR),
            "qwen_fingerprint_sha256": actual_fp,
            "lora_weights_dir": str(LORA_WEIGHTS_DIR),
            "lora_hf_revision": LORA_REV,
            "lora_files": LORA_FILES,
            "seed": args.seed,
            "steps": 40,
            "sampler": "ODE",
            "dtype": "bfloat16",
            "project_adapters": "disabled",
            "pilot6_ids": PILOT6_IDS,
            "arms": ARMS,
        },
    )

    jobs = []
    for code in args.arms:
        arm = ARM_BY_CODE[code]
        arm_dir = out_root / "output" / arm["folder"]
        arm_dir.mkdir(parents=True, exist_ok=True)
        for sp in specs:
            rec_p = arm_dir / f"{sp['pair_id']}.json"
            if rec_p.is_file() and not args.force:
                continue
            jobs.append((sp, arm, arm_dir))

    if jobs:
        from diffusers import FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline
        from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_shift, retrieve_timesteps

        print(f"=== Loading Qwen-Image-2.1 (transformer+vae on GPU; pending jobs={len(jobs)}) ===", flush=True)
        pipe = QwenImage21Pipeline.from_pretrained(str(QWEN_MODEL_DIR), dtype=torch.bfloat16, local_files_only=True)
        pipe.text_encoder = None  # Never needed — we reuse locked VLM/VAE caches bit-for-bit!
        gc.collect()
        pipe.transformer.requires_grad_(False).eval().to("cuda")
        pipe.vae.requires_grad_(False).eval().to("cuda")
        pipe.set_progress_bar_config(disable=True)

        versions = [p._version for p in pipe.transformer.parameters()]
        banks = load_mayradai_banks(pipe.transformer, LORA_WEIGHTS_DIR)
        model_load_vram_gb = round(torch.cuda.memory_allocated() / (2 ** 30), 3)
        print(f"=== Loaded Mayradai LoRAs ({len(banks[0])}, {len(banks[1])} projections) | VRAM={model_load_vram_gb} GiB ===", flush=True)

        enc = FrozenMultiLevelFaceIDEncoder(ANTELOPE)
        w600k = _load_w600k(W600)

        # Precompute original R0 HD Source embeddings
        src_refs = {}
        for sp in specs:
            pid = sp["pair_id"]
            s_np = np.asarray(Image.open(sp["source_rgb"]["path"]).convert("RGB"))
            s112 = enc.face_align.norm_crop(s_np[:, :, ::-1].copy(), landmark=np.asarray(sp["source_landmarks5"], np.float32), image_size=112)
            gs, _ = enc.encode_aligned_bgr(s112)
            ws = w600k(s112)
            src_refs[pid] = (gs, ws)

        for sp, arm, arm_dir in jobs:
            pid = sp["pair_id"]
            code = arm["code"]
            base_code = arm["base_arm"]
            cache_p = HR_EXP_ROOT / "cache" / f"{pid}__{base_code}.pt"
            assert cache_p.is_file(), f"Missing locked cache: {cache_p}"

            pair_cpu = torch.load(cache_p, map_location="cpu", weights_only=False)
            audit = pair_cpu.pop("audit")
            pair_dev = {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in pair_cpu.items()}

            tgt_hw = tuple(sp["target_rgb"]["hw"])
            out_can = build_canvas(tgt_hw, arm["canvas_mode"])
            th, tw = out_can.token_hw
            dtype = pair_dev["prompt_embeds"].dtype

            torch.cuda.reset_peak_memory_stats()
            generator = torch.Generator(device="cuda").manual_seed(args.seed)
            noise = torch.randn((1, 1, 64, th, tw), device="cuda", dtype=dtype, generator=generator)
            noise_sha = bytes_sha256(noise.float().cpu().numpy())
            latent = pipe._pack_latents(noise, 1, 64, th, tw)

            # Verify exact initial noise match against locked baseline JSON
            base_folder = {"A": "1_输入512输出512", "E": "5_输入1024输出1024", "D": "4_原图输入原图输出"}[base_code]
            base_rec = json.loads((HR_EXP_ROOT / "output" / base_folder / f"{pid}.json").read_text(encoding="utf8"))
            assert noise_sha == base_rec["noise_sha256"], f"Initial noise SHA mismatch vs baseline {base_code} for {pid}"

            sched = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config)
            cfg = sched.config
            mu = calculate_shift(
                th * tw,
                cfg.get("base_image_seq_len", 256),
                cfg.get("max_image_seq_len", 4096),
                cfg.get("base_shift", 0.5),
                cfg.get("max_shift", 1.15),
            )
            ts, _ = retrieve_timesteps(sched, 40, "cuda", sigmas=np.linspace(1.0, 1.0 / 40, 40), mu=mu)
            sched.set_begin_index(0)

            scales = (arm["quality_scale"], arm["id_scale"])
            t0 = time.monotonic()
            with inject_lora(pipe.transformer, banks, scales) as (calls, energy):
                for t in ts:
                    sigma = float(t) / 1000.0
                    values = reference_inputs(pair_dev, latent, latent.new_tensor([sigma]))
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        vel = pipe.transformer(**values)[0][:, -th * tw :]
                    latent = sched.step(vel, t, latent, return_dict=False)[0].to(dtype)
            torch.cuda.synchronize()
            t_denoise = time.monotonic() - t0

            # Strict LoRA execution & immutability assertions (matching mayradai_sweep.py!)
            deltas = {k: float(v.item()) for k, v in energy.items()}
            if any(scales):
                assert len(calls) == 176 and min(calls.values()) >= 40, f"LoRA inactive: len={len(calls)}"
                assert all(0.0 < v < float("inf") for v in deltas.values()), "Zero or non-finite LoRA delta"
            assert versions == [p._version for p in pipe.transformer.parameters()], "Base transformer weights mutated!"

            t1 = time.monotonic()
            pixels = decode_qwen64(pipe, latent, out_can.canvas_hw)
            torch.cuda.synchronize()
            t_vae_dec = time.monotonic() - t1

            peak_alloc = round(torch.cuda.max_memory_allocated() / (2 ** 30), 3)
            peak_res = round(torch.cuda.max_memory_reserved() / (2 ** 30), 3)

            padded_pil = Image.fromarray((pixels[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy())
            x0, y0, x1, y1 = out_can.valid_rect
            final_pil = padded_pil.crop((x0, y0, x1, y1))

            padded_p = arm_dir / f"{pid}_padded.png"
            final_p = arm_dir / f"{pid}.png"
            padded_pil.save(padded_p)
            final_pil.save(final_p)

            # Map target GT box & lm5 onto unpadded output resolution
            oh, ow = tgt_hw
            fw_out, fh_out = final_pil.size
            sx, sy = fw_out / float(ow), fh_out / float(oh)
            tbox_cur = [
                sp["target_bbox_xyxy"][0] * sx,
                sp["target_bbox_xyxy"][1] * sy,
                sp["target_bbox_xyxy"][2] * sx,
                sp["target_bbox_xyxy"][3] * sy,
            ]
            tlm_cur = np.asarray(sp["target_landmarks5"], dtype=np.float32) * np.array([sx, sy], dtype=np.float32)
            gs, ws = src_refs[pid]
            roi_dir = out_root / "output/人脸ROI" / arm["folder"]
            face_eval = eval_face_on_rgb(enc, w600k, final_pil, tbox_cur, tlm_cur, gs, ws, roi_dir, pid)

            # Compute pixel MAE vs corresponding no-LoRA baseline (unpadded)
            base_im = Image.open(HR_EXP_ROOT / "output" / base_folder / f"{pid}.png").convert("RGB")
            mae_vs_base = float(np.abs(np.asarray(final_pil, np.float32) - np.asarray(base_im, np.float32)).mean())

            record = {
                "pair_id": pid,
                "tags": sp["tags"],
                "arm": arm,
                "seed": args.seed,
                "steps": 40,
                "noise_sha256": noise_sha,
                "noise_exact_match_baseline": True,
                "cache_path": str(cache_p),
                "lora_calls_count": len(calls),
                "lora_min_calls": min(calls.values()) if calls else 0,
                "lora_first_step_delta_mean": round(float(np.mean(list(deltas.values()))), 5) if deltas else 0.0,
                "lora_first_step_delta_max": round(float(np.max(list(deltas.values()))), 5) if deltas else 0.0,
                "pixel_mae_255_vs_baseline": round(mae_vs_base, 3),
                "padded_image_path": str(padded_p),
                "padded_sha256": sha256_file(padded_p),
                "final_image_path": str(final_p),
                "final_sha256": sha256_file(final_p),
                "decoded_canvas_hw": list(out_can.canvas_hw),
                "final_unpadded_hw": [final_pil.height, final_pil.width],
                "target_token_hw": [th, tw],
                "target_tokens": th * tw,
                "target_face_tokens": compute_face_token_count(out_can, sp["target_bbox_xyxy"]),
                "resources": {
                    "model_load_vram_gib": model_load_vram_gb,
                    "peak_allocated_gib": peak_alloc,
                    "peak_reserved_gib": peak_res,
                    "transformer_denoise_sec": round(t_denoise, 3),
                    "vae_decode_sec": round(t_vae_dec, 3),
                    "total_sec": round(audit["vlm_encode_sec"] + audit["vae_encode_sec"] + t_denoise + t_vae_dec, 3),
                    "sec_per_step": round(t_denoise / 40.0, 3),
                },
                "face": face_eval,
            }
            write_json(arm_dir / f"{pid}.json", record)
            ws_s = f"{face_eval['w600k']:.4f}" if face_eval["w600k"] is not None else "None"
            gs_s = f"{face_eval['glint']:.4f}" if face_eval["glint"] is not None else "None"
            lap_s = f"{face_eval['sharpness_std256']['laplacian_var']:.1f}" if face_eval["sharpness_std256"] else "None"
            print(
                f"[{code}] {pid} Q={arm['quality_scale']} ID={arm['id_scale']} out={record['final_unpadded_hw']} "
                f"w600k={ws_s} glint={gs_s} lap256={lap_s} mae={mae_vs_base:.2f} peakVRAM={peak_alloc:.2f}GiB t={t_denoise:.1f}s",
                flush=True,
            )
            del pair_dev
            torch.cuda.empty_cache()

        pipe.transformer.to("cpu")
        pipe.vae.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()

    if args.run_sdpose:
        gt_src = HR_EXP_ROOT / "output/metrics/sdpose_gt_targets.json"
        gt_dst = out_root / "output/metrics/sdpose_gt_targets.json"
        if not gt_dst.is_file():
            gt_dst.write_text(gt_src.read_text(encoding="utf8"), encoding="utf8")
        env = os.environ.copy()
        env["CUDA_HOME"] = "/home/shangguanrz/nihaochen/envs/qwen21"
        hr_pose_py = HR_SCRIPTS_DIR / "hr_pose.py"
        for code in args.arms:
            arm_dir = out_root / "output" / ARM_BY_CODE[code]["folder"]
            subprocess.run(
                [str(SDPOSE_PYTHON), str(hr_pose_py), str(out_root), "--arm-dir", str(arm_dir)],
                check=True,
                env=env,
            )

    print(f"=== LORA RUN COMPLETE ({args.arms}) ===", flush=True)


if __name__ == "__main__":
    main()
