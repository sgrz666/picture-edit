#!/usr/bin/env python3
"""Stage 2: Direct Source-vs-Pasteback audit + Qwen-Image-2.1 4-arm inference (K1..K4) + SDPose eval.

Arms (all zero-Adapter, pure frozen Qwen-Image-2.1, 40-step ODE, seed=42, bfloat16):
  K1: 1_512三图Kandinsky超分人脸    (single_3ref_face: [Src_512, SR_Face, Pose_512] + ID-preserve prompt)
  K2: 2_1024三图Kandinsky超分人脸   (single_3ref_face: [Src_1024, SR_Face, Pose_1024] + ID-preserve prompt)
  K3: 3_1024原框SR贴回              (single_2ref: [Src_1024_SR_samebox, Pose_1024] + orig prompt)
  K4: 4_1024局部放大SR贴回          (single_2ref: [Src_1024_SR_magnified, Pose_1024_magnified] + orig prompt)
      -> evaluates BOTH K4_raw (direct enlarged generation) and K4_shrunk (face scaled back onto Base-1024 canvas)

Runs in qwen21 env:
  CUDA_VISIBLE_DEVICES=0 /home/shangguanrz/nihaochen/envs/qwen21/bin/python sr_stage2_qwen_eval.py
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image
import torch

sys.path.insert(0, "/home/shangguanrz/project/pic-edit")
HR_SCRIPTS_DIR = Path(
    "/home/shangguanrz/project/pic-edit/experiments/原生Qwen高分辨率姿态编辑与人脸身份保持-20261221/scripts"
)
# Fall back to /data copy if synced only there
if not HR_SCRIPTS_DIR.is_dir():
    HR_SCRIPTS_DIR = Path(
        "/data/shangguanrz/pic-edit-experiments/one/原生Qwen高分辨率姿态编辑与人脸身份保持-20261221/scripts"
    )
sys.path.insert(0, str(HR_SCRIPTS_DIR))

from hr_config import (  # noqa: E402
    EXPECTED_QWEN_FP,
    QWEN_MODEL_DIR,
    V2_TRAIN_V1_DIR,
    build_canvas,
    sha256_file,
)
from hr_metrics import (  # noqa: E402
    OptionalLPIPS,
    align_crop_direct,
    psnr_ssim_pair,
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

HR_EXP_ROOT = Path(
    "/data/shangguanrz/pic-edit-experiments/one/原生Qwen高分辨率姿态编辑与人脸身份保持-20261221"
)
DEFAULT_OUT_ROOT = Path(
    "/data/shangguanrz/pic-edit-experiments/one/原生Qwen人脸Kandinsky超分三图与局部放大贴回先导实验-20261221"
)

PROMPT_2REF = (
    "Change the person's pose to match <image2>. "
    "Preserve the identity, face, clothing and background in <image1>."
)
PROMPT_3REF_ID = (
    "Change the person's pose to match <image3>. "
    "Preserve the identity, clothing, hairstyle, and background in <image1>. "
    "Strictly preserve the exact facial identity, eye shape, nose, mouth, skin details, "
    "and fine facial features of the person shown in the high-resolution close-up face <image2>, "
    "while naturally adapting head orientation and expression to match <image3>."
)

ARMS = [
    {
        "code": "K1",
        "folder": "1_512三图Kandinsky超分人脸",
        "label": "K1: 512 三图 + Kandinsky SR 人脸特写",
        "profile": "single_3ref_face",
        "canvas_mode": "512",
        "prompt": PROMPT_3REF_ID,
    },
    {
        "code": "K2",
        "folder": "2_1024三图Kandinsky超分人脸",
        "label": "K2: 1024 三图 + Kandinsky SR 人脸特写",
        "profile": "single_3ref_face",
        "canvas_mode": "1024",
        "prompt": PROMPT_3REF_ID,
    },
    {
        "code": "K3",
        "folder": "3_1024原框SR贴回",
        "label": "K3: 1024 原框 Kandinsky SR 贴回（2图）",
        "profile": "single_2ref",
        "canvas_mode": "1024",
        "prompt": PROMPT_2REF,
    },
    {
        "code": "K4",
        "folder": "4_1024局部放大SR贴回",
        "label": "K4: 1024 局部放大 SR 贴回 + 骨架同倍率放大（2图）",
        "profile": "single_2ref",
        "canvas_mode": "1024",
        "prompt": PROMPT_2REF,
    },
]
ARM_BY_CODE = {a["code"]: a for a in ARMS}


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def bytes_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def text_sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf8")).hexdigest()


def cosine_alpha_rect(cw: int, ch: int, feather_frac: float = 0.16) -> np.ndarray:
    fx = max(2, int(round(cw * feather_frac)))
    fy = max(2, int(round(ch * feather_frac)))
    ax = np.ones(cw, dtype=np.float32)
    if fx * 2 < cw:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fx, dtype=np.float32)))
        ax[:fx] = ramp
        ax[-fx:] = ramp[::-1]
    ay = np.ones(ch, dtype=np.float32)
    if fy * 2 < ch:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fy, dtype=np.float32)))
        ay[:fy] = ramp
        ay[-fy:] = ramp[::-1]
    return (ay[:, None] * ax[None, :])[..., None]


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


def compute_face_tokens_in_canvas(box_in_canvas_xyxy, token_hw) -> int:
    x1, y1, x2, y2 = [float(v) for v in box_in_canvas_xyxy]
    tx1 = max(0, int(math.floor(x1 / 16.0)))
    ty1 = max(0, int(math.floor(y1 / 16.0)))
    tx2 = min(token_hw[1], int(math.ceil(x2 / 16.0)))
    ty2 = min(token_hw[0], int(math.ceil(y2 / 16.0)))
    return max(0, tx2 - tx1) * max(0, ty2 - ty1)


def run_pasteback_audit(out_root: Path, specs: list[dict], sr_manifest: dict, enc, w600k) -> dict:
    """Compare original Source vs Kandinsky SR x2 crop vs Native same-box paste-back vs 1024 orig/samebox/magnified."""
    lpips_fn = OptionalLPIPS(device="cuda")
    audit_dir = out_root / "output/贴回对比"
    audit_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    for sp in specs:
        pid = sp["pair_id"]
        sr_rec = sr_manifest["pairs"][pid]
        files = sr_rec["files"]

        orig_src = Image.open(sp["source_rgb"]["path"]).convert("RGB")
        orig_np = np.asarray(orig_src)
        lm5_orig = np.asarray(sp["source_landmarks5"], dtype=np.float32)
        box_orig = sp["source_bbox_xyxy"]
        crop_box = sr_rec["crop_box_native"]

        # Reference R0 source identity
        s112_bgr = enc.face_align.norm_crop(orig_np[:, :, ::-1].copy(), landmark=lm5_orig, image_size=112)
        gs, _ = enc.encode_aligned_bgr(s112_bgr)
        ws = w600k(s112_bgr)

        # Save aligned256 & raw ROI of original source for comparison
        orig_a256 = align_crop_direct(orig_np, lm5_orig, size=256)
        orig_a256_np = np.asarray(orig_a256)
        orig_raw = raw_box_crop(orig_np, box_orig, pad_scale=1.45)
        pdir = audit_dir / pid
        pdir.mkdir(parents=True, exist_ok=True)
        orig_a256.save(pdir / "orig_source_aligned256.png")
        orig_raw.save(pdir / "orig_source_raw.png")

        # Variants to compare against original Source
        variants_cfg = [
            ("orig_source", orig_src, box_orig, lm5_orig),
            ("sr_face_x2_c0", Image.open(files["sr_face_x2_c0"]["path"]).convert("RGB"), None, None),
            ("pasteback_native_samebox", Image.open(files["source_sr_pasteback_native"]["path"]).convert("RGB"), box_orig, lm5_orig),
            ("source_1024_orig", Image.open(files["source_1024_orig"]["path"]).convert("RGB"), sr_rec["src_face_box_1024"], None),
            ("source_1024_sr_samebox", Image.open(files["source_1024_sr_samebox"]["path"]).convert("RGB"), sr_rec["src_face_box_1024"], None),
            ("source_1024_sr_magnified", Image.open(files["source_1024_sr_magnified"]["path"]).convert("RGB"), sr_rec["src_mag_face_box_1024"], None),
        ]

        per_var = {}
        for vname, vim, vbox, vlm in variants_cfg:
            vnp = np.asarray(vim)
            dets = enc.detect_faces(vim)
            if vbox is not None:
                face = select(dets, vbox)
            else:
                face = max(dets, key=lambda d: (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])) if dets else None
            entry = {
                "image_wh": [vim.width, vim.height],
                "detected": face is not None,
                "glint_vs_orig": None,
                "w600k_vs_orig": None,
                "face_w_px": None,
                "lap256": None,
                "ten256": None,
                "psnr_a256_vs_orig": None,
                "ssim_a256_vs_orig": None,
                "lpips_a256_vs_orig": None,
            }
            if face is not None:
                flm = np.asarray(face["landmarks5"], dtype=np.float32)
                fbox = [float(x) for x in face["box"]]
                f112 = enc.face_align.norm_crop(vnp[:, :, ::-1].copy(), landmark=flm, image_size=112)
                g, _ = enc.encode_aligned_bgr(f112)
                wv = w600k(f112)
                a256 = align_crop_direct(vnp, flm, size=256)
                raw_c = raw_box_crop(vnp, fbox, pad_scale=1.45)
                a256_p = pdir / f"{vname}_aligned256.png"
                raw_p = pdir / f"{vname}_raw.png"
                a256.save(a256_p)
                raw_c.save(raw_p)
                sm = sharpness_metrics(a256)
                psnr, ssim = psnr_ssim_pair(orig_a256_np, np.asarray(a256))
                lp = lpips_fn.score(orig_a256_np, np.asarray(a256))
                entry.update(
                    glint_vs_orig=round(float(g @ gs), 5),
                    w600k_vs_orig=round(float(wv @ ws), 5),
                    face_w_px=round(fbox[2] - fbox[0], 2),
                    lap256=round(sm["laplacian_var"], 2),
                    ten256=round(sm["tenengrad"], 1),
                    psnr_a256_vs_orig=round(psnr, 3) if psnr is not None else None,
                    ssim_a256_vs_orig=round(ssim, 4),
                    lpips_a256_vs_orig=round(lp, 4) if lp is not None else None,
                    roi_aligned256=str(a256_p),
                    roi_raw=str(raw_p),
                )
            per_var[vname] = entry

        # Full-image & crop-box pixel delta between original native Source and native same-box paste-back
        pb_np = np.asarray(Image.open(files["source_sr_pasteback_native"]["path"]).convert("RGB"), dtype=np.float32)
        diff_full = np.abs(pb_np - orig_np.astype(np.float32))
        x1, y1, x2, y2 = crop_box
        mask_out = np.ones((orig_np.shape[0], orig_np.shape[1]), dtype=bool)
        mask_out[y1:y2, x1:x2] = False
        outside_max_diff = float(diff_full[mask_out].max()) if mask_out.any() else 0.0
        inside_mae = float(diff_full[y1:y2, x1:x2].mean())

        results[pid] = {
            "pair_id": pid,
            "tags": sp["tags"],
            "zoom_factor": sr_rec["zoom_factor"],
            "native_pasteback_outside_box_max_diff": round(outside_max_diff, 4),
            "native_pasteback_inside_box_mae_255": round(inside_mae, 3),
            "variants": per_var,
        }
        pb = per_var["pasteback_native_samebox"]
        s0 = per_var["orig_source"]
        s1024 = per_var["source_1024_orig"]
        smag = per_var["source_1024_sr_magnified"]
        print(
            f"[PASTEBACK AUDIT] {pid} | orig lap={s0['lap256']} | pb_native w600k={pb['w600k_vs_orig']} glint={pb['glint_vs_orig']} "
            f"lap={pb['lap256']} outside_diff={outside_max_diff} | 1024_orig w600k={s1024['w600k_vs_orig']} lap={s1024['lap256']} "
            f"| 1024_mag w600k={smag['w600k_vs_orig']} lap={smag['lap256']} faceW={smag['face_w_px']}",
            flush=True,
        )

    write_json(out_root / "output/metrics/pasteback_source_audit.json", results)
    del lpips_fn
    gc.collect()
    torch.cuda.empty_cache()
    return results


@torch.no_grad()
def run_qwen_arms(out_root: Path, specs: list[dict], sr_manifest: dict, arm_codes: list[str], enc, w600k, seed: int = 42, force: bool = False):
    from diffusers import FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_shift, retrieve_timesteps

    cache_dir = out_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Verify locked Qwen fingerprint
    fp_log = Path(
        "/data/shangguanrz/pic-edit-experiments/one/单人面部身份V2静态注入微调-20261219/20261219T1643Z/logs/fingerprint.log"
    )
    actual_fp = fp_log.read_text().strip() if fp_log.is_file() else None
    assert actual_fp == EXPECTED_QWEN_FP, f"Qwen fingerprint mismatch: {actual_fp}"

    # Determine pending jobs
    jobs = []
    for code in arm_codes:
        arm = ARM_BY_CODE[code]
        arm_dir = out_root / "output" / arm["folder"]
        arm_dir.mkdir(parents=True, exist_ok=True)
        for sp in specs:
            rec_p = arm_dir / f"{sp['pair_id']}.json"
            if rec_p.is_file() and not force:
                continue
            jobs.append((sp, arm, arm_dir))

    if not jobs:
        print("All requested K1-K4 jobs already done.", flush=True)
        return

    print(f"=== Loading Qwen-Image-2.1 on CPU -> phase-staged GPU (pending jobs={len(jobs)}) ===", flush=True)
    pipe = QwenImage21Pipeline.from_pretrained(str(QWEN_MODEL_DIR), dtype=torch.bfloat16, local_files_only=True)
    pipe.text_encoder.requires_grad_(False).eval()
    pipe.transformer.requires_grad_(False).eval()
    pipe.vae.requires_grad_(False).eval()
    pipe.set_progress_bar_config(disable=True)

    # --- Phase A: VLM + VAE Encode ---
    need_encode = [(sp, arm, ad) for (sp, arm, ad) in jobs if not (cache_dir / f"{sp['pair_id']}__{arm['code']}.pt").is_file() or force]
    if need_encode:
        pipe.text_encoder.to("cuda")
        pipe.vae.to("cuda")
        print(f"=== Phase A: Encoding {len(need_encode)} condition bundles ===", flush=True)
        for sp, arm, _ in need_encode:
            pid = sp["pair_id"]
            code = arm["code"]
            sr_rec = sr_manifest["pairs"][pid]
            files = sr_rec["files"]

            src_hw = tuple(sp["source_rgb"]["hw"])
            tgt_hw = tuple(sp["target_rgb"]["hw"])
            src_can = build_canvas(src_hw, arm["canvas_mode"])
            pose_can = build_canvas(tgt_hw, arm["canvas_mode"])
            out_can = build_canvas(tgt_hw, arm["canvas_mode"])

            if code in ("K1", "K2"):
                src_pil = src_can.image(Image.open(sp["source_rgb"]["path"]).convert("RGB"), fill=(128, 128, 128))
                sr_ref_pil = Image.open(files["sr_face_ref"]["path"]).convert("RGB")
                pose_pil = pose_can.image(Image.open(sp["raw_skeleton"]["path"]).convert("RGB"), fill=(0, 0, 0))
                images = [src_pil, sr_ref_pil, pose_pil]
                roles = ["source", "source_face", "target_pose"]
                ref_shas = [sp["source_rgb"]["sha256"], files["sr_face_ref"]["sha256"], sp["raw_skeleton"]["sha256"]]
            elif code == "K3":
                src_pil = Image.open(files["source_1024_sr_samebox"]["path"]).convert("RGB")
                pose_pil = Image.open(files["pose_1024_orig"]["path"]).convert("RGB")
                images = [src_pil, pose_pil]
                roles = ["source", "target_pose"]
                ref_shas = [files["source_1024_sr_samebox"]["sha256"], files["pose_1024_orig"]["sha256"]]
            elif code == "K4":
                src_pil = Image.open(files["source_1024_sr_magnified"]["path"]).convert("RGB")
                pose_pil = Image.open(files["pose_1024_magnified"]["path"]).convert("RGB")
                images = [src_pil, pose_pil]
                roles = ["source", "target_pose"]
                ref_shas = [files["source_1024_sr_magnified"]["sha256"], files["pose_1024_magnified"]["sha256"]]
            else:
                raise ValueError(code)

            # Hook VLM processor for grid/token telemetry
            vlm_probe = {}
            orig_proc = pipe.processor

            class _ProcProxy:
                def __init__(self, inner):
                    self._inner = inner

                def __call__(self, *p_args, **p_kwargs):
                    res = self._inner(*p_args, **p_kwargs)
                    if hasattr(res, "image_grid_thw") and res.image_grid_thw is not None:
                        vlm_probe["image_grid_thw"] = res.image_grid_thw.detach().cpu().tolist()
                    if hasattr(res, "pixel_values") and res.pixel_values is not None:
                        vlm_probe["pixel_values_shape"] = list(res.pixel_values.shape)
                    return res

                def __getattr__(self, name):
                    return getattr(self._inner, name)

            t_vlm0 = time.monotonic()
            pipe.processor = _ProcProxy(orig_proc)
            try:
                embeds, mask, image_mask = pipe.encode_prompt(arm["prompt"], image=images, device="cuda")
            finally:
                pipe.processor = orig_proc
            t_vlm = time.monotonic() - t_vlm0
            if mask is None:
                mask = torch.ones(embeds.shape[:2], device="cuda", dtype=torch.bool)

            t_vae0 = time.monotonic()
            refs = []
            ref_hws = []
            for im in images:
                assert im.width % 32 == 0 and im.height % 32 == 0, f"Image not 32-multiple: {im.size}"
                val = pipe.image_processor.preprocess(im.convert("RGBA"), width=im.width, height=im.height)
                val = val.unsqueeze(2).to(device="cuda", dtype=pipe.vae.dtype)
                lat = pipe._encode_vae_image(val, torch.Generator(device="cuda").manual_seed(0))
                refs.append(lat.flatten(3).squeeze(2).transpose(1, 2).cpu().contiguous())
                ref_hws.append((im.height // 16, im.width // 16))
            t_vae_enc = time.monotonic() - t_vae0

            th, tw = out_can.token_hw
            pair_dict = dict(
                qwen_condition_profile=arm["profile"],
                reference_latents=torch.cat(refs, 1),
                reference_token_hws=ref_hws,
                reference_roles=roles,
                source_latent=refs[0],
                reference_sha256s=ref_shas,
                source_token_hw=ref_hws[0],
                target_token_hw=(th, tw),
                prompt_embeds=embeds.cpu().contiguous(),
                prompt_mask=mask.cpu().bool(),
                img_mask=torch.cat((image_mask.cpu().bool(), torch.ones(1, th * tw // 4, dtype=torch.bool)), 1),
                prompt_sha256=text_sha(arm["prompt"]),
                audit={
                    "ref_whs": [[im.width, im.height] for im in images],
                    "out_canvas_wh": [out_can.canvas_hw[1], out_can.canvas_hw[0]],
                    "vlm_processor": vlm_probe,
                    "vlm_image_pad_tokens": int(image_mask.sum().item()),
                    "ref_latent_tokens": [int(r.shape[1]) for r in refs],
                    "vlm_encode_sec": round(t_vlm, 3),
                    "vae_encode_sec": round(t_vae_enc, 3),
                },
            )
            torch.save(pair_dict, cache_dir / f"{pid}__{code}.pt")
            print(
                f"  [ENC {pid}__{code}] refs={[im.size for im in images]} vlm_tok={int(image_mask.sum().item())} "
                f"lat_toks={[int(r.shape[1]) for r in refs]} t_vlm={t_vlm:.2f}s t_vae={t_vae_enc:.2f}s",
                flush=True,
            )

        pipe.text_encoder.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()

    # --- Phase B: 40-step ODE Denoising ---
    torch.cuda.reset_peak_memory_stats()
    pipe.transformer.to("cuda")
    pipe.vae.to("cuda")
    model_load_vram_gb = round(torch.cuda.memory_allocated() / (2 ** 30), 3)
    print(f"=== Phase B: Transformer+VAE loaded ({model_load_vram_gb} GiB); running {len(jobs)} jobs ===", flush=True)

    # Precompute R0 HD source embeddings (ALWAYS original un-SR'd Source!)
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
        sr_rec = sr_manifest["pairs"][pid]
        pair_cpu = torch.load(cache_dir / f"{pid}__{code}.pt", map_location="cpu", weights_only=False)
        audit = pair_cpu.pop("audit")
        pair_dev = {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in pair_cpu.items()}

        tgt_hw = tuple(sp["target_rgb"]["hw"])
        out_can = build_canvas(tgt_hw, arm["canvas_mode"])
        th, tw = out_can.token_hw
        dtype = pair_dev["prompt_embeds"].dtype

        torch.cuda.reset_peak_memory_stats()
        generator = torch.Generator(device="cuda").manual_seed(seed)
        noise = torch.randn((1, 1, 64, th, tw), device="cuda", dtype=dtype, generator=generator)
        noise_sha = bytes_sha256(noise.float().cpu().numpy())
        latent = pipe._pack_latents(noise, 1, 64, th, tw)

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

        t0 = time.monotonic()
        for t in ts:
            sigma = float(t) / 1000.0
            values = reference_inputs(pair_dev, latent, latent.new_tensor([sigma]))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                vel = pipe.transformer(**values)[0][:, -th * tw :]
            latent = sched.step(vel, t, latent, return_dict=False)[0].to(dtype)
        torch.cuda.synchronize()
        t_denoise = time.monotonic() - t0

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

        gs, ws = src_refs[pid]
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
        roi_dir = out_root / "output/人脸ROI" / arm["folder"]

        extra_shrunk = None
        if code != "K4":
            face_eval = eval_face_on_rgb(enc, w600k, final_pil, tbox_cur, tlm_cur, gs, ws, roi_dir, pid)
            tgt_face_box_canvas = [
                sp["target_bbox_xyxy"][0] * out_can.scale_xy[0] + out_can.offset_xy[0],
                sp["target_bbox_xyxy"][1] * out_can.scale_xy[1] + out_can.offset_xy[1],
                sp["target_bbox_xyxy"][2] * out_can.scale_xy[0] + out_can.offset_xy[0],
                sp["target_bbox_xyxy"][3] * out_can.scale_xy[1] + out_can.offset_xy[1],
            ]
            tgt_face_tokens = compute_face_tokens_in_canvas(tgt_face_box_canvas, (th, tw))
        else:
            # K4: evaluate raw enlarged output on magnified target face coordinates!
            pm = sr_rec["pose_mag_info"]
            asx, asy, atx, aty = pm["affine_sx_sy_tx_ty"]
            # Map canvas coords -> unpadded final_pil coords by subtracting valid_rect offset (x0, y0)
            mfb_c = pm["mag_face_box_1024"]
            mfb_unpad = [mfb_c[0] - x0, mfb_c[1] - y0, mfb_c[2] - x0, mfb_c[3] - y0]
            # Map target_landmarks5 -> 1024 canvas -> magnified 1024 canvas -> unpadded
            tlm_c = np.asarray(sp["target_landmarks5"], dtype=np.float32) * np.array(out_can.scale_xy, np.float32) + np.array(out_can.offset_xy, np.float32)
            tlm_mag_unpad = np.stack([tlm_c[:, 0] * asx + atx - x0, tlm_c[:, 1] * asy + aty - y0], axis=1)
            face_eval = eval_face_on_rgb(enc, w600k, final_pil, mfb_unpad, tlm_mag_unpad, gs, ws, roi_dir, pid)
            tgt_face_tokens = compute_face_tokens_in_canvas(mfb_c, (th, tw))

            # Also build shrunk-back-to-normal-proportion image: shrink magnified head patch back onto Base-1024 (E) full image
            base1024_p = HR_EXP_ROOT / "output/5_输入1024输出1024" / f"{pid}.png"
            if base1024_p.is_file():
                base_e = Image.open(base1024_p).convert("RGB")
                # Work in padded 1024 canvas space so coordinates match 1:1
                mb = pm["mag_head_box_1024"]
                ob = pm["orig_head_crop_box_1024"]
                gen_head_patch = padded_pil.crop(tuple(mb))
                ow_h, oh_h = ob[2] - ob[0], ob[3] - ob[1]
                shrunk_patch = gen_head_patch.resize((ow_h, oh_h), Image.Resampling.LANCZOS)
                base_e_padded_p = HR_EXP_ROOT / "output/5_输入1024输出1024" / f"{pid}_padded.png"
                base_canvas = Image.open(base_e_padded_p).convert("RGB") if base_e_padded_p.is_file() else out_can.image(base_e)
                base_np = np.asarray(base_canvas, dtype=np.float32).copy()
                alpha = cosine_alpha_rect(ow_h, oh_h, feather_frac=0.18)
                base_np[ob[1]:ob[3], ob[0]:ob[2]] = alpha * np.asarray(shrunk_patch, dtype=np.float32) + (1.0 - alpha) * base_np[ob[1]:ob[3], ob[0]:ob[2]]
                shrunk_padded = Image.fromarray(np.clip(np.round(base_np), 0, 255).astype(np.uint8), mode="RGB")
                shrunk_final = shrunk_padded.crop((x0, y0, x1, y1))
                shrunk_dir = out_root / "output/4b_1024局部放大SR贴回_缩回还原"
                shrunk_dir.mkdir(parents=True, exist_ok=True)
                shrunk_p = shrunk_dir / f"{pid}.png"
                shrunk_final.save(shrunk_p)
                roi_shrunk_dir = out_root / "output/人脸ROI/4b_1024局部放大SR贴回_缩回还原"
                extra_shrunk = {
                    "final_image_path": str(shrunk_p),
                    "face": eval_face_on_rgb(enc, w600k, shrunk_final, tbox_cur, tlm_cur, gs, ws, roi_shrunk_dir, pid),
                }

        joint_seq_len = int(pair_dev["reference_latents"].shape[1] + th * tw + pair_dev["prompt_embeds"].shape[1])
        record = {
            "pair_id": pid,
            "tags": sp["tags"],
            "arm": arm,
            "seed": seed,
            "steps": 40,
            "noise_sha256": noise_sha,
            "padded_image_path": str(padded_p),
            "padded_sha256": sha256_file(padded_p),
            "final_image_path": str(final_p),
            "final_sha256": sha256_file(final_p),
            "decoded_canvas_hw": list(out_can.canvas_hw),
            "final_unpadded_hw": [final_pil.height, final_pil.width],
            "target_token_hw": [th, tw],
            "target_tokens": th * tw,
            "target_face_tokens": tgt_face_tokens,
            "joint_transformer_seq_len": joint_seq_len,
            "audit": audit,
            "resources": {
                "model_load_vram_gib": model_load_vram_gb,
                "peak_allocated_gib": peak_alloc,
                "peak_reserved_gib": peak_res,
                "vlm_encode_sec": audit["vlm_encode_sec"],
                "vae_encode_sec": audit["vae_encode_sec"],
                "transformer_denoise_sec": round(t_denoise, 3),
                "vae_decode_sec": round(t_vae_dec, 3),
                "total_sec": round(audit["vlm_encode_sec"] + audit["vae_encode_sec"] + t_denoise + t_vae_dec, 3),
                "sec_per_step": round(t_denoise / 40.0, 3),
            },
            "face": face_eval,
            "k4_shrunk_restored": extra_shrunk,
        }
        write_json(arm_dir / f"{pid}.json", record)
        ws_str = f"{face_eval['w600k']:.4f}" if face_eval["w600k"] is not None else "None"
        gs_str = f"{face_eval['glint']:.4f}" if face_eval["glint"] is not None else "None"
        lap_str = f"{face_eval['sharpness_std256']['laplacian_var']:.1f}" if face_eval["sharpness_std256"] else "None"
        print(
            f"[{code}] {pid} out={record['final_unpadded_hw']} faceW={face_eval['face_w_px']}px tok={tgt_face_tokens} "
            f"w600k={ws_str} glint={gs_str} lap256={lap_str} peakVRAM={peak_alloc:.2f}GiB t={t_denoise:.1f}s",
            flush=True,
        )
        del pair_dev
        torch.cuda.empty_cache()

    # Offload Qwen before running official SDPose-Wholebody + YOLO11x evaluation
    pipe.transformer.to("cpu")
    pipe.vae.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()

    # Run official SDPose evaluation against locked GT skeletons from HR_EXP_ROOT
    env = os.environ.copy()
    env["CUDA_HOME"] = "/home/shangguanrz/nihaochen/envs/qwen21"
    # Copy locked sdpose_gt_targets.json & samples.json reference so hr_pose.py works cleanly on out_root
    gt_src = HR_EXP_ROOT / "output/metrics/sdpose_gt_targets.json"
    gt_dst = out_root / "output/metrics/sdpose_gt_targets.json"
    gt_dst.parent.mkdir(parents=True, exist_ok=True)
    if not gt_dst.is_file():
        gt_dst.write_text(gt_src.read_text(encoding="utf8"), encoding="utf8")
    # Write a compatible samples.json with val_16=pilot6, special_test6=[]
    write_json(out_root / "data/samples.json", {"val_16": specs, "special_test6": []})

    hr_pose_py = HR_SCRIPTS_DIR / "hr_pose.py"
    for code in arm_codes:
        arm_dir = out_root / "output" / ARM_BY_CODE[code]["folder"]
        subprocess.run(
            [str(SDPOSE_PYTHON), str(hr_pose_py), str(out_root), "--arm-dir", str(arm_dir)],
            check=True,
            env=env,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--arms", nargs="*", default=["K1", "K2", "K3", "K4"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-pasteback-audit", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    specs = json.loads((args.out_root / "data/pilot6_samples.json").read_text(encoding="utf8"))
    sr_manifest = json.loads((args.out_root / "data/sr_manifest.json").read_text(encoding="utf8"))

    enc = FrozenMultiLevelFaceIDEncoder(ANTELOPE)
    w600k = _load_w600k(W600)

    if not args.skip_pasteback_audit:
        run_pasteback_audit(args.out_root, specs, sr_manifest, enc, w600k)

    run_qwen_arms(args.out_root, specs, sr_manifest, args.arms, enc, w600k, seed=args.seed, force=args.force)
    print("=== STAGE 2 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
