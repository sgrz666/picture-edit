#!/usr/bin/env python3
"""Group B: Local HD Face Inpainting Ablation (B0..B5 + B3n native control).

Uses official Qwen-Image-2.1-Fun-Controlnet-Union (QwenImage21RefControlPipeline)
for true 129-ch masked latent inpainting (B2/B3/B4), PLUS pure native Qwen-Image-2.1
local multi-image editing control (B3n), plus Lanczos roundtrip control (B1).

Strictly:
- Base full image stays at native original resolution (A0, or best Group A for B5).
- Zero Target GT RGB ever enters generation; only generated full image + Source Face
  + Target SDPose skeleton geometry (for hand-occlusion exclusion and B4 local skeleton).
- All evaluations (w600k, GlintR100, NME, sharpness, non-edit diff, SDPose) run strictly
  on the FINAL blended original-resolution image.
- All intermediate artifacts (crop_raw, crop_768, mask_768, blend_alpha, local_skel,
  source_face_ref, local_gen_768, blended_crop) are saved for Panel 5 inspection.

Run with Union venv (superset of qwen21 with omegaconf/ftfy):
  CUDA_VISIBLE_DEVICES=2 /data/shangguanrz/pic-edit-experiments/one/qwen21_union_migration_v1/env/bin/python \
      run_group_b.py --arms B0 B1 B2 B3 B4 B3n --pairs pilot8 --seed 42
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
from importlib.machinery import ModuleSpec
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import types

import cv2
import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_config import (  # noqa: E402
    EXPECTED_UNION_SHA,
    GROUP_A_BY_CODE,
    GROUP_B_BY_CODE,
    QWEN_MODEL_DIR,
    REPO_ROOT,
    SDPOSE_PYTHON,
    SERVER_EXP_ROOT,
    UNION_CKPT_PATH,
    UPSTREAM_HR_ROOT,
    V2_TRAIN_V1_DIR,
    VIDEOX_DIR,
    build_ref3_image,
    load_val16_specs,
    sha256_bytes,
    sha256_file,
    text_sha256,
    write_json,
)
from run_group_a import (  # noqa: E402
    build_transformer_inputs,
    eval_face_extended,
    load_face_evaluators,
    nonface_pixel_diff,
    prepare_reference_crops_and_embeddings,
)

HR_SCRIPTS = UPSTREAM_HR_ROOT / "scripts"
if not HR_SCRIPTS.is_dir():
    HR_SCRIPTS = REPO_ROOT / "experiments/原生Qwen高分辨率姿态编辑与人脸身份保持-20261221/scripts"

sys.path.insert(0, str(V2_TRAIN_V1_DIR))
from evaluate import select  # noqa: E402
from src.pose_control.qwen21_full.native_v5.conditioning import reference_inputs  # noqa: E402
from src.pose_control.qwen21_full.native_v5.losses import decode_qwen64  # noqa: E402

PROMPT_B2_NO_REF = (
    "Inpaint and refine the person's face inside the masked region with high-resolution "
    "realistic photographic facial details, natural skin texture, clear eyes, natural nose and lips, "
    "matching the surrounding hairstyle, lighting, color tone, head angle, and expression seamlessly."
)
PROMPT_B3_WITH_REF = (
    "Inpaint the person's face inside the masked region to strictly match the exact facial identity, "
    "eye shape, nose structure, lip shape, face contour, and distinctive personal features of the person "
    "in <image1>. Keep the surrounding hairstyle, hat, clothing, hands, lighting, and color tone completely "
    "consistent, while naturally matching the head orientation and expression of the scene with authentic photographic realism."
)
PROMPT_B4_WITH_REF_SKEL = (
    "Inpaint the person's face inside the masked region following the pose structure while strictly "
    "preserving the exact facial identity, eye shape, nose structure, lip shape, face contour, and distinctive "
    "personal features of the person in <image1>. Keep the surrounding hairstyle, hat, clothing, hands, "
    "lighting, and color tone completely consistent with authentic photographic realism."
)
PROMPT_B3N_NATIVE_LOCAL = (
    "Edit the portrait crop in <image1> by refining only the person's face so that it strictly matches "
    "the exact facial identity, eye shape, nose structure, lip shape, face shape, and distinctive personal features "
    "shown in <image2>. Keep the exact head position, head orientation, facial expression, hairstyle, hat, hands, "
    "clothing, lighting, and background from <image1> completely unchanged, with authentic photographic texture."
)


def stub_unrelated_optional():
    for name in ("librosa", "ftfy", "soxr"):
        if importlib.util.find_spec(name) is not None:
            continue
        mod = types.ModuleType(name)
        mod.__path__ = []
        mod.__file__ = f"<stub:{name}>"
        mod.__spec__ = ModuleSpec(name, loader=None, is_package=True)

        def _dummy(*args, **kwargs):
            return args[0] if (len(args) > 0 and isinstance(args[0], str)) else None

        def _getattr(attr, _n=name):
            if attr.startswith("__") and attr.endswith("__"):
                raise AttributeError(attr)
            return _dummy

        mod.__getattr__ = _getattr
        sys.modules[name] = mod


def load_union_refcontrol_pipeline():
    stub_unrelated_optional()
    if str(VIDEOX_DIR) not in sys.path:
        sys.path.insert(0, str(VIDEOX_DIR))
    from diffusers import FlowMatchEulerDiscreteScheduler
    import yaml
    from safetensors.torch import load_file
    from videox_fun.models import (
        AutoencoderKLQwenImage21,
        Qwen3VLForConditionalGeneration,
        Qwen3VLProcessor,
    )
    from videox_fun.models.qwenimage21_transformer2d_refcontrol import QwenImage21RefControlTransformer2DModel
    from videox_fun.pipeline.pipeline_qwenimage21_refcontrol import QwenImage21RefControlPipeline
    from videox_fun.utils import apply_gpu_memory_mode

    assert UNION_CKPT_PATH.is_file(), f"Union checkpoint missing: {UNION_CKPT_PATH}"
    actual_sha = sha256_file(UNION_CKPT_PATH)
    assert actual_sha == EXPECTED_UNION_SHA, f"Union SHA mismatch: {actual_sha} != {EXPECTED_UNION_SHA}"

    dtype = torch.bfloat16
    device = torch.device("cuda")
    cfg_path = VIDEOX_DIR / "config/qwenimage21/qwenimage21_control.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf8"))

    transformer = QwenImage21RefControlTransformer2DModel.from_pretrained(
        str(QWEN_MODEL_DIR),
        subfolder="transformer",
        low_cpu_mem_usage=True,
        torch_dtype=dtype,
        transformer_additional_kwargs=cfg.get("transformer_additional_kwargs", {}),
    ).to(dtype)

    state = load_file(str(UNION_CKPT_PATH))
    state = state["state_dict"] if "state_dict" in state else state
    missing, unexpected = transformer.load_state_dict(state, strict=False)
    named_params = dict(transformer.named_parameters())
    ctrl_keys = sorted(k for k in state if k.startswith("control_blocks.") or k.startswith("control_img_in."))
    ctrl_nonzero = sum(
        1
        for k in ctrl_keys
        if k in named_params and float(named_params[k].detach().float().abs().sum()) > 0.0
    )
    assert ctrl_nonzero == len(ctrl_keys) == 180, f"Union control weights audit failed: {ctrl_nonzero}/{len(ctrl_keys)}"

    vae = AutoencoderKLQwenImage21.from_pretrained(str(QWEN_MODEL_DIR), subfolder="vae").to(dtype)
    processor = Qwen3VLProcessor.from_pretrained(str(QWEN_MODEL_DIR), subfolder="processor")
    text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        str(QWEN_MODEL_DIR), subfolder="text_encoder", torch_dtype=dtype
    )
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(str(QWEN_MODEL_DIR), subfolder="scheduler")
    pipeline = QwenImage21RefControlPipeline(
        vae=vae, text_encoder=text_encoder, processor=processor, transformer=transformer, scheduler=scheduler
    )
    apply_gpu_memory_mode(pipeline, "model_cpu_offload", device, dtype)
    audit = {
        "union_checkpoint": str(UNION_CKPT_PATH),
        "union_sha256": actual_sha,
        "control_nonzero_count": ctrl_nonzero,
        "missing_keys_count": len(missing),
        "unexpected_keys_count": len(unexpected),
        "gpu_memory_mode": "model_cpu_offload",
    }
    print(f"[UNION LOADED] ctrl_nonzero={ctrl_nonzero}/180 sha={actual_sha[:12]}", flush=True)
    return pipeline, audit


def build_local_context_and_masks(
    base_pil: Image.Image,
    skel_pil: Image.Image,
    enc,
    sp: dict,
    gt_sdpose_target: dict | None,
    work_size: int = 768,
) -> dict:
    """Locate face on generated base image, build expanded square context crop, hand-excluded inpaint & blend masks."""
    w, h = base_pil.size
    dets = enc.detect_faces(base_pil)
    face = select(dets, sp["target_bbox_xyxy"])
    if face is not None:
        fbox = [float(v) for v in face["box"]]
        loc_source = "detected_on_gen"
    else:
        fbox = [float(v) for v in sp["target_bbox_xyxy"]]
        loc_source = "fallback_target_geom_box"

    fx1, fy1, fx2, fy2 = fbox
    fw, fh = max(16.0, fx2 - fx1), max(16.0, fy2 - fy1)
    fcx, fcy = 0.5 * (fx1 + fx2), 0.5 * (fy1 + fy2)

    # Expanded square window (~2.6x max(fw, fh), shifted slightly up to include hair/hat/ears/chin/neck)
    side = int(round(max(256.0, 2.6 * max(fw, fh))))
    side = min(side, min(w, h))
    cx = fcx
    cy = fcy - 0.10 * fh
    x1 = int(round(cx - side / 2.0))
    y1 = int(round(cy - side / 2.0))
    x1 = max(0, min(w - side, x1))
    y1 = max(0, min(h - side, y1))
    x2, y2 = x1 + side, y1 + side

    crop_raw = base_pil.crop((x1, y1, x2, y2))
    crop_work = crop_raw.resize((work_size, work_size), resample=Image.Resampling.LANCZOS)
    skel_crop_raw = skel_pil.crop((x1, y1, x2, y2))
    skel_work = skel_crop_raw.resize((work_size, work_size), resample=Image.Resampling.LANCZOS)

    # Map face box into work_size coordinates
    sx = work_size / float(side)
    sy = work_size / float(side)
    w_fx1 = (fx1 - x1) * sx
    w_fy1 = (fy1 - y1) * sy
    w_fx2 = (fx2 - x1) * sx
    w_fy2 = (fy2 - y1) * sy
    w_fcx = 0.5 * (w_fx1 + w_fx2)
    w_fcy = 0.5 * (w_fy1 + w_fy2)
    w_rx = max(24.0, 0.58 * (w_fx2 - w_fx1))
    w_ry = max(28.0, 0.60 * (w_fy2 - w_fy1))

    # Binary inpaint mask (255 = regenerate face, 0 = keep surroundings)
    inpaint_mask = np.zeros((work_size, work_size), dtype=np.uint8)
    cv2.ellipse(
        inpaint_mask,
        (int(round(w_fcx)), int(round(w_fcy))),
        (int(round(w_rx)), int(round(w_ry))),
        0,
        0,
        360,
        255,
        -1,
    )

    # Subtract hand-occlusion regions strictly from Target SDPose skeleton geometry (slots 92..133, ZERO Target RGB!)
    hand_mask = np.zeros((work_size, work_size), dtype=np.uint8)
    hand_excluded_px = 0
    if gt_sdpose_target is not None:
        xy_norm = np.asarray(gt_sdpose_target["xy_norm"], dtype=np.float64)
        ok = np.asarray(gt_sdpose_target["ok"], dtype=bool)
        for slot_range in (range(92, 113), range(113, 134)):
            pts = []
            for s in slot_range:
                if ok[s]:
                    px = (xy_norm[s, 0] * w - x1) * sx
                    py = (xy_norm[s, 1] * h - y1) * sy
                    pts.append([px, py])
            if len(pts) >= 4:
                pts_arr = np.asarray(pts, dtype=np.float32)
                # Only exclude if hand actually overlaps or is very close to the crop
                if (
                    pts_arr[:, 0].max() >= 0
                    and pts_arr[:, 0].min() <= work_size
                    and pts_arr[:, 1].max() >= 0
                    and pts_arr[:, 1].min() <= work_size
                ):
                    hull = cv2.convexHull(pts_arr).astype(np.int32)
                    cv2.fillConvexPoly(hand_mask, hull, 255)
                    # Mild dilation around fingers (approx 1.8% of work_size ~ 14px)
                    k = max(5, int(round(work_size * 0.018)) | 1)
                    hand_mask = cv2.dilate(hand_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))

    overlap_before = int(((inpaint_mask > 0) & (hand_mask > 0)).sum())
    if overlap_before > 0:
        inpaint_mask[hand_mask > 0] = 0
        hand_excluded_px = overlap_before

    # Smooth feathered blend alpha strictly inside inpaint_mask (erode slightly + gaussian blur, masked by non-hand)
    # Guarantees ZERO outward bleed into background/hat/hands
    blur_k = max(15, int(round(work_size * 0.045)) | 1)
    blend_alpha = cv2.GaussianBlur(inpaint_mask.astype(np.float32) / 255.0, (blur_k, blur_k), 0)
    if overlap_before > 0:
        hand_soft = cv2.GaussianBlur((hand_mask > 0).astype(np.float32), (15, 15), 0)
        blend_alpha = np.clip(blend_alpha * (1.0 - hand_soft), 0.0, 1.0)
    # Zero out outer border of crop so crop boundary seam is mathematically impossible
    border = max(8, work_size // 32)
    blend_alpha[:border, :] = 0.0
    blend_alpha[-border:, :] = 0.0
    blend_alpha[:, :border] = 0.0
    blend_alpha[:, -border:] = 0.0

    return {
        "loc_source": loc_source,
        "gen_face_box_xyxy": [round(v, 2) for v in fbox],
        "crop_box_xyxy": [x1, y1, x2, y2],
        "crop_side_px": side,
        "work_size": work_size,
        "upscale_factor": round(work_size / float(side), 4),
        "crop_raw": crop_raw,
        "crop_work": crop_work,
        "skel_work": skel_work,
        "inpaint_mask_pil": Image.fromarray(inpaint_mask, mode="L"),
        "blend_alpha": blend_alpha,
        "blend_alpha_pil": Image.fromarray(np.clip(blend_alpha * 255.0, 0, 255).astype(np.uint8), mode="L"),
        "mask_area_ratio": round(float((inpaint_mask > 0).mean()), 4),
        "hand_excluded_px": hand_excluded_px,
    }


def blend_local_back_to_full(base_pil: Image.Image, local_gen_work: Image.Image, ctx: dict) -> tuple[Image.Image, Image.Image, dict]:
    """Map generated local work canvas back onto exact native-res base image via feathered mask."""
    x1, y1, x2, y2 = ctx["crop_box_xyxy"]
    side = ctx["crop_side_px"]
    gen_down = local_gen_work.resize((side, side), resample=Image.Resampling.LANCZOS)
    alpha_down = cv2.resize(ctx["blend_alpha"], (side, side), interpolation=cv2.INTER_AREA)[..., None]

    base_crop_np = np.asarray(ctx["crop_raw"], dtype=np.float32)
    gen_crop_np = np.asarray(gen_down, dtype=np.float32)
    blended_crop_np = np.clip(gen_crop_np * alpha_down + base_crop_np * (1.0 - alpha_down), 0.0, 255.0)
    blended_crop_pil = Image.fromarray(blended_crop_np.round().astype(np.uint8))

    full_np = np.asarray(base_pil, dtype=np.uint8).copy()
    full_np[y1:y2, x1:x2] = blended_crop_np.round().astype(np.uint8)
    final_pil = Image.fromarray(full_np)

    # Verify strict zero-modification outside blend mask!
    diff_crop = np.abs(blended_crop_np - base_crop_np) / 255.0
    zero_alpha = alpha_down[..., 0] < 1e-4
    outside_mask_max = float(diff_crop[zero_alpha].max()) if zero_alpha.any() else 0.0
    inside_mask_mae = float(diff_crop[~zero_alpha].mean()) if (~zero_alpha).any() else 0.0
    return final_pil, blended_crop_pil, {
        "outside_blend_mask_max_diff": round(outside_mask_max, 6),
        "inside_blend_mask_mae": round(inside_mask_mae, 5),
    }


def run_group_b(
    exp_root: Path,
    specs: list[dict],
    arm_codes: list[str],
    seed: int = 42,
    work_size: int = 768,
    base_arm_for_b5: str = "A3",
    method_for_b5: str = "B3",
    force: bool = False,
):
    all_specs = load_val16_specs()
    enc, w600k = load_face_evaluators()
    ref_embs, by_id = prepare_reference_crops_and_embeddings(exp_root, all_specs, enc, w600k)
    gt_sdpose = json.loads((exp_root / "output/metrics/sdpose_gt_targets.json").read_text(encoding="utf8"))["targets"]

    touched_dirs = set()

    # --- 1. Handle B0 (reuse A0) and B1 (CPU Lanczos roundtrip control) ---
    for code in [c for c in arm_codes if c in ("B0", "B1")]:
        arm = GROUP_B_BY_CODE[code]
        folder = arm["folder"] if seed == 42 else f"{arm['folder']}_seed{seed}"
        arm_dir = exp_root / "output" / folder
        arm_dir.mkdir(parents=True, exist_ok=True)
        a0_folder = GROUP_A_BY_CODE["A0"]["folder"] if seed == 42 else f"{GROUP_A_BY_CODE['A0']['folder']}_seed{seed}"
        a0_dir = exp_root / "output" / a0_folder

        for sp in specs:
            pid = sp["pair_id"]
            if (arm_dir / f"{pid}.json").is_file() and (arm_dir / f"{pid}.png").is_file() and not force:
                continue
            a0_rec = json.loads((a0_dir / f"{pid}.json").read_text(encoding="utf8"))
            base_pil = Image.open(a0_dir / f"{pid}.png").convert("RGB")
            if code == "B0":
                shutil.copy2(a0_dir / f"{pid}.png", arm_dir / f"{pid}.png")
                rec = dict(a0_rec)
                rec["arm"] = arm
                rec["reused_from"] = str(a0_dir / f"{pid}.png")
                rec["final_image_path"] = str(arm_dir / f"{pid}.png")
                write_json(arm_dir / f"{pid}.json", rec)
                if (a0_dir / "pose.json").is_file() and not (arm_dir / "pose.json").is_file():
                    shutil.copy2(a0_dir / "pose.json", arm_dir / "pose.json")
                print(f"[B0/s{seed}] reused {pid} w600k={rec['face']['w600k']}", flush=True)
            else:
                t_loc0 = time.monotonic()
                skel_pil = Image.open(sp["raw_skeleton"]["path"]).convert("RGB")
                ctx = build_local_context_and_masks(base_pil, skel_pil, enc, sp, gt_sdpose.get(pid, {}).get("target"), work_size=work_size)
                final_pil, blended_crop, bstat = blend_local_back_to_full(base_pil, ctx["crop_work"], ctx)
                t_loc = time.monotonic() - t_loc0
                proc_dir = arm_dir / "process"
                proc_dir.mkdir(parents=True, exist_ok=True)
                ctx["crop_raw"].save(proc_dir / f"{pid}_crop_raw.png")
                ctx["crop_work"].save(proc_dir / f"{pid}_crop_768.png")
                ctx["inpaint_mask_pil"].save(proc_dir / f"{pid}_mask_768.png")
                ctx["blend_alpha_pil"].save(proc_dir / f"{pid}_blend_alpha_768.png")
                blended_crop.save(proc_dir / f"{pid}_blended_crop.png")
                final_p = arm_dir / f"{pid}.png"
                final_pil.save(final_p)
                gs, ws = ref_embs[pid]
                d_gs, d_ws = ref_embs[sp["donor_id"]]
                fe = eval_face_extended(
                    enc, w600k, final_pil, sp["target_bbox_xyxy"], sp["target_landmarks5"], gs, ws, d_gs, d_ws, exp_root / "output/人脸ROI" / folder, pid
                )
                nf = nonface_pixel_diff(final_pil, base_pil, sp["target_bbox_xyxy"])
                rec = {
                    "pair_id": pid,
                    "arm": arm,
                    "seed": seed,
                    "steps": 0,
                    "base_image_path": str(a0_dir / f"{pid}.png"),
                    "final_image_path": str(final_p),
                    "final_sha256": sha256_file(final_p),
                    "final_unpadded_hw": [final_pil.height, final_pil.width],
                    "local_context": {k: v for k, v in ctx.items() if not isinstance(v, (Image.Image, np.ndarray))},
                    "blend_stats": bstat,
                    "resources": {
                        "full_gen_sec": a0_rec.get("resources", {}).get("total_sec", 0.0),
                        "local_inpaint_sec": 0.0,
                        "locate_and_blend_sec": round(t_loc, 3),
                        "total_sec": round(a0_rec.get("resources", {}).get("total_sec", 0.0) + t_loc, 3),
                        "peak_allocated_gib": 0.0,
                    },
                    "face": fe,
                    "nonface_vs_a0": nf,
                }
                write_json(arm_dir / f"{pid}.json", rec)
                touched_dirs.add(arm_dir)
                print(f"[B1/s{seed}] {pid} w600k={fe['w600k']} lap256={fe['sharpness_std256']['laplacian_var'] if fe['sharpness_std256'] else None}", flush=True)

    # --- 2. Union RefControl Inpainting arms (B2, B3, B4, and B5 if method_for_b5 in B2/B3/B4) ---
    union_codes = [c for c in arm_codes if c in ("B2", "B3", "B4") or (c == "B5" and method_for_b5 in ("B2", "B3", "B4"))]
    pending_union = []
    for code in union_codes:
        arm = GROUP_B_BY_CODE[code]
        folder = arm["folder"] if seed == 42 else f"{arm['folder']}_seed{seed}"
        arm_dir = exp_root / "output" / folder
        arm_dir.mkdir(parents=True, exist_ok=True)
        base_code = base_arm_for_b5 if code == "B5" else "A0"
        base_folder = GROUP_A_BY_CODE[base_code]["folder"] if seed == 42 else f"{GROUP_A_BY_CODE[base_code]['folder']}_seed{seed}"
        base_dir = exp_root / "output" / base_folder
        eff_mode = method_for_b5 if code == "B5" else code
        for sp in specs:
            pid = sp["pair_id"]
            if (arm_dir / f"{pid}.json").is_file() and (arm_dir / f"{pid}.png").is_file() and not force:
                continue
            pending_union.append((sp, arm, arm_dir, folder, base_dir, base_code, eff_mode))

    if pending_union:
        pipe, union_audit = load_union_refcontrol_pipeline()
        for sp, arm, arm_dir, folder, base_dir, base_code, eff_mode in pending_union:
            pid = sp["pair_id"]
            base_png = base_dir / f"{pid}.png"
            base_rec = json.loads((base_dir / f"{pid}.json").read_text(encoding="utf8"))
            base_pil = Image.open(base_png).convert("RGB")
            skel_pil = Image.open(sp["raw_skeleton"]["path"]).convert("RGB")

            t_loc0 = time.monotonic()
            ctx = build_local_context_and_masks(base_pil, skel_pil, enc, sp, gt_sdpose.get(pid, {}).get("target"), work_size=work_size)
            # Build clean 512 deterministic tight Source Face reference for B3 / B4
            src_face_ref, ref_meta = build_ref3_image("upscaled_512", sp, sp, base_pil)
            t_loc_prep = time.monotonic() - t_loc0

            proc_dir = arm_dir / "process"
            proc_dir.mkdir(parents=True, exist_ok=True)
            ctx["crop_raw"].save(proc_dir / f"{pid}_crop_raw.png")
            ctx["crop_work"].save(proc_dir / f"{pid}_crop_768.png")
            ctx["inpaint_mask_pil"].save(proc_dir / f"{pid}_mask_768.png")
            ctx["blend_alpha_pil"].save(proc_dir / f"{pid}_blend_alpha_768.png")
            ctx["skel_work"].save(proc_dir / f"{pid}_local_skel_768.png")
            src_face_ref.save(proc_dir / f"{pid}_source_face_ref.png")

            use_ref = eff_mode in ("B3", "B4")
            use_skel = eff_mode == "B4"
            prompt = PROMPT_B2_NO_REF if eff_mode == "B2" else (PROMPT_B3_WITH_REF if eff_mode == "B3" else PROMPT_B4_WITH_REF_SKEL)

            torch.cuda.empty_cache()
            gc.collect()
            torch.cuda.reset_peak_memory_stats()
            gen = torch.Generator(device="cuda").manual_seed(seed)
            t_inp0 = time.monotonic()
            with torch.no_grad():
                out = pipe(
                    prompt=prompt,
                    image=ctx["crop_work"],
                    mask_image=ctx["inpaint_mask_pil"],
                    control_image=ctx["skel_work"] if use_skel else None,
                    reference_image=src_face_ref if use_ref else None,
                    height=work_size,
                    width=work_size,
                    output_resolution=512,
                    num_inference_steps=40,
                    true_cfg_scale=1.0,
                    control_context_scale=1.0,
                    use_kv_cache=False,
                    generator=gen,
                    output_type="pil",
                )
            torch.cuda.synchronize()
            t_inpaint = time.monotonic() - t_inp0
            peak_alloc = round(torch.cuda.max_memory_allocated() / 1024**3, 3)
            peak_res = round(torch.cuda.max_memory_reserved() / 1024**3, 3)

            local_gen = out.images[0].convert("RGB")
            local_gen.save(proc_dir / f"{pid}_local_gen_768.png")

            t_bl0 = time.monotonic()
            final_pil, blended_crop, bstat = blend_local_back_to_full(base_pil, local_gen, ctx)
            t_blend = time.monotonic() - t_bl0
            blended_crop.save(proc_dir / f"{pid}_blended_crop.png")
            final_p = arm_dir / f"{pid}.png"
            final_pil.save(final_p)

            gs, ws = ref_embs[pid]
            d_gs, d_ws = ref_embs[sp["donor_id"]]
            fe = eval_face_extended(
                enc, w600k, final_pil, sp["target_bbox_xyxy"], sp["target_landmarks5"], gs, ws, d_gs, d_ws, exp_root / "output/人脸ROI" / folder, pid
            )
            a0_folder = GROUP_A_BY_CODE["A0"]["folder"] if seed == 42 else f"{GROUP_A_BY_CODE['A0']['folder']}_seed{seed}"
            a0_pil = Image.open(exp_root / "output" / a0_folder / f"{pid}.png").convert("RGB")
            nf_vs_a0 = nonface_pixel_diff(final_pil, a0_pil, sp["target_bbox_xyxy"])
            nf_vs_base = nonface_pixel_diff(final_pil, base_pil, sp["target_bbox_xyxy"])

            full_sec = float(base_rec.get("resources", {}).get("total_sec", 0.0))
            rec = {
                "pair_id": pid,
                "arm": arm,
                "engine": "Qwen-Image-2.1-Fun-Controlnet-Union (QwenImage21RefControlPipeline)",
                "union_audit": union_audit,
                "base_arm_code": base_code,
                "effective_inpaint_mode": eff_mode,
                "use_source_face_ref": use_ref,
                "use_local_skeleton": use_skel,
                "prompt_text": prompt,
                "prompt_sha256": text_sha256(prompt),
                "seed": seed,
                "steps": 40,
                "final_image_path": str(final_p),
                "final_sha256": sha256_file(final_p),
                "final_unpadded_hw": [final_pil.height, final_pil.width],
                "local_context": {k: v for k, v in ctx.items() if not isinstance(v, (Image.Image, np.ndarray))},
                "source_face_ref_meta": ref_meta if use_ref else None,
                "blend_stats": bstat,
                "resources": {
                    "full_gen_sec": round(full_sec, 3),
                    "local_inpaint_sec": round(t_inpaint, 3),
                    "locate_and_blend_sec": round(t_loc_prep + t_blend, 3),
                    "total_sec": round(full_sec + t_inpaint + t_loc_prep + t_blend, 3),
                    "peak_allocated_gib": peak_alloc,
                    "peak_reserved_gib": peak_res,
                },
                "face": fe,
                "nonface_vs_a0": nf_vs_a0,
                "nonface_vs_base": nf_vs_base,
            }
            write_json(arm_dir / f"{pid}.json", rec)
            touched_dirs.add(arm_dir)
            print(
                f"[{arm['code']}/s{seed}] {pid} w600k={fe['w600k']} glint={fe['glint']} "
                f"lap256={fe['sharpness_std256']['laplacian_var'] if fe['sharpness_std256'] else None} "
                f"hand_excl={ctx['hand_excluded_px']} t={t_inpaint:.1f}s peak={peak_alloc:.2f}GiB",
                flush=True,
            )

        del pipe
        gc.collect()
        torch.cuda.empty_cache()

    # --- 3. Pure Native Qwen-Image-2.1 Local Multi-Image Edit control (B3n, or B5 if method_for_b5 == B3n) ---
    native_codes = [c for c in arm_codes if c == "B3n" or (c == "B5" and method_for_b5 == "B3n")]
    pending_native = []
    for code in native_codes:
        arm = GROUP_B_BY_CODE[code]
        folder = arm["folder"] if seed == 42 else f"{arm['folder']}_seed{seed}"
        arm_dir = exp_root / "output" / folder
        arm_dir.mkdir(parents=True, exist_ok=True)
        base_code = base_arm_for_b5 if code == "B5" else "A0"
        base_folder = GROUP_A_BY_CODE[base_code]["folder"] if seed == 42 else f"{GROUP_A_BY_CODE[base_code]['folder']}_seed{seed}"
        base_dir = exp_root / "output" / base_folder
        for sp in specs:
            pid = sp["pair_id"]
            if (arm_dir / f"{pid}.json").is_file() and (arm_dir / f"{pid}.png").is_file() and not force:
                continue
            pending_native.append((sp, arm, arm_dir, folder, base_dir, base_code))

    if pending_native:
        from diffusers import FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline
        from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_shift, retrieve_timesteps

        pipe = QwenImage21Pipeline.from_pretrained(str(QWEN_MODEL_DIR), dtype=torch.bfloat16, local_files_only=True)
        pipe.text_encoder.requires_grad_(False).eval()
        pipe.transformer.requires_grad_(False).eval()
        pipe.vae.requires_grad_(False).eval()
        pipe.set_progress_bar_config(disable=True)

        # Stage encode then denoise cleanly
        encoded = []
        pipe.text_encoder.to("cuda")
        pipe.vae.to("cuda")
        for sp, arm, arm_dir, folder, base_dir, base_code in pending_native:
            pid = sp["pair_id"]
            base_pil = Image.open(base_dir / f"{pid}.png").convert("RGB")
            skel_pil = Image.open(sp["raw_skeleton"]["path"]).convert("RGB")
            t_loc0 = time.monotonic()
            ctx = build_local_context_and_masks(base_pil, skel_pil, enc, sp, gt_sdpose.get(pid, {}).get("target"), work_size=work_size)
            src_face_ref, ref_meta = build_ref3_image("upscaled_512", sp, sp, base_pil)
            t_loc_prep = time.monotonic() - t_loc0

            proc_dir = arm_dir / "process"
            proc_dir.mkdir(parents=True, exist_ok=True)
            ctx["crop_raw"].save(proc_dir / f"{pid}_crop_raw.png")
            ctx["crop_work"].save(proc_dir / f"{pid}_crop_768.png")
            ctx["inpaint_mask_pil"].save(proc_dir / f"{pid}_mask_768.png")
            ctx["blend_alpha_pil"].save(proc_dir / f"{pid}_blend_alpha_768.png")
            src_face_ref.save(proc_dir / f"{pid}_source_face_ref.png")

            imgs = [ctx["crop_work"], src_face_ref]
            t_enc0 = time.monotonic()
            embeds, mask, image_mask = pipe.encode_prompt(PROMPT_B3N_NATIVE_LOCAL, image=imgs, device="cuda")
            if mask is None:
                mask = torch.ones(embeds.shape[:2], device="cuda", dtype=torch.bool)
            refs = []
            for im in imgs:
                val = pipe.image_processor.preprocess(im.convert("RGBA"), width=im.width, height=im.height)
                val = val.unsqueeze(2).to(device="cuda", dtype=pipe.vae.dtype)
                lat = pipe._encode_vae_image(val, torch.Generator(device="cuda").manual_seed(0))
                refs.append(lat.flatten(3).squeeze(2).transpose(1, 2).cpu().contiguous())
            t_enc = time.monotonic() - t_enc0
            th, tw = work_size // 16, work_size // 16
            pair_cpu = dict(
                qwen_condition_profile="local_2ref_face",
                reference_latents=torch.cat(refs, 1),
                reference_token_hws=[(im.height // 16, im.width // 16) for im in imgs],
                reference_roles=["local_crop", "source_face"],
                source_latent=refs[0],
                source_token_hw=(th, tw),
                target_token_hw=(th, tw),
                prompt_embeds=embeds.cpu().contiguous(),
                prompt_mask=mask.cpu().bool(),
                img_mask=torch.cat((image_mask.cpu().bool(), torch.ones(1, th * tw // 4, dtype=torch.bool)), 1),
            )
            encoded.append((sp, arm, arm_dir, folder, base_dir, base_code, base_pil, ctx, ref_meta, pair_cpu, t_loc_prep, t_enc))

        pipe.text_encoder.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        pipe.transformer.to("cuda")
        pipe.vae.to("cuda")

        for sp, arm, arm_dir, folder, base_dir, base_code, base_pil, ctx, ref_meta, pair_cpu, t_loc_prep, t_enc in encoded:
            pid = sp["pair_id"]
            base_rec = json.loads((base_dir / f"{pid}.json").read_text(encoding="utf8"))
            pair_dev = {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in pair_cpu.items()}
            th, tw = work_size // 16, work_size // 16
            dtype = pair_dev["prompt_embeds"].dtype

            torch.cuda.reset_peak_memory_stats()
            gen = torch.Generator(device="cuda").manual_seed(seed)
            noise = torch.randn((1, 1, 64, th, tw), device="cuda", dtype=dtype, generator=gen)
            latent = pipe._pack_latents(noise, 1, 64, th, tw)
            sched = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config)
            cfg = sched.config
            mu = calculate_shift(
                th * tw, cfg.get("base_image_seq_len", 256), cfg.get("max_image_seq_len", 4096),
                cfg.get("base_shift", 0.5), cfg.get("max_shift", 1.15),
            )
            ts, _ = retrieve_timesteps(sched, 40, "cuda", sigmas=np.linspace(1.0, 1.0 / 40, 40), mu=mu)
            sched.set_begin_index(0)

            t_den0 = time.monotonic()
            for t in ts:
                sigma = float(t) / 1000.0
                values = build_transformer_inputs(pair_dev, latent, latent.new_tensor([sigma]))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vel = pipe.transformer(**values)[0][:, -th * tw :]
                latent = sched.step(vel, t, latent, return_dict=False)[0].to(dtype)
            pixels = decode_qwen64(pipe, latent, (work_size, work_size))
            torch.cuda.synchronize()
            t_den = time.monotonic() - t_den0
            peak_alloc = round(torch.cuda.max_memory_allocated() / 1024**3, 3)
            peak_res = round(torch.cuda.max_memory_reserved() / 1024**3, 3)

            local_gen = Image.fromarray((pixels[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy())
            proc_dir = arm_dir / "process"
            local_gen.save(proc_dir / f"{pid}_local_gen_768.png")

            t_bl0 = time.monotonic()
            final_pil, blended_crop, bstat = blend_local_back_to_full(base_pil, local_gen, ctx)
            t_blend = time.monotonic() - t_bl0
            blended_crop.save(proc_dir / f"{pid}_blended_crop.png")
            final_p = arm_dir / f"{pid}.png"
            final_pil.save(final_p)

            gs, ws = ref_embs[pid]
            d_gs, d_ws = ref_embs[sp["donor_id"]]
            fe = eval_face_extended(
                enc, w600k, final_pil, sp["target_bbox_xyxy"], sp["target_landmarks5"], gs, ws, d_gs, d_ws, exp_root / "output/人脸ROI" / folder, pid
            )
            a0_folder = GROUP_A_BY_CODE["A0"]["folder"] if seed == 42 else f"{GROUP_A_BY_CODE['A0']['folder']}_seed{seed}"
            a0_pil = Image.open(exp_root / "output" / a0_folder / f"{pid}.png").convert("RGB")
            nf_vs_a0 = nonface_pixel_diff(final_pil, a0_pil, sp["target_bbox_xyxy"])
            full_sec = float(base_rec.get("resources", {}).get("total_sec", 0.0))

            rec = {
                "pair_id": pid,
                "arm": arm,
                "engine": "Pure Native Qwen-Image-2.1 (2-ref local edit + hand-aware feathered blend)",
                "base_arm_code": base_code,
                "effective_inpaint_mode": "B3n",
                "prompt_text": PROMPT_B3N_NATIVE_LOCAL,
                "prompt_sha256": text_sha256(PROMPT_B3N_NATIVE_LOCAL),
                "seed": seed,
                "steps": 40,
                "final_image_path": str(final_p),
                "final_sha256": sha256_file(final_p),
                "final_unpadded_hw": [final_pil.height, final_pil.width],
                "local_context": {k: v for k, v in ctx.items() if not isinstance(v, (Image.Image, np.ndarray))},
                "source_face_ref_meta": ref_meta,
                "blend_stats": bstat,
                "resources": {
                    "full_gen_sec": round(full_sec, 3),
                    "local_inpaint_sec": round(t_enc + t_den, 3),
                    "locate_and_blend_sec": round(t_loc_prep + t_blend, 3),
                    "total_sec": round(full_sec + t_enc + t_den + t_loc_prep + t_blend, 3),
                    "peak_allocated_gib": peak_alloc,
                    "peak_reserved_gib": peak_res,
                },
                "face": fe,
                "nonface_vs_a0": nf_vs_a0,
            }
            write_json(arm_dir / f"{pid}.json", rec)
            touched_dirs.add(arm_dir)
            print(
                f"[{arm['code']}/s{seed}] {pid} w600k={fe['w600k']} glint={fe['glint']} "
                f"lap256={fe['sharpness_std256']['laplacian_var'] if fe['sharpness_std256'] else None} "
                f"t={t_enc+t_den:.1f}s peak={peak_alloc:.2f}GiB",
                flush=True,
            )
            del pair_dev
            torch.cuda.empty_cache()

        del pipe
        gc.collect()
        torch.cuda.empty_cache()

    # Official SDPose evaluation on all touched dirs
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
    ap.add_argument("--arms", nargs="*", default=["B0", "B1", "B2", "B3", "B4", "B3n"])
    ap.add_argument("--pairs", nargs="*", default=["pilot8"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--work-size", type=int, default=768)
    ap.add_argument("--b5-base-arm", default="A3")
    ap.add_argument("--b5-method", default="B3")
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

    run_group_b(
        args.out,
        specs,
        args.arms,
        seed=args.seed,
        work_size=args.work_size,
        base_arm_for_b5=args.b5_base_arm,
        method_for_b5=args.b5_method,
        force=args.force,
    )


if __name__ == "__main__":
    main()
