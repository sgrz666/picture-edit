"""Native Qwen-Image-2.1 High-Resolution Pose Editing & Face Identity Study Runner.

Zero Adapters, Zero LoRAs, Zero Post-processing.
Supports:
  --stage0              : Write data/{manifest,samples,resolution_plan,model_lock}.json + SDPose GT targets
  --vae-audit           : Run Section 9 VAE resolution loss study (R0..R4, V1..V4) on specified pairs
  --infer               : Run native 40-step ODE generation for specified pairs & arms with full Section 7 telemetry
  --pairs <id ...>      : Subset of pair_ids (or 'pilot4', 'val16', 'special6', 'all')
  --arms <A B C D E F>  : Arms to run
  --seed 42             : Sampling seed (default 42; 43 writes into `<arm>_seed43/`)
"""

import argparse
import gc
import hashlib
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

sys.path.insert(0, "/home/shangguanrz/project/pic-edit")
from hr_config import (  # noqa: E402
    ARMS,
    ARM_BY_CODE,
    EXPECTED_QWEN_FP,
    PILOT4_IDS,
    QWEN_MODEL_DIR,
    SERVER_EXP_ROOT,
    SPECIAL6_IDS,
    V2_SFT4000_TEST_NATIVE,
    V2_SFT4000_VAL_NATIVE,
    V2_TRAIN_V1_DIR,
    build_canvas,
    load_all_sample_specs,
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
from evaluate import iou, select  # noqa: E402
from src.evaluation.sdpose import SDPOSE_PYTHON  # noqa: E402
from src.pose_control.native_faceid.encoder import FrozenMultiLevelFaceIDEncoder  # noqa: E402
from src.pose_control.qwen21_full.native_v5.conditioning import reference_inputs  # noqa: E402
from src.pose_control.qwen21_full.native_v5.losses import decode_qwen64  # noqa: E402
from scripts.train.train_qwen21_native_full_v911_faceid_10k import _load_w600k  # noqa: E402


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def bytes_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def load_face_evaluators():
    enc = FrozenMultiLevelFaceIDEncoder(ANTELOPE)
    w600k = _load_w600k(W600)
    return enc, w600k


def eval_face_on_rgb(enc, w600k, rgb_pil: Image.Image, target_box_xyxy, target_lm5, ref_gs, ref_ws, roi_dir: Path, prefix: str):
    """Detect face, save all 4 ROI crop types, and compute identity + geometry + sharpness metrics."""
    roi_dir.mkdir(parents=True, exist_ok=True)
    rgb_np = np.asarray(rgb_pil.convert("RGB"))
    h, w = rgb_np.shape[:2]

    # Always save fixed-target-box crop (catches localization errors even if detector misses)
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

        # 1) Raw pixel ROI (unenhanced, zero resize, zero warp)
        raw_c = raw_box_crop(rgb_np, box, pad_scale=1.45)
        raw_p = roi_dir / f"{prefix}_raw.png"
        raw_c.save(raw_p)

        # 2) Unified 112x112 aligned ROI for recognizer
        face112_bgr = enc.face_align.norm_crop(rgb_np[:, :, ::-1].copy(), landmark=lm5, image_size=112)
        g, _ = enc.encode_aligned_bgr(face112_bgr)
        wv = w600k(face112_bgr)
        face112_pil = Image.fromarray(face112_bgr[:, :, ::-1])
        p112 = roi_dir / f"{prefix}_aligned112.png"
        face112_pil.save(p112)

        # 3) HD 256x256 aligned ROI directly from full-res RGB (NEVER upscaled from 112!)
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
    """Count number of 16x16 latent tokens intersecting the target face box in this canvas."""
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


def run_stage0(exp_root: Path):
    val16, spec6 = load_all_sample_specs()
    all_specs = val16 + spec6

    # Build exact resolution plan per sample x arm, explicitly marking F == D equivalence!
    plan = {}
    for sp in all_specs:
        pid = sp["pair_id"]
        src_hw = tuple(sp["source_rgb"]["hw"])
        tgt_hw = tuple(sp["target_rgb"]["hw"])
        per_arm = {}
        d_sig = None
        for arm in ARMS:
            sc = build_canvas(src_hw, arm.source_res)
            pc = build_canvas(tgt_hw, arm.pose_res)
            oc = build_canvas(tgt_hw, arm.output_res)
            sig = (sc.fingerprint(), pc.fingerprint(), oc.fingerprint())
            equiv = None
            if arm.code == "D":
                d_sig = sig
            elif arm.code == "F" and d_sig is not None and sig == d_sig:
                equiv = "D"
            per_arm[arm.code] = {
                "folder": arm.folder,
                "label": arm.label,
                "source_canvas": sc.metadata(),
                "pose_canvas": pc.metadata(),
                "output_canvas": oc.metadata(),
                "source_token_hw": list(sc.token_hw),
                "pose_token_hw": list(pc.token_hw),
                "output_token_hw": list(oc.token_hw),
                "target_face_tokens": compute_face_token_count(oc, sp["target_bbox_xyxy"]) if sp["target_bbox_xyxy"] else None,
                "equivalent_to": equiv,
            }
        plan[pid] = per_arm

    fp_log = Path(
        "/data/shangguanrz/pic-edit-experiments/one/单人面部身份V2静态注入微调-20261219/20261219T1643Z/logs/fingerprint.log"
    )
    actual_fp = fp_log.read_text().strip() if fp_log.is_file() else None
    assert actual_fp == EXPECTED_QWEN_FP, f"Qwen fingerprint mismatch: {actual_fp}"

    gpus = []
    for i in range(torch.cuda.device_count()):
        free, tot = torch.cuda.mem_get_info(i)
        gpus.append({"index": i, "name": torch.cuda.get_device_name(i), "free_gb": round(free / 1e9, 2), "total_gb": round(tot / 1e9, 2)})

    model_lock = {
        "qwen_model_dir": str(QWEN_MODEL_DIR),
        "qwen_fingerprint_sha256": actual_fp,
        "diffusers_version": __import__("diffusers").__version__,
        "torch_version": torch.__version__,
        "sdpose_python": str(SDPOSE_PYTHON),
        "sdpose_model_dir": "/data/shangguanrz/models/SDpose/SDPose-Wholebody",
        "antelopev2_dir": str(ANTELOPE),
        "w600k_path": str(W600),
        "gpus_at_stage0": gpus,
        "inference_protocol": {
            "adapter": "disabled",
            "sampling_method": "ODE",
            "steps": 40,
            "seed": 42,
            "dtype": "bfloat16",
            "postprocess": "none",
            "profile": "single_2ref",
            "text_encoder_cpu_offload_after_encode": True,
        },
    }

    write_json(exp_root / "data/samples.json", {"val_16": val16, "special_test6": spec6})
    write_json(exp_root / "data/resolution_plan.json", plan)
    write_json(exp_root / "data/model_lock.json", model_lock)
    write_json(
        exp_root / "data/manifest.json",
        {
            "experiment": "原生Qwen高分辨率姿态编辑与人脸身份保持-20261221",
            "pilot4_ids": PILOT4_IDS,
            "val16_ids": [s["pair_id"] for s in val16],
            "special6_ids": SPECIAL6_IDS,
            "arms": [a.to_dict() for a in ARMS],
            "f_equivalent_to_d_val16": [p["pair_id"] for p in val16 if plan[p["pair_id"]]["F"]["equivalent_to"] == "D"],
            "f_distinct_from_d_val16": [p["pair_id"] for p in val16 if plan[p["pair_id"]]["F"]["equivalent_to"] is None],
        },
    )

    # Prepare SDPose GT targets on original full-res target images
    env = os.environ.copy()
    env["CUDA_HOME"] = "/home/shangguanrz/nihaochen/envs/qwen21"
    subprocess.run(
        [str(SDPOSE_PYTHON), str(Path(__file__).with_name("hr_pose.py")), str(exp_root), "--prepare"],
        check=True,
        env=env,
    )
    print(
        f"Stage 0 complete: val_16={len(val16)} (F==D: {sum(plan[s['pair_id']]['F']['equivalent_to']=='D' for s in val16)}, "
        f"F!=D: {sum(plan[s['pair_id']]['F']['equivalent_to'] is None for s in val16)}), special6={len(spec6)}",
        flush=True,
    )


def resolve_pair_list(exp_root: Path, selector: list[str]) -> list[dict]:
    samples = json.loads((exp_root / "data/samples.json").read_text(encoding="utf8"))
    by_id = {s["pair_id"]: s for s in (samples["val_16"] + samples["special_test6"])}
    out = []
    for tok in selector:
        if tok == "pilot4":
            out.extend(by_id[p] for p in PILOT4_IDS)
        elif tok == "val16":
            out.extend(samples["val_16"])
        elif tok == "special6":
            out.extend(samples["special_test6"])
        elif tok == "all":
            out.extend(samples["val_16"] + samples["special_test6"])
        else:
            out.append(by_id[tok])
    # Preserve order, deduplicate
    seen, dedup = set(), []
    for s in out:
        if s["pair_id"] not in seen:
            seen.add(s["pair_id"])
            dedup.append(s)
    return dedup


@torch.no_grad()
def run_vae_audit(exp_root: Path, specs: list[dict]):
    """Section 9: R0..R4 resize & V1..V4 native Qwen VAE encode->decode study on Source and GT."""
    from diffusers import QwenImage21Pipeline

    pipe = QwenImage21Pipeline.from_pretrained(
        str(QWEN_MODEL_DIR), transformer=None, text_encoder=None, dtype=torch.bfloat16, local_files_only=True
    )
    pipe.vae.requires_grad_(False).eval().to("cuda")
    enc, w600k = load_face_evaluators()
    lpips_scorer = OptionalLPIPS(device="cuda")

    out_dir = exp_root / "output/参考图与重建"
    out_dir.mkdir(parents=True, exist_ok=True)
    vae_summary_path = exp_root / "output/metrics/vae_audit.json"
    all_records = json.loads(vae_summary_path.read_text(encoding="utf8")) if vae_summary_path.is_file() else {}

    def vae_roundtrip(pil_rgb: Image.Image, canvas) -> tuple[Image.Image, float, float]:
        t0 = time.monotonic()
        val = pipe.image_processor.preprocess(pil_rgb.convert("RGBA"), width=pil_rgb.width, height=pil_rgb.height)
        val = val.unsqueeze(2).to(device="cuda", dtype=pipe.vae.dtype)
        lat = pipe._encode_vae_image(val, torch.Generator(device="cuda").manual_seed(0))
        t_enc = time.monotonic() - t0
        packed = lat.flatten(3).squeeze(2).transpose(1, 2).contiguous()
        t1 = time.monotonic()
        dec = decode_qwen64(pipe, packed, canvas.canvas_hw)
        t_dec = time.monotonic() - t1
        dec_pil = Image.fromarray((dec[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy())
        return dec_pil, t_enc, t_dec

    configs = [
        ("R0_原图RGB", None, False),
        ("R1_缩放512", "512", False),
        ("V1_VAE512", "512", True),
        ("R2_缩放1024", "1024", False),
        ("V2_VAE1024", "1024", True),
        ("R3_缩放1536", "1536", False),
        ("V3_VAE1536", "1536", True),
        ("R4_原图Padding", "native", False),
        ("V4_VAE原图", "native", True),
    ]

    for sp in specs:
        pid = sp["pair_id"]
        if pid in all_records and len(all_records[pid].get("source", {})) == len(configs):
            print(f"[VAE SKIP] {pid} already complete", flush=True)
            continue
        pdir = out_dir / pid
        pdir.mkdir(parents=True, exist_ok=True)
        pair_res = {"pair_id": pid, "source": {}, "target": {}}

        for role, img_info, lm5_orig, box_orig in [
            ("source", sp["source_rgb"], sp["source_landmarks5"], sp["source_bbox_xyxy"]),
            ("target", sp["target_rgb"], sp["target_landmarks5"], sp["target_bbox_xyxy"]),
        ]:
            orig_pil = Image.open(img_info["path"]).convert("RGB")
            orig_np = np.asarray(orig_pil)
            oh, ow = orig_np.shape[:2]
            # R0 reference embedding & 256 HD aligned face
            r0_bgr112 = enc.face_align.norm_crop(orig_np[:, :, ::-1].copy(), landmark=np.asarray(lm5_orig, np.float32), image_size=112)
            ref_gs, _ = enc.encode_aligned_bgr(r0_bgr112)
            ref_ws = w600k(r0_bgr112)
            r0_256 = np.asarray(align_crop_direct(orig_np, np.asarray(lm5_orig, np.float32), size=256))
            r0_raw = np.asarray(raw_box_crop(orig_np, box_orig, pad_scale=1.45))

            for cname, mode, do_vae in configs:
                t_enc = t_dec = 0.0
                if mode is None:
                    im_unpad = orig_pil
                    canvas_hw = [oh, ow]
                    resized_hw = [oh, ow]
                else:
                    can = build_canvas((oh, ow), mode)
                    im_pad = can.image(orig_pil, fill=(128, 128, 128))
                    if do_vae:
                        im_pad, t_enc, t_dec = vae_roundtrip(im_pad, can)
                    x0, y0, x1, y1 = can.valid_rect
                    im_unpad = im_pad.crop((x0, y0, x1, y1))
                    canvas_hw = list(can.canvas_hw)
                    resized_hw = list(can.resized_hw)

                # Save full reconstructed/resized unpadded image
                full_p = pdir / f"{role}_{cname}.png"
                im_unpad.save(full_p)
                cur_np = np.asarray(im_unpad)
                ch, cw = cur_np.shape[:2]
                sx, sy = cw / float(ow), ch / float(oh)
                box_cur = [box_orig[0] * sx, box_orig[1] * sy, box_orig[2] * sx, box_orig[3] * sy]
                lm5_cur = (np.asarray(lm5_orig, dtype=np.float32) * np.array([sx, sy], dtype=np.float32))

                # Evaluate face metrics & save 4 ROI crops
                fstat = eval_face_on_rgb(
                    enc, w600k, im_unpad, box_cur, lm5_cur, ref_gs, ref_ws, pdir / "roi", f"{role}_{cname}"
                )
                # Also compute direct GT-landmark 256 crop for exact pixel PSNR/SSIM/LPIPS vs R0!
                cur_256 = np.asarray(align_crop_direct(cur_np, lm5_cur, size=256))
                cur_raw_at_r0 = np.asarray(raw_box_crop(cur_np, box_cur, pad_scale=1.45))
                psnr_256, ssim_256 = psnr_ssim_pair(r0_256, cur_256)
                lpips_256 = lpips_scorer.score(r0_256, cur_256)
                psnr_full, ssim_full = psnr_ssim_pair(orig_np, cur_np)

                pair_res[role][cname] = {
                    "mode": mode,
                    "vae_roundtrip": do_vae,
                    "canvas_hw": canvas_hw,
                    "unpadded_hw": [ch, cw],
                    "vae_enc_sec": round(t_enc, 3),
                    "vae_dec_sec": round(t_dec, 3),
                    "full_psnr_vs_R0": psnr_full,
                    "full_ssim_vs_R0": ssim_full,
                    "face256_psnr_vs_R0": psnr_256,
                    "face256_ssim_vs_R0": ssim_256,
                    "face256_lpips_vs_R0": lpips_256,
                    "face": fstat,
                    "image_path": str(full_p),
                }
        all_records[pid] = pair_res
        write_json(vae_summary_path, all_records)
        s_v1 = pair_res["source"]["V1_VAE512"]
        s_v4 = pair_res["source"]["V4_VAE原图"]
        print(
            f"[VAE DONE] {pid}: Src V1(512) w600k={s_v1['face']['w600k']:.4f} psnr256={s_v1['face256_psnr_vs_R0']:.2f} "
            f"| Src V4(native) w600k={s_v4['face']['w600k']:.4f} psnr256={s_v4['face256_psnr_vs_R0']:.2f}",
            flush=True,
        )


@torch.no_grad()
def run_inference(exp_root: Path, specs: list[dict], arm_codes: list[str], seed: int = 42):
    from diffusers import FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_shift, retrieve_timesteps

    plan = json.loads((exp_root / "data/resolution_plan.json").read_text(encoding="utf8"))
    enc, w600k = load_face_evaluators()

    torch.cuda.reset_peak_memory_stats()
    t_load0 = time.monotonic()
    # Load full pipeline on CPU first, move only needed components to GPU per phase (CPU offload text_encoder after encode_prompt)
    pipe = QwenImage21Pipeline.from_pretrained(str(QWEN_MODEL_DIR), dtype=torch.bfloat16, local_files_only=True)
    pipe.text_encoder.requires_grad_(False).eval()
    pipe.transformer.requires_grad_(False).eval()
    pipe.vae.requires_grad_(False).eval()
    t_load_cpu = time.monotonic() - t_load0

    # Keep transformer + vae on GPU during denoising, swap text_encoder on/off GPU cleanly when encoding cache!
    # Even faster: FIRST encode & cache all missing (pair, arm) VLM+VAE conditions with text_encoder+vae on GPU,
    # THEN move text_encoder to CPU & load transformer to GPU once for ALL denoising runs!
    cache_dir = exp_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Identify all jobs needed (skipping F when equivalent to D, recording equivalence cleanly)
    jobs = []
    equiv_jobs = []
    for arm_code in arm_codes:
        arm = ARM_BY_CODE[arm_code]
        folder = arm.folder if seed == 42 else f"{arm.folder}_seed{seed}"
        arm_dir = exp_root / "output" / folder
        arm_dir.mkdir(parents=True, exist_ok=True)
        for sp in specs:
            pid = sp["pair_id"]
            p_arm = plan[pid][arm_code]
            rec_p = arm_dir / f"{pid}.json"
            if rec_p.is_file():
                continue
            if p_arm["equivalent_to"] is not None:
                equiv_jobs.append((sp, arm, arm_dir, p_arm["equivalent_to"]))
                continue
            jobs.append((sp, arm, arm_dir))

    # --- Phase A: Encode missing VLM + VAE condition caches (text_encoder + vae on GPU, transformer on CPU) ---
    need_encode = []
    for sp, arm, _ in jobs:
        ckey = f"{sp['pair_id']}__{arm.code}"
        if not (cache_dir / f"{ckey}.pt").is_file():
            need_encode.append((sp, arm, ckey))

    if need_encode:
        print(f"=== Encoding {len(need_encode)} VLM+VAE condition caches (text_encoder+vae on GPU) ===", flush=True)
        pipe.text_encoder.to("cuda")
        pipe.vae.to("cuda")
        for sp, arm, ckey in need_encode:
            pid = sp["pair_id"]
            src_hw = tuple(sp["source_rgb"]["hw"])
            tgt_hw = tuple(sp["target_rgb"]["hw"])
            src_can = build_canvas(src_hw, arm.source_res)
            pose_can = build_canvas(tgt_hw, arm.pose_res)
            out_can = build_canvas(tgt_hw, arm.output_res)

            src_pil_orig = Image.open(sp["source_rgb"]["path"]).convert("RGB")
            skel_pil_orig = Image.open(sp["raw_skeleton"]["path"]).convert("RGB")
            src_pil = src_can.image(src_pil_orig, fill=(128, 128, 128))
            pose_pil = pose_can.image(skel_pil_orig, fill=(0, 0, 0))
            images = [src_pil, pose_pil]

            # Capture exact VLM processor image_grid_thw & pixel_values shape (Section 7 audit!)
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
                    if hasattr(res, "input_ids") and res.input_ids is not None:
                        vlm_probe["processor_input_ids_len"] = int(res.input_ids.shape[1])
                    return res

                def __getattr__(self, name):
                    return getattr(self._inner, name)

            t_vlm0 = time.monotonic()
            pipe.processor = _ProcProxy(orig_proc)
            try:
                embeds, mask, image_mask = pipe.encode_prompt(sp["prompt_text"], image=images, device="cuda")
            finally:
                pipe.processor = orig_proc
            t_vlm = time.monotonic() - t_vlm0
            if mask is None:
                mask = torch.ones(embeds.shape[:2], device="cuda", dtype=torch.bool)

            t_vae0 = time.monotonic()
            refs = []
            vae_in_shapes = []
            for im in images:
                val = pipe.image_processor.preprocess(im.convert("RGBA"), width=im.width, height=im.height)
                vae_in_shapes.append(list(val.shape))
                val = val.unsqueeze(2).to(device="cuda", dtype=pipe.vae.dtype)
                lat = pipe._encode_vae_image(val, torch.Generator(device="cuda").manual_seed(0))
                refs.append(lat.flatten(3).squeeze(2).transpose(1, 2).cpu().contiguous())
            t_vae_enc = time.monotonic() - t_vae0

            th, tw = out_can.token_hw
            sh, sw = src_can.token_hw
            ph, pw = pose_can.token_hw
            pair_dict = dict(
                qwen_condition_profile="single_2ref",
                reference_latents=torch.cat(refs, 1),
                reference_token_hws=[(sh, sw), (ph, pw)],
                reference_roles=["source", "target_pose"],
                source_latent=refs[0],
                reference_sha256s=[sp["source_rgb"]["sha256"], sp["raw_skeleton"]["sha256"]],
                source_token_hw=(sh, sw),
                target_token_hw=(th, tw),
                prompt_embeds=embeds.cpu().contiguous(),
                prompt_mask=mask.cpu().bool(),
                img_mask=torch.cat((image_mask.cpu().bool(), torch.ones(1, th * tw // 4, dtype=torch.bool)), 1),
                prompt_sha256=sp["prompt_sha256"],
                audit={
                    "src_canvas_wh": [src_pil.width, src_pil.height],
                    "pose_canvas_wh": [pose_pil.width, pose_pil.height],
                    "out_canvas_wh": [out_can.canvas_hw[1], out_can.canvas_hw[0]],
                    "vlm_processor": vlm_probe,
                    "vlm_prompt_embeds_shape": list(embeds.shape),
                    "vlm_image_pad_tokens": int(image_mask.sum().item()),
                    "vae_input_shapes": vae_in_shapes,
                    "src_latent_shape": list(refs[0].shape),
                    "pose_latent_shape": list(refs[1].shape),
                    "vlm_encode_sec": round(t_vlm, 3),
                    "vae_encode_sec": round(t_vae_enc, 3),
                },
            )
            torch.save(pair_dict, cache_dir / f"{ckey}.pt")
            print(
                f"  [ENC {ckey}] src={src_pil.width}x{src_pil.height} pose={pose_pil.width}x{pose_pil.height} "
                f"vlm_grid={vlm_probe.get('image_grid_thw')} vlm_tok={int(image_mask.sum().item())} "
                f"src_lat={refs[0].shape[1]} pose_lat={refs[1].shape[1]} t_vlm={t_vlm:.2f}s t_vae={t_vae_enc:.2f}s",
                flush=True,
            )

        # Offload text_encoder to CPU (100% mathematically lossless — never used in denoising!)
        pipe.text_encoder.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()

    # --- Phase B: Move transformer + vae to GPU and run 40-step ODE denoising ---
    if jobs:
        torch.cuda.reset_peak_memory_stats()
        pipe.transformer.to("cuda")
        pipe.vae.to("cuda")
        model_load_vram_gb = round(torch.cuda.memory_allocated() / (2 ** 30), 3)
        print(f"=== Transformer+VAE loaded on GPU: {model_load_vram_gb} GiB; running {len(jobs)} jobs (seed={seed}) ===", flush=True)

        # Precompute R0 HD source embeddings for every pair
        src_refs = {}
        for sp in specs:
            pid = sp["pair_id"]
            if pid not in src_refs:
                s_np = np.asarray(Image.open(sp["source_rgb"]["path"]).convert("RGB"))
                s112 = enc.face_align.norm_crop(s_np[:, :, ::-1].copy(), landmark=np.asarray(sp["source_landmarks5"], np.float32), image_size=112)
                gs, _ = enc.encode_aligned_bgr(s112)
                ws = w600k(s112)
                src_refs[pid] = (gs, ws)

        for sp, arm, arm_dir in jobs:
            pid = sp["pair_id"]
            ckey = f"{pid}__{arm.code}"
            pair_cpu = torch.load(cache_dir / f"{ckey}.pt", map_location="cpu", weights_only=False)
            audit = pair_cpu.pop("audit")
            pair_dev = {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in pair_cpu.items()}

            tgt_hw = tuple(sp["target_rgb"]["hw"])
            out_can = build_canvas(tgt_hw, arm.output_res)
            th, tw = out_can.token_hw
            dtype = pair_dev["prompt_embeds"].dtype

            torch.cuda.reset_peak_memory_stats()
            oom_err = None
            t_denoise = t_vae_dec = 0.0
            noise_sha = None
            final_pil = padded_pil = None

            try:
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

                padded_pil = Image.fromarray((pixels[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy())
                x0, y0, x1, y1 = out_can.valid_rect
                final_pil = padded_pil.crop((x0, y0, x1, y1))
            except torch.cuda.OutOfMemoryError as exc:
                oom_err = str(exc)
                torch.cuda.empty_cache()

            peak_alloc = round(torch.cuda.max_memory_allocated() / (2 ** 30), 3)
            peak_res = round(torch.cuda.max_memory_reserved() / (2 ** 30), 3)

            # Check bit-exact match of Arm A (padded canvas) against historical sft4000 512 native baseline!
            hist_512_match = None
            padded_path = final_path = None
            padded_sha = final_sha = None
            face_eval = None
            if oom_err is None:
                padded_path = arm_dir / f"{pid}_padded.png"
                final_path = arm_dir / f"{pid}.png"
                padded_pil.save(padded_path)
                final_pil.save(final_path)
                padded_sha = sha256_file(padded_path)
                final_sha = sha256_file(final_path)

                if arm.code == "A" and seed == 42:
                    hist_dir = V2_SFT4000_VAL_NATIVE if sp["split_group"] == "val_16" else V2_SFT4000_TEST_NATIVE
                    hp = hist_dir / f"{pid}.png"
                    if hp.is_file():
                        hist_512_match = (sha256_file(hp) == padded_sha)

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
                roi_dir = exp_root / "output/人脸ROI" / (arm.folder if seed == 42 else f"{arm.folder}_seed{seed}")
                face_eval = eval_face_on_rgb(enc, w600k, final_pil, tbox_cur, tlm_cur, gs, ws, roi_dir, pid)

            joint_seq_len = int(pair_dev["reference_latents"].shape[1] + th * tw + pair_dev["prompt_embeds"].shape[1])
            record = {
                "pair_id": pid,
                "note_id": sp["note_id"],
                "split_group": sp["split_group"],
                "arm": arm.to_dict(),
                "seed": seed,
                "steps": 40,
                "oom": oom_err is not None,
                "oom_error": oom_err,
                "equivalent_to": None,
                "noise_sha256": noise_sha,
                "hist_512_padded_exact_match": hist_512_match,
                "padded_image_path": str(padded_path) if padded_path else None,
                "padded_sha256": padded_sha,
                "final_image_path": str(final_path) if final_path else None,
                "final_sha256": final_sha,
                "decoded_canvas_hw": list(out_can.canvas_hw),
                "final_unpadded_hw": [final_pil.height, final_pil.width] if final_pil else None,
                "target_token_hw": [th, tw],
                "target_tokens": th * tw,
                "target_face_tokens": plan[pid][arm.code]["target_face_tokens"],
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
            }
            write_json(arm_dir / f"{pid}.json", record)
            w_s = f"{face_eval['w600k']:.4f}" if (face_eval and face_eval["w600k"] is not None) else "None"
            g_s = f"{face_eval['glint']:.4f}" if (face_eval and face_eval["glint"] is not None) else "None"
            fw_s = f"{face_eval['face_w_px']}" if (face_eval and face_eval["face_w_px"] is not None) else "None"
            print(
                f"[{arm.code}/s{seed}] {pid} out={record['final_unpadded_hw']} faceW={fw_s}px "
                f"w600k={w_s} glint={g_s} peakVRAM={peak_alloc:.2f}GiB t={t_denoise:.1f}s "
                f"hist512={hist_512_match} oom={record['oom']}",
                flush=True,
            )
            del pair_dev
            torch.cuda.empty_cache()

    # Record F == D equivalence markers cleanly (zero redundant generation!)
    for sp, arm, arm_dir, eq_code in equiv_jobs:
        pid = sp["pair_id"]
        eq_folder = ARM_BY_CODE[eq_code].folder if seed == 42 else f"{ARM_BY_CODE[eq_code].folder}_seed{seed}"
        eq_rec_p = exp_root / "output" / eq_folder / f"{pid}.json"
        if eq_rec_p.is_file():
            eq_rec = json.loads(eq_rec_p.read_text(encoding="utf8"))
            eq_copy = dict(eq_rec)
            eq_copy["arm"] = arm.to_dict()
            eq_copy["equivalent_to"] = eq_code
            write_json(arm_dir / f"{pid}.json", eq_copy)
            print(f"[{arm.code}/s{seed}] {pid} marked equivalent_to={eq_code} (no duplicate generation)", flush=True)

    # Run official SDPose evaluation on each touched arm_dir (free transformer+vae VRAM first)
    pipe.transformer.to("cpu")
    pipe.vae.to("cpu")
    torch.cuda.empty_cache()
    env = os.environ.copy()
    env["CUDA_HOME"] = "/home/shangguanrz/nihaochen/envs/qwen21"
    for arm_code in arm_codes:
        arm = ARM_BY_CODE[arm_code]
        folder = arm.folder if seed == 42 else f"{arm.folder}_seed{seed}"
        arm_dir = exp_root / "output" / folder
        if any(p.name not in ("pose.json", "metrics.json") for p in arm_dir.glob("*.json")):
            subprocess.run(
                [str(SDPOSE_PYTHON), str(Path(__file__).with_name("hr_pose.py")), str(exp_root), "--arm-dir", str(arm_dir)],
                check=True,
                env=env,
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=SERVER_EXP_ROOT)
    parser.add_argument("--stage0", action="store_true")
    parser.add_argument("--vae-audit", action="store_true")
    parser.add_argument("--infer", action="store_true")
    parser.add_argument("--pairs", nargs="*", default=["pilot4"])
    parser.add_argument("--arms", nargs="*", default=["D", "A"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.stage0:
        run_stage0(args.out)
    if args.vae_audit:
        specs = resolve_pair_list(args.out, args.pairs)
        run_vae_audit(args.out, specs)
    if args.infer:
        specs = resolve_pair_list(args.out, args.pairs)
        run_inference(args.out, specs, args.arms, seed=args.seed)


if __name__ == "__main__":
    main()
