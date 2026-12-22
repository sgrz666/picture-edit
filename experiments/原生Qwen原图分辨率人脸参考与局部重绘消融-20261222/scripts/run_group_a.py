#!/usr/bin/env python3
"""Stage 0 Lock + Group A (HD Face Reference Ablation A0..A6) + Multi-Seed Support.

Runs strictly zero-Adapter, zero-LoRA, native original resolution (native_pad pad_multiple=32),
40-step ODE, bfloat16, reusing upstream D (4_原图输入原图输出) for A0 after full integrity check.

Usage:
  CUDA_VISIBLE_DEVICES=2 /home/shangguanrz/nihaochen/envs/qwen21/bin/python run_group_a.py \
      --init-lock --arms A0 A0p A1 A2 A3 --pairs pilot8 --seed 42
  CUDA_VISIBLE_DEVICES=0 /home/shangguanrz/nihaochen/envs/qwen21/bin/python run_group_a.py \
      --arms A4 A5 A6 --pairs pilot8 --seed 42
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_config import (  # noqa: E402
    ANTELOPE_DIR,
    EXPECTED_QWEN_FP,
    EXPECTED_UNION_SHA,
    EXPECTED_V2_SHA,
    GROUP_A_ARMS,
    GROUP_A_BY_CODE,
    PILOT8_IDS,
    QWEN_MODEL_DIR,
    REPO_ROOT,
    SDPOSE_MODEL_DIR,
    SDPOSE_PYTHON,
    SERVER_EXP_ROOT,
    UNION_CKPT_PATH,
    UPSTREAM_HR_ROOT,
    V2_CKPT_PATH,
    V2_TRAIN_V1_DIR,
    W600K_PATH,
    build_ref3_image,
    load_val16_specs,
    sha256_bytes,
    sha256_file,
    text_sha256,
    write_json,
)

HR_SCRIPTS = UPSTREAM_HR_ROOT / "scripts"
if not HR_SCRIPTS.is_dir():
    HR_SCRIPTS = REPO_ROOT / "experiments/原生Qwen高分辨率姿态编辑与人脸身份保持-20261221/scripts"
sys.path.insert(0, str(HR_SCRIPTS))
from hr_metrics import align_crop_direct, raw_box_crop, sharpness_metrics  # noqa: E402

sys.path.insert(0, str(V2_TRAIN_V1_DIR))
from evaluate import select  # noqa: E402
from src.data.canvas_contract import native_pad  # noqa: E402
from src.pose_control.native_faceid.encoder import FrozenMultiLevelFaceIDEncoder  # noqa: E402
from src.pose_control.qwen21_full.native_v5.conditioning import reference_inputs  # noqa: E402
from src.pose_control.qwen21_full.native_v5.losses import decode_qwen64  # noqa: E402
from scripts.train.train_qwen21_native_full_v911_faceid_10k import _load_w600k  # noqa: E402


def build_transformer_inputs(pair: dict, noisy_target: torch.Tensor, sigma: torch.Tensor) -> dict:
    """Exact Qwen-Image-2.1 transformer input assembly with strict VLM-to-VAE 4x slot verification."""
    grids = pair["reference_token_hws"]
    ref = pair["reference_latents"]
    count = sum(h * w for h, w in grids)
    assert ref.shape == (1, count, 64), f"Ref latent shape {ref.shape} != (1, {count}, 64)"
    th, tw = pair["target_token_hw"]
    assert noisy_target.shape == (1, th * tw, 64), f"Target latent shape {noisy_target.shape} != (1, {th*tw}, 64)"
    mask = pair["img_mask"]
    assert int(mask.sum().item()) * 4 == count + th * tw, (
        f"VLM image slot mismatch: img_mask*4={int(mask.sum().item())*4} != ref+tgt={count+th*tw} (grids={grids})"
    )
    return dict(
        hidden_states=torch.cat((ref, noisy_target), 1),
        timestep=sigma,
        encoder_hidden_states=pair["prompt_embeds"],
        encoder_hidden_states_mask=pair["prompt_mask"],
        img_shapes=[[(1, h, w) for h, w in grids] + [(1, th, tw)]],
        img_mask=mask,
        return_dict=False,
    )


def load_face_evaluators():
    enc = FrozenMultiLevelFaceIDEncoder(str(ANTELOPE_DIR))
    w600k = _load_w600k(str(W600K_PATH))
    return enc, w600k


def nonface_pixel_diff(gen_pil: Image.Image, base_pil: Image.Image, target_box_xyxy, expand: float = 1.6) -> dict:
    """Measure L1 / RMSE inside and outside expanded face box relative to A0 native baseline."""
    g = np.asarray(gen_pil.convert("RGB"), dtype=np.float32) / 255.0
    b = np.asarray(base_pil.convert("RGB"), dtype=np.float32) / 255.0
    if g.shape != b.shape:
        return {"shape_mismatch": True}
    h, w = g.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in target_box_xyxy]
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    bw, bh = (x2 - x1) * expand, (y2 - y1) * expand
    fx1, fy1 = max(0, int(round(cx - 0.5 * bw))), max(0, int(round(cy - 0.5 * bh)))
    fx2, fy2 = min(w, int(round(cx + 0.5 * bw))), min(h, int(round(cy + 0.5 * bh)))
    mask = np.zeros((h, w), dtype=bool)
    mask[fy1:fy2, fx1:fx2] = True
    diff = np.abs(g - b)
    out_l1 = float(diff[~mask].mean()) if (~mask).any() else 0.0
    in_l1 = float(diff[mask].mean()) if mask.any() else 0.0
    full_l1 = float(diff.mean())
    return {
        "outside_face_l1": round(out_l1, 5),
        "inside_face_l1": round(in_l1, 5),
        "full_image_l1": round(full_l1, 5),
        "face_excl_box_xyxy": [fx1, fy1, fx2, fy2],
    }


def eval_face_extended(
    enc,
    w600k,
    rgb_pil: Image.Image,
    target_box_xyxy,
    target_lm5,
    src_gs,
    src_ws,
    donor_gs,
    donor_ws,
    roi_dir: Path,
    prefix: str,
) -> dict:
    """Evaluate face detection, GlintR100 & w600k vs Source AND Donor, 5pt NME, sharpness, and save 4 ROIs."""
    roi_dir.mkdir(parents=True, exist_ok=True)
    rgb_np = np.asarray(rgb_pil.convert("RGB"))
    h, w = rgb_np.shape[:2]

    fixed_crop = raw_box_crop(rgb_np, target_box_xyxy, pad_scale=1.45)
    fixed_p = roi_dir / f"{prefix}_fixedbox.png"
    fixed_crop.save(fixed_p)

    dets = enc.detect_faces(rgb_pil)
    face = select(dets, target_box_xyxy)
    out = {
        "detected_count": len(dets),
        "assigned": face is not None,
        "glint": None,
        "w600k": None,
        "glint_vs_donor": None,
        "w600k_vs_donor": None,
        "nme": None,
        "center_err_norm": None,
        "face_w_px": None,
        "face_h_px": None,
        "face_area_px2": None,
        "eye_mouth_ratio": None,
        "sharpness_raw_roi": None,
        "sharpness_std256": None,
        "sharpness_112": None,
        "fixedbox_sharpness": sharpness_metrics(fixed_crop),
        "roi_paths": {"fixedbox": str(fixed_p)},
    }
    if face is not None:
        lm5 = np.asarray(face["landmarks5"], dtype=np.float32)
        box = [float(x) for x in face["box"]]
        fw, fh = box[2] - box[0], box[3] - box[1]
        a112_bgr = enc.face_align.norm_crop(rgb_np[:, :, ::-1].copy(), landmark=lm5, image_size=112)
        g_emb, _ = enc.encode_aligned_bgr(a112_bgr)
        w_emb = w600k(a112_bgr)

        tlm = np.asarray(target_lm5, dtype=np.float32)
        inter_eye = float(np.linalg.norm(tlm[1] - tlm[0]))
        nme = float(np.linalg.norm(lm5 - tlm, axis=1).mean() / max(inter_eye, 1.0))

        gcx, gcy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
        tcx = 0.5 * (target_box_xyxy[0] + target_box_xyxy[2])
        tcy = 0.5 * (target_box_xyxy[1] + target_box_xyxy[3])
        cerr = float(np.hypot(gcx - tcx, gcy - tcy) / np.hypot(w, h))

        # Simple geometric proxy for mouth width / inter-eye distance
        mouth_w = float(np.linalg.norm(lm5[4] - lm5[3]))
        gen_eye = float(np.linalg.norm(lm5[1] - lm5[0]))
        em_ratio = round(mouth_w / max(gen_eye, 1.0), 4)

        raw_crop = raw_box_crop(rgb_np, box, pad_scale=1.45)
        raw_p = roi_dir / f"{prefix}_raw.png"
        raw_crop.save(raw_p)

        a256_pil = align_crop_direct(rgb_np, lm5, size=256)
        a256_p = roi_dir / f"{prefix}_aligned256.png"
        a256_pil.save(a256_p)

        a112_pil = Image.fromarray(a112_bgr[:, :, ::-1])
        a112_p = roi_dir / f"{prefix}_aligned112.png"
        a112_pil.save(a112_p)

        out.update(
            glint=round(float(g_emb @ src_gs), 5),
            w600k=round(float(w_emb @ src_ws), 5),
            glint_vs_donor=round(float(g_emb @ donor_gs), 5) if donor_gs is not None else None,
            w600k_vs_donor=round(float(w_emb @ donor_ws), 5) if donor_ws is not None else None,
            nme=round(nme, 5),
            center_err_norm=round(cerr, 5),
            face_w_px=round(fw, 2),
            face_h_px=round(fh, 2),
            face_area_px2=round(fw * fh, 1),
            eye_mouth_ratio=em_ratio,
            sharpness_raw_roi=sharpness_metrics(raw_crop),
            sharpness_std256=sharpness_metrics(a256_pil),
            sharpness_112=sharpness_metrics(a112_pil),
            roi_paths={
                "fixedbox": str(fixed_p),
                "raw": str(raw_p),
                "aligned256": str(a256_p),
                "aligned112": str(a112_p),
            },
        )
    return out


def init_experiment_lock(exp_root: Path):
    """Initialize data/{model_lock.json, samples.json, manifest.json} and copy SDPose GT lock."""
    import diffusers

    exp_root.mkdir(parents=True, exist_ok=True)
    for sub in ("data", "cache", "output", "output/人脸ROI", "output/参考图裁剪", "output/metrics", "report", "logs"):
        (exp_root / sub).mkdir(parents=True, exist_ok=True)

    fp_log = Path(
        "/data/shangguanrz/pic-edit-experiments/one/单人面部身份V2静态注入微调-20261219/20261219T1643Z/logs/fingerprint.log"
    )
    qwen_fp = fp_log.read_text(encoding="utf8").strip()
    assert qwen_fp == EXPECTED_QWEN_FP, f"Qwen FP mismatch: {qwen_fp}"

    v2_sha = sha256_file(V2_CKPT_PATH)
    assert v2_sha == EXPECTED_V2_SHA, f"V2 SHA mismatch: {v2_sha}"

    union_exists = UNION_CKPT_PATH.is_file()
    union_sha = sha256_file(UNION_CKPT_PATH) if union_exists else None

    gpus = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            gpus.append(
                {
                    "index": i,
                    "name": torch.cuda.get_device_name(i),
                    "free_gib": round(free / 1024**3, 2),
                    "total_gib": round(total / 1024**3, 2),
                }
            )

    git_head = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    canvas_sha = sha256_file(REPO_ROOT / "src/data/canvas_contract.py")

    lock = {
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "server_git_head": git_head,
        "canvas_contract_sha256": canvas_sha,
        "qwen_model_dir": str(QWEN_MODEL_DIR),
        "qwen_fingerprint_sha256": qwen_fp,
        "diffusers_version": diffusers.__version__,
        "torch_version": torch.__version__,
        "v2_checkpoint": str(V2_CKPT_PATH),
        "v2_checkpoint_sha256": v2_sha,
        "union_checkpoint": str(UNION_CKPT_PATH),
        "union_checkpoint_exists": union_exists,
        "union_checkpoint_sha256": union_sha,
        "expected_union_sha256": EXPECTED_UNION_SHA,
        "sdpose_python": str(SDPOSE_PYTHON),
        "sdpose_model_dir": str(SDPOSE_MODEL_DIR),
        "antelopev2_dir": str(ANTELOPE_DIR),
        "w600k_path": str(W600K_PATH),
        "gpus_snapshot": gpus,
        "protocol": {
            "steps": 40,
            "sampling_method": "ODE",
            "main_seed": 42,
            "stability_seeds": [43, 44],
            "dtype": "bfloat16",
            "canvas_policy": "native_pad(pad_multiple=32, center=False)",
            "adapter": "disabled (Group A/B); V2 diagnostic only (Group C)",
            "lora": "disabled",
            "postprocess": "disabled",
        },
    }
    write_json(exp_root / "data/model_lock.json", lock)

    specs = load_val16_specs()
    write_json(exp_root / "data/samples.json", {"val_16": specs, "pilot8_ids": PILOT8_IDS})

    # Copy upstream SDPose GT targets so hr_pose.py works out-of-the-box
    up_gt = UPSTREAM_HR_ROOT / "output/metrics/sdpose_gt_targets.json"
    dst_gt = exp_root / "output/metrics/sdpose_gt_targets.json"
    if up_gt.is_file() and not dst_gt.is_file():
        shutil.copy2(up_gt, dst_gt)

    manifest = {
        "experiment": "原生Qwen原图分辨率人脸参考与局部重绘消融-20261222",
        "upstream_experiment": str(UPSTREAM_HR_ROOT),
        "pilot8_ids": PILOT8_IDS,
        "val16_ids": [sp["pair_id"] for sp in specs],
        "group_a_arms": GROUP_A_ARMS,
    }
    write_json(exp_root / "data/manifest.json", manifest)
    print(f"[LOCK] Initialized {exp_root} | val_16={len(specs)} | union_ready={union_exists}", flush=True)


def prepare_reference_crops_and_embeddings(exp_root: Path, specs: list[dict], enc, w600k):
    """Precompute source/donor ArcFace embeddings & export canonical R0 Source/GT ROIs."""
    by_id = {sp["pair_id"]: sp for sp in specs}
    ref_embs = {}
    ref_roi_dir = exp_root / "output/人脸ROI/参考真值"
    ref_roi_dir.mkdir(parents=True, exist_ok=True)
    for sp in specs:
        pid = sp["pair_id"]
        src_pil = Image.open(sp["source_rgb"]["path"]).convert("RGB")
        src_np = np.asarray(src_pil)
        slm = np.asarray(sp["source_landmarks5"], dtype=np.float32)
        s112 = enc.face_align.norm_crop(src_np[:, :, ::-1].copy(), landmark=slm, image_size=112)
        gs, _ = enc.encode_aligned_bgr(s112)
        ws = w600k(s112)
        ref_embs[pid] = (gs, ws)

        # Save source & target GT unenhanced ROIs once for offline HTMLs
        if not (ref_roi_dir / f"{pid}_src_aligned256.png").is_file():
            raw_box_crop(src_np, sp["source_bbox_xyxy"], pad_scale=1.45).save(ref_roi_dir / f"{pid}_src_raw.png")
            align_crop_direct(src_np, slm, size=256).save(ref_roi_dir / f"{pid}_src_aligned256.png")
            Image.fromarray(s112[:, :, ::-1]).save(ref_roi_dir / f"{pid}_src_aligned112.png")
        if not (ref_roi_dir / f"{pid}_gt_aligned256.png").is_file():
            gt_pil = Image.open(sp["target_rgb"]["path"]).convert("RGB")
            gt_np = np.asarray(gt_pil)
            tlm = np.asarray(sp["target_landmarks5"], dtype=np.float32)
            t112 = enc.face_align.norm_crop(gt_np[:, :, ::-1].copy(), landmark=tlm, image_size=112)
            raw_box_crop(gt_np, sp["target_bbox_xyxy"], pad_scale=1.45).save(ref_roi_dir / f"{pid}_gt_raw.png")
            align_crop_direct(gt_np, tlm, size=256).save(ref_roi_dir / f"{pid}_gt_aligned256.png")
            Image.fromarray(t112[:, :, ::-1]).save(ref_roi_dir / f"{pid}_gt_aligned112.png")
    return ref_embs, by_id


def reuse_or_verify_a0(exp_root: Path, specs: list[dict], ref_embs: dict, enc, w600k, seed: int = 42):
    """Reuse verified upstream D (4_原图输入原图输出) for A0 (seed 42 or 43 if present)."""
    arm = GROUP_A_BY_CODE["A0"]
    folder = arm["folder"] if seed == 42 else f"{arm['folder']}_seed{seed}"
    arm_dir = exp_root / "output" / folder
    arm_dir.mkdir(parents=True, exist_ok=True)
    up_folder = "4_原图输入原图输出" if seed == 42 else f"4_原图输入原图输出_seed{seed}"
    up_dir = UPSTREAM_HR_ROOT / "output" / up_folder
    roi_dir = exp_root / "output/人脸ROI" / folder

    missing = []
    for sp in specs:
        pid = sp["pair_id"]
        dst_rec = arm_dir / f"{pid}.json"
        dst_png = arm_dir / f"{pid}.png"
        if dst_rec.is_file() and dst_png.is_file():
            continue
        up_rec_p = up_dir / f"{pid}.json"
        up_png_p = up_dir / f"{pid}.png"
        if not (up_rec_p.is_file() and up_png_p.is_file()):
            missing.append(sp)
            continue
        up_rec = json.loads(up_rec_p.read_text(encoding="utf8"))
        # Strict provenance verification before reuse
        assert up_rec["seed"] == seed and up_rec["steps"] == 40
        assert up_rec["final_unpadded_hw"] == sp["target_rgb"]["hw"], f"A0 HW mismatch {pid}"
        assert sha256_file(up_png_p) == up_rec["final_sha256"], f"A0 SHA mismatch {pid}"

        shutil.copy2(up_png_p, dst_png)
        img = Image.open(dst_png).convert("RGB")
        gs, ws = ref_embs[pid]
        d_gs, d_ws = ref_embs[sp["donor_id"]]
        fe = eval_face_extended(
            enc, w600k, img, sp["target_bbox_xyxy"], sp["target_landmarks5"], gs, ws, d_gs, d_ws, roi_dir, pid
        )
        rec = dict(up_rec)
        rec["arm"] = arm
        rec["reused_from"] = str(up_png_p)
        rec["final_image_path"] = str(dst_png)
        rec["prompt_text"] = arm["prompt"]
        rec["prompt_sha256"] = text_sha256(arm["prompt"])
        rec["face"] = fe
        rec["nonface_vs_a0"] = {"outside_face_l1": 0.0, "inside_face_l1": 0.0, "full_image_l1": 0.0}
        write_json(dst_rec, rec)
        print(f"[A0/s{seed}] reused {pid} sha={up_rec['final_sha256'][:12]} w600k={fe['w600k']} glint={fe['glint']}", flush=True)
    up_pose = up_dir / "pose.json"
    if up_pose.is_file() and not (arm_dir / "pose.json").is_file():
        shutil.copy2(up_pose, arm_dir / "pose.json")
    return missing


@torch.no_grad()
def run_group_a(exp_root: Path, specs: list[dict], arm_codes: list[str], seed: int = 42, force: bool = False):
    from diffusers import FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_shift, retrieve_timesteps

    all_specs = load_val16_specs()
    enc, w600k = load_face_evaluators()
    ref_embs, by_id = prepare_reference_crops_and_embeddings(exp_root, all_specs, enc, w600k)

    # Always make sure A0 exists first for non-face diff computation
    a0_missing = reuse_or_verify_a0(exp_root, specs, ref_embs, enc, w600k, seed=seed)

    # Build pending jobs
    jobs = []
    for code in arm_codes:
        arm = GROUP_A_BY_CODE[code]
        folder = arm["folder"] if seed == 42 else f"{arm['folder']}_seed{seed}"
        arm_dir = exp_root / "output" / folder
        arm_dir.mkdir(parents=True, exist_ok=True)
        if code == "A0":
            # Only generate A0 if missing upstream (e.g. seed=43/44)
            for sp in a0_missing:
                jobs.append((sp, arm, arm_dir, folder))
            continue
        for sp in specs:
            pid = sp["pair_id"]
            if (arm_dir / f"{pid}.json").is_file() and (arm_dir / f"{pid}.png").is_file() and not force:
                continue
            jobs.append((sp, arm, arm_dir, folder))

    if not jobs:
        print(f"All requested Group A jobs for {arm_codes} seed={seed} already completed.", flush=True)
        return

    cache_dir = exp_root / "cache"
    crop_save_dir = exp_root / "output/参考图裁剪"
    cache_dir.mkdir(parents=True, exist_ok=True)
    crop_save_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Loading Qwen-Image-2.1 on CPU (pending Group A jobs={len(jobs)}, seed={seed}) ===", flush=True)
    pipe = QwenImage21Pipeline.from_pretrained(str(QWEN_MODEL_DIR), dtype=torch.bfloat16, local_files_only=True)
    pipe.text_encoder.requires_grad_(False).eval()
    pipe.transformer.requires_grad_(False).eval()
    pipe.vae.requires_grad_(False).eval()
    pipe.set_progress_bar_config(disable=True)

    # Phase A: VLM + VAE condition encoding (independent of seed!)
    need_encode = []
    seen_ckey = set()
    for sp, arm, _, _ in jobs:
        ckey = f"{sp['pair_id']}__{arm['code']}"
        if ckey in seen_ckey:
            continue
        seen_ckey.add(ckey)
        if not (cache_dir / f"{ckey}.pt").is_file() or force:
            need_encode.append((sp, arm, ckey))

    if need_encode:
        print(f"=== Phase A: Encoding {len(need_encode)} condition bundles (text_encoder+vae on GPU) ===", flush=True)
        pipe.text_encoder.to("cuda")
        pipe.vae.to("cuda")
        for sp, arm, ckey in need_encode:
            pid = sp["pair_id"]
            src_hw = tuple(sp["source_rgb"]["hw"])
            tgt_hw = tuple(sp["target_rgb"]["hw"])
            src_can = native_pad(src_hw, pad_multiple=32, center=False)
            pose_can = native_pad(tgt_hw, pad_multiple=32, center=False)
            out_can = native_pad(tgt_hw, pad_multiple=32, center=False)

            src_pil = src_can.image(Image.open(sp["source_rgb"]["path"]).convert("RGB"), fill=(128, 128, 128))
            pose_pil = pose_can.image(Image.open(sp["raw_skeleton"]["path"]).convert("RGB"), fill=(0, 0, 0))

            images = [src_pil, pose_pil]
            roles = ["source", "target_pose"]
            ref_shas = [sp["source_rgb"]["sha256"], sp["raw_skeleton"]["sha256"]]
            ref_token_hws = [src_can.token_hw, pose_can.token_hw]
            ref3_meta = None
            ref3_saved_path = None

            if arm["n_ref"] == 3:
                donor_sp = by_id[sp["donor_id"]]
                ref3_pil, ref3_meta = build_ref3_image(arm["ref3_mode"], sp, donor_sp, src_pil)
                ref3_p = crop_save_dir / f"{pid}__{arm['code']}_ref3.png"
                ref3_pil.save(ref3_p)
                ref3_saved_path = str(ref3_p)
                ref3_sha = sha256_file(ref3_p)
                ref3_meta["saved_path"] = ref3_saved_path
                ref3_meta["sha256"] = ref3_sha
                images.append(ref3_pil)
                roles.append(f"ref3_{arm['ref3_mode']}")
                ref_shas.append(ref3_sha)
                assert ref3_pil.width % 32 == 0 and ref3_pil.height % 32 == 0, f"ref3 not mod32: {ref3_pil.size}"
                ref_token_hws.append((ref3_pil.height // 16, ref3_pil.width // 16))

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
                embeds, mask, image_mask = pipe.encode_prompt(arm["prompt"], image=images, device="cuda")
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
            # Verify VLM grid per image (audit whether adding 3rd ref downscales image 1 or image 2!)
            vlm_grids = vlm_probe.get("image_grid_thw", [])
            vlm_tokens_per_img = [int((g[0] * g[1] * g[2]) // 4) for g in vlm_grids] if vlm_grids else []
            ref_vae_total = sum(int(r.shape[1]) for r in refs)
            vlm_pad_total = int(image_mask.sum().item())
            assert vlm_pad_total * 4 == ref_vae_total, (
                f"VLM/VAE token mismatch for {ckey}: vlm_pad*4={vlm_pad_total*4} != vae={ref_vae_total}, "
                f"grids={vlm_grids}, vae_toks={[int(r.shape[1]) for r in refs]}"
            )

            pair_dict = dict(
                qwen_condition_profile="single_3ref_face" if arm["n_ref"] == 3 else "single_2ref",
                reference_latents=torch.cat(refs, 1),
                reference_token_hws=ref_token_hws,
                reference_roles=roles,
                source_latent=refs[0],
                reference_sha256s=ref_shas,
                source_token_hw=src_can.token_hw,
                target_token_hw=(th, tw),
                prompt_embeds=embeds.cpu().contiguous(),
                prompt_mask=mask.cpu().bool(),
                img_mask=torch.cat((image_mask.cpu().bool(), torch.ones(1, th * tw // 4, dtype=torch.bool)), 1),
                prompt_sha256=text_sha256(arm["prompt"]),
                audit={
                    "src_canvas_wh": [src_pil.width, src_pil.height],
                    "pose_canvas_wh": [pose_pil.width, pose_pil.height],
                    "out_canvas_wh": [out_can.canvas_hw[1], out_can.canvas_hw[0]],
                    "ref3_meta": ref3_meta,
                    "vlm_processor": vlm_probe,
                    "vlm_tokens_per_img": vlm_tokens_per_img,
                    "vlm_image_pad_tokens": int(image_mask.sum().item()),
                    "vlm_prompt_embeds_shape": list(embeds.shape),
                    "vae_input_shapes": vae_in_shapes,
                    "vae_latent_tokens_per_img": [int(r.shape[1]) for r in refs],
                    "vlm_encode_sec": round(t_vlm, 3),
                    "vae_encode_sec": round(t_vae_enc, 3),
                },
            )
            torch.save(pair_dict, cache_dir / f"{ckey}.pt")
            print(
                f"  [ENC {ckey}] grids={vlm_grids} vlm_toks={vlm_tokens_per_img} "
                f"vae_toks={[int(r.shape[1]) for r in refs]} t_vlm={t_vlm:.2f}s t_vae={t_vae_enc:.2f}s",
                flush=True,
            )

        pipe.text_encoder.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()

    # Phase B: 40-step ODE denoising on GPU
    torch.cuda.reset_peak_memory_stats()
    pipe.transformer.to("cuda")
    pipe.vae.to("cuda")
    model_load_vram = round(torch.cuda.memory_allocated() / 1024**3, 3)
    print(f"=== Phase B: Denoising {len(jobs)} jobs (model_vram={model_load_vram} GiB, seed={seed}) ===", flush=True)

    touched_dirs = set()
    for sp, arm, arm_dir, folder in jobs:
        pid = sp["pair_id"]
        ckey = f"{pid}__{arm['code']}"
        pair_cpu = torch.load(cache_dir / f"{ckey}.pt", map_location="cpu", weights_only=False)
        audit = pair_cpu.pop("audit")
        pair_dev = {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in pair_cpu.items()}

        tgt_hw = tuple(sp["target_rgb"]["hw"])
        out_can = native_pad(tgt_hw, pad_multiple=32, center=False)
        th, tw = out_can.token_hw
        dtype = pair_dev["prompt_embeds"].dtype

        torch.cuda.reset_peak_memory_stats()
        oom_err = None
        t_denoise = t_vae_dec = 0.0
        noise_sha = None
        final_pil = None

        try:
            gen = torch.Generator(device="cuda").manual_seed(seed)
            noise = torch.randn((1, 1, 64, th, tw), device="cuda", dtype=dtype, generator=gen)
            noise_sha = sha256_bytes(np.ascontiguousarray(noise.float().cpu().numpy()).tobytes())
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
                values = build_transformer_inputs(pair_dev, latent, latent.new_tensor([sigma]))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vel = pipe.transformer(**values)[0][:, -th * tw :]
                latent = sched.step(vel, t, latent, return_dict=False)[0].to(dtype)
                del values, vel
            torch.cuda.synchronize()
            t_denoise = time.monotonic() - t0
            del noise
            torch.cuda.empty_cache()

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

        peak_alloc = round(torch.cuda.max_memory_allocated() / 1024**3, 3)
        peak_res = round(torch.cuda.max_memory_reserved() / 1024**3, 3)

        final_path = final_sha = face_eval = nonface = None
        if oom_err is None and final_pil is not None:
            final_path = arm_dir / f"{pid}.png"
            final_pil.save(final_path)
            final_sha = sha256_file(final_path)
            gs, ws = ref_embs[pid]
            d_gs, d_ws = ref_embs[sp["donor_id"]]
            roi_dir = exp_root / "output/人脸ROI" / folder
            face_eval = eval_face_extended(
                enc, w600k, final_pil, sp["target_bbox_xyxy"], sp["target_landmarks5"], gs, ws, d_gs, d_ws, roi_dir, pid
            )
            a0_folder = GROUP_A_BY_CODE["A0"]["folder"] if seed == 42 else f"{GROUP_A_BY_CODE['A0']['folder']}_seed{seed}"
            a0_png = exp_root / "output" / a0_folder / f"{pid}.png"
            if a0_png.is_file():
                nonface = nonface_pixel_diff(final_pil, Image.open(a0_png).convert("RGB"), sp["target_bbox_xyxy"])

        joint_seq_len = int(pair_dev["reference_latents"].shape[1] + th * tw + pair_dev["prompt_embeds"].shape[1])
        record = {
            "pair_id": pid,
            "note_id": sp["note_id"],
            "donor_id": sp["donor_id"],
            "arm": arm,
            "seed": seed,
            "steps": 40,
            "oom": oom_err is not None,
            "oom_error": oom_err,
            "noise_sha256": noise_sha,
            "final_image_path": str(final_path) if final_path else None,
            "final_sha256": final_sha,
            "decoded_canvas_hw": list(out_can.canvas_hw),
            "final_unpadded_hw": [final_pil.height, final_pil.width] if final_pil else None,
            "target_token_hw": [th, tw],
            "target_tokens": th * tw,
            "joint_transformer_seq_len": joint_seq_len,
            "audit": audit,
            "resources": {
                "model_load_vram_gib": model_load_vram,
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
            "nonface_vs_a0": nonface,
        }
        write_json(arm_dir / f"{pid}.json", record)
        touched_dirs.add(arm_dir)
        w_s = f"{face_eval['w600k']:.4f}" if (face_eval and face_eval["w600k"] is not None) else "None"
        g_s = f"{face_eval['glint']:.4f}" if (face_eval and face_eval["glint"] is not None) else "None"
        dw_s = f"{face_eval['w600k_vs_donor']:.4f}" if (face_eval and face_eval["w600k_vs_donor"] is not None) else "None"
        nf_s = f"{nonface['outside_face_l1']:.4f}" if (nonface and "outside_face_l1" in nonface) else "NA"
        print(
            f"[{arm['code']}/s{seed}] {pid} w600k={w_s} glint={g_s} donor_w={dw_s} "
            f"outL1={nf_s} seq={joint_seq_len} peak={peak_alloc:.2f}GiB t={t_denoise:.1f}s oom={record['oom']}",
            flush=True,
        )
        del pair_dev
        torch.cuda.empty_cache()

    pipe.transformer.to("cpu")
    pipe.vae.to("cpu")
    torch.cuda.empty_cache()

    # Official SDPose evaluation on all touched arm dirs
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
    ap.add_argument("--init-lock", action="store_true")
    ap.add_argument("--arms", nargs="*", default=["A0", "A0p", "A1", "A2", "A3", "A4", "A5", "A6"])
    ap.add_argument("--pairs", nargs="*", default=["pilot8"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.init_lock or not (args.out / "data/samples.json").is_file():
        init_experiment_lock(args.out)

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

    run_group_a(args.out, specs, args.arms, seed=args.seed, force=args.force)


if __name__ == "__main__":
    main()
