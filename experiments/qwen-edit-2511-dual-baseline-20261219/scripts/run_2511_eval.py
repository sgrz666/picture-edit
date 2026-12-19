#!/usr/bin/env python3
"""Memory-safe two-stage inference for Qwen-Image-Edit-2511 on the 4 holdout dual-person pairs.

Stage 1: Load only text_encoder + processor + tokenizer on the selected GPU (~16 GB VRAM),
         encode positive/negative prompts + resized condition images, move embeds to CPU,
         and free text_encoder completely.
Stage 2: Load transformer + vae + scheduler. Put transformer with accelerate `max_memory`
         (or group offload fallback) so peak VRAM stays well inside free GPU memory and
         host RAM stays well below available RAM.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def adapt_prompt_for_2511(prompt: str) -> str:
    # QwenImageEditPlusPipeline prepends "Picture 1: <|vision_start|>...Picture 2: <|vision_start|>..."
    return prompt.replace("<image1>", "Picture 1").replace("<image2>", "Picture 2")


def pick_gpu(min_free_gb: float, requested: int | None) -> int:
    count = torch.cuda.device_count()
    if count == 0:
        raise RuntimeError("No CUDA devices visible")
    infos = []
    indices = [requested] if requested is not None else list(range(count))
    for i in indices:
        try:
            free_b, total_b = torch.cuda.mem_get_info(i)
            infos.append((i, free_b / 1e9, total_b / 1e9))
        except Exception as exc:
            print(f"gpu{i}: probe failed ({exc})", flush=True)
    print("Live GPU free memory:", [(i, round(f, 2), round(t, 2)) for i, f, t in infos], flush=True)
    if not infos:
        raise RuntimeError("No probeable CUDA devices available")
    if requested is not None:
        i, f, t = infos[0]
        if f < min_free_gb:
            raise RuntimeError(f"Requested gpu{i} has only {f:.2f} GB free (< {min_free_gb} GB)")
        return i
    best = max(infos, key=lambda x: x[1])
    if best[1] < min_free_gb:
        raise RuntimeError(f"No GPU has >= {min_free_gb} GB free (best: gpu{best[0]} {best[1]:.2f} GB)")
    return best[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-dir",
        default="/data/shangguanrz/models/Qwen-Image-Edit-20B",
        help="Path to Qwen/Qwen-Image-Edit-2511 diffusers directory",
    )
    parser.add_argument(
        "--eval-json",
        default="/data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/gpu1-forty-helium-r15-20261219T1030Z/eval-40/eval.json",
        help="Reference Qwen 2.1 RL eval_40.json to match pairs, prompts, seeds, and canvas sizes",
    )
    parser.add_argument(
        "--out-dir",
        default="/data/shangguanrz/pic-edit-experiments/RL/qwen-edit-2511-dual-baseline-20261219",
    )
    parser.add_argument("--gpu", type=int, default=None, help="CUDA device index (auto-pick max free if omitted)")
    parser.add_argument("--min-free-gb", type=float, default=22.0)
    parser.add_argument("--gpu-budget-gb", type=int, default=16, help="Max transformer VRAM budget (GiB) for Stage 2")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--true-cfg-scale", type=float, default=4.0)
    parser.add_argument("--negative-prompt", default=" ")
    parser.add_argument("--seed", type=int, default=None, help="Override seed (defaults to eval_json seed)")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of pairs")
    parser.add_argument("--keep-raw-tags", action="store_true", help="Do not replace <image1>/<image2> with Picture 1/2")
    parser.add_argument(
        "--offload-mode",
        choices=["auto", "none", "device_map", "group_block", "sequential"],
        default="auto",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    img_dir = out_dir / "images"
    offload_dir = out_dir / "_offload_tmp"
    img_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"
    if results_path.exists() and not args.force:
        raise SystemExit(f"{results_path} already exists; pass --force or a new --out-dir")

    eval_data = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))
    seed = eval_data["seed"] if args.seed is None else args.seed
    groups = eval_data["groups"]
    if args.limit > 0:
        groups = groups[: args.limit]

    gpu_idx = pick_gpu(args.min_free_gb, args.gpu)
    device = torch.device(f"cuda:{gpu_idx}")
    print(f"Selected device: {device}", flush=True)

    # Verify model dir is actually 2511
    readme = Path(args.model_dir) / "README.md"
    model_index = json.loads((Path(args.model_dir) / "model_index.json").read_text(encoding="utf-8"))
    assert model_index["_class_name"] == "QwenImageEditPlusPipeline", model_index
    if readme.exists():
        txt = readme.read_text(encoding="utf-8", errors="ignore")
        assert "Qwen-Image-Edit-2511" in txt, "Model README does not mention Qwen-Image-Edit-2511"

    from diffusers import (
        AutoencoderKLQwenImage,
        FlowMatchEulerDiscreteScheduler,
        QwenImageEditPlusPipeline,
        QwenImageTransformer2DModel,
    )
    from diffusers.image_processor import VaeImageProcessor
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import (
        CONDITION_IMAGE_SIZE,
        calculate_dimensions,
    )
    from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2Tokenizer, Qwen2VLProcessor

    # Prepare metadata and input images
    prepared = []
    for g in groups:
        gid = g["group_id"]
        src_path = Path(g["source"]["path"])
        pose_path = Path(g["pose"]["path"])
        assert src_path.exists(), f"Missing {src_path}"
        assert pose_path.exists(), f"Missing {pose_path}"
        src_sha = sha256_file(src_path)
        pose_sha = sha256_file(pose_path)
        assert src_sha == g["source"]["sha256"], f"Source SHA mismatch for {gid}"
        assert pose_sha == g["pose"]["sha256"], f"Pose SHA mismatch for {gid}"
        h, w = int(g["hw"][0]), int(g["hw"][1])
        raw_prompt = g["original_prompt"]
        eff_prompt = raw_prompt if args.keep_raw_tags else adapt_prompt_for_2511(raw_prompt)
        src_img = Image.open(src_path).convert("RGB")
        pose_img = Image.open(pose_path).convert("RGB")
        prepared.append({
            "group_id": gid,
            "scene": g.get("scene"),
            "hw": [h, w],
            "source_path": str(src_path),
            "source_sha256": src_sha,
            "pose_path": str(pose_path),
            "pose_sha256": pose_sha,
            "original_prompt": raw_prompt,
            "effective_prompt": eff_prompt,
            "src_img": src_img,
            "pose_img": pose_img,
        })

    # === STAGE 1: Encode prompts with text_encoder only ===
    t0 = time.time()
    print("[Stage 1] Loading text_encoder + processor + tokenizer...", flush=True)
    text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_dir,
        subfolder="text_encoder",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(device).eval()
    tokenizer = Qwen2Tokenizer.from_pretrained(args.model_dir, subfolder="tokenizer")
    processor = Qwen2VLProcessor.from_pretrained(args.model_dir, subfolder="processor")

    # Lightweight shell pipeline for calling encode_prompt identically to upstream
    enc_pipe = QwenImageEditPlusPipeline(
        scheduler=None,
        vae=None,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        processor=processor,
        transformer=None,
    )
    img_proc = VaeImageProcessor(vae_scale_factor=16)

    cached_embeds = {}
    with torch.inference_mode():
        for item in prepared:
            cond_imgs = []
            for img in (item["src_img"], item["pose_img"]):
                iw, ih = img.size
                cw, ch = calculate_dimensions(CONDITION_IMAGE_SIZE, iw / ih)
                cond_imgs.append(img_proc.resize(img, ch, cw))
            pe, pm = enc_pipe.encode_prompt(
                prompt=item["effective_prompt"],
                image=cond_imgs,
                device=device,
                num_images_per_prompt=1,
            )
            ne, nm = enc_pipe.encode_prompt(
                prompt=args.negative_prompt,
                image=cond_imgs,
                device=device,
                num_images_per_prompt=1,
            )
            cached_embeds[item["group_id"]] = {
                "prompt_embeds": pe.cpu(),
                "prompt_embeds_mask": pm.cpu() if pm is not None else None,
                "negative_prompt_embeds": ne.cpu(),
                "negative_prompt_embeds_mask": nm.cpu() if nm is not None else None,
                "condition_sizes": [ci.size for ci in cond_imgs],
            }
            print(
                f"  encoded {item['group_id']}: pe={tuple(pe.shape)} ne={tuple(ne.shape)} cond={cached_embeds[item['group_id']]['condition_sizes']}",
                flush=True,
            )

    del enc_pipe, text_encoder, processor, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    f_after, _ = torch.cuda.mem_get_info(gpu_idx)
    print(f"[Stage 1] Done in {time.time() - t0:.1f}s. gpu{gpu_idx} free={f_after/1e9:.2f}GB", flush=True)

    # === STAGE 2: Load transformer + vae + scheduler and denoise ===
    t1 = time.time()
    effective_mode = args.offload_mode
    if effective_mode == "auto":
        if f_after / 1e9 >= 50.0:
            effective_mode = "none"
        else:
            effective_mode = "device_map"
    print(f"[Stage 2] Loading scheduler + vae + transformer (mode={effective_mode}, free={f_after/1e9:.2f}GB)...", flush=True)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model_dir, subfolder="scheduler")
    vae = AutoencoderKLQwenImage.from_pretrained(
        args.model_dir,
        subfolder="vae",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(device).eval()

    if effective_mode == "none":
        transformer = QwenImageTransformer2DModel.from_pretrained(
            args.model_dir,
            subfolder="transformer",
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        ).to(device).eval()
        pipe = QwenImageEditPlusPipeline(
            scheduler=scheduler,
            vae=vae,
            text_encoder=None,
            tokenizer=None,
            processor=None,
            transformer=transformer,
        )
    elif effective_mode == "device_map":
        offload_dir.mkdir(parents=True, exist_ok=True)
        transformer = QwenImageTransformer2DModel.from_pretrained(
            args.model_dir,
            subfolder="transformer",
            torch_dtype=torch.bfloat16,
            device_map="auto",
            max_memory={gpu_idx: f"{args.gpu_budget_gb}GiB", "cpu": "40GiB"},
            offload_folder=str(offload_dir),
            low_cpu_mem_usage=True,
        ).eval()
        pipe = QwenImageEditPlusPipeline(
            scheduler=scheduler,
            vae=vae,
            text_encoder=None,
            tokenizer=None,
            processor=None,
            transformer=transformer,
        )
    elif effective_mode == "group_block":
        transformer = QwenImageTransformer2DModel.from_pretrained(
            args.model_dir,
            subfolder="transformer",
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        ).eval()
        transformer.enable_group_offload(
            onload_device=device,
            offload_device=torch.device("cpu"),
            offload_type="block_level",
            num_blocks_per_group=1,
            use_stream=False,
        )
        pipe = QwenImageEditPlusPipeline(
            scheduler=scheduler,
            vae=vae,
            text_encoder=None,
            tokenizer=None,
            processor=None,
            transformer=transformer,
        )
    else:
        transformer = QwenImageTransformer2DModel.from_pretrained(
            args.model_dir,
            subfolder="transformer",
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        ).eval()
        pipe = QwenImageEditPlusPipeline(
            scheduler=scheduler,
            vae=vae,
            text_encoder=None,
            tokenizer=None,
            processor=None,
            transformer=transformer,
        )
        pipe.enable_sequential_cpu_offload(gpu_id=gpu_idx)

    pipe.set_progress_bar_config(disable=True)
    f_loaded, _ = torch.cuda.mem_get_info(gpu_idx)
    print(f"[Stage 2] Loaded in {time.time() - t1:.1f}s. gpu{gpu_idx} free={f_loaded/1e9:.2f}GB", flush=True)

    # Generate images
    results = {
        "schema": "qwen_edit_2511_baseline_eval_v1",
        "model_dir": str(args.model_dir),
        "model_id": "Qwen/Qwen-Image-Edit-2511",
        "transformer_zero_cond_t": bool(getattr(transformer.config, "zero_cond_t", False)),
        "eval_json_ref": str(args.eval_json),
        "seed": seed,
        "steps": args.steps,
        "true_cfg_scale": args.true_cfg_scale,
        "negative_prompt": args.negative_prompt,
        "guidance_scale": 1.0,
        "prompt_tag_mode": "raw_<imageN>" if args.keep_raw_tags else "Picture_N",
        "offload_mode": effective_mode,
        "gpu_idx": gpu_idx,
        "groups": [],
    }

    for item in prepared:
        gid = item["group_id"]
        h, w = item["hw"]
        emb = cached_embeds[gid]
        gen_dev = "cpu"
        generator = torch.Generator(device=gen_dev).manual_seed(seed)
        ti = time.time()
        print(f"[Gen] {gid} ({w}x{h}, steps={args.steps}, cfg={args.true_cfg_scale}, seed={seed})...", flush=True)
        # Note: pass prompt_embeds on the chosen GPU; disable text_encoder call.
        pe = emb["prompt_embeds"].to(device)
        pm = emb["prompt_embeds_mask"].to(device) if emb["prompt_embeds_mask"] is not None else None
        ne = emb["negative_prompt_embeds"].to(device)
        nm = emb["negative_prompt_embeds_mask"].to(device) if emb["negative_prompt_embeds_mask"] is not None else None

        def _step_cb(_pipe, step_idx, _t, kwargs):
            if (step_idx + 1) in (1, 10, 20, 30, args.steps):
                print(f"    step {step_idx + 1}/{args.steps} elapsed={time.time() - ti:.1f}s", flush=True)
            return kwargs

        with torch.inference_mode():
            out = pipe(
                image=[item["src_img"], item["pose_img"]],
                prompt=None,
                negative_prompt=None,
                prompt_embeds=pe,
                prompt_embeds_mask=pm,
                negative_prompt_embeds=ne,
                negative_prompt_embeds_mask=nm,
                height=h,
                width=w,
                num_inference_steps=args.steps,
                true_cfg_scale=args.true_cfg_scale,
                guidance_scale=1.0,
                num_images_per_prompt=1,
                generator=generator,
                callback_on_step_end=_step_cb,
            )
        img = out.images[0]
        dt = time.time() - ti
        out_path = img_dir / f"{gid}.png"
        img.save(out_path)
        peak_gb = torch.cuda.max_memory_allocated(gpu_idx) / 1e9
        out_sha = sha256_file(out_path)
        print(f"  saved {out_path} size={img.size} time={dt:.1f}s peak_alloc={peak_gb:.2f}GB sha={out_sha[:12]}", flush=True)
        results["groups"].append({
            "group_id": gid,
            "scene": item["scene"],
            "hw": [h, w],
            "output_path": str(out_path),
            "output_size": list(img.size),
            "output_sha256": out_sha,
            "source_path": item["source_path"],
            "source_sha256": item["source_sha256"],
            "pose_path": item["pose_path"],
            "pose_sha256": item["pose_sha256"],
            "original_prompt": item["original_prompt"],
            "effective_prompt": item["effective_prompt"],
            "condition_sizes": emb["condition_sizes"],
            "elapsed_sec": round(dt, 2),
            "peak_alloc_gb": round(peak_gb, 2),
        })
        results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        del pe, pm, ne, nm, out
        torch.cuda.empty_cache()

    results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"ALL DONE. Results: {results_path}", flush=True)


if __name__ == "__main__":
    main()
