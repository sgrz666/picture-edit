"""Pure 3-image In-Context I2I generation using base Qwen-Image-2.1 pipeline.

Inputs:
  - image1: Source A (canvas reference)
  - image2: Source B (secondary person)
  - image3: Reference C (interaction target RGB)
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
from PIL import Image
import torch
from diffusers import QwenImage21Pipeline

def main():
    parser = argparse.ArgumentParser(description="Run 3-image Qwen-only I2I experiment")
    parser.add_argument("--image1", type=str, required=True, help="Path to Source A")
    parser.add_argument("--image2", type=str, required=True, help="Path to Source B")
    parser.add_argument("--image3", type=str, required=True, help="Path to Target Interaction C")
    parser.add_argument("--prompt", type=str, required=True, help="Path to prompt text file")
    parser.add_argument("--output_dir", type=str, required=True, help="Generation output directory")
    parser.add_argument("--model_id", type=str, default="/data/shangguanrz/pic-edit-models/Qwen-Image-2.1")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=608)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_resolution", type=int, default=768)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prompt_text = Path(args.prompt).read_text(encoding="utf-8").strip()
    print("=" * 60)
    print("Running 3-Image Qwen-Only Inference")
    print(f"Model ID: {args.model_id}")
    print(f"Canvas size: {args.width}x{args.height}, Steps: {args.steps}, Seed: {args.seed}")
    print(f"Prompt:\n{prompt_text}")
    print("=" * 60)

    img1 = Image.open(args.image1).convert("RGB")
    img2 = Image.open(args.image2).convert("RGB")
    img3 = Image.open(args.image3).convert("RGB")
    print(f"Loaded Image 1 (A): {img1.size}")
    print(f"Loaded Image 2 (B): {img2.size}")
    print(f"Loaded Image 3 (C): {img3.size}")

    start_time = time.perf_counter()
    print("Loading QwenImage21Pipeline...")
    pipe = QwenImage21Pipeline.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        local_files_only=True
    )
    print("Enabling model CPU offload...")
    pipe.enable_model_cpu_offload()

    generator = torch.Generator(device="cuda").manual_seed(args.seed)

    print("Starting generation...")
    gen_start = time.perf_counter()
    result = pipe(
        prompt=prompt_text,
        image=[img1, img2, img3],
        height=args.height,
        width=args.width,
        num_inference_steps=args.steps,
        true_cfg_scale=1.0,
        output_resolution=args.output_resolution,
        generator=generator,
        use_kv_cache=True,
    )
    canvas = result.images[0]
    gen_duration = time.perf_counter() - gen_start
    total_duration = time.perf_counter() - start_time
    print(f"Generation finished in {gen_duration:.2f}s (Total: {total_duration:.2f}s)")

    # Save final_canvas.png
    canvas_path = out_dir / "final_canvas.png"
    canvas.save(canvas_path)
    print(f"Saved canvas to {canvas_path} ({canvas.size})")

    # Crop to final_image.png based on standard canvas offset for Source A
    # Original A canvas: offset_xy=[11, 9], resized_hw=[1006, 586]
    crop_x, crop_y = 11, 9
    crop_w, crop_h = 586, 1006
    final_img = canvas.crop((crop_x, crop_y, crop_x + crop_w, crop_y + crop_h))
    image_path = out_dir / "final_image.png"
    final_img.save(image_path)
    print(f"Saved cropped image to {image_path} ({final_img.size})")

    # Record provenance
    meta = {
        "schema": "qwen_only_3image_v1",
        "mode": "qwen_only_3image",
        "model_id": args.model_id,
        "inputs": {
            "image1_A": str(Path(args.image1).resolve()),
            "image2_B": str(Path(args.image2).resolve()),
            "image3_C": str(Path(args.image3).resolve()),
            "prompt_file": str(Path(args.prompt).resolve()),
        },
        "prompt": prompt_text,
        "settings": {
            "height": args.height,
            "width": args.width,
            "steps": args.steps,
            "seed": args.seed,
            "output_resolution": args.output_resolution,
            "true_cfg_scale": 1.0,
            "use_kv_cache": True,
        },
        "canvas_size": list(canvas.size),
        "final_size": list(final_img.size),
        "generation_seconds": gen_duration,
        "total_seconds": total_duration,
    }
    with open(out_dir / "generation.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print("Inference completed successfully!")

if __name__ == "__main__":
    main()

