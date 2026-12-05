#!/usr/bin/env python3
"""BFS body-swap: (1) official prompt with <image1> angle brackets, (2) normalized reference.

Three outputs:
  a_norm_1024.png                  - A passed through the official reference-normalisation prompt (base model, no LoRA)
  bfs_official_angle_raw.png       - BFS + official <image1>-form prompt, im2 = A (raw)
  bfs_official_angle_norm.png      - BFS + official <image1>-form prompt, im2 = A_normalised

Comparing the last two isolates the effect of reference normalisation.
Comparing bfs_official_angle_raw with the earlier bfs_body_official_en isolates the angle brackets.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path('/home/shangguanrz/project/pic-edit')
TEST = ROOT / 'experiments/16-test'
MODEL = ROOT / 'models/Qwen-Image-2.1'
BFS_LORA = Path('/home/shangguanrz/models/bfs/loras/bfs_body_swap_v1.0_qwen_2.1.safetensors')
sys.path.insert(0, str(ROOT))

QW, QH = 640, 1088
STEPS, CFG, SEED = 40, 1.0, 42
REF_AREA = 0.59 * 1024 * 1024

# 官方文档里的 body_swap prompt —— 用角括号形式（文档原文）
BODY_PROMPT_BRACKET = (
    'body_swap: start with <image1> as the base image, keeping its lighting, environment, and background. '
    'replace the body from <image1> with the body from <image2>, strictly preserving the clothing, '
    'body shape and proportions from <image2>. '
    'copy the pose, direction of the eye, head rotation, micro expressions from <image1>'
)

# 官方文档里的「参考图归一化」prompt（把非标准参考图转成训练分布内的格式）
NORM_PROMPT = (
    'full body studio reference photo of the person from <image1>: standing upright on both feet, '
    'facing the camera, front view, camera at chest height and perfectly level, arms relaxed at the sides, '
    'neutral expression, looking straight at the camera. plain seamless light background, soft even '
    'studio lighting, no props and no cast shadows on the backdrop. the person fills almost the whole '
    'height of the square frame, from the top of the head down to the shoes, with a small even margin '
    'above and below. strictly keep the same face, hairstyle, clothing and body proportions as <image1>. '
    'sharp photographic detail'
)


def fit_area(im: Image.Image, area: float) -> Image.Image:
    import math
    s = math.sqrt(area / (im.width * im.height))
    return im.resize((max(64, int(round(im.width * s / 16)) * 16),
                      max(64, int(round(im.height * s / 16)) * 16)), Image.LANCZOS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(TEST / 'stage5_bfs_bracket_norm'))
    args = ap.parse_args()

    from diffusers import QwenImage21Pipeline
    from bfs_explore import load_lora

    out = Path(args.out); (out / 'images').mkdir(parents=True, exist_ok=True)
    A = Image.open(next((TEST / 'source/p-A').glob('*.jpg'))).convert('RGB')
    B = Image.open(next((TEST / 'source/p-B').glob('*.jpg'))).convert('RGB')
    scene = B.resize((QW, QH), Image.LANCZOS)
    ref_raw = fit_area(A, REF_AREA)

    # 这台机器上同时有用户自己的 eval 任务（~42 GiB），因此用 offload 压低峰值
    pipe = QwenImage21Pipeline.from_pretrained(str(MODEL), dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    try:
        pipe.enable_attention_slicing()
    except Exception:
        pass
    pipe.set_progress_bar_config(disable=True)
    print('[mem] enable_model_cpu_offload + attention_slicing 已开启', flush=True)
    rows = []

    # ---------- 步骤 1：用基座（无 LoRA）把 A 归一化成官方格式的参考图 ----------
    t0 = time.perf_counter()
    gen = torch.Generator('cpu').manual_seed(SEED)
    with torch.no_grad():
        a_norm = pipe(prompt=NORM_PROMPT, image=[A], width=1024, height=1024,
                      output_resolution=1024, num_inference_steps=STEPS,
                      true_cfg_scale=CFG, use_kv_cache=True, generator=gen).images[0]
    a_norm.save(out / 'images' / 'a_norm_1024.png')
    print(f'[norm] A 归一化完成 {time.perf_counter()-t0:.1f}s  {a_norm.size}', flush=True)
    rows.append({'tag': 'a_norm_1024', 'note': 'A 经官方归一化 prompt 处理（基座，无 LoRA）',
                 'prompt': NORM_PROMPT, 'seconds': round(time.perf_counter() - t0, 2),
                 'size': list(a_norm.size), 'steps': STEPS, 'seed': SEED})

    # ---------- 步骤 2：加载 BFS LoRA ----------
    note = load_lora(pipe, BFS_LORA, 'bfs_body', gate_first=True)
    print(f'[lora] {note}', flush=True)
    pipe.set_adapters(['bfs_body'], adapter_weights=[1.0])

    ref_norm = fit_area(a_norm, REF_AREA)

    # ---------- 步骤 3：两臂 —— 原始 A 参考 vs 归一化 A 参考（都用角括号官方 prompt） ----------
    for tag, ref_img, desc in (
        ('bfs_official_angle_raw', ref_raw, '官方 prompt（角括号）· im2=原始 A'),
        ('bfs_official_angle_norm', ref_norm, '官方 prompt（角括号）· im2=归一化后的 A'),
    ):
        t0 = time.perf_counter()
        gen = torch.Generator('cpu').manual_seed(SEED)
        with torch.no_grad():
            img = pipe(prompt=BODY_PROMPT_BRACKET, image=[scene, ref_img], width=QW, height=QH,
                       output_resolution=max(QW, QH), num_inference_steps=STEPS,
                       true_cfg_scale=CFG, use_kv_cache=True, generator=gen).images[0]
        img.save(out / 'images' / f'{tag}.png')
        rows.append({'tag': tag, 'note': desc, 'prompt': BODY_PROMPT_BRACKET,
                     'seconds': round(time.perf_counter() - t0, 2), 'size': list(img.size),
                     'image1_scene': f'B {scene.size}', 'image2_reference': f'{ref_img.size}',
                     'lora': str(BFS_LORA), 'lora_strength': 1.0,
                     'steps': STEPS, 'true_cfg': CFG, 'seed': SEED})
        print(f'[bfs] {tag}  {time.perf_counter()-t0:.1f}s', flush=True)

    (out / 'results.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
