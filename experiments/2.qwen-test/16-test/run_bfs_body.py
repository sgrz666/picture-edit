#!/usr/bin/env python3
"""BFS body-swap LoRA on the A/B task — 3 prompt variants x 2 languages = 6 images (+1 control).

BFS body_swap semantics:  image1 = scene (its pose / lighting / background are kept),
                          image2 = reference person (contributes body, clothing, identity).

Our goal is "A's identity + B's pose", so the only mapping that can express it is
    image1 = B   (pose + framing come from here)
    image2 = A   (identity / clothing / body come from here)
NOTE: because BFS keeps image1's environment, the background is expected to follow B
(the white studio), NOT A (the rainy street). This is the known direction conflict.

Prompts:
    simple   - the 16-test simple prompt
    detail1  - the 16-test "complex" prompt (first detailed version)
    detail2  - the long 6-section detailed prompt (second detailed version)
    official - BFS's own body_swap prompt (control arm; shows whether our prompts handicap BFS)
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

# 参考图 token 预算：BFS 官方实测建议参考图缩到 ≈0.59 MP 并保持宽高比
REF_AREA = 0.59 * 1024 * 1024


def fit_area(im: Image.Image, area: float) -> Image.Image:
    import math
    scale = math.sqrt(area / (im.width * im.height))
    w = max(64, int(round(im.width * scale / 16)) * 16)
    h = max(64, int(round(im.height * scale / 16)) * 16)
    return im.resize((w, h), Image.LANCZOS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(TEST / 'stage4_bfs_body'))
    ap.add_argument('--lora-strength', type=float, default=1.0)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()

    from diffusers import QwenImage21Pipeline
    from bfs_explore import BFS_BODY_PROMPT, load_lora

    out = Path(args.out); (out / 'images').mkdir(parents=True, exist_ok=True)

    src = json.loads((TEST / 'prompts.json').read_text(encoding='utf-8'))
    sys.path.insert(0, str(TEST))
    det = __import__('run_detailed_prompt')

    A = Image.open(next((TEST / 'source/p-A').glob('*.jpg'))).convert('RGB')
    B = Image.open(next((TEST / 'source/p-B').glob('*.jpg'))).convert('RGB')

    # image1 = 场景/姿态 参考 -> B；image2 = 身份/身体 参考 -> A
    scene = B.resize((QW, QH), Image.LANCZOS)
    ref = fit_area(A, REF_AREA)
    print(f'[setup] image1(scene)={scene.size} <- B   image2(reference)={ref.size} <- A', flush=True)

    pipe = QwenImage21Pipeline.from_pretrained(str(MODEL), dtype=torch.bfloat16).to('cuda')
    pipe.set_progress_bar_config(disable=True)

    note = load_lora(pipe, BFS_LORA, 'bfs_body', gate_first=True)
    print(f'[lora] {note}', flush=True)
    try:
        pipe.set_adapters(['bfs_body'], adapter_weights=[args.lora_strength])
        print(f'[lora] strength = {args.lora_strength}', flush=True)
    except Exception as e:
        print(f'[lora] set_adapters 失败({type(e).__name__}): {e}', flush=True)

    arms = [
        ('simple_zh',  '简易',     '中文', src['zh_simple']),
        ('simple_en',  '简易',     '英文', src['en_simple']),
        ('detail1_zh', '详细V1',   '中文', src['zh_complex']),
        ('detail1_en', '详细V1',   '英文', src['en_complex']),
        ('detail2_zh', '详细V2',   '中文', det.ZH),
        ('detail2_en', '详细V2',   '英文', det.EN),
        ('official_en', 'BFS官方', '英文', BFS_BODY_PROMPT),
    ]
    steps = 4 if args.smoke else STEPS
    rows = []
    for tag, variant, lang, prompt in arms:
        t0 = time.perf_counter()
        gen = torch.Generator('cpu').manual_seed(SEED)
        with torch.no_grad():
            img = pipe(prompt=prompt, image=[scene, ref], width=QW, height=QH,
                       output_resolution=max(QW, QH), num_inference_steps=steps,
                       true_cfg_scale=CFG, use_kv_cache=True, generator=gen).images[0]
        img.save(out / 'images' / f'bfs_body_{tag}.png')
        rows.append({'tag': tag, 'variant': variant, 'lang': lang, 'prompt': prompt,
                     'seconds': round(time.perf_counter() - t0, 2), 'size': list(img.size),
                     'lora': str(BFS_LORA), 'lora_strength': args.lora_strength,
                     'image1_scene': f'B {scene.size}', 'image2_reference': f'A {ref.size}',
                     'steps': steps, 'true_cfg': CFG, 'seed': SEED})
        print(f'[bfs] {tag:<12} {variant} {lang}  {time.perf_counter()-t0:.1f}s', flush=True)

    (out / 'results.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
