#!/usr/bin/env python3
"""16-test stage 2b: Qwen-Image-2.1 + Qwen21 body adapter on the A/B photos.

Adapter conditions: conditions_ab/pB/conditions.npz (B's pose re-framed into A's camera).
Source appearance: A photo.
Runs 4 prompts (zh/en x simple/complex) => 4 images.

--refs source  : image = A only            (adapter is expected to supply the pose)
--refs both    : image = [A, B]            (same references as the stage-1 baseline,
                                            isolates the adapter's contribution)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path('/home/shangguanrz/project/pic-edit')
TEST = ROOT / 'experiments/16-test'
COND = TEST / 'conditions_ab'
MODEL = ROOT / 'models/Qwen-Image-2.1'
ADAPTER_CKPT = ROOT / 'experiments/qwen21_iper_body/full_20k/checkpoint_last.pt'
sys.path.insert(0, str(ROOT))

RES = 512
QW, QH = 640, 1088          # 与 stage1 基干一致（A 的比例 0.588）
STEPS, CFG, SEED = 40, 1.0, 42
TOKENS = (QW // 16) * (QH // 16)


def build_batch(name: str = 'pB') -> dict:
    d = np.load(COND / name / 'conditions.npz')
    part = d['part'].astype(np.int64)
    return {
        'normal': torch.from_numpy(d['normal'].astype(np.float32))[None],
        'part_onehot': torch.from_numpy(
            np.stack([(part == i + 1) for i in range(14)]).astype(np.float32))[None],
        'pose_heatmap': torch.from_numpy(d['pose_heatmap'].astype(np.float32))[None],
        'human_mask': torch.from_numpy(d['human_mask'].astype(np.float32))[None, None],
        'depth': torch.from_numpy(d['depth'].astype(np.float32))[None, None],
        'smplx_global': torch.from_numpy(d['smplx_global'].astype(np.float32))[None],
        'task_id': torch.tensor([0], dtype=torch.long),          # SINGLE
    }


def label(im: Image.Image, text: str, sub: str = '') -> Image.Image:
    bar = 46
    out = Image.new('RGB', (im.width, im.height + bar), (22, 26, 32))
    out.paste(im, (0, bar))
    d = ImageDraw.Draw(out)
    try:
        from PIL import ImageFont
        f1 = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 17)
        f2 = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 13)
    except Exception:
        f1 = f2 = None
    d.text((10, 6), text, fill=(240, 244, 250), font=f1)
    if sub:
        d.text((10, 27), sub, fill=(160, 172, 188), font=f2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(TEST / 'stage2_adapters'))
    ap.add_argument('--refs', choices=('source', 'both'), default='source')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()

    from diffusers import QwenImage21Pipeline
    from src.pose_control.qwen21.body_adapter import Qwen21BodyAdapter, Qwen21ControlContext

    dev = torch.device('cuda')
    out = Path(args.out); (out / 'images').mkdir(parents=True, exist_ok=True)

    a_path = next((TEST / 'source/p-A').glob('*.jpg'))
    b_path = next((TEST / 'source/p-B').glob('*.jpg'))
    A = Image.open(a_path).convert('RGB').resize((QW, QH), Image.LANCZOS)
    B = Image.open(b_path).convert('RGB').resize((QW, QH), Image.LANCZOS)
    refs = [A, B] if args.refs == 'both' else [A]

    batch = build_batch()
    print(f'[cond] part_onehot max sum={float(batch["part_onehot"].sum(1).max()):.3f}  '
          f'mask={float(batch["human_mask"].mean()):.4f}  refs={args.refs}', flush=True)

    pipe = QwenImage21Pipeline.from_pretrained(str(MODEL), dtype=torch.bfloat16).to(dev)
    pipe.set_progress_bar_config(disable=True)
    pipe.transformer.eval().requires_grad_(False)

    adapter = Qwen21BodyAdapter().to(device=dev, dtype=torch.float32)
    ckpt = torch.load(str(ADAPTER_CKPT), map_location='cpu', weights_only=False)
    state = ckpt.get('adapter_state_dict', ckpt)
    loaded = adapter.load_state_dict(state, strict=False)
    print(f'[adapter] 载入 {len(state)} 张量；missing={len(loaded.missing_keys)} '
          f'unexpected={len(loaded.unexpected_keys)}', flush=True)
    adapter.eval()

    prompts = json.loads((TEST / 'prompts.json').read_text())
    rows = []
    for key in ('zh_simple', 'zh_complex', 'en_simple', 'en_complex'):
        lang, cx = key.split('_')
        prompt = prompts[key]
        steps = 4 if args.smoke else STEPS
        t0 = time.perf_counter()
        gen = torch.Generator('cpu').manual_seed(SEED)
        with torch.no_grad():
            geometry = adapter.encode_geometry(
                batch, (QW // 16, QH // 16))
            with Qwen21ControlContext(pipe.transformer, adapter, geometry):
                img = pipe(prompt=prompt, image=refs, width=QW, height=QH,
                           output_resolution=max(QW, QH), num_inference_steps=steps,
                           true_cfg_scale=CFG, use_kv_cache=True, generator=gen).images[0]
        tag = f'qwen_adapter_{args.refs}_{key}'
        img.save(out / 'images' / f'{tag}_raw.png')
        label(img, f'Qwen-2.1 + adapter | {lang} | {cx}',
              f'{time.perf_counter()-t0:.1f}s  {QW}x{QH}  refs={args.refs}').save(
            out / 'images' / f'{tag}.png')
        rows.append({'config': 'qwen_adapter', 'lang': lang, 'complexity': cx, 'prompt': prompt,
                     'seconds': round(time.perf_counter() - t0, 2), 'size': list(img.size),
                     'steps': steps, 'cfg': CFG, 'seed': SEED, 'refs': args.refs,
                     'adapter': str(ADAPTER_CKPT), 'condition': 'conditions_ab/pB (reframed to pA)'})
        print(f'[qwen+adapter] {tag}  {time.perf_counter()-t0:.1f}s  {img.size}', flush=True)

    (out / f'results_qwen_adapter_{args.refs}.json').write_text(
        json.dumps(rows, indent=2, ensure_ascii=False))
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
