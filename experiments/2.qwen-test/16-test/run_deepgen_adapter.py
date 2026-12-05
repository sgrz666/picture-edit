#!/usr/bin/env python3
"""16-test stage 2a: DeepGen + V6 adapter on the A/B photos.

Adapter conditions come from conditions_ab/pB/conditions.npz (B's pose re-framed into
A's camera, per the agreed option-2 convention).  Source appearance = A photo.
Runs 4 prompts (zh/en x simple/complex) => 4 images.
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
from torchvision.transforms.functional import to_pil_image

ROOT = Path('/home/shangguanrz/project/pic-edit')
TEST = ROOT / 'experiments/16-test'
COND = TEST / 'conditions_ab'
MODEL = ROOT / 'models/DeepGen-1.0-diffusers'
ADAPTER_CKPT = ROOT / 'experiments/iper_v6_native_20k_v1/checkpoint_last.pt'
sys.path.insert(0, str(ROOT))

# 与 stage1 完全相同的四套提示词
PROMPTS = json.loads((TEST / 'prompts.json').read_text()) if (TEST / 'prompts.json').exists() else None

RES = 512
STEPS, CFG, SEED = 50, 4.0, 42


def build_batch(name: str = 'pB', resolution: int = RES) -> dict:
    d = np.load(COND / name / 'conditions.npz')
    normal = torch.from_numpy(d['normal'].astype(np.float32))[None]          # (1,3,S,S)
    part = d['part'].astype(np.int64)                                       # (S,S) 1..14, 0=bg
    part_onehot = torch.from_numpy(
        np.stack([(part == i + 1) for i in range(14)]).astype(np.float32))[None]
    heat = torch.from_numpy(d['pose_heatmap'].astype(np.float32))[None]     # (1,25,S,S)
    mask = torch.from_numpy(d['human_mask'].astype(np.float32))[None, None]  # (1,1,S,S)
    depth = torch.from_numpy(d['depth'].astype(np.float32))[None, None]
    g26 = torch.from_numpy(d['smplx_global'].astype(np.float32))[None]      # (1,26)
    return {
        'normal': normal, 'part_onehot': part_onehot, 'pose_heatmap': heat,
        'smplx_global': g26, 'human_mask': mask, 'depth': depth,
        'task_id': torch.tensor([0], dtype=torch.long),                     # SINGLE
        # get_cached_conditions 需要这三项（前两个仅用于缓存文件名）
        'appearance': ['16test_pA'], 'source_stem': ['pA'],
    }


def source_tensor(A: Image.Image, w: int, h: int) -> torch.Tensor:
    a = np.asarray(A.resize((w, h), Image.LANCZOS), dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(a).permute(2, 0, 1)[None]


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
    ap.add_argument('--refs', choices=('source', 'both'), default='source',
                    help='source: image=A；both: image=左A右B 拼接（DeepGen 的 image 只接受单张）')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()

    from diffusers import DiffusionPipeline
    from src.pose_control.v6.conditions import AdapterIdentityCondition
    from src.pose_control.v6.controlled_pipeline import ControlledDeepGenPipeline
    from src.pose_control.v6.deepgen_adapter import UnifiedSMPLXAdapterV6
    from train_iper_v6_native import get_cached_conditions

    dev = torch.device('cuda')
    dtype = torch.bfloat16
    out = Path(args.out); (out / 'images').mkdir(parents=True, exist_ok=True)

    a_path = next((TEST / 'source/p-A').glob('*.jpg'))
    b_path = next((TEST / 'source/p-B').glob('*.jpg'))
    A = Image.open(a_path).convert('RGB')
    B = Image.open(b_path).convert('RGB')
    ar = A.width / A.height
    Hh, Ww = 896, 512
    batch = build_batch()
    batch['src_image'] = source_tensor(A, Ww, Hh)
    print(f'[cond] part_onehot 每像素和 max={float(batch["part_onehot"].sum(1).max()):.3f}  '
          f'normal range=[{float(batch["normal"].min()):.3f},{float(batch["normal"].max()):.3f}]', flush=True)

    pipe = DiffusionPipeline.from_pretrained(str(MODEL), torch_dtype=dtype,
                                             trust_remote_code=True).to(dev)
    pipe._load_extras(attn_implementation='sdpa')
    pipe.set_progress_bar_config(disable=True)

    adapter = UnifiedSMPLXAdapterV6.from_deepgen_pipeline(
        pipe, condition_use_depth=False, normal_backend='native', depth_backend='native',
    ).to(device=dev, dtype=dtype)
    ckpt = torch.load(str(ADAPTER_CKPT), map_location='cpu', weights_only=False)
    state = ckpt.get('adapter_state_dict', ckpt)
    loaded = adapter.load_state_dict(state, strict=False)
    print(f'[adapter] 载入 {len(state)} 张量；unexpected={len(loaded.unexpected_keys)}', flush=True)
    adapter.eval()
    controlled = ControlledDeepGenPipeline(pipeline=pipe, adapter=adapter)

    # 参考图：source = 仅 A；both = 左A右B 拼接（与 stage1 基干同口径）
    if args.refs == 'both':
        ch = 512
        wa = max(16, round(A.width * ch / A.height))
        wb = max(16, round(B.width * ch / B.height))
        ref_img = Image.new('RGB', (wa + 12 + wb, ch), (255, 255, 255))
        ref_img.paste(A.resize((wa, ch), Image.LANCZOS), (0, 0))
        ref_img.paste(B.resize((wb, ch), Image.LANCZOS), (wa + 12, 0))
    else:
        ref_img = A.resize((Ww, Hh), Image.LANCZOS)
    print(f'[refs] {args.refs} -> image {ref_img.size}', flush=True)

    prompts = json.loads((TEST / 'prompts.json').read_text())
    rows = []
    for key in ('zh_simple', 'zh_complex', 'en_simple', 'en_complex'):
        lang, cx = key.split('_')
        prompt = prompts[key]
        steps = 4 if args.smoke else STEPS
        t0 = time.perf_counter()
        with torch.no_grad():
            ref_latent, _, _ = get_cached_conditions(pipe, batch, prompt,
                                                     str(TEST / 'stage2_cache'), dev, dtype)
            src_latents = torch.zeros(1, 2, 16, ref_latent.shape[-2], ref_latent.shape[-1],
                                      device=dev, dtype=dtype)
            src_latents[:, 0] = ref_latent[:1]
            identity = AdapterIdentityCondition(
                source_person_latents=src_latents,
                source_indices=torch.tensor([[0, 1]], device=dev))
            bundle = adapter.condition_injector(
                normal_a=batch['normal'].to(dev, dtype),
                pose_heatmap_a=batch['pose_heatmap'].to(dev, dtype),
                part_onehot_a=batch['part_onehot'].to(dev, dtype),
                smplx_global_a=batch['smplx_global'].to(dev, dtype),
                human_mask_a=batch['human_mask'].to(dev, dtype),
                task_id=batch['task_id'].to(dev, dtype=torch.long),
                depth_a=None,
            )
            img = controlled(
                condition_bundle=bundle, identity_condition=identity,
                source_scene_latents=ref_latent[:1], prompt=prompt, negative_prompt='',
                image=ref_img, height=Hh, width=Ww,
                num_inference_steps=steps, guidance_scale=CFG, seed=SEED,
            ).images[0]
        tag = f'deepgen_adapter_{args.refs}_{key}'
        img.save(out / 'images' / f'{tag}_raw.png')
        label(img, f'DeepGen + V6 adapter | {lang} | {cx}',
              f'{time.perf_counter()-t0:.1f}s  {Ww}x{Hh}  refs={args.refs}').save(out / 'images' / f'{tag}.png')
        rows.append({'config': 'deepgen_adapter', 'lang': lang, 'complexity': cx, 'prompt': prompt,
                     'seconds': round(time.perf_counter() - t0, 2), 'size': list(img.size),
                     'steps': steps, 'cfg': CFG, 'seed': SEED,
                     'adapter': str(ADAPTER_CKPT), 'refs': args.refs,
                     'condition': 'conditions_ab/pB (reframed to pA)'})
        print(f'[deepgen+adapter] {tag}  {time.perf_counter()-t0:.1f}s', flush=True)

    (out / f'results_deepgen_adapter_{args.refs}.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
