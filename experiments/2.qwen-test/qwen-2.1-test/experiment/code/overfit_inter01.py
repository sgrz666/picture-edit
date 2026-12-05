#!/usr/bin/env python3
"""Single-sample overfit: Hi4D inter_01_pair00_taichi with frozen Qwen-Image-2.1.

Task (the project's MAIN_N2C definition):
    source  = pair00/taichi00 frame 41  -> appearance of the two people (NOT in contact)
    target  = pair00/hug00  frame 108   -> the interaction to adopt (IN contact)
    prompt  = exactly the one used for `inter_01_pair00_taichi__detailed` in
              experiments/qwen-2.1-test/experiment/results/interaction_v1/results.json

Frozen : Qwen-Image-2.1 (transformer / text encoder / VAE)
Trained: the adapter only (Qwen21BodyAdapterDual, V6 weights as init)
Loss   : identical to train_iper_qwen21_body.py -- mask-weighted latent flow-matching MSE
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import QwenImage21Pipeline
from PIL import Image, ImageDraw

ROOT = Path('/home/shangguanrz/project/pic-edit')
CODE = ROOT / 'experiments/qwen-2.1-test/experiment/code'
HI4D = ROOT / 'datasets/Hi4D_pilot_v1'
MODEL = ROOT / 'models/Qwen-Image-2.1'
V6_CKPT = ROOT / 'experiments/iper_v6_native_20k_v1/checkpoint_last.pt'
RESULTS = ROOT / 'experiments/qwen-2.1-test/experiment/results/interaction_v1/results.json'

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(CODE))

import hi4d_conditions as hc                                     # noqa: E402
from qwen21_body_adapter_dual import Qwen21BodyAdapterDual       # noqa: E402
from src.pose_control.qwen21.body_adapter import Qwen21ControlContext   # noqa: E402
from src.pose_control.qwen21.runtime import (                    # noqa: E402
    Qwen21IPERCache, dataset_image_to_pil, transformer_inputs, RESOLUTION)

PAIR, ACTION_SRC, ACTION_TGT, FRAME_SRC, FRAME_TGT, CAM = 'pair00', 'taichi00', 'hug00', 41, 108, 4
TOKENS = (RESOLUTION // 16) ** 2


def load_prompt() -> str:
    rows = json.loads(RESULTS.read_text())
    for r in rows:
        if r['id'] == 'inter_01_pair00_taichi__detailed':
            return r['prompt']
    raise KeyError('inter_01_pair00_taichi__detailed not found in interaction results')


def rgb_tensor(path: str) -> torch.Tensor:
    im = Image.open(path).convert('RGB').resize((RESOLUTION, RESOLUTION), Image.LANCZOS)
    t = torch.from_numpy(__import__('numpy').asarray(im, dtype='float32') / 127.5 - 1.0)
    return t.permute(2, 0, 1)[None]


def build_batch(resolution: int) -> tuple[dict, Image.Image, Image.Image]:
    geom = hc.build_sample(PAIR, ACTION_TGT, FRAME_TGT, CAM, resolution=resolution)
    problems = hc.validate(geom, resolution=resolution)
    if problems:
        raise RuntimeError('condition contract failed: ' + '; '.join(problems))
    src_path = HI4D / 'raw' / PAIR / ACTION_SRC / 'images' / str(CAM) / f'{FRAME_SRC:06d}.jpg'
    tgt_path = HI4D / 'raw' / PAIR / ACTION_TGT / 'images' / str(CAM) / f'{FRAME_TGT:06d}.jpg'
    batch = dict(geom)
    batch['src_image'] = rgb_tensor(str(src_path))
    batch['tgt_image'] = rgb_tensor(str(tgt_path))
    src_pil = Image.open(str(src_path)).convert('RGB').resize((resolution, resolution), Image.LANCZOS)
    tgt_pil = Image.open(str(tgt_path)).convert('RGB').resize((resolution, resolution), Image.LANCZOS)
    return batch, src_pil, tgt_pil


def loss_for_batch(transformer, adapter, pair, batch, device, backward_scale=None):
    tgt = pair['target_latent']
    sigma = torch.rand(tgt.shape[0], device=device)
    while sigma.dim() < tgt.dim():
        sigma = sigma.unsqueeze(-1)
    noise = torch.randn_like(tgt)
    noisy = (1.0 - sigma) * tgt + sigma * noise
    velocity = noise - tgt
    sigma_flat = sigma.reshape(-1)
    geometry = adapter.encode_geometry(batch, (RESOLUTION // 16, RESOLUTION // 16))
    with torch.autocast('cuda', dtype=torch.bfloat16):
        with Qwen21ControlContext(transformer, adapter, geometry,
                                  sigma=sigma_flat, target_tokens=TOKENS) as control:
            prediction = transformer(**transformer_inputs(pair, noisy, sigma_flat))[0][:, -TOKENS:]
        mask = F.interpolate(batch['human_mask_a'].to(device=device, dtype=torch.float32),
                             size=(RESOLUTION // 16, RESOLUTION // 16),
                             mode='bilinear', align_corners=False)
        weight = (1 + 2 * mask.flatten(2).transpose(1, 2)).clamp(1, 3)
        squared = (prediction.float() - velocity.float()).square()
        loss = (squared * weight).sum() / (weight.sum() * squared.shape[-1])
        if backward_scale is not None:
            (loss / backward_scale).backward()
    return loss, float(sigma_flat.mean()), sum(control.call_counts.values())


def strip(images, labels):
    h = 384
    tiles = []
    for im in images:
        im = im.convert('RGB')
        tiles.append(im.resize((max(1, round(im.width * h / im.height)), h), Image.LANCZOS))
    W = sum(t.width for t in tiles) + 8 * (len(tiles) + 1)
    canvas = Image.new('RGB', (W, h + 26), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    x = 8
    for t, label in zip(tiles, labels):
        canvas.paste(t, (x, 26))
        draw.text((x + 4, 8), label, fill=(240, 240, 240))
        x += t.width + 8
    return canvas


@torch.no_grad()
def generate(pipe, adapter, batch, prompt, src_pil, tgt_pil, device, steps, out_path, on):
    adapter.eval()
    gen = torch.Generator('cpu').manual_seed(42)
    kwargs = dict(prompt=prompt, image=src_pil, width=RESOLUTION, height=RESOLUTION,
                  output_resolution=RESOLUTION, num_inference_steps=steps,
                  true_cfg_scale=1.0, use_kv_cache=True, generator=gen)
    if on:
        with torch.no_grad():
            geometry = adapter.encode_geometry(batch, (RESOLUTION // 16, RESOLUTION // 16))
        with Qwen21ControlContext(pipe.transformer, adapter, geometry):
            image = pipe(**kwargs).images[0]
    else:
        image = pipe(**kwargs).images[0]
    strip([src_pil, tgt_pil, image], ['SOURCE (non-contact)',
                                      'TARGET GT (contact)', 'OUTPUT ' + ('ON' if on else 'OFF')]
          ).save(out_path.parent / (out_path.stem + '_strip.png'))
    image.save(out_path)          # 原始输出单独保存（此前误把三联条当成原始输出）
    adapter.train()
    return image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=400)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--accum', type=int, default=1)
    ap.add_argument('--log-every', type=int, default=10)
    ap.add_argument('--gen-every', type=int, default=0, help='每 N 步出图一次（0=只在首尾）')
    ap.add_argument('--gen-steps', type=int, default=28)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default=str(ROOT / 'experiments/qwen-2.1-test/experiment/results/overfit_inter01'))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device('cuda')
    out_dir = Path(args.out)
    (out_dir / 'images').mkdir(parents=True, exist_ok=True)

    prompt = load_prompt()
    print('[prompt]', prompt[:110].replace('\n', ' '), '...', flush=True)

    batch, src_pil, tgt_pil = build_batch(RESOLUTION)
    print('[cond] Hi4D 条件契约校验通过', flush=True)

    # ---------- pipeline（全部冻结） ----------
    pipe = QwenImage21Pipeline.from_pretrained(str(MODEL), dtype=torch.bfloat16).to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.transformer.eval().requires_grad_(False)
    pipe.text_encoder.eval().requires_grad_(False)
    pipe.vae.eval().requires_grad_(False)

    # ---------- adapter（可训练） ----------
    adapter = Qwen21BodyAdapterDual().to(device=device, dtype=torch.float32)
    if V6_CKPT.is_file():
        stat = adapter.load_v6_geometry(str(V6_CKPT))
        print('[v6 ] 迁移张量:', stat, flush=True)
    n_train = sum(p.numel() for p in adapter.parameters() if p.requires_grad)
    print(f'[adp] 可训练参数 {n_train/1e6:.2f} M', flush=True)
    adapter.train()

    optimizer = torch.optim.AdamW([p for p in adapter.parameters() if p.requires_grad],
                                  lr=args.lr, weight_decay=0.01)

    cache = Qwen21IPERCache(ROOT / 'experiments/qwen-2.1-test/experiment/results/overfit_inter01_cache',
                            prompt=prompt)
    print('[cache] 构建 source/target latent ...', flush=True)
    pair = cache.pair(pipe, batch, device)
    print('[cache] source_latent', tuple(pair['source_latent'].shape),
          ' target_latent', tuple(pair['target_latent'].shape), flush=True)

    # zero-init 不变量
    with torch.no_grad():
        pre = loss_for_batch(pipe.transformer, adapter, pair, batch, device)[0]
    print(f'[zero] 初始化时 loss={float(pre):.6f}（zero-head 下 ON≡OFF）', flush=True)

    def gen(tag, on):
        return generate(pipe, adapter, batch, prompt, src_pil, tgt_pil, device,
                        args.gen_steps, out_dir / 'images' / f'{tag}.png', on)

    gen('step_0000_off', False)
    gen('step_0000_on', True)

    rows = []
    began = time.perf_counter()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for _ in range(args.accum):
            loss, sigma, calls = loss_for_batch(pipe.transformer, adapter, pair, batch,
                                                device, backward_scale=args.accum)
            losses.append(float(loss.detach()))
        torch.nn.utils.clip_grad_norm_([p for p in adapter.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        if step % args.log_every == 0 or step == 1:
            rows.append({'step': step, 'loss': sum(losses) / len(losses), 'sigma': sigma,
                         'control_calls': calls})
            (out_dir / 'train_log.json').write_text(json.dumps(rows, indent=2))
            print(f'[{step}/{args.steps}] loss={rows[-1]["loss"]:.6f} sigma={sigma:.3f} '
                  f'calls={calls} {time.perf_counter()-began:.0f}s', flush=True)
        if args.gen_every and step % args.gen_every == 0:
            gen(f'step_{step:04d}_off', False)
            gen(f'step_{step:04d}_on', True)
            print(f'    [gen] step {step} OFF/ON 已出图', flush=True)

    torch.save({'adapter_state_dict': adapter.state_dict(),
                'args': vars(args), 'prompt': prompt,
                'loss_history': rows}, out_dir / 'adapter_overfit.pt')
    gen(f'step_{args.steps:04d}_off', False)
    gen(f'step_{args.steps:04d}_on', True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
