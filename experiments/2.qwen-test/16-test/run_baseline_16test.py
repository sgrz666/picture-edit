#!/usr/bin/env python3
"""16-test stage 1: the 8 BASELINE runs (no adapter, no geometry conditions).

Configs covered here:
    deepgen_base   : DeepGen 1.0, single `image` = left-A | right-B concatenation, output cropped
    qwen_base      : Qwen-Image-2.1, `image = [A, B]` multi-reference (no concatenation)

Prompts: 2 languages x 2 complexities = 4 prompts, x 2 configs = 8 images.

Adapter runs (+ geometry) are stage 2 and are NOT handled here.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw

ROOT = Path('/home/shangguanrz/project/pic-edit')
TEST = ROOT / 'experiments/16-test'
SRC_A = TEST / 'source/p-A'
SRC_B = TEST / 'source/p-B'
DEEPGEN = ROOT / 'models/DeepGen-1.0-diffusers'
QWEN = ROOT / 'models/Qwen-Image-2.1'

# ---- 工作分辨率 ----
CONCAT_HEIGHT = 512                 # 拼接参考图的工作高度
DEEP_H, DEEP_W = 896, 512           # 生成尺寸按 A 的比例(0.571)，与拼接图无关
QWEN_W, QWEN_H = 640, 1088          # 0.588，贴近 A 的 0.583；均为 16 的倍数
DEEP_STEPS, DEEP_CFG = 50, 4.0      # DeepGen 默认
QWEN_STEPS, QWEN_CFG = 40, 1.0
SEED = 42

PROMPTS = {
    ('zh', 'simple'): (
        '让图一中的这位男士摆出图二中人物的姿势，并让他手中托起一个篮球。'
        '保持他的外貌、体型、服装、面部和背景完全不变。'
    ),
    ('zh', 'complex'): (
        '图一是要保留的人物，图二是姿态参考。\n'
        '请编辑图一，只改变这位男士的肢体动作，动作对齐图二：'
        '画面右侧的手臂抬起至胸口高度、肘部弯曲、手掌向上托举；'
        '画面左侧的手臂自然下垂于身侧、手指微微张开；双腿分开站立，重心均匀落在双脚上；头部略微上扬。\n'
        '画面右侧那只抬起的手中托着一个橙色的篮球，球体完整、表面有清晰的黑色纹路，悬在手掌上方。\n'
        '保持他的脸型、五官、眼镜、发型、肤色、年龄和体型完全不变；'
        '保持他身上的深蓝色西装外套、白色衬衫、深色领带、浅灰色西裤和黑色皮鞋完全不变；'
        '保持黄昏雨天城市街道的背景，以及画面的构图、景别、人物大小与位置、镜头视角、'
        '光照方向和整体色调完全不变。\n'
        '不要引入图二中的其他任何元素——不要白色影棚背景，不要蓝紫色几何色块，'
        '不要黑色高领毛衣、白色背带和格纹裤。'
    ),
    ('en', 'simple'): (
        'Make the man in the first image take the pose of the person in the second image, '
        'and have him hold up a basketball in one hand. '
        'Keep his appearance, body shape, clothing, face and background unchanged.'
    ),
    ('en', 'complex'): (
        'Image 1 shows the person to preserve. Image 2 shows the pose to adopt.\n'
        'Edit image 1 and change only his body posture, matching the pose in image 2: '
        'the arm on the right side of the frame is raised to chest height, elbow bent, palm facing up; '
        'the arm on the left side of the frame hangs relaxed at his side with the fingers slightly open; '
        'both legs stand apart with the weight evenly on both feet; the head is tilted slightly up.\n'
        'A complete orange basketball with clear dark seams rests above the palm of the raised hand.\n'
        'Keep his face shape, facial features, glasses, hairstyle, skin tone, age and body build '
        'exactly unchanged; keep his dark blue suit jacket, white shirt, dark tie, light grey trousers '
        'and black leather shoes exactly unchanged; keep the city street on a rainy dusk in the '
        'background, together with the framing, crop, his size and position in the frame, the camera '
        'angle, the lighting direction and the overall colour grading, exactly unchanged.\n'
        'Do not introduce any other element from image 2 - no white studio backdrop, '
        'no blue and purple geometric shapes, no black turtleneck, no white suspenders, no plaid trousers.'
    ),
}


GiB = 2 ** 30


def vram() -> tuple[float, float]:
    free, total = torch.cuda.mem_get_info()
    return free / GiB, total / GiB


def apply_vram_cap(reserve_gib: float = 6.0, max_allow_gib: float = 26.0) -> float:
    """硬性限制本进程的显存占用，保证并行的人脸训练不被挤占。"""
    free, total = vram()
    allow = max(6.0, min(max_allow_gib, free - reserve_gib))
    torch.cuda.set_per_process_memory_fraction(allow * GiB / (total * GiB), 0)
    print(f'[mem] free {free:.2f} / total {total:.2f} GiB -> per-process cap {allow:.2f} GiB',
          flush=True)
    return allow


def wait_for_headroom(need_gib: float = 2.0, timeout_s: float = 21600.0,
                      consecutive: int = 1) -> None:
    """等到真正安全的窗口：需要连续 N 次采样都满足空闲阈值。

    这台机器上同时有人脸训练（稳定 ~25.6 GiB）和用户随时启动的 eval 任务
    （峰值 ~35 GiB），所以必须等 eval 退出的空档，而不是抢那 24 GiB 的余量。
    """
    began = time.perf_counter()
    streak = 0
    while time.perf_counter() - began < timeout_s:
        free, _ = vram()
        if free >= need_gib:
            streak += 1
            if streak >= consecutive:
                print(f'[mem] headroom ok: free {free:.2f} GiB (连续 {streak} 次)', flush=True)
                return
        else:
            if streak:
                print(f'[mem] 空闲回落 {free:.2f} GiB，重新计数', flush=True)
            streak = 0
        print(f'[mem] free {free:.2f} GiB < {need_gib} GiB，等待其他任务...', flush=True)
        time.sleep(25)
    raise RuntimeError('no VRAM headroom within timeout')


def start_watchdog(threshold_gib: float = 1.0, interval_s: float = 3.0) -> None:
    """后台线程：GPU 空闲降到阈值以下就终止本实验（只退出本进程）。"""
    import os
    import threading

    def loop() -> None:
        while True:
            try:
                free, _ = torch.cuda.mem_get_info()
            except Exception:
                return
            if free / GiB < threshold_gib:
                print(f'[WATCHDOG] free {free / GiB:.2f} GiB < {threshold_gib} GiB -> '
                      f'终止本实验，避免影响并行任务', flush=True)
                os._exit(2)
            time.sleep(interval_s)

    threading.Thread(target=loop, daemon=True).start()
    print(f'[watchdog] 已启用：空闲 < {threshold_gib} GiB 时自动退出', flush=True)


def low_vram(pipe, sequential: bool = False) -> None:
    """权重留在 CPU，按需搬运。

    sequential=True 时逐层搬运，GPU 峰值降到几 GiB —— 在这台同时跑着
    人脸训练/评测评测的机器上，这是唯一能保证不 OOM 的模式。
    """
    if sequential:
        pipe.enable_sequential_cpu_offload()
    else:
        pipe.enable_model_cpu_offload()
    # 逐个尝试所有可用的省显存开关（不同 pipeline 支持程度不同）
    for name in ('enable_attention_slicing', 'enable_vae_slicing', 'enable_vae_tiling',
                 'enable_gradient_checkpointing'):
        try:
            getattr(pipe, name)()
            print(f'[mem] {name}: on', flush=True)
        except Exception as exc:
            print(f'[mem] {name}: n/a ({type(exc).__name__})', flush=True)
    pipe.set_progress_bar_config(disable=True)


def one(path_glob: Path) -> Path:
    files = sorted(path_glob.parent.glob(path_glob.name))
    if not files:
        raise FileNotFoundError(path_glob)
    return files[0]


def build_concat(a: Image.Image, b: Image.Image, height: int) -> Image.Image:
    """左 A 右 B，等高并排，中间留 12px 分隔带。"""
    wa = max(16, round(a.width * height / a.height))
    wb = max(16, round(b.width * height / b.height))
    gap = 12
    canvas = Image.new('RGB', (wa + gap + wb, height), (255, 255, 255))
    canvas.paste(a.resize((wa, height), Image.LANCZOS), (0, 0))
    canvas.paste(b.resize((wb, height), Image.LANCZOS), (wa + gap, 0))
    return canvas


def round64(v: int) -> int:
    return max(64, int(round(v / 64.0)) * 64)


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
    ap.add_argument('--out', default=str(TEST / 'stage1_baselines'))
    ap.add_argument('--only', default=None, help='逗号分隔的 config，如 deepgen_base,qwen_base')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()

    start_watchdog(threshold_gib=1.0)
    out = Path(args.out)
    (out / 'images').mkdir(parents=True, exist_ok=True)
    a_path, b_path = one(SRC_A / '*.jpg'), one(SRC_B / '*.jpg')
    A = Image.open(a_path).convert('RGB')
    B = Image.open(b_path).convert('RGB')
    print(f'[input] A {A.size}  B {B.size}', flush=True)

    concat = build_concat(A, B, CONCAT_HEIGHT)
    ch, cw = DEEP_H, DEEP_W
    print(f'[input] concat(ref) {concat.size} -> deepgen out {cw}x{ch} (A aspect)', flush=True)

    configs = [c.strip() for c in (args.only.split(',') if args.only else ['deepgen_base', 'qwen_base'])]
    steps_override = 4 if args.smoke else None
    rows: list[dict] = []

    # ---------------- DeepGen base ----------------
    if 'deepgen_base' in configs:
        import sys
        sys.path.insert(0, str(DEEPGEN))
        from deepgen_pipeline import DeepGenPipeline
        wait_for_headroom()
        apply_vram_cap()
        pipe = DeepGenPipeline.from_pretrained(str(DEEPGEN), torch_dtype=torch.bfloat16,
                                               trust_remote_code=True)
        low_vram(pipe)
        for (lang, cx), prompt in PROMPTS.items():
            t0 = time.perf_counter()
            with torch.no_grad():
                res = pipe(prompt=prompt, image=concat, height=ch, width=cw,
                           num_inference_steps=steps_override or DEEP_STEPS,
                           guidance_scale=DEEP_CFG, seed=SEED)
            img = res.images[0]
            tag = f'deepgen_base_{lang}_{cx}'
            img.save(out / 'images' / f'{tag}_raw.png')
            # 生成时已按 A 的比例，这里只做一次精确对齐（居中裁剪，不切主体）
            ar = A.width / A.height
            hh = img.height
            ww = max(1, round(hh * ar))
            if ww <= img.width:
                left = (img.width - ww) // 2
                final = img.crop((left, 0, left + ww, hh))
            else:
                final = img.resize((ww, hh), Image.LANCZOS)
            final.save(out / 'images' / f'{tag}_cropped.png')
            label(final, f'DeepGen base | {lang} | {cx}',
                  f'{time.perf_counter()-t0:.1f}s  {ch}x{cw} -> crop {final.size}').save(
                out / 'images' / f'{tag}.png')
            rows.append({'config': 'deepgen_base', 'lang': lang, 'complexity': cx,
                         'prompt': prompt, 'seconds': round(time.perf_counter() - t0, 2),
                         'raw_size': list(img.size), 'cropped_size': list(final.size),
                         'steps': steps_override or DEEP_STEPS, 'cfg': DEEP_CFG, 'seed': SEED})
            print(f'[deepgen] {tag}  {time.perf_counter()-t0:.1f}s  raw {img.size} crop {final.size}',
                  flush=True)
        del pipe
        torch.cuda.empty_cache()

    # ---------------- Qwen base ----------------
    if 'qwen_base' in configs:
        from diffusers import QwenImage21Pipeline
        wait_for_headroom()
        apply_vram_cap()
        pipe = QwenImage21Pipeline.from_pretrained(str(QWEN), dtype=torch.bfloat16)
        low_vram(pipe)
        for (lang, cx), prompt in PROMPTS.items():
            t0 = time.perf_counter()
            gen = torch.Generator('cpu').manual_seed(SEED)
            with torch.no_grad():
                res = pipe(prompt=prompt, image=[A, B], width=QWEN_W, height=QWEN_H,
                           output_resolution=max(QWEN_W, QWEN_H),
                           num_inference_steps=steps_override or QWEN_STEPS,
                           true_cfg_scale=QWEN_CFG, use_kv_cache=True, generator=gen)
            img = res.images[0]
            tag = f'qwen_base_{lang}_{cx}'
            img.save(out / 'images' / f'{tag}_raw.png')
            label(img, f'Qwen-2.1 base | {lang} | {cx}',
                  f'{time.perf_counter()-t0:.1f}s  {QWEN_W}x{QWEN_H}').save(
                out / 'images' / f'{tag}.png')
            rows.append({'config': 'qwen_base', 'lang': lang, 'complexity': cx,
                         'prompt': prompt, 'seconds': round(time.perf_counter() - t0, 2),
                         'raw_size': list(img.size), 'steps': steps_override or QWEN_STEPS,
                         'cfg': QWEN_CFG, 'seed': SEED})
            print(f'[qwen] {tag}  {time.perf_counter()-t0:.1f}s  {img.size}', flush=True)
        del pipe
        torch.cuda.empty_cache()

    (out / 'results.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
