#!/usr/bin/env python3
"""Qwen-Image-2.1 BASE ONLY (no adapter, no DeepGen) with the two long detailed prompts."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path('/home/shangguanrz/project/pic-edit')
TEST = ROOT / 'experiments/16-test'
MODEL = ROOT / 'models/Qwen-Image-2.1'

QW, QH = 640, 1088
STEPS, CFG, SEED = 40, 1.0, 42

ZH = """图一是唯一的人物身份、外观、服装与场景来源；图二是唯一的身体姿态、头部朝向、视线方向与面部表情参考。生成一张真实、自然的全身人物照片。

【1. 人物身份与外观锁定（最高优先级）】
最终人物必须是图一中的同一个人，严格保留：
- 面部身份：原有脸型、五官比例、眼睛、鼻子、嘴巴形状、下颌轮廓、肤色、年龄特征。
- 头部特征：原有黑色侧分发型、发际线、眼镜及镜框。
- 身体特征：原有身高比例、肩宽、躯干比例、四肢长度、体型。
- 服装配饰：原有深蓝色西装外套、白色衬衫、深色条纹领带、浅灰色西裤、黑色皮鞋及金属腕表。保持款式、颜色、材质与细节。
严禁使用图二人物的脸、发型、体型或服装替换图一人物。

【2. 身体姿态精确迁移（严格参考图二）】
身体与手臂：
- 躯干基本直立，正面略微偏向画面右侧，肩部自然放松。
- 画面右侧的手臂向外抬起，肘部自然弯曲，手掌朝上，五指微微张开。
- 抬起的手臂手掌上方放置一颗完整的橙色篮球，带清晰黑色纹路，与手掌保持很小距离，呈现指尖托球或轻轻旋转篮球的瞬间。
- 画面左侧的手臂自然下垂，略微远离躯干，手指自然舒展，严格参考图二。
- 双腿自然分开，双脚稳固落地，保持图二的重心分布、腿部方向与身体比例。
头部朝向（非常重要）：
- 头部明显向画面右侧转动，呈现清晰的侧面或接近侧面的视角。
- 不允许正面面对镜头，不允许看向观众。
- 下巴微微抬起，眼睛注视画面右侧手掌上方的篮球。
- 头部转动角度、颈部姿态与视线方向尽量贴近图二。

【3. 面部表情精确迁移（非常重要）】
复制图二的面部表情，但必须保留图一人物原有的面部身份。
- 嘴唇向前微微嘟起，嘴巴略微张开，呈现朝篮球轻轻吹气的动作。
- 面部整体自然放松，带有专注、略微俏皮的神态。
- 眼睛看向篮球，而不是镜头。
- 头部转向、嘴部动作与视线必须协调一致。
注意：迁移的是图二的面部表情与肌肉动作，而不是图二人物的五官与脸部身份。

【4. 背景、摄影与构图保持】
以图一作为场景的唯一参考：
- 保留雨后城市街道、远处建筑、路边树木、模糊车灯与湿润地面反光。
- 保留原始冷蓝色调、黄昏光线、柔和环境光与真实摄影质感。
- 保留原始竖幅全身构图、相机高度、拍摄角度、透视关系与主体大小。
- 人物依然处于图一原有的位置附近，仅为适应新姿势调整四肢空间。
- 背景不得替换成图二的白色摄影棚或几何色块。

【5. 严格禁止】
禁止改变人物身份、年龄、体型、脸型、眼镜、发型与衣服；禁止把图二人物的面孔融合到图一人物上；禁止正脸直视镜头；禁止用微笑替代图二的嘟嘴吹气表情；禁止抬错手臂；禁止将篮球放到画面左侧；禁止改变服装；禁止出现额外手指、畸形手掌或不自然的四肢。

【6. 最终效果】
图一中的原人物，穿着图一中的完整西装，站在图一原有的雨后城市街道上，精准摆出图二中的身体姿势，头转向画面右侧，注视右侧手掌上方的篮球，并做出图二中嘟嘴吹气的面部表情。
身份来自图一，身体姿态与表情来自图二，服装与背景来自图一。"""

EN = """Task: Perform an identity-preserving human pose transfer using two reference images.

- Image 1: The exclusive source of character identity, facial features, hairstyle, glasses, body proportions, clothing, accessories, background, and photographic style.
- Image 2: The exclusive reference for body pose, limb arrangement, head orientation, gaze direction, and facial expression.

The output must depict the EXACT SAME MAN from Image 1, not the person from Image 2.

1. STRICT IDENTITY AND APPEARANCE PRESERVATION
Preserve the original person's recognizable identity with maximum fidelity:
- Original facial structure, eyes, nose, lips, jawline, skin tone, and apparent age.
- Original black side-parted hairstyle, hairline, and rectangular glasses.
- Original physique, shoulder width, height proportions, limb lengths, and body build.
- Original dark blue suit jacket, white dress shirt, dark striped tie, light gray trousers, polished black leather shoes, and metallic wristwatch.
Do not borrow or blend any identity, facial structure, physique, hairstyle, or clothing from Image 2.

2. PRECISE BODY POSE TRANSFER FROM IMAGE 2
Torso and arms:
- Keep the torso upright, with a subtle orientation toward the RIGHT side of the image.
- The arm appearing on the RIGHT side of the image must be raised outward at approximately chest-to-shoulder height, with a naturally bent elbow.
- The raised palm faces upward, with slightly separated and relaxed fingers.
- Place a complete orange basketball with clear black channel lines immediately above the raised palm, appearing delicately balanced or spinning on the fingertips.
- The arm appearing on the LEFT side of the image hangs naturally downward, slightly separated from the torso, with relaxed, slightly spread fingers.
- Match the relative arm angles, shoulder positions, and hand placement in Image 2.
Legs and stance:
- Both feet remain grounded. Legs are naturally separated, approximately shoulder-width apart.
- Maintain balanced weight distribution and match the lower-body pose and leg orientation from Image 2.

3. EXACT HEAD ORIENTATION AND FACIAL EXPRESSION TRANSFER - CRITICAL
Head orientation:
- Turn the head distinctly toward the RIGHT side of the frame.
- Show a clear three-quarter-to-side-profile view, closely matching Image 2.
- The chin is slightly raised. The eyes are directed at the basketball on the RIGHT.
- The character must NOT face the camera or make eye contact with the viewer.
Facial expression:
- Reproduce the distinctive pursed-lip expression from Image 2.
- The lips should protrude slightly forward, forming a small rounded opening, as though gently blowing air toward the basketball.
- The expression should look relaxed, concentrated, and subtly playful.
- Match the reference's mouth movement, gaze, and head orientation simultaneously.
IMPORTANT: Transfer facial expression and head pose only. Preserve the original facial identity, bone structure, skin tone, glasses, and hairstyle from Image 1. Do not transfer the face of the person in Image 2.

4. PRESERVE THE ORIGINAL BACKGROUND AND PHOTOGRAPHY
Maintain the exact visual environment of Image 1 as closely as possible:
- Rainy urban street at twilight. Blurred distant buildings and roadside trees.
- Reflections of vehicle lights on wet pavement. Cool blue-gray cinematic color grading.
- Original lighting direction, shadows, depth of field, and photographic realism.
- Original vertical full-body composition, camera height, perspective, and approximate subject scale and position.
Only allow the spatial adjustments necessary to accommodate the new pose.
No studio background, no geometric decorations, no new environmental objects.

5. STRICT NEGATIVE CONSTRAINTS
No identity change. No face swapping. No facial blending. No hairstyle change. No missing glasses. No body shape modification. No clothing replacement. No black turtleneck. No white suspenders. No plaid trousers. No direct front-facing gaze. No neutral straight-lipped expression. No ordinary smile. No basketball on the LEFT side of the frame. No reversed arm arrangement. No extra fingers, malformed hands, duplicated limbs, or unnatural anatomy.

6. FINAL TARGET
The final result must show the man from Image 1, wearing exactly his original blue suit outfit, standing in the original rainy urban environment, while precisely adopting the body pose, right-facing head orientation, gaze, and pursed-lip blowing expression from Image 2, with an orange basketball balanced just above his raised hand on the RIGHT side of the image.

Priority order:
1. Character identity and clothing from Image 1.
2. Exact body pose, facial expression, and head orientation from Image 2.
3. Original background, camera perspective, and photographic appearance from Image 1.
Transfer the pose and expression - never transfer the person."""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(TEST / 'stage3_detailed_prompt'))
    ap.add_argument('--offload', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()

    from diffusers import QwenImage21Pipeline

    dev = torch.device('cuda')
    out = Path(args.out); (out / 'images').mkdir(parents=True, exist_ok=True)

    A = Image.open(next((TEST / 'source/p-A').glob('*.jpg'))).convert('RGB').resize((QW, QH), Image.LANCZOS)
    B = Image.open(next((TEST / 'source/p-B').glob('*.jpg'))).convert('RGB').resize((QW, QH), Image.LANCZOS)

    pipe = QwenImage21Pipeline.from_pretrained(str(MODEL), dtype=torch.bfloat16)
    if args.offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(dev)
    pipe.set_progress_bar_config(disable=True)
    print(f'[setup] offload={args.offload}  zh_chars={len(ZH)}  en_chars={len(EN)}', flush=True)

    steps = 4 if args.smoke else STEPS
    rows = []
    for tag, prompt in (('zh_detailed', ZH), ('en_detailed', EN)):
        t0 = time.perf_counter()
        gen = torch.Generator('cpu').manual_seed(SEED)
        with torch.no_grad():
            img = pipe(prompt=prompt, image=[A, B], width=QW, height=QH,
                       output_resolution=max(QW, QH), num_inference_steps=steps,
                       true_cfg_scale=CFG, use_kv_cache=True, generator=gen).images[0]
        p = out / 'images' / f'qwen_base_{tag}.png'
        img.save(p)
        rows.append({'tag': tag, 'prompt': prompt, 'prompt_chars': len(prompt),
                     'seconds': round(time.perf_counter() - t0, 2), 'size': list(img.size),
                     'model': 'Qwen-Image-2.1 base (NO adapter)', 'refs': '[A, B]',
                     'steps': steps, 'true_cfg': CFG, 'seed': SEED,
                     'output_resolution': max(QW, QH), 'kv_cache': True,
                     'source_a': str(next((TEST / 'source/p-A').glob('*.jpg'))),
                     'source_b': str(next((TEST / 'source/p-B').glob('*.jpg')))})
        print(f'[qwen-base] {tag}  {time.perf_counter()-t0:.1f}s  {img.size}', flush=True)

    (out / 'results.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
