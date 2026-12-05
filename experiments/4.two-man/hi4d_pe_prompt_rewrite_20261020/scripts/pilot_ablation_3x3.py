#!/usr/bin/env python3
"""Hi4D Dual-Person PE-I2I 3x3 Prompt Ablation Study.

Compares 3 condition configurations across 3 diverse dual-person interaction samples:
- Condition 1 (3 images): A + Combined Skeleton + B
- Condition 2 (5 images): A + Combined Skeleton + Skeleton A + Skeleton B + B
- Condition 3 (4 images): A + Skeleton A + Skeleton B + B

Samples:
1. hug00 (intense front hug, heavy overlap)
2. backhug02 (back hug, front-back depth occlusion)
3. dance02 (two-person dance, dynamic hand-holding / separation)
"""

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

SAMPLES = [
    {
        'name': 'Sample 1 (hug00 - front hug)',
        'action': 'hug00',
        'pair_id': 'test_pair00_hug00_cam4_000109_000026',
        'source_rgb': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair00/hug00/rgb/000109.png',
        'target_rgb': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair00/hug00/rgb/000026.png',
        'target_pose_A': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair00/hug00/pose/A/000026.png',
        'target_pose_B': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair00/hug00/pose/B/000026.png',
        'target_pose_combined': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair00/hug00/pose/combined/000026.png',
    },
    {
        'name': 'Sample 2 (backhug02 - back hug)',
        'action': 'backhug02',
        'pair_id': 'test_pair02_backhug02_cam64_000101_000001',
        'source_rgb': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/backhug02/rgb/000101.png',
        'target_rgb': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/backhug02/rgb/000001.png',
        'target_pose_A': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/backhug02/pose/A/000001.png',
        'target_pose_B': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/backhug02/pose/B/000001.png',
        'target_pose_combined': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/backhug02/pose/combined/000001.png',
    },
    {
        'name': 'Sample 3 (dance02 - dynamic dance)',
        'action': 'dance02',
        'pair_id': 'test_pair02_dance02_cam4_000150_000011',
        'source_rgb': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/dance02/rgb/000150.png',
        'target_rgb': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/dance02/rgb/000011.png',
        'target_pose_A': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/dance02/pose/A/000011.png',
        'target_pose_B': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/dance02/pose/B/000011.png',
        'target_pose_combined': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/dance02/pose/combined/000011.png',
    },
]

CONDITIONS = {
    'cond1_3img_combined': {
        'name': 'Condition 1 (3-Img Baseline: A + Combined Skeleton + B)',
        'image_keys': ['source_rgb', 'target_pose_combined', 'target_rgb'],
        'forbidden_token': '<image3>',
        'forbidden_words': ['image 3', 'image3'],
        'system_suffix': (
            '\n\nHI4D DUAL-PERSON POSE-TRANSFER OUTPUT REFERENCE CONTRACT. '
            'You receive three images: <image1> is the source photograph, <image2> is the combined pose skeleton, '
            'and <image3> is the target photograph. '
            'The downstream editor receives only <image1> and <image2>. '
            'Therefore rewritten_prompt MUST NOT contain <image3> or the words "image 3" / "image3". '
            'Refer only to the source photograph as <image1> and the combined skeleton as <image2>. '
            'Describe the mutual interaction explicitly in words. Return standard JSON with rewritten_prompt, '
            'wh_ratio="", ratio_follow="<image1>".'
        ),
        'instruction': (
            'Write a precise English editing instruction for two-person pose transfer on Hi4D. '
            '<image1> is the source photograph containing two people: preserve each person\'s facial identity, '
            'hair, clothing, footwear, and the indoor background without identity swap. '
            '<image2> is the combined dual-person pose skeleton showing both bodies in the target interaction. '
            '<image3> is the target photograph: use it together with <image2> to describe the target interaction '
            '({action}), mutual proximity, torso contact, arm wraps, and hand positions. Never copy clothes from <image3>. '
            'The downstream editor receives only <image1> and <image2>. In rewritten_prompt refer to the source as <image1> '
            'and the skeleton as <image2>. DO NOT mention "<image3>" or "image 3". Write one detailed paragraph (220-350 words). '
            'Return the JSON contract.'
        ),
    },
    'cond2_5img_combined_and_split': {
        'name': 'Condition 2 (5-Img Fusion: A + Combined + Skeleton A + Skeleton B + B)',
        'image_keys': ['source_rgb', 'target_pose_combined', 'target_pose_A', 'target_pose_B', 'target_rgb'],
        'forbidden_token': '<image5>',
        'forbidden_words': ['image 5', 'image5'],
        'system_suffix': (
            '\n\nHI4D DUAL-PERSON POSE-TRANSFER OUTPUT REFERENCE CONTRACT. '
            'You receive five images: <image1> is the source photograph, <image2> is the combined dual-person skeleton, '
            '<image3> is person 1\'s isolated skeleton, <image4> is person 2\'s isolated skeleton, '
            'and <image5> is the target photograph. '
            'The downstream editor receives only <image1> and the pose guides. '
            'Therefore rewritten_prompt MUST NOT contain <image5> or the words "image 5" / "image5". '
            'Refer to the source photograph as <image1>, and refer to the pose guides as <image2> (combined skeleton), '
            '<image3> (person 1 skeleton), and <image4> (person 2 skeleton). '
            'Describe the mutual interaction explicitly in words. Return standard JSON with rewritten_prompt, '
            'wh_ratio="", ratio_follow="<image1>".'
        ),
        'instruction': (
            'Write a precise English editing instruction for two-person pose transfer on Hi4D. '
            '<image1> is the source photograph containing two people: preserve both individuals\' identities, '
            'clothes, and background without identity swap. '
            '<image2> is the combined dual-person skeleton showing the overall interaction and spatial distance. '
            '<image3> is the isolated skeleton of the person on the left (person 1), showing their exact arm/leg joints without overlap confusion. '
            '<image4> is the isolated skeleton of the person on the right (person 2), showing their exact arm/leg joints without overlap confusion. '
            '<image5> is the target photograph: use it together with the skeletons to understand the true interaction ({action}), '
            'torso contact, gaze direction, and hand placement. Never copy clothes or identity from <image5>. '
            'The downstream editor does NOT see <image5>. In rewritten_prompt refer to the source as <image1>, '
            'the overall skeleton as <image2>, and individual skeletons as <image3> and <image4>. '
            'DO NOT mention "<image5>" or "image 5". Write one detailed paragraph (220-350 words). Return the JSON contract.'
        ),
    },
    'cond3_4img_split_only': {
        'name': 'Condition 3 (4-Img Disentangled: A + Skeleton A + Skeleton B + B)',
        'image_keys': ['source_rgb', 'target_pose_A', 'target_pose_B', 'target_rgb'],
        'forbidden_token': '<image4>',
        'forbidden_words': ['image 4', 'image4'],
        'system_suffix': (
            '\n\nHI4D DUAL-PERSON POSE-TRANSFER OUTPUT REFERENCE CONTRACT. '
            'You receive four images: <image1> is the source photograph, <image2> is person 1\'s individual skeleton, '
            '<image3> is person 2\'s individual skeleton, and <image4> is the target photograph. '
            'The downstream editor receives only <image1>, <image2>, and <image3>. '
            'Therefore rewritten_prompt MUST NOT contain <image4> or the words "image 4" / "image4". '
            'Refer to the source photograph as <image1>, person 1\'s skeleton as <image2>, and person 2\'s skeleton as <image3>. '
            'Describe the mutual interaction explicitly in words. Return standard JSON with rewritten_prompt, '
            'wh_ratio="", ratio_follow="<image1>".'
        ),
        'instruction': (
            'Write a precise English editing instruction for two-person pose transfer on Hi4D. '
            '<image1> is the source photograph containing two people: preserve each person\'s facial identity, '
            'hair, clothing, and background without identity swap. '
            '<image2> is the isolated skeleton of the person on the left (person 1). '
            '<image3> is the isolated skeleton of the person on the right (person 2). '
            '<image4> is the target photograph: use it together with <image2> and <image3> to understand the mutual '
            'interaction ({action}), spatial proximity, torso contact, arm wraps, and hand placement. '
            'Never copy clothes or identity from <image4>. '
            'The downstream editor receives only <image1>, <image2>, and <image3>. '
            'In rewritten_prompt refer to the source as <image1>, person 1\'s skeleton as <image2>, and person 2\'s skeleton as <image3>. '
            'DO NOT mention "<image4>" or "image 4". Write one detailed paragraph (220-350 words). Return the JSON contract.'
        ),
    },
}

def parse_answer(raw: str) -> dict:
    match = re.search(r'\{.*\}', raw, flags=re.DOTALL)
    if not match:
        raise ValueError('no JSON block found in output')
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError as err:
        cleaned = re.sub(r'[\x00-\x1f]', ' ', match.group(0))
        return json.loads(cleaned)

def main():
    parser = argparse.ArgumentParser(description='Run 3x3 Hi4D Ablation Study')
    parser.add_argument('--model-dir', type=Path, default=Path('/data/shangguanrz/pic-edit-models/Qwen-Image-2.1-PE-I2I'))
    parser.add_argument('--output-dir', type=Path, default=Path('output/pilot_ablation_3x3'))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    system_base = (args.model_dir / 'system_prompt.txt').read_text(encoding='utf-8')

    print(f'Loading model from {args.model_dir}...')
    processor = AutoProcessor.from_pretrained(str(args.model_dir))
    model = AutoModelForImageTextToText.from_pretrained(str(args.model_dir), dtype=torch.bfloat16).to('cuda').eval()
    print('Model loaded successfully!\n')

    all_results = []
    
    for sample_idx, sample in enumerate(SAMPLES, start=1):
        print(f'=============================================================')
        print(f'SAMPLE {sample_idx}/3: {sample["name"]} - {sample["pair_id"]}')
        print(f'=============================================================')

        sample_results = {'sample': sample, 'conditions': {}}

        for cond_key, cond_cfg in CONDITIONS.items():
            print(f'\n--- Running {cond_cfg["name"]} ---')
            images = []
            for key in cond_cfg['image_keys']:
                img_path = Path(sample[key])
                with Image.open(img_path) as opened:
                    images.append(opened.convert('RGB'))

            effective_system = system_base + cond_cfg['system_suffix']
            inst = cond_cfg['instruction'].format(action=sample['action'])

            messages = [
                {'role': 'system', 'content': [{'type': 'text', 'text': effective_system}]},
                {'role': 'user', 'content': [
                    *[{'type': 'image', 'image': img} for img in images],
                    {'type': 'text', 'text': inst}
                ]}
            ]

            inputs = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                enable_thinking=False, return_dict=True, return_tensors='pt'
            ).to('cuda')

            t0 = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=2048,
                    do_sample=True,
                    temperature=1.0,
                    top_p=0.95,
                    top_k=20,
                    eos_token_id=[248044, 248046]
                )
            latency = time.perf_counter() - t0
            tokens = generated[0, inputs['input_ids'].shape[1]:]
            raw = processor.decode(tokens, skip_special_tokens=True)

            # Check compliance
            forbidden_hit = False
            for fw in cond_cfg['forbidden_words'] + [cond_cfg['forbidden_token']]:
                if fw.lower() in raw.lower():
                    forbidden_hit = True
                    break

            try:
                answer = parse_answer(raw)
                prompt_text = answer.get('rewritten_prompt', raw)
            except Exception:
                prompt_text = raw

            words_count = len(prompt_text.split())
            print(f'Result: tokens={len(tokens)} words={words_count} latency={latency:.1f}s forbidden_hit={forbidden_hit}')

            res_entry = {
                'condition_key': cond_key,
                'condition_name': cond_cfg['name'],
                'input_images_count': len(images),
                'latency_seconds': round(latency, 2),
                'tokens_count': int(len(tokens)),
                'words_count': words_count,
                'forbidden_hit': forbidden_hit,
                'rewritten_prompt': prompt_text,
                'raw_output': raw,
            }
            sample_results['conditions'][cond_key] = res_entry

        all_results.append(sample_results)

    # Save results json
    results_path = args.output_dir / 'results.json'
    results_path.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\nAll 9 evaluations complete! Saved results to {results_path}')

    # Generate Markdown Report
    generate_markdown_report(all_results, args.output_dir / 'comparison_report.md')
    print(f'Markdown comparison report generated at {args.output_dir / "comparison_report.md"}')


def generate_markdown_report(results: list[dict], out_path: Path) -> None:
    md = []
    md.append('# Hi4D 双人姿态提示词消融实验报告（3x3 对比）\n')
    md.append(f'**评测时间**: {time.strftime("%Y-%m-%d %H:%M:%S")}\n')
    md.append('**实验设计**:\n')
    md.append('- **Condition 1 (3 图基线)**: A + 双人合并骨架 + B')
    md.append('- **Condition 2 (5 图融合)**: A + 双人合并骨架 + 人物1独立骨架 + 人物2独立骨架 + B')
    md.append('- **Condition 3 (4 图解耦)**: A + 人物1独立骨架 + 人物2独立骨架 + B\n')
    md.append('---\n')

    for s_idx, entry in enumerate(results, start=1):
        sample = entry['sample']
        conds = entry['conditions']
        md.append(f'## 样本 {s_idx}: {sample["name"]}\n')
        md.append(f'- **Pair ID**: `{sample["pair_id"]}`')
        md.append(f'- **动作类型**: `{sample["action"]}`\n')

        md.append('| 实验组别 | 输入图数 | 生成词数 | 耗时(s) | 目标图泄露违规 |')
        md.append('| :--- | :--- | :--- | :--- | :--- |')
        for ck, cv in conds.items():
            status = '❌ 违规' if cv['forbidden_hit'] else '✅ 通过'
            md.append(f'| **{cv["condition_name"]}** | {cv["input_images_count"]} 张 | {cv["words_count"]} 词 | {cv["latency_seconds"]}s | {status} |')
        md.append('\n')

        md.append('### 提示词效果对比详情:\n')
        for ck, cv in conds.items():
            md.append(f'#### 🔹 {cv["condition_name"]}\n')
            md.append('```text')
            md.append(cv['rewritten_prompt'])
            md.append('```\n')

        md.append('---\n')

    out_path.write_text('\n'.join(md), encoding='utf-8')

if __name__ == '__main__':
    main()
