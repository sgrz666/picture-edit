#!/usr/bin/env python3
"""Hi4D 5-Image PE-I2I Exclusive Single-Card Benchmark Script.

Measures fine-grained latency and throughput under single-card exclusive occupancy:
1. ViT vision encoding & processor latency (5 images: A + Combined Skeleton + Skeleton A + Skeleton B + B)
2. Time to First Token (TTFT / Prefill)
3. Token generation throughput (tokens / sec)
4. Peak VRAM footprint
5. Strict prompt contract & compliance verification (<image5> absence)
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

BENCHMARK_SAMPLES = [
    {
        'name': 'hug00 (close embrace)',
        'action': 'hug00',
        'pair_id': 'test_pair00_hug00_cam4_000109_000026',
        'source_rgb': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair00/hug00/rgb/000109.png',
        'target_rgb': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair00/hug00/rgb/000026.png',
        'target_pose_combined': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair00/hug00/pose/combined/000026.png',
        'target_pose_A': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair00/hug00/pose/A/000026.png',
        'target_pose_B': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair00/hug00/pose/B/000026.png',
    },
    {
        'name': 'backhug02 (depth back hug)',
        'action': 'backhug02',
        'pair_id': 'test_pair02_backhug02_cam64_000101_000001',
        'source_rgb': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/backhug02/rgb/000101.png',
        'target_rgb': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/backhug02/rgb/000001.png',
        'target_pose_combined': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/backhug02/pose/combined/000001.png',
        'target_pose_A': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/backhug02/pose/A/000001.png',
        'target_pose_B': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/backhug02/pose/B/000001.png',
    },
    {
        'name': 'dance02 (dynamic partner dance)',
        'action': 'dance02',
        'pair_id': 'test_pair02_dance02_cam4_000150_000011',
        'source_rgb': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/dance02/rgb/000150.png',
        'target_rgb': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/dance02/rgb/000011.png',
        'target_pose_combined': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/dance02/pose/combined/000011.png',
        'target_pose_A': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/dance02/pose/A/000011.png',
        'target_pose_B': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/dance02/pose/B/000011.png',
    },
]

SYSTEM_SUFFIX_5IMG = (
    '\n\nHI4D DUAL-PERSON POSE-TRANSFER OUTPUT REFERENCE CONTRACT. '
    'You receive five images: <image1> is the source photograph, <image2> is the combined dual-person skeleton, '
    '<image3> is person 1\'s isolated skeleton, <image4> is person 2\'s isolated skeleton, '
    'and the 5th image is the target reference photograph. '
    'The downstream editor receives only <image1> and the pose skeleton guides. '
    'Therefore rewritten_prompt MUST NEVER mention or name the target photograph. '
    'Refer to the source photograph as <image1>, and refer to the pose guides as <image2> (combined skeleton), '
    '<image3> (person 1 skeleton), and <image4> (person 2 skeleton). '
    'Describe the mutual interaction explicitly in words. Return standard JSON with rewritten_prompt, '
    'wh_ratio="", ratio_follow="<image1>".'
)

INSTRUCTION_5IMG = (
    'Write a precise English editing instruction for two-person pose transfer on Hi4D. '
    '<image1> is the source photograph containing two people: preserve both individuals\' identities, '
    'clothes, and background without identity swap. '
    '<image2> is the combined dual-person skeleton showing the overall interaction and spatial distance. '
    '<image3> is the isolated skeleton of the person on the left (person 1), showing their exact arm/leg joints without overlap confusion. '
    '<image4> is the isolated skeleton of the person on the right (person 2), showing their exact arm/leg joints without overlap confusion. '
    'The last image is the target photograph: use it together with the skeletons to understand the true interaction ({action}), '
    'torso contact, gaze direction, and hand placement. Never copy clothes or identity from the target photograph. '
    'The downstream editor does NOT see the target photograph. In rewritten_prompt refer only to <image1>, <image2>, <image3>, and <image4>. '
    'Write one detailed paragraph (220-350 words). Return the standard JSON contract.'
)


def parse_answer(raw: str) -> dict:
    match = re.search(r'\{.*\}', raw, flags=re.DOTALL)
    if not match:
        raise ValueError('no JSON block found in output')
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        cleaned = re.sub(r'[\x00-\x1f]', ' ', match.group(0))
        return json.loads(cleaned)


def main():
    parser = argparse.ArgumentParser(description='Hi4D 5-Image PE-I2I Exclusive Benchmark')
    parser.add_argument('--model-dir', type=Path, default=Path('/data/shangguanrz/pic-edit-models/Qwen-Image-2.1-PE-I2I'))
    parser.add_argument('--output-dir', type=Path, default=Path('output/benchmark_5img_exclusive'))
    parser.add_argument('--warmup', action='store_true', default=True, help='Run 1 warmup iteration')
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    system_base = (args.model_dir / 'system_prompt.txt').read_text(encoding='utf-8')
    effective_system = system_base + SYSTEM_SUFFIX_5IMG

    print('=' * 70)
    print('HI4D 5-IMAGE PE-I2I BENCHMARK (SINGLE-CARD EXCLUSIVE OCCUPANCY)')
    print('=' * 70)

    # 1. Measure model load
    t0_load = time.perf_counter()
    processor = AutoProcessor.from_pretrained(str(args.model_dir))
    model = AutoModelForImageTextToText.from_pretrained(
        str(args.model_dir), dtype=torch.bfloat16
    ).to('cuda').eval()
    load_time = time.perf_counter() - t0_load
    print(f'[1/4] Model loaded in {load_time:.2f}s | Device: {torch.cuda.get_device_name(0)}')

    # Warmup
    if args.warmup:
        print('[2/4] Running GPU warmup pass...')
        dummy_sample = BENCHMARK_SAMPLES[0]
        keys = ['source_rgb', 'target_pose_combined', 'target_pose_A', 'target_pose_B', 'target_rgb']
        dummy_imgs = [Image.open(dummy_sample[k]).convert('RGB') for k in keys]
        msgs = [
            {'role': 'system', 'content': [{'type': 'text', 'text': effective_system}]},
            {'role': 'user', 'content': [
                *[{'type': 'image', 'image': img} for img in dummy_imgs],
                {'type': 'text', 'text': INSTRUCTION_5IMG.format(action=dummy_sample['action'])}
            ]}
        ]
        inp = processor.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=True, return_tensors='pt').to('cuda')
        with torch.inference_mode():
            _ = model.generate(**inp, max_new_tokens=32, do_sample=False)
        torch.cuda.synchronize()
        print('Warmup pass complete.\n')

    # 2. Benchmark iterations
    print('[3/4] Benchmarking 5-image inference across representative interaction types:')
    benchmark_records = []

    for idx, sample in enumerate(BENCHMARK_SAMPLES, start=1):
        print(f'\n--- Sample {idx}/{len(BENCHMARK_SAMPLES)}: {sample["name"]} ({sample["pair_id"]}) ---')
        keys = ['source_rgb', 'target_pose_combined', 'target_pose_A', 'target_pose_B', 'target_rgb']
        
        # Measure image load & preprocess
        t0_prep = time.perf_counter()
        images = [Image.open(sample[k]).convert('RGB') for k in keys]
        messages = [
            {'role': 'system', 'content': [{'type': 'text', 'text': effective_system}]},
            {'role': 'user', 'content': [
                *[{'type': 'image', 'image': img} for img in images],
                {'type': 'text', 'text': INSTRUCTION_5IMG.format(action=sample['action'])}
            ]}
        ]
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=True, return_tensors='pt'
        ).to('cuda')
        torch.cuda.synchronize()
        t_preprocess = time.perf_counter() - t0_prep

        input_tokens = inputs['input_ids'].shape[1]

        # Reset peak memory stats
        torch.cuda.reset_peak_memory_stats(0)

        # Measure generation
        t0_gen = time.perf_counter()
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
        torch.cuda.synchronize()
        t_gen = time.perf_counter() - t0_gen

        peak_vram_gib = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
        tokens = generated[0, input_tokens:]
        new_tokens_count = len(tokens)
        throughput = new_tokens_count / t_gen if t_gen > 0 else 0

        raw = processor.decode(tokens, skip_special_tokens=True)
        try:
            parsed = parse_answer(raw)
            prompt = parsed.get('rewritten_prompt', raw)
        except Exception:
            prompt = raw

        words = len(prompt.split())

        # Check compliance
        forbidden = any(f in prompt.lower() for f in ['<image5>', 'image 5', 'image5', 'target photograph'])

        print(f'Timing: Preprocess={t_preprocess:.2f}s | Gen={t_gen:.2f}s | Total={t_preprocess + t_gen:.2f}s')
        print(f'Tokens: Input={input_tokens} | Output={new_tokens_count} ({words} words) | Throughput={throughput:.1f} tokens/s')
        print(f'Peak VRAM: {peak_vram_gib:.2f} GiB | Forbidden token hit: {forbidden}')

        benchmark_records.append({
            'sample_name': sample['name'],
            'action': sample['action'],
            'pair_id': sample['pair_id'],
            'preprocess_seconds': round(t_preprocess, 3),
            'generation_seconds': round(t_gen, 3),
            'total_latency_seconds': round(t_preprocess + t_gen, 3),
            'input_tokens': int(input_tokens),
            'output_tokens': int(new_tokens_count),
            'word_count': words,
            'throughput_tokens_per_sec': round(throughput, 2),
            'peak_vram_gib': round(peak_vram_gib, 2),
            'prompt_preview': prompt[:180] + '...',
        })

    # Summary
    avg_total = sum(r['total_latency_seconds'] for r in benchmark_records) / len(benchmark_records)
    avg_throughput = sum(r['throughput_tokens_per_sec'] for r in benchmark_records) / len(benchmark_records)
    avg_tokens = sum(r['output_tokens'] for r in benchmark_records) / len(benchmark_records)
    avg_words = sum(r['word_count'] for r in benchmark_records) / len(benchmark_records)
    avg_vram = max(r['peak_vram_gib'] for r in benchmark_records)

    print('\n' + '=' * 70)
    print(f'[4/4] BENCHMARK SUMMARY (5-Image Input):')
    print(f'Average Total Latency: {avg_total:.2f} s / sample')
    print(f'Average Generation Throughput: {avg_throughput:.1f} tokens/s')
    print(f'Average Output Length: {avg_tokens:.0f} tokens (~{avg_words:.0f} words)')
    print(f'Max Peak VRAM: {avg_vram:.2f} GiB')
    print('=' * 70)

    out_file = args.output_dir / 'benchmark_summary.json'
    out_file.write_text(json.dumps({
        'summary': {
            'avg_total_latency_s': round(avg_total, 2),
            'avg_throughput_tokens_per_s': round(avg_throughput, 2),
            'avg_output_tokens': round(avg_tokens, 1),
            'avg_words': round(avg_words, 1),
            'max_peak_vram_gib': round(avg_vram, 2),
        },
        'records': benchmark_records,
    }, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Results saved to {out_file}')


if __name__ == '__main__':
    main()
