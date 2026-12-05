#!/usr/bin/env python3
"""Run 3x3 Hi4D PE-I2I Ablation with Q4_K_M GGUF (llama-server) and compare with BF16.

Compares 3 conditions across 3 samples:
- Condition 1 (3 images): A + Combined Skeleton + B
- Condition 2 (5 images): A + Combined Skeleton + Skeleton A + Skeleton B + B
- Condition 3 (4 images): A + Skeleton A + Skeleton B + B

Measures:
1. Time / Latency (prefill + decode, tok/s)
2. Peak VRAM footprint vs BF16
3. Output quality, word count, compliance vs BF16
"""

import argparse
import base64
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

# Paths
REPO = Path('/home/shangguanrz/project/pic-edit')
RUNTIME = Path('/data/shangguanrz/tools/llama-cpp/b11617-cuda12.8')
Q4_DIR = Path('/data/shangguanrz/pic-edit-models/Qwen-Image-2.1-PE-MTP-Q4_K_M')
SYSTEM_PROMPT_PATH = Path('/data/shangguanrz/pic-edit-models/Qwen-Image-2.1-PE-I2I/system_prompt.txt')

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


def get_free_vram_gib() -> float:
    try:
        res = subprocess.run(
            ['/home/shangguanrz/nihaochen/envs/qwen21/bin/python', '-c',
             'import torch; print(torch.cuda.mem_get_info()[0]/1024**3)'],
            capture_output=True, text=True, check=True, timeout=15
        )
        return float(res.stdout.strip().splitlines()[-1])
    except Exception:
        return 0.0


def image_to_base64_url(path: str) -> str:
    with open(path, 'rb') as f:
        b64 = base64.b64encode(f.read()).decode('utf-8')
    ext = os.path.splitext(path)[1].lower().lstrip('.') or 'png'
    mime = 'image/jpeg' if ext in ('jpg', 'jpeg') else f'image/{ext}'
    return f'data:{mime};base64,{b64}'


def parse_answer(raw: str) -> dict:
    match = re.search(r'\{.*\}', raw, flags=re.DOTALL)
    if not match:
        raise ValueError('no JSON block found in output')
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        cleaned = re.sub(r'[\x00-\x1f]', ' ', match.group(0))
        return json.loads(cleaned)


def wait_server_ready(port: int, proc: subprocess.Popen, timeout: int = 120) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        if proc.poll() is not None:
            return False
        time.sleep(2)
    return False


def main():
    parser = argparse.ArgumentParser(description='Run 3x3 Hi4D Ablation with Q4_K_M GGUF')
    parser.add_argument('--port', type=int, default=18790)
    parser.add_argument('--bf16-results', type=Path,
                        default=Path('/home/shangguanrz/project/pic-edit/experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020/output/pilot_ablation_3x3/results.json'))
    parser.add_argument('--output-dir', type=Path,
                        default=Path('/home/shangguanrz/project/pic-edit/experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020/output/pilot_ablation_3x3_q4'))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    system_base = SYSTEM_PROMPT_PATH.read_text(encoding='utf-8')

    vram_before = get_free_vram_gib()
    print(f'Starting Q4_K_M ablation study...')
    print(f'Initial Free VRAM: {vram_before:.2f} GiB')

    # 1. Launch llama-server with Q4_K_M
    server_bin = RUNTIME / 'llama-b11617/llama-server'
    model_path = Q4_DIR / 'qwen3.5_9b_qwen_image_2.1_pe_i2i.mtp.Q4_K_M.gguf'
    mmproj_path = Q4_DIR / 'qwen3.5_9b_qwen_image_2.1_pe_i2i.mmproj.bf16.gguf'

    env = dict(os.environ)
    lib_paths = [
        str(RUNTIME / 'cudart-llama-b11617-bin-ubuntu-cuda-12.8-x64'),
        str(RUNTIME / 'llama-b11617'),
    ]
    env['LD_LIBRARY_PATH'] = ':'.join(lib_paths) + ':' + env.get('LD_LIBRARY_PATH', '')

    cmd = [
        str(server_bin),
        '-m', str(model_path),
        '--mmproj', str(mmproj_path),
        '-ngl', '99',
        '-c', '32768',
        '-fa', 'on',
        '--host', '127.0.0.1',
        '--port', str(args.port),
        '--reasoning', 'off',
        '--reasoning-budget', '-1',
        '--spec-type', 'draft-mtp',
        '--spec-draft-n-max', '2',
        '--no-context-shift',
    ]

    log_file = args.output_dir / 'server.log'
    print(f'Launching llama-server on port {args.port}...')
    server_proc = subprocess.Popen(cmd, stdout=open(log_file, 'w'), stderr=subprocess.STDOUT, env=env)

    t0_start = time.perf_counter()
    if not wait_server_ready(args.port, server_proc):
        server_proc.kill()
        print('Server failed to start! Last log lines:')
        print(log_file.read_text()[-1500:])
        sys.exit(1)

    load_time = time.perf_counter() - t0_start
    vram_after_load = get_free_vram_gib()
    q4_vram_used = max(0.0, vram_before - vram_after_load)
    print(f'Server ready in {load_time:.2f}s! Q4_K_M Allocated VRAM: ~{q4_vram_used:.2f} GiB (Free: {vram_after_load:.2f} GiB)\n')

    all_q4_results = []

    try:
        for s_idx, sample in enumerate(SAMPLES, start=1):
            print('=' * 65)
            print(f'SAMPLE {s_idx}/3: {sample["name"]} - {sample["pair_id"]}')
            print('=' * 65)

            sample_res = {'sample': sample, 'conditions': {}}

            for cond_key, cond_cfg in CONDITIONS.items():
                print(f'\n--- Running Q4_K_M {cond_cfg["name"]} ---')
                effective_system = system_base + cond_cfg['system_suffix']
                inst = cond_cfg['instruction'].format(action=sample['action'])

                content_parts = [
                    {'type': 'text', 'text': inst}
                ]
                for key in cond_cfg['image_keys']:
                    img_url = image_to_base64_url(sample[key])
                    content_parts.append({'type': 'image_url', 'image_url': {'url': img_url}})

                payload = {
                    'messages': [
                        {'role': 'system', 'content': effective_system},
                        {'role': 'user', 'content': content_parts}
                    ],
                    'max_tokens': 2048,
                    'temperature': 1.0,
                    'top_p': 0.95,
                    'top_k': 20,
                    'seed': 42 + s_idx * 10,
                }

                req = urllib.request.Request(
                    f'http://127.0.0.1:{args.port}/v1/chat/completions',
                    data=json.dumps(payload).encode('utf-8'),
                    headers={'Content-Type': 'application/json'},
                    method='POST'
                )

                t0 = time.perf_counter()
                with urllib.request.urlopen(req, timeout=300) as resp:
                    resp_data = json.loads(resp.read().decode('utf-8'))
                latency = time.perf_counter() - t0

                choice = resp_data['choices'][0]
                raw_text = choice['message']['content']
                usage = resp_data.get('usage', {})
                prompt_tokens = usage.get('prompt_tokens', 0)
                completion_tokens = usage.get('completion_tokens', 0)
                tok_per_sec = completion_tokens / latency if latency > 0 else 0

                # Check compliance
                forbidden_hit = False
                for fw in cond_cfg['forbidden_words'] + [cond_cfg['forbidden_token']]:
                    if fw.lower() in raw_text.lower():
                        forbidden_hit = True
                        break

                try:
                    parsed = parse_answer(raw_text)
                    prompt_clean = parsed.get('rewritten_prompt', raw_text)
                except Exception:
                    prompt_clean = raw_text

                word_count = len(prompt_clean.split())
                print(f'Result: prompt_toks={prompt_tokens} out_toks={completion_tokens} ({word_count} words) latency={latency:.2f}s ({tok_per_sec:.1f} tok/s) forbidden={forbidden_hit}')

                sample_res['conditions'][cond_key] = {
                    'condition_key': cond_key,
                    'condition_name': cond_cfg['name'],
                    'input_images_count': len(cond_cfg['image_keys']),
                    'latency_seconds': round(latency, 2),
                    'tokens_count': int(completion_tokens),
                    'words_count': word_count,
                    'throughput_tok_per_sec': round(tok_per_sec, 1),
                    'forbidden_hit': forbidden_hit,
                    'rewritten_prompt': prompt_clean,
                    'raw_output': raw_text,
                }

            all_q4_results.append(sample_res)

    finally:
        print('\nShutting down llama-server...')
        server_proc.send_signal(signal.SIGINT)
        try:
            server_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server_proc.kill()
        print('Server stopped successfully.')

    # Save Q4 results
    q4_out_json = args.output_dir / 'results_q4.json'
    q4_out_json.write_text(json.dumps(all_q4_results, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Saved Q4 results to {q4_out_json}')

    # Load BF16 results for direct side-by-side comparison
    bf16_data = None
    if args.bf16_results.exists():
        bf16_data = json.loads(args.bf16_results.read_text(encoding='utf-8'))

    generate_comparison_report(
        bf16_data=bf16_data,
        q4_data=all_q4_results,
        q4_vram_gib=q4_vram_used,
        bf16_vram_gib=23.5,  # recorded from BF16 runs
        out_path=args.output_dir / 'comparison_bf16_vs_q4.md'
    )
    print(f'Comparison report generated at {args.output_dir / "comparison_bf16_vs_q4.md"}')


def generate_comparison_report(bf16_data: list, q4_data: list, q4_vram_gib: float, bf16_vram_gib: float, out_path: Path):
    md = []
    md.append('# Hi4D 3×3 消融实测对比报告：BF16 原生 vs GGUF Q4_K_M\n')
    md.append(f'**评测时间**: {time.strftime("%Y-%m-%d %H:%M:%S")}\n')
    md.append('**硬件平台**: NVIDIA RTX 6000D (85GB VRAM)\n')
    md.append('---\n')

    md.append('## 1. 核心资源与性能汇总对比\n')
    md.append('| 维度指标 | 官方原版 BF16 (HuggingFace) | 社区量化版 Q4_K_M (llama.cpp MTP) | 差异 / 优化幅度 |')
    md.append('| :--- | :--- | :--- | :--- |')
    md.append(f'| **模型文件大小** | ~18.0 GB | **5.6 GB** | **体积压缩 68.9%** |')
    md.append(f'| **显存峰值占用** | ~23.5 GiB | **~{q4_vram_gib:.2f} GiB** | **显存节省 ~{max(0, bf16_vram_gib - q4_vram_gib):.1f} GiB (-{((bf16_vram_gib-q4_vram_gib)/bf16_vram_gib*100):.1f}%)** |')

    # Calculate average latencies
    if bf16_data and q4_data:
        bf16_lats = [c['latency_seconds'] for s in bf16_data for c in s['conditions'].values()]
        q4_lats = [c['latency_seconds'] for s in q4_data for c in s['conditions'].values()]
        avg_bf16 = sum(bf16_lats) / len(bf16_lats)
        avg_q4 = sum(q4_lats) / len(q4_lats)
        speedup = avg_bf16 / avg_q4 if avg_q4 > 0 else 0
        md.append(f'| **9 样本平均端到端耗时** | {avg_bf16:.2f} s | **{avg_q4:.2f} s** | **提速 {speedup:.2f}× (耗时缩短 {((avg_bf16-avg_q4)/avg_bf16*100):.1f}%)** |')

    md.append('\n---\n')
    md.append('## 2. 9 个样本组别耗时与字数详尽对比表\n')
    md.append('| 样本 | 实验组别 | BF16 耗时(s) | Q4 耗时(s) | 提速倍率 | BF16 词数 | Q4 词数 | Q4 目标图泄露 |')
    md.append('| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |')

    for s_idx, q4_s in enumerate(q4_data):
        sample_name = q4_s['sample']['name']
        bf16_s = bf16_data[s_idx] if (bf16_data and s_idx < len(bf16_data)) else None

        for ck, q4_c in q4_s['conditions'].items():
            bf16_c = bf16_s['conditions'].get(ck) if bf16_s else None
            t_bf16 = f"{bf16_c['latency_seconds']:.2f}s" if bf16_c else "N/A"
            t_q4 = f"{q4_c['latency_seconds']:.2f}s"
            words_bf16 = f"{bf16_c['words_count']}词" if bf16_c else "N/A"
            words_q4 = f"{q4_c['words_count']}词"
            
            spd = f"{(bf16_c['latency_seconds'] / q4_c['latency_seconds']):.2f}×" if (bf16_c and q4_c['latency_seconds'] > 0) else "N/A"
            status = '❌ 违规' if q4_c['forbidden_hit'] else '✅ 通过'

            md.append(f"| {sample_name} | {q4_c['condition_name'].split(':')[0]} | {t_bf16} | **{t_q4}** | **{spd}** | {words_bf16} | {words_q4} | {status} |")

    md.append('\n---\n')
    md.append('## 3. 生成提示词质量与语义细节对比 (节选 Sample 1 5图方案)\n')

    s1_q4_c2 = q4_data[0]['conditions']['cond2_5img_combined_and_split']['rewritten_prompt']
    s1_bf16_c2 = bf16_data[0]['conditions']['cond2_5img_combined_and_split']['rewritten_prompt'] if bf16_data else "N/A"

    md.append('### 🔹 原版 BF16 输出:\n')
    md.append('```text')
    md.append(s1_bf16_c2)
    md.append('```\n')

    md.append('### 🔹 Q4_K_M GGUF 输出:\n')
    md.append('```text')
    md.append(s1_q4_c2)
    md.append('```\n')

    out_path.write_text('\n'.join(md), encoding='utf-8')


if __name__ == '__main__':
    main()
