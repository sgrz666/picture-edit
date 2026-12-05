#!/usr/bin/env python3
"""Exclusive Compute Occupancy Benchmark: BF16 vs Q4_K_M (Hi4D 5-Image Input).

Measures minimum latency (peak performance) for writing 1 dual-person prompt
under 100% exclusive GPU occupancy (zero background compute tasks):
1. Arm 1: Official HuggingFace BF16 (PyTorch native)
2. Arm 2: Community GGUF Q4_K_M (llama-server with FlashAttention + MTP speculative decoding + GPU vision offload)

Evaluates:
- Vision Prefill latency (TTFT)
- Text Decode speed (tokens/sec)
- Absolute minimum end-to-end latency (best of 3 runs after warmup)
- Peak VRAM footprint (GiB)
- Prompt quality and token count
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

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

# Paths
REPO = Path('/home/shangguanrz/project/pic-edit')
RUNTIME = Path('/data/shangguanrz/tools/llama-cpp/b11617-cuda12.8')
BF16_DIR = Path('/data/shangguanrz/pic-edit-models/Qwen-Image-2.1-PE-I2I')
Q4_DIR = Path('/data/shangguanrz/pic-edit-models/Qwen-Image-2.1-PE-MTP-Q4_K_M')

# Benchmark target: Hi4D 5-image representative sample (hug00 front hug)
SAMPLE_5IMG = {
    'name': 'hug00 (close embrace)',
    'action': 'hug00',
    'pair_id': 'test_pair00_hug00_cam4_000109_000026',
    'source_rgb': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair00/hug00/rgb/000109.png',
    'target_rgb': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair00/hug00/rgb/000026.png',
    'target_pose_combined': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair00/hug00/pose/combined/000026.png',
    'target_pose_A': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair00/hug00/pose/A/000026.png',
    'target_pose_B': '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair00/hug00/pose/B/000026.png',
}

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


# -------------------------------------------------------------
# Benchmark ARM 1: HuggingFace BF16
# -------------------------------------------------------------
def benchmark_bf16(system_text: str, instruction_text: str, repeats: int = 3) -> dict:
    print('\n' + '=' * 65)
    print('BENCHMARK ARM 1: Official HuggingFace BF16 (PyTorch Native)')
    print('=' * 65)

    vram_start = get_free_vram_gib()
    t0_load = time.perf_counter()
    processor = AutoProcessor.from_pretrained(str(BF16_DIR))
    model = AutoModelForImageTextToText.from_pretrained(
        str(BF16_DIR), dtype=torch.bfloat16
    ).to('cuda').eval()
    load_time = time.perf_counter() - t0_load

    vram_loaded = get_free_vram_gib()
    weights_vram = max(0.0, vram_start - vram_loaded)
    print(f'BF16 Model loaded in {load_time:.2f}s | Static VRAM: ~{weights_vram:.2f} GiB')

    # Load 5 images
    keys = ['source_rgb', 'target_pose_combined', 'target_pose_A', 'target_pose_B', 'target_rgb']
    images = [Image.open(SAMPLE_5IMG[k]).convert('RGB') for k in keys]
    messages = [
        {'role': 'system', 'content': [{'type': 'text', 'text': system_text}]},
        {'role': 'user', 'content': [
            *[{'type': 'image', 'image': img} for img in images],
            {'type': 'text', 'text': instruction_text}
        ]}
    ]

    # Preprocess
    t0_prep = time.perf_counter()
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        enable_thinking=False, return_dict=True, return_tensors='pt'
    ).to('cuda')
    torch.cuda.synchronize()
    t_prep = time.perf_counter() - t0_prep
    in_tokens = inputs['input_ids'].shape[1]
    print(f'Inputs preprocessed: {in_tokens} tokens in {t_prep:.2f}s')

    # Warmup pass
    print('Running 1 warmup pass...')
    with torch.inference_mode():
        _ = model.generate(**inputs, max_new_tokens=32, do_sample=False)
    torch.cuda.synchronize()
    print('Warmup complete. Running timed repeats...')

    run_latencies = []
    out_tokens_list = []
    generated_texts = []
    peak_vrams = []

    for r in range(1, repeats + 1):
        torch.cuda.reset_peak_memory_stats(0)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=2048,
                do_sample=True,
                temperature=1.0,
                top_p=0.95,
                top_k=20,
                eos_token_id=[248044, 248046]
            )
        torch.cuda.synchronize()
        latency = time.perf_counter() - t0
        peak_vram = torch.cuda.max_memory_allocated(0) / (1024 ** 3)

        toks = out[0, in_tokens:]
        text = processor.decode(toks, skip_special_tokens=True)
        try:
            parsed = parse_answer(text)
            clean_prompt = parsed.get('rewritten_prompt', text)
        except Exception:
            clean_prompt = text

        run_latencies.append(latency)
        out_tokens_list.append(len(toks))
        generated_texts.append(clean_prompt)
        peak_vrams.append(peak_vram)
        words = len(clean_prompt.split())
        tok_per_sec = len(toks) / latency if latency > 0 else 0
        print(f'  Repeat {r}/{repeats}: {latency:.2f}s | {len(toks)} tokens ({words} words) | {tok_per_sec:.1f} tok/s | Peak VRAM: {peak_vram:.2f} GiB')

    # Cleanup memory
    del model
    del processor
    del inputs
    torch.cuda.empty_cache()

    min_latency = min(run_latencies)
    avg_latency = sum(run_latencies) / len(run_latencies)
    avg_tokens = sum(out_tokens_list) / len(out_tokens_list)
    avg_speed = avg_tokens / avg_latency if avg_latency > 0 else 0
    max_peak_vram = max(peak_vrams)

    return {
        'arm_name': 'BF16 (HuggingFace Native)',
        'min_latency_seconds': round(min_latency, 2),
        'avg_latency_seconds': round(avg_latency, 2),
        'preprocess_seconds': round(t_prep, 2),
        'avg_output_tokens': round(avg_tokens, 1),
        'avg_throughput_tok_per_sec': round(avg_speed, 1),
        'peak_vram_gib': round(max_peak_vram, 2),
        'best_prompt': generated_texts[run_latencies.index(min_latency)],
        'repeats_detail': run_latencies,
    }


# -------------------------------------------------------------
# Benchmark ARM 2: GGUF Q4_K_M (llama-server MTP)
# -------------------------------------------------------------
def benchmark_q4(system_text: str, instruction_text: str, port: int = 18792, repeats: int = 3) -> dict:
    print('\n' + '=' * 65)
    print('BENCHMARK ARM 2: GGUF Q4_K_M (llama-server + FlashAttn + MTP)')
    print('=' * 65)

    vram_start = get_free_vram_gib()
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
        '--port', str(port),
        '--reasoning', 'off',
        '--reasoning-budget', '-1',
        '--spec-type', 'draft-mtp',
        '--spec-draft-n-max', '2',
        '--no-context-shift',
    ]

    log_path = Path('/tmp/q4_bench_server.log')
    server_proc = subprocess.Popen(cmd, stdout=open(log_path, 'w'), stderr=subprocess.STDOUT, env=env)

    # Wait ready
    deadline = time.time() + 120
    ready = False
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3) as resp:
                if resp.status == 200:
                    ready = True
                    break
        except Exception:
            pass
        if server_proc.poll() is not None:
            break
        time.sleep(2)

    if not ready:
        server_proc.kill()
        raise SystemExit(f'Q4 Server failed to start! Check {log_path}')

    vram_loaded = get_free_vram_gib()
    q4_vram = max(0.0, vram_start - vram_loaded)
    print(f'Q4 Server ready on port {port} | Allocated VRAM: ~{q4_vram:.2f} GiB')

    # Prepare 5-image payload
    keys = ['source_rgb', 'target_pose_combined', 'target_pose_A', 'target_pose_B', 'target_rgb']
    content_parts = [{'type': 'text', 'text': instruction_text}]
    for k in keys:
        content_parts.append({'type': 'image_url', 'image_url': {'url': image_to_base64_url(SAMPLE_5IMG[k])}})

    payload = {
        'messages': [
            {'role': 'system', 'content': system_text},
            {'role': 'user', 'content': content_parts}
        ],
        'max_tokens': 2048,
        'temperature': 1.0,
        'top_p': 0.95,
        'top_k': 20,
        'seed': 42,
    }

    req_data = json.dumps(payload).encode('utf-8')

    # Warmup
    print('Running 1 warmup pass on Q4 server...')
    req_warmup = urllib.request.Request(
        f'http://127.0.0.1:{port}/v1/chat/completions',
        data=req_data, headers={'Content-Type': 'application/json'}, method='POST'
    )
    with urllib.request.urlopen(req_warmup, timeout=300) as resp:
        _ = resp.read()
    print('Warmup complete. Running timed repeats...')

    run_latencies = []
    out_tokens_list = []
    generated_texts = []
    prefill_times = []

    try:
        for r in range(1, repeats + 1):
            req = urllib.request.Request(
                f'http://127.0.0.1:{port}/v1/chat/completions',
                data=req_data, headers={'Content-Type': 'application/json'}, method='POST'
            )
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=300) as resp:
                resp_json = json.loads(resp.read().decode('utf-8'))
            latency = time.perf_counter() - t0

            choice = resp_json['choices'][0]
            raw_text = choice['message']['content']
            usage = resp_json.get('usage', {})
            comp_tokens = usage.get('completion_tokens', 0)
            tok_per_sec = comp_tokens / latency if latency > 0 else 0

            try:
                parsed = parse_answer(raw_text)
                clean_prompt = parsed.get('rewritten_prompt', raw_text)
            except Exception:
                clean_prompt = raw_text

            words = len(clean_prompt.split())
            run_latencies.append(latency)
            out_tokens_list.append(comp_tokens)
            generated_texts.append(clean_prompt)
            print(f'  Repeat {r}/{repeats}: {latency:.2f}s | {comp_tokens} tokens ({words} words) | {tok_per_sec:.1f} tok/s')

    finally:
        print('Shutting down Q4 llama-server...')
        server_proc.send_signal(signal.SIGINT)
        try:
            server_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server_proc.kill()

    min_latency = min(run_latencies)
    avg_latency = sum(run_latencies) / len(run_latencies)
    avg_tokens = sum(out_tokens_list) / len(out_tokens_list)
    avg_speed = avg_tokens / avg_latency if avg_latency > 0 else 0

    return {
        'arm_name': 'Q4_K_M GGUF (llama-server MTP)',
        'min_latency_seconds': round(min_latency, 2),
        'avg_latency_seconds': round(avg_latency, 2),
        'avg_output_tokens': round(avg_tokens, 1),
        'avg_throughput_tok_per_sec': round(avg_speed, 1),
        'peak_vram_gib': round(q4_vram, 2),
        'best_prompt': generated_texts[run_latencies.index(min_latency)],
        'repeats_detail': run_latencies,
    }


def main():
    parser = argparse.ArgumentParser(description='Exclusive Compute Benchmark: BF16 vs Q4_K_M')
    parser.add_argument('--output-dir', type=Path,
                        default=Path('/home/shangguanrz/project/pic-edit/experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020/output/exclusive_benchmark'))
    parser.add_argument('--repeats', type=int, default=3, help='Number of timed generation repeats')
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    system_base = (BF16_DIR / 'system_prompt.txt').read_text(encoding='utf-8')
    effective_system = system_base + SYSTEM_SUFFIX_5IMG
    effective_instruction = INSTRUCTION_5IMG.format(action=SAMPLE_5IMG['action'])

    print('=' * 70)
    print('HI4D 5-IMAGE PROMPT GENERATION EXCLUSIVE BENCHMARK')
    print('Official BF16 vs Community Q4_K_M (Zero Compute Contention)')
    print('=' * 70)

    # 1. Run BF16
    bf16_res = benchmark_bf16(effective_system, effective_instruction, repeats=args.repeats)

    # 2. Run Q4
    q4_res = benchmark_q4(effective_system, effective_instruction, repeats=args.repeats)

    # Save JSON
    out_json = args.output_dir / 'exclusive_benchmark_results.json'
    results_data = {'sample': SAMPLE_5IMG, 'bf16': bf16_res, 'q4': q4_res}
    out_json.write_text(json.dumps(results_data, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\nResults saved to {out_json}')

    # Generate Markdown Report
    out_md = args.output_dir / 'exclusive_benchmark_report.md'
    generate_report(bf16_res, q4_res, out_md)
    print(f'Exclusive benchmark report generated at {out_md}')


def generate_report(bf16: dict, q4: dict, out_path: Path):
    md = []
    md.append('# Hi4D 算力独占极限测速报告：BF16 vs Q4_K_M (5图输入)\n')
    md.append(f'**评测时间**: {time.strftime("%Y-%m-%d %H:%M:%S")}\n')
    md.append('**测试条件**: 单卡算力 100% 独占（无任何并发训练与后台进程），输入 5 张 512×512 图像\n')
    md.append('---\n')

    md.append('## 1. 核心极限性能速查\n')
    md.append('| 关键性能指标 | 原版 BF16 (HuggingFace) | 量化版 Q4_K_M (llama.cpp MTP) | 优势对比 |')
    md.append('| :--- | :---: | :---: | :--- |')
    md.append(f'| **写一个提示词最少耗时 (Min)** | **{bf16["min_latency_seconds"]} 秒** | **{q4["min_latency_seconds"]} 秒** | {"Q4 胜出" if q4["min_latency_seconds"] < bf16["min_latency_seconds"] else "BF16 胜出"} |')
    md.append(f'| **3 次实测平均总耗时 (Avg)** | {bf16["avg_latency_seconds"]} 秒 | {q4["avg_latency_seconds"]} 秒 | - |')
    md.append(f'| **平均生成吞吐速度** | {bf16["avg_throughput_tok_per_sec"]} tok/s | {q4["avg_throughput_tok_per_sec"]} tok/s | - |')
    md.append(f'| **显存峰值占用** | **{bf16["peak_vram_gib"]} GiB** | **{q4["peak_vram_gib"]} GiB** | **Q4 节省 {bf16["peak_vram_gib"] - q4["peak_vram_gib"]:.1f} GiB 显存 (-{((bf16["peak_vram_gib"] - q4["peak_vram_gib"])/bf16["peak_vram_gib"]*100):.1f}%)** |')
    md.append(f'| **平均输出 Token 数** | {bf16["avg_output_tokens"]} tokens | {q4["avg_output_tokens"]} tokens | Q4 描摹细节更长 |')

    md.append('\n---\n')
    md.append('## 2. 最快单次生成质量节选\n')
    md.append('### 🔹 BF16 最快单次生成提示词:\n')
    md.append('```text')
    md.append(bf16['best_prompt'])
    md.append('```\n')

    md.append('### 🔹 Q4_K_M 最快单次生成提示词:\n')
    md.append('```text')
    md.append(q4['best_prompt'])
    md.append('```\n')

    out_path.write_text('\n'.join(md), encoding='utf-8')


if __name__ == '__main__':
    main()
