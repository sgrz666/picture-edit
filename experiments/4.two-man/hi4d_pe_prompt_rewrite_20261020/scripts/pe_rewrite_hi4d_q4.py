#!/usr/bin/env python3
"""Hi4D Multi-Worker Q4_K_M Prompt Rewrite Pipeline with Strict Quality Screening.

Rewrites Hi4D dual-person interaction pairs using the Q4_K_M GGUF model + llama-server MTP.
Strictly enforces the 5-Image PE input -> 4-Image Downstream Qwen contract:
  PE Input (5 images):
    <image1>: source photograph A (two people, clothes, hairstyles, background)
    <image2>: target B combined dual-person skeleton (spatial distance, joint layout)
    <image3>: target B person 1 isolated skeleton (left person joint detail)
    <image4>: target B person 2 isolated skeleton (right person joint detail)
    <image5>: target reference photograph B (used solely to understand true interaction)

  Downstream Qwen Condition Input (4 images):
    <image1>: source photograph A
    <image2>: target B combined dual-person skeleton
    <image3>: target B person 1 isolated skeleton
    <image4>: target B person 2 isolated skeleton

  CRITICAL CONTRACT:
    The target photograph (<image5>) is the training GT / supervision target.
    Downstream Qwen receives ONLY <image1>, <image2>, <image3>, <image4>.
    Therefore, the prompt passed to downstream Qwen MUST NEVER contain '<image5>'
    or refer to the target photograph.

Usage:
  python pe_rewrite_hi4d_q4.py run --split test --shard-index 0 --shard-count 5 --port 18791
  python pe_rewrite_hi4d_q4.py assemble
  python pe_rewrite_hi4d_q4.py qc --count 24
"""

import argparse
import base64
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import sys
import time
import urllib.request

# Setup paths
EXP_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = Path('/home/shangguanrz/project/pic-edit')
PAIRS_ROOT = REPO_DIR / 'datasets/Hi4D_pilot_v1/final_manifests'
RUNTIME = Path('/data/shangguanrz/tools/llama-cpp/b11617-cuda12.8')
Q4_DIR = Path('/data/shangguanrz/pic-edit-models/Qwen-Image-2.1-PE-MTP-Q4_K_M')
SYSTEM_PROMPT_PATH = Path('/data/shangguanrz/pic-edit-models/Qwen-Image-2.1-PE-I2I/system_prompt.txt')

SCHEMA = 'hi4d_pei2i_q4_prompt_rewrite_v1'

SYSTEM_SUFFIX_5IMG = (
    '\n\nHI4D DUAL-PERSON POSE-TRANSFER OUTPUT REFERENCE CONTRACT. '
    'You receive five images: '
    '<image1> is the source photograph containing two individuals. '
    '<image2> is the combined dual-person skeleton showing the overall interaction and spatial distance. '
    '<image3> is person 1\'s isolated skeleton (the person on the left). '
    '<image4> is person 2\'s isolated skeleton (the person on the right). '
    'and the 5th image is the target reference photograph. '
    'The downstream editor receives ONLY four images: <image1>, <image2>, <image3>, and <image4>. '
    'The downstream editor NEVER sees the target photograph. '
    'Therefore rewritten_prompt MUST NEVER mention or name the target photograph, and MUST NEVER contain '
    'the string "<image5>", "image 5", or "image5", even in negative preservation clauses. '
    'Refer to the source photograph as <image1>, and refer to the pose guides as <image2> (combined skeleton), '
    '<image3> (person 1 skeleton), and <image4> (person 2 skeleton). '
    'Describe the mutual interaction explicitly in words. Return standard JSON with rewritten_prompt, '
    'wh_ratio="", ratio_follow="<image1>".'
)

INSTRUCTION_TEMPLATE_5IMG = (
    'Write a precise English editing instruction for two-person pose transfer on Hi4D. '
    '<image1> is the source photograph containing two people: preserve both individuals\' identities, '
    'facial features, hairstyles, clothes, footwear, and the studio background from <image1> without identity swap. '
    '<image2> is the combined dual-person skeleton showing the overall interaction and spatial distance. '
    '<image3> is the isolated skeleton of the person on the left (person 1), showing their exact arm/leg joints without overlap confusion. '
    '<image4> is the isolated skeleton of the person on the right (person 2), showing their exact arm/leg joints without overlap confusion. '
    'The 5th image is the target photograph: use it together with the skeletons to understand the true interaction ({action}), '
    'torso contact, gaze direction, and hand placement. Never copy clothes or identity from the target photograph. '
    'CRITICAL CONTRACT FOR DOWNSTREAM QWEN: '
    'The downstream editor receives ONLY <image1>, <image2>, <image3>, and <image4>. '
    'The downstream editor CANNOT see the target photograph. In rewritten_prompt refer ONLY to <image1>, <image2>, <image3>, and <image4>. '
    'DO NOT mention "<image5>", "image 5", or "target photograph" in rewritten_prompt. '
    'Write one detailed paragraph (220-350 words). Return the standard JSON contract.'
)

DOWNSTREAM_CONTRACT_PREFIX = (
    'Edit the two existing people in <image1> into the described interaction pose. '
    '<image1> supplies all identity, hairstyle, face, outfit, accessories and scene appearance for both people. '
    '<image2> is the combined dual-person pose skeleton. '
    '<image3> is person 1\'s isolated pose skeleton. '
    '<image4> is person 2\'s isolated pose skeleton. '
    'Do not swap the identities or clothing of the two people, and do not add any object not present in <image1>. '
)

DOWNSTREAM_CONTRACT_SUFFIX = (
    ' Preserve both source persons, their clothing, objects and setting. '
    'Render a natural photograph without skeleton lines, diagrams or pose-guide colors.'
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


def clean_and_verify_prompt(raw_text: str) -> tuple[str, str, str]:
    """Clean and compile prompt for downstream Qwen and training.
    
    Returns:
        (clean_rewritten_prompt, compiled_prompt_training, compiled_prompt_inference)
    Raises:
        ValueError if the prompt fails contract or cannot be sanitized.
    """
    candidate = raw_text.strip()
    try:
        ans = parse_answer(candidate)
        candidate = ans.get('rewritten_prompt', '') or candidate
    except Exception:
        pass

    # Extract draft if model accidentally included reasoning
    if 'Draft:' in candidate or 'Draft 1:' in candidate or 'Let me carefully' in candidate:
        m = re.search(r'Draft(?:\s*1)?:\s*(.+?)(?=\n\n(?:Check prohibited|Word count|Check|Finalize|wh_ratio|Output)|$)', candidate, re.DOTALL)
        if m:
            candidate = m.group(1).strip()
        else:
            m2 = re.search(r'(On <image1>.*?)(?=\n\n|\Z)', candidate, re.DOTALL)
            if m2:
                candidate = m2.group(1).strip()

    # Sanitize any accidental references to <image5> or target photograph
    candidate = re.sub(r'\b(?:from|in|of|with|into|at)\s+(?:the\s+)?(?:target\s+photograph\s+)?<image[_\s]*5>', 'from the target interaction', candidate, flags=re.I)
    candidate = re.sub(r'\b(?:from|in|of|with|into|at)\s+image[_\s]*5\b', 'from the target interaction', candidate, flags=re.I)
    candidate = re.sub(r'\bdo not copy (?:any )?(?:clothing|clothes|identity|elements|appearance)\s+(?:from|of)\s+<image[_\s]*5>[^.]*\.', '', candidate, flags=re.I)
    candidate = re.sub(r'\bdo not copy (?:any )?(?:clothing|clothes|identity|elements|appearance)\s+(?:from|of)\s+the target photograph[^.]*\.', '', candidate, flags=re.I)
    candidate = re.sub(r'<image[_\s]*5>', 'the target interaction', candidate, flags=re.I)
    candidate = re.sub(r'\bimage[_\s]*5\b', 'the target interaction', candidate, flags=re.I)
    candidate = re.sub(r'\bthe target photograph\b', 'the target interaction', candidate, flags=re.I)
    candidate = re.sub(r'\bthe target photo\b', 'the target interaction', candidate, flags=re.I)
    candidate = re.sub(r'\bThe rewritten prompt must reference only[^.]*\.', '', candidate, flags=re.I)
    candidate = re.sub(r'\bIn rewritten_prompt[^.]*\.', '', candidate, flags=re.I)
    candidate = re.sub(r'\bReturn the (?:standard )?JSON[^.]*\.', '', candidate, flags=re.I)

    clean_prompt = ' '.join(candidate.split()).strip(' "\'')

    # Contract Verification
    words = clean_prompt.split()
    word_count = len(words)
    if word_count < 180:
        raise ValueError(f'Prompt too brief ({word_count} words < 180)')
    if word_count > 450:
        raise ValueError(f'Prompt too long ({word_count} words > 450)')

    # Image reference validation
    if '<image1>' not in clean_prompt:
        raise ValueError('Missing <image1> reference to source photograph')
    if '<image2>' not in clean_prompt:
        raise ValueError('Missing <image2> reference to combined skeleton')
    if '<image3>' not in clean_prompt:
        raise ValueError('Missing <image3> reference to person 1 skeleton')
    if '<image4>' not in clean_prompt:
        raise ValueError('Missing <image4> reference to person 2 skeleton')
    if re.search(r'<image(?![1-4]>)[^>]*>', clean_prompt, re.I):
        raise ValueError(f'Forbidden image index detected: {clean_prompt}')

    # Role words conversion for training form
    training_prompt = clean_prompt
    training_prompt = re.sub(r'<image[_\s]*1>', 'the source image', training_prompt, flags=re.I)
    training_prompt = re.sub(r'<image[_\s]*2>', 'the combined dual-person skeleton', training_prompt, flags=re.I)
    training_prompt = re.sub(r'<image[_\s]*3>', "person 1's isolated skeleton", training_prompt, flags=re.I)
    training_prompt = re.sub(r'<image[_\s]*4>', "person 2's isolated skeleton", training_prompt, flags=re.I)
    training_prompt = ' '.join(training_prompt.split())

    # Inference form for Downstream Qwen
    inference_prompt = f"{DOWNSTREAM_CONTRACT_PREFIX}{clean_prompt}{DOWNSTREAM_CONTRACT_SUFFIX}"

    return clean_prompt, training_prompt, inference_prompt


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


def start_server_if_needed(port: int, log_dir: Path) -> subprocess.Popen | None:
    # Check if already listening
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2) as resp:
            if resp.status == 200:
                print(f'[Port {port}] Server already running and ready.')
                return None
    except Exception:
        pass

    server_bin = RUNTIME / 'llama-b11617/llama-server'
    model_path = Q4_DIR / 'qwen3.5_9b_qwen_image_2.1_pe_i2i.mtp.Q4_K_M.gguf'
    mmproj_path = Q4_DIR / 'qwen3.5_9b_qwen_image_2.1_pe_i2i.mmproj.bf16.gguf'

    env = dict(os.environ)
    lib_paths = [
        str(RUNTIME / 'cudart-llama-b11617-bin-ubuntu-cuda-12.8-x64'),
        str(RUNTIME / 'llama-b11617'),
    ]
    env['LD_LIBRARY_PATH'] = ':'.join(lib_paths) + ':' + env.get('LD_LIBRARY_PATH', '')

    log_file = log_dir / f'server_port_{port}.log'
    cmd = [
        str(server_bin),
        '-m', str(model_path),
        '--mmproj', str(mmproj_path),
        '-ngl', '99',
        '-c', '16384',
        '-fa', 'on',
        '--host', '127.0.0.1',
        '--port', str(port),
        '--reasoning', 'off',
        '--reasoning-budget', '-1',
        '--spec-type', 'draft-mtp',
        '--spec-draft-n-max', '2',
        '--no-context-shift',
    ]

    print(f'[Port {port}] Launching dedicated llama-server...')
    proc = subprocess.Popen(cmd, stdout=open(log_file, 'w'), stderr=subprocess.STDOUT, env=env)
    if not wait_server_ready(port, proc):
        proc.kill()
        raise RuntimeError(f'Server on port {port} failed to start! Check {log_file}')
    print(f'[Port {port}] Dedicated llama-server is ready!')
    return proc


def read_manifest_rows(path: Path, split: str) -> list[dict]:
    rows = []
    lines = path.read_text(encoding='utf-8').splitlines()
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        pair = row.get('pair', 'pair00')
        action = row.get('action', 'action00')
        cam = row.get('camera_id', 0)
        s_frame = row.get('source_frame_id', 0)
        t_frame = row.get('target_frame_id', 0)
        row['pair_id'] = f"{split}_{pair}_{action}_cam{cam}_{s_frame:06d}_{t_frame:06d}"
        rows.append(row)
    return rows


def run_worker(args):
    exp_dir = Path(args.exp_dir)
    records_dir = exp_dir / 'records' / args.split
    raw_dir = exp_dir / 'raw' / args.split
    logs_dir = exp_dir / 'logs'
    records_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = PAIRS_ROOT / f'pairs_1500_{args.split}.jsonl'
    if not manifest_path.is_file():
        raise FileNotFoundError(f'Manifest not found: {manifest_path}')

    rows = read_manifest_rows(manifest_path, args.split)
    system_base = SYSTEM_PROMPT_PATH.read_text(encoding='utf-8')
    effective_system = system_base + SYSTEM_SUFFIX_5IMG

    # Select shard slice
    shard_rows = [row for idx, row in enumerate(rows) if idx % args.shard_count == args.shard_index]
    pending = []
    for r in shard_rows:
        rec_f = records_dir / f"{r['pair_id']}.json"
        if rec_f.is_file() and not args.overwrite:
            try:
                d = json.loads(rec_f.read_text(encoding='utf-8'))
                if d.get('status') == 'complete' and 'compiled_prompt_inference' in d:
                    continue
            except Exception:
                pass
        pending.append(r)

    print(f"[Shard {args.shard_index}/{args.shard_count}] Port {args.port} | Total: {len(shard_rows)} | Pending: {len(pending)}")
    if not pending:
        print(f"[Shard {args.shard_index}] All records already complete! Exiting.")
        return

    # Start dedicated llama-server
    server_proc = start_server_if_needed(args.port, logs_dir)

    try:
        for idx, row in enumerate(pending, start=1):
            pair_id = row['pair_id']
            record_path = records_dir / f"{pair_id}.json"
            action = row.get('action', 'interaction')
            instruction = INSTRUCTION_TEMPLATE_5IMG.format(action=action)

            # 5-Image input for PE-I2I
            image_keys = ['source_rgb', 'target_pose_combined', 'target_pose_A', 'target_pose_B', 'target_rgb']
            content_parts = [{'type': 'text', 'text': instruction}]
            for k in image_keys:
                b64 = image_to_base64_url(row[k])
                content_parts.append({'type': 'image_url', 'image_url': {'url': b64}})

            t0 = time.perf_counter()
            success = False
            attempts_meta = []
            final_record = {
                'schema': SCHEMA,
                'pair_id': pair_id,
                'split': args.split,
                'sequence_id': row.get('sequence_id', ''),
                'pair': row.get('pair', ''),
                'action': action,
                'camera_id': row.get('camera_id', 0),
                'source_frame_id': row.get('source_frame_id', 0),
                'target_frame_id': row.get('target_frame_id', 0),
                'input_roles': ['source_A', 'target_dwpose_combined', 'target_dwpose_A', 'target_dwpose_B', 'target_B'],
                'model_name': 'Qwen-Image-2.1-PE-MTP-Q4_K_M',
                'shard': f"{args.shard_index}/{args.shard_count}",
                'status': 'failed',
            }

            # 2 Attempts retry loop
            for attempt in (1, 2):
                temperature = 1.0 if attempt == 1 else 0.85
                seed = 42 + args.shard_index * 1000 + idx * 10 + attempt

                payload = {
                    'messages': [
                        {'role': 'system', 'content': effective_system},
                        {'role': 'user', 'content': content_parts}
                    ],
                    'max_tokens': 2048,
                    'temperature': temperature,
                    'top_p': 0.95,
                    'top_k': 20,
                    'seed': seed,
                }

                req = urllib.request.Request(
                    f'http://127.0.0.1:{args.port}/v1/chat/completions',
                    data=json.dumps(payload).encode('utf-8'),
                    headers={'Content-Type': 'application/json'},
                    method='POST'
                )

                try:
                    with urllib.request.urlopen(req, timeout=120) as resp:
                        res_json = json.loads(resp.read().decode('utf-8'))
                    raw_text = res_json['choices'][0]['message']['content'].strip()
                    comp_tokens = res_json.get('usage', {}).get('completion_tokens', 0)

                    # Save raw attempt
                    raw_path = raw_dir / f"{pair_id}_attempt{attempt}.txt"
                    raw_path.write_text(raw_text, encoding='utf-8')

                    clean_prompt, train_prompt, infer_prompt = clean_and_verify_prompt(raw_text)

                    latency = time.perf_counter() - t0
                    tok_s = comp_tokens / latency if latency > 0 else 0
                    word_count = len(clean_prompt.split())

                    final_record.update({
                        'status': 'complete',
                        'attempt': attempt,
                        'seconds': round(latency, 2),
                        'tokens': comp_tokens,
                        'words': word_count,
                        'tokens_per_sec': round(tok_s, 1),
                        'rewritten_prompt': clean_prompt,
                        'compiled_prompt_training': train_prompt,
                        'compiled_prompt_inference': infer_prompt,
                        'compiled_prompt_sha256': hashlib.sha256(train_prompt.encode('utf-8')).hexdigest(),
                        'compiled_prompt_inference_sha256': hashlib.sha256(infer_prompt.encode('utf-8')).hexdigest(),
                        'raw_path': str(raw_path),
                    })
                    record_path.write_text(json.dumps(final_record, indent=2, ensure_ascii=False), encoding='utf-8')
                    print(f"[{args.shard_index}] [{idx}/{len(pending)}] OK {pair_id} | {latency:.2f}s | {word_count} words | {tok_s:.1f} tok/s")
                    success = True
                    break
                except Exception as e:
                    attempts_meta.append({'attempt': attempt, 'error': str(e)})
                    time.sleep(1)

            if not success:
                final_record['attempts'] = attempts_meta
                final_record['error'] = attempts_meta[-1]['error'] if attempts_meta else 'Unknown'
                record_path.write_text(json.dumps(final_record, indent=2, ensure_ascii=False), encoding='utf-8')
                print(f"[{args.shard_index}] [{idx}/{len(pending)}] FAIL {pair_id} | {final_record['error']}")

    finally:
        if server_proc:
            print(f"[Port {args.port}] Terminating llama-server...")
            server_proc.send_signal(signal.SIGINT)
            try:
                server_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server_proc.kill()


def assemble_prompts(args):
    exp_dir = Path(args.exp_dir)
    prompts_dir = exp_dir / 'prompts'
    prompts_dir.mkdir(parents=True, exist_ok=True)

    summary = {'schema': SCHEMA, 'splits': {}}

    for split in ('test', 'val', 'train'):
        records_dir = exp_dir / 'records' / split
        if not records_dir.is_dir():
            continue

        manifest_file = PAIRS_ROOT / f'pairs_1500_{split}.jsonl'
        want_total = len(manifest_file.read_text(encoding='utf-8').splitlines()) if manifest_file.is_file() else 0

        complete_rows = []
        failed_ids = []
        for f in sorted(records_dir.glob('*.json')):
            try:
                d = json.loads(f.read_text(encoding='utf-8'))
                if d.get('status') == 'complete' and 'compiled_prompt_inference' in d:
                    complete_rows.append(d)
                else:
                    failed_ids.append(f.stem)
            except Exception:
                failed_ids.append(f.stem)

        out_jsonl = prompts_dir / f'hi4d_{split}_prompts_v1.jsonl'
        with open(out_jsonl, 'w', encoding='utf-8') as f_out:
            for r in complete_rows:
                entry = {
                    'pair_id': r['pair_id'],
                    'split': split,
                    'pair': r.get('pair', ''),
                    'action': r.get('action', ''),
                    'camera_id': r.get('camera_id', 0),
                    'source_frame_id': r.get('source_frame_id', 0),
                    'target_frame_id': r.get('target_frame_id', 0),
                    'words': r.get('words', len(r['rewritten_prompt'].split())),
                    'rewritten_prompt': r['rewritten_prompt'],
                    'compiled_prompt_training': r['compiled_prompt_training'],
                    'compiled_prompt_inference': r['compiled_prompt_inference'],
                    'compiled_prompt_inference_sha256': r['compiled_prompt_inference_sha256'],
                }
                f_out.write(json.dumps(entry, ensure_ascii=False) + '\n')

        word_counts = [r['words'] for r in complete_rows] if complete_rows else [0]
        summary['splits'][split] = {
            'available_pairs': want_total,
            'complete': len(complete_rows),
            'failed': len(failed_ids),
            'manifest': str(out_jsonl),
            'manifest_sha256': hashlib.sha256(out_jsonl.read_bytes()).hexdigest() if out_jsonl.is_file() else '',
            'words_min': min(word_counts),
            'words_median': int(sorted(word_counts)[len(word_counts)//2]),
            'words_max': max(word_counts),
            'failed_pair_ids': failed_ids,
        }

    sum_path = prompts_dir / 'hi4d_prompt_bank_summary.json'
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def qc_report(args):
    exp_dir = Path(args.exp_dir)
    qc_dir = exp_dir / 'qc'
    qc_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for split in ('test', 'val', 'train'):
        r_dir = exp_dir / 'records' / split
        if r_dir.is_dir():
            for f in r_dir.glob('*.json'):
                try:
                    d = json.loads(f.read_text(encoding='utf-8'))
                    if d.get('status') == 'complete':
                        records.append(d)
                except Exception:
                    pass

    if not records:
        print('No completed records to QC!')
        return

    random.Random(42).shuffle(records)
    samples = records[:args.count]

    md = []
    md.append(f'# Hi4D Q4_K_M 提示词质检报告 (抽样 {len(samples)} 对)\n')
    md.append(f'**生成时间**: {time.strftime("%Y-%m-%d %H:%M:%S")}\n')
    md.append('**检验标准**: 严格符合 4 图下游契约，无 <image5> 遗留，双人身份与衣服解耦，空间与动作细致。\n')
    md.append('---\n')

    for idx, s in enumerate(samples, start=1):
        md.append(f'### 样本 #{idx}: `{s["pair_id"]}` (Action: `{s.get("action", "")}`)')
        md.append(f'- **耗时**: {s.get("seconds", 0)}s | **词数**: {s.get("words", 0)} words | **速度**: {s.get("tokens_per_sec", 0)} tok/s')
        md.append(f'- **纯净重写词 (`rewritten_prompt`)**:\n> {s["rewritten_prompt"]}\n')
        md.append(f'- **下游 Qwen 完整输入 (`compiled_prompt_inference`)**:\n```text\n{s["compiled_prompt_inference"]}\n```\n')
        md.append('---\n')

    qc_md = qc_dir / f'hi4d_qc_report_{len(samples)}_samples.md'
    qc_md.write_text('\n'.join(md), encoding='utf-8')
    print(f'QC report generated at: {qc_md}')


def main():
    parser = argparse.ArgumentParser(description='Hi4D PE-I2I Q4_K_M Prompt Rewrite Engine')
    parser.add_argument('--exp-dir', type=Path, default=EXP_DIR)
    sub = parser.add_subparsers(dest='command', required=True)

    # run command
    p_run = sub.add_parser('run')
    p_run.add_argument('--split', choices=['test', 'val', 'train'], default='test')
    p_run.add_argument('--shard-index', type=int, default=0)
    p_run.add_argument('--shard-count', type=int, default=5)
    p_run.add_argument('--port', type=int, default=18791)
    p_run.add_argument('--overwrite', action='store_true')

    # assemble command
    sub.add_parser('assemble')

    # qc command
    p_qc = sub.add_parser('qc')
    p_qc.add_argument('--count', type=int, default=24)

    args = parser.parse_args()
    if args.command == 'run':
        run_worker(args)
    elif args.command == 'assemble':
        assemble_prompts(args)
    elif args.command == 'qc':
        qc_report(args)


if __name__ == '__main__':
    main()
