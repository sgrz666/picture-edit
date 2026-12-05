#!/usr/bin/env python3
"""Hi4D Dual-Person Full-Dataset Prompt Rewrite Pipeline with Q4_K_M GGUF & Plan A (Slot-Filling).

Key Design:
  1. 5-Image PE Input (<image1> source RGB, <image2> target combined 3D DWPose,
     <image3> target person 1 3D DWPose, <image4> target person 2 3D DWPose, <image5> target GT RGB).
  2. Q4 extracts ONLY dynamic dual-person interaction semantics, contact topology & limb kinematics (45-80 words).
  3. Python Plan A template assembles final high-density downstream prompt:
     - STRICT 4-Image Downstream Contract: Downstream Qwen sees ONLY <image1>, <image2>, <image3>, <image4>.
     - ZERO GT leakage: target photo <image5> is completely eliminated.
     - ZERO repetitive boilerplate.
  4. Multi-worker sharding (3 parallel workers across dedicated ports 18791..18793).
  5. Subcommand 'assemble' compiles records into official prompts/ prompt bank.

Usage:
  python pe_rewrite_hi4d_q4_plan_a.py run --split test --shard-index 0 --shard-count 3 --port 18791
  python pe_rewrite_hi4d_q4_plan_a.py assemble --split test
  python pe_rewrite_hi4d_q4_plan_a.py qc --split test --count 5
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
import subprocess
import sys
import time
import urllib.request

# Repo & Path setup
REPO_DIR = Path('/home/shangguanrz/project/pic-edit')
EXP_DIR = Path(__file__).resolve().parents[1]
PAIRS_ROOT = REPO_DIR / 'datasets/Hi4D_pilot_v1/final_manifests'
RUNTIME = Path('/data/shangguanrz/tools/llama-cpp/b11617-cuda12.8')
Q4_DIR = Path('/data/shangguanrz/pic-edit-models/Qwen-Image-2.1-PE-MTP-Q4_K_M')
SYSTEM_PROMPT_PATH = Path('/data/shangguanrz/pic-edit-models/Qwen-Image-2.1-PE-I2I/system_prompt.txt')

SCHEMA = 'hi4d_pei2i_q4_plan_a_v1'

# Modular Plan A Templates for Downstream Qwen (Dual-Person)
TEMPLATE_INFERENCE = (
    "Edit the two existing people in <image1> to match the interaction pose guided by the skeletons. "
    "<image2> defines the combined dual-person spatial layout, while <image3> guides person 1 on the left and <image4> guides person 2 on the right. "
    "Re-pose both individuals into the target interaction: {pose_semantics} "
    "Preserve both individuals' facial identities, hairstyles, clothing, and the studio background from <image1> without identity swap, "
    "letting fabric folds, shadows, and contact occlusions adapt naturally to the new pose. "
    "Do not add new objects, do not copy appearance from the pose guides, and do not render any skeleton lines or guide colors."
)

TEMPLATE_TRAINING = (
    "Edit the two existing people in the source photograph to match the interaction pose described in this instruction. "
    "The combined dual-person skeleton defines their mutual spatial layout, while person 1's isolated skeleton guides the person on the left and person 2's isolated skeleton guides the person on the right. "
    "Re-pose both individuals into the target interaction: {pose_semantics} "
    "Preserve both individuals' facial identities, hairstyles, clothing, and the studio background from the source photograph without identity swap, "
    "letting fabric folds, shadows, and contact occlusions adapt naturally to the new pose. "
    "Do not add new objects, do not copy appearance from the pose guides, and do not render any skeleton lines or guide colors."
)

SYSTEM_SUFFIX_PLAN_A_DUAL = (
    '\n\nHI4D DUAL-PERSON POSE-TRANSFER SLOT-FILLING CONTRACT. '
    'You receive five images: '
    '<image1> is the source photograph with two people. '
    '<image2> is the combined dual-person skeleton showing interaction layout. '
    '<image3> is person 1\'s isolated skeleton (the person on the left). '
    '<image4> is person 2\'s isolated skeleton (the person on the right). '
    'and the 5th image is the target reference photograph. '
    'Your goal is to extract ONLY the mutual interaction topology and each person\'s action kinematics. '
    'CRITICAL LANGUAGE REQUIREMENT: Write the entire description strictly in ENGLISH. '
    'In rewritten_prompt, describe in 45-80 English words ONLY the physical interaction: '
    '- The mutual interaction type (e.g. mutual embrace, back hug, dancing hold, martial arts sparring) and interpersonal distance/contact '
    '- Person 1\'s posture, facing direction, and arm action (referencing <image3>) '
    '- Person 2\'s posture, facing direction, and arm action (referencing <image4>) '
    '- Head tilt, gaze direction, and leg stances '
    'CRITICAL RULES: '
    '1. NEVER mention <image5> or "target photograph" or "target image". Refer only to <image1>, <image2>, <image3>, <image4>. '
    '2. DO NOT describe clothing colors, sock stripes, shoes, identity, background rigs, or negative preservation clauses. '
    '3. Focus 100% on interaction geometry, contact topology, and limb kinematics. '
    'Return standard JSON: {"rewritten_prompt": "...", "wh_ratio": "", "ratio_follow": "<image1>"}.'
)

INSTRUCTION_PLAN_A_DUAL = (
    'Write strictly in English. Analyze the dual-person interaction transfer from source <image1> to the target interaction represented in skeletons (<image2>, <image3>, <image4>) and target photo (<image5>). '
    'In 45-80 English words, describe ONLY the mutual interaction type, contact topology, person 1\'s arm/body posture, and person 2\'s arm/body posture. '
    'Do not mention <image5>, and do not mention clothes or background.'
)


def image_to_base64_url(path: str) -> str:
    with open(path, 'rb') as f:
        b64 = base64.b64encode(f.read()).decode('utf-8')
    ext = os.path.splitext(path)[1].lower().lstrip('.') or 'png'
    mime = 'image/jpeg' if ext in ('jpg', 'jpeg') else f'image/{ext}'
    return f'data:{mime};base64,{b64}'


def parse_answer(raw: str) -> dict:
    match = re.search(r'\{.*\}', raw, flags=re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            cleaned = re.sub(r'[\x00-\x1f]', ' ', match.group(0))
            try:
                return json.loads(cleaned)
            except Exception:
                pass
    m = re.search(r'"rewritten_prompt"\s*:\s*"(.*?)(?:"\s*,\s*"wh_ratio"|"$)', raw, flags=re.DOTALL)
    if m:
        text = m.group(1).replace('\\"', '"').replace('\\n', ' ')
        return {'rewritten_prompt': text}
    raise ValueError('no JSON or rewritten_prompt found in output')


def clean_pose_semantics(raw_text: str) -> str:
    """Clean the pose semantics extracted by Q4 into a pure kinematic description."""
    candidate = raw_text.strip()
    try:
        ans = parse_answer(candidate)
        candidate = ans.get('rewritten_prompt', '') or candidate
    except Exception:
        pass

    # Strip any leaked image5 references
    candidate = re.sub(r'\b(?:from|in|of|with|into|at)\s+(?:the\s+)?(?:target\s+photograph\s+)?<image[_\s]*5>', 'from the target interaction', candidate, flags=re.I)
    candidate = re.sub(r'<image[_\s]*5>', 'the target interaction', candidate, flags=re.I)
    candidate = re.sub(r'\bimage[_\s]*5\b', 'the target interaction', candidate, flags=re.I)
    candidate = re.sub(r'\bthe target photograph\b', 'the target interaction', candidate, flags=re.I)
    candidate = re.sub(r'\bthe target photo\b', 'the target interaction', candidate, flags=re.I)

    # Split off any boilerplate preservation or negative clauses at the end
    split_pattern = r'\b(?:Preserve\b|Retain\b|Do not\b|Keep\s+(?:the\s+)?(?:person[\'s]*|both|individuals|identity|clothing|appearance|background|facial|original))'
    candidate = re.split(split_pattern, candidate, maxsplit=1, flags=re.I)[0].strip()

    # Strip introductory lead-in phrases
    candidate = re.sub(r'^(?:Perform\s+(?:a\s+)?pose\s+transfer\s+on\s+<image1>[^.:]*[.:]\s*)', '', candidate, flags=re.I)
    candidate = re.sub(r'^(?:Transfer\s+the\s+dual-person\s+interaction\s+from\s+<image1>\s+onto\s+[^.]*\.\s*)', '', candidate, flags=re.I)
    candidate = re.sub(r'^(?:On <image1>[^.:]*:\s*)', '', candidate, flags=re.I)
    candidate = re.sub(r'^(?:re-pose|reconfigure|transition|change|edit)\s+the\s+two\s+people\s+(?:in\s+<image1>\s+)?to\s+match\s+[^.:]*[.:]\s*', '', candidate, flags=re.I)

    # Strip intro lead-in before a colon if present
    intro_match = re.search(r'^(?:.*?)(?:match|re-pose|transform|reconfigure|transition|change|edit|configuration)[^:]*:\s*', candidate, flags=re.I)
    if intro_match and intro_match.end() < 120:
        candidate = candidate[intro_match.end():].strip()

    candidate = candidate.strip(' ".,;:\n')
    if candidate:
        candidate = candidate[0].upper() + candidate[1:]
    if candidate and not candidate.endswith('.'):
        candidate += '.'
    return ' '.join(candidate.split())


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
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2) as resp:
            if resp.status == 200:
                print(f'[Port {port}] Server already running and healthy.')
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
        '-c', '8192',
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


def run_shard(args):
    exp_dir = Path(args.exp_dir) if args.exp_dir else EXP_DIR
    records_dir = exp_dir / 'records' / args.split
    logs_dir = exp_dir / 'logs'
    records_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = PAIRS_ROOT / f'pairs_1500_dwpose_{args.split}.jsonl'
    if not manifest_path.is_file():
        raise FileNotFoundError(f'Manifest not found: {manifest_path}')

    rows = read_manifest_rows(manifest_path, args.split)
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

    print(f"[Shard {args.shard_index}/{args.shard_count}] Port {args.port} | Split {args.split} | Total: {len(shard_rows)} | Pending: {len(pending)}")
    if not pending:
        print(f"[Shard {args.shard_index}] All records already complete!")
        return

    # Start dedicated llama-server on assigned port
    server_proc = start_server_if_needed(args.port, logs_dir)

    system_base = SYSTEM_PROMPT_PATH.read_text(encoding='utf-8')
    effective_system = system_base + SYSTEM_SUFFIX_PLAN_A_DUAL

    image_keys = ['source_rgb', 'target_pose_combined', 'target_pose_A', 'target_pose_B', 'target_rgb']

    for idx, row in enumerate(pending, start=1):
        pair_id = row['pair_id']
        record_path = records_dir / f"{pair_id}.json"

        content_parts = [{'type': 'text', 'text': INSTRUCTION_PLAN_A_DUAL}]
        for k in image_keys:
            b64 = image_to_base64_url(row[k])
            content_parts.append({'type': 'image_url', 'image_url': {'url': b64}})

        t0 = time.perf_counter()
        success = False
        for attempt in (1, 2):
            payload = {
                'messages': [
                    {'role': 'system', 'content': effective_system},
                    {'role': 'user', 'content': content_parts}
                ],
                'max_tokens': 512,
                'temperature': 0.7 if attempt == 1 else 0.5,
                'top_p': 0.9,
                'top_k': 20,
                'seed': 42 + args.shard_index * 1000 + idx * 10 + attempt,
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
                prompt_tokens = res_json.get('usage', {}).get('prompt_tokens', 0)
                latency = time.perf_counter() - t0
                tok_s = comp_tokens / latency if latency > 0 else 0

                pose_semantics = clean_pose_semantics(raw_text)
                if not pose_semantics or len(pose_semantics.split()) < 10:
                    raise ValueError(f"Extracted pose semantics too brief: {pose_semantics}")

                compiled_inference = TEMPLATE_INFERENCE.format(pose_semantics=pose_semantics)
                compiled_training = TEMPLATE_TRAINING.format(pose_semantics=pose_semantics)

                record_data = {
                    'schema': SCHEMA,
                    'pair_id': pair_id,
                    'split': args.split,
                    'sequence_id': row.get('sequence_id', ''),
                    'pair': row.get('pair', ''),
                    'action': row.get('action', ''),
                    'camera_id': row.get('camera_id', 0),
                    'source_frame_id': row.get('source_frame_id', 0),
                    'target_frame_id': row.get('target_frame_id', 0),
                    'shard': f"{args.shard_index}/{args.shard_count}",
                    'status': 'complete',
                    'attempt': attempt,
                    'seconds': round(latency, 2),
                    'tokens': comp_tokens,
                    'tokens_per_sec': round(tok_s, 1),
                    'extracted_pose_semantics': pose_semantics,
                    'pose_words': len(pose_semantics.split()),
                    'rewritten_prompt': pose_semantics,
                    'compiled_prompt': compiled_training,
                    'compiled_prompt_training': compiled_training,
                    'compiled_prompt_inference': compiled_inference,
                    'compiled_prompt_sha256': hashlib.sha256(compiled_training.encode('utf-8')).hexdigest(),
                    'compiled_prompt_inference_sha256': hashlib.sha256(compiled_inference.encode('utf-8')).hexdigest(),
                }

                # Atomic write
                tmp_path = record_path.with_suffix('.tmp')
                tmp_path.write_text(json.dumps(record_data, indent=2, ensure_ascii=False), encoding='utf-8')
                tmp_path.replace(record_path)

                print(f"[{args.shard_index}] [{idx}/{len(pending)}] OK {pair_id} | {latency:.2f}s | {len(compiled_inference.split())} words | {tok_s:.1f} tok/s")
                success = True
                break
            except Exception as e:
                print(f"[{args.shard_index}] [{idx}/{len(pending)}] ATTEMPT {attempt} FAIL {pair_id}: {e}")
                time.sleep(1)

        if not success:
            fail_data = {
                'schema': SCHEMA,
                'pair_id': pair_id,
                'split': args.split,
                'status': 'failed',
                'error': str(e),
            }
            record_path.write_text(json.dumps(fail_data, indent=2), encoding='utf-8')


def assemble(args):
    exp_dir = Path(args.exp_dir) if args.exp_dir else EXP_DIR
    prompts_dir = exp_dir / 'prompts'
    records_root = exp_dir / 'records'
    prompts_dir.mkdir(parents=True, exist_ok=True)

    splits = [args.split] if args.split else ['test', 'val', 'train']
    summary = {'schema': SCHEMA, 'splits': {}}

    for sp in splits:
        sp_records = records_root / sp
        if not sp_records.is_dir():
            print(f"Skipping {sp}: no records directory found.")
            continue

        record_files = sorted(sp_records.glob('*.json'))
        complete_rows = []
        failed_count = 0

        for rf in record_files:
            try:
                d = json.loads(rf.read_text(encoding='utf-8'))
                if d.get('status') == 'complete':
                    complete_rows.append(d)
                else:
                    failed_count += 1
            except Exception:
                failed_count += 1

        mf_path = PAIRS_ROOT / f'pairs_1500_dwpose_{sp}.jsonl'
        total_expected = sum(1 for line in open(mf_path) if line.strip()) if mf_path.is_file() else len(record_files)

        # Write prompts/hi4d_{split}_prompts_v2.jsonl and prompts/{split}.jsonl
        out_v2 = prompts_dir / f'hi4d_{sp}_prompts_v2.jsonl'
        out_std = prompts_dir / f'{sp}.jsonl'
        out_v1 = prompts_dir / f'hi4d_{sp}_prompts_v1.jsonl'

        text_lines = [json.dumps(row, ensure_ascii=False) for row in complete_rows]
        content = '\n'.join(text_lines) + '\n'
        out_v2.write_text(content, encoding='utf-8')
        out_std.write_text(content, encoding='utf-8')
        out_v1.write_text(content, encoding='utf-8')

        lengths = [len(r['compiled_prompt_inference'].split()) for r in complete_rows]
        summary['splits'][sp] = {
            'expected_pairs': total_expected,
            'completed_records': len(complete_rows),
            'failed_records': failed_count,
            'manifest_path': str(out_v2),
            'manifest_sha256': hashlib.sha256(out_v2.read_bytes()).hexdigest(),
            'words_min': min(lengths) if lengths else 0,
            'words_max': max(lengths) if lengths else 0,
            'words_avg': round(sum(lengths)/len(lengths), 1) if lengths else 0,
        }
        print(f"\n[Assemble {sp}] Complete: {len(complete_rows)}/{total_expected} (Failed: {failed_count}) -> {out_v2}")

    summary_path = prompts_dir / 'hi4d_prompt_bank_summary.json'
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f"Summary written to {summary_path}")


def qc(args):
    exp_dir = Path(args.exp_dir) if args.exp_dir else EXP_DIR
    prompts_file = exp_dir / 'prompts' / f'{args.split}.jsonl'
    if not prompts_file.is_file():
        prompts_file = exp_dir / 'prompts' / f'hi4d_{args.split}_prompts_v2.jsonl'
    if not prompts_file.is_file():
        raise FileNotFoundError(f"File not found: {prompts_file}")

    rows = [json.loads(line) for line in open(prompts_file, encoding='utf-8') if line.strip()]
    print(f"\nQC for Hi4D split {args.split} (Total: {len(rows)} prompts):")
    sample_rows = random.sample(rows, min(args.count, len(rows)))
    for idx, r in enumerate(sample_rows, 1):
        print(f"\n--- Sample {idx}: {r['pair_id']} (Action {r.get('action')}, Cam{r.get('camera_id')}) ---")
        print(f"Extracted Semantics ({r.get('pose_words')} words):")
        print(f"  {r.get('extracted_pose_semantics')}")
        print(f"Compiled Inference Prompt ({len(r['compiled_prompt_inference'].split())} words):")
        print(f"  {r['compiled_prompt_inference']}")


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest='subcommand', required=True)

    # run subcommand
    run_parser = subparsers.add_parser('run')
    run_parser.add_argument('--split', type=str, required=True, choices=['test', 'val', 'train'])
    run_parser.add_argument('--shard-index', type=int, default=0)
    run_parser.add_argument('--shard-count', type=int, default=3)
    run_parser.add_argument('--port', type=int, default=18791)
    run_parser.add_argument('--overwrite', action='store_true')
    run_parser.add_argument('--exp-dir', type=str, default='')

    # assemble subcommand
    assemble_parser = subparsers.add_parser('assemble')
    assemble_parser.add_argument('--split', type=str, default='')
    assemble_parser.add_argument('--exp-dir', type=str, default='')

    # qc subcommand
    qc_parser = subparsers.add_parser('qc')
    qc_parser.add_argument('--split', type=str, default='test')
    qc_parser.add_argument('--count', type=int, default=5)
    qc_parser.add_argument('--exp-dir', type=str, default='')

    args = parser.parse_args()
    if args.subcommand == 'run':
        run_shard(args)
    elif args.subcommand == 'assemble':
        assemble(args)
    elif args.subcommand == 'qc':
        qc(args)


if __name__ == '__main__':
    main()
