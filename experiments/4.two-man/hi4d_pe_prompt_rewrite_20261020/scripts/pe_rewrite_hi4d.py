#!/usr/bin/env python3
"""Rewrite the per-pair task prompt for Hi4D with the official PE-I2I model.

One record per pair: the PE sees A (source_rgb with two people), B (target_rgb
showing their mutual interaction), and B's detected combined 2D skeleton
(target_pose_combined), and answers the official three-field JSON contract.
Two downstream prompt forms are compiled from that answer:

  training  -- image references become role words ("the source image",
               "the target joint arrangement described in this instruction").
  inference -- downstream generator sees A + skeleton, so <image3> maps to <image2>.

Usage:
  python pe_rewrite_hi4d.py run --split test --limit 10
  python pe_rewrite_hi4d.py run --split train --shard-index 0 --shard-count 2 --no-thinking
  python pe_rewrite_hi4d.py assemble
  python pe_rewrite_hi4d.py qc --count 10
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import inspect
import json
from pathlib import Path
import random
import re
import sys
import time

import numpy as np
from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

EXP_ROOT = Path(__file__).resolve().parents[1]


def _find_repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / 'src' / 'pose_edit' / 'prompt_contract.py').is_file():
            return parent
    raise RuntimeError('no src/pose_edit above this script; run it inside the repo')


REPO_ROOT = _find_repo_root()
for candidate in (str(REPO_ROOT), str(EXP_ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from src.pose_edit.common import atomic_json, sha256_file
from src.pose_edit.prompt_contract import (IMAGE_REFERENCE, PE_SAMPLING,
    parse_pe_answer, referenced_images)

SCHEMA = 'hi4d_pei2i_prompt_rewrite_v1'
SKELETON_LABEL = 'the combined dual-person skeleton showing both bodies in the target interaction'
ROLES = ('source_A', 'target_dwpose', 'target_B')
ROLE_WORDS = {
    'source_A': 'the source image',
    'target_dwpose': 'the target joint arrangement described in this instruction',
    'target_B': 'the target pose described in this instruction',
}
PAIRS_ROOT = REPO_ROOT / 'datasets/Hi4D_pilot_v1/final_manifests'
PE_MODEL = Path('/data/shangguanrz/pic-edit-models/Qwen-Image-2.1-PE-I2I')

GUIDE_LEADIN = re.compile(
    r'\b(?:the|a|an|this|that)\s+(?:colored\s+|black\s+|reference\s+|estimated\s+|provided\s+|'
    r'given\s+|2D\s+)?(?:skeleton|pose skeleton|skeleton guide|skeletal guide|skeletal map|'
    r'pose guide|joint guide|joint map|joint arrangement|joint configuration|body configuration|'
    r'pose estimate|limb lines|skeleton limb lines)\s*(?:defined|encoded|specified|described|'
    r'shown|visible)?\s*(?:by|in|from|of|as|that shows|showing|which shows)?\s*'
    r'(?:the|a|an|this|that)?\s*(?=<image[_\s]*2>|\bimage[_\s]*2\b)', re.I)
REF2 = re.compile(r'<image[_\s]*2>|\bimage[_\s]*2\b', re.I)
REF3 = re.compile(r'<image[_\s]*3>|\bimage[_\s]*3\b', re.I)
TARGET_PHOTO = re.compile(r'\bthe\s+(?:target|reference)\s+(?:photograph|photo|frame|image|picture)s?\b', re.I)
TRAILING_GUIDE = re.compile(r'(the target joint arrangement described in this instruction)\s+'
    r'(?:skeleton|skeletal guide|guide|map|image|picture|diagram)\b', re.I)

SYSTEM_SUFFIX = (
    '\n\nHI4D DUAL-PERSON POSE-TRANSFER OUTPUT REFERENCE CONTRACT. This takes precedence over '
    'the general multi-image reference rules above for the final rewritten_prompt only. '
    'You receive three images and may refer to all three in your internal reasoning: '
    '<image1> is the source photograph, <image2> is the combined pose skeleton, and <image3> is the target photograph. '
    'The downstream editor will receive only the source photograph and the combined pose skeleton. '
    'Therefore the final rewritten_prompt MUST NOT contain <image3> or the words "image 3" / "image3", '
    'or any reference to the target photograph, even in preservation or negative object clauses. '
    'Translate everything needed from the skeleton (<image2>) and target photograph (<image3>) into explicit body actions, '
    'mutual interaction, torso orientation, arm wrap, head direction and hand placement in words. Refer only '
    'to the source photograph as <image1> and the combined skeleton as <image2>; a prompt compiler '
    'will resolve those two references for each downstream consumer. Identify the two people '
    'clearly by their position in <image1> (the person on the left and the person on the right). '
    'Strictly preserve each person\'s facial identity, skin tone, hair, clothing design and colors, '
    'and the background of <image1>. Prevent identity swap: the person on the left must retain '
    'their original identity and outfit, and the person on the right must retain theirs. '
    'Keep the official three-field JSON contract, wh_ratio="", ratio_follow="<image1>".'
)

INSTRUCTION_TEMPLATE = (
    'Write a precise English editing instruction for two-person pose transfer and interaction on the '
    'Hi4D dataset. <image1> is the source photograph containing exactly two existing people: one on the '
    'image-left and one on the image-right. Retain each person\'s identity, face, hairstyle, clothing design, '
    'colors, material, accessories, footwear, body proportions, and the original indoor room setting, camera '
    'view and lighting. Never swap their clothes or facial identities. '
    '<image2> is ' + SKELETON_LABEL + ', drawn in the target frame at the target positions and scale; '
    'black regions are not a scene, and the line colors carry no appearance. Use it for the visible dual-joint '
    'arrangement. '
    '<image3> is the target photograph: use it together with the skeleton in <image2> to describe the target '
    'mutual interaction ({action_desc}), body actions, relative proximity, torso contact, arm wraps, '
    'head orientations and hand positions of the two people. '
    'Never copy identities, hair, clothes, colors or objects from <image3>. '
    'Organize the instruction around: '
    '1) Source appearance and identity preservation for both individuals without identity swap; '
    '2) The explicit mutual interaction and spatial arrangement between the two people; '
    '3) Specific body, torso, arm, leg and hand positions for the person on the image-left and the person '
    'on the image-right matching the skeleton in <image2>; '
    '4) Preserving the original photographic style, background, camera framing and lighting of <image1>. '
    'The downstream editor receives only <image1> and <image2>, and cannot see <image3>. State the desired actions explicitly in words. '
    'Write one detailed paragraph of roughly 220 to 350 English words. Do not render skeleton lines or their '
    'colors. CRITICAL CONTRACT: In rewritten_prompt refer to the source as <image1> and the skeleton as <image2>. '
    'DO NOT include "<image3>" or the words "image 3" / "image3" anywhere in rewritten_prompt. '
    'Return the official JSON contract with rewritten_prompt, wh_ratio="", ratio_follow="<image1>".'
)


def compile_words(text: str) -> str:
    """Training form: image references become role words (the VLM sees only A)."""
    def replace(match):
        index = int(match.group(1) or match.group(2))
        if index == 3:
            raise ValueError('prompt refers to image 3 (target photograph), which is not '
                'available downstream; describe the action in words instead')
        if index not in (1, 2):
            raise ValueError(f'unknown image reference {index}')
        return ROLE_WORDS['source_A' if index == 1 else 'target_dwpose']

    cleaned = text
    while True:
        shorter = GUIDE_LEADIN.sub('', cleaned)
        if shorter == cleaned:
            break
        cleaned = shorter
    if not REF2.search(cleaned) and REF2.search(text):
        raise ValueError('cleaning removed the skeleton reference itself')
    cleaned = TARGET_PHOTO.sub('the described target pose', cleaned)
    compiled = IMAGE_REFERENCE.sub(replace, cleaned)
    compiled = TRAILING_GUIDE.sub(r'\1', compiled)
    compiled = re.sub(r'\b(\w+)\s+\1\b', r'\1', compiled, flags=re.I)
    compiled = re.sub(r'\s+([,.;:])', r'\1', ' '.join(compiled.split()))
    compiled = re.sub(r'(^|[.!?]\s+)(the|this)\s',
        lambda m: m.group(1) + m.group(2).capitalize() + ' ', compiled)
    if '<image' in compiled.lower():
        raise ValueError(f'unresolved image reference remains: {compiled}')
    return compiled


def compile_inference(text: str) -> str:
    """Inference form: downstream generator sees A as <image1> and skeleton as <image2>."""
    def replace(match):
        index = int(match.group(1) or match.group(2))
        if index == 1:
            return '<image1>'
        if index == 2:
            return '<image2>'
        if index == 3:
            raise ValueError('prompt refers to image 3 (target photograph), which the generator cannot see')
        raise ValueError(f'unknown reference {index}')

    compiled = IMAGE_REFERENCE.sub(replace, text)
    compiled = TARGET_PHOTO.sub('the described target pose', ' '.join(compiled.split()))
    if not compiled or re.search(r'<image(?![12]>)[^>]*>', compiled, re.I):
        raise ValueError('unresolved image reference')
    contract = (
        'Edit the two existing people in <image1> into the described interaction pose. '
        '<image1> supplies all identity, hairstyle, face, outfit, accessories and scene appearance for both people. '
        '<image2> is only a colored skeletal pose guide showing both bodies; use its joint positions, never its line colors as appearance. '
        'Do not swap the identities or clothing of the two people, and do not add any object not present in <image1>. '
    )
    return (contract + compiled + ' Preserve both source persons, their clothing, objects '
        'and setting. Render a natural photograph without skeleton lines, diagrams or '
        'pose-guide colors.')


def read_rows(path: Path, split: str) -> list[dict]:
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


def row_inputs(row: dict) -> list[tuple[str, Path]]:
    return [
        ('source_A', Path(row['source_rgb'])),
        ('target_dwpose', Path(row['target_pose_combined'])),
        ('target_B', Path(row['target_rgb']))
    ]


def select_rows(rows: list[dict], limit: int, seed: int, mode: str) -> list[dict]:
    if mode == 'head':
        return rows[:limit]
    pool = sorted(rows, key=lambda row: row['pair_id'])
    order = list(range(len(pool)))
    random.Random(seed).shuffle(order)
    return [pool[index] for index in sorted(order[:limit])]


def run(args) -> None:
    out_root = Path(args.out)
    records_dir = out_root / 'records' / args.split
    raw_dir = out_root / 'raw' / args.split
    records_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    manifest_file = args.pairs_root / f'pairs_1500_{args.split}.jsonl'
    if not manifest_file.is_file():
        raise SystemExit(f'Manifest not found: {manifest_file}')
        
    rows = read_rows(manifest_file, args.split)
    if args.pair_id:
        wanted = set(args.pair_id)
        rows = [row for row in rows if row['pair_id'] in wanted]
        if len(rows) != len(wanted):
            raise SystemExit(f'pair_id not found in {args.split}: {sorted(wanted - {r["pair_id"] for r in rows})}')
        if args.shard_count > 1:
            rows = rows[args.shard_index::args.shard_count]
    elif args.limit:
        if args.shard_count > 1:
            rows = rows[args.shard_index::args.shard_count]
        rows = select_rows(rows, args.limit, args.seed, args.sample_mode)
    elif args.shard_count > 1:
        rows = rows[args.shard_index::args.shard_count]
        
    pending = []
    for row in rows:
        record_path = records_dir / f'{row["pair_id"]}.json'
        if record_path.is_file() and not args.overwrite:
            existing = json.loads(record_path.read_text(encoding='utf-8'))
            if existing.get('status') == 'complete':
                continue
        pending.append(row)
        
    print(f'PLAN split={args.split} selected={len(rows)} pending={len(pending)}', flush=True)
    if args.dry_run:
        for row in pending[:20]:
            missing = [str(path) for _, path in row_inputs(row) if not path.is_file()]
            print(f'  {row["pair_id"]} ' + (f'MISSING {missing}' if missing else 'ok'), flush=True)
        return

    model_dir = Path(args.pe_model)
    system_prompt = (model_dir / 'system_prompt.txt').read_text(encoding='utf-8')
    effective_system = system_prompt + SYSTEM_SUFFIX
    started_load = time.perf_counter()
    processor = AutoProcessor.from_pretrained(str(model_dir))
    model = AutoModelForImageTextToText.from_pretrained(
        str(model_dir), dtype=torch.bfloat16
    ).to('cuda').eval()
    print(f'PE_LOADED seconds={time.perf_counter() - started_load:.1f}', flush=True)

    contract_identity = {
        'system_prompt_sha256': sha256_file(model_dir / 'system_prompt.txt'),
        'system_suffix_sha256': hashlib.sha256(SYSTEM_SUFFIX.encode()).hexdigest(),
        'effective_system_sha256': hashlib.sha256(effective_system.encode()).hexdigest(),
        'instruction_template_sha256': hashlib.sha256(INSTRUCTION_TEMPLATE.encode()).hexdigest(),
        'compiler_sha256': hashlib.sha256(
            (inspect.getsource(compile_words) + inspect.getsource(compile_inference)
             + json.dumps(ROLE_WORDS, sort_keys=True)).encode()).hexdigest(),
    }
    
    done = failed = 0
    for position, row in enumerate(pending, start=1):
        pair_id = row['pair_id']
        action = row.get('action', 'interaction')
        instruction = INSTRUCTION_TEMPLATE.format(action_desc=f'performing {action}')
        
        sampling = dict(PE_SAMPLING, eos_token_id=[248044, 248046])
        if args.no_thinking:
            sampling['max_new_tokens'] = 2048
            
        record = {
            'schema': SCHEMA,
            'pair_id': pair_id,
            'split': args.split,
            'pair': row.get('pair'),
            'action': action,
            'camera_id': row.get('camera_id'),
            'source_frame_id': row.get('source_frame_id'),
            'target_frame_id': row.get('target_frame_id'),
            'enable_thinking': not args.no_thinking,
            'max_image_side': args.max_image_side,
            'shard': f'{args.shard_index}/{args.shard_count}',
            'input_roles': list(ROLES),
            'sampling': sampling,
            'model_dir': str(model_dir),
            **contract_identity
        }
        
        attempt_started = time.perf_counter()
        try:
            images, inputs_meta = [], []
            for index, (role, path) in enumerate(row_inputs(row), start=1):
                with Image.open(path) as opened:
                    image = opened.convert('RGB')
                if args.max_image_side and max(image.size) > args.max_image_side:
                    scale = args.max_image_side / max(image.size)
                    image = image.resize((max(1, round(image.width * scale)),
                        max(1, round(image.height * scale))), Image.LANCZOS)
                images.append(image)
                inputs_meta.append({
                    'index': index, 'role': role, 'path': str(path),
                    'sha256': sha256_file(path), 'size': list(image.size)
                })
                
            torch.cuda.reset_peak_memory_stats()
            attempts = []
            for attempt in range(2):
                seed = args.pe_seed + attempt * 1000 + (int(hashlib.md5(pair_id.encode()).hexdigest()[:6], 16) % 10000)
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                retry = '' if not attempts else ('\nYour previous answer was rejected: '
                    + attempts[-1]['error'] + '. Write the dual-person interaction in explicit words '
                    'without any reference to image 3 or the target photograph. Refer only to <image1> and <image2>. '
                    'Keep the official JSON format.')
                messages = [
                    {'role': 'system', 'content': [{'type': 'text', 'text': effective_system}]},
                    {'role': 'user', 'content': [
                        *[{'type': 'image', 'image': image} for image in images],
                        {'type': 'text', 'text': instruction + retry}
                    ]}
                ]
                inputs = processor.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True,
                    enable_thinking=not args.no_thinking, return_dict=True,
                    return_tensors='pt'
                ).to('cuda')
                with torch.inference_mode():
                    generated = model.generate(**inputs, **sampling)
                tokens = generated[0, inputs['input_ids'].shape[1]:]
                raw = processor.decode(tokens, skip_special_tokens=True)
                raw_path = raw_dir / f'{pair_id}_attempt{attempt + 1}.txt'
                raw_path.parent.mkdir(parents=True, exist_ok=True)
                raw_path.write_text(raw, encoding='utf-8')
                
                evidence = {
                    'attempt': attempt + 1, 'seed': seed, 'raw_path': str(raw_path),
                    'raw_sha256': sha256_file(raw_path), 'output_tokens': int(len(tokens))
                }
                try:
                    answer = parse_pe_answer(raw)
                    rewritten = answer['rewritten_prompt'].strip()
                    compiled = compile_words(rewritten)
                    inference_form = compile_inference(rewritten)
                except (ValueError, KeyError) as error:
                    evidence.update(status='rejected', error=str(error))
                    attempts.append(evidence)
                    continue
                evidence['status'] = 'accepted'
                attempts.append(evidence)
                break
            else:
                raise RuntimeError('PE failed the JSON/image-role contract twice')
                
            record.update(
                status='complete', inputs=inputs_meta, attempts=attempts,
                seed=seed, attempt=attempt + 1, raw_path=str(raw_path),
                raw_sha256=evidence['raw_sha256'], rewritten_prompt=rewritten,
                compiled_prompt=compiled, compiled_prompt_training=compiled,
                compiled_prompt_inference=inference_form,
                compiled_prompt_sha256=hashlib.sha256(compiled.encode()).hexdigest(),
                compiled_prompt_inference_sha256=hashlib.sha256(inference_form.encode()).hexdigest(),
                tokens=int(len(tokens)), seconds=time.perf_counter() - attempt_started,
                peak_gpu_memory_gib=torch.cuda.max_memory_allocated() / 1024**3
            )
            done += 1
            print(f'[{position}/{len(pending)}] OK {pair_id} tokens={record["tokens"]} '
                f'words={len(compiled.split())} seconds={record["seconds"]:.1f}', flush=True)
        except Exception as error:
            record.update(status='failed', error=str(error),
                seconds=time.perf_counter() - attempt_started)
            failed += 1
            print(f'[{position}/{len(pending)}] FAIL {pair_id} {error}', flush=True)
        finally:
            record_path = records_dir / f'{pair_id}.json'
            atomic_json(record_path, record)
            
    print(f'DONE split={args.split} shard={args.shard_index}/{args.shard_count} '
        f'done={done} failed={failed}', flush=True)


def assemble(args) -> None:
    out_root = Path(args.out)
    records_dir = out_root / 'records'
    prompts_dir = out_root / 'prompts'
    prompts_dir.mkdir(parents=True, exist_ok=True)
    
    total = 0
    for split in ('test', 'val', 'train'):
        split_records = sorted((records_dir / split).glob('*.json')) if (records_dir / split).is_dir() else []
        out_file = prompts_dir / f'hi4d_{split}_prompts_v1.jsonl'
        lines = []
        for r_path in split_records:
            data = json.loads(r_path.read_text(encoding='utf-8'))
            if data.get('status') == 'complete':
                lines.append(json.dumps(data, ensure_ascii=False))
        out_file.write_text('\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')
        print(f'ASSEMBLED {split}: {len(lines)} complete records -> {out_file}', flush=True)
        total += len(lines)
    print(f'TOTAL ASSEMBLED: {total} records', flush=True)


def qc(args) -> None:
    out_root = Path(args.out)
    prompts_dir = out_root / 'prompts'
    test_file = prompts_dir / 'hi4d_test_prompts_v1.jsonl'
    if not test_file.is_file():
        print(f'No assembled file at {test_file}, skipping qc', flush=True)
        return
    rows = [json.loads(line) for line in test_file.read_text(encoding='utf-8').splitlines() if line.strip()]
    sample = rows[:args.count]
    print(f'=== QC SAMPLE ({len(sample)} rows) ===', flush=True)
    for i, r in enumerate(sample, 1):
        print(f'--- [{i}/{len(sample)}] {r["pair_id"]} (action: {r.get("action")}) ---')
        print(r.get('compiled_prompt', '')[:300] + '...')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=EXP_ROOT)
    parser.add_argument('--pairs-root', type=Path, default=PAIRS_ROOT)
    parser.add_argument('--pe-model', type=Path, default=PE_MODEL)
    sub = parser.add_subparsers(dest='subcommand', required=True)

    r = sub.add_parser('run')
    r.add_argument('--split', choices=('test', 'val', 'train'), default='test')
    r.add_argument('--shard-index', type=int, default=0)
    r.add_argument('--shard-count', type=int, default=1)
    r.add_argument('--limit', type=int, default=0)
    r.add_argument('--sample-mode', choices=('head', 'shuffle'), default='head')
    r.add_argument('--seed', type=int, default=42)
    r.add_argument('--pe-seed', type=int, default=42)
    r.add_argument('--pair-id', nargs='+', default=None)
    r.add_argument('--overwrite', action='store_true')
    r.add_argument('--dry-run', action='store_true')
    r.add_argument('--no-thinking', action='store_true', default=True)
    r.add_argument('--max-image-side', type=int, default=0)

    sub.add_parser('assemble')
    q = sub.add_parser('qc')
    q.add_argument('--count', type=int, default=5)

    args = parser.parse_args()
    if args.subcommand == 'run':
        run(args)
    elif args.subcommand == 'assemble':
        assemble(args)
    elif args.subcommand == 'qc':
        qc(args)


if __name__ == '__main__':
    main()
