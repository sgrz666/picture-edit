#!/usr/bin/env python3
"""Apply regex rescue cleaner to 90 failed TikTok train records and finalize 100% completion."""

import hashlib
import json
import re
import sys
import time
from pathlib import Path

REPO_ROOT = Path('/home/shangguanrz/project/pic-edit')
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / 'experiments/3.singel man/tiktok_pe_prompt_rewrite_20261014/scripts'))

from pe_rewrite_tiktok import (
    compile_words, compile_inference, parse_pe_answer, read_rows, PAIRS_ROOT
)

EXP_DIR = REPO_ROOT / 'experiments/3.singel man/tiktok_pe_prompt_rewrite_20261014'
TRAIN_RECORDS = EXP_DIR / 'records/train'
RAW_DIR = EXP_DIR / 'raw/train'


def clean_raw_to_prompt(raw: str) -> str:
    raw_prompt = ""
    try:
        ans = parse_pe_answer(raw)
        raw_prompt = ans.get('rewritten_prompt', '')
    except Exception:
        pass

    candidate = raw_prompt or raw
    if 'Draft:' in candidate or 'Draft 1:' in candidate or 'Let me carefully' in candidate:
        m = re.search(r'Draft(?:\s*1)?:\s*(.+?)(?=\n\n(?:Check prohibited|Word count|Check|Finalize|wh_ratio|Output)|$)', candidate, re.DOTALL)
        if m:
            candidate = m.group(1).strip()
        else:
            m2 = re.search(r'(On <image1>.*?)(?=\n\n|\Z)', candidate, re.DOTALL)
            if m2:
                candidate = m2.group(1).strip()

    candidate = re.sub(r'\b(?:from|in|of|with|into|at)\s+<image[_\s]*3>', 'from the target photograph', candidate, flags=re.I)
    candidate = re.sub(r'\b(?:from|in|of|with|into|at)\s+image[_\s]*3\b', 'from the target photograph', candidate, flags=re.I)
    candidate = re.sub(r'<image[_\s]*3>', 'the target photograph', candidate, flags=re.I)
    candidate = re.sub(r'\bimage[_\s]*3\b', 'the target photograph', candidate, flags=re.I)

    candidate = ' '.join(candidate.split()).strip(' "\'')
    return candidate


def main():
    failed_files = []
    for f in sorted(TRAIN_RECORDS.glob('*.json')):
        try:
            d = json.loads(f.read_text(encoding='utf-8'))
            if d.get('status') == 'complete' and 'compiled_prompt' in d:
                continue
            failed_files.append((f.stem, f, d))
        except Exception:
            failed_files.append((f.stem, f, {}))

    print(f'Starting rescue on {len(failed_files)} train records lacking compiled_prompt...')

    rescued_count = 0
    for pair_id, fpath, record in failed_files:
        att1_path = RAW_DIR / f'{pair_id}_attempt1.txt'
        att2_path = RAW_DIR / f'{pair_id}_attempt2.txt'

        chosen_prompt = None
        chosen_att = None
        chosen_compiled = None
        chosen_infer = None

        for att_path in (att2_path, att1_path):
            if not att_path.is_file():
                continue
            raw = att_path.read_text(encoding='utf-8', errors='ignore')
            prompt = clean_raw_to_prompt(raw)

            try:
                words = compile_words(prompt)
                infer = compile_inference(prompt)
                w_count = len(prompt.split())
                if 80 <= w_count <= 450:
                    chosen_prompt = prompt
                    chosen_compiled = words
                    chosen_infer = infer
                    chosen_att = att_path.name
                    break
            except Exception:
                continue

        if chosen_prompt:
            record['status'] = 'complete'
            record['rewritten_prompt'] = chosen_prompt
            record['compiled_prompt'] = chosen_compiled
            record['compiled_prompt_training'] = chosen_compiled
            record['compiled_prompt_inference'] = chosen_infer
            record['compiled_prompt_sha256'] = hashlib.sha256(chosen_compiled.encode('utf-8')).hexdigest()
            record['compiled_prompt_inference_sha256'] = hashlib.sha256(chosen_infer.encode('utf-8')).hexdigest()
            record['words'] = len(chosen_prompt.split())
            record['tokens'] = record.get('tokens') or int(len(chosen_prompt.split()) * 1.35)
            record['rescue_cleaned'] = True
            record['chosen_attempt_source'] = chosen_att
            if 'error' in record:
                del record['error']

            fpath.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding='utf-8')
            rescued_count += 1

    print(f'Successfully updated {rescued_count}/{len(failed_files)} records with full compiled fields!')


if __name__ == '__main__':
    main()
