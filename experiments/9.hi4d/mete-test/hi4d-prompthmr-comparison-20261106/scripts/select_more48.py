"""为 PromptHMR Hi4D 对照扩样：从 127 帧冻结池分层选 48 帧，只写新 config，不改任何已有产物。

选样规则（2026-11-07，b 版）：
- 池 = selected.json 中 status=ok 且恰有 2 个互异 MultiHMR 自动候选、且 id 在 fit_records.json 中的帧；
- 额外要求两个候选框满足 run 契约 validate_boxes：有限、x2>x1、y2>y1、完全落在图像边界内（首版
  选样漏了这条，smoke-more48-v1 在 request 冻结期失败，故加此过滤）；
- 只取 split ∈ {train, val}（本管线全程不用 GT，但任何未来"选臂"决策都不应消费 test 帧）；
- 排除 four-images-v1 已跑的 4 帧；
- 按场景 4 类各取 12 帧，类内按 id（图像 SHA 前缀）升序取前 12，确定性可复算；
- 输出 data/config_more48b_v1.json（已存在则拒绝写入）。
"""
from __future__ import annotations
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'data'
REFINE = Path('/home/shangguanrz/project/pic-edit/experiments/9.hi4d/mete-test/dual_mesh_refine_20261103_v1/data')
PREDICTIONS = Path('/data/shangguanrz/models/two-man/benchmark_results/M2_MultiHMR_672/predictions.pkl')
ALREADY = ['809de42848f7edd5', 'be3143ff3423db7c', '3da3afa1d3751ba5', '09fb91c00c68d3cc']
PER_CATEGORY = 12
CATEGORIES = ['separated', 'light', 'hug', 'severe']


def boxes_valid(boxes, size):
    """与 run_prompthmr 契约 contracts.validate_boxes 同一判据，只读不改。"""
    width, height = size
    boxes = np.asarray(boxes, dtype=np.float64)
    if boxes.shape != (2, 4) or not np.isfinite(boxes).all():
        return False
    if (boxes[:, 2:] <= boxes[:, :2]).any():
        return False
    return not (boxes < 0).any() and not (boxes > [width, height, width, height]).any()


def main() -> int:
    fit = {r['id']: r for r in json.loads((REFINE / 'fit_records.json').read_text())['records']}
    sel = {r['id']: r for r in json.loads((REFINE / 'selected.json').read_text())['records']}
    with PREDICTIONS.open('rb') as stream:
        predictions = pickle.load(stream)
    pool = []
    for sid, row in sel.items():
        if row['status'] != 'ok' or len(set(row['candidate_indices'])) != 2 or sid not in fit:
            continue
        if fit[sid]['split'] not in ('train', 'val') or sid in ALREADY:
            continue
        boxes = [predictions[sid]['predictions'][i]['bbox_orig'] for i in row['candidate_indices']]
        if boxes_valid(boxes, fit[sid]['size']):
            pool.append(sid)
    sample_ids, per_cat = [], {}
    for cat in CATEGORIES:
        ids = sorted(i for i in pool if fit[i]['category'] == cat)[:PER_CATEGORY]
        per_cat[cat] = ids
        sample_ids.extend(ids)
    short = [cat for cat in CATEGORIES if len(per_cat[cat]) < PER_CATEGORY]
    if short:
        print(f'pool short for: {short}', file=sys.stderr)
    out = DATA / 'config_more48b_v1.json'
    if out.exists():
        print(f'refusing to overwrite existing {out}', file=sys.stderr)
        return 1
    base = json.loads((DATA / 'config.json').read_text())
    base['sample_ids'] = sample_ids
    base['sample_selection'] = (
        '48 frames = 12 per category [separated,light,hug,severe]; pool = selected.json '
        'status=ok with 2 distinct MultiHMR auto candidates passing contracts.validate_boxes '
        '(finite, x2>x1, y2>y1, fully inside image bounds); splits train+val only; excluded '
        'the 4 frames already run in four-images-v1; within category sorted by frame id '
        'ascending, take first 12. See scripts/select_more48.py (rev b; rev a failed at '
        'request freeze because the box-bounds contract was not applied).'
    )
    out.write_text(json.dumps(base, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    from collections import Counter
    print('wrote', out)
    print('pool after bounds filter:', len(pool))
    print('counts by category:', {c: len(per_cat[c]) for c in CATEGORIES})
    print('counts by split:', Counter(fit[i]['split'] for i in sample_ids))
    print('ids:', json.dumps(sample_ids))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
