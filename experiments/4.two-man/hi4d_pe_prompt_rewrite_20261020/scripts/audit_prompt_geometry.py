#!/usr/bin/env python3
"""Per-item audit of the final Hi4D dual-person prompt bank.

Two independent axes are checked for every pair:

1. Geometry truth. The isolated skeletons are produced from tracked identities A and B,
   so <image3> is always person A and <image4> is always person B. The bank contract
   asserts the opposite naming: "<image3> is person 1's isolated skeleton (the person on
   the left)". Which tracked person is actually on the left is measurable, both in the
   source frame (person masks) and in the target frame (per-person keypoint npy, with the
   target masks as a second, independent measure).

2. Text contract. Image references, forbidden references to the target photograph, PE
   scaffolding or reasoning left in the generator prompt, guide-colour leakage, explicit
   side->slot bindings, and action-family vocabulary.

Usage:
  python audit_prompt_geometry.py --splits test,val,train --out audit_20261027
"""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('/home/shangguanrz/project/pic-edit')
EXP = ROOT / 'experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
PAIRS_ROOT = ROOT / 'datasets/Hi4D_pilot_v1/final_manifests'

ACTION_FAMILIES = {
    'hug': (r'\bhug', r'\bembrace', r'\barms? (?:wrapped|around)'),
    'backhug': (r'\bback[ -]?hug', r'\bfrom behind', r'\bbehind (?:the|her|his)',
                 r'\bwrapped? around .{0,30}(?:chest|back|torso|waist)'),
    'highfive': (r'\bhigh[ -]?five', r'\bpalms? (?:meet|facing each other)',
                 r'\bhands? meet'),
    'fight': (r'\bfight', r'\bpunch', r'\bguard', r'\bblock', r'\bopponent', r'\bcombat'),
    'dance': (r'\bdance', r'\bpartner', r'\blead(?:ing)? (?:arm|hand)', r'\btwirl',
              r'\bsway'),
    'talk': (r'\btalk', r'\bconvers', r'\bgestur', r'\bfacing each other'),
    'jump': (r'\bjump', r'\bleap', r'\boff the (?:ground|floor)', r'\bfeet (?:leave|off)'),
    'push': (r'\bpush', r'\bshove', r'\bhand (?:pressed|flat) against'),
    'carry': (r'\bcarry', r'\blift', r'\bheld\b', r'\bpiggyback'),
    'kiss': (r'\bkiss', r'\bheads? (?:nearly )?touch', r'\bfaces? (?:close|touching)'),
}


def norm(text):
    return re.sub(r'\s+', ' ', text or '').strip()


def manifest_rows(split):
    rows = {}
    path = PAIRS_ROOT / f'pairs_1500_{split}.jsonl'
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row['pair'], row['action'], row['camera_id'],
               row['source_frame_id'], row['target_frame_id'])
        rows[key] = row
    return rows


def side_from_mask(path):
    """Left-edge and centroid x of a person mask; None when the mask is empty."""
    array = np.array(Image.open(path).convert('L'))
    ys, xs = np.nonzero(array > 10)
    if xs.size < 30:
        return None
    return {'cx': float(xs.mean()), 'xmin': float(xs.min()), 'xmax': float(xs.max()),
            'px': int(xs.size)}


def side_from_npy(path):
    array = np.load(path)
    if array.ndim == 3:
        array = array.reshape(-1, array.shape[-1])
    # 24-point layout: 18 DWPose body points then 6 foot points. The score column is
    # constant here, so a point is "present" when it is not an all-zero pad row.
    body = array[:18]
    body = body[~(body == 0).all(axis=1)]
    all_pts = array[~(array == 0).all(axis=1)]
    core = body if len(body) >= 3 else all_pts
    if len(core) < 3:
        return None
    return {'cx': float(core[:, 0].mean()), 'xmin': float(all_pts[:, 0].min()),
            'xmax': float(all_pts[:, 0].max()), 'n': int(len(all_pts))}


def side_from_png(path):
    """Centroid of the rendered isolated skeleton -- literally what <image3>/<image4> shows."""
    array = np.array(Image.open(path).convert('RGB')).astype(np.int32)
    ink = (array.sum(axis=2) > 60) & (array.max(axis=2) > 40)
    ys, xs = np.nonzero(ink)
    if xs.size < 20:
        return None
    return {'cx': float(xs.mean()), 'px': int(xs.size)}


def left_right(row):
    """Which tracked person is on the left, measured three independent ways."""
    tgt = {}
    for person in ('A', 'B'):
        tgt[person] = {'npy': side_from_npy(row[f'target_pose_{person}_npy']),
                       'mask': side_from_mask(row[f'target_person_mask_{person}']),
                       'png': side_from_png(row[f'target_pose_{person}'])}
    src = {person: side_from_mask(row[f'source_person_mask_{person}']) for person in 'AB'}

    def pick(measure):
        values = {p: tgt[p][measure] for p in 'AB'}
        if any(v is None for v in values.values()):
            return None, None
        a, b = values['A']['cx'], values['B']['cx']
        return ('A' if a < b else 'B'), abs(a - b)

    left_npy, gap_npy = pick('npy')
    left_mask, gap_mask = pick('mask')
    left_png, gap_png = pick('png')
    left_src = None
    if src['A'] and src['B']:
        left_src = 'A' if src['A']['cx'] < src['B']['cx'] else 'B'
    measured = [v for v in (left_npy, left_mask, left_png) if v is not None]
    agreement = len(measured) >= 2 and len(set(measured)) == 1
    return {'left_target_npy': left_npy, 'left_target_mask': left_mask,
            'left_target_png': left_png,
            'left_target': left_npy if agreement else None,
            'target_sides_agree': agreement,
            'n_side_measures': len(measured),
            'gap_npy': None if gap_npy is None else round(gap_npy, 1),
            'gap_mask': None if gap_mask is None else round(gap_mask, 1),
            'gap_png': None if gap_png is None else round(gap_png, 1),
            'left_source': left_src,
            'src_cx': {p: (None if src[p] is None else round(src[p]['cx'], 1)) for p in 'AB'},
            'tgt_cx': {p: (None if tgt[p]['npy'] is None else round(tgt[p]['npy']['cx'], 1))
                       for p in 'AB'},
            'tgt_mask_cx': {p: (None if tgt[p]['mask'] is None else round(tgt[p]['mask']['cx'], 1))
                            for p in 'AB'},
            'tgt_png_cx': {p: (None if tgt[p]['png'] is None else round(tgt[p]['png']['cx'], 1))
                           for p in 'AB'}}


REF = re.compile(r'<image[_\s]*(\d+)>|\bimage[_\s]*(\d+)\b', re.I)


def referenced(text):
    return sorted({int(m.group(1) or m.group(2)) for m in REF.finditer(text)})


SIDE_WINDOW = 130

# The pipeline pastes these two fixed strings around every rewritten body. They mention
# "skeleton lines" and "pose-guide colors" themselves, so text checks must run on the body
# only, otherwise the contract sentence is reported as a violation.
FIXED_PREFIX = ('Edit the two existing people in <image1> into the described interaction pose. '
                '<image1> supplies all identity, hairstyle, face, outfit, accessories and scene '
                'appearance for both people. <image2> is the combined dual-person pose skeleton. '
                "<image3> is person 1's isolated pose skeleton. <image4> is person 2's isolated "
                'pose skeleton. Do not swap the identities or clothing of the two people, and do '
                'not add any object not present in <image1>.')
FIXED_SUFFIX = ('Preserve both source persons, their clothing, objects and setting. Render a '
                'natural photograph without skeleton lines, diagrams or pose-guide colors.')


def body_only(text):
    out = text
    if out.startswith(FIXED_PREFIX):
        out = out[len(FIXED_PREFIX):]
    if out.endswith(FIXED_SUFFIX):
        out = out[:-len(FIXED_SUFFIX)]
    return out.strip()


def side_binding(text):
    """Per isolated-skeleton reference, which side words appear in the same sentence."""
    sentences = [s for s in re.split(r'(?<=[.;])\s+', text) if s.strip()]
    out = {3: Counter(), 4: Counter()}
    for sentence in sentences:
        for num in (3, 4):
            if re.search(rf'<image[\s_]*{num}>|person {num}\'?s? isolated skeleton', sentence, re.I):
                low = sentence.lower()
                for side in ('left', 'right'):
                    out[num][side] += low.count(side)
    return {3: dict(out[3]), 4: dict(out[4])}


def claim(binding, num):
    votes = binding.get(num, {}) or {}
    left, right = votes.get('left', 0), votes.get('right', 0)
    if not left and not right:
        return 'none'
    if left == right:
        return 'contradictory'
    return 'left' if left > right else 'right'


FORBIDDEN = {
    'image5': re.compile(r'<image[_\s]*5>|\bimage[_\s]*5\b', re.I),
    'target_photograph': re.compile(r'target photograph|target reference|reference photograph'
                                    r'|ground[ -]?truth|unseen target|target image', re.I),
    'pe_scaffolding': re.compile(r'wh_ratio|ratio_follow|Output standard JSON|'
                                 r'official JSON|JSON contract|rewritten_prompt', re.I),
    'reasoning_leak': re.compile(r'\bwait,|Let me (?:carefully )?(?:redo|re-read|think)'
                                 r'|I must|\bDraft\s*1?:|re-read:|not allowed\.', re.I),
    'guide_color': re.compile(r'\b(?:red|blue|green|yellow|orange|cyan|magenta|pink) skeleton\b'
                              r'|skeleton (?:lines?|colors?)|guide colors?', re.I),
    'third_person': re.compile(r'\b(?:a|another|third|new) (?:person|people|figure|man|woman)\b'
                               r'|\bextra (?:person|figure)\b', re.I),
    'watermark': re.compile(r'watermark|logo|text overlay|caption', re.I),
}

SOURCE_SIDE_CLAIM = re.compile(r'(?:the )?(?:left|right) (?:person|individual|man|woman|figure)'
                               r' (?:in|from|of) (?:<image1>|the source(?: image| photograph)?)'
                               r'|(?:the )?(?:man|woman|person|individual|figure) on the (?:left|right)'
                               r' (?:in|from|of) (?:<image1>|the source(?: image| photograph)?)', re.I)
BODY_CLAIM = re.compile(r'\bon the (?:left|right)\b|\b(?:left|right) (?:person|individual|man|woman)', re.I)

PERSON_TEMPLATE = {
    'hug': r'hug|embrac|wrap|arms? around',
    'backhug': r'behind|back|chest|wrap',
    'highfive': r'high[ -]?five|palm|hand',
    'fight': r'guard|punch|block|opponent|arm',
    'dance': r'dance|partner|arm|hand',
    'talk': r'talk|convers|gestur|face',
    'jump': r'jump|leap|air|ground',
}


def duplicate_clauses(text):
    """The same long sentence emitted twice (model repeating one person for both)."""
    sentences = [norm(s).lower() for s in re.split(r'(?<=[.;])\s+', text) if len(norm(s).split()) > 12]
    counts = Counter(sentences)
    return sum(c - 1 for c in counts.values() if c > 1)


def family_of(action):
    m = re.match(r'([a-z_]+?)\d+$', action or '')
    return m.group(1) if m else (action or 'unknown')


def check_action(text, family):
    patterns = ACTION_FAMILIES.get(family)
    if not patterns:
        return 'unknown_family', []
    hits = [p for p in patterns if re.search(p, text, re.I)]
    return ('ok' if hits else 'missing_family_words'), hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--splits', default='test,val,train')
    ap.add_argument('--out', default='audit_20261027')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--exp-dir', default=str(EXP))
    args = ap.parse_args()

    out_dir = Path(args.exp_dir) / 'report' / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    items = []
    stats = defaultdict(Counter)
    join_misses = []

    for split in [s.strip() for s in args.splits.split(',')]:
        bank = Path(args.exp_dir) / 'prompts' / f'hi4d_{split}_prompts_v2.jsonl'
        rows = manifest_rows(split)
        records = [json.loads(l) for l in bank.read_text(encoding='utf-8').splitlines() if l.strip()]
        if args.limit:
            records = records[:args.limit]
        for rec in records:
            key = (rec.get('pair'), rec.get('action'), rec.get('camera_id'),
                   rec.get('source_frame_id'), rec.get('target_frame_id'))
            row = rows.get(key)
            if row is None:
                join_misses.append((split, rec.get('pair_id')))
                continue
            infer = norm(rec.get('compiled_prompt_inference', ''))
            train = norm(rec.get('compiled_prompt_training', ''))
            rewritten = norm(rec.get('rewritten_prompt', ''))
            geo = left_right(row)
            fam = family_of(rec.get('action'))

            body = body_only(infer)
            train_body = body_only(train)
            flags = {}
            flags['refs'] = referenced(infer)
            flags['refs_illegal'] = sorted(set(flags['refs']) - {1, 2, 3, 4})
            for name, pat in FORBIDDEN.items():
                scoped = name == 'guide_color'
                flags[name] = bool(pat.search(body if scoped else infer))
                flags[name + '_train'] = bool(pat.search(train_body if scoped else train))
            flags['binding'] = side_binding(body)
            flags['img3_claim'] = claim(flags['binding'], 3)
            flags['img4_claim'] = claim(flags['binding'], 4)
            flags['source_side_claim'] = len(SOURCE_SIDE_CLAIM.findall(body))
            flags['body_side_words'] = len(BODY_CLAIM.findall(body))
            flags['dup_sentences'] = duplicate_clauses(infer)
            flags['words'] = len(infer.split())
            flags['action_ok'], flags['action_hits'] = check_action(infer, fam)
            flags['persons_both'] = bool(re.search(r'person 1|the left', infer, re.I)) and \
                bool(re.search(r'person 2|the right', infer, re.I))

            # verdict on the identity binding actually used by the generator
            left_target = geo['left_target']
            verdict = {'slot3_is_person': 'A',
                       'contract_says': 'left',
                       'geometry_left_target': left_target,
                       'geometry_left_source': geo['left_source'],
                       'sides_agree': geo['target_sides_agree']}
            if left_target is None:
                verdict['slot3_matches_contract'] = 'unmeasurable'
            else:
                verdict['slot3_matches_contract'] = ('yes' if left_target == 'A' else 'no')
            # the prompt binds "the left person in <image1>" to <image3>; that is only
            # identity-preserving when A is the left person in the source frame too
            if geo['left_source'] is None:
                verdict['source_binding'] = 'unmeasurable'
            else:
                verdict['source_binding'] = ('yes' if geo['left_source'] == 'A' else 'swapped')

            items.append({'split': split, 'pair_id': rec['pair_id'], 'sequence_id': row['sequence_id'],
                          'pair': rec.get('pair'), 'action': rec.get('action'), 'family': fam,
                          'camera_id': rec.get('camera_id'),
                          'source_frame_id': rec.get('source_frame_id'),
                          'target_frame_id': rec.get('target_frame_id'),
                          'is_contact': row.get('target_is_contact'),
                          'frame_gap': row.get('frame_gap'),
                          'pose_distance_px': row.get('pose_distance_px'),
                          'images': {'source_rgb': row['source_rgb'],
                                     'target_rgb': row['target_rgb'],
                                     'combined': row['target_pose_combined'],
                                     'pose_A': row['target_pose_A'],
                                     'pose_B': row['target_pose_B']},
                          'prompt_inference': infer, 'prompt_body': body,
                          'geometry': geo, 'flags': flags, 'verdict': verdict})

        n = sum(1 for it in items if it['split'] == split)
        print(f'{split}: audited {n}', flush=True)

    def rate(counter, total):
        return f'{counter} ({100.0 * counter / max(total,1):.1f}%)'

    total = len(items)
    summary = {'total_items': total, 'join_misses': len(join_misses),
               'join_miss_examples': join_misses[:20]}
    for key, field in (
        ('slot3_matches_contract', lambda it: it['verdict']['slot3_matches_contract']),
        ('source_binding', lambda it: it['verdict']['source_binding']),
        ('img3_claim', lambda it: it['flags']['img3_claim']),
        ('target_sides_disagree', lambda it: it['geometry']['target_sides_agree']),
    ):
        c = Counter(field(it) for it in items)
        summary[key] = dict(c)

    for name in FORBIDDEN:
        summary[f'has_{name}'] = sum(1 for it in items if it['flags'][name])
        summary[f'has_{name}_train'] = sum(1 for it in items if it['flags'][name + '_train'])
    summary['refs_illegal_any'] = sum(1 for it in items if it['flags']['refs_illegal'])
    summary['action_missing_family_words'] = sum(
        1 for it in items if it['flags']['action_ok'] == 'missing_family_words')
    summary['action_unknown_family'] = sum(
        1 for it in items if it['flags']['action_ok'] == 'unknown_family')
    summary['families'] = dict(Counter(it['family'] for it in items))
    summary['has_source_side_claim'] = sum(1 for it in items if it['flags']['source_side_claim'])
    summary['dup_sentences_any'] = sum(1 for it in items if it['flags']['dup_sentences'])
    summary['persons_both_missing'] = sum(1 for it in items if not it['flags']['persons_both'])
    words = sorted(it['flags']['words'] for it in items)
    summary['words_min'] = words[0]
    summary['words_median'] = words[len(words) // 2]
    summary['words_max'] = words[-1]
    summary['words_lt_150'] = sum(1 for w in words if w < 150)
    summary['words_gt_350'] = sum(1 for w in words if w > 350)

    # independent measures of the same fact, reported separately as a control
    summary['left_target_npy'] = dict(Counter(it['geometry']['left_target_npy'] for it in items))
    summary['left_target_mask'] = dict(Counter(it['geometry']['left_target_mask'] for it in items))
    summary['left_target_png'] = dict(Counter(it['geometry']['left_target_png'] for it in items))
    summary['left_source'] = dict(Counter(it['geometry']['left_source'] for it in items))
    summary['img4_claim'] = dict(Counter(it['flags']['img4_claim'] for it in items))
    summary['side_measures_disagree'] = sum(
        1 for it in items if not it['geometry']['target_sides_agree'])
    summary['ambiguous_gap_lt_40px'] = sum(
        1 for it in items if (it['geometry']['gap_npy'] or 999) < 40)
    summary['persons_crossed_source_to_target'] = sum(
        1 for it in items if it['geometry']['left_source'] and it['geometry']['left_target_npy']
        and it['geometry']['left_source'] != it['geometry']['left_target_npy'])

    # cross table: contract-side claim vs geometry
    cross = Counter((it['flags']['img3_claim'], it['verdict']['slot3_matches_contract'],
                     it['verdict']['source_binding']) for it in items)
    summary['cross_claim_vs_geometry'] = {f'{k[0]}|{k[1]}|{k[2]}': v for k, v in cross.items()}

    by_family = defaultdict(Counter)
    for it in items:
        by_family[it['family']][it['verdict']['slot3_matches_contract']] += 1
        by_family[it['family']][it['verdict']['source_binding']] += 1
    summary['by_family'] = {k: dict(v) for k, v in by_family.items()}

    with open(out_dir / 'audit_items.jsonl', 'w', encoding='utf-8') as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + '\n')
    (out_dir / 'audit_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                                encoding='utf-8')
    print(json.dumps(summary, indent=2, ensure_ascii=False)[:6000], flush=True)
    print('WROTE', out_dir, flush=True)


if __name__ == '__main__':
    main()
