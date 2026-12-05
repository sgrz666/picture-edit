#!/usr/bin/env python3
"""Second pass over the audit items: side-binding verdicts, defect snippets, visual panels,
human-review batches and the markdown report.

The generator only ever sees `compiled_prompt_inference`, so every claim inside that string
counts -- including the boilerplate the pipeline pastes in. Two different boilerplate
families exist in the final bank and one of them states the false premise outright
("<image3> guides person 1 on the left"), so templates are detected, reported as their own
defect class, and stripped before the model-written body is scored.

Usage:
  python audit_report_20261027.py --dirs audit_smoke2,audit_full_20261027 --panels 60
"""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path('/home/shangguanrz/project/pic-edit')
EXP = ROOT / 'experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'

# Boilerplate the pipeline injects, matched sentence by sentence anywhere in the prompt.
TEMPLATES = {
    'T1_edit_two_existing': r'Edit the two existing people in <image1> (?:into the described interaction pose|to match the interaction pose guided by the skeletons)\.?',
    'T2_image1_supplies': r'<image1> supplies all identity[^.]*\.',
    'T3_image2_is': r"<image2> is the combined dual-person pose skeleton\.?",
    'T4_image3_person1': r"<image3> is person 1'?s isolated pose skeleton\.?",
    'T5_image4_person2': r"<image4> is person 2'?s isolated pose skeleton\.?",
    'T6_no_swap': r'Do not swap the identities or clothing of the two people[^.]*\.',
    'T7_false_premise': r'<image2> defines the combined dual-person spatial layout, while '
                        r'<image3> guides person 1 on the left and <image4> guides person 2 on '
                        r'the right\.?',
    'T8_repose_header': r'Re-pose both individuals into the target interaction:?',
    'T9_preserve_source': r'Preserve both source persons, their clothing, objects and setting\.?',
    'T10_no_skeleton_render': r'Render a natural photograph without skeleton lines[^.]*\.',
    'T11_no_guide_appearance': r'[Dd]o not (?:add new objects, )?copy appearance from the pose '
                               r'guides[^.]*\.',
    'T12_no_render_skeleton': r'do not render any skeleton lines[^.]*\.',
}

# "do not render skeleton lines or guide colors" is a correct instruction, not a leak.
# Only a prompt that attributes a colour to a skeleton as if the generator should see it is
# a defect, so the two are counted apart.
BENIGN_NEGATION = r'(?:do|never) not? (?:render|draw)[^.]{0,40}skeleton'
FALSE_PREMISE = 'T7_false_premise'

FAMILY_WORDS = {
    'hug': r'hug|embrac|wrap(?:ped|s)? around|arms? around',
    'backhug': r'back[ -]?hug|from behind|behind (?:the|her|his)|wrapped? around',
    'highfive': r'high[ -]?five|palms? (?:meet|facing|open)|hands? meet|slap',
    'fight': r'fight|punch|guard|block|opponent|combat|strike',
    'dance': r'dance|partner|twirl|sway|lead(?:ing)? (?:arm|hand)|waltz',
    'talk': r'talk|convers|gestur|facing each other|face-to-face',
    'jump': r'jump|leap|off the (?:ground|floor)|airborne',
    'push': r'push|shove|pressed against',
    'taichi': r'tai[ -]?chi|taichi|slow|ward|push hands|martial|flowing',
    'yoga': r'yoga|stretch|balance|mat|forward fold|warrior|bent (?:knee|leg|torso)',
    'pose': r'stand|pose|hand on|arms? (?:on hip|raised|crossed)',
    'carry': r'carry|lift|held|piggyback',
    'kiss': r'kiss|heads? (?:nearly )?touch|faces? (?:close|touching)',
    'game': r'game|play|ball|card|board|toy|hold(?:ing)? up|reach(?:ing)? toward',
    'basketball': r'basketball|ball|dribbl|shoot|hoop|pass',
    'bend': r'bend|lean(?:ing)? (?:forward|down|over)|stoop|kneel|crouch|fold',
    'argue': r'argu|point(?:ing)? (?:at|toward)|angry|gesture|shout|finger raised',
}

DEFECT_PATTERNS = {
    # only phrases that point at an image the generator cannot receive
    'target_photograph': r'target photograph|target reference|reference photograph|'
                         r'ground[ -]?truth|unseen target|target image|fifth image|5th image|'
                         r'the 5th\b',
    'target_word_bare': r'\bthe target\b(?! interaction)',
    'guide_color': r'\b(?:red|blue|green|yellow|orange|cyan|magenta|pink)[ -](?:colou?red\s+)?'
                   r'skeleton|\bskeleton (?:is |appears? |shown |drawn |in )+(?:the )?'
                   r'(?:red|blue|green|yellow|orange|cyan|magenta|pink)\b|\bcolou?red skeleton\b',
    'third_person': r'\b(?:a|another|third|new|extra) (?:person|people|figure|man|woman)\b',
    'pe_scaffolding': r'wh_ratio|ratio_follow|Output standard JSON|JSON contract|rewritten_prompt',
    'reasoning_leak': r'\bwait,|Let me (?:carefully )?(?:redo|re-read|think)|I must|'
                      r'\bDraft\s*1?:|not allowed\.',
    'image5': r'<image[_\s]*5>|\bimage[_\s]*5\b',
}


def find_context(text, pattern, width=120):
    out = []
    for m in re.finditer(pattern, text, re.I):
        lo = max(0, m.start() - width // 2)
        hi = min(len(text), m.end() + width // 2)
        out.append(re.sub(r'\s+', ' ', text[lo:hi]))
    return out


def split_sentences(text):
    return [s.strip() for s in re.split(r'(?<=[.;:])\s+', text) if s.strip()]


def strip_templates(text):
    """Return (model-written remainder, set of template ids present)."""
    present = set()
    remainder = []
    for sentence in split_sentences(text):
        keep = sentence
        for name, pat in TEMPLATES.items():
            stripped = re.sub(pat, '', keep, flags=re.I)
            if stripped != keep:
                present.add(name)
                keep = stripped.strip()
        if keep:
            remainder.append(keep)
    return ' '.join(remainder), present


def side_votes(text):
    votes = {3: Counter(), 4: Counter()}
    for sentence in split_sentences(text):
        for num in (3, 4):
            if re.search(rf'<image[\s_]*{num}>|person {num}', sentence, re.I):
                low = sentence.lower()
                for side in ('left', 'right'):
                    votes[num][side] += low.count(side)
    return votes


def claim_of(votes, num):
    left, right = votes[num]['left'], votes[num]['right']
    if not left and not right:
        return 'none'
    if left == right:
        return 'contradictory'
    return 'left' if left > right else 'right'


def verdict(item):
    """Combine what the prompt says with which tracked person is actually on the left."""
    geo = item['geometry']
    left_target, left_source = geo['left_target_npy'], geo['left_source']
    if left_target is None or left_source is None:
        return 'unmeasurable', 'unmeasurable'
    a_is_left = (left_target == 'A') and (left_source == 'A')
    body_claim = item['body_claim']
    template_lie = FALSE_PREMISE in item['templates']

    if a_is_left:
        truth = 'image3_is_left'
        mapping = {'left': 'ok', 'none': 'ok_silent', 'right': 'wrong_reversed',
                   'contradictory': 'ambiguous'}[body_claim]
    else:
        truth = 'image3_is_right'
        mapping = {'left': 'WRONG_swapped', 'none': 'wrong_template_only' if template_lie else 'ok_silent',
                   'right': 'body_correct' if not template_lie else 'internally_contradictory',
                   'contradictory': 'ambiguous'}[body_claim]
    if template_lie and not a_is_left and mapping.startswith(('ok', 'body')):
        mapping += '_plus_false_template'
    return mapping, truth


def mask_path(item, person):
    rgb = Path(item['images']['source_rgb'])
    return rgb.parents[1] / 'person_mask' / person / rgb.name


def panel(item, path, tile=512):
    src = Image.open(item['images']['source_rgb']).convert('RGB')
    draw = ImageDraw.Draw(src)
    for person, colour in (('A', (255, 60, 60)), ('B', (60, 120, 255))):
        array = np.array(Image.open(mask_path(item, person)).convert('L')) > 10
        ys, xs = np.nonzero(array)
        if xs.size:
            cx, cy = int(xs.mean()), int(ys.mean())
            draw.ellipse([cx - 20, cy - 20, cx + 20, cy + 20], outline=colour, width=6)
            draw.text((cx - 8, cy - 40), person, fill=colour)
    tiles = [(src, '1 <image1> source (A=red, B=blue)'),
             (Image.open(item['images']['target_rgb']).convert('RGB'), '2 target GT (never shown)'),
             (Image.open(item['images']['pose_A']).convert('RGB'), '3 = <image3> pose_A'),
             (Image.open(item['images']['pose_B']).convert('RGB'), '4 = <image4> pose_B'),
             (Image.open(item['images']['combined']).convert('RGB'), '5 = <image2> combined')]
    header = 92
    sheet = Image.new('RGB', (tile * len(tiles), tile + header), 'white')
    d = ImageDraw.Draw(sheet)
    for i, (im, lab) in enumerate(tiles):
        sheet.paste(im.resize((tile, tile)), (i * tile, header))
        d.text((i * tile + 6, 6), lab, fill='black')
    geo = item['geometry']
    d.text((6, 30), f"{item['pair_id']}  action={item['action']}  "
                    f"target cx: A={geo['tgt_cx']['A']} B={geo['tgt_cx']['B']}  "
                    f"source cx: A={geo['src_cx']['A']} B={geo['src_cx']['B']}  "
                    f"-> left_target={geo['left_target_npy']} left_source={geo['left_source']}",
           fill='black')
    d.text((6, 50), f"verdict={item['audit_verdict']}  body_img3_claim={item['body_claim']}  "
                    f"templates={sorted(item['templates'])}  is_contact={item['is_contact']}",
           fill='black')
    d.text((6, 70), f"target gap={geo['gap_npy']}px  source gap="
                    f"{round(abs(geo['src_cx']['A'] - geo['src_cx']['B']), 1)}px", fill='black')
    sheet.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dirs', default='audit_smoke2,audit_full_20261027')
    ap.add_argument('--out', default='prompt_audit_20261027')
    ap.add_argument('--panels', type=int, default=60)
    ap.add_argument('--review-batch', type=int, default=24)
    ap.add_argument('--review-batches', type=int, default=6)
    ap.add_argument('--panel-tile', type=int, default=256)
    ap.add_argument('--exp-dir', default=str(EXP))
    ap.add_argument('--supplement', default='supplement_20261027')
    args = ap.parse_args()

    items = []
    join_misses = 0
    for d in [x.strip() for x in args.dirs.split(',')]:
        base = Path(args.exp_dir) / 'report' / d
        f = base / 'audit_items.jsonl'
        if f.is_file():
            items += [json.loads(l) for l in f.read_text(encoding='utf-8').splitlines() if l.strip()]
        s = base / 'audit_summary.json'
        if s.is_file():
            join_misses += json.loads(s.read_text(encoding='utf-8')).get('join_misses', 0)
    total = len(items)

    template_counter = Counter()
    for it in items:
        body, templates = strip_templates(it['prompt_body'])
        it['prompt_stripped'] = body
        it['templates'] = sorted(templates)
        for t in templates:
            template_counter[t] += 1
        it['body_claim'] = claim_of(side_votes(body), 3)
        it['body_claim4'] = claim_of(side_votes(body), 4)
        it['audit_verdict'], it['geometry_class'] = verdict(it)

    counts = Counter(it['audit_verdict'] for it in items)
    geo_counts = Counter(it['geometry_class'] for it in items)
    by_family = defaultdict(Counter)
    by_split = defaultdict(Counter)
    for it in items:
        by_family[it['family']][it['audit_verdict']] += 1
        by_family[it['family']]['__' + it['geometry_class']] += 1
        by_split[it['split']][it['audit_verdict']] += 1

    defects = defaultdict(list)
    for it in items:
        body = it['prompt_stripped']
        for name, pat in DEFECT_PATTERNS.items():
            if re.search(pat, body, re.I) and len(defects[name]) < 15:
                defects[name].append({'pair_id': it['pair_id'], 'family': it['family'],
                                      'snippet': find_context(body, pat)[0]})
        fam_pat = FAMILY_WORDS.get(it['family'])
        if fam_pat and not re.search(fam_pat, body, re.I):
            if len(defects['action_not_described']) < 15:
                defects['action_not_described'].append(
                    {'pair_id': it['pair_id'], 'family': it['family'], 'action': it['action']})
        if it['flags']['words'] < 150 or it['flags']['words'] > 350:
            if len(defects['word_count_out_of_range']) < 15:
                defects['word_count_out_of_range'].append(
                    {'pair_id': it['pair_id'], 'words': it['flags']['words']})
        if it['audit_verdict'].startswith('WRONG') and len(defects['side_swapped']) < 15:
            defects['side_swapped'].append({
                'pair_id': it['pair_id'], 'family': it['family'],
                'left_target': it['geometry']['left_target_npy'],
                'left_source': it['geometry']['left_source'],
                'snippets': find_context(body, r'<image[ _]?3>|person 1')[:2]})
    defect_totals = defaultdict(int)
    family_action = defaultdict(Counter)
    for it in items:
        body = it['prompt_stripped']
        for name, pat in DEFECT_PATTERNS.items():
            if re.search(pat, body, re.I):
                defect_totals[name] += 1
        fam_pat = FAMILY_WORDS.get(it['family'])
        if fam_pat is None:
            family_action[it['family']]['unrated'] += 1
        else:
            family_action[it['family']]['rated'] += 1
            if not re.search(fam_pat, body, re.I):
                family_action[it['family']]['missing'] += 1
                defect_totals['action_not_described'] += 1
        if it['flags']['words'] < 150 or it['flags']['words'] > 350:
            defect_totals['word_count_out_of_range'] += 1
    defect_totals['side_swapped'] = sum(1 for it in items
                                        if it['audit_verdict'].startswith('WRONG'))
    defect_totals['false_premise_template'] = template_counter.get(FALSE_PREMISE, 0)

    out_dir = Path(args.exp_dir) / 'report' / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'audit_items_scored.jsonl').write_text(
        '\n'.join(json.dumps(it, ensure_ascii=False) for it in items) + '\n', encoding='utf-8')

    rng = random.Random(27)

    pool = defaultdict(list)
    for it in items:
        pool[it['audit_verdict']].append(it)
    ordered = []
    for key in sorted(pool, key=lambda k: -len(pool[k])):
        rng.shuffle(pool[key])
        by_fam = defaultdict(list)
        for entry in pool[key]:
            by_fam[entry['family']].append(entry)
        fam_order = sorted(by_fam, key=lambda k: -len(by_fam[k]))
        mixed = []
        while any(by_fam.values()):
            for k in fam_order:
                if by_fam[k]:
                    mixed.append(by_fam[k].pop(0))
        pool[key] = mixed
    cursor = defaultdict(int)
    target_total = args.review_batch * args.review_batches
    while len(ordered) < target_total:
        added = False
        for key in sorted(pool, key=lambda k: -len(pool[k])):
            if cursor[key] < len(pool[key]):
                ordered.append(pool[key][cursor[key]])
                cursor[key] += 1
                added = True
        if not added:
            break
    seen = set()
    ordered = [it for it in ordered if not (it['pair_id'] in seen or seen.add(it['pair_id']))]

    # every review item gets its own visual panel so the read-through can check appearance
    panels_dir = out_dir / 'panels'
    panels_dir.mkdir(exist_ok=True)
    panel_index = []
    for it in ordered:
        name = f"{it['split']}_{it['pair_id']}.png"
        target = panels_dir / name
        try:
            panel(it, target, tile=args.panel_tile)
            it['panel'] = f'panels/{name}'
        except Exception as error:
            it['panel_error'] = str(error)
        panel_index.append({'pair_id': it['pair_id'], 'verdict': it['audit_verdict'],
                            'family': it['family'], 'panel': it.get('panel'),
                            'panel_error': it.get('panel_error')})
    (out_dir / 'panel_index.json').write_text(json.dumps(panel_index, indent=2, ensure_ascii=False),
                                              encoding='utf-8')
    batch_dir = out_dir / 'review_batches'
    batch_dir.mkdir(exist_ok=True)
    for b in range(args.review_batches):
        chunk = ordered[b * args.review_batch:(b + 1) * args.review_batch]
        if not chunk:
            break
        payload = [{'n': i + 1, 'pair_id': it['pair_id'], 'split': it['split'],
                    'family': it['family'], 'action': it['action'],
                    'is_contact': it['is_contact'], 'words': it['flags']['words'],
                    'audit_verdict': it['audit_verdict'],
                    'geometry': {'left_target': it['geometry']['left_target_npy'],
                                 'left_source': it['geometry']['left_source'],
                                 'tgt_cx': it['geometry']['tgt_cx'],
                                 'src_cx': it['geometry']['src_cx'],
                                 'gap_npy': it['geometry']['gap_npy']},
                    'templates_present': it['templates'],
                    'prompt_for_generator': it['prompt_inference'],
                    'prompt_without_boilerplate': it['prompt_stripped'],
                    'panel': it.get('panel')}
                   for i, it in enumerate(chunk)]
        (batch_dir / f'batch_{b+1}.json').write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                                                     encoding='utf-8')

    supplement = None
    sfile = Path(args.exp_dir) / 'report' / args.supplement / 'supplement_summary.json'
    if sfile.is_file():
        supplement = json.loads(sfile.read_text(encoding='utf-8'))

    report = ['# Hi4D 全量数据集最终提示词逐条审查 (2026-10-27)', '',
              f'审查对象：`prompts/hi4d_{{split}}_prompts_v2.jsonl` 的 `compiled_prompt_inference`'
              f'（`prompts/` 目录内 v1/v2/test.jsonl 三份 md5 相同；训练侧 '
              '`scripts/data/prepare_qwen21_fixedpair_v5.py` 读的正是这一份）。',
              f'条目 {total}，与配对清单 join 失败 {join_misses}。', '',
              '## 一、左右归属：几何真值 vs 提示词断言', '',
              '几何真值由三种独立量法交叉核对（逐人关键点 npy、逐人分割掩码、实际渲染的骨架 PNG），'
              '三者不一致的条目见 `side_measures_disagree`。', '',
              '| 判定 | 数量 | 占比 |', '|---|---|---|']
    for k, v in counts.most_common():
        report.append(f'| {k} | {v} | {100.0*v/total:.1f}% |')
    report += ['', '几何分布：' + ', '.join(f'{k}={v}' for k, v in sorted(geo_counts.items())), '',
               '### 按 split', '']
    for s in sorted(by_split):
        report.append(f'- {s}: ' + ', '.join(f'{k}={v}' for k, v in sorted(by_split[s].items())))
    keys = sorted(counts)
    report += ['', '### 按动作族', '',
               '| family | n | image3 实为左侧 | image3 实为右侧 | ' +
               ' | '.join(keys) + ' |',
               '|---|---|---|---|' + '---|' * len(keys)]
    for fam in sorted(by_family):
        row = by_family[fam]
        n = sum(v for k, v in row.items() if not k.startswith('__'))
        report.append(f'| {fam} | {n} | {row.get("__image3_is_left", 0)} | '
                      f'{row.get("__image3_is_right", 0)} | ' +
                      ' | '.join(str(row.get(k, 0)) for k in keys) + ' |')

    report += ['', '## 二、注入模板（提示词里非模型生成的固定句）', '',
               '| 模板 | 命中条目 |', '|---|---|']
    for t in sorted(TEMPLATES):
        report.append(f'| {t} | {template_counter.get(t, 0)} |')

    report += ['', '## 三、文本契约缺陷', '',
               '| 缺陷 | 全量命中 | 示例 |', '|---|---|---|']
    for name in list(DEFECT_PATTERNS) + ['action_not_described', 'word_count_out_of_range',
                                         'side_swapped', 'false_premise_template']:
        report.append(f'| {name} | {defect_totals.get(name, 0)} | {len(defects.get(name, []))} |')
    report.append('')
    for name, ex in defects.items():
        report.append(f'### {name}')
        report.append('')
        for e in ex:
            report.append('- ' + json.dumps(e, ensure_ascii=False)[:600])
        report.append('')

    report += ['### 动作族词表覆盖（正文是否出现该族动作词）', '',
               '| family | rated | missing | unrated |', '|---|---|---|---|']
    for fam in sorted(family_action):
        row = family_action[fam]
        report.append(f'| {fam} | {row["rated"]} | {row["missing"]} | {row["unrated"]} |')

    if supplement:
        report += ['## 四、补充几何检查', '',
                   '```json', json.dumps(supplement, indent=2, ensure_ascii=False), '```', '']

    report += ['## 五、人工逐条复核材料', '',
               f'- 面板图：`panels/`（{len(panel_index)} 张，源图带 A/B 圈注 + 目标真值 + '
               '`<image3>`/`<image4>`/`<image2>` 骨架）',
               f'- 分批阅读材料：`review_batches/batch_*.json`（每批 {args.review_batch} 条，'
               '按判定分层抽取）', '']
    (out_dir / 'audit_report.md').write_text('\n'.join(report), encoding='utf-8')

    print(json.dumps({'total': total, 'verdicts': dict(counts), 'geometry': dict(geo_counts),
                      'templates': dict(template_counter), 'defect_totals': dict(defect_totals),
                      'panels': len(panel_index),
                      'panel_errors': sum(1 for p in panel_index if p.get('panel_error'))},
                     indent=2, ensure_ascii=False))
    print('WROTE', out_dir)


if __name__ == '__main__':
    main()
