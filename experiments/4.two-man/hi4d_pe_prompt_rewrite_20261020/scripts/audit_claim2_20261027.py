#!/usr/bin/env python3
"""Decisive re-scoring of the side-binding claim, without re-reading any image.

Sentence-level side voting is too coarse: a prompt can say "the man on the left ... the man
(person 1, referencing <image3>)" and that *is* a hard claim that <image3> is the left
person, even though the sentence contains both side words. This pass binds appearance nouns
instead, so each item gets one of three assertions -- image3-is-left, image3-is-right, or no
assertion -- and that is compared against which tracked person is actually on the left.

Usage:
  python audit_claim2_20261027.py
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

EXP = Path('/home/shangguanrz/project/pic-edit/experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020')

NOUN = r'(?:man|woman|guy|girl|male|female|gentleman|lady|boy)'
SIDE_OF_NOUN = re.compile(rf'the\s+({NOUN})[^.;]{{0,40}}?\b(on|to)\s+the\s+(left|right)\b'
                          rf'|the\s+({NOUN})\s+on\s+the\s+(left|right)'
                          rf'|\bthe\s+(left|right)\s+({NOUN})\b', re.I)
IMG3_REF = re.compile(r'<image[\s_]*3>|person\s*1|the\s+first\s+person', re.I)
IMG4_REF = re.compile(r'<image[\s_]*4>|person\s*2|the\s+second\s+person', re.I)
# A side word only counts as a binding when it qualifies the person noun inside the same
# clause. Matching anywhere in the sentence is wrong: one sentence usually describes both
# people, so it always contains "left" and "right".
CLAUSE = re.compile(r'[,();]|\s+while\s+|\s+whereas\s+|\s+and\s+the\s+')
SIDE_BINDING = re.compile(rf'\bthe\s+(left|right)\s+({NOUN})\b'
                          rf'|\bthe\s+({NOUN})\s+(?:standing\s+)?(?:on|to)\s+the\s+(left|right)\b',
                          re.I)


def clause_level_side_for_ref(text, ref_pat):
    """Sides attached to a person noun inside a clause that also names the slot."""
    sides = set()
    for sentence in sentences(text):
        for clause in CLAUSE.split(sentence):
            if not clause or not ref_pat.search(clause):
                continue
            for m in SIDE_BINDING.finditer(clause):
                for group in m.groups():
                    if group and group.lower() in ('left', 'right'):
                        sides.add(group.lower())
    return sides

SENT = re.compile(r'(?<=[.;:])\s+')


def sentences(text):
    return [s for s in SENT.split(text) if s.strip()]


def noun_sides(text):
    """noun -> set of sides the text puts it on (source-frame wording)."""
    table = defaultdict(set)
    for sentence in sentences(text):
        for m in SIDE_OF_NOUN.finditer(sentence):
            groups = [g for g in m.groups() if g]
            nouns = [g.lower() for g in groups if re.fullmatch(NOUN, g, re.I)]
            sides = [g.lower() for g in groups if g.lower() in ('left', 'right')]
            if nouns and sides:
                for noun in nouns:
                    table[noun].update(sides)
    return table


def nouns_bound_to(text, ref_pat):
    found = set()
    for sentence in sentences(text):
        if ref_pat.search(sentence):
            for m in re.finditer(rf'\b({NOUN})\b', sentence, re.I):
                found.add(m.group(1).lower())
    return found


def assertions(full_text, body):
    """Return (effective claim for image3, body-only claim, template flag, evidence)."""
    ev = []
    left_nouns = {n for n, sides in noun_sides(body).items() if 'left' in sides}
    right_nouns = {n for n, sides in noun_sides(body).items() if 'right' in sides}
    img3_nouns = nouns_bound_to(body, IMG3_REF)
    img4_nouns = nouns_bound_to(body, IMG4_REF)

    three_left = bool(img3_nouns & left_nouns)
    three_right = bool(img3_nouns & right_nouns)
    if three_left:
        ev.append(f'same noun called left and bound to image3: {sorted(img3_nouns & left_nouns)}')
    if three_right:
        ev.append(f'same noun called right and bound to image3: {sorted(img3_nouns & right_nouns)}')

    cl3 = clause_level_side_for_ref(body, IMG3_REF)
    if 'left' in cl3:
        three_left = True
        ev.append('clause binds image3/person 1 to "the left <person>"')
    if 'right' in cl3:
        three_right = True
        ev.append('clause binds image3/person 1 to "the right <person>"')
    cl4 = clause_level_side_for_ref(body, IMG4_REF)
    if 'left' in cl4:
        three_right = True
        ev.append('clause binds image4/person 2 to "the left <person>", so image3 is the right one')
    if 'right' in cl4:
        three_left = True
        ev.append('clause binds image4/person 2 to "the right <person>", so image3 is the left one')

    if three_left and three_right:
        body_claim = 'both'
    elif three_left:
        body_claim = 'left'
    elif three_right:
        body_claim = 'right'
    else:
        body_claim = 'none'

    template_left = bool(re.search(r'<image3> guides person 1 on the left', full_text, re.I))
    if body_claim == 'none':
        effective = 'left' if template_left else 'none'
        if template_left:
            ev.append('body states no side; the injected template asserts image3=left')
    elif body_claim == 'both':
        effective = 'both'
    else:
        effective = body_claim
    return effective, body_claim, template_left, ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='infile',
                    default='report/prompt_audit_20261027/audit_items_scored.jsonl')
    ap.add_argument('--out', default='report/claim2_20261027')
    ap.add_argument('--exp-dir', default=str(EXP))
    args = ap.parse_args()

    items = [json.loads(l) for l in (Path(args.exp_dir) / args.infile).read_text(encoding='utf-8')
             .splitlines() if l.strip()]
    overall = Counter()
    by_split = defaultdict(Counter)
    by_family = defaultdict(Counter)
    conflicts = 0
    body_silent = 0
    rows = []
    for it in items:
        claim, body_claim, template_left, ev = assertions(it['prompt_inference'],
                                                          it['prompt_stripped'])
        geo = it['geometry']
        a_left_src = geo['left_source'] == 'A'
        a_left_tgt = geo['left_target_npy'] == 'A'
        if claim == 'none':
            verdict = 'no_side_assertion'
        elif claim == 'both':
            verdict = 'contradictory_text'
        elif claim == 'left':
            verdict = 'ok' if (a_left_src and a_left_tgt) else (
                'WRONG_binding' if not a_left_src else 'wrong_wording_only')
        else:  # right
            verdict = 'ok' if (not a_left_src and not a_left_tgt) else (
                'WRONG_binding' if a_left_src else 'wrong_wording_only')
        conflict = (template_left and body_claim in ('right', 'both'))
        it['claim2'] = claim
        it['body_claim2'] = body_claim
        it['template_asserts_left'] = template_left
        it['body_vs_template_conflict'] = conflict
        it['claim2_evidence'] = ev
        it['verdict2'] = verdict
        overall[verdict] += 1
        by_split[it['split']][verdict] += 1
        by_family[it['family']][verdict] += 1
        if conflict:
            conflicts += 1
        if body_claim == 'none':
            body_silent += 1
        rows.append({'pair_id': it['pair_id'], 'split': it['split'], 'family': it['family'],
                     'action': it['action'], 'claim2': claim, 'body_claim2': body_claim,
                     'verdict2': verdict, 'conflict': conflict,
                     'left_source': geo['left_source'], 'left_target': geo['left_target_npy'],
                     'gap_npy': geo['gap_npy'], 'evidence': ev,
                     'machine_verdict': it['audit_verdict']})

    out_dir = Path(args.exp_dir) / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'claim2_items.jsonl').write_text(
        '\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n', encoding='utf-8')
    (out_dir / 'claim2_scored.jsonl').write_text(
        '\n'.join(json.dumps(it, ensure_ascii=False) for it in items) + '\n', encoding='utf-8')
    total = len(items)
    summary = {'total': total,
               'effective_claims': dict(Counter(it['claim2'] for it in items)),
               'body_claims': dict(Counter(it['body_claim2'] for it in items)),
               'template_asserts_left': sum(1 for it in items if it['template_asserts_left']),
               'body_silent_on_sides': body_silent,
               'body_vs_template_conflict': conflicts,
               'verdicts': dict(overall),
               'rates': {k: round(100.0 * v / total, 1) for k, v in overall.items()},
               'by_split': {k: dict(v) for k, v in by_split.items()},
               'by_family': {k: dict(v) for k, v in by_family.items()},
               'crosstab_pass1_vs_pass2': {f'{k[0]}|{k[1]}': v for k, v in
                                           Counter((it['audit_verdict'], it['verdict2'])
                                                   for it in items).items()}}
    (out_dir / 'claim2_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2)[:4000])
    print('WROTE', out_dir)


if __name__ == '__main__':
    main()
