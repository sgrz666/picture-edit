#!/usr/bin/env python3
"""Deterministic text purge for the v3 Hi4D prompt bank.

Three defect classes survived the rewrite because they come from the model's own prose, not from
the template, and one population has to leave the bank entirely:

  colour          -- "<image3>, matching the blue skeleton in <image3>" style claims.
        `<image3>`/`<image4>` are rendered single-colour, so the sentence asserts something false
        about the image the generator is handed. Colour words about the *combined* <image2> are
        true and are left alone. Only the colour adjective is deleted, in place, so the binding
        ("... the skeleton in <image3>") survives -- an earlier version dropped the whole
        parenthetical and silently removed the only <image3> reference from the training variant.
  instruction_residue -- the model echoing the rewrite instruction ("..., without mentioning the
        target interaction.") into the prompt that ships, where it tells the generator not to
        describe the target interaction.
  truncated       -- a half-written sentence cut off by the model ("The transferred pose must.").
  unorderable     -- records whose two silhouettes sit within MIN_RESOLVABLE_GAP_PX, so "person 1 =
        the person on the left" cannot be honoured. Their `left_actor` is not measured, so they are
        dropped from the bank instead of being assembled on a guessed order.

The deletion set is taken from :data:`person_order.SLOT_COLOUR_CLAIM` itself, so the purge and the
judge cannot disagree. Nothing is written unless every purged record passes the judges, and
`rewritten_prompt` (raw model output) is never touched, so provenance survives.

Usage:  python3 purge_v3_text_defects.py --exp-dir <v3_plan_a> [--apply]
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

FIELDS = ('compiled_prompt', 'compiled_prompt_training', 'compiled_prompt_inference')

# Local `experiments/<exp>/scripts/` and the server's `experiments/<family>/<exp>/scripts/` sit at
# different depths, so walk up to the tree that actually owns the package.
for _parent in Path(__file__).resolve().parents:
    if (_parent / 'src/pose_control/qwen21_full/native_v5/person_order.py').exists():
        sys.path.insert(0, str(_parent))
        break
from src.pose_control.qwen21_full.native_v5 import person_order as po  # noqa: E402

RE_RESIDUE = re.compile(r'[,\s]*without\s+mentioning\s+the\s+target\s+interaction(?=\s*\.)', re.I)
RE_TRUNCATED = re.compile(r'[,\s]*the\s+transferred\s+pose\s+must\s*\.', re.I)
COLOUR_WORDS = r'(?:red|blue|green|yellow|orange|cyan|magenta|pink|purple|white|black|teal|grey|gray)'
RE_COLOUR_WORD = re.compile(r'\b' + COLOUR_WORDS + r'\b\s*', re.I)
RE_APPOSITIVE_COLOUR = re.compile(r'[,\s;]+' + COLOUR_WORDS + r'\s+skeletons?\b', re.I)
RE_SPACES = re.compile(r'  +')
MIN_KEEP_RATIO = 0.85


def purge(text: str) -> tuple:
    """(clean text, sorted rule names that fired)."""
    hits = set()
    out = text

    # Removing one adjective can let the *other* colour in the same sentence attach to the slot
    # reference, so strip and re-ask the judge until it stops finding a colour-bound skeleton.
    for _round in range(4):
        spans = [m.span() for m in po.SLOT_COLOUR_CLAIM.finditer(out)]
        if not spans:
            break
        pieces, position = [], 0
        for start, end in spans:
            seg = out[start:end]
            if seg.lstrip().startswith('<image'):
                # Appositive form ("source <image3>, red skeleton"): removing only the adjective
                # would leave "…, skeleton)", so drop the whole trailing fragment.
                seg = RE_APPOSITIVE_COLOUR.sub('', seg, count=1)
            else:
                seg = RE_COLOUR_WORD.sub('', seg, count=1)
            pieces.append(out[position:start])
            pieces.append(seg)
            position = end
        pieces.append(out[position:])
        out = ''.join(pieces)
        hits.add('colour')
    else:
        if [m.span() for m in po.SLOT_COLOUR_CLAIM.finditer(out)]:
            hits.add('colour_unresolved')

    for name, pattern in (('instruction_residue', RE_RESIDUE), ('truncated', RE_TRUNCATED)):
        new = pattern.sub('', out)
        if new != out:
            hits.add(name)
            out = new

    out = RE_SPACES.sub(' ', out).replace(' .', '.').replace('( ', '(').replace(' )', ')')
    return out.strip(), sorted(hits)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp-dir', required=True, help='the v3_plan_a directory')
    ap.add_argument('--apply', action='store_true', help='write; default is dry run')
    args = ap.parse_args()

    root = Path(args.exp_dir)
    records = sorted(root.glob('records/*/*.json'))
    if not records:
        print(f'no records under {root}/records -- wrong directory?')
        return 1

    counts = Counter()
    sample = None
    dropped = []
    purged = {}
    changed_records = {}

    for path in records:
        rec = json.loads(path.read_text(encoding='utf-8'))
        counts['records'] += 1
        order = rec.get('source_order') or {}
        if rec.get('side_ambiguous') or not order.get('resolvable'):
            counts['unorderable'] += 1
            dropped.append(rec['pair_id'])
            continue                      # never ship a record whose side order is a guess
        new_rec = dict(rec)
        touched = []
        for field in FIELDS:
            original = rec.get(field)
            if not isinstance(original, str) or not original:
                continue
            clean, hits = purge(original)
            if not hits:
                continue
            counts['rules:' + ','.join(hits)] += 1
            for token in ('<image1>', '<image2>', '<image3>', '<image4>'):
                if token in original and token not in clean:
                    print(f'{rec["pair_id"]}: purge removed {token} from {field} -- refusing')
                    return 1
            if len(clean) < MIN_KEEP_RATIO * len(original):
                print(f'{rec["pair_id"]}: {field} lost {100 - 100*len(clean)/len(original):.0f}% '
                      'of its length -- refusing')
                return 1
            new_rec[field] = clean
            touched.append(field)
        if touched:
            counts['records_changed'] += 1
            for field in ('compiled_prompt', 'compiled_prompt_inference'):
                if field in touched:
                    new_rec[field + '_sha256'] = hashlib.sha256(
                        new_rec[field].encode('utf-8')).hexdigest()
            new_rec['text_purge'] = {'fields': touched,
                                     'original_inference_sha256':
                                         rec.get('compiled_prompt_inference_sha256')}
            if sample is None:
                sample = (rec['pair_id'], rec['compiled_prompt_inference'],
                          new_rec['compiled_prompt_inference'])
        purged[rec['pair_id']] = (path, new_rec)
        if touched:
            changed_records[rec['pair_id']] = (path, new_rec)

    residual = Counter()
    for pair_id, (_path, rec) in purged.items():
        for field in FIELDS:
            text = rec.get(field) or ''
            residual['slot_colour'] += len(po.slot_colour_claims(text))
            residual['slot_contract'] += len(po.slot_contract_problems(text))
            if RE_RESIDUE.search(text) or RE_TRUNCATED.search(text):
                residual['residue_or_truncated'] += 1
    counts['residual_slot_colour'] = residual['slot_colour']
    counts['residual_residue'] = residual['residue_or_truncated']

    print(json.dumps(dict(sorted(counts.items())), indent=1))
    print('unorderable pairs excluded from the bank:', len(dropped), dropped[:5])
    if sample:
        pid, before, after = sample
        print('\n--- sample', pid)
        print('BEFORE:', before[:520])
        print('AFTER :', after[:520])

    if residual['slot_colour'] or residual['residue_or_truncated']:
        print('PURGE INCOMPLETE -- the judges still flag the text, refusing to write')
        return 1
    if not args.apply:
        print('\ndry run: nothing written. Add --apply to land it.')
        return 0

    for path, rec in changed_records.values():
        path.write_text(json.dumps(rec, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'rewrote {len(changed_records)} record files')

    # The selector reads the prompt bank, so the same rows have to change there too.
    excluded = set(dropped)
    for bank in sorted(root.glob('prompts/*.jsonl')):
        kept, removed, changed, missing = [], 0, 0, 0
        for line in bank.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row['pair_id'] in excluded:
                removed += 1
                continue
            entry = purged.get(row['pair_id'])
            if entry:
                new = entry[1]
                for field in FIELDS:
                    if row.get(field) != new.get(field):
                        row[field] = new[field]
                        changed += 1
                for sha in ('compiled_prompt_sha256', 'compiled_prompt_inference_sha256'):
                    row[sha] = new[sha]
                if 'text_purge' in new:
                    row['text_purge'] = new['text_purge']
            else:
                missing += 1
            kept.append(json.dumps(row, ensure_ascii=False))
        backup = bank.parent / (bank.name + '.bak_purge')
        if not backup.exists():                       # keep the first pre-purge copy
            backup.write_text(bank.read_text(encoding='utf-8'), encoding='utf-8')
        bank.write_text('\n'.join(kept) + '\n', encoding='utf-8')
        print(f'{bank.name}: {len(kept)} kept, {removed} unorderable removed, '
              f'{changed} field rewrites, {missing} untouched, backup {backup.name}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
