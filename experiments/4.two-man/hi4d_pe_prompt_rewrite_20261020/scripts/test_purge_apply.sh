#!/bin/bash
# Validate purge --apply against an isolated COPY of the v3 tree (never the real bank).
set -u
ROOT=/home/shangguanrz/project/pic-edit
D="$ROOT/experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020"
V3="$D/v3_plan_a"
T=/tmp/v3_purge_test
PY="$HOME/nihaochen/envs/qwen21/bin/python"
[ -x "$PY" ] || PY=python3

rm -rf "$T"; mkdir -p "$T"
cp -r "$V3/records" "$T/records"
mkdir -p "$T/prompts"; cp "$V3"/prompts/*.jsonl "$T/prompts/"
echo "copy: $(ls $T/records/*/*.json | wc -l) records, $(ls $T/prompts/*.jsonl | wc -l) banks"
sha_before=$(find "$T" -name '*.json' -o -name '*.jsonl' | sort | xargs cat | sha1sum)
imgs_before=$(find "$T" \( -name '*.png' -o -name '*.jpg' \) | wc -l)

cd "$ROOT" || exit 1
"$PY" "$D/scripts/purge_v3_text_defects.py" --exp-dir "$T" --apply
echo "APPLY_EXIT=$?"

echo "--- re-check the copy with the shipped judges"
"$PY" - "$T" <<'PY'
import json, glob, sys, collections
sys.path.insert(0, '/home/shangguanrz/project/pic-edit')
from src.pose_control.qwen21_full.native_v5 import person_order as po
root = sys.argv[1]
recs = [json.load(open(f)) for f in glob.glob(root + '/records/*/*.json')]
bank = [json.loads(l) for f in glob.glob(root + '/prompts/*.jsonl')
        for l in open(f) if l.strip()]
c = collections.Counter()
for r in recs:
    t = r.get('compiled_prompt_inference') or ''
    c['rec_slot_colour'] += len(po.slot_colour_claims(t))
    c['rec_hard'] += len(po.verify_condition(t, {
        'slot0_identity': r['left_actor'], 'slot1_identity': r['right_actor'],
        'evidence': r['source_order']}))
    c['rec_purged_flag'] += bool(r.get('text_purge'))
    import hashlib
    if 'compiled_prompt_inference' in (r.get('text_purge') or {}).get('fields', []):
        c['rec_sha_ok'] += (r['compiled_prompt_inference_sha256'] ==
                            hashlib.sha256(t.encode()).hexdigest())
for f in ['test.jsonl']:
    rows = [json.loads(l) for l in open(root + '/prompts/' + f)]
    for r in rows:
        c['bank_' + f] += 1
        c['bank_slot_colour'] += len(po.slot_colour_claims(r.get('compiled_prompt_inference') or ''))
        c['bank_unorderable'] += bool((r.get('source_order') or {}).get('resolvable') is False
                                      or r.get('side_ambiguous'))
print(dict(sorted(c.items())))
PY
echo "images touched (must be 0 new): before=$imgs_before after=$(find "$T" \( -name '*.png' -o -name '*.jpg' \) | wc -l)"
echo "content sha after: $(find "$T" -name '*.json' -o -name '*.jsonl' | sort | xargs cat | sha1sum)"
echo "sha before: $sha_before"
