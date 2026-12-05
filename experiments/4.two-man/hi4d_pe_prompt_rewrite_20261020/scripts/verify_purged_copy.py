import json, glob, sys, collections, hashlib
from pathlib import Path
sys.path.insert(0, '/home/shangguanrz/project/pic-edit')
from src.pose_control.qwen21_full.native_v5 import person_order as po

root = sys.argv[1]
pristine = Path(sys.argv[2]) / 'records'      # the real tree, for the raw-output comparison
c = collections.Counter()
for f in glob.glob(root + '/records/*/*.json'):
    r = json.load(open(f))
    t = r.get('compiled_prompt_inference') or ''
    order = r.get('source_order') or {}
    c['records'] += 1
    c['rec_slot_colour'] += len(po.slot_colour_claims(t))
    c['rec_slot_colour_all_fields'] += sum(len(po.slot_colour_claims(r.get(k) or ''))
                                           for k in ('compiled_prompt',
                                                     'compiled_prompt_training'))
    c['rec_purged_flag'] += bool(r.get('text_purge'))
    if r.get('text_purge'):
        c['rec_sha_ok'] += (r['compiled_prompt_inference_sha256']
                            == hashlib.sha256(t.encode()).hexdigest())
        # `rewritten_prompt` is the raw model output and must survive untouched, so that the
        # purge stays auditable against what the model actually said.
        original = json.load(open(pristine / Path(f).parent.name / Path(f).name))
        c['rec_raw_output_changed'] += (r.get('rewritten_prompt')
                                        != original.get('rewritten_prompt'))
    if order.get('resolvable') and order.get('left_actor'):
        c['hard'] += len(po.verify_condition(t, {
            'slot0_identity': r['left_actor'], 'slot1_identity': r['right_actor'],
            'evidence': order}))
    else:
        c['records_unorderable'] += 1

for f in glob.glob(root + '/prompts/*.jsonl'):
    rows = [json.loads(l) for l in open(f) if l.strip()]
    c['bank_rows_' + f.split('/')[-1]] = len(rows)
    for r in rows:
        c['bank_slot_colour'] += len(po.slot_colour_claims(
            r.get('compiled_prompt_inference') or ''))
        if not (r.get('source_order') or {}).get('resolvable') or r.get('side_ambiguous'):
            c['bank_unorderable_leaked'] += 1
print(json.dumps(dict(sorted(c.items())), indent=1))
