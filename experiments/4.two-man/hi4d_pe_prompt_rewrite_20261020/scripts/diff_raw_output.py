import json, sys, difflib
from pathlib import Path

D = Path('/home/shangguanrz/project/pic-edit/experiments/4.two-man'
         '/hi4d_pe_prompt_rewrite_20261020/v3_plan_a')
copy = Path('/tmp/v3_purge_test/records')
shown = 0
changed = 0
for f in sorted(copy.glob('*/*.json')):
    r = json.load(open(f))
    if not r.get('text_purge'):
        continue
    live_path = D / 'records' / f.parent.name / f.name
    if not live_path.exists():
        print('MISSING in live tree:', live_path)
        continue
    o = json.load(open(live_path))
    if r.get('rewritten_prompt') == o.get('rewritten_prompt'):
        continue
    changed += 1
    if shown < 2:
        shown += 1
        print('=== PAIR', r['pair_id'], 'live mtime', live_path.stat().st_mtime)
        a, b = o.get('rewritten_prompt') or '', r.get('rewritten_prompt') or ''
        print('   live len', len(a), '| copy len', len(b))
        print('   live head:', a[:120])
        print('   copy head:', b[:120])
        for token in list(difflib.unified_diff(a.split(), b.split(), lineterm=''))[:8]:
            print('   diff:', token[:150])
        # is the difference only that the live tree was rewritten after the copy?
        print('   live compiled == copy compiled?',
              o.get('compiled_prompt_inference') == r.get('compiled_prompt_inference'))
print('rewritten_prompt differs for', changed, 'purged records')
print('sample live file keys:', list(json.load(open(sorted((D/'records'/'test').glob('*.json'))[0])).keys())[:4])
