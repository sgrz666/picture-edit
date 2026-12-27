"""Validate log provenance, outputs and paired-score counts. Run in experiment root."""
from pathlib import Path
from hashlib import sha256
import json
import re
import sys
from PIL import Image

root=Path(__file__).resolve().parents[1]
run=root/'output'/sys.argv[1]
log=(root/'logs'/sys.argv[2]).read_text()
cases=json.loads((root/'data/plan.json').read_text())
rows=json.loads((run/'scores.json').read_text())['results']
assert len(cases)==5 and len(rows)==24
assert sum(1 for l in log.splitlines() if '40/40' in l)>=16
hashes=re.findall(r'^[0-9a-f]{64}$',log,re.M)
assert len(set(hashes))==len(hashes)==16
for case in cases:
    info=json.loads((root/'data'/case/'case.json').read_text())
    assert info['background_nonzero']==0 and info['max_diff_mm']<=1
    assert info['prompt'].count('<image2>')>=1 and '<image3>' not in info['prompt']
    for key,digest in info['hashes'].items():
        assert sha256((root/'data'/case/f'{key}.png').read_bytes()).hexdigest()==digest
    for seed in [20261214,20261215]:
        for arm in ['1_骨架','2_网格深度']+(['3_全景深度'] if info['reuse'] else []):
            img=run/case/f'{arm}_{seed}.png'
            rec,=[r for r in rows if r['case']==case and r['image']==img.name]
            assert rec['sha256']==sha256(img.read_bytes()).hexdigest()
            assert (rec['sha256'] in hashes)==(arm=='2_网格深度' or not info['reuse'])
            with Image.open(img) as im:
                assert im.size==tuple(info['rect'][2:]) and im.format=='PNG'
                im.load()
    for arm in ('1_','2_','3_'):
        subset=[r for r in rows if r['case']==case and r['image'].startswith(arm)]
        if subset:
            print(case,arm,sum(r['hits02'] for r in subset),sum(r['target'] for r in subset),
                  round(sum(r['bg_mae'] for r in subset)/2,2),[r['people'] for r in subset])
