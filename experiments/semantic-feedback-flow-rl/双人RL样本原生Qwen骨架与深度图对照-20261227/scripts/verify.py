"""Audit the eight generated PNGs and their unpadded RGB inputs on sg."""
import json, sys, hashlib
from pathlib import Path
from PIL import Image

out = Path(sys.argv[1])
records = []
for key in ('1291','1410'):
    d = out/key
    info = json.loads((d/'case.json').read_text())
    manifest = json.loads(Path(info['files']['source']).with_name('manifest.json').read_text())
    pair = manifest['provenance']['pair']
    assert pair['pair_id'] == info['group']
    for k in ('source','target'):
        raw = Image.open(pair[k+'_rgb_path']).convert('RGB')
        cached = Image.open(info['files'][k]).convert('RGB').crop(info['rect'])
        assert cached.size == raw.size and cached.tobytes() == raw.tobytes()
    assert hashlib.sha256((d/'depth.png').read_bytes()).hexdigest() == info['depth_sha']
    for seed in (20261214,20261215):
        for arm in ('1_骨架','2_深度'):
            path = d/f'{arm}_{seed}.png'
            with Image.open(path) as im:
                assert im.format=='PNG' and im.mode=='RGB' and im.size==raw.size
                records.append(dict(case=key, file=path.name, size=im.size,
                                    rgb_sha256=hashlib.sha256(im.tobytes()).hexdigest(),
                                    prompt_sha256=hashlib.sha256(info['prompt'].encode()).hexdigest()))
assert len(set(r['rgb_sha256'] for r in records))==8
with (out/'verified.json').open('x') as f:
    json.dump(records,f,ensure_ascii=False,indent=2)
