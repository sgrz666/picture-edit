"""Preflight & materialize blind image-only manifests. No labels in inference inputs."""
import hashlib
import io
import json
import math
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
HC = ROOT.parent/'HandCraft双人生成图与单手裁图畸形检测对照-20261226'
V3 = ROOT.parent/'双人纯视觉质量评分与指缝奖励V3离线实验-20261224'
V2 = ROOT.parent/'双人RL奖励机制V2六组离线评分实验-20261222'
PILOT = ('Task_002', 'Task_007')
MANIFEST_SHA = '55f4d82b62354c1e908e32cb8b46a6ccd1af2696d28155108c4e2ec89189cb7a'
REF_SHA = '3679d8fb9e9bc91a0c7ba400577f310067a9c92553268eb708dca6a8e2d286b4'
HC_SHA = '8fa7a64d136d9b9356a72ed2238fa4744833cb1dc6078fc395e39c2d664372e2'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(path, expected=None, text=False):
    data = Path(path).read_bytes()
    if text:
        data = data.replace(b'\r\n', b'\n')
    if expected:
        require(sha(data) == expected, f'SHA drift: {path}')
    return data


def write(path, obj):
    with path.open('x', encoding='utf-8', newline='\n') as f:
        print(json.dumps(obj, allow_nan=False, ensure_ascii=False, indent=2), file=f)


def image(path, digest):
    return Image.open(io.BytesIO(read(path, digest))).convert('RGB')


def expanded(b, size):
    x, y, u, v = b
    dx, dy = (u-x)/4, (v-y)/4
    return [max(0,math.floor(x-dx)),max(0,math.floor(y-dy)),
            min(size[0],math.ceil(u+dx)),min(size[1],math.ceil(v+dy))]


def prepare():
    src = json.loads(read(HC/'data/input_manifest.json', MANIFEST_SHA, True))
    ref = json.loads(read(V3/'data/v3_blind_visual_reference.json', REF_SHA, True))
    parts = {'pilot': [], 'rest': []}
    for task in src['tasks']:
        tid = task['task_id']
        for c in task['candidates']:
            cid = c['candidate_id']
            full = image(c['full_png_path'], c['full_png_sha256'])
            require(list(full.size) == c['full_wh'], 'size')
            hands = []
            for h in c['hands']:
                r = h['region_id']
                require(h['v3_label'] == ref['tasks'][tid]['finger_separation'][cid+'_'+r], 'label')
                roi = image(h['path'], h['png_sha256'])
                require(roi.tobytes() == full.crop(h['crop_xyxy']).tobytes(), 'crop')
                require(sha(roi.tobytes()) == h['rgb_sha256'], 'RGB')
                hands.append({k: h[k] for k in ['region_id','crop_xyxy','png_sha256','path','rgb_sha256']})
            require(len({h['region_id'] for h in hands}) == 4, 'slot count')
            parts['pilot' if tid in PILOT else 'rest'].append(
                dict(id=tid+'/'+cid,path=c['full_png_path'],png_sha256=c['full_png_sha256'],
                     wh=c['full_wh'],hands=hands))
    for phase, rows in parts.items():
        require(len(rows) == len(set(r['id'] for r in rows)) == (16 if phase == 'pilot' else 64), phase)
        dest = ROOT/'data'/f'{phase}.json'
        write(dest, rows)
        print(phase, len(rows), sha(dest.read_bytes()))


def batches(phase, views='ABC'):
    for c in json.loads((ROOT/'data'/f'{phase}.json').read_bytes()):
        full = image(c['path'], c['png_sha256'])
        def item(group, rid, box, im):
            return dict(id=c['id'], slot=rid, view=group, box=box, rgb=sha(im.tobytes())), im
        if 'A' in views:
            yield item('A', None, [0,0,*full.size], full)
        for h in c['hands']:
            b = h['crop_xyxy']
            rid = h['region_id']
            if 'B' in views:
                roi = image(h['path'], h['png_sha256'])
                require(sha(roi.tobytes()) == h['rgb_sha256'], 'RGB')
                yield item('B', rid, b, roi)
            if 'C' in views:
                b = expanded(b, full.size)
                yield item('C', rid, b, full.crop(b))


if __name__ == '__main__':
    prepare()
