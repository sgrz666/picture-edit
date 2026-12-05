import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, '/home/shangguanrz/project/pic-edit')
LIVE = Path('/data/shangguanrz/pic-edit-experiments/qwen21_hi4d_dual/hi4d-fixedpair-v5_20261025_v1')
REPO = Path('/home/shangguanrz/project/pic-edit')
PID = 'train_pair12_highfive12_cam4_000011_000082'

manifest_row = None
for line in (REPO / 'datasets/Hi4D_pilot_v1/final_manifests/pairs_1500_train.jsonl'
             ).read_text(encoding='utf-8').splitlines():
    r = json.loads(line)
    if (str(r['pair']) == 'pair12' and r['action'] == 'highfive12' and str(r['camera_id']) == '4'
            and r['source_frame_id'] == 11 and r['target_frame_id'] == 82):
        manifest_row = r
        break
print('manifest row found:', manifest_row is not None)

dual_row = None
for line in (LIVE / 'data/geometry_v3_v3/pairs.jsonl').read_text(encoding='utf-8').splitlines():
    r = json.loads(line)
    if r['pair_id'] == PID:
        dual_row = r
        break
print('dual row found:', dual_row is not None)


def stat(path, label):
    p = path['path'] if isinstance(path, dict) else path
    a = np.asarray(Image.open(str(p)).convert('L'))
    ys, xs = np.nonzero(a > 10)
    print(f'  {label}: file={Path(str(p)).as_posix()[-58:]} array={a.shape[1]}x{a.shape[0]} '
          f'ink_x={xs.min() if xs.size else None}..{xs.max() if xs.size else None} '
          f'cx={xs.mean() if xs.size else None:.1f}')
    return a.shape[1], (float(xs.mean()) if xs.size else None)


print('MANIFEST masks:')
mw, mx = None, None
for key in ('source_person_mask_A', 'source_person_mask_B'):
    w, cx = stat(manifest_row[key], key)
    if mw is None:
        mw, ax = w, cx
    else:
        bx = cx
print('V41/geometry masks:')
for i, m in enumerate(dual_row['source_masks']):
    stat(m, f'source_masks[{i}]')

print('\nmanifest gap =', round(abs(ax - bx), 1), 'on width', mw)
