#!/usr/bin/env python3
"""Read-only pixel support for all published guide PNGs versus official projected joints."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def statistics(points, distance):
    h, w = distance.shape
    points = np.asarray(points)
    inside = np.isfinite(points[:, :2]).all(1) & (points[:, 0] >= 0) & (points[:, 0] < w) & (points[:, 1] >= 0) & (points[:, 1] < h)
    pixels = np.rint(points[inside, :2]).astype(int)
    pixels[:, 0] = np.clip(pixels[:, 0], 0, w - 1)
    pixels[:, 1] = np.clip(pixels[:, 1], 0, h - 1)
    values = distance[pixels[:, 1], pixels[:, 0]]
    if len(values) == 0:
        raise ValueError('No in-frame points; not enough evidence')
    return {'in_frame_joints': len(values), 'mean_distance_px': float(values.mean()),
            'p95_distance_px': float(np.percentile(values, 95)), 'max_distance_px': float(values.max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError('Choose an unused audit output directory')
    args.out.mkdir(parents=True)
    records = []
    errors = []
    flagged = []
    for path in sorted((args.bank / 'person_cache').glob('*/*.json')):
        item = read(path)
        ref = item['sources']['png']
        npy_ref = item['sources']['npy']
        if sha(ref['path']) != ref['sha256'] or sha(npy_ref['path']) != npy_ref['sha256']:
            errors.append({'cache':str(path), 'error':'Source SHA differs'})
            continue
        with Image.open(ref['path']) as image:
            pixels = np.asarray(image.convert('RGB'))
        foreground = pixels.min(2) > 127
        if not foreground.any():
            errors.append({'cache':str(path), 'error':'No white guide pixels'})
            continue
        distance = cv2.distanceTransform((~foreground).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        projected = np.load(npy_ref['path'])
        measured = statistics(projected, distance)
        row = {'target_key':item['target_key'], 'identity':item['identity'], 'png':ref, 'npy':npy_ref, **measured}
        other_id = 'B' if item['identity'] == 'A' else 'A'
        other_path = path.with_name(path.name.rsplit('__',1)[0]+'__'+other_id+'.json')
        other = read(other_path)
        row['other_actor_support'] = statistics(np.load(other['sources']['npy']['path']), distance)
        # This is a broad geometry support gate, not an exact renderer equivalence test.
        row['support_passed'] = measured['p95_distance_px'] <= 5 and measured['mean_distance_px'] <= 2
        if not row['support_passed']:
            flagged.append(row)
        records.append(row)
    with (args.out / 'checked_guides.jsonl').open('x',encoding='utf-8') as stream:
        for row in records:
            stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    report = {'schema':'hi4d_projected_guide_pixel_support_v1', 'bank':str(args.bank),
              'person_guides_checked':len(records), 'source_errors':errors, 'flagged_guides':len(flagged),
              'flagged_examples':flagged[:30], 'support_passed':sum(r['support_passed'] for r in records),
              'max_mean_distance_px':max((r['mean_distance_px'] for r in records),default=None),
              'max_p95_distance_px':max((r['p95_distance_px'] for r in records),default=None),
              'thresholds':{'mean_px':2,'p95_px':5,'white_pixel_min_rgb':127},
              'scope':'In-frame SMPL24 joints supported by expected original guide pixels; not identity recognition from RGB or a full line-rendering comparison'}
    with (args.out/'summary.json').open('x',encoding='utf-8') as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2)
        stream.write('\n')
    print(json.dumps({k:v for k,v in report.items() if k!='flagged_examples'},ensure_ascii=False))
    return 1 if errors or flagged else 0


if __name__ == '__main__':
    raise SystemExit(main())
