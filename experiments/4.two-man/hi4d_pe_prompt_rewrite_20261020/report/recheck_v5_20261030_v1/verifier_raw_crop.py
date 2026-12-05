"""Compare one frame per sequence directly to official RGB and actor masks."""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path('/home/shangguanrz/project/pic-edit')
EXP = ROOT / 'experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
HERE = Path(__file__).resolve().parent
sequences = {}
for split in ('test', 'val', 'train'):
    for line in (ROOT / f'datasets/Hi4D_pilot_v1/final_manifests/pairs_1500_{split}.jsonl').read_text().splitlines():
        m = json.loads(line)
        sequences.setdefault(m['sequence_id'], m)
results = []
for seq, m in sorted(sequences.items()):
    raw = ROOT / 'datasets/Hi4D_pilot_v1/raw' / m['pair'] / m['action']
    meta_path = Path(m['target_pose_A_npy']).parents[2] / 'sequence_meta.json'
    meta = json.loads(meta_path.read_text())
    affine = np.asarray(meta['A_original_to_512'], dtype=np.float64)[:2]
    frame, cam = f"{int(m['source_frame_id']):06d}", str(m['camera_id'])
    rgb = cv2.imread(str(raw / f'images/{cam}/{frame}.jpg'))
    target_rgb = cv2.imread(m['source_rgb'])
    projected_rgb = cv2.warpAffine(rgb, affine, (512, 512), flags=cv2.INTER_LINEAR)
    masks, official = {}, {}
    for i, actor in enumerate(('A', 'B')):
        source = cv2.imread(str(raw / f'seg/img_seg_mask/{cam}/{i}/{frame}.png'), cv2.IMREAD_GRAYSCALE)
        official[actor] = cv2.warpAffine(source, affine, (512, 512), flags=cv2.INTER_NEAREST) > 10
        masks[actor] = cv2.imread(m[f'source_person_mask_{actor}'], cv2.IMREAD_GRAYSCALE) > 10
    def iou(a, b):
        return float(np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b)))
    scores = {a + '_to_' + b: iou(official[a], masks[b]) for a in ('A', 'B') for b in ('A', 'B')}
    results.append({'sequence_id': seq, 'source_frame': frame, 'mask_iou': scores,
                    'canonical_match_better_than_swapped': scores['A_to_A'] > scores['A_to_B'] and scores['B_to_B'] > scores['B_to_A'],
                    'rgb_max_abs_error': int(np.max(np.abs(projected_rgb.astype(int) - target_rgb.astype(int)))),
                    'rgb_mean_abs_error': float(np.mean(np.abs(projected_rgb.astype(int) - target_rgb.astype(int))))})
out = HERE / 'verifier_raw_crop.json'
if out.exists():
    raise FileExistsError(out)
out.write_text(json.dumps(results, indent=2) + '\n')
report = json.loads((HERE / 'verifier.json').read_text())
report['raw_crop_checks_one_source_per_sequence'] = results
(HERE / 'verifier.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
print(json.dumps({'sequences': len(results), 'canonical_mask_match': sum(r['canonical_match_better_than_swapped'] for r in results),
                  'min_canonical_iou': min(min(r['mask_iou']['A_to_A'], r['mask_iou']['B_to_B']) for r in results),
                  'max_rgb_mean_abs_error': max(r['rgb_mean_abs_error'] for r in results),
                  'exact_RGB_matches': sum(r['rgb_max_abs_error'] == 0 for r in results), 'examples': results[:2]}, indent=2))
