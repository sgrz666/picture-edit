"""CPU-only retrospective experiment using existing, hash-verified Hi4D fits."""
import argparse
import hashlib
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from fusion import assign_people, project, refine_translation

SLOTS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
NAMES = ['right_shoulder', 'right_elbow', 'right_wrist', 'left_shoulder', 'left_elbow',
         'left_wrist', 'right_hip', 'right_knee', 'right_ankle', 'left_hip', 'left_knee', 'left_ankle']
DEV = {'dance', 'hug', 'pose'}
LIMITS = [0., .02, .04, .08]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda: f.read(1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def torso(p):
    return float(np.linalg.norm((p[0] + p[3] - p[6] - p[9]) / 2))


def score(p, gt, scale):
    dist = np.linalg.norm(p - gt, axis=-1)
    valid = np.isfinite(dist)
    if not valid.any():
        return None
    return {'mean_px': float(dist[valid].mean()), 'pck_0_2': float((dist[valid] / scale < .2).mean()),
            'joints': int(valid.sum())}


def oracle_order(pred, gt):
    costs = [sum(np.mean(np.linalg.norm(pred[i] - gt[j], axis=1)) for i, j in enumerate(order))
             for order in [(0, 1), (1, 0)]]
    return list(((0, 1), (1, 0))[int(np.argmin(costs))]), costs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--project-root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    root = args.project_root.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    pairs = root / 'workflow-multiple/pairs'
    fits = root / 'workflow-multiple/fits'
    manifest = json.loads((fits / 'fit_manifest.json').read_text())
    records = {x['name']: x for x in manifest['records']}
    # Official SMPL order is verified in the existing Hi4D workflow.
    smpl_names = ['pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee', 'right_knee',
                  'spine2', 'left_ankle', 'right_ankle', 'spine3', 'left_foot', 'right_foot',
                  'neck', 'left_collar', 'right_collar', 'head', 'left_shoulder', 'right_shoulder',
                  'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'left_hand', 'right_hand']
    gt_index = [smpl_names.index(name) for name in NAMES]
    samples, seen = [], set()
    for folder in sorted(pairs.iterdir()):
        if not (folder / 'pair.json').is_file() or folder.name not in records:
            continue
        started = time.perf_counter()
        pair = json.loads((folder / 'pair.json').read_text())
        action = pair['manifest']['target_action']
        group = next((x for x in ('backhug', 'dance', 'hug', 'pose', 'taichi', 'yoga') if action.startswith(x)), None)
        if group is None:
            continue
        img = folder / pair['B']['image']
        image_hash = sha(img)
        if image_hash in seen:
            continue
        seen.add(image_hash)
        fit_rec = records[folder.name]
        if fit_rec.get('failure') or fit_rec.get('image_sha256') != image_hash:
            raise ValueError(f'fit cache mismatch: {folder.name}')
        fit_path = fits / fit_rec['npz']
        with np.load(fit_path, allow_pickle=True) as fit:
            names = [str(x) for x in fit['joint_names']]
            ids = [names.index(x) for x in NAMES]
            xyz = np.asarray(fit['j3d'], float)[:, ids]
            fit_k = np.asarray(fit['K_native'], float)
            cached_uv = np.asarray(fit['j2d_native'], float)[:, ids]
        if xyz.shape != (2, 12, 3):
            raise ValueError(f'fit not two people: {folder.name}')
        camera_path, smpl_path = Path(pair['B']['camera_original']), Path(pair['B']['smpl_original'])
        with np.load(camera_path, allow_pickle=True) as camera:
            ci = list(camera['ids']).index(int(pair['manifest']['camera_id']))
            k = np.asarray(camera['intrinsics'][ci], float)
            extr = np.asarray(camera['extrinsics'][ci], float)
        if not np.allclose(fit_k, k, atol=1):
            raise ValueError(f'intrinsics mismatch: {folder.name}')
        if np.max(np.abs(np.stack([project(p, fit_k) for p in xyz]) - cached_uv)) > 1:
            raise ValueError(f'cache projection mismatch: {folder.name}')
        with np.load(smpl_path, allow_pickle=True) as official:
            joints = np.asarray(official['joints_3d'], float)
            contacts = np.asarray(official['contact']) if 'contact' in official else None
        gt_xyz = joints[:, gt_index] @ extr[:, :3].T + extr[:, 3]
        gt_pelvis = joints[:, 0] @ extr[:, :3].T + extr[:, 3]
        gt_uv = np.stack([project(p, k) for p in gt_xyz])
        order, gt_costs = oracle_order(cached_uv, gt_uv)
        obs, confidence, obs_paths = [], [], []
        for item in sorted(pair['B']['keypoints'], key=lambda x: x['slot']):
            path = folder / item['file']
            with np.load(path, allow_pickle=False) as a:
                obs.append(np.asarray(a['xy_native'], float)[SLOTS])
                confidence.append(np.asarray(a['scores'], float)[SLOTS])
            obs_paths.append(path)
        obs, confidence = np.asarray(obs), np.asarray(confidence)
        scales = [torso(cached_uv[p]) for p in range(2)]
        scale = max(float(np.mean(scales)), 1.)
        match, match_detail = assign_people(cached_uv, obs, confidence, scale)
        attempts = {}
        for limit in LIMITS:
            refined, diag = xyz.copy(), []
            for p in range(2):
                if match is None:
                    diag.append({'status': 'unchanged', 'reason': 'ambiguous_assignment'})
                else:
                    refined[p], d = refine_translation(xyz[p], obs[match[p]], confidence[match[p]], k, scale, limit)
                    diag.append(d)
            uv = np.stack([project(p, k) for p in refined])
            per_person = [score(uv[p], gt_uv[order[p]], max(torso(gt_uv[order[p]]), 1.)) for p in range(2)]
            attempts[str(limit)] = {'persons': per_person, 'mean_px': float(np.mean([x['mean_px'] for x in per_person])),
                                    'diagnostics': diag, 'uv': uv.tolist()}
        dw_scores = []
        if match is not None:
            for p in range(2):
                visible = np.where((confidence[match[p]] >= .5)[:, None], obs[match[p]], np.nan)
                dw_scores.append(score(visible, gt_uv[order[p]], max(torso(gt_uv[order[p]]), 1.)))
        fit_pelvis = np.asarray(np.load(fit_path, allow_pickle=True)['j3d'], float)[:, names.index('pelvis')]
        root_errors = [float(np.mean(np.linalg.norm((xyz[p] - fit_pelvis[p]) -
                       (gt_xyz[order[p]] - gt_pelvis[order[p]]), axis=1))) for p in range(2)]
        item = {'name': folder.name, 'action': action, 'split': 'dev' if group in DEV else 'holdout',
                'paths_sha256': {str(p): sha(p) for p in [img, folder/'pair.json', fit_path, camera_path, smpl_path, *obs_paths]},
                'image_sha256': image_hash, 'matching': match_detail, 'observation_assignment': match,
                'gt_assignment_oracle': order, 'gt_assignment_costs_px': gt_costs,
                'root_aligned_mpjpe_m': root_errors,
                'relative_pelvis_vector_error_m': float(np.linalg.norm((fit_pelvis[1]-fit_pelvis[0])-(gt_pelvis[order[1]]-gt_pelvis[order[0]]))),
                'dwpose_vs_official': dw_scores, 'attempts': attempts, 'official_contact_nonzero': int(np.count_nonzero(contacts)) if contacts is not None else None,
                'collision': 'unavailable: cached fit has no mesh', 'elapsed_seconds': time.perf_counter()-started,
                'gt_uv': gt_uv[order].tolist(), 'dwpose_uv': obs.tolist()}
        samples.append(item)
    if not samples:
        raise RuntimeError('no verified cached samples')
    dev = [x for x in samples if x['split'] == 'dev']
    if not dev or not any(x['split'] == 'holdout' for x in samples):
        raise RuntimeError('both development and held-out samples are required')
    dev_mean = {str(v): float(np.mean([x['attempts'][str(v)]['mean_px'] for x in dev])) for v in LIMITS}
    chosen = min(LIMITS, key=lambda x: dev_mean[str(x)])
    for x in samples:
        x['selected_limit_m'] = chosen
        image_path = next(Path(p) for p in x['paths_sha256'] if p.endswith('B_target.png'))
        with Image.open(image_path) as original:
            image = original.convert('RGB')
        draw = ImageDraw.Draw(image)
        for key, color in [('gt_uv', 'lime'), ('dwpose_uv', 'cyan')]:
            for person in x[key]:
                for px, py in person:
                    if np.isfinite([px, py]).all(): draw.ellipse((px-3, py-3, px+3, py+3), fill=color)
        for person in x['attempts'][str(chosen)]['uv']:
            for px, py in person:
                if np.isfinite([px, py]).all(): draw.ellipse((px-2, py-2, px+2, py+2), fill='red')
        image.save(out / f"{x['name']}_overlay.png")
    summary = {'method': 'cached Multi-HMR plus constrained translation from DWPose',
               'selection_dev_mean_px': dev_mean, 'selected_max_translation_m': chosen,
               'counts': {s: sum(x['split'] == s for x in samples) for s in ('dev', 'holdout')},
               'split_mean_px': {s: {'baseline': float(np.mean([x['attempts']['0.0']['mean_px'] for x in samples if x['split'] == s])),
                                     'selected': float(np.mean([x['attempts'][str(chosen)]['mean_px'] for x in samples if x['split'] == s]))}
                                 for s in ('dev', 'holdout')},
               'samples': samples}
    (out / 'results.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'samples'}, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
