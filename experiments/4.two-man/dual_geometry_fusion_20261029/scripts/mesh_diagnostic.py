"""Re-evaluate one existing Multi-HMR mesh pair with a bounded 2D-driven shift."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from fusion import assign_people, project, refine_translation
from run_cached import SLOTS, NAMES, oracle_order, score, torso


def require_same_image(first, second):
    if first.shape != second.shape or not np.array_equal(first, second):
        raise ValueError('image pixels do not match')


def shift_mesh(mesh, shift):
    return {'vertices_cam': np.asarray(mesh['vertices_cam']) + np.asarray(shift),
            'faces': np.asarray(mesh['faces']).copy()}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project-root', type=Path, required=True)
    p.add_argument('--estimated', type=Path, required=True, help='workflow-v2 run root')
    p.add_argument('--official', type=Path, required=True, help='workflow-v2 run root')
    p.add_argument('--pair', type=Path, required=True, help='Hi4D pair folder')
    p.add_argument('--output', type=Path, required=True, help='new JSON path')
    args = p.parse_args()
    root = args.project_root.resolve()
    sys.path[:0] = [str(root), str(root / 'workflow-v2')]
    from src.pose_edit.geometry import smplx137_to_dwpose134
    from retarget.collision import mesh_collision, safe_contact_scale

    est = args.estimated / 'geometry/interaction'
    official = args.official / 'geometry/interaction'
    ep, gp = est / 'original.png', official / 'original.png'
    pair_meta = json.loads((args.pair / 'pair.json').read_text(encoding='utf8'))
    source_img = args.pair / pair_meta['B']['image']
    images = []
    for path in (ep, gp, source_img):
        with Image.open(path) as img:
            images.append(np.asarray(img.convert('RGB')))
    require_same_image(images[0], images[1])
    require_same_image(images[0], images[2])
    efit = json.loads((est / 'fit.json').read_text(encoding='utf8'))
    gfit = json.loads((official / 'fit.json').read_text(encoding='utf8'))
    epaths = [est / f'person_{i}.npz' for i in range(2)]
    gpaths = [official / f'person_{i}.npz' for i in range(2)]
    epeople = [load_arrays(x) for x in epaths]
    gpeople = [load_arrays(x) for x in gpaths]
    k = np.asarray(efit['camera']['K'], float)
    kg = np.asarray(gfit['camera']['K'], float)
    # 137->134 is an existing, tested semantic mapping, applied to camera XYZ.
    xyz = np.stack([smplx137_to_dwpose134(x['joints_137_cam'])[SLOTS] for x in epeople])
    pred = np.stack([project(x, k) for x in xyz])
    smpl = ['pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee', 'right_knee',
            'spine2', 'left_ankle', 'right_ankle', 'spine3', 'left_foot', 'right_foot',
            'neck', 'left_collar', 'right_collar', 'head', 'left_shoulder', 'right_shoulder',
            'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'left_hand', 'right_hand']
    indices = [smpl.index(n) for n in NAMES]
    gt_xyz = np.stack([x['joints_cam'][indices] for x in gpeople])
    gt = np.stack([project(x, kg) for x in gt_xyz])
    gt_order, costs = oracle_order(pred, gt)
    paths = [args.pair / x['file'] for x in sorted(pair_meta['B']['keypoints'], key=lambda x: x['slot'])]
    dwpose = [load_arrays(x) for x in paths]
    obs = np.stack([x['xy_native'][SLOTS] for x in dwpose])
    conf = np.stack([x['scores'][SLOTS] for x in dwpose])
    scale = max(float(np.mean([torso(x) for x in pred])), 1.)
    match, details = assign_people(pred, obs, conf, scale)
    shifts, refinements = [], []
    for person in range(2):
        if match is None:
            shifts.append(np.zeros(3)); refinements.append({'status': 'unchanged', 'reason': 'ambiguous_assignment'})
        else:
            updated, d = refine_translation(xyz[person], obs[match[person]], conf[match[person]], k, scale, .02)
            shifts.append(updated[0] - xyz[person, 0]); refinements.append(d)
    base_meshes = [{'vertices_cam': e['vertices_cam'], 'faces': e['faces']} for e in epeople]
    updated_meshes = [shift_mesh(base_meshes[i], shifts[i]) for i in range(2)]
    official_meshes = [{'vertices_cam': x['mesh_cam'], 'faces': x['faces']} for x in gpeople]
    base_collision = mesh_collision(*base_meshes)
    after_collision = mesh_collision(*updated_meshes)
    if base_collision['contacts_capped']:
        raise ValueError('baseline collision count is capped; cannot apply collision guard')
    collision_cache = {0.: base_collision, 1.: after_collision}
    def count_at(scale):
        if scale not in collision_cache:
            moved = [shift_mesh(base_meshes[i], shifts[i] * scale) for i in range(2)]
            collision_cache[scale] = mesh_collision(*moved)
        if collision_cache[scale]['contacts_capped']:
            return base_collision['triangle_contacts'] + 1
        return collision_cache[scale]['triangle_contacts']
    accepted_scale, collision_guard = safe_contact_scale(count_at)
    official_collision = mesh_collision(*official_meshes)
    uv_after = np.stack([project(xyz[i] + shifts[i], k) for i in range(2)])
    uv_guarded = np.stack([project(xyz[i] + shifts[i] * accepted_scale, k) for i in range(2)])
    before_scores = [score(pred[i], gt[gt_order[i]], max(torso(gt[gt_order[i]]), 1.)) for i in range(2)]
    after_scores = [score(uv_after[i], gt[gt_order[i]], max(torso(gt[gt_order[i]]), 1.)) for i in range(2)]
    guarded_scores = [score(uv_guarded[i], gt[gt_order[i]], max(torso(gt[gt_order[i]]), 1.)) for i in range(2)]
    all_inputs = [ep, gp, source_img, est/'fit.json', official/'fit.json', args.pair/'pair.json',
                  *epaths, *gpaths, *paths, official/'official_contact.npz',
                  args.estimated/'geometry/stage.json', args.official/'geometry/stage.json',
                  Path(__file__), Path(__file__).with_name('fusion.py'), Path(__file__).with_name('run_cached.py'),
                  root/'src/pose_edit/geometry.py', root/'workflow-v2/retarget/collision.py']
    result = {
        'description': 'retrospective single-frame geometry diagnostic; source image is a development example',
        'inputs_sha256': {str(x.resolve()): digest(x) for x in all_inputs},
        'camera': {'estimated_intrinsics': k.tolist(), 'official_intrinsics': kg.tolist(),
                   'note': 'estimated uses FOV 60; official uses calibrated Hi4D camera'},
        'ground_truth_person_assignment_oracle': gt_order, 'ground_truth_assignment_costs_px': costs,
        'dwpose_assignment': match, 'matching': details, 'refinement': refinements,
        'before': {'person_scores': before_scores, 'collision': base_collision},
        'after': {'person_scores': after_scores, 'collision': after_collision},
        'collision_guarded': {'person_scores': guarded_scores, 'guard': collision_guard,
                              'tested_scales': {str(key): val for key, val in collision_cache.items()}},
        'official': {'collision': official_collision, 'contact_count': gfit.get('official_contact_count'),
                     'topology': gfit.get('topology')},
        'limits': ['one development frame', 'SMPL and SMPL-X have different topologies',
                   'intersection counts are not penetration volumes',
                   'official contact vertex indices do not directly map to SMPL-X',
                   'estimated camera differs from calibrated camera'],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({k: result[k] for k in ('dwpose_assignment', 'refinement', 'before', 'after', 'collision_guarded', 'official')}, indent=2))


if __name__ == '__main__': main()
