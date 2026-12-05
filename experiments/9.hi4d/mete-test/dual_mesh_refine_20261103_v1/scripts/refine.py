from __future__ import annotations
from pathlib import Path
import numpy as np
from common import BODY_NAMES, SMPL_IDS, finite, project
from body import apply_frozen_delta

ARM_BODY_POSE_INDICES = [15, 16, 17, 18, 19, 20]
ARM_BODY12_INDICES = [0, 1, 2, 3, 4, 5]


def segment_distance(point, a, b):
    direction = b - a
    denominator = float(direction @ direction)
    t = 0. if denominator == 0 else np.clip(float((point - a) @ direction) / denominator, 0., 1.)
    return float(np.linalg.norm(point - (a + t * direction)))


def predicted_occlusion(person, other, k, person_scale, config):
    own = project(finite(person['j3d'])[SMPL_IDS], k)
    other_points = project(finite(other['j3d'])[SMPL_IDS], k)
    if person['j3d'][0, 2] <= other['j3d'][0, 2] + config['occlusion_depth_margin_m']:
        return np.zeros(12, bool)
    segments = [(0, 2), (1, 3), (2, 4), (3, 5), (6, 8), (7, 9), (8, 10), (9, 11), (6, 7)]
    result = np.zeros(12, bool)
    for joint in range(12):
        distance = min(segment_distance(own[joint], other_points[a], other_points[b]) for a, b in segments)
        result[joint] = distance < config['occlusion_segment_distance'] * person_scale
    return result


def build_gates(candidates, observations, k, image_size, config):
    if len(candidates) != 2 or len(observations) != 2:
        raise ValueError('Visibility gates require two selected people and two aligned observation slots')
    width, height = map(int, image_size)
    xy = np.zeros((2, 12, 2)); scores = np.zeros((2, 12)); valid = np.zeros((2, 12), bool)
    scales = np.ones(2); reasons = {}
    for person in range(2):
        observation = observations[person]
        if observation is None:
            reasons[str(person)] = ['missing_observation']
            continue
        if tuple(observation['joint_names']) != tuple(BODY_NAMES):
            raise ValueError('Observation body-12 order mismatch')
        xy[person] = finite(observation['xy'], (12, 2))
        scores[person] = finite(observation['scores'], (12,))
        box = finite(observation['bbox'], (4,)); scales[person] = np.linalg.norm(box[2:] - box[:2])
        if scales[person] <= 0:
            raise ValueError('Degenerate observation box')
        predicted = project(finite(candidates[person]['j3d'])[SMPL_IDS], k)
        own_error = np.linalg.norm(predicted - xy[person], axis=1) / scales[person]
        inside = ((xy[person, :, 0] >= config['border_px']) & (xy[person, :, 0] < width - config['border_px']) &
                  (xy[person, :, 1] >= config['border_px']) & (xy[person, :, 1] < height - config['border_px']))
        valid[person] = (scores[person] >= config['confidence']) & inside & (own_error <= config['maximum_projection_cost'])
        other = observations[1 - person]
        if other is not None:
            other_xy = finite(other['xy'], (12, 2))
            other_error = np.linalg.norm(predicted - other_xy, axis=1) / scales[person]
            ambiguous = other_error + config['ownership_margin'] < own_error
            valid[person, ambiguous] = False
        occluded = predicted_occlusion(candidates[person], candidates[1 - person], k, scales[person], config)
        valid[person, occluded] = False
        reasons[str(person)] = {'low_confidence': np.flatnonzero(scores[person] < config['confidence']).tolist(),
                                'outside_or_border': np.flatnonzero(~inside).tolist(),
                                'projection_or_ownership': np.flatnonzero(own_error > config['maximum_projection_cost']).tolist(),
                                'predicted_other_mesh_occlusion_proxy': np.flatnonzero(occluded).tolist()}
    freeze_body = np.zeros((2, 63), bool)
    for person in range(2):
        if observations[person] is None or not valid[person, ARM_BODY12_INDICES].all():
            freeze_body[person, ARM_BODY_POSE_INDICES] = True
    return {'xy': xy, 'scores': scores, 'valid': valid, 'scales': scales,
            'freeze_body': freeze_body, 'reasons': reasons,
            'counts': {'valid_joints': int(valid.sum()), 'possible_joints': 24},
            'visibility_semantics': 'Sapiens confidence and predicted-geometry proxy, not anatomical GT visibility'}


def visible_reprojection(joints, gates, k):
    import torch
    k = torch.as_tensor(k, dtype=joints.dtype, device=joints.device)
    values = []
    for person in range(2):
        mask = torch.as_tensor(gates['valid'][person], device=joints.device)
        if not mask.any():
            continue
        scale = torch.as_tensor(gates['scales'][person], dtype=joints.dtype, device=joints.device)
        target = torch.as_tensor(gates['xy'][person], dtype=joints.dtype, device=joints.device)
        confidence = torch.as_tensor(gates['scores'][person], dtype=joints.dtype, device=joints.device)
        xyz = joints[person][SMPL_IDS]
        uv = (xyz[:, :2] / xyz[:, 2:]) @ k[:2, :2].T + k[:2, 2]
        errors = torch.linalg.vector_norm(uv - target, dim=1) / scale
        values.append((errors * confidence)[mask])
    return torch.cat(values) if values else None


def acceptable(row, initial, config):
    if not all(row.get(key, False) for key in ('finite', 'positive_depth', 'frozen_unchanged')):
        return False
    if row['mean_positive_depth_m'] >= initial['mean_positive_depth_m'] - config['penetration_epsilon_m']:
        return False
    if initial['visible_reprojection'] is not None:
        if row['visible_reprojection'] is None or row['visible_reprojection'] > initial['visible_reprojection'] + config['reprojection_tolerance']:
            return False
    return (row['translation_drift_m'] <= config['max_translation_drift_m'] and
            row['root_drift_rad'] <= config['max_root_drift_rad'] and
            row['body_joint_drift_rad_max'] <= config['max_body_joint_drift_rad'])


def choose_export(rows, initial, config, iteration_rows):
    feasible = [(row['mean_positive_depth_m'], iteration, index)
                for index, (row, iteration) in enumerate(zip(rows, iteration_rows))
                if acceptable(row, initial, config)]
    if not feasible:
        return {'selected_iteration': -1, 'selected_row_index': -1,
                'export_reason': 'no_improving_iterate', 'feasible_iterate_count': 0}
    _, iteration, index = min(feasible)
    return {'selected_iteration': iteration, 'selected_row_index': index,
            'export_reason': 'best_feasible_penetration', 'feasible_iterate_count': len(feasible)}


def refine_frame(model, candidates, gates, k_native, arm, config, initial_params=None):
    import torch
    from collision import bidirectional_collision, semi_implicit_penetration
    if arm not in ('reproj-only', 'collision-only', 'joint-full'):
        raise ValueError('refine_frame expects an optimizing arm')
    params_initial = [model.tensors(item) for item in ([model.initial_parameters(person) for person in candidates]
                                                       if initial_params is None else initial_params)]
    k = torch.as_tensor(k_native, dtype=torch.float32, device=model.device)
    root0 = torch.stack([item['global_orient'][0] for item in params_initial])
    body0 = torch.stack([item['body_pose'][0] for item in params_initial])
    transl0 = torch.stack([item['transl'][0] for item in params_initial])
    root_delta = torch.zeros_like(root0, requires_grad=True)
    body_delta = torch.zeros_like(body0, requires_grad=True)
    transl_delta = torch.zeros_like(transl0, requires_grad=True)
    optimizer = torch.optim.Adam([root_delta, body_delta, transl_delta], lr=config['learning_rate'])
    freeze = torch.as_tensor(gates['freeze_body'], device=model.device)
    history, snapshots = [], []

    def current(graph=True):
        context = torch.enable_grad() if graph else torch.no_grad()
        with context:
            params = []
            for person, initial in enumerate(params_initial):
                item = dict(initial)
                item['global_orient'] = root0[person] + root_delta[person]
                item['body_pose'] = body0[person] + body_delta[person] * (~freeze[person]).to(body0.dtype)
                item['transl'] = transl0[person] + transl_delta[person]
                params.append(model.tensors(item))
            outputs = [model.forward(item) for item in params]
        return params, torch.stack([x[0] for x in outputs]), torch.stack([x[1] for x in outputs])

    def diagnostic():
        params, vertices, joints = current(graph=False)
        numpy_vertices = vertices.detach().cpu().numpy()
        queries, penetration = bidirectional_collision(numpy_vertices, model.faces, config['max_dist_m'])
        visible = visible_reprojection(joints, gates, k)
        with torch.no_grad():
            root_drift = torch.linalg.vector_norm(root_delta, dim=1).max()
            body_drift = torch.linalg.vector_norm(
                (body_delta * (~freeze).to(body0.dtype)).reshape(2, 21, 3), dim=2).max()
            transl_drift = torch.linalg.vector_norm(transl_delta, dim=1).max()
        return params, vertices, joints, queries, {**penetration,
                'visible_reprojection': float(visible.mean()) if visible is not None else None,
                'finite': bool(torch.isfinite(vertices).all() and torch.isfinite(joints).all()),
                'positive_depth': bool((vertices[..., 2] > 0).all()),
                'frozen_unchanged': bool(torch.equal(body_delta * freeze.to(body0.dtype), torch.zeros_like(body_delta))),
                'translation_drift_m': float(transl_drift), 'root_drift_rad': float(root_drift),
                'body_joint_drift_rad_max': float(body_drift)}

    _, _, _, _, initial = diagnostic()
    for iteration in range(config['steps']):
        optimizer.zero_grad(set_to_none=True)
        params, vertices, joints = current()
        visible = visible_reprojection(joints, gates, k)
        delta = config['huber_delta']
        reproj = vertices.sum() * 0. if visible is None else (
            delta ** 2 * (torch.sqrt(1. + (visible / delta) ** 2) - 1.)).mean()
        numpy_vertices = vertices.detach().cpu().numpy()
        queries, penetration = bidirectional_collision(numpy_vertices, model.faces, config['max_dist_m'])
        collision_loss = .5 * (semi_implicit_penetration(vertices[0], vertices[1], model.faces, queries[0]) +
                               semi_implicit_penetration(vertices[1], vertices[0], model.faces, queries[1]))
        pose_reg = (body_delta ** 2).mean()
        root_reg = (root_delta ** 2).mean()
        transl_reg = (transl_delta ** 2).mean()
        use_reproj = arm in ('reproj-only', 'joint-full')
        use_collision = arm in ('collision-only', 'joint-full')
        loss = (config['reproj_weight'] * reproj * use_reproj +
                config['pose_reg_weight'] * pose_reg + config['root_reg_weight'] * root_reg +
                config['transl_reg_weight'] * transl_reg +
                config['collision_weight'] * collision_loss * use_collision)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Non-finite loss at iteration {iteration}')
        loss.backward()
        with torch.no_grad():
            body_delta.grad.mul_((~freeze).to(body0.dtype))
        optimizer.step()
        _, _, _, _, row = diagnostic()
        row.update(iteration=iteration, total_loss=float(loss.detach()),
                   reprojection_loss=float(reproj.detach()), collision_loss=float(collision_loss.detach()),
                   pose_regularization=float(pose_reg.detach()), root_regularization=float(root_reg.detach()),
                   translation_regularization=float(transl_reg.detach()))
        history.append(row)
        snapshots.append([{key: value.detach().cpu().numpy().copy() for key, value in item.items()}
                          for item in params])
    rows = [{key: row[key] for key in ('mean_positive_depth_m', 'visible_reprojection', 'finite',
            'positive_depth', 'frozen_unchanged', 'translation_drift_m', 'root_drift_rad',
            'body_joint_drift_rad_max')} for row in history]
    export = choose_export(rows, initial, config, list(range(len(history))))
    if export['selected_row_index'] < 0:
        chosen = [{key: value.detach().cpu().numpy().copy() for key, value in item.items()}
                  for item in params_initial]
        final = dict(initial)
    else:
        index = export['selected_row_index']
        chosen = list(snapshots[index]); final = history[index]
    return {'initial': initial, 'history': history, 'params': chosen, 'final': final, **export}


def status_rows(selection_records, arm):
    return [{'id': row['id'], 'arm': arm, 'status': row['status'],
             'error': row.get('reason')} for row in selection_records]


def cache_reusable(saved, expected):
    if not saved:
        return False
    if any(saved.get(key) != value for key, value in expected.items() if key != 'status'):
        raise FileExistsError('Existing output has a different fingerprint')
    return saved.get('status') == 'ok' and expected.get('status') == 'ok'


def load_reconstruction(path, candidate_indices):
    with np.load(path, allow_pickle=False) as cached:
        indices = cached['candidate_indices'].tolist()
        payload = {'candidate_indices': indices, 'expressions': np.asarray(cached['expressions'], np.float32),
                   'body12_joint_max_error_m': np.asarray(cached['body12_joint_max_error_m']).tolist(),
                   'body12_projection_max_error_px': np.asarray(cached['body12_projection_max_error_px']).tolist(),
                   'joint_max_error_m': np.asarray(cached['joint_max_error_m']).tolist(),
                   'projection_max_error_px': np.asarray(cached['projection_max_error_px']).tolist(),
                   'mesh_max_error_m': np.asarray(cached['mesh_max_error_m']).tolist()}
    if indices != list(candidate_indices):
        raise ValueError('Reconstruction cache candidate order differs from selected.json')
    return payload


def save_frame_output(directory, result, model):
    from common import sha256_file, write_json_xb
    directory.mkdir(parents=True, exist_ok=False)
    arrays = {}
    for person, params in enumerate(result['params']):
        for key, value in params.items():
            arrays[f'person{person}_{key}'] = np.asarray(value, np.float32)
        with model.torch.no_grad():
            vertices, joints = model.forward(result['params'][person])
        arrays[f'person{person}_vertices'] = vertices.detach().cpu().numpy()
        arrays[f'person{person}_joints'] = joints.detach().cpu().numpy()
    arrays['faces'] = model.faces
    geometry_path = directory / 'geometry.npz'
    metrics_path = directory / 'metrics.json'
    with geometry_path.open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    payload = {key: value for key, value in result.items() if key != 'params'}
    write_json_xb(metrics_path, payload)
    return {'geometry_sha256': sha256_file(geometry_path), 'metrics_sha256': sha256_file(metrics_path)}


def run_frames(request, selection, arm, split, limit, ids, out_root):
    import hashlib
    import json
    import pickle
    import torch
    from body import BodyModel
    from common import read_json, sha256_file
    if arm not in ('selected-init', 'reproj-only', 'collision-only', 'joint-full'):
        raise ValueError('Unknown arm')
    config = {key: request[key] for key in ('selection', 'visibility', 'optimization', 'input_precision')}
    config_sha = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    code_sha = {name: sha256_file(Path(__file__).with_name(name))
                for name in ('common.py', 'body.py', 'collision.py', 'refine.py')}
    with open(request['predictions_pkl'], 'rb') as stream:
        predictions = pickle.load(stream)
    model = None
    selected_rows = [row for row in selection['records'] if row['split'] == split]
    if ids:
        unknown = set(ids) - {row['id'] for row in selected_rows}
        if unknown:
            raise ValueError(f'Unknown ids for {split}: {sorted(unknown)}')
        selected_rows = [row for row in selected_rows if row['id'] in ids]
    if limit is not None:
        selected_rows = selected_rows[:limit]
    summaries = []
    for row in selected_rows:
        destination = out_root / arm / split / row['id']
        if destination.exists():
            raise FileExistsError(f'Refusing to overwrite {destination}')
        if row['status'] != 'ok':
            summaries.append({'id': row['id'], 'arm': arm, 'status': row['status'], 'error': row.get('reason')})
            continue
        try:
            if model is None:
                model = BodyModel(request['smplx_model'], request['device'])
            candidates_all = predictions[row['id']]['predictions']
            candidates = [candidates_all[index] for index in row['candidate_indices']]
            observation_path = Path(request['observations_dir']) / f"{row['id']}.json"
            cached, observation_sha = read_json(observation_path)
            if observation_sha != row['observation_sha256']:
                raise ValueError('Sapiens2 cache changed after selection freeze')
            observations = [None if index is None else cached['instances'][index]
                            for index in row['observation_indices']]
            reconstruction_path = Path(request['reconstruction_dir']) / split / row['id'] / 'reconstruction.npz'
            reconstruction = load_reconstruction(reconstruction_path, row['candidate_indices'])
            initial_params = [model.initial_parameters(person, expression)
                              for person, expression in zip(candidates, reconstruction['expressions'])]
            k = np.asarray(row['fit_record']['K'], np.float64)
            gates = build_gates(candidates, observations, k, row['fit_record']['size'], request['visibility'])
            if arm == 'selected-init':
                params = initial_params
                with torch.no_grad():
                    outputs = [model.forward(person) for person in params]
                    vertices = np.stack([x[0].cpu().numpy() for x in outputs])
                    joints = np.stack([x[1].cpu().numpy() for x in outputs])
                from collision import bidirectional_collision
                _, initial = bidirectional_collision(vertices, model.faces, request['optimization']['max_dist_m'])
                visible = visible_reprojection(torch.as_tensor(joints, device=model.device), gates,
                                               torch.as_tensor(k, dtype=torch.float32, device=model.device))
                initial['visible_reprojection'] = float(visible.mean()) if visible is not None else None
                result = {'params': params, 'history': [], 'initial': initial, 'final': initial,
                          'selected_iteration': -1, 'selected_row_index': -1,
                          'export_reason': 'selected_initialization', 'feasible_iterate_count': 0}
            else:
                result = refine_frame(model, candidates, gates, k, arm, request['optimization'],
                                      initial_params=initial_params)
            result.update(schema='dual_mesh_frame_v1', id=row['id'], arm=arm, split=split,
                          status='ok', selection_sha256=selection['selection_sha256'],
                          observation_sha256=observation_sha, config_sha256=config_sha, code_sha256=code_sha,
                          candidate_indices=row['candidate_indices'], observation_indices=row['observation_indices'],
                          input_precision=reconstruction, reconstruction_cache_sha256=sha256_file(reconstruction_path),
                          visibility_counts=gates['counts'], visibility_reasons=gates['reasons'])
            artifacts = save_frame_output(destination, result, model)
            summaries.append({'id': row['id'], 'arm': arm, 'status': 'ok',
                              'export_reason': result['export_reason'], **artifacts})
        except Exception as exc:
            summaries.append({'id': row['id'], 'arm': arm, 'status': 'error',
                              'error': f'{type(exc).__name__}: {exc}'})
    return summaries


def main():
    import argparse
    import json
    from common import SCHEMA, read_json, write_json_xb
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--arm', choices=['selected-init', 'reproj-only', 'collision-only', 'joint-full'], required=True)
    parser.add_argument('--split', choices=['train', 'val', 'test'], required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--ids', nargs='*')
    parser.add_argument('--out-root', type=Path, required=True)
    args = parser.parse_args()
    request, request_sha = read_json(args.request)
    if request.get('schema') != SCHEMA or (args.limit is not None and args.limit < 0):
        raise ValueError('Invalid request schema or negative limit')
    selection, selection_sha = read_json(args.request.parent / 'selected.json')
    selection['selection_sha256'] = selection_sha
    out_root = args.out_root.resolve()
    if not out_root.is_relative_to(Path(request['out_dir']).resolve()):
        raise ValueError('out-root must be inside the experiment output directory')
    rows = run_frames(request, selection, args.arm, args.split, args.limit, args.ids, out_root)
    summary = {'schema': 'dual_mesh_run_summary_v1', 'arm': args.arm, 'split': args.split,
               'request_sha256': request_sha, 'selection_sha256': selection_sha,
               'requested_frame_count': len(rows), 'completed_frame_count': len(rows),
               'valid_two_person_frames': sum(row['status'] == 'ok' for row in rows),
               'error_frames': sum(row['status'] == 'error' for row in rows), 'records': rows}
    write_json_xb(out_root / args.arm / args.split / 'summary.json', summary)
    print(json.dumps({key: value for key, value in summary.items() if key != 'records'}))
    return 1 if summary['error_frames'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
