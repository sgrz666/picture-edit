from __future__ import annotations
import argparse
from itertools import combinations, permutations
from pathlib import Path
import pickle
import numpy as np
from common import BODY_NAMES, SMPL_IDS, SCHEMA, finite, fit_record, project, read_json, sha256_file, write_json_xb


def box_iomin(a, b):
    a, b = finite(a, (4,)), finite(b, (4,))
    intersection = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    area_a, area_b = np.prod(a[2:] - a[:2]), np.prod(b[2:] - b[:2])
    return float(intersection / max(min(area_a, area_b), 1e-12))


def duplicate_metrics(a, b):
    pa, pb = finite(a['j3d'][0], (3,)), finite(b['j3d'][0], (3,))
    ja = finite(a['j3d'], (127, 3))[SMPL_IDS] - pa
    jb = finite(b['j3d'], (127, 3))[SMPL_IDS] - pb
    return {'pelvis_distance_m': float(np.linalg.norm(pa - pb)),
            'root_relative_pose_m': float(np.linalg.norm(ja - jb, axis=1).mean()),
            'bbox_iomin': box_iomin(a['bbox_orig'], b['bbox_orig'])}


def is_duplicate(a, b, config):
    metrics = duplicate_metrics(a, b)
    duplicate = (metrics['pelvis_distance_m'] < config['duplicate_pelvis_m'] and
                 metrics['root_relative_pose_m'] < config['duplicate_pose_m'] and
                 metrics['bbox_iomin'] > config['duplicate_box_iomin'])
    return duplicate, metrics


def observation_arrays(observation):
    if tuple(observation['joint_names']) != tuple(BODY_NAMES):
        raise ValueError('Sapiens2 body-12 names differ from the benchmark contract')
    xy = finite(observation['xy'], (12, 2))
    scores = finite(observation['scores'], (12,))
    box = finite(observation['bbox'], (4,))
    scale = float(np.linalg.norm(box[2:] - box[:2]))
    if scale <= 0:
        raise ValueError('Degenerate Sapiens2 box')
    return xy, scores, scale


def match_cost(candidate, observation, k, config):
    xy, scores, scale = observation_arrays(observation)
    predicted = project(finite(candidate['j3d'], (127, 3))[SMPL_IDS], k)
    valid = scores >= config['confidence']
    if valid.sum() < config['minimum_matched_joints']:
        return 4.0
    normalized = np.linalg.norm(predicted[valid] - xy[valid], axis=1) / scale
    return float(np.minimum(normalized, 2.).mean())


def fallback_pair(candidates, config):
    eligible = [i for i, c in enumerate(candidates) if float(c['score']) >= config['minimum_detection_score']]
    options = []
    for i, j in combinations(eligible, 2):
        duplicate, metrics = is_duplicate(candidates[i], candidates[j], config)
        if not duplicate:
            options.append((-(float(candidates[i]['score']) + float(candidates[j]['score'])), i, j, metrics))
    return sorted(options)[0] if options else None


def ordered_pair(i, j, candidates):
    depth_x = [candidates[index]['j3d'][0, 0] / candidates[index]['j3d'][0, 2] for index in (i, j)]
    return [i, j] if depth_x[0] <= depth_x[1] else [j, i]


def select_people(candidates, observations, k, config):
    k = finite(k, (3, 3))
    if len(observations) >= 2:
        options = []
        for i, j in combinations(range(len(candidates)), 2):
            duplicate, metrics = is_duplicate(candidates[i], candidates[j], config)
            if duplicate:
                continue
            for oi, oj in permutations(range(len(observations)), 2):
                ci = match_cost(candidates[i], observations[oi], k, config)
                cj = match_cost(candidates[j], observations[oj], k, config)
                if max(ci, cj) <= config['match_max_cost']:
                    options.append((ci + cj, i, j, oi, oj, metrics))
        if not options:
            return {'status': 'insufficient_observation', 'reason': 'no_consistent_two_person_match',
                    'candidate_indices': [], 'observation_indices': []}
        cost, i, j, oi, oj, metrics = sorted(options)[0]
        order = ordered_pair(i, j, candidates)
        mapping = {i: oi, j: oj}
        return {'status': 'ok', 'basis': 'sapiens_consistent', 'candidate_indices': order,
                'observation_indices': [mapping[index] for index in order],
                'matching_cost': float(cost), 'pair_diagnostics': metrics}
    pair = fallback_pair(candidates, config)
    if pair is None:
        return {'status': 'insufficient_observation', 'reason': 'no_reliable_nonduplicate_pair',
                'candidate_indices': [], 'observation_indices': []}
    _, i, j, metrics = pair
    order = ordered_pair(i, j, candidates)
    assigned = [None, None]
    costs = []
    if observations:
        values = [match_cost(candidates[index], observations[0], k, config) for index in order]
        best_slot = int(np.argmin(values))
        if values[best_slot] <= config['match_max_cost']:
            assigned[best_slot] = 0
            costs = [values[best_slot]]
    return {'status': 'ok', 'basis': 'multihmr_score_fallback', 'candidate_indices': order,
            'observation_indices': assigned, 'matching_cost': float(sum(costs)) if costs else None,
            'pair_diagnostics': metrics}


def validate_observation(record, observation, request_sha):
    expected = {'schema': 'dual_pose_benchmark_v1', 'id': record['id'], 'mode': 'sapiens_detr070',
                'status': 'ok', 'image_sha256': record['image_sha256'], 'request_sha256': request_sha}
    if any(observation.get(key) != value for key, value in expected.items()):
        raise ValueError(f'Stale or invalid Sapiens2 cache: {record["id"]}')
    if observation['det_count'] != len(observation['instances']):
        raise ValueError('Sapiens2 det_count does not match instances')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', type=Path, required=True)
    args = parser.parse_args()
    request, _ = read_json(args.request)
    fit_input, fit_records_sha = read_json(args.request.parent / 'fit_records.json')
    source_sha = fit_input['source_request_sha256']
    if fit_input.get('schema') != 'dual_mesh_fit_records_v1':
        raise ValueError('Invalid sanitized fit-records schema')
    with Path(request['predictions_pkl']).open('rb') as stream:
        predictions = pickle.load(stream)
    if request['schema'] != SCHEMA or len(fit_input['records']) != 127 or set(predictions) != {r['id'] for r in fit_input['records']}:
        raise ValueError('Expected the frozen 127-record prediction set')
    rows = []
    for record in fit_input['records']:
        observation_path = Path(request['observations_dir']) / f"{record['id']}.json"
        observation, observation_sha = read_json(observation_path)
        validate_observation(record, observation, source_sha)
        entry = predictions[record['id']]
        if entry['sample_id'] != record['id'] or entry['num_detected'] != len(entry['predictions']):
            raise ValueError(f'MultiHMR prediction mismatch: {record["id"]}')
        if sha256_file(record['image']) != record['image_sha256']:
            raise ValueError(f'Image hash mismatch: {record["id"]}')
        if not np.allclose(entry['K_orig'], record['K']) or list(entry['orig_size']) != list(record['size']):
            raise ValueError(f'Camera or image-size mismatch: {record["id"]}')
        selected = select_people(entry['predictions'], observation['instances'], np.asarray(record['K']), request['selection'])
        selected.update(id=record['id'], split=record['split'], candidate_count=len(entry['predictions']),
                        observation_count=len(observation['instances']), observation_sha256=observation_sha,
                        fit_record=fit_record(record))
        rows.append(selected)
    output = {'schema': 'dual_mesh_selection_v1', 'records': rows, 'total': 127,
              'ok': sum(row['status'] == 'ok' for row in rows),
              'source_request_sha256': source_sha, 'fit_records_sha256': fit_records_sha,
              'predictions_sha256': sha256_file(request['predictions_pkl']), 'config': request['selection']}
    write_json_xb(args.request.parent / 'selected.json', output)
    print({'total': 127, 'ok': output['ok'], 'insufficient': 127 - output['ok']})


if __name__ == '__main__':
    main()
