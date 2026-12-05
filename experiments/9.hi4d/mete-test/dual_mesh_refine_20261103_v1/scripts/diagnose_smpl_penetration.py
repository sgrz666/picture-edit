from __future__ import annotations
import json
import pickle
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from body import BodyModel, InputReconstructor
from collision import query_signed, signed_volume

CODE = '/data/shangguanrz/models/two-man/M2_MultiHMR/code'


def main():
    root = Path('/home/shangguanrz/project/pic-edit/experiments/9.hi4d/mete-test/dual_mesh_refine_20261103_v1')
    request = json.loads((root / 'data/request.json').read_text())
    selected = json.loads((root / 'data/selected.json').read_text())
    row = next(record for record in selected['records'] if record['status'] == 'ok'
               and record['split'] == 'train' and record['fit_record']['category'] == 'severe')
    with open(request['predictions_pkl'], 'rb') as stream:
        entry = pickle.load(stream)[row['id']]
    candidates = [entry['predictions'][index] for index in row['candidate_indices']]
    reconstructor = InputReconstructor(CODE)
    body = BodyModel(request['smplx_model'])
    params = []
    for candidate in candidates:
        result = reconstructor.reconstruct(candidate, entry['K_orig'], entry['orig_size'])
        params.append(body.initial_parameters(candidate, result['expression']))
    vertices = np.stack([body.forward(item)[0].detach().cpu().numpy() for item in params])
    centers = np.stack([v.mean(0) for v in vertices])
    direction = centers[1] - centers[0]
    distance = float(np.linalg.norm(direction))
    unit = direction / distance
    moved = dict(params[1])
    moved['transl'] = np.asarray(moved['transl'], np.float32) - np.float32(distance + .05) * np.asarray(unit, np.float32)
    moved_vertices = body.forward(moved)[0].detach().cpu().numpy()
    query = query_signed(moved_vertices, vertices[0], body.faces, 2.)
    print('id', row['id'], 'distance', distance)
    print('target_volume', signed_volume(vertices[0], body.faces))
    print('source_center', moved_vertices.mean(0).tolist(), 'target_center', vertices[0].mean(0).tolist())
    print('hit_rate', float(np.mean(query['hit'])))
    print('sign_counts', np.unique(query['sign'], return_counts=True)[1].tolist())
    print('sign_negative_count', int(np.sum(query['sign'] < 0)), 'sign_positive_count', int(np.sum(query['sign'] > 0)))
    print('depth_mean', float(np.mean(query['penetration_depth'])), 'depth_max', float(np.max(query['penetration_depth'])))
    print('distance_percentiles', np.percentile(query['distance'], [0, 1, 5, 50]).tolist())


if __name__ == '__main__':
    main()
