from __future__ import annotations
import json
import pickle
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from body import BodyModel, InputReconstructor
from collision import bidirectional_collision, semi_implicit_penetration
from common import read_json

CODE = '/data/shangguanrz/models/two-man/M2_MultiHMR/code'


def evaluate(body, params):
    vertices = np.stack([body.forward(item)[0].detach().cpu().numpy() for item in params])
    queries, metrics = bidirectional_collision(vertices, body.faces, 2.)
    loss = .5 * (float(semi_implicit_penetration(
        body.torch.as_tensor(vertices[0]), body.torch.as_tensor(vertices[1]), body.faces, queries[0])) +
        float(semi_implicit_penetration(
            body.torch.as_tensor(vertices[1]), body.torch.as_tensor(vertices[0]), body.faces, queries[1])))
    return metrics, loss, vertices


def main():
    request, _ = read_json(ROOT / 'data/request.json')
    selected, _ = read_json(ROOT / 'data/selected.json')
    rows = [record for record in selected['records'] if record['status'] == 'ok' and record['split'] == 'train']
    category_order = ['severe', 'hug', 'light', 'separated']
    row = min(rows, key=lambda record: (category_order.index(record['fit_record']['category']), record['id']))
    with open(request['predictions_pkl'], 'rb') as stream:
        entry = pickle.load(stream)[row['id']]
    candidates = [entry['predictions'][index] for index in row['candidate_indices']]
    reconstructor = InputReconstructor(CODE)
    body = BodyModel(request['smplx_model'])
    params = []
    for candidate in candidates:
        recovered = reconstructor.reconstruct(candidate, entry['K_orig'], entry['orig_size'], steps=0)
        params.append(body.initial_parameters(candidate, recovered['expression']))
    initial, initial_loss, vertices = evaluate(body, params)
    centers = np.stack([item.mean(0) for item in vertices])
    radii = np.array([float(np.max(np.linalg.norm(vertices[person] - centers[person], axis=1)))
                      for person in range(2)], float)
    center_to_person1 = centers[1] - centers[0]
    center_distance = float(np.linalg.norm(center_to_person1))
    if center_distance == 0:
        direction = np.array([1., 0., 0.])
    else:
        direction = center_to_person1 / center_distance
    separated = [params[0].copy(), params[1].copy()]
    separated[1]['transl'] = np.asarray(separated[1]['transl'], np.float32) + (
        center_distance + radii.sum() + 1.).astype(np.float32) * direction.astype(np.float32)
    separated_metrics, separated_loss, _ = evaluate(body, separated)
    overlapped = [params[0].copy(), params[1].copy()]
    overlapped[1]['transl'] = np.asarray(overlapped[1]['transl'], np.float32) - (
        np.float32(center_distance + .05)) * np.asarray(direction, np.float32)
    overlapped_metrics, overlapped_loss, _ = evaluate(body, overlapped)
    result = {'id': row['id'], 'category': row['fit_record']['category'], 'query_vertex_count': initial['query_vertex_count'],
              'initial_mean_depth_m': initial['mean_positive_depth_m'], 'initial_collision_loss': initial_loss,
              'separated_mean_depth_m': separated_metrics['mean_positive_depth_m'],
              'overlapped_mean_depth_m': overlapped_metrics['mean_positive_depth_m'],
              'overlapped_collision_loss': overlapped_loss}
    if initial['query_vertex_count'] != 2 * 10475:
        raise AssertionError(f'Bidirectional query denominator is wrong: {result}')
    if separated_metrics['mean_positive_depth_m'] > 0:
        raise AssertionError(f'Separated real meshes did not reach zero: {result}')
    if overlapped_metrics['mean_positive_depth_m'] <= initial['mean_positive_depth_m']:
        raise AssertionError(f'Artificial overlap did not increase depth: {result}')
    if overlapped_loss <= initial_loss:
        raise AssertionError(f'Artificial overlap did not increase Torch loss: {result}')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
