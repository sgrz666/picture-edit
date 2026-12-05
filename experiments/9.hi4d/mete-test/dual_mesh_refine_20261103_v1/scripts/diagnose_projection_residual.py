from __future__ import annotations
import json
import pickle
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from body import InputReconstructor

CODE = '/data/shangguanrz/models/two-man/M2_MultiHMR/code'


def main():
    root = Path('/home/shangguanrz/project/pic-edit/experiments/9.hi4d/mete-test/dual_mesh_refine_20261103_v1')
    request = json.loads((root / 'data/request.json').read_text())
    selected = json.loads((root / 'data/selected.json').read_text())
    row = next(record for record in selected['records'] if record['status'] == 'ok' and record['split'] == 'train')
    with open(request['predictions_pkl'], 'rb') as stream:
        entry = pickle.load(stream)[row['id']]
    reconstructor = InputReconstructor(CODE)
    print('frame', row['id'], 'category', row['fit_record']['category'], 'candidates', row['candidate_indices'])
    for candidate_index in row['candidate_indices']:
        candidate = entry['predictions'][candidate_index]
        result = reconstructor.reconstruct(candidate, entry['K_orig'], entry['orig_size'],
                                           steps=500, enforce_gates=False)
        errors = np.max(result['joint_projection_errors'], axis=1)
        top = sorted(range(127), key=errors.__getitem__, reverse=True)[:20]
        print('candidate', candidate_index, 'projection_max', result['projection_max_error_px'],
              'body12_projection_max', result['body12_projection_max_error_px'])
        print('top_joint_indices', top)
        print('top_errors', [float(errors[index]) for index in top])
        print('expression', result['expression'].tolist())


if __name__ == '__main__':
    main()
