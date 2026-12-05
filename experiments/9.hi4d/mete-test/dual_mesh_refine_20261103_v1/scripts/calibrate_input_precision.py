from __future__ import annotations
import pickle
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from body import InputReconstructor
from common import read_json, write_json_xb

CODE = '/data/shangguanrz/models/two-man/M2_MultiHMR/code'


def percentiles(values):
    array = np.asarray(values, float)
    return {'count': len(array), 'p50': float(np.percentile(array, 50)),
            'p95': float(np.percentile(array, 95)), 'p99': float(np.percentile(array, 99)),
            'p100': float(array.max()) if len(array) else None}


def main():
    request, _ = read_json(ROOT / 'data/request.json')
    selected, selection_sha = read_json(ROOT / 'data/selected.json')
    with open(request['predictions_pkl'], 'rb') as stream:
        predictions = pickle.load(stream)
    reconstructor = InputReconstructor(CODE)
    rows = []
    for record in selected['records']:
        if record['status'] != 'ok' or record['split'] not in ('train', 'val'):
            continue
        entry = predictions[record['id']]
        for candidate_index in record['candidate_indices']:
            result = reconstructor.reconstruct(entry['predictions'][candidate_index],
                                               entry['K_orig'], entry['orig_size'],
                                               steps=0, enforce_gates=False)
            rows.append({'id': record['id'], 'split': record['split'], 'candidate_index': candidate_index,
                         'body12_joint_max_error_m': result['body12_joint_max_error_m'],
                         'body12_projection_max_error_px': result['body12_projection_max_error_px'],
                         'joint_max_error_m': result['joint_max_error_m'],
                         'projection_max_error_px': result['projection_max_error_px'],
                         'mesh_max_error_m': result['mesh_max_error_m']})
    fields = ['body12_joint_max_error_m', 'body12_projection_max_error_px', 'joint_max_error_m',
              'projection_max_error_px', 'mesh_max_error_m']
    summary = {field: percentiles([row[field] for row in rows]) for field in fields}
    threshold_joint = float(np.ceil(summary['body12_joint_max_error_m']['p100'] * 1.1 * 10000) / 10000)
    threshold_projection = float(np.ceil(summary['body12_projection_max_error_px']['p100'] * 1.1 * 10) / 10)
    output = {'schema': 'dual_mesh_input_precision_calibration_v1', 'selection_sha256': selection_sha,
              'used_splits': ['train', 'val'], 'frames': len({row['id'] for row in rows}),
              'candidates': len(rows), 'percentiles': summary,
              'proposed_body12_joint_tolerance_m': threshold_joint,
              'proposed_body12_projection_tolerance_px': threshold_projection,
              'rule': 'train/val p100 times 1.1, rounded upward; test is excluded from threshold fitting'}
    write_json_xb(ROOT / 'data/input_precision_calibration.json', {'summary': output, 'rows': rows})
    print(output)


if __name__ == '__main__':
    main()
