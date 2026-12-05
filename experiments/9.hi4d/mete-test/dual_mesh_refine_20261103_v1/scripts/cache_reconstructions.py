from __future__ import annotations
import argparse
import json
from pathlib import Path
import pickle
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from body import InputReconstructor
from common import read_json, write_json_xb

CODE = '/data/shangguanrz/models/two-man/M2_MultiHMR/code'


def reconstruction_row(frame_id, split, candidate_index, result, selection_sha,
                       joint_tolerance, projection_tolerance):
    status = 'ok' if (result['body12_joint_max_error_m'] < joint_tolerance and
                      result['body12_projection_max_error_px'] < projection_tolerance) else 'input_reconstruction_failed'
    return {'id': frame_id, 'split': split, 'candidate_index': int(candidate_index),
            'status': status, 'selection_sha256': selection_sha,
            'body12_joint_max_error_m': float(result['body12_joint_max_error_m']),
            'body12_projection_max_error_px': float(result['body12_projection_max_error_px']),
            'joint_max_error_m': float(result['joint_max_error_m']),
            'projection_max_error_px': float(result['projection_max_error_px']),
            'mesh_max_error_m': float(result['mesh_max_error_m'])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--split', choices=['train', 'val', 'test'], required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--ids', nargs='*')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 0:
        raise ValueError('limit must be non-negative')
    request, request_sha = read_json(args.request)
    selected, selection_sha = read_json(args.request.parent / 'selected.json')
    with open(request['predictions_pkl'], 'rb') as stream:
        predictions = pickle.load(stream)
    rows = [row for row in selected['records'] if row['split'] == args.split]
    if args.ids:
        rows = [row for row in rows if row['id'] in args.ids]
    if args.limit is not None:
        rows = rows[:args.limit]
    tolerances = request['input_precision']
    reconstructor = InputReconstructor(CODE)
    output_root = Path(request['reconstruction_dir']) / args.split
    summaries = []
    for row in rows:
        if row['status'] != 'ok':
            summaries.append({'id': row['id'], 'arm': 'reconstruction', 'status': row['status'],
                              'error': row.get('reason')})
            continue
        entry = predictions[row['id']]
        expressions, metrics = [], []
        try:
            for candidate_index in row['candidate_indices']:
                result = reconstructor.reconstruct(entry['predictions'][candidate_index],
                                                   entry['K_orig'], entry['orig_size'],
                                                   steps=0, enforce_gates=False)
                expressions.append(result['expression'])
                metrics.append(reconstruction_row(row['id'], args.split, candidate_index, result,
                                                  selection_sha, tolerances['body12_joint_tolerance_m'],
                                                  tolerances['body12_projection_tolerance_px']))
            if any(metric['status'] != 'ok' for metric in metrics):
                raise ValueError('Selected candidate failed calibrated body-12 input tolerance')
            directory = output_root / row['id']
            directory.mkdir(parents=True, exist_ok=False)
            arrays = {'candidate_indices': np.asarray(row['candidate_indices'], np.int64),
                      'expressions': np.asarray(expressions, np.float32),
                      'body12_joint_max_error_m': np.asarray([m['body12_joint_max_error_m'] for m in metrics]),
                      'body12_projection_max_error_px': np.asarray([m['body12_projection_max_error_px'] for m in metrics]),
                      'joint_max_error_m': np.asarray([m['joint_max_error_m'] for m in metrics]),
                      'projection_max_error_px': np.asarray([m['projection_max_error_px'] for m in metrics]),
                      'mesh_max_error_m': np.asarray([m['mesh_max_error_m'] for m in metrics])}
            with (directory / 'reconstruction.npz').open('xb') as stream:
                np.savez_compressed(stream, **arrays)
            write_json_xb(directory / 'summary.json', {'schema': 'dual_mesh_reconstruction_v1',
                        'id': row['id'], 'split': args.split, 'status': 'ok',
                        'selection_sha256': selection_sha, 'request_sha256': request_sha,
                        'candidates': metrics})
            summaries.append({'id': row['id'], 'arm': 'reconstruction', 'status': 'ok'})
        except Exception as exc:
            summaries.append({'id': row['id'], 'arm': 'reconstruction', 'status': 'error',
                              'error': f'{type(exc).__name__}: {exc}'})
    payload = {'schema': 'dual_mesh_reconstruction_summary_v1', 'split': args.split,
               'requested_frame_count': len(rows), 'completed_frame_count': len(summaries),
               'valid_two_person_frames': sum(row['status'] == 'ok' for row in summaries),
               'error_frames': sum(row['status'] not in ('ok', 'insufficient_observation') for row in summaries),
               'selection_sha256': selection_sha, 'request_sha256': request_sha, 'records': summaries}
    write_json_xb(output_root / 'summary.json', payload)
    print(json.dumps({key: value for key, value in payload.items() if key != 'records'}))
    return 1 if payload['error_frames'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
