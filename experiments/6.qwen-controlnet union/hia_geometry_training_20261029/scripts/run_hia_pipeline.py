#!/usr/bin/env python3
"""Durable geometry -> Native V5 preparation job; never starts model training."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from hia_status import inspect_geometry

SMPL_PY = '/home/shangguanrz/project/pic-edit/add/envs/smplestx_bw/bin/python'
QWEN_PY = '/home/shangguanrz/nihaochen/envs/qwen21/bin/python'
RELEASE = '/data/shangguanrz/pic-edit-datasets/HIA_processed_v2_full_20261027/release'
GEOMETRY = '/data/shangguanrz/pic-edit-datasets/HIA_geometry_v1_20261029'
TRAINING = '/data/shangguanrz/pic-edit-datasets/HIA_native_v5_20261029'


def save(path, value):
    temporary = path.with_name('.' + path.name + '.' + uuid.uuid4().hex)
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', default=RELEASE)
    parser.add_argument('--geometry', default=GEOMETRY)
    parser.add_argument('--training', default=TRAINING)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--stage', choices=('geometry', 'training', 'all'), default='all')
    parser.add_argument('--data-preflight', action='store_true', help='Enable only after full DataPlan memory behavior has been checked')
    args = parser.parse_args()
    import fcntl
    Path(args.geometry).mkdir(parents=True, exist_ok=True)
    lock = (Path(args.geometry) / '.pipeline.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    scripts = Path(__file__).resolve().parent
    tag = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8]
    run = Path(args.geometry) / 'jobs' / tag
    run.mkdir(parents=True, exist_ok=False)
    environment = os.environ.copy()
    environment.update(CUDA_HOME='/home/shangguanrz/miniconda3/envs/deepgen',
        TORCH_EXTENSIONS_DIR=str(Path(args.geometry) / 'torch_extensions'),
        PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
    state = {'schema': 'hia_completion_job_v1', 'job_directory': str(run), 'pid': os.getpid(),
             'started_at_unix': time.time(), 'training_started': False, 'training_ready': False,
             'stages': {}, 'status': 'running'}
    save(run / 'state.json', state)

    def execute(name, command, allowed_codes=(0,)):
        info = {'argv': command, 'started_at_unix': time.time(), 'log': str(run / (name + '.log'))}
        state['stages'][name] = info
        state['active_stage'] = name
        save(run / 'state.json', state)
        print(json.dumps({'stage': name, 'log': info['log'], 'argv': command}), flush=True)
        with Path(info['log']).open('xb') as log:
            result = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
        info.update(returncode=result.returncode, finished_at_unix=time.time())
        save(run / 'state.json', state)
        if result.returncode not in allowed_codes:
            raise RuntimeError(f'{name} exited {result.returncode}; inspect {info["log"]}')

    try:
        if args.stage in ('geometry', 'all'):
            execute('geometry', [SMPL_PY, '-u', str(scripts / 'hia_geometry.py'), '--release', args.release,
                '--output', args.geometry, '--fallback-hia-primary', '--batch-size', str(args.batch_size)], (0, 1))
            summary = json.loads((Path(args.geometry) / 'summary.json').read_text())
            if summary.get('scope') != 'all release frames' or (Path(args.geometry) / 'summary.json').stat().st_mtime < state['stages']['geometry']['started_at_unix']:
                raise RuntimeError('No finished all-release geometry summary; a crash cannot be treated as a partial success')
        coverage = inspect_geometry(args.release, args.geometry, verify_hashes=True)
        save(run / 'geometry_coverage.json', coverage)
        state['geometry_complete'] = coverage['geometry_complete']
        state['geometry_complete_frames'] = coverage['complete_frames']
        if coverage['errors']:
            raise RuntimeError('Geometry provenance errors; see geometry_coverage.json')
        if args.stage in ('training', 'all'):
            if coverage['complete_frames'] == 0:
                raise RuntimeError('No completed geometry available for preparation')
            prepare_report = run / 'training_preparation.json'
            execute('training_preparation', [SMPL_PY, '-u', str(scripts / 'hia_training.py'), 'prepare',
                '--release', args.release, '--geometry-root', args.geometry, '--output-root', args.training,
                '--canvas-long-side', '512', '--report', str(prepare_report)])
            prepared = json.loads(prepare_report.read_text())
            state['training_preparation_report'] = str(prepare_report)
            state['native_v5_config'] = prepared['config']['path']
            if args.data_preflight:
                execute('data_preflight', [QWEN_PY, '-u', str(scripts / 'hia_training.py'), 'preflight',
                    '--config', state['native_v5_config'], '--report', str(run / 'data_preflight.json')])
                data_report = json.loads((run / 'data_preflight.json').read_text())
                if data_report.get('passed') is not True:
                    raise RuntimeError('Native V5 data preflight did not pass; see data_preflight.json')
        state['status'] = 'complete' if coverage['geometry_complete'] else 'partial'
        state['scope'] = 'geometry and offline training interface; frozen VAE/text cache, gradient preflight and optimizer training are separate'
        state['finished_at_unix'] = time.time()
        save(run / 'state.json', state)
        print(json.dumps(state, ensure_ascii=False), flush=True)
        return 0
    except Exception as exc:
        state.update(status='failed', reason=str(exc), finished_at_unix=time.time())
        save(run / 'state.json', state)
        raise


if __name__ == '__main__':
    sys.exit(main())
