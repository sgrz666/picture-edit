#!/usr/bin/env python3
"""Read-only coverage and provenance checks for HIA geometry; stdlib only."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def expected_frames(release):
    result = {}
    for split in ('train', 'val', 'test'):
        path = Path(release) / 'manifests' / f'{split}.jsonl'
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                key = row['frame_id']
                if key in result:
                    raise ValueError(f'Duplicate frame in release: {key}')
                result[key] = {'split': split, 'rgb_path': row['rgb_path'],
                               'rgb_sha256': row['rgb_sha256']}
    return result


def inspect_geometry(release, geometry, verify_hashes=False):
    expected = expected_frames(release)
    complete = Counter()
    errors = []
    seen = set()
    artifacts = Counter()
    signature_file = Path(geometry) / 'pipeline_signature.json'
    pipeline = json.loads(signature_file.read_text(encoding='utf-8'))['sha256'] if signature_file.is_file() else None
    stale = 0
    for path in sorted((Path(geometry) / 'frames').glob('*/*/record.json')):
        try:
            record = json.loads(path.read_text(encoding='utf-8'))
            frame = record.get('frame_id') or record['input']['frame_id']
            if frame not in expected:
                errors.append(f'{path}: frame outside release')
                continue
            if frame in seen:
                raise ValueError(f'duplicate geometry for {frame}')
            seen.add(frame)
            if pipeline is not None and record.get('pipeline_sha256') != pipeline:
                stale += 1
                continue
            if record.get('schema') != 'hia_geometry_frame_v1' or record.get('status') != 'complete':
                raise ValueError('not a complete hia_geometry_frame_v1 record')
            target = expected[frame]
            source = record['input']
            if record.get('split', source.get('split')) != target['split']:
                raise ValueError('split differs from original video release')
            if Path(source['image_path']).resolve() != Path(target['rgb_path']).resolve():
                raise ValueError('RGB path differs from release')
            if source['image_sha256'] != target['rgb_sha256']:
                raise ValueError('RGB SHA differs from release')
            if verify_hashes and sha256(source['image_path']) != source['image_sha256']:
                raise ValueError('actual RGB SHA differs')
            refs = record['artifacts']
            required = {'smplx_params', 'geometry_npz', 'camera', 'dwpose',
                        'depth_vis', 'normal', 'smplx_mask', 'part_map', 'depth_metric'}
            if not required.issubset(refs):
                raise ValueError('missing modalities: ' + ','.join(sorted(required - refs.keys())))
            for key, ref in refs.items():
                asset = Path(ref['path'])
                if not asset.is_absolute() or not asset.is_file() or asset.stat().st_size == 0:
                    raise ValueError(f'missing/empty/non-absolute artifact {key}: {asset}')
                if verify_hashes and sha256(asset) != ref['sha256']:
                    raise ValueError(f'artifact SHA differs: {key}')
            complete[target['split']] += 1
            artifacts.update(refs.keys())
        except (OSError, KeyError, TypeError, ValueError) as exc:
            errors.append(f'{path}: {exc}')
    counts = dict(Counter(x['split'] for x in expected.values()))
    done = sum(complete.values())
    return {'schema': 'hia_geometry_coverage_v1', 'release': str(Path(release).resolve()),
            'geometry_root': str(Path(geometry).resolve()),
            'expected_frames': len(expected), 'expected_by_split': counts,
            'complete_frames': done, 'complete_by_split': dict(complete),
            'pipeline_sha256': pipeline, 'stale_pipeline_frames': stale,
            'pending_or_failed_frames': len(expected) - done,
            'artifact_counts': dict(artifacts), 'errors': errors,
            'file_hashes_checked': verify_hashes,
            'geometry_complete': done == len(expected) and not errors,
            'scope': 'coverage/files/provenance; not geometric fitting accuracy or visual quality'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', required=True, type=Path)
    parser.add_argument('--geometry', required=True, type=Path)
    parser.add_argument('--verify-hashes', action='store_true')
    args = parser.parse_args()
    report = inspect_geometry(args.release, args.geometry, args.verify_hashes)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if report['errors'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
