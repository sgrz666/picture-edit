import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).parents[1] / 'scripts' / 'hia_status.py'
spec = importlib.util.spec_from_file_location('hia_status', SCRIPT)
status = importlib.util.module_from_spec(spec)
spec.loader.exec_module(status)


class CoverageTests(unittest.TestCase):
    def test_old_pipeline_record_remains_pending(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifests = root / 'release' / 'manifests'
            manifests.mkdir(parents=True)
            row = {'frame_id': '000001_001', 'rgb_path': str(root / 'rgb'), 'rgb_sha256': 'a' * 64}
            for split in ('train', 'val', 'test'):
                (manifests / (split + '.jsonl')).write_text(json.dumps(row) + '\n' if split == 'train' else '')
            geometry = root / 'geometry'
            output = geometry / 'frames' / '000001' / row['frame_id']
            output.mkdir(parents=True)
            (geometry / 'pipeline_signature.json').write_text(json.dumps({'sha256': 'current'}))
            record = {'frame_id': row['frame_id'], 'pipeline_sha256': 'older', 'input': {}}
            (output / 'record.json').write_text(json.dumps(record))
            report = status.inspect_geometry(root / 'release', geometry)
            self.assertEqual(report['stale_pipeline_frames'], 1)
            self.assertEqual(report['pending_or_failed_frames'], 1)
            self.assertFalse(report['geometry_complete'])

    def test_missing_geometry_is_pending_not_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifests = root / 'release' / 'manifests'
            manifests.mkdir(parents=True)
            for split in ('train', 'val', 'test'):
                row = {'frame_id': split + '_001', 'rgb_path': str(root / split), 'rgb_sha256': 'a' * 64}
                (manifests / (split + '.jsonl')).write_text(json.dumps(row) + '\n')
            report = status.inspect_geometry(root / 'release', root / 'geometry')
            self.assertEqual(report['expected_frames'], 3)
            self.assertEqual(report['pending_or_failed_frames'], 3)
            self.assertFalse(report['geometry_complete'])

    def test_cross_split_and_missing_artifact_cannot_count_as_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifests = root / 'release' / 'manifests'
            manifests.mkdir(parents=True)
            for split in ('train', 'val', 'test'):
                (manifests / (split + '.jsonl')).write_text('')
            rgb = root / 'input.bin'
            rgb.write_bytes(b'original')
            frame = {'frame_id': '000001_001', 'rgb_path': str(rgb), 'rgb_sha256': status.sha256(rgb)}
            (manifests / 'train.jsonl').write_text(json.dumps(frame) + '\n')
            output = root / 'geometry' / 'frames' / '000001' / frame['frame_id']
            output.mkdir(parents=True)
            record = {'schema': 'hia_geometry_frame_v1', 'status': 'complete', 'input': {
                'frame_id': frame['frame_id'], 'split': 'val', 'image_path': str(rgb),
                'image_sha256': frame['rgb_sha256']}, 'artifacts': {}}
            (output / 'record.json').write_text(json.dumps(record))
            report = status.inspect_geometry(root / 'release', root / 'geometry', True)
            self.assertEqual(report['complete_frames'], 0)
            self.assertIn('split differs', report['errors'][0])
            record['input']['split'] = 'train'
            (output / 'record.json').write_text(json.dumps(record))
            report = status.inspect_geometry(root / 'release', root / 'geometry', True)
            self.assertIn('missing modalities', report['errors'][0])


if __name__ == '__main__':
    unittest.main()
