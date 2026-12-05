import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from common import FIT_RECORD_KEYS

SPEC = importlib.util.spec_from_file_location('freeze_inputs', ROOT / 'scripts/freeze_inputs.py')
freeze_inputs = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(freeze_inputs)


class FreezeInputTests(unittest.TestCase):
    def record(self, identifier='a' * 16):
        record = {key: identifier if key == 'id' else 1 for key in FIT_RECORD_KEYS}
        record.update(gt_xy='privileged', gt_xyz='privileged', masks='privileged',
                      smpl='privileged', contacts='privileged')
        return record

    def test_freeze_records_exports_only_whitelist(self):
        rows = freeze_inputs.freeze_records([self.record()], expected_count=1)
        self.assertEqual(len(rows), 1)
        self.assertEqual(set(rows[0]), set(FIT_RECORD_KEYS))
        self.assertNotIn('privileged', str(rows))

    def test_freeze_records_checks_count_and_unique_ids(self):
        with self.assertRaises(ValueError):
            freeze_inputs.freeze_records([self.record()], expected_count=2)
        with self.assertRaises(ValueError):
            freeze_inputs.freeze_records([self.record(), self.record()], expected_count=2)


if __name__ == '__main__':
    unittest.main()
