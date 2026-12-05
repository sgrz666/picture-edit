import importlib.util
from pathlib import Path
import unittest
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
SPEC = importlib.util.spec_from_file_location('dual_audit', ROOT / 'scripts/audit_final_gates.py')
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class AuditTests(unittest.TestCase):
    def test_depth_worse_only_changes_joint_full(self):
        rows = [{'arm': 'selected-init', 'mean_positive_depth_m': .01},
                {'arm': 'joint-full', 'mean_positive_depth_m': .005}]
        changed = audit.make_depth_worse(rows)
        self.assertEqual(changed[0]['mean_positive_depth_m'], .01)
        self.assertAlmostEqual(changed[1]['mean_positive_depth_m'], .015)

    def test_missing_one_keeps_all_state_rows(self):
        rows = [{'arm': 'joint-full', 'id': 'a', 'status': 'ok', 'mean_positive_depth_m': .005},
                {'arm': 'joint-full', 'id': 'b', 'status': 'ok', 'mean_positive_depth_m': .006}]
        changed = audit.make_one_missing(rows)
        self.assertEqual([row['status'] for row in changed], ['missing', 'ok'])
        self.assertEqual(len(changed), 2)


if __name__ == '__main__':
    unittest.main()
