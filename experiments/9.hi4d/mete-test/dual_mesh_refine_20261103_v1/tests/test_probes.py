import importlib.util
from pathlib import Path
import unittest
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
SPEC = importlib.util.spec_from_file_location('dual_probes', ROOT / 'scripts/probes.py')
probes = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probes)


class ProbeTests(unittest.TestCase):
    def test_six_named_probes_are_all_required(self):
        self.assertEqual(probes.REQUIRED, ['sphere_signed_scale', 'reversed_winding',
                                           'artificial_deeper_overlap', 'swapped_observations',
                                           'missing_candidate', 'duplicate_candidate'])

    def test_only_return_code_zero_counts_as_probe_pass(self):
        outcomes = {name: 0 for name in probes.REQUIRED}
        outcomes['missing_candidate'] = 1
        summary = probes.summarize(outcomes)
        self.assertTrue(summary['sphere_signed_scale'])
        self.assertFalse(summary['missing_candidate'])
        self.assertFalse(all(summary[name] is True for name in probes.REQUIRED))


if __name__ == '__main__':
    unittest.main()
