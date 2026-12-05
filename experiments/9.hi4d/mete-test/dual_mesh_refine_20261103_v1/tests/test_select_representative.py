import importlib.util
from pathlib import Path
import unittest
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
SPEC = importlib.util.spec_from_file_location('dual_representative', ROOT / 'scripts/select_representative.py')
selector = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(selector)


class RepresentativeTests(unittest.TestCase):
    def row(self, identifier, category, depth, pair='p'):
        return {'id': identifier, 'category': category, 'mean_positive_depth_m': depth,
                'status': 'ok', 'split': 'train', 'pair': pair}

    def test_prefers_each_category_then_global_depth(self):
        rows = [self.row('a', 'severe', .01), self.row('b', 'severe', .03),
                self.row('c', 'hug', .02), self.row('d', 'light', .04),
                self.row('e', 'separated', .05), self.row('f', 'light', .005)]
        chosen = selector.choose_representative(rows, count=4, categories=('severe', 'hug', 'light'))
        self.assertEqual([r['id'] for r in chosen], ['b', 'c', 'd', 'e'])

    def test_excludes_zero_penetration_and_duplicate_ids(self):
        rows = [self.row('a', 'severe', 0.), self.row('b', 'hug', .01),
                self.row('c', 'light', .02), self.row('c', 'light', .02)]
        self.assertEqual([r['id'] for r in selector.choose_representative(rows, 3)], ['b', 'c'])


if __name__ == '__main__':
    unittest.main()
