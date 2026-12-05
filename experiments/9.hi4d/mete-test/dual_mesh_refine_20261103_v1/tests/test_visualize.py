import importlib.util
from pathlib import Path
import unittest
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
SPEC = importlib.util.spec_from_file_location('dual_visualize', ROOT / 'scripts/visualize.py')
visualize = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(visualize)


class VisualizeTests(unittest.TestCase):
    def row(self, arm, category, identifier, depth, status='ok'):
        return {'arm': arm, 'category': category, 'id': identifier, 'status': status,
                'split': 'test', 'mean_positive_depth_m': depth}

    def test_choose_requires_both_arms_and_selects_worst_baseline_by_category(self):
        rows = [self.row('selected-init', 'severe', 'a', .01), self.row('joint-full', 'severe', 'a', .002),
                self.row('selected-init', 'severe', 'b', .02), self.row('joint-full', 'severe', 'b', .01),
                self.row('selected-init', 'hug', 'c', .005), self.row('joint-full', 'hug', 'c', .001),
                self.row('selected-init', 'separated', 'd', .0), self.row('joint-full', 'separated', 'd', .0),
                self.row('selected-init', 'severe', 'e', .03), self.row('joint-full', 'severe', 'e', .03, 'missing')]
        chosen = visualize.choose_panels(rows)
        self.assertEqual([row['category'] for row in chosen], ['separated', 'hug', 'severe'])
        self.assertEqual(chosen[2]['id'], 'b')

    def test_choose_fails_when_category_has_no_common_valid_frame(self):
        rows = [self.row('selected-init', 'severe', 'a', .01), self.row('joint-full', 'severe', 'a', .002)]
        with self.assertRaises(ValueError):
            visualize.choose_panels(rows)


if __name__ == '__main__':
    unittest.main()
