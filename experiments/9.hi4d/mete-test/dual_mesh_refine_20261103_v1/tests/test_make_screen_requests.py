import importlib.util
from pathlib import Path
import unittest
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
SPEC = importlib.util.spec_from_file_location('make_screen_requests', ROOT / 'scripts/make_screen_requests.py')
maker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(maker)


class ScreenRequestTests(unittest.TestCase):
    def test_six_requests_only_change_two_optimizers(self):
        base = {'schema': 'dual_mesh_refine_v1', 'optimization': {'learning_rate': .003, 'collision_weight': 5.}}
        configs = maker.screen_requests(base)
        self.assertEqual(len(configs), 6)
        self.assertEqual(len({config['config_id'] for config in configs}), 6)
        for config in configs:
            self.assertEqual(config['request']['schema'], 'dual_mesh_refine_v1')
            self.assertIn('learning_rate', config['request']['optimization'])
            self.assertIn('collision_weight', config['request']['optimization'])
        self.assertEqual({config['request']['optimization']['learning_rate'] for config in configs}, {0.001, 0.003})
        self.assertEqual({config['request']['optimization']['collision_weight'] for config in configs}, {1.0, 5.0, 20.0})


if __name__ == '__main__':
    unittest.main()
