import importlib.util
from pathlib import Path
import unittest
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
SPEC = importlib.util.spec_from_file_location('dual_selection', ROOT / 'scripts/select_candidates.py')
selection = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(selection)
K = np.array([[100., 0., 0.], [0., 100., 0.], [0., 0., 1.]])
CFG = {'confidence': .3, 'minimum_matched_joints': 4, 'match_max_cost': .35,
       'duplicate_pelvis_m': .12, 'duplicate_pose_m': .08, 'duplicate_box_iomin': .5,
       'minimum_detection_score': .25}


def candidate(x, score=.9):
    joints = np.zeros((127, 3)); joints[:, 2] = 1.
    joints[selection.SMPL_IDS, 0] = np.arange(12) * .03 + x
    joints[0] = [x, 0., 1.]
    return {'score': score, 'bbox_orig': np.array([x * 100 - 10, -10, x * 100 + 50, 50.]),
            'j3d': joints, 'transl_pelvis': joints[0]}


def observation(x):
    return {'bbox': [x * 100 - 10, -10, x * 100 + 50, 50.],
            'xy': (np.arange(12)[:, None] * [3., 0.] + [x * 100, 0.]).tolist(),
            'scores': [1.] * 12, 'joint_names': list(selection.BODY_NAMES)}


class SelectionTests(unittest.TestCase):
    def test_duplicate_candidates_cannot_become_two_people(self):
        result = selection.select_people([candidate(0), candidate(.01)], [], K, CFG)
        self.assertEqual(result['status'], 'insufficient_observation')
        self.assertEqual(result['candidate_indices'], [])

    def test_two_consistent_people_are_selected(self):
        result = selection.select_people([candidate(0), candidate(2)], [observation(0), observation(2)], K, CFG)
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(result['candidate_indices'], [0, 1])
        self.assertEqual(result['observation_indices'], [0, 1])
        self.assertEqual(result['basis'], 'sapiens_consistent')

    def test_forced_cross_person_observation_swap_has_high_matching_cost(self):
        candidates = [candidate(0), candidate(2)]
        observations = [observation(0), observation(2)]
        correct = [selection.match_cost(candidates[i], observations[i], K, CFG) for i in range(2)]
        swapped = [selection.match_cost(candidates[i], observations[1 - i], K, CFG) for i in range(2)]
        self.assertLess(max(correct), CFG['match_max_cost'])
        self.assertGreater(min(swapped), CFG['match_max_cost'])
        result = selection.select_people(candidates, observations[::-1], K, CFG)
        self.assertEqual(result['observation_indices'], [1, 0])

    def test_one_observation_falls_back_without_copying_candidate(self):
        result = selection.select_people([candidate(0), candidate(2)], [observation(0)], K, CFG)
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(result['basis'], 'multihmr_score_fallback')
        self.assertEqual(result['observation_indices'], [0, None])

    def test_low_score_or_single_candidate_is_insufficient(self):
        for candidates in ([candidate(0)], [candidate(0, .1), candidate(2, .1)]):
            result = selection.select_people(candidates, [], K, CFG)
            self.assertEqual(result['status'], 'insufficient_observation')


if __name__ == '__main__':
    unittest.main()
