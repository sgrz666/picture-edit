import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


class GroupCVTest(unittest.TestCase):
    def test_assigns_each_frame_to_one_held_out_fold(self):
        from run_group_cv import assign_folds, split_fold

        sizes = [11 + (6 * index) % 19 for index in range(26)]
        groups = np.repeat([f"g{index:02d}" for index in range(26)], sizes)
        rows = np.arange(len(groups), dtype=np.float64)[:, None]
        folds = assign_folds(groups)
        self.assertEqual(folds, assign_folds(groups[::-1]))
        self.assertEqual(sorted(map(len, folds)), [5, 5, 5, 5, 6])
        held_out = []
        for index in range(5):
            split, split_groups = split_fold(rows, groups, folds, index)
            train, val, test = (set(split_groups[name]) for name in ("train", "val", "test"))
            self.assertEqual(test, set(folds[index]))
            self.assertEqual(val, set(folds[(index + 1) % 5]))
            self.assertFalse(train & val or train & test or val & test)
            self.assertEqual(train | val | test, set(groups))
            self.assertEqual(sum(map(len, split.values())), len(rows))
            held_out.extend(split["test"][:, 0])
        np.testing.assert_array_equal(sorted(held_out), rows[:, 0])

    def test_frame_and_video_group_weights_differ(self):
        from run_group_cv import reduce_method

        grouped = [{"group": "a", "frames": 1, "mean": -4.0},
                   {"group": "b", "frames": 9, "mean": -2.0},
                   {"group": "c", "frames": 2, "mean": 0.0}]
        observed = reduce_method(grouped)
        self.assertAlmostEqual(observed["frame_pooled_nll_nats_per_dim"], -22 / 12)
        self.assertAlmostEqual(observed["equal_group_nll_nats_per_dim"], -2.0)

    def test_reduction_rejects_duplicate_test_group(self):
        from run_group_cv import reduce_method

        grouped = [{"group": "a", "frames": 4, "mean": -1.0},
                   {"group": "a", "frames": 2, "mean": -2.0}]
        with self.assertRaisesRegex(ValueError, "Duplicate test group"):
            reduce_method(grouped)


if __name__ == "__main__":
    unittest.main()
