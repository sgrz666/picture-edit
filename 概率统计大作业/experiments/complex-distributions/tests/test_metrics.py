import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


class MetricTests(unittest.TestCase):
    def test_sliced_distance_reduces_to_paired_quantiles_in_one_dimension(self):
        from metrics import sliced_w1

        first = np.array([[3.0], [0.0], [1.0]])
        second = np.array([[2.0], [1.0], [4.0]])
        self.assertAlmostEqual(sliced_w1(first, second, np.ones((1, 1))), 1.0)

    def test_kl_uses_pointwise_log_density_ratios_and_preserves_its_sign(self):
        from metrics import density_metrics

        truth = np.array([-2.0, -1.0, -3.0])
        estimate = np.array([-1.0, -1.0, -2.0])
        result = density_metrics(estimate, truth, 2)
        self.assertAlmostEqual(result["kl_per_dim"], -1 / 3)
        self.assertAlmostEqual(result["nll_per_dim"], 2 / 3)
        self.assertAlmostEqual(result["kl_mc_se_per_dim"], 1 / 6)

    def test_block_moment_recovers_target_statistic_from_identical_samples(self):
        from metrics import block_moment_gap

        observations = np.array([[-2.0, 3.0], [0.0, -1.0], [1.0, 1.0]])
        self.assertEqual(block_moment_gap(observations, observations), 0)

    def test_hutchinson_trace_is_exact_for_a_diagonal_linear_field(self):
        from likelihood import hutchinson_field

        class DiagonalField(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.diagonal = torch.nn.Parameter(torch.tensor([2.0, -0.5, 1.0]))

            def forward(self, x, t):
                return x * self.diagonal

        field = hutchinson_field(DiagonalField(), np.random.default_rng(7), 4, 3)
        observations = np.arange(12.0).reshape(4, 3)
        prediction, trace = field(observations, 0.8)
        np.testing.assert_allclose(prediction, observations * [2.0, -0.5, 1.0])
        np.testing.assert_allclose(trace, np.full(4, 2.5))


if __name__ == "__main__":
    unittest.main()
