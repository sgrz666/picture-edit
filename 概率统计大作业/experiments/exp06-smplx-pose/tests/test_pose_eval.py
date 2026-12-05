import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.stats import multivariate_normal

EXPERIMENTS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXPERIMENTS / "exp01-gaussian" / "scripts"))
sys.path.insert(0, str(EXPERIMENTS / "exp06-smplx-pose" / "scripts"))


class PoseEvaluationTest(unittest.TestCase):
    def test_exact_velocity_trace_matches_autograd(self):
        from learning import VelocityMLP, model_field
        from pose_eval import exact_velocity_trace

        torch.manual_seed(5)
        model = VelocityMLP(5).double()
        points = np.random.default_rng(4).normal(size=(6, 5))
        expected = model_field(model, with_divergence=True)(points, 0.62)
        actual = exact_velocity_trace(model)(points, 0.62)
        np.testing.assert_allclose(actual[0], expected[0], atol=1e-12)
        np.testing.assert_allclose(actual[1], expected[1], atol=1e-12)

    def test_regularized_gaussian_has_correct_raw_coordinate_log_density(self):
        from pose_eval import fit_gaussian

        rng = np.random.default_rng(17)
        data = rng.normal(size=(8, 3)) * [0.5, 2.0, 1.0] + [1.0, -0.4, 0.0]
        test = rng.normal(size=(3, 3))
        scale = data.std(axis=0)
        covariance = np.cov(data, rowvar=False, ddof=0) + np.diag(scale**2) * 0.005
        gaussian = fit_gaussian(data)
        expected = multivariate_normal.logpdf(test, mean=data.mean(axis=0), cov=covariance)
        np.testing.assert_allclose(gaussian.logpdf(test), expected)

    def test_so3_distance_distinguishes_valid_chart_from_equivalent_rotation(self):
        from pose_eval import GeodesicBank, chart_membership

        train = np.zeros((1, 63))
        samples = np.zeros((2, 63))
        samples[0, 0] = 2 * np.pi
        samples[1, 3] = np.pi / 2
        np.testing.assert_array_equal(chart_membership(samples), [False, True])
        distance = GeodesicBank(train, "cpu").nearest_degrees(samples)
        np.testing.assert_allclose(distance, [0.0, 90 / np.sqrt(21)], atol=1e-4)

    def test_cluster_bootstrap_keeps_whole_videos(self):
        from pose_eval import video_bootstrap

        result = video_bootstrap(np.array([1.0, 1.0, 1.0, 3.0]), np.array(["a", "a", "a", "b"]), seed=2)
        self.assertEqual(result["mean"], 1.5)
        self.assertEqual(result["video_groups"], 2)
        self.assertEqual(result["percentile_95"], [1.0, 3.0])


if __name__ == "__main__":
    unittest.main()
