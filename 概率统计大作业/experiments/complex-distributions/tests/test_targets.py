import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


class TargetTests(unittest.TestCase):
    def test_sampling_and_log_density_shapes(self):
        from targets import make_target

        cases = [("gmm", 2), ("moons", 2), ("spiral", 2)]
        cases += [("banana", dim) for dim in (8, 16, 32, 64, 128)]
        for name, dim in cases:
            with self.subTest(name=name, dim=dim):
                target = make_target(name, dim)
                self.assertEqual((target.name, target.dim), (name, dim))
                sample = target.sample(np.random.default_rng(101), 17)
                self.assertEqual(sample.shape, (17, dim))
                self.assertEqual(target.logpdf(sample).shape, (17,))
                self.assertTrue(np.isfinite(target.logpdf(sample)).all())
                np.testing.assert_array_equal(sample, target.sample(np.random.default_rng(101), 17))
                self.assertEqual(target.sample(np.random.default_rng(101), 0).shape, (0, dim))

    def test_banana_density_includes_inverse_jacobian(self):
        from targets import make_target

        latent = np.array([
            [0.2, -0.9, 0.0, 0.0, 1.4, 1.0, 0.3, 0.2],
            [-1.1, 0.5, 1.0, -1.0, 3.0, -4.0, 0.0, 1.3],
        ])
        scale = np.sqrt(1 + 2 * 0.8**2)
        points = latent.copy()
        points[:, 1::2] = (latent[:, 1::2] + 0.8 * (latent[:, ::2] ** 2 - 1)) / scale
        expected = -0.5 * (latent**2).sum(axis=1) - 4 * np.log(2 * np.pi) + 4 * np.log(scale)
        np.testing.assert_allclose(make_target("banana", 8).logpdf(points), expected, atol=1e-12)

    def test_banana_sampler_recovers_standard_normal_after_inversion(self):
        from targets import make_target

        sample = make_target("banana", 8).sample(np.random.default_rng(211), 20_000)
        lhs = sample[:, ::2]
        rhs = np.sqrt(1 + 2 * 0.8**2) * sample[:, 1::2] - 0.8 * (lhs**2 - 1)
        latent = np.stack((lhs, rhs), axis=-1).reshape(sample.shape)
        np.testing.assert_allclose(latent.mean(axis=0), 0, atol=0.025)
        np.testing.assert_allclose(np.cov(latent, rowvar=False), np.eye(8), atol=0.035)

    def test_two_dimensional_densities_integrate_to_one(self):
        from targets import make_target

        grid = np.linspace(-6, 6, 151)
        xx, yy = np.meshgrid(grid, grid)
        points = np.column_stack((xx.ravel(), yy.ravel()))
        for name in ("gmm", "moons", "spiral"):
            with self.subTest(name=name):
                density = np.exp(make_target(name).logpdf(points)).reshape(xx.shape)
                mass = np.trapezoid(np.trapezoid(density, x=grid, axis=1), x=grid)
                self.assertAlmostEqual(float(mass), 1.0, places=5)

    def test_curve_densities_are_symmetric_under_arm_reflection(self):
        from targets import make_target

        points = np.array([[0.3, 0.4], [-0.7, 1.1], [2.0, -1.0]])
        for name, reflection_shift in (("moons", [1.0, 0.5]), ("spiral", [0.0, 0.0])):
            with self.subTest(name=name):
                target = make_target(name)
                np.testing.assert_allclose(target.logpdf(points), target.logpdf(reflection_shift - points))

    def test_gmm_soft_mode_mass_recovers_prior_weights(self):
        from targets import make_target

        target = make_target("gmm")
        expected = [0.12, 0.18, 0.25, 0.16, 0.19, 0.10]
        np.testing.assert_array_equal(target.weights, expected)
        sample = target.sample(np.random.default_rng(307), 30_000)
        mass = target.mode_weights(sample)
        np.testing.assert_allclose(mass, expected, atol=0.009)
        self.assertAlmostEqual(float(mass.sum()), 1.0)

    def test_factory_rejects_unknown_target_and_incompatible_dimension(self):
        from targets import make_target

        for name, dim in (("unknown", 2), ("gmm", 8), ("moons", 4), ("spiral", 1), ("banana", 3), ("banana", 0)):
            with self.subTest(name=name, dim=dim), self.assertRaises(ValueError):
                make_target(name, dim)


if __name__ == "__main__":
    unittest.main()
