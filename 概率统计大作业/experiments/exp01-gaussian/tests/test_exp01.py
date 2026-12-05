import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


class GaussianFlowTest(unittest.TestCase):
    def test_scalar_oracle_and_conditional_noise(self):
        from gaussian import CASES

        case = CASES["1d"]
        x = np.array([[-1.5], [0.0], [2.2]])
        t = 0.37
        q = 5 * t**2 - 2 * t + 1
        np.testing.assert_allclose(case.field(x, t), 3 + (5 * t - 1) * (x - 3 * t) / q)
        np.testing.assert_allclose(case.exact_flow(x, t), 3 * t + np.sqrt(q) * x)
        self.assertAlmostEqual(case.noise_floor(t), 4 / q)
        self.assertAlmostEqual(case.uniform_noise_floor(), np.pi)

    def test_nondiagonal_oracle_matches_path_derivative(self):
        from gaussian import CASES

        case = CASES["2d"]
        x0 = np.array([[-1.5, 0.0], [0.0, 2.0], [2.2, 1.3]])
        t = 0.37
        x = case.exact_flow(x0, t)
        expected = (case.exact_flow(x0, t + 1e-6) - case.exact_flow(x0, t - 1e-6)) / 2e-6
        np.testing.assert_allclose(case.field(x, t), expected, rtol=1e-8, atol=1e-8)
        transform = case.exact_flow(np.eye(2), 1.0) - case.mean
        np.testing.assert_allclose(transform.T @ transform, case.covariance)
        self.assertGreater(abs(case.covariance[0, 1]), 0.5)

    def test_solvers_converge_with_expected_order(self):
        from gaussian import CASES, integrate

        case = CASES["2d"]
        x0 = np.array([[-1.5, 0.0], [0.0, 2.0], [2.2, 1.3]], dtype=np.float64)
        truth = case.exact_flow(x0, 1.0)
        for method, order in (("euler", 1), ("rk4", 4)):
            coarse = np.linalg.norm(integrate(case.field, x0, 0, 1, 64, method) - truth)
            fine = np.linalg.norm(integrate(case.field, x0, 0, 1, 128, method) - truth)
            self.assertAlmostEqual(np.log2(coarse / fine), order, delta=0.15)

    def test_reverse_density_subtracts_log_jacobian(self):
        from gaussian import CASES, reverse_density

        for case in CASES.values():
            x = np.stack([case.mean, case.mean + 1.0, case.mean - 1.0])
            x0, logp = reverse_density(case.field_with_divergence, x, 128, "rk4")
            np.testing.assert_allclose(logp, case.logpdf(x), atol=1e-8)
            np.testing.assert_allclose(case.exact_flow(x0, 1.0), x, atol=1e-8)
            self.assertAlmostEqual(
                case.logpdf(case.mean[None, :])[0],
                -(case.dim * np.log(2 * np.pi) + np.log(np.linalg.det(case.covariance))) / 2,
            )

    def test_mlp_shape_and_exact_divergence(self):
        import torch
        from learning import VelocityMLP, model_field

        torch.set_num_threads(1)
        torch.manual_seed(42)
        model = VelocityMLP(2).double()
        layers = [layer for layer in model.net if isinstance(layer, torch.nn.Linear)]
        self.assertEqual([(layer.in_features, layer.out_features) for layer in layers],
                         [(3, 256), (256, 256), (256, 256), (256, 2)])
        model.eval()
        x = np.array([[1.0, 2.0], [0.0, -2.0]])
        field = model_field(model)
        with_divergence = model_field(model, with_divergence=True)
        prediction, divergence = with_divergence(x, 0.3)
        np.testing.assert_allclose(prediction, field(x, 0.3))
        finite_difference = np.zeros(2)
        for axis in range(x.shape[1]):
            step = np.eye(2)[axis] * 1e-5
            finite_difference += (field(x + step, 0.3) - field(x - step, 0.3))[:, axis] / 2e-5
        np.testing.assert_allclose(divergence, finite_difference, atol=1e-8)

    def test_training_supports_fresh_gaussian_sources(self):
        import torch
        from learning import fit_model

        torch.set_num_threads(1)
        targets = np.arange(12, dtype=np.float32).reshape(6, 2) / 12
        first, first_history = fit_model(None, targets, seed=13, steps=2, batch_size=4, device="cpu")
        second, second_history = fit_model(None, targets, seed=13, steps=2, batch_size=4)
        self.assertEqual(first_history, second_history)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(first.parameters(), second.parameters())))
        self.assertEqual(next(first.parameters()).device.type, "cpu")

    def test_run_uses_fresh_output_directory(self):
        import tempfile
        from run_exp01 import create_run

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(ValueError):
                create_run(root, "../outside")
            run = create_run(root, "valid-id")
            self.assertTrue((run / "images").is_dir())
            sentinel = run / "results.json"
            sentinel.write_text("previous results", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                create_run(root, "valid-id")
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "previous results")


if __name__ == "__main__":
    unittest.main()
