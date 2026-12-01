import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.limits = threadpool_limits(limits=2)
        cls.limits.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.limits.__exit__(None, None, None)
        torch.set_num_threads(cls.previous_threads)

    def test_realnvp_recovers_latents_and_has_the_analytic_log_jacobian(self):
        from baselines import _RealNVP

        generator = torch.Generator().manual_seed(3)
        model = _RealNVP(3).double()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.uniform_(-0.2, 0.2, generator=generator)
        latent = torch.randn((5, 3), dtype=torch.float64, generator=generator)
        points, forward_logdet = model(latent)
        recovered, inverse_logdet = model.inverse(points)
        torch.testing.assert_close(recovered, latent)
        torch.testing.assert_close(inverse_logdet, -forward_logdet)
        jacobian = torch.autograd.functional.jacobian(lambda row: model(row[None])[0][0], latent[0])
        exact = torch.linalg.slogdet(jacobian).logabsdet
        torch.testing.assert_close(forward_logdet[0], exact)
        self.assertGreater(abs(exact.item()), 1e-3)
        base_logprob = -0.5 * (latent.square().sum(dim=1) + 3 * math.log(2 * math.pi))
        torch.testing.assert_close(model.log_prob(points), base_logprob - forward_logdet)

    def test_two_dimensional_models_have_batched_density_and_seeded_samples(self):
        from baselines import fit_baselines

        rng = np.random.default_rng(7)
        train = rng.normal(size=(200, 2)) * [1.5, 0.6] + [10, -4]
        validation = rng.normal(size=(32, 2)) * [1.5, 0.6] + [10, -4]
        models = fit_baselines(train, validation, seed=3, steps=4, batch_size=16, device="cpu")
        self.assertEqual(set(models), {"kde", "gmm", "realnvp"})
        for name, model in models.items():
            with self.subTest(model=name):
                log_density = model.logpdf(validation)
                samples = model.sample(np.random.default_rng(5), 32)
                self.assertEqual(log_density.shape, (len(validation),))
                self.assertEqual(samples.shape, validation.shape)
                self.assertTrue(np.isfinite(log_density).all())
                self.assertTrue(np.isfinite(samples).all())
                np.testing.assert_array_equal(samples, model.sample(np.random.default_rng(5), 32))
                self.assertAlmostEqual(model.details["validation_nll"], -log_density.mean())
                json.dumps(model.details, allow_nan=False)

        self.assertEqual(models["gmm"].details["covariance_type"], "full")
        self.assertEqual(models["realnvp"].details["device"], "cpu")
        for name, parameter in (("kde", "bandwidth"), ("gmm", "components")):
            details = models[name].details
            best = min(details["candidates"], key=lambda row: row["validation_nll"])
            self.assertEqual(details[parameter], best[parameter])

        kde = models["kde"]
        scale = train.std(axis=0)
        bandwidth = kde.details["bandwidth"]
        offsets = (validation[0] - train) / (bandwidth * scale)
        kernel_logpdf = -0.5 * np.sum(offsets**2, axis=1) - np.log(2 * np.pi * bandwidth**2)
        expected = np.logaddexp.reduce(kernel_logpdf) - math.log(len(train)) - np.log(scale).sum()
        self.assertAlmostEqual(kde.logpdf(validation[:1])[0], expected, places=10)
        np.testing.assert_allclose(kde.logpdf(np.tile(validation, (10, 1))), np.tile(kde.logpdf(validation), 10))

    def test_high_dimensional_gmm_is_diagonal_and_kde_is_omitted(self):
        from baselines import fit_baselines

        rng = np.random.default_rng(42)
        train = rng.normal(size=(52, 8))
        validation = rng.normal(size=(11, 8))
        models = fit_baselines(train, validation, seed=2, steps=4, batch_size=16)
        self.assertEqual(set(models), {"gmm", "realnvp"})
        self.assertEqual(models["gmm"].details["covariance_type"], "diag")
        self.assertEqual(models["realnvp"].details["examples_seen"], 64)
        self.assertEqual(models["realnvp"].details["distinct_rows_seen"], len(train))
        self.assertEqual(models["gmm"].sample(rng, 11).shape, validation.shape)
        self.assertTrue(np.isfinite(models["realnvp"].logpdf(validation)).all())


if __name__ == "__main__":
    unittest.main()
