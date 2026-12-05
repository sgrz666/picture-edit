"""Held-out density and sample comparisons for the synthetic benchmarks."""

import numpy as np


def sliced_w1(first, second, directions):
    """Average empirical W1 across fixed unit directions and equal sample sizes."""
    first_proj = np.sort(first @ directions.T, axis=0)
    second_proj = np.sort(second @ directions.T, axis=0)
    return float(np.mean(np.abs(first_proj - second_proj)))


def density_metrics(log_model, log_true, dim):
    if not np.isfinite(log_model).all() or not np.isfinite(log_true).all():
        raise FloatingPointError("Held-out log densities must be finite")
    log_ratio = (log_true - log_model) / dim
    return {
        "nll_per_dim": float(-np.mean(log_model) / dim),
        "true_nll_per_dim": float(-np.mean(log_true) / dim),
        "kl_per_dim": float(np.mean(log_ratio)),
        "kl_mc_se_per_dim": float(np.std(log_ratio, ddof=1) / np.sqrt(len(log_ratio))),
    }


def block_moment_gap(generated, truth):
    def statistic(data):
        u_squared = data[:, ::2] ** 2
        v = data[:, 1::2]
        return np.mean(u_squared * v, axis=0) - np.mean(u_squared, axis=0) * np.mean(v, axis=0)

    return float(np.mean(np.abs(statistic(generated) - statistic(truth))))


def sample_metrics(generated, truth, directions, block_directions=None):
    truth_cov = np.cov(truth, rowvar=False)
    model_cov = np.cov(generated, rowvar=False)
    results = {
        "sliced_w1": sliced_w1(generated, truth, directions),
        "mean_rmse": float(np.sqrt(np.mean((generated.mean(0) - truth.mean(0)) ** 2))),
        "relative_cov_frobenius": float(np.linalg.norm(model_cov - truth_cov) / np.linalg.norm(truth_cov)),
    }
    if block_directions is not None:
        results["block_sliced_w1"] = float(np.mean([
            sliced_w1(generated[:, i:i + 2], truth[:, i:i + 2], block_directions)
            for i in range(0, truth.shape[1], 2)
        ]))
        results["block_moment_gap"] = block_moment_gap(generated, truth)
    return results
