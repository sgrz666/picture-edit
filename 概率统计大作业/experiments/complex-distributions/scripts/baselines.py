"""Density baselines with training-only scaling and caller-seeded sampling."""

import math
import time
import warnings

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KernelDensity
from torch import nn


_KDE_MULTIPLIERS = (0.5, 0.75, 1.0, 1.5, 2.0)
_KDE_BATCH_ROWS = 256
_GMM_FULL_COMPONENTS = (1, 4, 6, 8, 12)
_GMM_DIAG_COMPONENTS = (1, 4, 8)
_COUPLINGS = 4
_HIDDEN = 128
_LOG_SCALE_BOUND = 1.5
_LEARNING_RATE = 0.001


class _Baseline:
    def __init__(self, score, draw, mean, scale, details):
        self._score = score
        self._draw = draw
        self._mean = mean
        self._scale = scale
        self._log_scale_sum = float(np.log(scale).sum())
        self.details = details

    def logpdf(self, x):
        points = np.asarray(x, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != len(self._mean):
            raise ValueError(f"Expected points of shape (n, {len(self._mean)}), got {points.shape}")
        if len(points) == 0:
            return np.empty(0)
        return self._score((points - self._mean) / self._scale) - self._log_scale_sum

    def sample(self, rng, count):
        return self._draw(rng, count) * self._scale + self._mean


class _AffineCoupling(nn.Module):
    def __init__(self, dim, parity):
        super().__init__()
        columns = torch.arange(dim)
        fixed = columns[parity::2]
        changed = columns[1 - parity::2]
        self.register_buffer("fixed", fixed)
        self.register_buffer("changed", changed)
        self.net = nn.Sequential(
            nn.Linear(len(fixed), _HIDDEN), nn.SiLU(),
            nn.Linear(_HIDDEN, _HIDDEN), nn.SiLU(),
            nn.Linear(_HIDDEN, 2 * len(changed)),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, *, inverse=False):
        raw_scale, shift = self.net(x.index_select(1, self.fixed)).chunk(2, dim=1)
        log_scale = _LOG_SCALE_BOUND * raw_scale.tanh()
        values = x.index_select(1, self.changed)
        if inverse:
            values = (values - shift) * (-log_scale).exp()
            log_scale = -log_scale
        else:
            values = values * log_scale.exp() + shift
        return x.index_copy(1, self.changed, values), log_scale.sum(dim=1)


class _RealNVP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.layers = nn.ModuleList(_AffineCoupling(dim, j % 2) for j in range(_COUPLINGS))

    def forward(self, latent):
        x = latent
        logdet = x.new_zeros(len(x))
        for layer in self.layers:
            x, adjustment = layer(x)
            logdet = logdet + adjustment
        return x, logdet

    def inverse(self, x):
        logdet = x.new_zeros(len(x))
        for layer in reversed(self.layers):
            x, adjustment = layer(x, inverse=True)
            logdet = logdet + adjustment
        return x, logdet

    def log_prob(self, x):
        latent, logdet = self.inverse(x)
        return -0.5 * (latent.square().sum(dim=1) + self.dim * math.log(2 * math.pi)) + logdet


def _kde_scores(model, x):
    return np.concatenate([
        model.score_samples(x[start : start + _KDE_BATCH_ROWS])
        for start in range(0, len(x), _KDE_BATCH_ROWS)
    ])


def _fit_kde(train, validation, log_scale_sum):
    started = time.perf_counter()
    dim = train.shape[1]
    scott = len(train) ** (-1.0 / (dim + 4))
    candidates = []
    best = None
    for multiple in _KDE_MULTIPLIERS:
        bandwidth = multiple * scott
        model = KernelDensity(bandwidth=bandwidth, kernel="gaussian").fit(train)
        nll = float(-_kde_scores(model, validation).mean() + log_scale_sum)
        candidates.append({"bandwidth": bandwidth, "validation_nll": nll})
        if best is None or nll < best[0]:
            best = nll, model
    nll, model = best

    def draw(rng, count):
        centers = train[rng.integers(len(train), size=count)]
        return centers + model.bandwidth * rng.standard_normal((count, dim))

    return lambda x: _kde_scores(model, x), draw, {
        "bandwidth": model.bandwidth,
        "validation_nll": nll,
        "candidates": candidates,
        "kernel": "gaussian",
        "fit_seconds": time.perf_counter() - started,
    }


def _fit_gmm(train, validation, log_scale_sum, seed):
    started = time.perf_counter()
    dim = train.shape[1]
    full = dim == 2
    covariance_type = "full" if full else "diag"
    grid = _GMM_FULL_COMPONENTS if full else _GMM_DIAG_COMPONENTS
    n_init, max_iter, regularization = 2, 100, 1e-5
    candidates = []
    best = None
    for components in grid:
        if components > len(train):
            continue
        model = GaussianMixture(
            n_components=components, covariance_type=covariance_type, reg_covar=regularization,
            random_state=seed, n_init=n_init, max_iter=max_iter,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(train)
        nll = float(-model.score(validation) + log_scale_sum)
        candidates.append({
            "components": components, "validation_nll": nll,
            "converged": bool(model.converged_), "iterations": int(model.n_iter_),
        })
        if best is None or nll < best[0]:
            best = nll, model
    nll, model = best
    factors = np.linalg.cholesky(model.covariances_) if full else np.sqrt(model.covariances_)

    def draw(rng, count):
        components = rng.choice(model.n_components, size=count, p=model.weights_)
        noise = rng.standard_normal((count, dim))
        if full:
            offsets = np.einsum("nij,nj->ni", factors[components], noise)
        else:
            offsets = factors[components] * noise
        return model.means_[components] + offsets

    return model.score_samples, draw, {
        "components": model.n_components,
        "covariance_type": covariance_type,
        "validation_nll": nll,
        "candidates": candidates,
        "converged": bool(model.converged_),
        "n_init": n_init,
        "max_iter": max_iter,
        "reg_covar": regularization,
        "fit_seconds": time.perf_counter() - started,
    }


def _fit_realnvp(train, validation, log_scale_sum, seed, steps, batch_size, device):
    started = time.perf_counter()
    dim = train.shape[1]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = _RealNVP(dim).to(device=device)
    rows = torch.as_tensor(train, dtype=torch.float32, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=_LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=_LEARNING_RATE * 0.1,
    )
    generator = torch.Generator().manual_seed(seed ^ 0x043781D)
    example_count = steps * batch_size
    passes = math.ceil(example_count / len(rows))
    order = torch.cat([torch.randperm(len(rows), generator=generator) for _ in range(passes)])
    order = order[:example_count].to(device=device)
    for indices in order.split(batch_size):
        loss = -model.log_prob(rows[indices]).mean() / dim
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
    model.eval()
    model_device = rows.device

    @torch.inference_mode()
    def score(x):
        points = torch.as_tensor(x, dtype=torch.float32, device=model_device)
        return model.log_prob(points).cpu().numpy().astype(np.float64)

    @torch.inference_mode()
    def draw(rng, count):
        latent = torch.as_tensor(rng.standard_normal((count, dim)), dtype=torch.float32, device=model_device)
        return model(latent)[0].cpu().numpy()

    return score, draw, {
        "steps": steps,
        "batch_size": batch_size,
        "examples_seen": example_count,
        "distinct_rows_seen": min(example_count, len(train)),
        "effective_epochs": example_count / len(train),
        "couplings": _COUPLINGS,
        "hidden_width": _HIDDEN,
        "log_scale_bound": _LOG_SCALE_BOUND,
        "initial_learning_rate": _LEARNING_RATE,
        "learning_rate_schedule": "cosine_to_0.1_initial",
        "parameters": sum(p.numel() for p in model.parameters()),
        "validation_nll": float(-score(validation).mean() + log_scale_sum),
        "device": str(model_device),
        "fit_seconds": time.perf_counter() - started,
    }


def fit_baselines(train, validation, *, seed, steps, batch_size, device="cpu"):
    """Fit baselines from raw train and validation arrays and return raw-coordinate models."""
    train = np.asarray(train, dtype=np.float64)
    validation = np.asarray(validation, dtype=np.float64)
    if train.ndim != 2 or train.shape[0] < 2 or train.shape[1] < 2:
        raise ValueError("Expected at least two training rows and two coordinates")
    if validation.ndim != 2 or validation.shape[1] != train.shape[1] or not len(validation):
        raise ValueError("Expected a nonempty validation set with the same dimension as training")
    if not np.isfinite(train).all() or not np.isfinite(validation).all():
        raise ValueError("Expected finite training and validation coordinates")
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch_size must be positive")

    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    log_scale_sum = float(np.log(scale).sum())
    train = (train - mean) / scale
    validation = (validation - mean) / scale

    fits = {}
    if train.shape[1] == 2:
        fits["kde"] = _fit_kde(train, validation, log_scale_sum)
    fits["gmm"] = _fit_gmm(train, validation, log_scale_sum, seed)
    fits["realnvp"] = _fit_realnvp(train, validation, log_scale_sum, seed, steps, batch_size, device)
    evaluation = {
        "train_count": len(train),
        "validation_count": len(validation),
        "log_scale_sum": log_scale_sum,
    }
    return {
        name: _Baseline(score, draw, mean, scale, {**details, **evaluation})
        for name, (score, draw, details) in fits.items()
    }
