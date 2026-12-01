"""Synthetic targets with reproducible sampling and analytic log densities."""

import math
import operator

import numpy as np


_LOG_TWO_PI = math.log(2 * math.pi)
_MIXTURE_BATCH_ROWS = 512


def _as_points(x, dim):
    points = np.asarray(x, dtype=np.float64)
    if points.ndim == 0 or points.shape[-1] != dim:
        raise ValueError(f"Expected points with final dimension {dim}, got {points.shape}")
    return points


class _GaussianMixtureTarget:
    def __init__(self, name, weights, means, covariance):
        self.name = name
        self.means = np.asarray(means, dtype=np.float64)
        self.dim = self.means.shape[1]
        self.weights = np.asarray(weights, dtype=np.float64)
        self._cholesky = np.linalg.cholesky(covariance)
        self._whiteners = np.linalg.inv(self._cholesky)
        log_det_cholesky = np.log(np.diagonal(self._cholesky, axis1=-2, axis2=-1)).sum(axis=-1)
        self._component_constants = np.log(self.weights) - 0.5 * self.dim * _LOG_TWO_PI - log_det_cholesky

    def sample(self, rng, count):
        indices = rng.choice(len(self.weights), size=count, p=self.weights)
        standard_noise = rng.standard_normal((count, self.dim))
        noise = np.einsum("nij,nj->ni", self._cholesky[indices], standard_noise)
        return self.means[indices] + noise

    def _weighted_component_logpdf(self, rows):
        offsets = rows[:, None, :] - self.means
        whitened = np.einsum("kij,nkj->nki", self._whiteners, offsets)
        return self._component_constants - 0.5 * np.square(whitened).sum(axis=-1)

    def logpdf(self, x):
        points = _as_points(x, self.dim)
        rows = points.reshape(-1, self.dim)
        result = np.empty(len(rows), dtype=np.float64)
        for start in range(0, len(rows), _MIXTURE_BATCH_ROWS):
            batch = slice(start, start + _MIXTURE_BATCH_ROWS)
            result[batch] = np.logaddexp.reduce(self._weighted_component_logpdf(rows[batch]), axis=-1)
        return result.reshape(points.shape[:-1])


class _GMMTarget(_GaussianMixtureTarget):
    def mode_weights(self, x):
        """Return the mean posterior responsibility of each true mixture component."""
        rows = _as_points(x, self.dim).reshape(-1, self.dim)
        if len(rows) == 0:
            raise ValueError("Mode weights require at least one point")
        total = np.zeros_like(self.weights)
        for start in range(0, len(rows), _MIXTURE_BATCH_ROWS):
            component = self._weighted_component_logpdf(rows[start : start + _MIXTURE_BATCH_ROWS])
            normalizer = np.logaddexp.reduce(component, axis=-1, keepdims=True)
            total += np.exp(component - normalizer).sum(axis=0)
        return total / len(rows)


def _six_component_gmm():
    weights = [0.12, 0.18, 0.25, 0.16, 0.19, 0.10]
    means = [(-3, 0), (-1.5, 2.6), (1.5, 2.6), (3, 0), (1.5, -2.6), (-1.5, -2.6)]
    std = np.array([(0.35, 0.20), (0.45, 0.25), (0.40, 0.22), (0.55, 0.25), (0.42, 0.18), (0.32, 0.24)])
    angles = np.pi * np.array([0, 1 / 6, 1 / 3, 0, -1 / 6, -1 / 3])
    cosine, sine = np.cos(angles), np.sin(angles)
    rotations = np.stack((cosine, -sine, sine, cosine), axis=-1).reshape(-1, 2, 2)
    scaled_rotations = rotations * std[:, None, :]
    covariance = scaled_rotations @ scaled_rotations.transpose(0, 2, 1)
    return _GMMTarget("gmm", weights, means, covariance)


def _noisy_curve(name):
    grid_size = 256
    u = (np.arange(grid_size) + 0.5) / grid_size
    if name == "moons":
        arm = np.column_stack((np.cos(np.pi * u), np.sin(np.pi * u)))
        reflected = np.array([1, 0.5]) - arm
    else:
        radius = 0.2 + 1.6 * u
        arm = radius[:, None] * np.column_stack((np.cos(2 * np.pi * u), np.sin(2 * np.pi * u)))
        reflected = -arm
    means = np.concatenate((arm, reflected), axis=0)
    weights = np.full(len(means), 1 / len(means))
    covariance = np.broadcast_to(0.08**2 * np.eye(2), (len(means), 2, 2))
    return _GaussianMixtureTarget(name, weights, means, covariance)


class _BananaTarget:
    name = "banana"
    beta = 0.8
    scale = math.sqrt(1 + 2 * beta**2)

    def __init__(self, dim):
        self.dim = dim

    def sample(self, rng, count):
        points = rng.standard_normal((count, self.dim))
        x = points[:, ::2]
        y = points[:, 1::2]
        y[:] = (y + self.beta * (x**2 - 1)) / self.scale
        return points

    def logpdf(self, x):
        points = _as_points(x, self.dim)
        u = points[..., ::2]
        v = self.scale * points[..., 1::2] - self.beta * (u**2 - 1)
        normal_logpdf = -0.5 * (u**2 + v**2).sum(axis=-1) - 0.5 * self.dim * _LOG_TWO_PI
        return normal_logpdf + (self.dim // 2) * math.log(self.scale)


def make_target(name, dim=2):
    """Construct a benchmark target in its original coordinate system."""
    dim = operator.index(dim)
    if name == "banana":
        if dim <= 0 or dim % 2:
            raise ValueError("Banana dimension must be positive and even")
        return _BananaTarget(dim)
    if name not in {"gmm", "moons", "spiral"}:
        raise ValueError(f"Unknown target: {name!r}")
    if dim != 2:
        raise ValueError(f"{name!r} is a two-dimensional target")
    if name == "gmm":
        return _six_component_gmm()
    return _noisy_curve(name)
