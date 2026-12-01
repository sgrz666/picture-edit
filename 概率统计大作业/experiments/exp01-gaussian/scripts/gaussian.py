"""Analytic Gaussian Flow Matching fields and float64 ODE solvers."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GaussianCase:
    mean: np.ndarray
    covariance: np.ndarray

    def __post_init__(self):
        eigenvalues, eigenvectors = np.linalg.eigh(self.covariance)
        object.__setattr__(self, "eigenvalues", eigenvalues)
        object.__setattr__(self, "eigenvectors", eigenvectors)

    @property
    def dim(self):
        return len(self.mean)

    def path_eigenvalues(self, t):
        t = np.asarray(t)[..., None]
        return (1 - t)**2 + t**2 * self.eigenvalues

    def path_moments(self, t):
        path_cov = (1 - t)**2 * np.eye(self.dim) + t**2 * self.covariance
        return t * self.mean, path_cov

    def exact_flow(self, x0, t):
        u = self.eigenvectors
        return t * self.mean + (((x0 @ u) * np.sqrt(self.path_eigenvalues(t))) @ u.T)

    def jacobian_eigenvalues(self, t):
        t_array = np.asarray(t)[..., None]
        return (t_array * self.eigenvalues - (1 - t_array)) / self.path_eigenvalues(t)

    def field(self, x, t):
        t_array = np.asarray(t)[..., None]
        centered = x - t_array * self.mean
        u = self.eigenvectors
        return self.mean + (((centered @ u) * self.jacobian_eigenvalues(t)) @ u.T)

    def field_with_divergence(self, x, t):
        div = np.broadcast_to(self.jacobian_eigenvalues(t).sum(axis=-1), x.shape[:-1])
        return self.field(x, t), div

    def noise_floor(self, t):
        return (self.eigenvalues / self.path_eigenvalues(t)).mean(axis=-1)

    def uniform_noise_floor(self):
        return np.pi / 2 * np.sqrt(self.eigenvalues).mean()

    def logpdf(self, x, t=1.0):
        u = self.eigenvectors
        q = self.path_eigenvalues(t)
        centered = (x - t * self.mean) @ u
        return -0.5 * (self.dim * np.log(2 * np.pi) + np.log(q).sum() +
                       np.sum(centered**2 / q, axis=-1))


CASES = {
    "1d": GaussianCase(np.array([3.0]), np.array([[4.0]])),
    "2d": GaussianCase(np.array([3.0, -2.0]), np.array([[4.0, 1.2], [1.2, 1.5]])),
}


def integrate(field, x, t_start, t_end, steps, method):
    """Integrate dx/dt=field(x,t), advancing time with its signed step."""
    if method not in ("euler", "rk4"):
        raise ValueError(f"Unknown solver: {method!r}")
    if steps < 1:
        raise ValueError("steps must be positive")
    x = np.asarray(x, dtype=np.float64).copy()
    h = (t_end - t_start) / steps
    for step in range(steps):
        t = t_start + step * h
        k1 = field(x, t)
        if method == "euler":
            x += h * k1
        else:
            k2 = field(x + (h / 2) * k1, t + h / 2)
            k3 = field(x + (h / 2) * k2, t + h / 2)
            k4 = field(x + h * k3, t + h)
            x += (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def reverse_density(field_with_divergence, x1, steps, method):
    """Return reverse endpoints and log p_1 under the flow."""
    dim = x1.shape[1]
    initial = np.column_stack([x1, np.zeros(len(x1), dtype=np.float64)])

    def augmented(state, t):
        velocity, div = field_with_divergence(state[:, :dim], t)
        return np.column_stack([velocity, -div])

    recovered = integrate(augmented, initial, 1, 0, steps, method)
    x0 = recovered[:, :dim]
    logp0 = -0.5 * (dim * np.log(2 * np.pi) + np.sum(x0**2, axis=1))
    return x0, logp0 - recovered[:, -1]
