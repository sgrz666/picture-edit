"""Exact likelihood support and rotation diagnostics for SMPL-X body poses."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.linalg import solve_triangular
from scipy.spatial.transform import Rotation

JOINTS = 21
DIM = JOINTS * 3


def exact_velocity_trace(model):
    """Propagate the spatial Jacobian of the coursework SiLU MLP by chain rule."""
    first, act1, second, act2, third, act3, last = model.net
    if not all(isinstance(act, torch.nn.SiLU) for act in (act1, act2, act3)):
        raise TypeError("This exact trace expects three SiLU activations")
    parameter = first.weight

    def silu_derivative(x):
        sigmoid = torch.sigmoid(x)
        return sigmoid * (1 + x * (1 - sigmoid))

    @torch.inference_mode()
    def evaluate(x, t):
        position = torch.as_tensor(np.ascontiguousarray(x), dtype=parameter.dtype, device=parameter.device)
        time = torch.full((len(position), 1), t, dtype=position.dtype, device=position.device)
        a = first(torch.cat((position, time), dim=1))
        b = second(act1(a))
        c = third(act2(b))
        jacobian = silu_derivative(a).unsqueeze(-1) * parameter[:, :-1]
        jacobian = silu_derivative(b).unsqueeze(-1) * (second.weight @ jacobian)
        jacobian = silu_derivative(c).unsqueeze(-1) * (third.weight @ jacobian)
        return last(act3(c)).cpu().numpy(), torch.einsum("ij,bji->b", last.weight, jacobian).cpu().numpy()

    return evaluate


def normalization(train):
    return train.mean(axis=0), np.where(train.std(axis=0) > 1e-12, train.std(axis=0), 1.0)


@dataclass(frozen=True)
class Gaussian:
    mean: np.ndarray
    chol: np.ndarray

    def sample(self, rng, count):
        return self.mean + rng.standard_normal((count, len(self.mean))) @ self.chol.T

    def logpdf(self, x):
        whitened = solve_triangular(self.chol, (x - self.mean).T, lower=True).T
        return -0.5 * (len(self.mean) * np.log(2 * np.pi) + (whitened**2).sum(axis=1)) - np.log(
            self.chol.diagonal()
        ).sum()


def fit_gaussian(train):
    mean, scale = normalization(train)
    normalized = (train - mean) / scale
    covariance = normalized.T @ normalized / len(normalized)
    covariance += 0.005 * np.eye(len(mean))
    return Gaussian(mean, np.linalg.cholesky(covariance) * scale[:, None])


def chart_membership(poses):
    rotvecs = poses.reshape(-1, JOINTS, 3)
    return (np.linalg.norm(rotvecs, axis=2) <= np.pi + 1e-8).all(axis=1)


def principal_angles_deg(poses):
    lengths = np.linalg.norm(poses.reshape(-1, JOINTS, 3), axis=2)
    return np.degrees(np.arccos(np.clip(np.cos(lengths), -1.0, 1.0)))


class GeodesicBank:
    """Per-pose nearest neighbor under RMS geodesic angle across 21 joints."""

    def __init__(self, poses, device):
        self.device = device
        self.reference = self._quaternions(poses).transpose(1, 2).contiguous()

    def _quaternions(self, poses):
        xyzw = Rotation.from_rotvec(poses.reshape(-1, 3)).as_quat().reshape(-1, JOINTS, 4)
        return torch.as_tensor(xyzw, dtype=torch.float32, device=self.device).transpose(0, 1).contiguous()

    @torch.inference_mode()
    def nearest_degrees(self, poses, batch_size=128):
        queries = self._quaternions(poses)
        lengths = []
        for batch in queries.split(batch_size, dim=1):
            inner = torch.bmm(batch, self.reference)
            inner.abs_().clamp_(max=1.0).acos_().square_()
            best = inner.mean(dim=0).amin(dim=1).sqrt_() * (360 / np.pi)
            lengths.append(best.cpu().numpy())
        return np.concatenate(lengths)


def video_bootstrap(values, groups, seed, resamples=2000):
    """Frame-weighted mean and video-group percentile interval."""
    if len(values) != len(groups) or not len(values):
        raise ValueError("Expected one nonempty set of values and aligned video groups")
    _, ids = np.unique(groups, return_inverse=True)
    count = np.bincount(ids)
    total = np.bincount(ids, weights=values)
    draw = np.random.default_rng(seed).integers(0, len(count), size=(resamples, len(count)))
    estimates = total[draw].sum(axis=1) / count[draw].sum(axis=1)
    return {"mean": float(np.mean(values)), "video_groups": len(count),
            "percentile_95": np.quantile(estimates, [0.025, 0.975]).tolist()}
