"""Conservative matching and translation-only refinement of two camera-space skeletons."""
import numpy as np
from scipy.optimize import least_squares


def project(xyz, k):
    uvw = np.asarray(xyz) @ np.asarray(k).T
    if np.any(uvw[:, 2] <= 0):
        raise ValueError('nonpositive camera depth')
    return uvw[:, :2] / uvw[:, 2, None]


def assign_people(predicted, observed, scores, scale):
    predicted, observed, scores = map(np.asarray, (predicted, observed, scores))
    if predicted.shape != (2, 12, 2) or observed.shape != (2, 12, 2):
        return None, {'status': 'invalid_person_count'}
    costs = np.full((2, 2), np.inf)
    for i in range(2):
        for j in range(2):
            valid = (scores[j] >= .5) & np.isfinite(observed[j]).all(1) & np.isfinite(predicted[i]).all(1)
            if valid.sum() >= 4:
                costs[i, j] = np.median(np.linalg.norm(predicted[i, valid] - observed[j, valid], axis=1))
    options = [(costs[0, 0] + costs[1, 1], [0, 1]), (costs[0, 1] + costs[1, 0], [1, 0])]
    options.sort(key=lambda x: x[0])
    best, other = options
    if not np.isfinite(best[0]) or not np.isfinite(other[0]) or other[0] - best[0] < .15 * scale:
        return None, {'status': 'ambiguous', 'costs': costs.tolist()}
    return best[1], {'status': 'matched', 'costs': costs.tolist()}


def refine_translation(xyz, observed, scores, k, scale, max_shift):
    xyz, observed, scores = map(np.asarray, (xyz, observed, scores))
    prediction = project(xyz, k)
    distance = np.linalg.norm(prediction - observed, axis=1)
    valid = (scores >= .5) & np.isfinite(observed).all(1) & (distance <= .3 * scale)
    if valid.sum() < 4 or max_shift <= 0:
        return xyz.copy(), {'status': 'unchanged', 'accepted_points': int(valid.sum())}
    def residual(delta):
        projected = project(xyz[valid] + delta, k)
        return np.r_[((projected - observed[valid]) / scale).ravel(), delta / max_shift * .1]
    # Bound the actual 3D displacement by parameterizing only x/y and clipping its norm.
    def bounded(delta):
        length = np.linalg.norm(delta)
        return delta * min(1., max_shift / max(length, 1e-12))
    opt = least_squares(lambda d: residual(bounded(d)), np.zeros(3), loss='soft_l1', max_nfev=100)
    shift = bounded(opt.x)
    if not opt.success or not np.isfinite(shift).all():
        return xyz.copy(), {'status': 'unchanged', 'accepted_points': int(valid.sum())}
    return xyz + shift, {'status': 'refined', 'accepted_points': int(valid.sum()), 'translation_m': shift.tolist()}
