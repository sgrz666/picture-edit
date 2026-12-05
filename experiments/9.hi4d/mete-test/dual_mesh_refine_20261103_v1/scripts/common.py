from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import numpy as np

BODY_NAMES = ['left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
              'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
              'left_knee', 'right_knee', 'left_ankle', 'right_ankle']
SMPL_IDS = [16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8]
ARMS = ['selected-init', 'reproj-only', 'collision-only', 'joint-full']
FIT_RECORD_KEYS = ['id', 'image', 'image_sha256', 'size', 'K', 'split',
                   'camera_id', 'frame_id', 'category', 'action']
SCHEMA = 'dual_mesh_refine_v1'


def finite(value, shape=None):
    array = np.asarray(value, dtype=np.float64)
    if shape is not None and array.shape != tuple(shape):
        raise ValueError(f'Expected shape {tuple(shape)}, got {array.shape}')
    if not np.isfinite(array).all():
        raise ValueError('Expected finite numeric values')
    return array


def fit_record(record):
    missing = [key for key in FIT_RECORD_KEYS if key not in record]
    if missing:
        raise ValueError(f'Missing fit fields: {missing}')
    return {key: record[key] for key in FIT_RECORD_KEYS}


def strict_loads(raw):
    def reject(value):
        raise ValueError(f'Non-finite JSON number: {value}')
    return json.loads(raw, parse_constant=reject)


def read_json(path):
    raw = Path(path).read_bytes()
    return strict_loads(raw), hashlib.sha256(raw).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class JsonEncoder(json.JSONEncoder):
    def default(self, value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        return super().default(value)


def write_json_xb(path, payload):
    raw = (json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2, cls=JsonEncoder) + '\n').encode('utf-8')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def project(xyz, k):
    xyz = finite(xyz)
    k = finite(k, (3, 3))
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.allclose(k[2], [0, 0, 1]):
        raise ValueError('Expected Nx3 camera points and a pinhole K')
    if (xyz[:, 2] <= 0).any():
        raise ValueError('Non-positive camera depth')
    return finite((xyz[:, :2] / xyz[:, 2:]) @ k[:2, :2].T + k[:2, 2])
