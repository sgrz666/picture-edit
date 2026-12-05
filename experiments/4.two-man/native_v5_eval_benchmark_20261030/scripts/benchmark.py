"""Shared, conservative metrics and stage-integrity checks for offline evaluation."""
from pathlib import Path
import hashlib
import json
import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_stage(directory):
    directory = Path(directory).resolve()
    try:
        stage_path = directory / 'stage.json'
        stage = json.loads(stage_path.read_text(encoding='utf8'))
        outputs = stage['outputs']
        if not isinstance(outputs, dict) or not outputs:
            raise ValueError('stage outputs missing')
        for name, expected in outputs.items():
            path = (directory / name).resolve()
            if not path.is_relative_to(directory) or not path.is_file():
                raise ValueError(f'output missing or outside stage: {name}')
            if path.stat().st_size != expected['bytes'] or sha256(path) != expected['sha256']:
                raise ValueError(f'output differs: {name}')
        return {'ok': True, 'fingerprint': stage.get('fingerprint'), 'stage_sha256': sha256(stage_path), 'outputs': outputs}
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        return {'ok': False, 'reason': str(error)}


def strict_pose(target, detection, target_valid, detected_valid, scale, threshold):
    target, detection = np.asarray(target, float), np.asarray(detection, float)
    valid = np.asarray(target_valid, bool) & np.isfinite(target).all(axis=-1)
    detected = np.asarray(detected_valid, bool) & np.isfinite(detection).all(axis=-1) & valid
    if target.shape != detection.shape or target.ndim != 2 or target.shape[-1] != 2:
        raise ValueError('target and detection must be matching Nx2 arrays')
    if not np.isfinite(scale) or scale <= 0 or threshold <= 0:
        raise ValueError('scale and threshold must be positive')
    error = np.linalg.norm(target - detection, axis=1)
    requested, count = int(valid.sum()), int(detected.sum())
    correct = int((detected & (error <= scale * threshold)).sum())
    return {'requested': requested, 'detected': count, 'correct': correct,
            'pck_strict': correct / requested if requested else None,
            'coverage': count / requested if requested else None,
            'mean_error_detected_px': float(error[detected].mean()) if count else None}


def assign_people(targets, detections, scale):
    targets, detections = np.asarray(targets, float), np.asarray(detections, float)
    if targets.shape != (2, 2) or not np.isfinite(targets).all() or scale <= 0:
        raise ValueError('two finite targets and positive scale required')
    if detections.shape != (2, 2) or not np.isfinite(detections).all():
        return {'status': 'missing_person', 'mapping': None}
    if np.linalg.norm(detections[0] - detections[1]) < .02 * scale:
        return {'status': 'duplicate', 'mapping': None}
    costs = [float(sum(np.linalg.norm(targets[i]-detections[j]) for i,j in enumerate(order)))
             for order in ((0,1), (1,0))]
    if abs(costs[0]-costs[1]) < .1 * scale:
        return {'status': 'ambiguous', 'mapping': None, 'costs': costs}
    return {'status': 'matched', 'mapping': [0,1] if costs[0]<costs[1] else [1,0], 'costs': costs}


def identity_status(source_feature, generated_feature):
    if source_feature is None or generated_feature is None:
        return {'status': 'unavailable', 'cosine': None, 'reason': 'face feature missing'}
    a,b = np.asarray(source_feature,float),np.asarray(generated_feature,float)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all() or np.linalg.norm(a)*np.linalg.norm(b) == 0:
        return {'status': 'unavailable', 'cosine': None, 'reason': 'invalid face feature'}
    return {'status': 'measured', 'cosine': float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))}


def in_canvas(points, width, height):
    points = np.asarray(points, float)
    return (np.isfinite(points).all(axis=-1) & (points[:,0] >= 0) & (points[:,0] < width)
            & (points[:,1] >= 0) & (points[:,1] < height))
