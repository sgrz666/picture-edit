import json
from pathlib import Path

import numpy as np
import pytest

from benchmark import assign_people, strict_pose, verify_stage, identity_status
from freeze import verify_lineage
from benchmark import in_canvas
from run_dwpose_cpu import select_representative


def test_strict_pose_counts_missing_and_excludes_invalid_target():
    target = np.array([[0., 0.], [10., 0.], [20., 0.]])
    detected = np.array([[0., 0.], [10., 0.], [20., 0.]])
    result = strict_pose(target, detected, [True, True, False], [True, False, True], 10., .2)
    assert result['requested'] == 2
    assert result['detected'] == 1
    assert result['pck_strict'] == .5
    assert result['coverage'] == .5
    assert result['mean_error_detected_px'] == 0.


def test_strict_pose_returns_unavailable_when_no_valid_target():
    result = strict_pose(np.zeros((2, 2)), np.zeros((2, 2)), [False, False], [False, False], 10., .2)
    assert result['pck_strict'] is None and result['coverage'] is None


def test_person_swap_and_ambiguous_assignment():
    targets = np.array([[10., 10.], [100., 10.]])
    assert assign_people(targets, targets[::-1], 100.)['mapping'] == [1, 0]
    assert assign_people(targets, np.array([[55., 0.], [55., 20.]]), 100.)['status'] == 'ambiguous'


def test_person_detection_duplicate_and_missing_are_unavailable():
    targets = np.array([[10., 10.], [100., 10.]])
    assert assign_people(targets, np.array([[10., 10.], [10., 10.]]), 100.)['status'] == 'duplicate'
    assert assign_people(targets, np.array([[10., 10.]]), 100.)['status'] == 'missing_person'


def test_identity_missing_face_is_not_zero():
    assert identity_status(None, None)['status'] == 'unavailable'
    assert identity_status(None, None)['cosine'] is None


def test_verify_stage_detects_changed_outputs(tmp_path):
    import hashlib
    payload = tmp_path / 'image.png'
    payload.write_bytes(b'original')
    info = {'outputs': {'image.png': {'sha256': hashlib.sha256(b'original').hexdigest(), 'bytes': 8}}}
    (tmp_path / 'stage.json').write_text(json.dumps(info))
    assert verify_stage(tmp_path)['ok']
    payload.write_bytes(b'changed!')
    assert not verify_stage(tmp_path)['ok']


def test_stage_fingerprints_must_match_completed_run():
    run = {'status': 'complete', 'stages': {'geometry': 'g', 'prompt': 'p', 'generation': 'v', 'evaluation': 'e'}}
    stages = {k: {'ok': True, 'fingerprint': v} for k, v in run['stages'].items()}
    assert verify_lineage(run, stages)
    stages['evaluation']['fingerprint'] = 'wrong'
    assert not verify_lineage(run, stages)


def test_only_finite_points_inside_canvas_are_valid():
    points = np.array([[0., 0.], [99., 49.], [100., 49.], [-1., 2.], [np.nan, 0.]])
    assert in_canvas(points, 100, 50).tolist() == [True, True, False, False, False]


def test_representative_samples_exclude_baseline_and_formal():
    items = [{'job': {'phase':p, 'variant':v, 'mode':m}} for p,v,m in
             [('smoke','full','native_v5'), ('smoke','full','qwen_baseline'), ('formal','full','native_v5')]]
    assert select_representative(items) == items[:1]
