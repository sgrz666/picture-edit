"""Tests for V9.1.1 dual-person reward weights, SpatialReward face-id-hand mode, costs, and GDPO."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from src.pose_control.qwen21_full.native_rl import objective, rewards, spatial_reward, spatial_worker


def test_v911_dual_reward_weights_profile_and_custom_json(tmp_path):
    weights = rewards.reward_weights(
        'dual',
        pose_only=False,
        profile='v911_dual',
        spatial_weight=0.25,
    )
    # 20% pose + 15% hands + 20% identity + 10% binding + 15% spatial_hand + 10% spatial_face + 5% layout + 5% background
    assert pytest.approx(sum(weights.values()), abs=1e-6) == 1.0
    assert pytest.approx(weights['identity'], abs=1e-6) == 0.20
    assert pytest.approx(weights['binding'], abs=1e-6) == 0.10
    assert pytest.approx(weights['pose'], abs=1e-6) == 0.20
    assert pytest.approx(weights['hands'], abs=1e-6) == 0.15
    assert pytest.approx(weights['spatial_hand'], abs=1e-6) == 0.15
    assert pytest.approx(weights['spatial_face'], abs=1e-6) == 0.10
    assert pytest.approx(weights['layout'], abs=1e-6) == 0.05
    assert pytest.approx(weights['background'], abs=1e-6) == 0.05
    assert 'spatial_interaction' not in weights

    custom_path = tmp_path / 'custom_weights.json'
    custom_path.write_text(json.dumps({'identity': 0.4, 'pose': 0.3, 'hands': 0.2, 'background': 0.1}), encoding='utf8')
    custom_loaded = json.loads(custom_path.read_text(encoding='utf8'))
    c_weights = rewards.reward_weights(
        'dual',
        pose_only=False,
        custom_weights=custom_loaded,
    )
    assert pytest.approx(sum(c_weights.values()), abs=1e-6) == 1.0
    assert c_weights['identity'] == pytest.approx(0.4)


def test_face_id_hand_spatial_mode_omits_face_pq_and_scores_face_id_plus_hand(tmp_path):
    # Ensure FACE_ID_HAND_MODE uses ONLY FACE_SC_PROMPT (face ID) + HAND_PQ_PROMPT (hand anatomy/deformity)
    assert spatial_reward.FACE_ID_HAND_MODE == 'face-id-hand'
    assert spatial_reward.FACE_ID_HAND_MODE in spatial_reward.REGIONAL_MODES

    vis = spatial_reward.visual_components(
        {'face_consistency': 0.85, 'hand_anatomy': 0.70, 'interaction_quality': 0.50},
        interaction_crop=False,
        reward_interaction=False,
    )
    assert set(vis) == {'spatial_hand', 'spatial_face'}
    assert 'spatial_interaction' not in vis

    import hashlib
    ref_img = tmp_path / 'ref_face.png'
    cand_img = tmp_path / 'cand.png'
    Image.new('RGB', (128, 128), (120, 130, 140)).save(ref_img)
    Image.new('RGB', (128, 128), (110, 120, 130)).save(cand_img)
    ref_sha = hashlib.sha256(ref_img.read_bytes()).hexdigest()
    cand_sha = hashlib.sha256(cand_img.read_bytes()).hexdigest()

    prompts_seen = []
    scorer = spatial_worker._Model.__new__(spatial_worker._Model)
    scorer.args = SimpleNamespace(
        mode=spatial_reward.FACE_ID_HAND_MODE,
        batch_size=4,
        parse_retries=1,
        dual_scale_hand=False,
        structure_audit=False,
        max_pixels=65536,
    )

    def fake_predict(images, prompt, *, stream, max_pixels=None):
        prompts_seen.append(prompt)
        if prompt == spatial_reward.FACE_SC_PROMPT:
            return [{'assessable': True, 'score': [22.0, 20.5], 'severity': 'normal', 'reasoning': 'same id'} for _ in images]
        if prompt == spatial_reward.HAND_PQ_PROMPT:
            return [{'assessable': True, 'score': [18.0, 17.0], 'severity': 'mild', 'reasoning': 'good hand'} for _ in images]
        raise AssertionError(f'Unexpected prompt in face-id-hand mode: {prompt}')

    scorer._predict = fake_predict
    scored = scorer._score_regions({
        'region_ids': ['0:face', '0:left_hand'],
        'face_references': {'0:face': {'path': str(ref_img), 'sha256': ref_sha, 'size': (128, 128)}},
        'candidates': [{
            'id': 'cand_0',
            'path': str(cand_img),
            'sha256': cand_sha,
            'size': (128, 128),
            'crop': [0, 0, 128, 128],
            'rois': {'0:face': [10, 10, 60, 60], '0:left_hand': [64, 64, 110, 110]},
        }],
    })
    assert prompts_seen == [spatial_reward.FACE_SC_PROMPT, spatial_reward.HAND_PQ_PROMPT]
    agg = spatial_reward.region_score(scored[0]['regions'], ['0:face', '0:left_hand'], mode=spatial_reward.FACE_ID_HAND_MODE)
    assert agg['face_consistency'] == pytest.approx(42.5 / 50.0)
    assert agg['hand_anatomy'] == pytest.approx(35.0 / 50.0)
    assert 'pq' not in agg['regions']['0:face']


def test_identity_matrix_missing_face_penalty_and_cost_constraints():
    kpts0 = np.array([[40, 20], [35, 18], [45, 18], [30, 50], [50, 50]] + [[40, 80]] * 12, dtype=float)
    kpts1 = np.array([[100, 20], [95, 18], [105, 18], [90, 50], [110, 50]] + [[100, 80]] * 12, dtype=float)
    pose0 = rewards.PersonPose(points=kpts0, valid=np.ones(17, dtype=bool), box=np.array([20.0, 10.0, 60.0, 120.0]))
    pose1 = rewards.PersonPose(points=kpts1, valid=np.ones(17, dtype=bool), box=np.array([80.0, 10.0, 120.0, 120.0]))
    target = rewards.RewardTarget(
        poses=(pose0, pose1),
        identities=(np.array([1.0, 0.0], dtype=float), np.array([0.0, 1.0], dtype=float)),
        content_hw=(160, 160),
    )

    # Case A: clean identity match -> identity = 1.0, no swap/collapse
    rew_good, det_good = rewards.score_candidate(
        target,
        [pose0, pose1],
        [np.array([1.0, 0.0]), np.array([0.0, 1.0])],
    )
    assert rew_good['identity'] == pytest.approx(1.0)
    assert det_good['id_swap'] is False
    assert det_good['identity_collapse'] is False
    assert np.allclose(det_good['identity_similarity_matrix'], [[1.0, 0.0], [0.0, 1.0]])

    # Case B: missing second face -> must penalize identity (0.5 average), not ignore missing face
    rew_missing, det_missing = rewards.score_candidate(
        target,
        [pose0, pose1],
        [np.array([1.0, 0.0]), None],
    )
    assert rew_missing['identity'] == pytest.approx(0.35)
    assert det_missing['id_eligible'] == 2
    assert det_missing['id_missing'] == 1

    # Case C: swapped identities -> flagged by id_swap + negative identity_swap_margin
    _, det_swap = rewards.score_candidate(
        target,
        [pose0, pose1],
        [np.array([0.0, 1.0]), np.array([1.0, 0.0])],
    )
    assert det_swap['id_swap'] is True
    assert det_swap['identity_swap_margin'] < 0

    # Case D: apply_absolute_costs applies person_count and identity_swap penalties separately
    cost_diag = {}
    adjusted = objective.apply_absolute_costs(
        torch.zeros((1, 2), dtype=torch.float32),
        {'person_count': [[0.0, 1.0]], 'identity_swap': [[0.0, 1.0]], 'identity_collapse': [[0.0, 0.0]]},
        {'person_count': 0.2, 'identity_swap': 0.3, 'identity_collapse': 0.3},
        diagnostics=cost_diag,
    )
    assert float(adjusted[0, 0] - adjusted[0, 1]) == pytest.approx(0.5)
    assert cost_diag['terms']['person_count']['trigger_rate'] == pytest.approx(0.5)
    assert cost_diag['terms']['identity_swap']['trigger_rate'] == pytest.approx(0.5)


def test_guarded_gdpo_branch_diagnostics_and_worker_error_propagates(tmp_path, monkeypatch):
    weights = {'pose': 0.25, 'hands': 0.20, 'identity': 0.25, 'spatial_hand': 0.15, 'spatial_face': 0.15}
    group = {
        'pose': [0.8, 0.4],
        'hands': [0.6, 0.6],
        'identity': [0.9, 0.5],
        'spatial_hand': [0.7, 0.3],
        'spatial_face': [0.8, 0.4],
    }
    diag = {}
    adv, trace = objective.advantages([group], weights, diagnostics=diag)
    assert torch.isfinite(adv).all()
    assert abs(float(adv[0, 0] + adv[0, 1])) < 1e-5
    # Unanimous component (hands=0.6 for both) should have zero variance / zero effective weight
    assert trace[0]['hands']['low_variance'] is True
    assert diag['effective_weights']['hands']['active_rate'] == 0.0

    # Simulate SpatialReward worker failing mid-request -> must propagate RuntimeError rather than silently returning 0
    worker = spatial_worker.SpatialWorker(
        '/tmp/nonexistent',
        python='python',
        mode=spatial_reward.FACE_ID_HAND_MODE,
        device='cpu',
        batch_size=2,
        min_hand_px=16,
        min_face_px=16,
        parse_retries=1,
        dual_scale_hand=False,
    )
    worker.process = SimpleNamespace(
        stdin=SimpleNamespace(write=lambda *_: None, flush=lambda: None),
        kill=lambda: None,
    )
    monkeypatch.setattr(worker, '_response', lambda *_: (_ for _ in ()).throw(RuntimeError('worker crashed')))
    import hashlib
    cand_png = rewards.Image.new('RGB', (128, 128))
    cand_file = str(tmp_path / 'spatial_worker_err_test.png')
    cand_png.save(cand_file)
    cand_sha = hashlib.sha256(open(cand_file, 'rb').read()).hexdigest()
    target_stub = SimpleNamespace(
        instruction='edit',
        references=[],
        candidate_canvas={'size': (128, 128), 'crop': (0, 0, 128, 128)},
        face_references={'0:face': {'path': cand_file, 'sha256': cand_sha, 'size': (128, 128)}},
        region_plan={'target_rois': {'0:face': [0, 0, 64, 64]}},
    )
    with pytest.raises(RuntimeError, match='worker crashed'):
        worker.score_group(target_stub, [{'path': cand_file, 'sha256': cand_sha, 'spatial_rois': {'0:face': [0, 0, 64, 64]}}])
