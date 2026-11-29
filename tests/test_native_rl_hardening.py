"""Unit and integration tests for Native V7 RL audit hardenings."""

from contextlib import ExitStack
import json
from pathlib import Path
import random
from types import SimpleNamespace as Box

import numpy as np
from PIL import Image
import pytest
import torch


def _person(x, *, whole=False, joints=17, hand_span=30.):
    points = np.column_stack((np.linspace(x - 8, x + 8, 17), np.linspace(20, 80, 17)))
    valid = np.zeros(17, dtype=bool)
    valid[:joints] = True
    box = np.array([x - 12., 15., x + 12., 85.])
    if not whole:
        return points, valid, box, None, None
    wb = np.tile([x, 50.], (134, 1))
    wb_valid = np.ones(134, dtype=bool)
    # Body wrists & elbows: R=(4,3), L=(7,6)
    wb[3], wb[4] = [x - 10., 45.], [x - 18., 55.]
    wb[6], wb[7] = [x + 10., 45.], [x + 18., 55.]
    # Left hand 92..112, right hand 113..133
    offsets = np.column_stack((np.linspace(0., hand_span, 21), np.linspace(0., hand_span, 21)))
    wb[92:113] = np.array([x + 18., 55.]) + offsets
    wb[113:134] = np.array([x - 18. - hand_span, 55.]) + offsets
    return points, valid, box, wb, wb_valid


def test_apply_absolute_costs_separates_terms_clamps_and_logs_distribution():
    from src.pose_control.qwen21_full.native_rl.objective import apply_absolute_costs

    adv = torch.tensor([[-4., 1.], [0., 2.]])
    diag = {}
    adjusted = apply_absolute_costs(
        adv,
        {'person_count': [[1., 0.], [0., 0.]], 'identity_swap': [[0., 1.], [0., 0.]], 'identity_collapse': [[0., 0.], [1., 0.]]},
        {'person_count': 2., 'identity_swap': 1.5, 'identity_collapse': 1.5},
        max_abs=5.,
        diagnostics=diag,
    )
    torch.testing.assert_close(adjusted, torch.tensor([[-5., -.5], [-1.5, 2.]]))
    assert diag['clipped'] is True and diag['max_abs'] == 5.
    assert diag['pre_cost']['min'] == pytest.approx(-4.)
    assert diag['post_cost']['min'] == pytest.approx(-5.)
    assert diag['terms']['person_count']['trigger_rate'] == pytest.approx(.25)
    assert diag['terms']['identity_swap']['weight'] == pytest.approx(1.5)
    assert diag['terms']['identity_collapse']['trigger_rate'] == pytest.approx(.25)
    assert diag['any_cost_rate'] == pytest.approx(.75)


def test_advantages_records_effective_weights_and_shares():
    from src.pose_control.qwen21_full.native_rl.objective import advantages

    groups = [
        {'pose': [.1, .9], 'hands': [.5, .5], 'background': [.2, .8]},
        {'pose': [.2, .8], 'hands': [.1, .9]},
    ]
    weights = {'pose': .5, 'hands': .3, 'background': .2}
    diag = {}
    values, _ = advantages(groups, weights, std_floor=.001, diagnostics=diag)
    plain, _ = advantages(groups, weights, std_floor=.001)
    torch.testing.assert_close(values, plain, rtol=0, atol=0)
    eff = diag['effective_weights']
    assert eff['pose']['applicable_rate'] == 1. and eff['pose']['active_rate'] == 1.
    assert eff['hands']['applicable_rate'] == 1. and eff['hands']['active_rate'] == .5
    assert eff['background']['applicable_rate'] == .5 and eff['background']['active_rate'] == .5
    assert eff['pose']['effective_weight_when_active'] == pytest.approx((.5 + .5 / .8) / 2)
    assert sum(item['effective_weight_share'] for item in eff.values()) == pytest.approx(1.)
    assert eff['pose']['contribution_rms_mean'] > 0


def test_dual_binding_penalizes_identity_collapse_and_records_overlap():
    from src.pose_control.qwen21_full.native_rl.rewards import PersonPose, RewardTarget, score_candidate
    from src.pose_control.qwen21_full.native_rl.spatial_reward import SpatialTarget

    p0 = PersonPose(*_person(50., whole=True, hand_span=30.))
    p1 = PersonPose(*_person(95., whole=True, hand_span=30.))
    id_a, id_b = np.array([1., 0.]), np.array([0., 1.])
    plan = {'target_rois': {'0:left_hand': [60, 50, 110, 100], '1:right_hand': [40, 50, 90, 100]}, 'source_faces': {}}
    spatial = SpatialTarget(('source',), (), 'inst', {'size': (256, 256), 'crop': (0, 0, 256, 256)}, plan, {})
    target = RewardTarget((p0, p1), (id_a, id_b), (256, 256), spatial=spatial)

    correct, det_ok = score_candidate(target, (p0, p1), (id_a, id_b), face_boxes=(None, None))
    collapse, det_col = score_candidate(target, (p0, p1), (id_a, id_a), face_boxes=(None, None))
    spurious = PersonPose(*_person(200., joints=2))
    _, det_noise = score_candidate(target, (p0, p1, spurious), (id_a, id_b, None))

    assert correct['binding'] > .99
    assert collapse['binding'] < .40
    assert det_ok['id_error_type'] == 'none' and det_ok['identity_collapse'] is False
    assert det_col['id_error_type'] == 'identity_collapse' and det_col['identity_collapse'] is True
    assert det_col['source_identity_similarity'] == pytest.approx(0.)
    assert det_noise['detections'] == 3 and det_noise['confident_detections'] == 2
    assert det_ok.get('hand_overlap_pairs') and det_ok['hand_overlap_pairs'][0]['iou'] > .15


def test_spatial_face_partial_unassessable_and_json_with_think_braces():
    from src.pose_control.qwen21_full.native_rl.spatial_reward import parse_region_response, region_score

    parsed = parse_region_response(
        '<think>Checking region {0:face} and {"note": "blur"} before scoring.</think>\n'
        '{"assessable": true, "score": [20, 20], "severity": "normal", "reasoning": "ok"}'
    )
    assert parsed['score'] == [20, 20]
    unassessable = parse_region_response('{"assessable": false, "score": null, "severity": null, "reasoning": "turned"}')
    severe = parse_region_response('{"assessable": true, "score": [22, 22], "severity": "severe", "reasoning": "merged"}')

    result = region_score(
        {
            '0:face': {'sc': unassessable, 'pq': parsed},
            '0:left_hand': {'pq': parsed, 'context_pq': severe},
            '0_1:interaction': {'pq': parsed},
        },
        ('0:face', '0:left_hand', '0_1:interaction'),
    )
    assert result['regions']['0:face']['status'] == 'partial_unassessable'
    assert result['regions']['0:face']['unassessable_streams'] == ['sc']
    assert result['regions']['0:face']['score'] == pytest.approx(.4)
    # Dual-scale hand severe cap on context_pq caps total hand score to 0.12
    assert result['regions']['0:left_hand']['score'] == pytest.approx(.12)
    assert result['interaction_quality'] == pytest.approx(.8)


def test_hand_rois_min_pixel_wrist_anchor_dual_scale_and_interaction_roi():
    from src.pose_control.qwen21_full.native_rl.rewards import PersonPose
    from src.pose_control.qwen21_full.native_rl.spatial_reward import hand_context_rois, hand_rois, interaction_roi

    bounds = (0, 0, 256, 256)
    _, _, _, wb_small, valid_small = _person(100., whole=True, hand_span=8.)
    skipped = {}
    assert hand_rois(wb_small, valid_small, bounds, slot=0, min_diagonal=24., skipped=skipped) == {}
    assert skipped['0:left_hand']['reason'] == 'hand_too_small'

    _, _, _, wb_big, valid_big = _person(120., whole=True, hand_span=25.)
    tight = hand_rois(wb_big, valid_big, bounds, slot=0, min_diagonal=24.)
    ctx = hand_context_rois(wb_big, valid_big, bounds, slot=0, min_diagonal=24.)
    assert '0:left_hand' in tight and '0:left_hand' in ctx
    # Context box covers more area toward the elbow than tight box
    t_box, c_box = tight['0:left_hand'], ctx['0:left_hand']
    assert (c_box[2] - c_box[0]) * (c_box[3] - c_box[1]) > (t_box[2] - t_box[0]) * (t_box[3] - t_box[1])

    p0 = PersonPose(*_person(100., whole=True, hand_span=25.))
    p1 = PersonPose(*_person(115., whole=True, hand_span=25.))
    inter = interaction_roi((p0, p1), bounds)
    assert inter is not None and min(inter[2] - inter[0], inter[3] - inter[1]) >= 32
    p_far = PersonPose(*_person(230., whole=True, hand_span=25.))
    assert interaction_roi((p0, p_far), bounds) is None


def test_spatial_worker_bounded_parse_retry_recovers_and_fails_when_exhausted():
    from src.pose_control.qwen21_full.native_rl.spatial_worker import RETRY_REMINDER, _Model

    model = _Model.__new__(_Model)
    model.args = Box(parse_retries=2, max_new_tokens=512, max_pixels=262144)
    model.last_parse_retries = 0

    calls = []
    def fake_decode(images, prompt, *, max_pixels=None, max_new_tokens=None):
        calls.append((len(images), RETRY_REMINDER in prompt, max_new_tokens))
        if len(calls) == 1:
            return ['{"assessable": true, "score": [20, 20], "severity": "normal"}', 'BROKEN JSON']
        return ['{"assessable": true, "score": [18, 18], "severity": "mild"}']

    model._decode_batch = fake_decode
    out = model._predict([[object()], [object()]], 'PROMPT', stream='region')
    assert len(out) == 2 and out[1]['severity'] == 'mild'
    assert model.last_parse_retries == 1
    assert calls[1][0] == 1 and calls[1][1] is True

    # Exhausting retries must still raise
    model.last_parse_retries = 0
    model._decode_batch = lambda images, *a, **k: ['NOT JSON' for _ in images]
    with pytest.raises(ValueError, match='SpatialReward'):
        model._predict([[object()]], 'PROMPT', stream='region')
    assert model.last_parse_retries == 2


def test_validation_gates_worst_person_and_error_rate_rises():
    from src.pose_control.qwen21_full.native_rl.validation import (
        regression_limits, regressions, upper_regression_limits,
    )

    args = Box(pose_drop=.02, id_drop=.02, hands_drop=.02, two_person_drop=.02,
               background_drop=.02, binding_drop=.02, appearance_drop=.02,
               worst_pose_drop=.03, worst_id_drop=.03, worst_hands_drop=.03,
               swap_rate_rise=.02, count_error_rise=.02, severe_rate_rise=.03, spatial_model='model')
    baseline = {
        'pose': .80, 'identity': .80, 'worst_person_pose': .75, 'worst_person_identity': .72,
        'id_swap_rate': .02, 'identity_collapse_rate': .01, 'person_count_error': .03,
        'spatial_severe_rate': .05, 'structure_severe_rate': .02,
    }
    degraded = {
        'pose': .79, 'identity': .80, 'worst_person_pose': .70, 'worst_person_identity': .71,
        'id_swap_rate': .06, 'identity_collapse_rate': .01, 'person_count_error': .08,
        'spatial_severe_rate': .10, 'structure_severe_rate': .02,
    }
    failed = regressions(degraded, baseline, regression_limits(args), upper_limits=upper_regression_limits(args))
    assert set(failed) == {'worst_person_pose', 'id_swap_rate', 'person_count_error', 'spatial_severe_rate'}


def test_appearance_scoring_uses_person_balance_and_detects_clothing_swap():
    from src.pose_control.qwen21_full.native_rl.appearance import DINOv2AppearanceMetric, score_appearance
    from src.pose_control.qwen21_full.native_rl.rewards import PersonPose

    a, b = np.array([1., 0.], dtype=np.float32), np.array([0., 1.], dtype=np.float32)
    score_ok, det_ok = score_appearance((a, b), (a, b))
    score_swap, det_swap = score_appearance((a, b), (b, a))
    score_miss, det_miss = score_appearance((a, b), (a, None))
    assert score_ok == pytest.approx(1.) and det_ok['appearance_swap'] is False
    assert score_swap == pytest.approx(.5) and det_swap['appearance_swap'] is True
    assert score_miss == pytest.approx(.35) and det_miss['worst_person_appearance'] == 0.

    # Verify masked source + torso-aligned candidate crop pipeline with a mock encoder
    metric = DINOv2AppearanceMetric.__new__(DINOv2AppearanceMetric)
    seen_crops = []
    def encode_crops(crops):
        seen_crops.extend(crops)
        return [np.array([1., 0.], dtype=np.float32) for _ in crops]
    metric.encode_crops = encode_crops

    img = Image.new('RGB', (128, 128), (200, 10, 10))
    mask = np.zeros((128, 128), dtype=bool)
    mask[20:100, 40:88] = True
    src_feat = metric.encode_source_person(img, mask)
    assert src_feat is not None and len(seen_crops) == 2
    pose = PersonPose(*_person(64.))
    cand_feat = metric.encode_candidate_person(img, pose, (0, 0, 128, 128))
    assert cand_feat is not None and float(src_feat @ cand_feat) == pytest.approx(1.)


def test_region_fm_requires_source_b_for_dual_source_and_tracks_grad_ratio(tmp_path):
    from src.pose_control.qwen21_full.native_rl.objective import transition
    from src.pose_control.qwen21_full.native_rl.regularization import bind_region_fm, region_fm_batch_keys
    from src.pose_control.qwen21_full.native_rl.runner import Replay, update_policy
    from src.pose_control.qwen21_full.native_v62.training.io import write_json

    training = [{'source_id': 'dual', 'index': 0, 'region_eligible': {'background': True}}]
    conditions = {('dual', 0): ({'sha256': 'cond-sha'}, {'profile': 'dual_source_5ref'})}
    data = Box(conditions=conditions, sample=lambda *_: {
        'local_condition_v4': Box(metadata=[{'driver_rgb_sha256': 'tgt-sha'}]),
        'source_bank_v5': object(),
    })
    entry = {'source': 'dual', 'index': 0, 'condition_sha256': 'cond-sha', 'target_rgb_sha256': 'tgt-sha',
             'source_a_appearance_ok': True, 'source_a_background_ok': True}
    bad_path = tmp_path / 'no_source_b.json'
    write_json(bad_path, {'schema': 'native_rl_region_fm_v1', 'pairs': [entry]})
    with pytest.raises(ValueError, match='Source B'):
        bind_region_fm(bad_path, data, training)

    good_path = tmp_path / 'with_source_b.json'
    write_json(good_path, {'schema': 'native_rl_region_fm_v1', 'pairs': [{**entry, 'source_b_appearance_ok': True}]})
    keys, _ = bind_region_fm(good_path, data, training)
    assert keys == [('dual', 0)]

    # Deterministic epoch-shuffled multi-pair selection
    pool = [('s', i) for i in range(5)]
    batch_a = region_fm_batch_keys(pool, seed=7, update=1, pairs_per_update=2)
    batch_b = region_fm_batch_keys(pool, seed=7, update=1, pairs_per_update=2)
    assert batch_a == batch_b and len(set(batch_a)) == 2

    # Gradient ratio telemetry + max_grad_ratio clipping in update_policy
    active = torch.nn.Parameter(torch.tensor(.2))
    frozen = torch.nn.Parameter(torch.tensor(.5), requires_grad=False)
    x = torch.ones(1, 4)
    rows = []
    for s in (1, 2):
        y, old, _, _ = transition(x, x * (active.detach() + frozen), .7, .5, generator=torch.Generator().manual_seed(s))
        rows.append(Replay(x, y, old, 700., .7, .5))
    optim = torch.optim.AdamW([active], lr=.001)
    stats = update_policy(
        optim,
        [(rows, torch.tensor([1., -1.]), lambda r: r.state * (active + frozen))],
        [active],
        [frozen],
        beta=0.,
        region_fm=[lambda: (active - 5.).square(), lambda: (active - 6.).square()],
        region_fm_weight=10.,
        region_fm_max_grad_ratio=.5,
    )
    assert stats['region_fm_pairs'] == 2
    assert stats['rl_grad_norm'] > 0 and stats['region_fm_grad_norm'] > 0
    assert stats['region_fm_grad_ratio'] > .5
    assert stats['region_fm_grad_clipped'] is True and stats['region_fm_grad_scale'] < 1.
    assert stats['region_fm_grad_cosine'] is not None


def test_dataplan_split_audit_coverage_and_stratified_sampling():
    from src.pose_control.qwen21_full.native_rl.cli import (
        _cross_split_audit, _eligibility_coverage, _select_batch_keys, _skipped_summary,
    )
    from src.pose_control.qwen21_full.native_rl.rewards import PersonPose, RewardTarget
    from src.pose_control.qwen21_full.native_rl.runner import configure_sde
    from src.pose_control.qwen21_full.native_v62.training.data import validate_evaluation_split

    # Standard mode rejects Source/Target RGB overlap between train and val
    cfg = Box(experiment_mode='standard')
    groups = {'train': {'g1'}, 'validation': {'g2'}, 'observation': set(), 'test': {'g3'}}
    targets = {k: set() for k in groups}
    with pytest.raises(ValueError, match='train and validation'):
        validate_evaluation_split(cfg, groups, targets, {'train': {'dup'}, 'validation': {'dup'}, 'observation': set(), 'test': {'t'}})

    # Cross-split face similarity audit
    p0 = PersonPose(*_person(50., whole=True))
    p1 = PersonPose(*_person(180., whole=True))
    e0, e1 = np.array([1., 0.], dtype=np.float32), np.array([0., 1.], dtype=np.float32)
    t_map = {
        ('tr', 0): (RewardTarget((p0, p1), (e0, e1), (256, 256), contacts=((0, 1, 10.),), target_box_iou=0.), None),
        ('tr', 1): (RewardTarget((p0, p1), (e0, None), (256, 256), target_box_iou=.4), None),
        ('tr', 2): (RewardTarget((p0, p1), (None, None), (256, 256), target_box_iou=0.), None),
        ('va', 0): (RewardTarget((p0, p1), (e0, e1), (256, 256)), None),
    }
    prov = {
        ('tr', 0): {'driver_rgb_sha256': 'd0', 'source_rgb_sha256': 's0'},
        ('tr', 1): {'driver_rgb_sha256': 'd1', 'source_rgb_sha256': 's1'},
        ('tr', 2): {'driver_rgb_sha256': 'd2', 'source_rgb_sha256': 's2'},
        ('va', 0): {'driver_rgb_sha256': 'dv', 'source_rgb_sha256': 'sv'},
    }
    audit = _cross_split_audit(
        t_map,
        [{'source_id': 'tr', 'index': i} for i in range(3)],
        [{'source_id': 'va', 'index': 0}],
        prov,
        strict_rgb=True,
    )
    assert audit['rgb_overlap_count'] == 0 and audit['max_val_to_train_face_cosine'] == pytest.approx(1.)
    assert audit['val_faces_above_070'] == 2

    cov = _eligibility_coverage(t_map, [('tr', 0), ('tr', 1), ('tr', 2)], 'dual', has_spatial=False, has_appearance=False)
    assert cov['binding']['rate'] == pytest.approx(1 / 3)
    assert cov['contact']['rate'] == pytest.approx(1 / 3)
    assert cov['hands']['rate'] == pytest.approx(1.)

    # Stratified sampling covers distinct difficulty strata in a 3-item draw
    chosen = _select_batch_keys([('tr', 0), ('tr', 1), ('tr', 2)], t_map, random.Random(1), 3, 'stratified')
    assert set(chosen) == {('tr', 0), ('tr', 1), ('tr', 2)}

    # Skipped summary tracks occluded / contact rates
    summary = _skipped_summary(
        [{'role': 'train', 'reason': 'missing', 'mask_iou': .4, 'has_contact_labels': True}],
        {'train': 4, 'validation': 2},
    )
    assert summary['occluded_skipped'] == 1 and summary['contact_labeled_skipped'] == 1
    assert summary['by_role']['train']['rate'] == pytest.approx(.25)

    # SDE Early / Distributed / Late cycles all accepted for 10-step rollout
    for cycle in ([1, 2, 3], [1, 4, 7], [5, 6, 7]):
        assert configure_sde(Box(error=lambda m: (_ for _ in ()).throw(ValueError(m))),
                             Box(sde_cycle=cycle, sde_step=None), steps=10, default=(3,)) == cycle


def test_cli_confirmed_cost_occlusion_guard_kl_stop_and_storage_guard(tmp_path, monkeypatch):
    from src.pose_control.qwen21_full.native_rl import cli, pose_worker, rewards
    from src.pose_control.qwen21_full.native_rl.objective import transition
    from src.pose_control.qwen21_full.native_v62.training import checkpointing, data

    # 1. Verify _collect_batch occlusion guard + identity collapse cost separation
    class FakeRollout:
        pair = {'condition_sha256': 'cond'}
        def generate(self, seed, **_):
            state = torch.ones(1, 4)
            act, lp, _, _ = transition(state, state * .1, .7, .5, generator=torch.Generator().manual_seed(seed))
            return Image.new('RGB', (4, 4)), Box(state=state, action=act, old_log_prob=lp, timestep=700., sigma=.7, next_sigma=.5)
        def predict(self, row):
            return row.state * .1

    cand_details = iter([
        # Occluded 1-person detection -> suppressed person_count cost
        ({'pose': .8, 'identity': .8, 'binding': .9, 'person_count': 0.},
         {'pck_002': .8, 'id_eligible': 2, 'id_missing': 0, 'person_count_error': True,
          'confident_detections': 1, 'target_box_iou': .70, 'target_min_visible_joints': 10}),
        # Identity collapse -> triggers identity_collapse cost (swap_cost_weight)
        ({'pose': .8, 'identity': .4, 'binding': .35, 'person_count': 1.},
         {'pck_002': .8, 'id_eligible': 2, 'id_missing': 0, 'person_count_error': False,
          'confident_detections': 2, 'target_box_iou': .10, 'target_min_visible_joints': 17,
          'identity_swap_margin': 0., 'identity_cross_gains': [-.7, .7],
          'identity_cross_cosines': [.1, .8], 'source_identity_similarity': .1}),
    ])
    fake_bank = Box(spatial=None, score=lambda *_: next(cand_details))
    fake_data = Box(datasets={'s': Box(rows=[{'pair_id': 'p0'}])}, conditions={('s', 0): ({'sha256': 'cond'}, {})})
    monkeypatch.setattr(cli, '_generator', lambda *a: FakeRollout())
    args = cli._arguments(['check-data', '--config', 'c.json', '--group-size', '2', '--groups-per-update', '1',
                           '--count-cost-weight', '2.0', '--swap-cost-weight', '1.0', '--occlusion-iou', '0.55'])
    args.sde_step = 3
    rollout_dir = tmp_path / 'rollout'
    rollout_dir.mkdir()
    _, adv, event = cli._collect_batch(
        Box(config=Box(diagnostics=False)), fake_data, Box(), fake_bank,
        {('s', 0): (Box(spatial=None), None)}, [('s', 0)], args, random.Random(0),
        {'pose': .25, 'identity': .25, 'binding': .25, 'person_count': .25}, rollout_dir,
    )
    c0, c1 = event['groups'][0]['candidates']
    assert c0['confirmed_cost'] == [] and c0['cost_suppressed'] == ['person_count_occluded_or_spurious']
    assert c1['confirmed_cost'] == ['identity_collapse']
    assert event['cost_diagnostics']['terms']['person_count']['trigger_rate'] == 0.
    assert event['cost_diagnostics']['terms']['identity_collapse']['trigger_rate'] == pytest.approx(.5)

    # 2. Verify KL early stop & kl_instability stop + storage_budget pause via _run
    parent = {'path': str(tmp_path / 'sft.pt'), 'sha256': '0' * 64}
    route = Box(name='body', poselink_strength=0.)
    cfg = Box(initialization=parent, schema='v7', seed=42, generation_seed=47, diagnostics=False,
              qwen_condition_profile='single_2ref', experiment_mode='standard', signature=lambda: 'cfg')
    records = [dict(source_id=s, index=0, pair_id=s, role=role, eligible=True)
               for s, role in (('a', 'train'), ('b', 'train'), ('c', 'validation'))]
    source = Box(records=records, signature='data', datasets={r['source_id']: Box(rows=[r]) for r in records},
                 conditions={(r['source_id'], 0): ({'sha256': r['source_id']}, {}) for r in records})
    payload = {'architecture': 'native_full_v7', 'training_state': {'stage_update': 8},
               'state_dict': {'native': torch.tensor(.1)}}

    class Runtime(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.native = torch.nn.Parameter(torch.tensor(.1))
        def checkpoint_payload(self, *, metadata):
            return {'architecture': 'native_full_v7', 'state_dict': self.state_dict(), 'metadata': metadata}

    class Backend:
        def __init__(self, config, dataset, *, saved, purpose):
            self.config, self.device = config, torch.device('cpu')
            self.runtime = Runtime()
            self.runtime.load_state_dict(saved['state_dict'])
            self.identity = {'code': 'fake'}
            self.pipe = Box(vae=Box(to=lambda _: None), transformer=torch.nn.Module())
            self.catalog = Box(parameters=dict(self.runtime.named_parameters()), assert_flags=lambda _: None,
                               rows=[Box(name='native', role='head', runtime_group='native_body')])

    class Worker:
        identity = {'env': 'test'}
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *_): pass

    class Bank:
        def __init__(self, *a, **k): self.spatial = None
        def score(self, target, image):
            val = image.getpixel((0, 0))[0] / 255.
            return {'pose': val}, {'pck_002': val, 'id_eligible': 0}

    class Rollout:
        def __init__(self, backend, key):
            self.backend, self.pair = backend, {'condition_sha256': key[0]}
        def predict(self, row): return row.state * self.backend.runtime.native
        def generate(self, seed, *, stochastic=False, **_):
            img = Image.new('RGB', (1, 1), (seed % 256, 0, 0))
            if not stochastic:
                return img, None
            init = torch.ones(1, 4)
            act, lp, _, _ = transition(init, init * self.backend.runtime.native.detach(), .7, .5,
                                       generator=torch.Generator().manual_seed(seed))
            return img, Box(state=init, action=act, old_log_prob=lp, timestep=700., sigma=.7, next_sigma=.5)

    monkeypatch.setattr(cli, '_settings', lambda a: (cfg, route))
    monkeypatch.setattr(cli, '_backend_for', lambda *a: (lambda _: source, Backend, 'native_full_v7'))
    monkeypatch.setattr(cli, '_generator', lambda b, r, k, a: Rollout(b, k))
    monkeypatch.setattr(cli, '_targets', lambda bank, d, chosen, bg: (
        {(r['source_id'], 0): (Box(identities=(), contacts=(), background_status='absent', spatial=None),) for r in chosen},
        [], {(r['source_id'], 0): {'driver_rgb_sha256': r['source_id']} for r in chosen}))
    monkeypatch.setattr(rewards, 'evaluator_assets', lambda _: [])
    monkeypatch.setattr(rewards, 'ImageRewardBank', Bank)
    monkeypatch.setattr(pose_worker, 'SDPoseWorker', Worker)
    monkeypatch.setattr(checkpointing, 'environment', lambda: {'torch': 'test'})
    monkeypatch.setattr(checkpointing, 'load_committed', lambda *a, **k: (payload, parent, None))
    monkeypatch.setattr(data, 'route_options', lambda *a: (Box(body_strength=1.), Box()))

    # High lr + tiny max-replay-kl -> triggers kl_limit early stop and kl_instability
    kl_args = cli._arguments(['check-data', '--config', 'd.json', '--updates', '6', '--group-size', '2',
                              '--groups-per-update', '2', '--replay-epochs', '3', '--lr', '0.5',
                              '--max-replay-kl', '1e-9', '--kl-stop-patience', '1', '--pose-only'])
    kl_args.output, kl_args.action = tmp_path / 'kl_stop', 'train'
    with ExitStack() as stack:
        cli._run(kl_args, stack)
    kl_summary = json.loads((kl_args.output / 'summary.json').read_text())
    assert kl_summary['stop'] == 'kl_instability'
    # Batch 1 epoch 0 has kl=0, epoch 1 has kl>0 -> early stop before epoch 2!
    assert kl_summary['optimizer_updates'] == 2

    # Non-destructive storage budget guard pauses cleanly
    st_args = cli._arguments(['check-data', '--config', 'd.json', '--updates', '4', '--group-size', '2',
                              '--groups-per-update', '2', '--pose-only', '--min-free-gib', '999999999'])
    st_args.output, st_args.action = tmp_path / 'storage_stop', 'train'
    with ExitStack() as stack:
        cli._run(st_args, stack)
    st_summary = json.loads((st_args.output / 'summary.json').read_text())
    assert st_summary['stop'] == 'storage_budget' and st_summary['optimizer_updates'] == 0


def test_roi_padding_min_face_bystander_and_emit():
    import numpy as np
    from src.pose_control.qwen21_full.native_rl import cli, rewards, spatial_reward

    # 1. Narrow hand sliver (15x83) expands symmetrically to min_aspect_ratio=0.75 within bounds
    padded = spatial_reward.roi_box((200., 100., 215., 183.), (0, 0, 512, 512), margin=.0, min_aspect_ratio=.75)
    assert padded is not None
    w, h = padded[2] - padded[0], padded[3] - padded[1]
    assert h == 83 and w >= 62 and padded[0] >= 0 and padded[2] <= 512

    # hand_rois also pads narrow sideways hands into balanced context crops
    wb = np.zeros((134, 2), dtype=np.float32)
    valid = np.zeros(134, dtype=bool)
    wb[9], valid[9] = [207., 100.], True  # left wrist
    for i, k in enumerate(range(91, 101)):
        wb[k], valid[k] = [200. + (i % 2) * 12., 105. + i * 8.], True
    rois = spatial_reward.hand_rois(wb, valid, (0, 0, 512, 512), slot=0, min_diagonal=24.)
    lbox = rois['0:left_hand']
    lw, lh = lbox[2] - lbox[0], lbox[3] - lbox[1]
    assert min(lw, lh) / max(lw, lh) >= .70

    # 2. --spatial-min-face-px validates cleanly and filters tiny faces while keeping identity
    args = cli._arguments(['check-data', '--config', 'c.json', '--spatial-min-face-px', '64'])
    assert args.spatial_min_face_px == pytest.approx(64.)
    with pytest.raises(SystemExit):
        cli._arguments(['check-data', '--config', 'c.json', '--spatial-min-face-px', '-1'])

    # 3. Bystander-aware person_count when target_detections > 2
    p0 = rewards.PersonPose(*_person(70., whole=True))
    p1 = rewards.PersonPose(*_person(220., whole=True))
    bystander_a = rewards.PersonPose(*_person(340., whole=True))
    bystander_b = rewards.PersonPose(*_person(420., whole=True))
    bystander_c = rewards.PersonPose(*_person(480., whole=True))
    target_with_bystanders = rewards.RewardTarget(
        poses=(p0, p1), identities=(None, None), content_hw=(400, 512), contacts=(),
        background=None, background_status='absent', target_detections=4,
    )
    # 2, 3, or 4 detections with both actors matched -> valid count
    for cand_poses in ((p0, p1), (p0, p1, bystander_a), (p0, p1, bystander_a, bystander_b)):
        rew, det = rewards.score_candidate(target_with_bystanders, cand_poses, [None] * len(cand_poses))
        assert rew['person_count'] == 1.0 and det['person_count_error'] is False and det['two_person_detected'] is True
    # 5 detections (> target_detections=4) or 1 detection -> count error
    five = (p0, p1, bystander_a, bystander_b, bystander_c)
    rew_extra, det_extra = rewards.score_candidate(target_with_bystanders, five, [None] * 5)
    assert rew_extra['person_count'] == 0.0 and det_extra['person_count_error'] is True
    rew_one, det_one = rewards.score_candidate(target_with_bystanders, (p0,), [None])
    assert rew_one['person_count'] == 0.0 and det_one['person_count_error'] is True

    # Without bystanders (target_detections=2 or None), exact 2 detections still required
    target_clean = rewards.RewardTarget(
        poses=(p0, p1), identities=(None, None), content_hw=(400, 512), contacts=(),
        background=None, background_status='absent', target_detections=2,
    )
    rew_clean, det_clean = rewards.score_candidate(target_clean, (p0, p1, bystander_a), [None] * 3)
    assert rew_clean['person_count'] == 0.0 and det_clean['person_count_error'] is True

    # 4. _emit swallows BrokenPipeError without raising
    class BrokenStream:
        def write(self, _): raise BrokenPipeError('pipe closed')
        def flush(self): pass

    cli._emit({'status': 'updated'}, stream=BrokenStream())


def test_min_face_px_skips_vlm_face_only(tmp_path):
    from types import SimpleNamespace
    import hashlib
    import numpy as np
    from PIL import Image
    from src.data.canvas_contract import CanvasSpec
    from src.pose_control.qwen21_full.native_rl import rewards

    bank = object.__new__(rewards.ImageRewardBank)
    bank.training_identity = None
    bank.appearance = None
    bank.spatial = SimpleNamespace(min_hand_px=36., min_face_px=64., interaction_crop=False, references='rgb')

    p0 = rewards.PersonPose(*_person(70., whole=True))
    p1 = rewards.PersonPose(*_person(260., whole=True))
    p_bystander = rewards.PersonPose(*_person(360., whole=True))
    bank._poses = lambda img, canvas: [p0, p1, p_bystander]

    # Slot 0 has small face (36x36 -> padded ~50x50 < 64), slot 1 has large face (90x90 -> padded > 64)
    face_boxes = (np.array([52., 20., 88., 56.]), np.array([215., 20., 305., 110.]))
    face_embs = (np.array([1., 0.], dtype=np.float32), np.array([0., 1.], dtype=np.float32))
    bank._faces = lambda img, boxes, return_boxes=False: (face_embs, face_boxes) if return_boxes else face_embs

    src_path = tmp_path / 'src.png'
    Image.new('RGB', (384, 384), (120, 120, 120)).save(src_path)
    src_sha = hashlib.sha256(src_path.read_bytes()).hexdigest()
    canvas_rec = CanvasSpec((384, 384), (384, 384), (384, 384)).metadata()
    m0 = torch.zeros((1, 384, 384), dtype=torch.float32)
    m0[:, 15:86, 55:85] = 1.
    m1 = torch.zeros((1, 384, 384), dtype=torch.float32)
    m1[:, 15:86, 245:275] = 1.
    head_masks = torch.zeros((2, 384, 384), dtype=torch.float32)
    head_masks[0, 20:56, 52:88] = 1.
    head_masks[1, 20:110, 215:305] = 1.
    sample = {
        'target_canvas': canvas_rec,
        'local_condition_v4': SimpleNamespace(person_valid=torch.tensor([[1, 1]]), source_indices=torch.tensor([[0, 1]])),
        'tgt_image': torch.zeros((3, 384, 384), dtype=torch.float32),
        'src_image': torch.zeros((3, 384, 384), dtype=torch.float32),
        'human_mask': m0,
        'human_mask_b': m1,
        'source_head_mask': head_masks,
    }
    from src.pose_control.qwen21_full.native_v5.conditioning import ROLES
    cid = CanvasSpec((384, 384), (384, 384), (384, 384)).fingerprint()
    cond = {
        'profile': 'dual_4ref',
        'primary_source_index': 0,
        'target_canvas_id': cid,
        'prompt': 'two dancers',
        'images': [{'role': role, 'file': {'path': str(src_path), 'sha256': src_sha},
                    'canvas': canvas_rec, 'canvas_id': cid, 'space': 'canvas'}
                   for role in ROLES['dual_4ref']],
    }
    tgt, _ = bank.target(sample, cond, background_failure='test_skip')
    assert all(i is not None for i in tgt.identities)
    assert '1:face' in tgt.spatial.region_plan['target_rois'] and '0:face' not in tgt.spatial.region_plan['target_rois']
    assert '0:face' in tgt.spatial.region_plan['skipped_faces']
    assert tgt.spatial.region_plan['skipped_faces']['0:face']['reason'] == 'face_too_small'
    assert tgt.target_detections == 3
