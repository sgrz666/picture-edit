import pytest


def test_face_hand_reward_preserves_slots_and_penalizes_worst_hand():
    from src.pose_control.qwen21_full.native_rl.spatial_reward import parse_region_response, region_score

    normal = parse_region_response('{"assessable":true,"score":[25,25],"severity":"normal","reasoning":"clear"}')
    severe = parse_region_response('{"assessable":true,"score":[20,20],"severity":"severe","reasoning":"extra fingers"}')
    occluded = parse_region_response('{"assessable":false,"score":null,"severity":null,"reasoning":"occluded"}')
    regions = {'0:face': {'sc': normal, 'pq': normal}, '0:left_hand': {'pq': normal},
               '1:left_hand': {'pq': severe}, '1:right_hand': {'pq': occluded}}
    result = region_score(regions, tuple(regions))
    assert result['face_consistency'] == 1.
    assert result['hand_anatomy'] == pytest.approx(.7 * (1 + .03) / 2 + .3 * .03)
    assert result['reward'] == pytest.approx(.4 + .6 * result['hand_anatomy'])
    regions['1:left_hand'] = None
    assert region_score(regions, tuple(regions))['hand_anatomy'] == pytest.approx(.35)
    assert region_score({}, ())['reward'] is None
    with pytest.raises(ValueError, match='region'):
        region_score({}, ('0:face',))


def test_crop_worker_preserves_original_source_resolution_and_dual_binding(tmp_path):
    from types import SimpleNamespace

    from PIL import Image
    from src.data.canvas_contract import CanvasSpec, native_pad
    from src.pose_control.qwen21_full.native_rl.spatial_reward import DEFAULT_MODE, FACE_SC_PROMPT, STRUCTURE_PROMPT, spatial_target
    from src.pose_control.qwen21_full.native_rl.spatial_worker import _Model, ordered_results
    from src.pose_control.qwen21_full.native_v62.training.io import file_sha

    def asset(name, size, color):
        path = tmp_path / f'{name}.png'
        Image.new('RGB', size, color).save(path)
        return {'path': str(path), 'sha256': file_sha(path)}

    source = CanvasSpec((64, 64), (32, 32), (64, 64), (16, 16), policy='letterbox')
    target_canvas = native_pad((64, 64))
    assets = []
    for index, role in enumerate(('source_a', 'source_b', 'person_0_pose', 'person_1_pose', 'combined_pose')):
        canvas = source if index < 2 else target_canvas
        assets.append({'role': role, 'space': 'original' if index < 2 else 'canvas',
                       'file': asset(role, (64, 64), ('red', 'blue', 'black', 'black', 'black')[index]),
                       'canvas': canvas.metadata(), 'canvas_id': canvas.fingerprint()})
    condition = {'profile': 'dual_source_5ref', 'primary_source_index': 0, 'images': assets,
                 'target_canvas_id': target_canvas.fingerprint()}
    box = [20, 20, 36, 36]
    face, hand = '0:face', '1:right_hand'
    plan = {'target_rois': {face: box, hand: box}, 'source_faces': {face: {'source_index': 1, 'box': box}}}
    target = spatial_target(condition, 'rgb', slot_sources=[1, 0], region_plan=plan)
    assert target.face_references[face]['crop'] == [8, 8, 40, 40]
    with pytest.raises(ValueError, match='source binding'):
        spatial_target(condition, 'rgb', slot_sources=[0, 1], region_plan=plan)

    model = _Model.__new__(_Model)
    model.args = SimpleNamespace(mode=DEFAULT_MODE, batch_size=2, structure_audit=True, max_pixels=262144)
    seen = []
    def predict(batches, prompt, *, stream, max_pixels=None):
        assert stream == 'region'
        if prompt == STRUCTURE_PROMPT:
            assert max_pixels == 65536 and all(batch[0].size == (64, 64) for batch in batches)
        seen.extend((prompt, [im.size for im in batch], [im.getpixel((0, 0)) for im in batch]) for batch in batches)
        return [{'assessable': True, 'score': [25, 25], 'severity': 'normal'} for _ in batches]
    model._predict = predict
    files = [{'id': i, **asset(f'candidate-{i}', (64, 64), 'lime'), **target.candidate_canvas,
              'rois': {face: box, hand: box} if i == 0 else {face: box}} for i in range(2)]
    rows = model.score({'face_references': target.face_references, 'region_ids': [face, hand], 'candidates': files})
    first, second = ordered_results(rows, 2, DEFAULT_MODE, region_ids=(face, hand))
    assert seen[0] == (FACE_SC_PROMPT, [(32, 32), (16, 16)], [(0, 0, 255), (0, 255, 0)])
    assert first['reward'] == 1. and second['reward'] == .4
    assert first['structure']['severity'] == 'normal'
    assert second['regions'][hand]['status'] == 'missing_detection'


def test_spatial_score_uses_two_strict_subscores():
    from src.pose_control.qwen21_full.native_rl.spatial_reward import parse_scores, spatial_score

    semantic = parse_scores('```json\n{"edit_region": [], "score": [20, 15]}\n```')
    quality = parse_scores('{"score": [25, 20]}')
    result = spatial_score(semantic, quality, 'official')
    assert result['reward'] == pytest.approx((18 / 25)**.8 * (22.5 / 25)**.2)
    assert spatial_score(semantic, quality, 'complementary')['reward'] == pytest.approx(.6**.8 * .9**.2)
    assert parse_scores('<think>\n</think>\n{"naturalness": 18, "artifacts": 15}', stream='pq') == [18, 15]
    with pytest.raises(ValueError, match='SpatialReward'):
        parse_scores('{"naturalness": 18, "artifacts": 15}', stream='sc')
    for invalid in ('[20, 21]', '{"score": [25, true]}', '{"score": [4, 26]}', '{"score": [8, NaN]}', '{"score": [20]}'):
        with pytest.raises(ValueError, match='SpatialReward'):
            parse_scores(invalid)


def test_visual_linear_ignores_if_and_retains_model_evidence():
    from src.pose_control.qwen21_full.native_rl.spatial_reward import parse_response, spatial_score
    from src.pose_control.qwen21_full.native_rl.spatial_worker import ordered_results

    sc = parse_response('{"score":[25,25],"reasoning":"Matches source","edit_region":[{"id":0,"bbox_2d":[10,20,40,60]}]}')
    pq = parse_response('{"naturalness":18,"artifacts":15,"reasoning":"Some blur"}', stream='pq')
    result, = ordered_results([{'id': 0, 'sc': sc['score'], 'pq': pq['score'],
                                'sc_evidence': sc['evidence'], 'pq_evidence': pq['evidence']}], 1, 'visual-linear')
    assert result['reward'] == pytest.approx(.796)
    assert result['reward'] == spatial_score([0, 25], [18, 15], 'visual-linear')['reward']
    assert result['instruction_following'] == 25
    assert result['sc_evidence']['edit_region'][0]['bbox_2d'] == [10, 20, 40, 60]
    assert result['pq_evidence']['reasoning'] == 'Some blur'
    assert spatial_score([0, 0], [0, 0], 'visual-linear')['reward'] == 0.
    assert spatial_score([0, 25], [25, 25], 'visual-linear')['reward'] == pytest.approx(1.)


def test_spatial_crop_uses_bound_canvas_at_scoring_time(tmp_path):
    from PIL import Image
    from src.pose_control.qwen21_full.native_rl.spatial_worker import _image
    from src.pose_control.qwen21_full.native_v62.training.io import file_sha

    path = tmp_path / 'padded.png'
    image = Image.new('RGB', (32, 32))
    image.paste('red', (3, 5, 27, 29))
    image.save(path)
    entry = {'path': str(path), 'sha256': file_sha(path), 'crop': (3, 5, 27, 29), 'size': (32, 32)}
    observed = _image(entry)
    assert observed.size == (24, 24)
    assert observed.getextrema() == ((255, 255), (0, 0), (0, 0))
    with pytest.raises(ValueError, match='Canvas'):
        _image({**entry, 'size': (32, 31)})


@pytest.mark.parametrize('scene,expected', [
    ('single', {'pose': .25, 'hands': 1/6, 'identity': 5/24, 'background': .125,
                'spatial_face': .10, 'spatial_hand': .15}),
    ('dual', {'pose': .95/6, 'hands': .95*.125, 'identity': .95/6, 'binding': .95*.125, 'layout': .95/15,
              'contact': .95*7/120, 'background': .95/24, 'person_count': .0375,
              'spatial_face': .10, 'spatial_hand': .15}),
])
def test_fixed_weight_ablation_keeps_nonvisual_ratios(scene, expected):
    from src.pose_control.qwen21_full.native_rl.cli import _arguments, _reward_weights

    defaults = _arguments(['check-data', '--config', 'c.json', '--spatial-model', 'model'])
    assert defaults.spatial_mode == 'face-hand'
    assert defaults.spatial_weight == .25
    assert defaults.spatial_std_floor == .005
    assert defaults.reward_profile == 'hands42'
    assert _reward_weights(scene, pose_only=False, profile='hands42', spatial_weight=.25) == pytest.approx(expected)
    for weight in (.10, .25, .40):
        weights = _reward_weights(scene, pose_only=False, profile='hands42', spatial_weight=weight)
        assert weights['spatial_face'] + weights['spatial_hand'] == pytest.approx(weight)
        assert sum(weights.values()) == pytest.approx(1.)
        for name in expected.keys() - {'spatial_face', 'spatial_hand'}:
            assert weights[name] / (1 - weight) == pytest.approx(expected[name] / .75)


@pytest.mark.parametrize('profile,roles', [
    ('single_2ref', ['source', 'target_pose']),
    ('dual_4ref', ['source', 'combined_pose', 'person_0_pose', 'person_1_pose']),
    ('dual_source_5ref', ['source_a', 'source_b', 'person_0_pose', 'person_1_pose', 'combined_pose']),
])
def test_spatial_references_keep_native_order_and_exclude_target_rgb(profile, roles, tmp_path):
    from PIL import Image
    from src.data.canvas_contract import native_pad
    from src.pose_control.qwen21_full.native_rl.spatial_reward import spatial_target
    from src.pose_control.qwen21_full.native_v62.training.io import file_sha

    canvas = native_pad((32, 32))
    assets = []
    for role in roles:
        path = tmp_path / f'{role}.png'
        Image.new('RGB', (32, 32)).save(path)
        assets.append({'role': role, 'space': 'canvas', 'file': {'path': str(path), 'sha256': file_sha(path)},
                       'canvas': canvas.metadata(), 'canvas_id': canvas.fingerprint()})
    spec = {'profile': profile, 'primary_source_index': 0, 'images': assets, 'target_canvas_id': canvas.fingerprint()}
    slots = [1, 0] if profile == 'dual_source_5ref' else None
    guided = spatial_target(spec, 'guides', slot_sources=slots)
    assert guided.roles == tuple(roles)
    if slots:
        assert 'Slot 0 belongs to Source B' in guided.instruction
    rgb = spatial_target(spec, 'rgb')
    assert rgb.record()['candidate_canvas'] == {'size': (32, 32), 'crop': (0, 0, 32, 32)}
    assert rgb.roles == (('source_a', 'source_b') if profile == 'dual_source_5ref' else ('source',))
    assert guided.prompt_sha256 != rgb.prompt_sha256
    with pytest.raises(ValueError, match='references'):
        spatial_target({**spec, 'images': assets + [{**assets[0], 'role': 'target_rgb'}]}, 'guides')


def test_spatial_worker_validates_candidate_identity_and_weight_is_opt_in():
    from src.pose_control.qwen21_full.native_rl.cli import _reward_weights
    from src.pose_control.qwen21_full.native_rl.spatial_worker import ordered_results

    a, b = {'id': 0, 'sc': [20, 18], 'pq': [24, 21]}, {'id': 1, 'sc': [10, 9], 'pq': [24, 21]}
    assert [row['id'] for row in ordered_results([b, a], 2, 'official')] == [0, 1]
    with pytest.raises(ValueError, match='candidate'):
        ordered_results([a, a], 2, 'official')
    with pytest.raises(ValueError, match='candidate'):
        ordered_results([a], 2, 'official')
    base = _reward_weights('dual', pose_only=False)
    mixed = _reward_weights('dual', pose_only=False, spatial_weight=.1)
    assert mixed['spatial_face'] + mixed['spatial_hand'] == pytest.approx(.1) and 'spatial_face' not in base
    assert mixed['binding'] == pytest.approx(.9 * base['binding'])
    assert sum(mixed.values()) == pytest.approx(1.)


def test_spatial_failure_disables_the_whole_group(tmp_path):
    import json
    from types import SimpleNamespace
    from src.pose_control.qwen21_full.native_rl.cli import _add_spatial, _regressions

    def fail(*_):
        raise RuntimeError('worker timed out')

    group = [{'reward': {'pose': .5}}, {'reward': {'pose': .7}}]
    bank = SimpleNamespace(spatial=SimpleNamespace(score_group=fail))
    with pytest.raises(RuntimeError, match='timed out'):
        _add_spatial(bank, SimpleNamespace(spatial=object()), ['a.png', 'b.png'], group, tmp_path, ('train', 2))
    assert all('spatial' not in row['reward'] for row in group)
    assert json.loads((tmp_path / 'evaluation-failed.json').read_text())['evaluator'] == 'spatialreward'
    args = SimpleNamespace(spatial_model='model', pose_drop=.02, id_drop=.02, background_drop=.02, binding_drop=.02,
                           hands_drop=.02, two_person_drop=.02)
    assert _regressions({'pose': .8, 'background': .4, 'binding': .5},
                        {'pose': .7, 'background': .6, 'binding': .6}, args) == ['background', 'binding']
    assert _regressions({'pose': .8, 'hands': .8, 'two_person_detection_rate': .8},
                        {'pose': .8, 'hands': .8, 'hands_gesture': .7, 'two_person_detection_rate': .9},
                        args) == ['hands_gesture', 'two_person_detection_rate']
