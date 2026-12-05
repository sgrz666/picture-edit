"""S0 contracts using real small causal Qwen blocks and both control paths."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch
from torch import nn

from src.data.canvas_contract import CanvasSpec
from src.pose_control.contact_hand_adapter import AdapterConfig, ContactHandAdapter
from tests.test_native_v7_integration import ROLES, installed, installed62, control_case, bind as bind_v7
from tests.test_native_v62_conditions import local_for


def hand_adapter():
    return ContactHandAdapter(AdapterConfig(width=32, heads=4, base_width=32, base_heads=2,
        layers=(0, 3), intra_layers=1, inter_layers=1, roi_size=32, rank=4)).requires_grad_(False)


def data_case(roles, *, x=10):
    _, control, options, inputs = control_case(roles)
    canvas = CanvasSpec((32, 64), (32, 64), (32, 64))
    canvas_id = canvas.fingerprint()
    control = replace(control, pose=replace(control.pose, canvas_ids=(canvas_id,)),
                      spatial=replace(control.spatial, canvas_ids=(canvas_id,), metadata=(
                          {**control.spatial.metadata[0], 'target_canvas_id': canvas_id},)),
                      routing=replace(control.routing, canvas_ids=(canvas_id,), metadata=(
                          {**control.routing.metadata[0], 'target_canvas_id': canvas_id},)),
                      gates=replace(control.gates, canvas_ids=(canvas_id,), metadata=(
                          {**control.gates.metadata[0], 'target_canvas_id': canvas_id},))).validate()
    from src.pose_control.contact_hand_adapter import HandCondition
    joints = torch.zeros(4, 21, 3)
    joints[1] = torch.tensor([float(x), 10., .9])
    hand = HandCondition(canvas, ('a', 'b' if len(roles) > 2 else None), joints, joints[..., 2] > 0)
    return control, options, inputs, hand


@pytest.fixture
def combined(installed):
    from src.pose_control.qwen21_full.native_v8 import NativeFullRuntimeV8, install_native_full_v8

    bare, _, v7, _, previous = installed
    runtime = NativeFullRuntimeV8.__new__(NativeFullRuntimeV8)
    nn.Module.__init__(runtime)
    runtime.config = previous.config
    for name in ('base', 'interaction_head', 'strength', 'face_controller', 'poselink'):
        setattr(runtime, name, deepcopy(getattr(previous, name)))
    runtime.hand_controller = None
    runtime.contact_hand_adapter = hand_adapter()
    runtime.requires_grad_(False)
    model = deepcopy(bare)
    processors = tuple(block.attn.processor for block in model.transformer_blocks)
    report = install_native_full_v8(model, runtime)
    assert report['architecture'] == 'native_full_v8'
    assert report['contact_hand_layers'] == (0, 3)
    assert all(block.attn.processor is processor for block, processor in zip(model.transformer_blocks, processors))
    assert not hasattr(model, 'native_v62_hand')
    assert all(not parameter.requires_grad for parameter in model.parameters())
    return v7, model.eval(), runtime


def bind_v8(model, data, roles, **kwargs):
    from src.pose_control.qwen21_full.native_v8 import bind_native_full_v8

    control, options, _, hand = data
    return bind_native_full_v8(model, control, hand, options=options, valid_mask=control.pose.coverage,
                              reference_roles=roles, reference_canvas_ids=control.pose.canvas_ids * len(roles),
                              **kwargs)


@pytest.mark.parametrize('roles', ROLES)
def test_zero_hand_residual_preserves_native_v7_and_active_hand_is_target_only(combined, roles):
    v7, model, runtime = combined
    data = data_case(roles)
    _, _, inputs, _ = data
    _, original_control, options, _ = control_case(roles)
    with torch.no_grad(), bind_v7(v7, original_control, options, roles):
        expected = v7(**inputs)[0]
    with torch.no_grad(), bind_v8(model, data, roles):
        assert torch.equal(model(**inputs)[0], expected)
    with torch.no_grad():
        runtime.contact_hand_adapter.output.shared.weight.normal_(std=.03)
    with torch.no_grad(), bind_v8(model, data, roles):
        actual = model(**inputs)[0]
    assert torch.equal(actual[:, :-8], expected[:, :-8])
    assert not torch.equal(actual[:, -8:], expected[:, -8:])
    with torch.no_grad(), bind_v8(model, data, roles, hand_strength=0.):
        assert torch.equal(model(**inputs)[0], expected)
    with torch.no_grad(), bind_v8(model, data, roles):
        assert torch.equal(model(**inputs, native_enabled=False)[0], actual)


def test_checkpoint_matches_two_eager_forwards_and_gradients(combined):
    _, model, runtime = combined
    adapter = runtime.contact_hand_adapter.requires_grad_(True)
    native_head = runtime.poselink.output_heads['0'].requires_grad_(True)
    with torch.no_grad():
        adapter.output.shared.weight.normal_(std=.03)
        native_head.weight.normal_(std=.005)
    cases = [(roles, data_case(roles, x=x)) for roles, x in zip(ROLES[:2], (10, 39))]

    def run():
        model.zero_grad(set_to_none=True)
        results = []
        for roles, data in cases:
            with bind_v8(model, data, roles):
                results.append(model(**data[2])[0])
        sum(result[:, -8:].square().mean() for result in results).backward()
        grads = {name: parameter.grad.clone() for name, parameter in model.named_parameters()
                 if parameter.grad is not None}
        return results, grads

    eager, eager_grads = run()
    assert eager_grads['contact_hand_adapter.feedback.image_query.weight'].abs().sum() > 0
    assert eager_grads['native_v62_poselink.output_heads.0.weight'].abs().sum() > 0
    model.enable_gradient_checkpointing()
    checked, checked_grads = run()
    assert eager_grads.keys() == checked_grads.keys()
    for name in eager_grads:
        torch.testing.assert_close(checked_grads[name], eager_grads[name])
    for expected, actual in zip(eager, checked):
        torch.testing.assert_close(actual, expected)
    assert model._contact_hand_execution.get() is None
    assert model._native_v62_execution.get() is None


def test_native_2d_and_fk_hand_conditions_preserve_order_and_missing_inputs():
    from src.pose_control.qwen21_full.native_v8.conditions import hand_from_native

    canvas = CanvasSpec((29, 56), (29, 56), (32, 64), (3, 1))
    local = local_for((True, False))
    local = replace(local, metadata=({**local.metadata[0], 'target_canvas_id': canvas.fingerprint(),
                                     'hand_pose_convention': 'full_axis_angle_after_pose_mean'},))
    local.hand_keypoints[0, 0, 1, 0] = torch.tensor([.25, .5, .8])
    local.hand_keypoints[0, 0, 1, 1] = torch.tensor([0., .5, 1.])
    local.hand_point_valid[0, 0, 1, :2] = True
    local.hand_pose_valid[0, 0, 1] = True
    local.hand_pose[0, 0, 1, 36 + 2] = torch.pi / 2  # SMPL-X thumb1.
    converted = hand_from_native(local, canvas)
    assert converted.person_ids == ('alice', None)
    torch.testing.assert_close(converted.joints[1, 0], torch.tensor([16., 16., .8]))
    assert converted.visible[1, 0] and not converted.visible[1, 1]
    assert converted.joint_2d_valid[1, 1]
    assert converted.joint_rotation_valid[1].sum() == 15
    assert not converted.joint_rotation_valid[1, 0] and not converted.joint_rotation_valid[1, 4::4].any()
    torch.testing.assert_close(converted.joint_rotation_6d[1, 1], torch.tensor([0., 1., 0., -1., 0., 0.]))
    assert converted.mesh is None and converted.pairs == () and not converted.present_hands()[2:].any()
    with pytest.raises(ValueError, match='Canvas'):
        hand_from_native(local, CanvasSpec((32, 64), (32, 64), (32, 64)))


def test_appearance_crops_follow_target_actor_mapping_across_source_canvases(tmp_path):
    from src.pose_control.contact_hand_adapter.conditions import verify_appearance_sources
    from src.pose_control.qwen21_full.native_v8.conditions import prepare_hand_condition
    from tests.test_native_v6_data import _bank, _local

    bank = _bank(tmp_path)
    sources, images = [], []
    for source, role in zip(bank.sources, ('source_a', 'source_b')):
        detail = source.detail
        detail.valid[0, 2] = True
        detail.support[0, 2, 3:11, 2:10] = True
        sources.append(source)
        images.append(dict(role=role, file=source.references.metadata[0]['reference_sources'][0]['rgb'],
                           canvas=source.canvas, canvas_id=source.record()['canvas_id'], space='original'))
    swapped = replace(bank, sources=tuple(sources), target_qwen_image_indices=torch.tensor([[1, 0]]),
                      target_person_ids=(('person1', 'person0'),))
    canvas = CanvasSpec((32, 64), (32, 64), (32, 64))
    local = _local(swapped, canvas, {'sha256': 'target'})
    batch = {'local_condition_v4': local, 'source_bank_v5': swapped, 'native_scene_kind': 'dual',
             'pose_provenance': ({'person_id': 'person1'},), 'pose_provenance_b': ({'person_id': 'person0'},)}
    hand, hashes, _ = prepare_hand_condition(batch, canvas, {'images': images, 'target_canvas_id': canvas.fingerprint()})
    assert hand.person_ids == ('person1', 'person0')
    assert hand.appearance_valid.tolist() == [True, False, True, False]
    assert hashes == (sources[1].rgb_sha256, sources[0].rgb_sha256)
    assert hand.appearance[0, 2][hand.appearance_mask[0]].mean() > .99  # Blue source for target A.
    assert hand.appearance[2, 0][hand.appearance_mask[2]].mean() > .99  # Red source for target B.
    verify_appearance_sources(hand, hashes)
    with pytest.raises(ValueError, match='source'):
        verify_appearance_sources(hand, hashes[::-1])


def test_explicit_geometry_binds_driver_and_cannot_override_shared_source_crops():
    from src.pose_control.qwen21_full.native_v8.conditions import hand_from_native, prepare_hand_condition

    canvas = CanvasSpec((32, 64), (32, 64), (32, 64))
    local = local_for()
    digest, driver = 'a' * 64, 'b' * 64
    local = replace(local, metadata=({**local.metadata[0], 'target_canvas_id': canvas.fingerprint(),
                                     'source_rgb_sha256': digest, 'driver_record_sha256': driver},))
    hand = hand_from_native(local, canvas)
    batch = {'local_condition_v4': local}
    spec = {'target_canvas_id': canvas.fingerprint(), 'images': (
        {'role': 'source', 'file': {'sha256': digest}, 'canvas_id': local.metadata[0]['source_canvas_id']},)}
    with pytest.raises(ValueError, match='Driver'):
        prepare_hand_condition(batch, canvas, spec, condition=hand, driver_record_sha256='c' * 64)
    prepared, *_ = prepare_hand_condition(batch, canvas, spec, condition=hand, driver_record_sha256=driver)
    assert prepared.person_ids == hand.person_ids
    supplied_crops = replace(hand, appearance=torch.rand(4, 3, 32, 32),
        appearance_valid=torch.ones(4, dtype=torch.bool), appearance_sources=(digest,) * 4, shared_appearance_source=True)
    with pytest.raises(ValueError, match='Source.*crop'):
        prepare_hand_condition(batch, canvas, spec, condition=supplied_crops, driver_record_sha256=driver)


def test_native_metric_surface_maps_use_owned_hand_pixels_and_same_camera():
    import numpy as np
    from src.pose_control.qwen21_full.dual_depth_geometry import person_condition
    from src.pose_control.qwen21_full.native_dual_depth import NativeDualConfig
    from src.pose_control.qwen21_full.native_v8.conditions import hand_from_native

    canvas = CanvasSpec((32, 64), (32, 64), (32, 64))
    local = local_for((True, False))
    local = replace(local, metadata=({**local.metadata[0], 'target_canvas_id': canvas.fingerprint()},))
    local.hand_boxes[0, 0, 0] = torch.tensor([0., 0., .5, .5])
    local.hand_roi_valid[0, 0, 0] = True
    local.person_owner[0, 0] = 1.
    local.visibility[0, 2] = 1.
    local.region_masks[0, 2, 4:8, 5:10] = 1.
    local.local_z[0, 2, 4:8, 5:10] = 2.
    local.local_z_valid[0, 2, 4:8, 5:10] = True
    local.scene_z[:] = 2.
    local.scene_z_valid[:] = True
    local.wrist_z[0, 0, 0] = 2.
    normal = np.zeros((1, 32, 64, 3), np.float32)
    normal[..., 2] = 1.
    cache = dict(z=np.full((1, 32, 64), 2., np.float32), valid=np.ones((1, 32, 64), bool),
                 normal=normal, part=np.ones((1, 32, 64), np.int64),
                 K=np.array([[100., 0., 32.], [0., 100., 16.], [0., 0., 1.]], np.float32),
                 joints_cam=np.array([[[0., 0., 2.]]]), body_height=np.array([1.8]))
    metadata = dict(person_ids=['alice'], units='metre', scale_status='calibrated', record_id='record',
                    record_sha256='driver-sha', scale_group_id='scale', camera_id='camera')
    depth = person_condition(cache, metadata, canvas, 0, NativeDualConfig().depth_config().geometry_config(), physical=True)
    condition = hand_from_native(local, canvas, person_depths=(depth,))
    assert condition.map_valid.sum((0, 2, 3)).tolist() == [20, 20, 20, 20, 0]
    assert torch.equal(condition.geometry_maps[0, :, 5, 7], torch.tensor([2., 0., 0., 1., 0.]))
    with pytest.raises(ValueError, match='camera'):
        hand_from_native(local, canvas, person_depths=(replace(depth, metadata=({**depth.metadata[0], 'camera_id': 'other'},)),))
    from src.pose_control.qwen21_full.native_v8.conditions import prepare_hand_condition

    spec = {'target_canvas_id': canvas.fingerprint(), 'images': (
        {'role': 'source', 'file': {'sha256': 'source-sha'}, 'canvas_id': local.metadata[0]['source_canvas_id']},)}
    mapped, *_ = prepare_hand_condition({'local_condition_v4': local, 'depth_condition_v2': [depth]}, canvas, spec)
    assert torch.equal(mapped.geometry_maps, condition.geometry_maps)


def test_occluded_native_wrist_cannot_restore_foreign_roi_via_v3_halo():
    from src.pose_control.qwen21_full.native_v8.conditions import prepare_hand_condition

    canvas = CanvasSpec((32, 64), (32, 64), (32, 64))
    local = local_for()
    local = replace(local, metadata=({**local.metadata[0], 'target_canvas_id': canvas.fingerprint()},))
    local.hand_keypoints[0, 0, 0, 0] = torch.tensor([.25, .25, 1.])
    local.hand_point_valid[0, 0, 0, 0] = True
    local.hand_boxes[0, 0, 0] = torch.tensor([0., 0., .5, .5])
    local.hand_roi_valid[0, 0, 0] = True
    local.region_masks[0, 2, 4:12, 12:20] = 1.
    local.visibility[0, 2] = 1.
    local.local_z[0, 2, 4:12, 12:20] = 2.
    local.local_z_valid[0, 2, 4:12, 12:20] = True
    local.wrist_z[0, 0, 0] = 2.
    local.person_owner[0, 1, 4:12, 12:20] = 1.
    local.scene_z[:] = 1.
    local.scene_z_valid[:] = True
    spec = {'target_canvas_id': canvas.fingerprint(), 'images': (
        {'role': 'source', 'file': {'sha256': 'source-sha'}, 'canvas_id': local.metadata[0]['source_canvas_id']},)}
    condition, _, support_mask = prepare_hand_condition({'local_condition_v4': local}, canvas, spec)
    assert condition.joint_2d_valid[0, 0] and condition.joint_occluded[0, 0] and not condition.visible[0, 0]
    with torch.no_grad():
        memory = hand_adapter().prepare(condition, support_mask=support_mask)
    assert not memory.roi.numel()


def test_v7_and_contact_tensors_reconstruct_strictly():
    from src.pose_control.qwen21_full.native_dual_runtime import NativeDualRuntime
    from src.pose_control.qwen21_full.native_v7 import NativeFullRuntimeV7
    from src.pose_control.qwen21_full.native_body import NativeBodyConfig, Qwen21NativeBody
    from src.pose_control.qwen21_full.native_v5.contracts import NativeConfigV5
    from src.pose_control.qwen21_full.native_v8 import NativeFullRuntimeV8

    layers = tuple(range(6))
    cfg = NativeConfigV5(verification_only=True, hidden_dim=32, num_layers=6, injection_layers=layers)
    body = Qwen21NativeBody(NativeBodyConfig(hidden_dim=32, num_layers=6, injection_layers=layers))
    previous = NativeFullRuntimeV7(NativeDualRuntime(body=body), cfg, profile='frozen')
    saved = previous.checkpoint_payload(metadata={})
    adapter = hand_adapter()
    runtime = NativeFullRuntimeV8.from_v7_checkpoint(saved, adapter, base_sha='a' * 64)
    payload = runtime.checkpoint_payload(metadata={})
    rebuilt = NativeFullRuntimeV8.from_checkpoint(payload)
    for key, value in rebuilt.state_dict().items():
        if torch.is_tensor(value):
            expected = (adapter.state_dict()[key.removeprefix('contact_hand_adapter.')]
                        if key.startswith('contact_hand_adapter.') else saved['state_dict'][key])
            assert torch.equal(value, expected), key
    assert not any(key.startswith(('hand_preparer.', 'hand_controller.')) for key in rebuilt.state_dict())
    assert rebuilt.contact_hand_adapter.config.layers == adapter.config.layers
    assert all(not parameter.requires_grad for parameter in rebuilt.parameters())
    with pytest.raises(ValueError, match='V8'):
        NativeFullRuntimeV8.from_checkpoint(saved)
    with pytest.raises(ValueError, match='V7'):
        NativeFullRuntimeV7.from_checkpoint(payload)
    with pytest.raises(ValueError, match='Contact Hand'):
        rebuilt.set_trainability('hand-heads')
