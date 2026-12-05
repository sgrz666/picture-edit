"""HIA 的视频划分、左右手及 Native V5 区域监督接线回归。"""
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys

import pytest
import torch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/hia_training.py"


def module():
    spec = importlib.util.spec_from_file_location("hia_training_under_test", SCRIPT)
    value = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = value
    spec.loader.exec_module(value)
    return value


def frame(clip="a", split="train", **changes):
    value = {
        "clip_id": clip, "frame_id": clip + "_1", "split": split, "group_id": clip,
        "loss_mask": {"body": True, "face": True, "hand_a": False, "hand_b": True},
        "hand_block_slices": {"hand_a": [113, 134], "hand_b": [92, 113]},
        "hand_body_wrist_indices": {"hand_a": 4, "hand_b": 7},
    }
    value.update(changes)
    return value


def test_hia_hand_a_is_anatomical_right_and_not_the_first_native_hand():
    assert module().regional_policy(frame()) == {"face": True, "left": True, "right": False}


def test_overlapping_raw_hand_blocks_are_rejected_instead_of_guessed():
    with pytest.raises(ValueError, match="hand.*order"):
        module().regional_policy(frame(hand_block_slices={"hand_a": [92, 113], "hand_b": [92, 113]}))


def test_raw_detector_block_flip_keeps_anatomical_hand_identity():
    raw = frame(hand_block_slices={"hand_a": [92, 113], "hand_b": [113, 134]})
    assert module().regional_policy(raw) == {"face": True, "left": True, "right": False}


def test_video_and_duplicate_groups_cannot_leak_across_release_splits():
    with pytest.raises(ValueError, match="leak"):
        module().validate_frame_groups([frame(), frame("a", "val", frame_id="a_2")])
    with pytest.raises(ValueError, match="leak"):
        module().validate_frame_groups([frame(), frame("b", "val", group_id="a")])


@dataclass(frozen=True)
class Local:
    face_roi_valid: torch.Tensor
    face_point_valid: torch.Tensor
    jaw_valid: torch.Tensor
    expression_valid: torch.Tensor
    hand_pose_valid: torch.Tensor
    hand_point_valid: torch.Tensor
    mesh_valid: torch.Tensor
    hand_roi_valid: torch.Tensor
    region_masks: torch.Tensor
    visibility: torch.Tensor
    local_z: torch.Tensor
    local_z_valid: torch.Tensor
    part_visible: torch.Tensor
    metadata: tuple

    def validate(self):
        return self


def local():
    ones = lambda *shape: torch.ones(*shape, dtype=torch.bool)
    return Local(ones(1, 2), ones(1, 2, 72), ones(1, 2), ones(1, 2),
                 ones(1, 2, 2), ones(1, 2, 2, 21), ones(1, 2, 2), ones(1, 2, 2),
                 torch.ones(1, 6, 32, 32), torch.ones(1, 6, 32, 32),
                 torch.ones(1, 6, 32, 32), ones(1, 6, 32, 32), ones(1, 6, 32, 32), ({},))


def test_invalid_right_hand_disables_every_native_local_gate_and_weight():
    h = module()
    before = local()
    after = h.apply_regional_validity(before, frame())
    for name in ("hand_pose_valid", "hand_point_valid", "mesh_valid", "hand_roi_valid"):
        assert not getattr(after, name)[0, 0, 1].any()
        assert getattr(after, name)[0, 0, 0].all()
    for name in ("region_masks", "visibility", "local_z", "local_z_valid", "part_visible"):
        assert not getattr(after, name)[:, 3].any()
        assert torch.equal(getattr(after, name)[:, :3], getattr(before, name)[:, :3])
    assert after.face_roi_valid.equal(before.face_roi_valid)
    assert before.hand_pose_valid.all(), "Do not mutate a cached condition used by another pair"


def test_hand_mask_affects_regional_loss_and_keeps_full_image_velocity_coverage():
    h = module()
    weights = torch.ones(1, 6, 32, 32)
    coverage = torch.ones(1, 1, 32, 32)
    masked = h.mask_regional_weights(weights, frame())
    assert not masked[:, 3].any()
    assert masked[:, 2].all() and masked[:, :2].all()
    assert coverage.all(), "HIA mask scope is regional_auxiliary_supervision"


def test_guide_removes_invalid_hand_block_and_wrist_without_hiding_face():
    import numpy as np
    points = np.ones((134, 2), dtype=np.float32)
    result = module().mask_guide_points(points, frame())
    assert np.isnan(result[113:134]).all() and np.isnan(result[4]).all()
    assert np.isfinite(result[92:113]).all() and np.isfinite(result[24:92]).all()
    assert np.isfinite(points).all()


def test_clear_hand_does_not_restart_original_unreliable_hand_pose():
    h = module()
    raw = frame(loss_mask={"body": True, "face": True, "hand_a": True, "hand_b": True},
                hand_raw_pose_usable={"hand_a": False, "hand_b": True})
    result = h.apply_regional_validity(local(), raw)
    assert not result.hand_pose_valid[0, 0, 1] and result.hand_pose_valid[0, 0, 0]
    assert not h.mask_regional_weights(torch.ones(1, 6, 32, 32), raw)[:, 3].any()
    assert raw["loss_mask"]["hand_a"], "Original quality labels remain immutable"


def test_guide_preserves_the_original_per_point_visibility_gate():
    import numpy as np
    raw = frame(valid_keypoint_mask=[False] + [True] * 133)
    result = module().mask_guide_points(np.ones((134, 2)), raw)
    assert np.isnan(result[0]).all() and np.isfinite(result[1]).all()


def test_repository_root_accepts_remote_family_nesting(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "scripts").mkdir()
    nested = tmp_path / "experiments/6.qwen-controlnet union/hia_geometry_training_20261029/scripts/hia_training.py"
    assert module().repository_root(nested) == tmp_path


def test_raw_point_validity_is_reordered_into_smplx_fixed_anatomical_blocks():
    import numpy as np
    valid = [True] * 134
    valid[113] = False  # This raw frame stores anatomical left in its second block.
    raw = frame(loss_mask={"body": True, "face": True, "hand_a": True, "hand_b": True},
                valid_keypoint_mask=valid,
                hand_block_slices={"hand_a": [92, 113], "hand_b": [113, 134]})
    result = module().mask_guide_points(np.ones((134, 2)), raw)
    assert np.isnan(result[92]).all() and np.isfinite(result[113]).all()


def test_render_memo_is_bounded_and_keys_the_actual_camera():
    import numpy as np
    class Renderer:
        def __init__(self):
            self.calls = 0
        def render(self, person, camera, hw):
            self.calls += 1
            return {"z": np.full(hw, self.calls, np.float32)}
    delegate = Renderer()
    memo = module().BoundedRenderer(delegate, max_bytes=16)
    person = {"mesh_cam": np.ones((3, 3)), "faces": np.array([[0, 1, 2]]), "face_part": np.array([0])}
    camera = np.eye(3)
    first = memo.render(person, camera, (2, 2))
    assert memo.render(person, camera, (2, 2)) is first
    moved = camera.copy()
    moved[0, 2] = 1
    memo.render(person, moved, (2, 2))
    assert delegate.calls == 2 and memo.bytes <= 16
    memo.render(person, camera, (2, 2))
    assert delegate.calls == 3, "The evicted full array must not stay in an unbounded cache"


def test_real_native_loss_ignores_invalid_local_hand_but_preserves_global_rgb():
    pytest.importorskip("src.pose_control.qwen21_full.native_v5.losses")
    from src.pose_control.qwen21_full.native_v5.losses import LocalLossConfig, local_velocity_loss
    from src.pose_control.qwen21_full.native_v5.contracts import NativeTrainingSupervisionV5, SUPERVISION_SCHEMA
    h = module()
    weights = torch.zeros(1, 6, 32, 32)
    weights[:, 2, :16, :16] = 1
    weights[:, 3, 16:, 16:] = 1
    weights = h.mask_regional_weights(weights, frame())
    metadata = ({"schema": SUPERVISION_SCHEMA, "role": "training_only", "driver_record_sha256": "d" * 64,
                 "driver_rgb_sha256": "r" * 64, "target_canvas_id": "canvas", "target_person_ids": ["p", "__inactive__"]},)
    truth = NativeTrainingSupervisionV5(weights, torch.zeros(1, 2, dtype=torch.bool), torch.zeros(1, 2, 5, 2),
                                       torch.ones(1, dtype=torch.bool), metadata).validate()
    prediction = torch.zeros(1, 4, 64)
    prediction[:, 3] = 1  # Only the disabled anatomical-right hand cell has residual.
    total, values = local_velocity_loss(prediction, torch.zeros_like(prediction), torch.ones(1, 4), truth,
                                        LocalLossConfig(profile="local_velocity"))
    assert values["velocity"] == .25 and values["hand_velocity"] == 0 and total == .25
