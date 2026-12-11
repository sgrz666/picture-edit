import pytest
import torch

from src.pose_control.residual_ablation import (
    ResidualScales,
    residual_ablation,
    residual_write_enabled,
    scale_residual,
)


def test_ablation_scales_are_independent_and_restore_default():
    raw = torch.tensor([2.0])
    calls = []
    assert scale_residual('body', raw, raw, layer=5) is raw
    scales = ResidualScales(global_scale=0.5, body_scale=0, hand_scale=0, face_scale=0.75)
    with residual_ablation(scales, lambda *args: calls.append(args)):
        assert scale_residual('body', raw, raw, layer=5).item() == 0
        assert scale_residual('poselink', raw, raw, layer=5).item() == 1
        assert scale_residual('interaction', raw, raw, layer=5).item() == 1
        assert scale_residual('face', raw, raw, layer=7).item() == 1.5
        assert not residual_write_enabled('hand')
        assert not residual_write_enabled('hand_prior')
    assert calls[0][2] is raw
    assert calls[0][3].item() == 0
    assert residual_write_enabled('hand')


def test_disabled_write_zero_even_if_raw_is_nonfinite():
    raw = torch.tensor([float('nan'), float('inf')])
    with residual_ablation(ResidualScales(global_scale=0)):
        assert scale_residual('interaction', raw, raw, layer=5).eq(0).all()
    with pytest.raises(ValueError):
        ResidualScales(face_scale=float('nan'))
