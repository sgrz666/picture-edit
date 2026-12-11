"""Numerical checks for both spatial policy objectives and reference KL."""

import math

import pytest
import torch

from src.pose_control.qwen21_semantic_rl.config import RLConfigSpec


def test_region_proxy_uses_masked_log_ratio_and_symmetric_clipping():
    from src.pose_control.qwen21_semantic_rl.spatial_loss import spatial_policy_loss

    old = torch.zeros(1, 3, dtype=torch.float64)
    new = torch.tensor([[math.log(1.44), 0, math.log(0.64)]], dtype=torch.float64)
    masks = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]]])
    region, global_loss = spatial_policy_loss(
        new, old, masks, torch.tensor([[1.0, -1.0]]), torch.tensor([2.0]), cfg=RLConfigSpec(clip=0.1),
    )

    assert float(region) == pytest.approx((-1.1 + 0.9) / 2)
    assert float(global_loss) == pytest.approx(-2.0 * (1.44 * 0.64) ** (1 / 3))


@pytest.mark.parametrize("objective", ["region_proxy", "spatialflow_paper"])
def test_one_sde_policy_update_lowers_hand_likelihood_and_raises_face_likelihood(objective):
    from src.pose_control.qwen21_semantic_rl.flow_sde import transition_tokens
    from src.pose_control.qwen21_semantic_rl.spatial_loss import spatial_policy_loss

    state = torch.zeros(1, 3, 2)
    action = torch.full_like(state, 0.05)
    velocity = torch.nn.Parameter(torch.zeros_like(state))
    opt = torch.optim.SGD([velocity], lr=0.03)
    _, old, _, _ = transition_tokens(state, velocity.detach(), 0.8, 0.6, action=action)
    _, current, _, _ = transition_tokens(state, velocity, 0.8, 0.6, action=action)
    masks = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    cfg = RLConfigSpec(region_objective=objective, spatialflow_alpha_max=1.0, spatialflow_warmup_steps=0)
    region, global_loss = spatial_policy_loss(
        current, old, masks, torch.tensor([[-1.0, 1.0]]), torch.zeros(1), cfg=cfg,
    )
    (region + global_loss).backward()
    opt.step()

    _, updated, _, _ = transition_tokens(state, velocity.detach(), 0.8, 0.6, action=action)
    delta = updated - old
    assert float(delta[0, 0]) < 0
    assert float(delta[0, 1]) > 0
    assert float(delta[0, 2]) == 0


@pytest.mark.parametrize("objective", ["region_proxy", "spatialflow_paper"])
@pytest.mark.parametrize("region_count", [0, 2])
def test_empty_region_masks_allow_backward_with_no_local_gradient(objective, region_count):
    from src.pose_control.qwen21_semantic_rl.spatial_loss import spatial_policy_loss

    new = torch.zeros(2, 3, requires_grad=True)
    old = torch.zeros_like(new, requires_grad=True)
    masks = torch.zeros(2, region_count, 3, requires_grad=True)
    region, global_loss = spatial_policy_loss(
        new, old, masks, torch.ones(2, region_count), torch.ones(2), cfg=RLConfigSpec(region_objective=objective),
    )

    assert float(region.detach()) == 0
    region.backward()
    assert new.grad.eq(0).all()
    assert old.grad is None and masks.grad is None
    assert float(global_loss.detach()) == -1


def test_paper_averages_overlapping_slot_advantage_and_region_ratio_terms():
    from src.pose_control.qwen21_semantic_rl.spatial_loss import spatial_policy_loss

    # Hard masks overlap at the middle position. Region ratios are 0.8 and 1.2.
    new = torch.tensor([[2 * math.log(0.8), 0, 2 * math.log(1.2)]], dtype=torch.float64)
    old = torch.zeros_like(new)
    masks = torch.tensor([[[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]]])
    cfg = RLConfigSpec(region_objective="spatialflow_paper", clip=0.1,
                       spatialflow_alpha_max=1.0, spatialflow_warmup_steps=0)
    region, _ = spatial_policy_loss(new, old, masks, torch.tensor([[-1.0, 2.0]]), torch.zeros(1), cfg=cfg)

    # Mixed slot advantages are -1, 0.5, 2. The overlap averages the
    # two clipped PPO contributions (-0.4 and -0.55) before area weighting.
    assert float(region) == pytest.approx((+0.9 + 2 * (-0.475) - 2.2) / 4)


def test_paper_soft_area_weighting_excludes_zero_area_regions():
    from src.pose_control.qwen21_semantic_rl.spatial_loss import spatial_policy_loss

    tokens = torch.zeros(1, 3)
    masks = torch.tensor([[[0.75, 0.75, 0.0], [0.0, 0.0, 0.25], [0.0, 0.0, 0.0]]])
    cfg = RLConfigSpec(region_objective="spatialflow_paper", spatialflow_beta=0.7, spatialflow_tau=0.01,
                       spatialflow_alpha_max=1.0, spatialflow_warmup_steps=0)
    region, _ = spatial_policy_loss(tokens, tokens, masks, torch.tensor([[1.0, 3.0, -4.0]]), torch.zeros(1), cfg=cfg)

    a, b = 1.51 ** 0.7, 0.26 ** 0.7
    assert float(region) == pytest.approx(-(a + 3 * b) / (a + b))


@pytest.mark.parametrize("step", [0, 1, 4, 10])
def test_paper_cosine_warmup_mixes_global_first_then_regions(step):
    from src.pose_control.qwen21_semantic_rl.spatial_loss import spatial_policy_loss

    tokens = torch.zeros(1, 2)
    cfg = RLConfigSpec(region_objective="spatialflow_paper", spatialflow_alpha_max=0.8, spatialflow_warmup_steps=4)
    region, global_loss = spatial_policy_loss(
        tokens, tokens, torch.ones(1, 1, 2), torch.tensor([[-1.0]]), torch.tensor([2.0]), cfg=cfg, update_index=step,
    )
    alpha = 0.8 * (1 - math.cos(math.pi * min(1, step / 4))) / 2
    assert float(region) == pytest.approx(-(2 * (1 - alpha) - alpha), abs=1e-6)
    assert float(global_loss) == -2


def test_reference_kl_is_exact_gaussian_kl_mean_scaled_and_only_current_has_gradient():
    from src.pose_control.qwen21_semantic_rl.spatial_loss import gaussian_reference_kl

    mean = torch.tensor([[[1.0, 2.0], [2.0, 4.0]]], dtype=torch.float64, requires_grad=True)
    reference = torch.tensor([[[0.0, 0.0], [0.0, 1.0]]], dtype=torch.float64, requires_grad=True)
    variance = torch.tensor(0.25, dtype=torch.float64, requires_grad=True)
    loss = gaussian_reference_kl(mean, reference, variance)
    assert float(loss.detach()) == (1 + 4 + 4 + 9) / (2 * 0.25 * 4)
    loss.backward()
    assert torch.equal(mean.grad, (mean - reference).detach())
    assert reference.grad is None and variance.grad is None

    with pytest.raises(ValueError, match="variance"):
        gaussian_reference_kl(mean, reference, 0.0)
