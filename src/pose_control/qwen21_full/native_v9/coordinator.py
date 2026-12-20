"""Unified real-sigma DenoiseControlCoordinator, spatial handover, and residual capping."""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

from ...contact_hand_adapter.geometry import pixel_geometry, restrict_support
from .contracts import COORDINATED_BRANCHES, ControlConfigV9


@dataclass(frozen=True)
class SpatialMasksV9:
    """Target-grid [B, N] float32 masks in [0, 1] for spatial decoupling & ROI diagnostics."""

    face: torch.Tensor          # [B, N] target visible owned face mask
    hand: torch.Tensor          # [B, N] target visible owned hand support mask
    body_fg: torch.Tensor       # [B, N] target foreground body support mask
    contact: torch.Tensor       # [B, N] dual-person contact region mask
    token_hw: tuple[int, int]

    def to(self, device) -> 'SpatialMasksV9':
        return SpatialMasksV9(
            face=self.face.to(device=device, dtype=torch.float32),
            hand=self.hand.to(device=device, dtype=torch.float32),
            body_fg=self.body_fg.to(device=device, dtype=torch.float32),
            contact=self.contact.to(device=device, dtype=torch.float32),
            token_hw=self.token_hw,
        )


def _soft_blur_2d(mask_bn: torch.Tensor, token_hw: tuple[int, int], kernel: int) -> torch.Tensor:
    if kernel <= 1:
        return mask_bn
    b, n = mask_bn.shape
    th, tw = token_hw
    if th * tw != n:
        return mask_bn
    grid = mask_bn.reshape(b, 1, th, tw)
    pad = kernel // 2
    # Preserve peak visibility inside ROI while softening the outer boundary slightly.
    smoothed = F.avg_pool2d(grid, kernel_size=kernel, stride=1, padding=pad)
    return torch.maximum(grid, smoothed).reshape(b, n).clamp(0.0, 1.0)


def extract_spatial_masks(
    control,
    *,
    hand_condition=None,
    hand_memory=None,
    hand_support_mask=None,
    device=None,
) -> SpatialMasksV9:
    """Derive exact target visible Face, Hand, Body-FG, and Contact masks on the token grid."""
    pose = control.pose
    b, n = pose.coverage.shape
    th, tw = pose.target_token_hw
    dev = pose.coverage.device if device is None else device

    # 1. Target visible owned Face mask from PreparedLocalV5.pixel_weights[:, 0:2]
    face = torch.zeros((b, n), device=dev, dtype=torch.float32)
    if control.local is not None:
        face_px = control.local.pixel_weights[:, :2].to(device=dev, dtype=torch.float32).sum(1, keepdim=True).clamp(0.0, 1.0)
        face = F.avg_pool2d(face_px, 16).flatten(1).clamp(0.0, 1.0)

    # 2. Target visible owned Hand mask from Contact Hand V3 memory or condition
    hand = torch.zeros((b, n), device=dev, dtype=torch.float32)
    if hand_memory is not None and hand_memory.support is not None:
        h_support = hand_memory.support.to(device=dev, dtype=torch.float32).sum(0).clamp(0.0, 1.0)
        if h_support.numel() == n:
            hand[0] = h_support
    elif hand_condition is not None:
        cond = hand_condition.to(dev)
        _, support_px = pixel_geometry(cond, legacy=False, renderer_support=True)
        if hand_support_mask is not None:
            support_px = restrict_support(support_px, hand_support_mask.to(dev))
        pooled = F.avg_pool2d(support_px.float(), cond.canvas.stride).flatten(1).sum(0).clamp(0.0, 1.0)
        if pooled.numel() == n:
            hand[0] = pooled

    # 3. Foreground body mask and dual-person contact mask
    active = pose.person_valid.to(dev)[:, None].float()
    body_fg = (pose.owner.to(dev).float() * active).sum(-1).clamp(0.0, 1.0)
    if body_fg.max() <= 0:
        body_fg = (pose.projected.to(dev).float() * active).sum(-1).clamp(0.0, 1.0)
    both_valid = pose.person_valid.to(dev).all(1)[:, None].float()
    contact = (pose.contact.to(dev).float() * active).amax(-1).clamp(0.0, 1.0) * both_valid

    return SpatialMasksV9(face=face, hand=hand, body_fg=body_fg, contact=contact, token_hw=(th, tw))


class CoordinatedStrengthView:
    """Drop-in callable wrapper around NativeStrengthController applying V9 real-sigma schedules."""

    def __init__(self, base_strength, coordinator: 'DenoiseControlCoordinator'):
        self._base = base_strength
        self._coordinator = coordinator

    @property
    def schedules(self):
        return self._base.schedules

    def enabled(self, branch, options):
        if not self._base.enabled(branch, options):
            return False
        if branch in COORDINATED_BRANCHES:
            return self._coordinator.potentially_active(branch)
        return True

    def __call__(self, branch, layer, sigma, options):
        gain = self._base(branch, layer, sigma, options)
        if branch in COORDINATED_BRANCHES:
            gain = gain * self._coordinator.branch_multiplier(branch, sigma).to(device=gain.device, dtype=gain.dtype)
        return gain


class DenoiseControlCoordinator(nn.Module):
    """Unified real-sigma temporal scheduler, dynamic spatial decoupler, and residual magnitude cap."""

    _GROUP_FOR_BRANCH = {
        'body': 'pose_gain',
        'poselink': 'pose_gain',
        'interaction': 'interaction_gain',
        'face_geometry': 'face_gain',
        'face_identity': 'face_gain',
        'face_texture': 'face_gain',
        'detail': 'face_gain',
        'contact_hand': 'hand_gain',
    }

    def __init__(self, config: ControlConfigV9 | None = None):
        super().__init__()
        self.set_config(config or ControlConfigV9.e0_baseline())

    def set_config(self, config: ControlConfigV9) -> None:
        if not isinstance(config, ControlConfigV9):
            raise TypeError('ControlConfigV9 required')
        self.config = config
        self.schedules = config.resolved_schedules()
        self._identity = config.is_identity()

    def is_identity(self) -> bool:
        return self._identity

    def group_gain(self, branch: str) -> float:
        if branch not in self._GROUP_FOR_BRANCH:
            raise ValueError(f'Unknown coordinated branch: {branch}')
        return float(getattr(self.config, self._GROUP_FOR_BRANCH[branch]))

    def potentially_active(self, branch: str) -> bool:
        return self.group_gain(branch) > 0.0 and self.schedules[branch].potentially_active()

    def branch_multiplier(self, branch: str, sigma: torch.Tensor) -> torch.Tensor:
        if branch not in self._GROUP_FOR_BRANCH:
            raise ValueError(f'Unknown coordinated branch: {branch}')
        if not torch.is_tensor(sigma) or sigma.ndim != 1 or not torch.isfinite(sigma).all() or ((sigma < 0) | (sigma > 1)).any():
            raise ValueError('Real normalized sigma [B] in [0, 1] required')
        g = self.group_gain(branch)
        if self._identity:
            return torch.ones_like(sigma, dtype=torch.float32)
        return self.schedules[branch].value(sigma) * g

    def pose_spatial_attenuation(
        self,
        sigma: torch.Tensor,
        masks: SpatialMasksV9 | None,
        *,
        target: str = 'body',
    ) -> torch.Tensor | None:
        """Compute M_tilde_pose(x, sigma) / M_pose(x) = [1 - beta_h(sigma)*M_h(x)][1 - beta_f(sigma)*M_f(x)]."""
        spatial = self.config.spatial
        if not spatial.enabled or masks is None:
            return None
        if target == 'body' and not spatial.apply_to_body:
            return None
        if target == 'poselink' and not spatial.apply_to_poselink:
            return None
        if target == 'interaction' and not spatial.attenuate_interaction:
            return None

        beta_h = spatial.beta_hand.value(sigma).clamp(0.0, 1.0)[:, None]  # [B, 1]
        beta_f = spatial.beta_face.value(sigma).clamp(0.0, 1.0)[:, None]  # [B, 1]
        if not bool(beta_h.any()) and not bool(beta_f.any()):
            return None

        m_h = _soft_blur_2d(masks.hand, masks.token_hw, spatial.mask_blur_kernel)
        m_f = _soft_blur_2d(masks.face, masks.token_hw, spatial.mask_blur_kernel)
        attenuation = (1.0 - beta_h * m_h) * (1.0 - beta_f * m_f)
        attenuation = attenuation.clamp(min=float(spatial.min_pose_retention), max=1.0)

        if target == 'poselink' and spatial.preserve_contact_floor > 0.0 and bool((masks.contact > 0.05).any()):
            contact_floor = (masks.contact * float(spatial.preserve_contact_floor)).clamp(0.0, 1.0)
            attenuation = torch.where(masks.contact > 0.05, torch.maximum(attenuation, contact_floor), attenuation)
        return attenuation

    def apply_residual_cap(
        self,
        branch: str,
        delta: torch.Tensor,
        hidden: torch.Tensor | None,
        *,
        active_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """Limit RMS relative to hidden, or absolute RMS for condition-only writes."""
        cap = self.config.residual_cap.cap_for(branch)
        if cap is None or delta.numel() == 0:
            return delta, {'capped': False, 'cap': cap, 'scale': 1.0}

        eps = float(self.config.residual_cap.eps)
        mode = self.config.residual_cap.mode
        soft = self.config.residual_cap.soft
        d = delta.float()
        h = None if hidden is None else hidden.float()

        if mode == 'per_token_norm':
            if h is None:
                # vector_norm has a finite backward at fully masked and zero-init tokens.
                ratio = torch.linalg.vector_norm(d, dim=-1, keepdim=True) / (d.shape[-1] ** .5)
            else:
                d_norm = d.square().mean(dim=-1, keepdim=True).sqrt()
                h_norm = h.square().mean(dim=-1, keepdim=True).sqrt()
                ratio = d_norm / (h_norm + eps)
            if soft:
                knee = 0.8 * cap
                excess = (ratio - knee).clamp_min(0.0)
                target_ratio = knee + (cap - knee) * torch.tanh(excess / max(cap - knee, 1e-6))
                scale = torch.where(ratio > knee, target_ratio / ratio.clamp_min(eps), torch.ones_like(ratio))
            else:
                scale = (cap / ratio.clamp_min(eps)).clamp_max(1.0)
            capped = (d * scale).to(delta.dtype)
            active = ratio > 0
            max_pre = float(ratio.max().detach().item()) if ratio.numel() else 0.0
            mean_scale = float(scale[active].mean().detach().item()) if bool(active.any()) else 1.0
            return capped, {
                'capped': bool((scale < 1.0 - 1e-6).any().detach().item()),
                'cap': cap,
                'pre_ratio': max_pre,
                'scale': mean_scale,
            }

        # mode == 'active_roi_rms': compute RMS over active tokens so background never dilutes the ratio.
        if active_mask is None:
            active = d.abs().amax(dim=-1) > 0
        else:
            active = active_mask.to(device=d.device) > 0.05
            if not bool(active.any()):
                active = d.abs().amax(dim=-1) > 0
        if not bool(active.any()):
            return delta, {'capped': False, 'cap': cap, 'pre_ratio': 0.0, 'scale': 1.0}

        d_act = d[active]
        d_rms = d_act.square().mean().sqrt()
        ratio = d_rms if h is None else d_rms / (h[active].square().mean().sqrt() + eps)
        if soft:
            knee = 0.8 * cap
            if float(ratio.detach().item()) <= knee:
                scale = ratio.new_tensor(1.0)
            else:
                target_ratio = knee + (cap - knee) * torch.tanh((ratio - knee) / max(cap - knee, 1e-6))
                scale = target_ratio / ratio.clamp_min(eps)
        else:
            scale = (cap / ratio.clamp_min(eps)).clamp_max(1.0)
        scale_val = float(scale.detach().item())
        capped = (d * scale).to(delta.dtype) if scale_val < 1.0 - 1e-6 else delta
        return capped, {
            'capped': scale_val < 1.0 - 1e-6,
            'cap': cap,
            'pre_ratio': float(ratio.detach().item()),
            'post_ratio': float((ratio * scale).detach().item()),
            'scale': scale_val,
        }
