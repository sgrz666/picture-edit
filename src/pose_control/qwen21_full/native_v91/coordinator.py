"""V9.1 DenoiseControlCoordinator extending V9 with Identity-Only face_id scheduling & capping."""
from __future__ import annotations

import torch
from torch import nn

from ..native_v9.coordinator import DenoiseControlCoordinator, SpatialMasksV9
from .contracts import COORDINATED_BRANCHES_V91, ControlConfigV91


class DenoiseControlCoordinatorV91(DenoiseControlCoordinator):
    """Unified real-sigma coordinator for V9.1 (Body, PoseLink, Interaction, Contact Hand V3, FaceID)."""

    _GROUP_FOR_BRANCH = {
        'body': 'pose_gain',
        'poselink': 'pose_gain',
        'interaction': 'interaction_gain',
        'contact_hand': 'hand_gain',
        'face_id': 'face_id_gain',
    }

    def __init__(self, config: ControlConfigV91 | None = None):
        nn.Module.__init__(self)
        self.set_config(config or ControlConfigV91.v91_default())

    def set_config(self, config: ControlConfigV91) -> None:
        if not isinstance(config, ControlConfigV91):
            raise TypeError('ControlConfigV91 required')
        self.v91_config = config
        self.v91_schedules = config.resolved_schedules()
        # Keep underlying V9 coordinator fields synchronized for shared BlockMixin paths.
        self.config = config.to_v9_block_config()
        self.schedules = self.config.resolved_schedules()
        self._identity = self._is_block_identity()

    def _is_block_identity(self) -> bool:
        c = self.v91_config
        if any(getattr(c, g) != 1.0 for g in ('pose_gain', 'hand_gain', 'interaction_gain')):
            return False
        if c.spatial.enabled or c.residual_cap.enabled:
            return False
        for b in ('body', 'interaction', 'poselink', 'contact_hand'):
            s = self.v91_schedules[b]
            if s.curve != 'constant' or s.start != 0.0 or s.end != 1.0 or s.first != 1.0:
                return False
        return True

    def group_gain(self, branch: str) -> float:
        if branch in self._GROUP_FOR_BRANCH:
            return float(getattr(self.v91_config, self._GROUP_FOR_BRANCH[branch]))
        if branch in ('face_geometry', 'face_identity', 'face_texture', 'detail'):
            return 0.0
        raise ValueError(f'Unknown V9.1 coordinated branch: {branch!r}')

    def potentially_active(self, branch: str) -> bool:
        if branch in ('face_geometry', 'face_identity', 'face_texture', 'detail'):
            return False
        return self.group_gain(branch) > 0.0 and self.v91_schedules[branch].potentially_active()

    def branch_multiplier(self, branch: str, sigma: torch.Tensor) -> torch.Tensor:
        if branch in ('face_geometry', 'face_identity', 'face_texture', 'detail'):
            return torch.zeros_like(sigma, dtype=torch.float32)
        if branch not in COORDINATED_BRANCHES_V91:
            raise ValueError(f'Unknown V9.1 coordinated branch: {branch!r}')
        if not torch.is_tensor(sigma) or sigma.ndim != 1 or not torch.isfinite(sigma).all() or ((sigma < 0) | (sigma > 1)).any():
            raise ValueError('Real normalized sigma [B] in [0, 1] required')
        g = self.group_gain(branch)
        if g == 0.0:
            return torch.zeros_like(sigma, dtype=torch.float32)
        return self.v91_schedules[branch].value(sigma) * g

    def pose_spatial_attenuation(
        self,
        sigma: torch.Tensor,
        masks: SpatialMasksV9 | None,
        *,
        target: str = 'body',
        faceid_active: bool = True,
    ) -> torch.Tensor | None:
        """If FaceID external multiplier is zero, never trigger beta_face spatial handover."""
        if not self.v91_config.spatial.enabled or masks is None:
            return None
        face_mult = self.branch_multiplier('face_id', sigma)
        if not faceid_active or not bool((face_mult > 0).any()):
            prev_cfg = self.config
            self.config = self.v91_config.to_v9_block_config(force_beta_face_off=True)
            try:
                return super().pose_spatial_attenuation(sigma, masks, target=target)
            finally:
                self.config = prev_cfg
        return super().pose_spatial_attenuation(sigma, masks, target=target)

    def faceid_cap_spec(self) -> tuple[str, float | None, float]:
        """Return (cap_mode, cap_value_or_None, cap_eps) for FaceID Attention-space capping."""
        return (
            self.v91_config.face_id_cap_mode,
            self.v91_config.face_id_residual_cap,
            float(self.v91_config.face_id_residual_cap_eps),
        )

    def apply_faceid_attention_cap(
        self,
        delta_id: torch.Tensor,          # [B, N, 4096]
        pre_attn_hidden: torch.Tensor | None,
        routing,
    ) -> tuple[torch.Tensor, dict]:
        """Joint-ROI Attention-space residual cap for FaceID (retained as comparison mode; default OFF)."""
        cap = self.v91_config.face_id_residual_cap
        space = 'absolute_rms' if pre_attn_hidden is None else 'qwen_pre_attention_hidden'
        if cap is None or delta_id.numel() == 0:
            return delta_id, {
                'mode': 'joint_roi_rms',
                'reference_space': space,
                'capped': False,
                'cap': None,
                'scale': 1.0,
            }
        eps = float(self.v91_config.face_id_residual_cap_eps)
        active = routing.person_weights.sum(dim=1) > 0.05  # [B, N]
        if not bool(active.any()):
            return delta_id, {
                'mode': 'joint_roi_rms',
                'reference_space': space,
                'capped': False,
                'cap': cap,
                'pre_ratio': 0.0,
                'scale': 1.0,
            }
        d = delta_id.float()[active]
        d_rms = d.square().mean().sqrt()
        ratio = d_rms if pre_attn_hidden is None else d_rms / (pre_attn_hidden.float()[active].square().mean().sqrt() + eps)
        scale = (cap / ratio.clamp_min(eps)).clamp_max(1.0)
        scale_val = float(scale.detach().item())
        capped = (delta_id.float() * scale).to(delta_id.dtype) if scale_val < 1.0 - 1e-6 else delta_id
        return capped, {
            'mode': 'joint_roi_rms',
            'reference_space': space,
            'capped': scale_val < 1.0 - 1e-6,
            'cap': cap,
            'pre_ratio': float(ratio.detach().item()),
            'post_ratio': float((ratio * scale).detach().item()),
            'scale': scale_val,
        }
