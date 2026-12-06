"""Person-bound FaceID spatial routing on the real target token grid (th, tw)."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from .contracts import FaceIDConfig, FaceIDRouting


def _soft_feather_2d(mask_bpn: torch.Tensor, token_hw: tuple[int, int], kernel: int) -> torch.Tensor:
    if kernel <= 1:
        return mask_bpn
    b, p, n = mask_bpn.shape
    th, tw = token_hw
    if th * tw != n:
        raise ValueError(f'Real token_hw {token_hw} disagrees with N={n}')
    grid = mask_bpn.reshape(b * p, 1, th, tw)
    pad = kernel // 2
    smooth = F.avg_pool2d(grid, kernel_size=kernel, stride=1, padding=pad)
    # Soften outer edge without inflating completely empty masks.
    has_any = (grid.flatten(1).sum(-1) > 0).to(grid.dtype)[:, None, None, None]
    return (0.5 * grid + 0.5 * smooth).mul(has_any).reshape(b, p, n).clamp(0.0, 1.0)


def _compute_ambiguity_attenuation(ownership: torch.Tensor, threshold: float) -> torch.Tensor:
    """Attenuate control when multiple persons compete for the same token; never force blending."""
    b, p, n = ownership.shape
    if p <= 1:
        return torch.ones_like(ownership)
    total = ownership.sum(dim=1, keepdim=True)  # [B, 1, N]
    dominance = ownership / total.clamp_min(1e-6)
    # Only tokens where more than one person has nonzero ownership are ambiguous.
    multi = (ownership > 1e-4).sum(dim=1, keepdim=True) > 1
    attenuated = ((dominance - 0.5) / max(threshold - 0.5, 1e-4)).clamp(0.0, 1.0)
    return torch.where(multi, attenuated, torch.ones_like(ownership))


def build_faceid_routing_from_native(
    local_condition,
    *,
    token_hw: tuple[int, int],
    valid_mask: torch.Tensor | None = None,
    config: FaceIDConfig | None = None,
) -> FaceIDRouting:
    """Build person-isolated soft face routing from NativeLocalConditionV4 without double-counting occlusion.

    - `visibility`: unoccluded face pixels (respecting region_masks, visibility flag, and depth z-ordering).
    - `ownership`: person_owner exclusivity (independent of depth occlusion).
    - `ambiguity_attenuation`: lowers weight where A/B ownership overlaps.
    """
    cfg = config or FaceIDConfig()
    local_condition.validate()
    th, tw = int(token_hw[0]), int(token_hw[1])
    h_px, w_px = local_condition.region_masks.shape[-2:]
    if (th * 16, tw * 16) != (h_px, w_px):
        raise ValueError(f'Native local pixel grid {(h_px, w_px)} disagrees with token_hw {(th, tw)}')

    device = local_condition.region_masks.device
    b = local_condition.person_valid.shape[0]
    p = min(cfg.max_persons, 2)

    # 1. Unoccluded face visibility in pixel space -> pool to real (th, tw)
    face_region = local_condition.region_masks[:, :p].float().clamp(0.0, 1.0)
    vis_raw = local_condition.visibility[:, :p].float().clamp(0.0, 1.0)
    vis_flag = vis_raw[:, :, None, None] if vis_raw.ndim == 2 else vis_raw
    roi_ok = (local_condition.person_valid[:, :p] & local_condition.face_roi_valid[:, :p]).float()[:, :, None, None]

    # Occlusion check using local_z vs scene_z (when both depth maps are valid)
    local_z_valid = local_condition.local_z_valid[:, :p]
    scene_z_valid = local_condition.scene_z_valid if local_condition.scene_z_valid.ndim == 4 else local_condition.scene_z_valid[:, None]
    scene_z = local_condition.scene_z if local_condition.scene_z.ndim == 4 else local_condition.scene_z[:, None]
    tol = local_condition.body_height[:, :p, None, None] * 1e-4
    behind = local_z_valid & scene_z_valid & (local_condition.local_z[:, :p] > scene_z + tol)
    unoccluded = (~behind).float()

    vis_px = face_region * vis_flag * unoccluded * roi_ok
    visibility = F.avg_pool2d(vis_px.flatten(0, 1)[:, None], 16).reshape(b, p, th * tw).clamp(0.0, 1.0)

    # 2. Person ownership in pixel space (independent of z-occlusion)
    own_px = local_condition.person_owner[:, :p].float().clamp(0.0, 1.0) * roi_ok
    # Restrict ownership evaluation to face region tokens while keeping ownership separate from occlusion.
    face_support_tok = (F.avg_pool2d((face_region * roi_ok).flatten(0, 1)[:, None], 16).reshape(b, p, th * tw) > 1e-4).float()
    own_tok = F.avg_pool2d(own_px.flatten(0, 1)[:, None], 16).reshape(b, p, th * tw).clamp(0.0, 1.0)
    # If person_owner was not populated on an active face pixel, treat face_region exclusivity as fallback ownership.
    has_owner = own_px.flatten(2).sum(-1, keepdim=True) > 0
    fallback_own = F.avg_pool2d((face_region * roi_ok).flatten(0, 1)[:, None], 16).reshape(b, p, th * tw).clamp(0.0, 1.0)
    ownership = torch.where(has_owner, own_tok * face_support_tok, fallback_own)

    # 3. Soft boundary feathering + A/B ambiguity attenuation
    vis_soft = _soft_feather_2d(visibility, (th, tw), cfg.mask_feather_kernel)
    own_soft = _soft_feather_2d(ownership, (th, tw), cfg.mask_feather_kernel)
    ambiguity = _compute_ambiguity_attenuation(own_soft, cfg.ambiguity_threshold)

    weights = (vis_soft * own_soft * ambiguity).clamp(0.0, 1.0)
    if valid_mask is not None:
        vm = valid_mask.to(device=device, dtype=torch.float32)
        if vm.ndim == 2:
            vm = vm[:, None, :]
        weights = weights * (vm > 0).float()

    canvas_ids = tuple(str(m['target_canvas_id']) for m in local_condition.metadata)
    person_ids = tuple(
        tuple(m['target_person_ids'][slot] if local_condition.person_valid[row, slot] else None for slot in range(p))
        for row, m in enumerate(local_condition.metadata)
    )
    return FaceIDRouting(
        person_weights=weights,
        visibility=vis_soft,
        ownership=own_soft,
        ambiguity_attenuation=ambiguity,
        token_hw=(th, tw),
        canvas_ids=canvas_ids,
        person_ids=person_ids,
    ).validate()


def build_faceid_routing_from_masks(
    *,
    visibility: torch.Tensor,
    ownership: torch.Tensor,
    token_hw: tuple[int, int],
    canvas_ids: tuple[str, ...],
    person_ids: tuple[tuple[str | None, ...], ...],
    valid_mask: torch.Tensor | None = None,
    config: FaceIDConfig | None = None,
) -> FaceIDRouting:
    """Direct builder for custom/unit-test token-grid masks using real (th, tw)."""
    cfg = config or FaceIDConfig()
    vis = visibility.float().clamp(0.0, 1.0)
    own = ownership.float().clamp(0.0, 1.0)
    vis_soft = _soft_feather_2d(vis, token_hw, cfg.mask_feather_kernel)
    own_soft = _soft_feather_2d(own, token_hw, cfg.mask_feather_kernel)
    ambiguity = _compute_ambiguity_attenuation(own_soft, cfg.ambiguity_threshold)
    weights = (vis_soft * own_soft * ambiguity).clamp(0.0, 1.0)
    if valid_mask is not None:
        vm = valid_mask.to(device=weights.device, dtype=torch.float32)
        if vm.ndim == 2:
            vm = vm[:, None, :]
        weights = weights * (vm > 0).float()
    return FaceIDRouting(
        person_weights=weights,
        visibility=vis_soft,
        ownership=own_soft,
        ambiguity_attenuation=ambiguity,
        token_hw=token_hw,
        canvas_ids=canvas_ids,
        person_ids=person_ids,
    ).validate()
