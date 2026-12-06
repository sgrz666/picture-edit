"""Person-bound FaceID spatial routing with Support-Constrained Inner Feather (V9.1.1).

Key invariants:
- Legal support is formed jointly BEFORE token-grid pooling:
    Support = FaceRegion ∩ VisibleRegion ∩ ResolvedPersonOwnership ∩ ValidCanvas
- Inner feathering operates strictly INSIDE Support: ZERO outward leak into background,
  occluded pixels, or another person's territory.
- Single-token / tiny face ROIs are explicitly protected from erosion collapse.
- Dual-person ownership conflicts pick the high-confidence owner exclusively (dominance >= threshold)
  and shut off injection completely when ambiguous (no identity blending).
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from .contracts import FaceIDConfig, FaceIDRouting


def _resolve_person_ownership_conflict(
    ownership: torch.Tensor,
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve multi-person ownership conflict along dim=1 (person axis) without identity blending.

    Args:
        ownership: [B, P, ...] nonnegative float in [0, 1]
        threshold: dominance threshold in (0.5, 1.0]

    Returns:
        (resolved_ownership, ambiguity_gate) both [B, P, ...] in [0, 1]:
        - Exclusive pixels (only 1 person > 0): keep original ownership, gate = 1.0.
        - Conflict pixels (>=2 persons > 0):
          * If one person has dominance >= threshold, that high-confidence winner gets gate=1.0
            and losers get gate=0.0 (exclusive ownership, zero blending!).
          * If no person reaches threshold (unresolved ambiguity), ALL persons get gate=0.0.
    """
    p = ownership.shape[1]
    if p <= 1:
        return ownership.clamp(0.0, 1.0), torch.ones_like(ownership)

    total = ownership.sum(dim=1, keepdim=True)
    dominance = ownership / total.clamp_min(1e-6)
    multi = (ownership > 1e-4).sum(dim=1, keepdim=True) > 1
    winner = dominance >= float(threshold)
    ambiguity_gate = torch.where(multi, winner.float(), torch.ones_like(ownership))
    resolved = (ownership * ambiguity_gate).clamp(0.0, 1.0)
    return resolved, ambiguity_gate


def _support_constrained_inner_feather(
    weights_bpn: torch.Tensor,
    token_hw: tuple[int, int],
    kernel: int,
    *,
    min_inner_scale: float = 0.5,
) -> torch.Tensor:
    """Apply smooth inner boundary feathering strictly INSIDE binary Support.

    Guarantees:
    - Tokens with input weight == 0 remain STRICTLY 0 (zero outward expansion).
    - Single-token small face ROIs (support_count == 1) keep 100% weight (zero erosion collapse).
    - Multi-token ROIs smoothly attenuate boundary tokens inside Support in [min_inner_scale, 1.0]
      while keeping interior tokens at 1.0.
    """
    b, p, n = weights_bpn.shape
    th, tw = token_hw
    if th * tw != n:
        raise ValueError(f'Real token_hw {token_hw} disagrees with N={n}')
    if kernel <= 1:
        return weights_bpn.clamp(0.0, 1.0)

    grid = weights_bpn.reshape(b * p, 1, th, tw).clamp(0.0, 1.0)
    support = (grid > 0.0).float()
    support_count = support.sum(dim=(-2, -1), keepdim=True)  # [B*P, 1, 1, 1]

    pad = kernel // 2
    # Local fraction of support neighbors inside the kernel: 1.0 deep inside, <1.0 on boundary.
    interior_density = F.avg_pool2d(support, kernel_size=kernel, stride=1, padding=pad)
    # Bounded inner scale in [min_inner_scale, 1.0] strictly masked by binary support!
    inner_scale = (float(min_inner_scale) + (1.0 - float(min_inner_scale)) * interior_density) * support
    # Protect single-token small ROIs from any erosion.
    is_single_token = support_count <= 1.5
    effective_scale = torch.where(is_single_token, support, inner_scale)
    return (grid * effective_scale).reshape(b, p, n).clamp(0.0, 1.0)


def build_faceid_routing_from_native(
    local_condition,
    *,
    token_hw: tuple[int, int],
    valid_mask: torch.Tensor | None = None,
    config: FaceIDConfig | None = None,
) -> FaceIDRouting:
    """Build support-constrained, conflict-resolved FaceID routing from NativeLocalConditionV4.

    Computes Support = FaceRegion ∩ VisibleRegion ∩ ResolvedPersonOwnership ∩ ValidCanvas in pixel
    space BEFORE pooling once to the real (th, tw) token grid, preventing double-squaring of small
    face coverage and guaranteeing zero outward leak into occluded/background/other-person tokens.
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

    # 1. Pixel-space FaceRegion & VisibleRegion (unoccluded + roi valid)
    face_region = local_condition.region_masks[:, :p].float().clamp(0.0, 1.0)
    vis_raw = local_condition.visibility[:, :p].float().clamp(0.0, 1.0)
    vis_flag = vis_raw[:, :, None, None] if vis_raw.ndim == 2 else vis_raw
    roi_ok = (local_condition.person_valid[:, :p] & local_condition.face_roi_valid[:, :p]).float()[:, :, None, None]

    local_z_valid = local_condition.local_z_valid[:, :p]
    scene_z_valid = local_condition.scene_z_valid if local_condition.scene_z_valid.ndim == 4 else local_condition.scene_z_valid[:, None]
    scene_z = local_condition.scene_z if local_condition.scene_z.ndim == 4 else local_condition.scene_z[:, None]
    tol = local_condition.body_height[:, :p, None, None] * 1e-4
    behind = local_z_valid & scene_z_valid & (local_condition.local_z[:, :p] > scene_z + tol)
    unoccluded = (~behind).float()

    vis_px = (face_region * vis_flag * unoccluded * roi_ok).clamp(0.0, 1.0)

    # 2. Pixel-space PersonOwnership + strict conflict resolution (no A/B identity blending)
    own_raw = local_condition.person_owner[:, :p].float().clamp(0.0, 1.0) * roi_ok
    has_owner = (own_raw.flatten(2).sum(-1) > 0)[:, :, None, None]
    own_base_px = torch.where(has_owner, own_raw * (face_region > 0).float(), face_region * roi_ok)
    resolved_own_px, ambig_px = _resolve_person_ownership_conflict(own_base_px, cfg.ambiguity_threshold)

    # 3. ValidCanvas constraint in pixel space
    if valid_mask is not None:
        vm = valid_mask.to(device=device, dtype=torch.float32)
        if vm.ndim == 2:
            vm = vm.reshape(b, 1, th, tw)
        elif vm.ndim == 3:
            vm = vm[:, :1].reshape(b, 1, th, tw)
        valid_canvas_px = F.interpolate((vm > 0).float(), size=(h_px, w_px), mode='nearest')
    else:
        valid_canvas_px = torch.ones((b, 1, h_px, w_px), device=device, dtype=torch.float32)

    # 4. Joint Support in pixel space: avoid multiplying two soft token-grid area fractions!
    #    Use min(vis_px, resolved_own_px) inside FaceRegion ∩ ValidCanvas so a crisp binary
    #    ownership pixel never squares visibility coverage of small faces.
    legal_mask_px = ((face_region > 0) & (vis_px > 0) & (resolved_own_px > 0) & (valid_canvas_px > 0)).float()
    joint_px = (torch.minimum(vis_px, resolved_own_px) * legal_mask_px).clamp(0.0, 1.0)

    # Single pooling pass to real (th, tw) token grid
    pooled_joint = F.avg_pool2d(joint_px.flatten(0, 1)[:, None], 16).reshape(b, p, th * tw).clamp(0.0, 1.0)
    visibility = F.avg_pool2d(vis_px.flatten(0, 1)[:, None], 16).reshape(b, p, th * tw).clamp(0.0, 1.0)
    ownership = F.avg_pool2d(resolved_own_px.flatten(0, 1)[:, None], 16).reshape(b, p, th * tw).clamp(0.0, 1.0)
    ambiguity = F.avg_pool2d(ambig_px.flatten(0, 1)[:, None], 16).reshape(b, p, th * tw).clamp(0.0, 1.0)

    # Token-level conflict guard (handles sub-token mixed boundaries cleanly without blending)
    pooled_joint, tok_ambig = _resolve_person_ownership_conflict(pooled_joint, cfg.ambiguity_threshold)
    ambiguity = (ambiguity * tok_ambig).clamp(0.0, 1.0)

    # 5. Support-constrained inner feather (strictly zero outside Support, protects 1-token small faces)
    weights = _support_constrained_inner_feather(pooled_joint, (th, tw), cfg.mask_feather_kernel)
    if valid_mask is not None:
        vm_tok = valid_mask.to(device=device, dtype=torch.float32)
        if vm_tok.ndim == 2:
            vm_tok = vm_tok[:, None, :]
        weights = weights * (vm_tok > 0).float()

    canvas_ids = tuple(str(m['target_canvas_id']) for m in local_condition.metadata)
    person_ids = tuple(
        tuple(m['target_person_ids'][slot] if local_condition.person_valid[row, slot] else None for slot in range(p))
        for row, m in enumerate(local_condition.metadata)
    )
    return FaceIDRouting(
        person_weights=weights,
        visibility=visibility,
        ownership=ownership,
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
    """Direct builder for token-grid masks using Support-Constrained Inner Feather & conflict resolution."""
    cfg = config or FaceIDConfig()
    vis = visibility.float().clamp(0.0, 1.0)
    own = ownership.float().clamp(0.0, 1.0)

    resolved_own, ambiguity = _resolve_person_ownership_conflict(own, cfg.ambiguity_threshold)
    support_mask = ((vis > 0.0) & (resolved_own > 0.0)).float()
    joint = (vis * resolved_own * support_mask).clamp(0.0, 1.0)

    if valid_mask is not None:
        vm = valid_mask.to(device=joint.device, dtype=torch.float32)
        if vm.ndim == 2:
            vm = vm[:, None, :]
        joint = joint * (vm > 0).float()

    weights = _support_constrained_inner_feather(joint, token_hw, cfg.mask_feather_kernel)
    return FaceIDRouting(
        person_weights=weights,
        visibility=vis,
        ownership=resolved_own,
        ambiguity_attenuation=ambiguity,
        token_hw=token_hw,
        canvas_ids=canvas_ids,
        person_ids=person_ids,
    ).validate()
