"""Interaction-aware Local Refiner: two-layer masks, high-res SDPose crop & stitch.

Supports both:
- Full-canvas masked LanPaint refinement (Arms A & B)
- Crop & Stitch high-resolution local LanPaint refinement (Arms C & D) with
  on-the-fly high-resolution SDPose-134 skeleton re-rendering and strict
  zero-drift pixel preservation outside the feathered edit mask.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Sequence

import numpy as np
from PIL import Image, ImageChops, ImageDraw
import torch
from torch.nn import functional as F

from src.evaluation.sdpose import valid_joints
from src.pose_edit.geometry import render_poseguide

from .lanpaint import LanPaintConfig, encode_local_refiner_condition, sample_lanpaint


_HAND_SLOTS = {
    "left_hand": (slice(92, 113), 7, 6),   # (hand21, body_wrist, body_elbow)
    "right_hand": (slice(113, 134), 4, 3),
}

_BODY_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7),
    (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
    (2, 5), (8, 11), (0, 14), (14, 15), (0, 16), (16, 17),
]

_LIMB_PALETTE = [
    (255, 50, 50), (255, 105, 30), (255, 165, 0), (255, 215, 0),
    (70, 220, 90), (0, 200, 180), (30, 144, 255), (65, 105, 225),
    (138, 43, 226), (220, 20, 160), (255, 70, 130), (255, 120, 90),
]


@dataclass(frozen=True)
class InteractionRegionSpec:
    """Explicit control unit for single-hand or joint dual-person interaction refinement."""

    interaction_id: str
    interaction_type: str
    participants: tuple[str, ...]
    edit_bbox_xyxy: tuple[int, int, int, int]
    context_bbox_xyxy: tuple[int, int, int, int]
    joint_refinement: bool

    def to_dict(self) -> dict:
        d = asdict(self)
        d["participants"] = list(self.participants)
        d["edit_bbox_xyxy"] = list(self.edit_bbox_xyxy)
        d["context_bbox_xyxy"] = list(self.context_bbox_xyxy)
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "InteractionRegionSpec":
        return cls(
            interaction_id=str(data["interaction_id"]),
            interaction_type=str(data["interaction_type"]),
            participants=tuple(str(p) for p in data["participants"]),
            edit_bbox_xyxy=tuple(int(v) for v in data["edit_bbox_xyxy"]),
            context_bbox_xyxy=tuple(int(v) for v in data["context_bbox_xyxy"]),
            joint_refinement=bool(data["joint_refinement"]),
        )


@dataclass(frozen=True)
class CropBundle:
    """Synchronized cropped & upscaled local canvas, edit mask, and coordinate metadata."""

    local_y0: Image.Image
    local_edit_mask: torch.Tensor
    context_bbox_xyxy: tuple[int, int, int, int]
    edit_bbox_xyxy: tuple[int, int, int, int]
    target_hw: tuple[int, int]
    scale_x: float
    scale_y: float
    orig_edit_token_area: float
    upscaled_edit_token_area: float


def clamp_box_xyxy(box: Sequence[float], canvas_hw: tuple[int, int]) -> tuple[int, int, int, int]:
    h, w = canvas_hw
    x0 = max(0, min(w - 1, int(math.floor(box[0]))))
    y0 = max(0, min(h - 1, int(math.floor(box[1]))))
    x1 = max(x0 + 1, min(w, int(math.ceil(box[2]))))
    y1 = max(y0 + 1, min(h, int(math.ceil(box[3]))))
    return (x0, y0, x1, y1)


def expand_box_xyxy(
    box: Sequence[float],
    canvas_hw: tuple[int, int],
    *,
    scale: float = 1.0,
    pad_px: float = 0.0,
    min_side: int = 32,
) -> tuple[int, int, int, int]:
    """Expand an xyxy box around its center with scale + pixel padding, clamped to canvas."""
    x0, y0, x1, y1 = map(float, box)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    bw = max(float(min_side), (x1 - x0) * scale + 2.0 * pad_px)
    bh = max(float(min_side), (y1 - y0) * scale + 2.0 * pad_px)
    return clamp_box_xyxy((cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh), canvas_hw)


def compute_context_crop(
    edit_bbox_xyxy: Sequence[int],
    canvas_hw: tuple[int, int],
    *,
    context_scale: float = 2.5,
    min_context_px: int = 192,
    safety_margin_px: int = 24,
) -> tuple[int, int, int, int]:
    """Compute a nearly-square context crop box comfortably enclosing ``edit_bbox_xyxy``.

    The crop includes surrounding forearms, cuffs, and torso for LanPaint BiG guidance
    while staying strictly within the image canvas.
    """
    h, w = canvas_hw
    ex0, ey0, ex1, ey1 = clamp_box_xyxy(edit_bbox_xyxy, canvas_hw)
    ew, eh = ex1 - ex0, ey1 - ey0
    side = max(float(min_context_px), max(ew, eh) * context_scale, max(ew, eh) + 2.0 * safety_margin_px)
    crop_w = min(w, int(math.ceil(side)))
    crop_h = min(h, int(math.ceil(side)))
    # Ensure edit box + margin always fits when canvas permits.
    crop_w = min(w, max(crop_w, ew + 2 * safety_margin_px))
    crop_h = min(h, max(crop_h, eh + 2 * safety_margin_px))

    cx = 0.5 * (ex0 + ex1)
    cy = 0.5 * (ey0 + ey1)
    x0 = int(round(cx - 0.5 * crop_w))
    y0 = int(round(cy - 0.5 * crop_h))
    x0 = max(0, min(w - crop_w, x0))
    y0 = max(0, min(h - crop_h, y0))
    x1 = x0 + crop_w
    y1 = y0 + crop_h

    # Guarantee full containment of edit_bbox.
    if x0 > ex0:
        shift = x0 - ex0
        x0 -= shift
        x1 -= shift
    if x1 < ex1:
        shift = ex1 - x1
        x0 = max(0, x0 + shift)
        x1 = min(w, x1 + shift)
    if y0 > ey0:
        shift = y0 - ey0
        y0 -= shift
        y1 -= shift
    if y1 < ey1:
        shift = ey1 - y1
        y0 = max(0, y0 + shift)
        y1 = min(h, y1 + shift)
    return clamp_box_xyxy((x0, y0, x1, y1), canvas_hw)


def make_box_mask(canvas_hw: tuple[int, int], bbox_xyxy: Sequence[int]) -> torch.Tensor:
    """Create a binary float32 edit mask [H, W] with 1 inside bbox_xyxy and 0 outside."""
    h, w = canvas_hw
    x0, y0, x1, y1 = clamp_box_xyxy(bbox_xyxy, canvas_hw)
    mask = torch.zeros((h, w), dtype=torch.float32)
    mask[y0:y1, x0:x1] = 1.0
    return mask


def _sort_people_lr(people: list[dict]) -> list[dict]:
    def key(person: dict):
        box = person.get("box_xyxy")
        if box is not None and len(box) == 4:
            return (0.5 * (float(box[0]) + float(box[2])), float(box[0]), float(box[1]))
        pts = np.asarray(person["points"], dtype=float)
        return (float(np.nanmean(pts[:, 0])), 0.0, 0.0)

    return sorted(people, key=key)


def _extract_hand_box(person: dict, side: str, canvas_hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray | None] | None:
    """Return (hand_xyxy, wrist_xy) from SDPose 134-slot keypoints if visible."""
    h, w = canvas_hw
    pts = np.asarray(person["points"], dtype=float)
    scores = np.asarray(person["scores"], dtype=float)
    vis = valid_joints(pts, scores, w, h)
    hand_slice, body_wrist_idx, _ = _HAND_SLOTS[side]
    hand_pts = pts[hand_slice][vis[hand_slice]]
    wrist = pts[body_wrist_idx] if vis[body_wrist_idx] else (pts[hand_slice.start] if vis[hand_slice.start] else None)
    if len(hand_pts) < 3:
        if wrist is None:
            return None
        # Fallback minimal box around detected body wrist
        return np.array([wrist[0] - 24, wrist[1] - 24, wrist[0] + 24, wrist[1] + 24], dtype=float), wrist
    low = hand_pts.min(axis=0)
    high = hand_pts.max(axis=0)
    return np.concatenate((low, np.maximum(high, low + 1.0))), wrist


def build_regions_from_sdpose(
    target_people: list[dict],
    canvas_hw: tuple[int, int],
    *,
    primary_hand: str | None = None,
    edit_expand: float = 1.45,
    edit_pad_px: float = 14.0,
    context_scale: float = 2.5,
    min_context_px: int = 192,
    proximity_ratio: float = 0.08,
) -> tuple[InteractionRegionSpec, InteractionRegionSpec]:
    """Derive paired (single_hand, joint_interaction) specs from target SDPose 134-pt geometry.

    Args:
        target_people: Target SDPose people list (sorted left-to-right internally as p1, p2).
        canvas_hw: ``(H, W)`` of the target canvas.
        primary_hand: Optional ``"p1:left_hand"`` / ``"p2:right_hand"`` selector. If omitted,
            picks the closest interacting hand pair's primary hand.
    Returns:
        ``(single_hand_spec, joint_interaction_spec)``
    """
    people = _sort_people_lr(target_people)
    if len(people) < 2:
        raise ValueError(f"Dual-person interaction refinement requires 2 people, got {len(people)}")
    people = people[:2]
    diag = math.hypot(*canvas_hw)

    hands: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
    for idx, person in enumerate(people, start=1):
        for side in ("left_hand", "right_hand"):
            found = _extract_hand_box(person, side, canvas_hw)
            if found is not None:
                hands[f"p{idx}:{side}"] = found

    if not hands:
        raise ValueError("No visible hands found in target SDPose keypoints")

    # Rank cross-person hand pairs by wrist/box-center distance.
    p1_keys = [k for k in hands if k.startswith("p1:")]
    p2_keys = [k for k in hands if k.startswith("p2:")]
    cross_pairs: list[tuple[float, str, str]] = []
    for k1 in p1_keys:
        b1, w1 = hands[k1]
        c1 = w1 if w1 is not None else 0.5 * (b1[:2] + b1[2:])
        for k2 in p2_keys:
            b2, w2 = hands[k2]
            c2 = w2 if w2 is not None else 0.5 * (b2[:2] + b2[2:])
            dist = float(np.linalg.norm(c1 - c2))
            cross_pairs.append((dist, k1, k2))
    cross_pairs.sort(key=lambda item: item[0])

    # Choose joint interaction participants first when close cross-person contact exists,
    # so single_hand is guaranteed to be a strict participant of the same interaction (fair A/C vs B/D ablation).
    limit = proximity_ratio * diag
    close_pairs = [pair for pair in cross_pairs if pair[0] <= limit]
    if close_pairs:
        involving = [pair for pair in close_pairs if primary_hand is not None and primary_hand in (pair[1], pair[2])]
        chosen_pairs = involving if involving else [close_pairs[0]]
    elif cross_pairs:
        involving = [pair for pair in cross_pairs if primary_hand is not None and primary_hand in (pair[1], pair[2])]
        chosen_pairs = [involving[0]] if involving else [cross_pairs[0]]
    else:
        chosen_pairs = []

    chosen_participants = [k for _, k1, k2 in chosen_pairs for k in (k1, k2)]
    if primary_hand is not None and primary_hand in hands and (not chosen_participants or primary_hand in chosen_participants):
        single_key = primary_hand
    elif chosen_participants:
        single_key = chosen_participants[0]
    else:
        single_key = sorted(hands)[0]

    single_raw = hands[single_key][0]
    single_edit = expand_box_xyxy(single_raw, canvas_hw, scale=edit_expand, pad_px=edit_pad_px, min_side=48)
    single_ctx = compute_context_crop(
        single_edit, canvas_hw, context_scale=context_scale, min_context_px=min_context_px
    )
    single_spec = InteractionRegionSpec(
        interaction_id=f"single_{single_key.replace(':', '_')}",
        interaction_type="single_hand",
        participants=(single_key,),
        edit_bbox_xyxy=single_edit,
        context_bbox_xyxy=single_ctx,
        joint_refinement=False,
    )

    joint_keys: list[str] = []
    joint_boxes: list[np.ndarray] = []
    for _, k1, k2 in chosen_pairs:
        for k in (k1, k2):
            if k not in joint_keys:
                joint_keys.append(k)
                joint_boxes.append(hands[k][0])
                # Include proximal forearm direction (wrist -> 30% toward elbow) for natural wrist continuity.
                pid, side = k.split(":")
                person = people[int(pid[1:]) - 1]
                pts = np.asarray(person["points"], dtype=float)
                scores = np.asarray(person["scores"], dtype=float)
                vis = valid_joints(pts, scores, canvas_hw[1], canvas_hw[0])
                _, wrist_idx, elbow_idx = _HAND_SLOTS[side]
                if vis[wrist_idx] and vis[elbow_idx]:
                    forearm_pt = 0.72 * pts[wrist_idx] + 0.28 * pts[elbow_idx]
                    joint_boxes.append(np.concatenate((forearm_pt, forearm_pt + 1.0)))

    if not joint_boxes:
        # Fallback if only one person's hands are detected: include other person's nearest shoulder/torso.
        joint_keys = [single_key]
        joint_boxes = [single_raw]
        other_idx = 1 if single_key.startswith("p1:") else 0
        other_pts = np.asarray(people[other_idx]["points"], dtype=float)
        other_scores = np.asarray(people[other_idx]["scores"], dtype=float)
        other_vis = valid_joints(other_pts, other_scores, canvas_hw[1], canvas_hw[0])
        c_single = 0.5 * (single_raw[:2] + single_raw[2:])
        shoulder_candidates = [idx for idx in (2, 5, 1) if other_vis[idx]]
        if shoulder_candidates:
            nearest = min(shoulder_candidates, key=lambda idx: float(np.linalg.norm(other_pts[idx] - c_single)))
            pt = other_pts[nearest]
            joint_boxes.append(np.array([pt[0] - 24, pt[1] - 24, pt[0] + 24, pt[1] + 24], dtype=float))
            joint_keys.append(f"p{other_idx + 1}:shoulder")

    stacked = np.stack(joint_boxes, axis=0)
    union_raw = np.concatenate((stacked[:, :2].min(axis=0), stacked[:, 2:].max(axis=0)))
    joint_edit = expand_box_xyxy(union_raw, canvas_hw, scale=1.25, pad_px=edit_pad_px, min_side=64)
    joint_ctx = compute_context_crop(
        joint_edit, canvas_hw, context_scale=context_scale, min_context_px=max(min_context_px, 224)
    )
    interaction_type = "hand_contact" if close_pairs else ("hand_shoulder" if any("shoulder" in k for k in joint_keys) else "dual_hand_joint")
    joint_spec = InteractionRegionSpec(
        interaction_id=f"joint_{'__'.join(k.replace(':', '_') for k in joint_keys)}",
        interaction_type=interaction_type,
        participants=tuple(joint_keys),
        edit_bbox_xyxy=joint_edit,
        context_bbox_xyxy=joint_ctx,
        joint_refinement=True,
    )
    return single_spec, joint_spec


def crop_and_upscale(
    y0_image: Image.Image,
    context_bbox_xyxy: Sequence[int],
    edit_mask_full: torch.Tensor,
    *,
    target_hw: tuple[int, int] = (768, 768),
) -> CropBundle:
    """Crop ``y0_image`` and ``edit_mask_full`` to ``context_bbox_xyxy`` and upscale to ``target_hw``."""
    h_full, w_full = y0_image.height, y0_image.width
    th_px, tw_px = target_hw
    if th_px % 32 != 0 or tw_px % 32 != 0:
        raise ValueError(f"target_hw must be 32px-aligned, got {target_hw}")
    if tuple(edit_mask_full.shape) != (h_full, w_full):
        raise ValueError("edit_mask_full shape must match y0_image (H, W)")

    cx0, cy0, cx1, cy1 = clamp_box_xyxy(context_bbox_xyxy, (h_full, w_full))
    crop_w, crop_h = cx1 - cx0, cy1 - cy0
    local_y0 = y0_image.convert("RGB").crop((cx0, cy0, cx1, cy1)).resize((tw_px, th_px), Image.Resampling.LANCZOS)

    mask_crop = edit_mask_full[cy0:cy1, cx0:cx1].float()[None, None]
    local_mask = F.interpolate(mask_crop, size=(th_px, tw_px), mode="nearest")[0, 0]
    local_mask = (local_mask > 0.5).float()

    ys, xs = torch.where(edit_mask_full > 0.5)
    if len(xs) > 0:
        edit_bbox = (int(xs.min().item()), int(ys.min().item()), int(xs.max().item()) + 1, int(ys.max().item()) + 1)
    else:
        edit_bbox = (cx0, cy0, cx1, cy1)

    orig_tokens = float(edit_mask_full.float().sum().item()) / 256.0
    up_tokens = float(local_mask.float().sum().item()) / 256.0

    return CropBundle(
        local_y0=local_y0,
        local_edit_mask=local_mask,
        context_bbox_xyxy=(cx0, cy0, cx1, cy1),
        edit_bbox_xyxy=edit_bbox,
        target_hw=target_hw,
        scale_x=tw_px / float(crop_w),
        scale_y=th_px / float(crop_h),
        orig_edit_token_area=orig_tokens,
        upscaled_edit_token_area=up_tokens,
    )


def _clip_segment_to_rect(
    p0: tuple[float, float], p1: tuple[float, float], width: int, height: int
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Liang-Barsky line clipping into [0, width-1] x [0, height-1]."""
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, x0),
        (dx, (width - 1) - x0),
        (-dy, y0),
        (dy, (height - 1) - y0),
    ):
        if abs(p) < 1e-12:
            if q < 0:
                return None
        else:
            r = q / p
            if p < 0:
                if r > t1:
                    return None
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return None
                if r < t1:
                    t1 = r
    return (x0 + t0 * dx, y0 + t0 * dy), (x0 + t1 * dx, y0 + t1 * dy)


def render_local_pose_crop(
    target_people: list[dict],
    canvas_hw: tuple[int, int],
    context_bbox_xyxy: Sequence[int],
    target_hw: tuple[int, int],
) -> Image.Image:
    """Re-render target SDPose-134 skeletons natively at upscaled local crop resolution.

    Preserves exact ``render_poseguide`` palette/topology and clips boundary-crossing
    body/forearm segments so limbs entering the crop never vanish.
    """
    h_full, w_full = canvas_hw
    th_px, tw_px = target_hw
    cx0, cy0, cx1, cy1 = clamp_box_xyxy(context_bbox_xyxy, canvas_hw)
    sx = tw_px / float(cx1 - cx0)
    sy = th_px / float(cy1 - cy0)

    guide = Image.new("RGB", (tw_px, th_px), (0, 0, 0))
    for person in target_people:
        pts_full = np.asarray(person["points"], dtype=float)
        scores = np.asarray(person["scores"], dtype=float)
        vis_full = valid_joints(pts_full, scores, w_full, h_full)

        pts_local = np.full_like(pts_full, np.nan)
        pts_local[vis_full, 0] = (pts_full[vis_full, 0] - cx0) * sx
        pts_local[vis_full, 1] = (pts_full[vis_full, 1] - cy0) * sy

        # Render all in-crop body + hand joints cleanly via repo's canonical renderer.
        person_img = render_poseguide(pts_local, (tw_px, th_px))

        # Restore clipped body/forearm segments where one endpoint lies outside the crop.
        draw = ImageDraw.Draw(person_img)
        in_crop = (
            vis_full
            & (pts_local[:, 0] >= 0) & (pts_local[:, 0] < tw_px)
            & (pts_local[:, 1] >= 0) & (pts_local[:, 1] < th_px)
        )
        for edge_idx, (a, b) in enumerate(_BODY_EDGES):
            if vis_full[a] and vis_full[b] and not (in_crop[a] and in_crop[b]):
                clipped = _clip_segment_to_rect(
                    (float(pts_local[a, 0]), float(pts_local[a, 1])),
                    (float(pts_local[b, 0]), float(pts_local[b, 1])),
                    tw_px,
                    th_px,
                )
                if clipped is not None:
                    draw.line(clipped, fill=_LIMB_PALETTE[edge_idx % len(_LIMB_PALETTE)], width=3)

        guide = ImageChops.lighter(guide, person_img)
    return guide


def _gaussian_kernel_2d(kernel_size: int) -> torch.Tensor:
    if kernel_size <= 1:
        return torch.ones((1, 1), dtype=torch.float32)
    sigma = (kernel_size - 1) / 4.0
    coords = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size // 2)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    kernel = torch.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()


def feather_mask(
    edit_mask_full: torch.Tensor,
    *,
    blend_overlap: int = 13,
    context_bbox_xyxy: Sequence[int] | None = None,
) -> torch.Tensor:
    """LanPaint_ImageDecode-style dilated + Gaussian-feathered blend mask in [0, 1].

    When ``context_bbox_xyxy`` is given, tapers mask smoothly to 0 before the crop
    boundary (except edges flush with the full image border) to prevent rectangular seams.
    """
    m = edit_mask_full.detach().float().clamp(0.0, 1.0)
    h, w = m.shape
    k = int(blend_overlap)
    if k > 1:
        if k % 2 == 0:
            k += 1
        pad = k // 2
        t = m[None, None]
        t = F.max_pool2d(t, kernel_size=k, stride=1, padding=pad)
        kernel = _gaussian_kernel_2d(k).to(t.device)[None, None]
        t = F.conv2d(t, kernel, padding=pad)
        m = t[0, 0].clamp(0.0, 1.0)

    if context_bbox_xyxy is not None:
        cx0, cy0, cx1, cy1 = clamp_box_xyxy(context_bbox_xyxy, (h, w))
        envelope = torch.zeros((h, w), dtype=torch.float32, device=m.device)
        envelope[cy0:cy1, cx0:cx1] = 1.0
        # Apply linear ramp along interior crop edges so mask reaches exact 0 at crop boundary.
        ramp = max(4, k // 2 + 2)
        if cx0 > 0:
            r = min(ramp, cx1 - cx0)
            envelope[cy0:cy1, cx0:cx0 + r] *= torch.linspace(0.0, 1.0, r, device=m.device)[None, :]
        if cx1 < w:
            r = min(ramp, cx1 - cx0)
            envelope[cy0:cy1, cx1 - r:cx1] *= torch.linspace(1.0, 0.0, r, device=m.device)[None, :]
        if cy0 > 0:
            r = min(ramp, cy1 - cy0)
            envelope[cy0:cy0 + r, cx0:cx1] *= torch.linspace(0.0, 1.0, r, device=m.device)[:, None]
        if cy1 < h:
            r = min(ramp, cy1 - cy0)
            envelope[cy1 - r:cy1, cx0:cx1] *= torch.linspace(1.0, 0.0, r, device=m.device)[:, None]
        m = m * envelope
        # Zero out sub-1/512 numerical tails so pixels outside soft mask stay bit-identical.
        m = torch.where(m < (1.0 / 512.0), torch.zeros_like(m), m)
    else:
        m = torch.where(m < (1.0 / 512.0), torch.zeros_like(m), m)
    return m


def stitch_back(
    y0_image: Image.Image,
    local_y1: Image.Image,
    context_bbox_xyxy: Sequence[int],
    edit_mask_full: torch.Tensor,
    *,
    blend_overlap: int = 13,
) -> tuple[Image.Image, torch.Tensor, dict]:
    """Inverse-resize ``local_y1`` and soft-blend it back into ``y0_image``.

    Guarantees bit-exact preservation of ``y0_image`` everywhere ``soft_mask == 0``.
    """
    y0_rgb = y0_image.convert("RGB")
    h_full, w_full = y0_rgb.height, y0_rgb.width
    cx0, cy0, cx1, cy1 = clamp_box_xyxy(context_bbox_xyxy, (h_full, w_full))
    crop_w, crop_h = cx1 - cx0, cy1 - cy0

    y0_arr = np.asarray(y0_rgb, dtype=np.uint8)
    pasted = y0_arr.copy()
    resized = local_y1.convert("RGB").resize((crop_w, crop_h), Image.Resampling.LANCZOS)
    pasted[cy0:cy1, cx0:cx1] = np.asarray(resized, dtype=np.uint8)

    soft_mask = feather_mask(
        edit_mask_full,
        blend_overlap=blend_overlap,
        context_bbox_xyxy=(cx0, cy0, cx1, cy1),
    )
    m_np = soft_mask.cpu().numpy()
    m3 = m_np[..., None]

    blended_f = y0_arr.astype(np.float32) * (1.0 - m3) + pasted.astype(np.float32) * m3
    out_arr = np.clip(np.rint(blended_f), 0, 255).astype(np.uint8)
    # Enforce exact bit identity where soft_mask == 0.
    outside = m_np == 0.0
    out_arr[outside] = y0_arr[outside]

    max_outside_diff = int(np.max(np.abs(out_arr[outside].astype(np.int16) - y0_arr[outside].astype(np.int16)))) if np.any(outside) else 0
    inside = edit_mask_full.cpu().numpy() > 0.5
    mean_inside_diff = float(np.mean(np.abs(out_arr[inside].astype(np.float32) - y0_arr[inside].astype(np.float32)))) if np.any(inside) else 0.0

    stats = {
        "blend_overlap": int(blend_overlap),
        "max_outside_abs_diff": max_outside_diff,
        "mean_inside_abs_diff": mean_inside_diff,
        "outside_pixel_fraction": float(np.mean(outside)),
        "soft_mask_active_pixels": int(np.sum(~outside)),
    }
    return Image.fromarray(out_arr, mode="RGB"), soft_mask, stats


def build_refiner_prompt(
    original_prompt: str,
    region_spec: InteractionRegionSpec,
    *,
    is_crop: bool,
    has_source_ref: bool = False,
) -> str:
    """Build a focused, clean local refinement instruction matching Qwen-Image-2.1 conventions."""
    scope = "close-up cropped view of the people" if is_crop else "scene"
    ref_clause = (
        "Image 1 is the current image to repair. Image 2 is the exact target pose skeleton. "
        + ("Image 3 is the original appearance reference. " if has_source_ref else "")
    )
    if region_spec.joint_refinement:
        action = (
            f"Within this {scope}, jointly refine the interacting hands, fingers, wrists, and contact region "
            "so both hands have anatomically accurate five-finger structure, natural joint articulation, "
            "coherent occlusion and physical contact, and consistent skin tone, sleeves, and lighting "
            "matching Image 1 while strictly following the target hand and finger skeleton in Image 2."
        )
    else:
        action = (
            f"Within this {scope}, refine the hand and fingers so the hand has anatomically accurate "
            "five-finger structure, natural joint proportions, clean palm-to-wrist connection, and "
            "consistent skin tone, sleeves, and lighting matching Image 1 while strictly following the "
            "target hand and finger skeleton in Image 2."
        )
    return f"{ref_clause}{action}\n\nScene context: {original_prompt.strip()}"


@torch.no_grad()
def refine_region(
    pipe,
    *,
    y0_image: Image.Image,
    full_pose_image: Image.Image,
    target_people: list[dict],
    original_prompt: str,
    region_spec: InteractionRegionSpec,
    base_sha256: str,
    seed: int,
    full_canvas_mode: bool,
    target_crop_hw: tuple[int, int] = (768, 768),
    lanpaint_cfg: LanPaintConfig = LanPaintConfig(),
    source_image: Image.Image | None = None,
    use_repaint: bool = False,
    blend_overlap: int = 13,
) -> tuple[Image.Image, dict]:
    """Execute one refinement run (Arm A/B when full_canvas_mode=True, Arm C/D when False)."""
    y0_rgb = y0_image.convert("RGB")
    canvas_hw = (y0_rgb.height, y0_rgb.width)
    edit_mask_full = make_box_mask(canvas_hw, region_spec.edit_bbox_xyxy)

    prompt = build_refiner_prompt(
        original_prompt,
        region_spec,
        is_crop=not full_canvas_mode,
        has_source_ref=source_image is not None,
    )
    need_neg = (lanpaint_cfg.true_cfg_scale > 1.0) or (lanpaint_cfg.prompt_mode == "prompt_first")

    if full_canvas_mode:
        refs = {"canvas": y0_rgb, "pose": full_pose_image.convert("RGB")}
        if source_image is not None:
            refs["source"] = source_image.convert("RGB")
        cond = encode_local_refiner_condition(
            pipe,
            prompt,
            refs,
            canvas_role="canvas",
            target_hw=canvas_hw,
            base_sha256=base_sha256,
            need_negative=need_neg,
            negative_prompt=lanpaint_cfg.negative_prompt,
        )
        raw_out, sampler_trace = sample_lanpaint(
            pipe, cond, edit_mask_full, seed=seed, cfg=lanpaint_cfg, use_repaint=use_repaint
        )
        final_img, _, stitch_stats = stitch_back(
            y0_rgb, raw_out, (0, 0, canvas_hw[1], canvas_hw[0]), edit_mask_full, blend_overlap=blend_overlap
        )
        orig_tokens = float(edit_mask_full.sum().item()) / 256.0
        scale_meta = {
            "mode": "full_canvas",
            "scale_x": 1.0,
            "scale_y": 1.0,
            "orig_edit_token_area": orig_tokens,
            "effective_edit_token_area": orig_tokens,
        }
    else:
        bundle = crop_and_upscale(
            y0_rgb, region_spec.context_bbox_xyxy, edit_mask_full, target_hw=target_crop_hw
        )
        local_pose = render_local_pose_crop(
            target_people, canvas_hw, bundle.context_bbox_xyxy, target_crop_hw
        )
        refs = {"canvas": bundle.local_y0, "pose": local_pose}
        if source_image is not None:
            refs["source"] = source_image.convert("RGB")
        cond = encode_local_refiner_condition(
            pipe,
            prompt,
            refs,
            canvas_role="canvas",
            target_hw=target_crop_hw,
            base_sha256=base_sha256,
            need_negative=need_neg,
            negative_prompt=lanpaint_cfg.negative_prompt,
        )
        local_y1, sampler_trace = sample_lanpaint(
            pipe, cond, bundle.local_edit_mask, seed=seed, cfg=lanpaint_cfg, use_repaint=use_repaint
        )
        final_img, _, stitch_stats = stitch_back(
            y0_rgb, local_y1, bundle.context_bbox_xyxy, edit_mask_full, blend_overlap=blend_overlap
        )
        scale_meta = {
            "mode": "crop_and_stitch",
            "target_crop_hw": list(target_crop_hw),
            "scale_x": bundle.scale_x,
            "scale_y": bundle.scale_y,
            "orig_edit_token_area": bundle.orig_edit_token_area,
            "effective_edit_token_area": bundle.upscaled_edit_token_area,
            "token_area_gain": (
                bundle.upscaled_edit_token_area / max(bundle.orig_edit_token_area, 1e-6)
            ),
        }

    meta = {
        "schema": "interaction_local_refiner_run_v1",
        "region": region_spec.to_dict(),
        "scale": scale_meta,
        "stitch": stitch_stats,
        "sampler_trace": sampler_trace,
        "has_source_ref": source_image is not None,
    }
    return final_img, meta
