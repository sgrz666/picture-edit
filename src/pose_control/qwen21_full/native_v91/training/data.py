"""Dataset planning, dual-profile validation, and difficulty stratification for V9.1/V9.1.1 RL."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from ...native_v62.conditions import part_contact_permissions
from ...native_v7.training import DataPlanV7


def _bbox_from_mask(mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.where(mask)
    if not len(xs):
        return None
    return np.array([float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)])


def _box_iou(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.0
    inter = float(np.maximum(0.0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod())
    union = float(np.maximum(0.0, a[2:] - a[:2]).prod() + np.maximum(0.0, b[2:] - b[:2]).prod() - inter)
    return inter / max(1.0, union)


def sample_stratification_tags(sample: dict[str, Any]) -> tuple[str, ...]:
    """Compute standardized RL difficulty stratification tags for a Native sample."""
    tags: list[str] = []
    local = sample.get('local_condition_v4')
    if local is None:
        return ('normal',)

    meta = local.metadata[0]
    slots = local.person_valid[0].nonzero().flatten().tolist()
    canvas_hw = sample['target_canvas']['canvas_hw']
    diag = max(1.0, math.hypot(canvas_hw[0], canvas_hw[1]))

    # 1. Hand contact & close interaction
    has_contact = False
    if 'dual_depth' in sample and len(slots) == 2:
        positive, _ = part_contact_permissions(sample['dual_depth'].part_contact[0])
        has_contact = bool(positive.any())
        if has_contact:
            tags.append('hand_contact')

    masks = []
    for i in slots:
        key = 'human_mask' if i == 0 else 'human_mask_b'
        if key in sample:
            masks.append(sample[key].squeeze().bool().cpu().numpy())
    if len(masks) == 2:
        inter = int((masks[0] & masks[1]).sum())
        union = int((masks[0] | masks[1]).sum())
        mask_iou = (inter / union) if union > 0 else 0.0
        box_iou = _box_iou(_bbox_from_mask(masks[0]), _bbox_from_mask(masks[1]))
        if mask_iou >= 0.25 or box_iou >= 0.40:
            tags.append('heavy_occlusion')
        elif box_iou >= 0.05:
            tags.append('close_interaction')

    # Check hand wrist proximity in dual scenes
    if len(slots) == 2 and local.hand_point_valid[0].any():
        hpts = local.hand_keypoints[0].reshape(4, 21, 3).float().cpu().numpy()
        hval = local.hand_point_valid[0].reshape(4, 21).cpu().numpy()
        wrists_p0 = [hpts[s, 0, :2] * [canvas_hw[1], canvas_hw[0]] for s in (0, 1) if hval[s, 0]]
        wrists_p1 = [hpts[s, 0, :2] * [canvas_hw[1], canvas_hw[0]] for s in (2, 3) if hval[s, 0]]
        if wrists_p0 and wrists_p1:
            min_dist = min(float(np.linalg.norm(a - b)) / diag for a in wrists_p0 for b in wrists_p1)
            if min_dist <= 0.12 and 'close_interaction' not in tags:
                tags.append('close_interaction')

    # 2. Small face / small hand checks from target local boxes
    h, w = canvas_hw
    if local.face_roi_valid[0, slots].any():
        fboxes = local.boxes[0, slots].float().cpu().numpy()
        for idx, valid in enumerate(local.face_roi_valid[0, slots].tolist()):
            if not valid:
                continue
            bw = abs(fboxes[idx, 2] - fboxes[idx, 0]) * (w if fboxes[idx].max() <= 1.5 else 1.0)
            bh = abs(fboxes[idx, 3] - fboxes[idx, 1]) * (h if fboxes[idx].max() <= 1.5 else 1.0)
            if min(bw, bh) < 48.0:
                tags.append('small_face')
                break
    hand_boxes = local.boxes[0, 2:].float().cpu().numpy()
    hand_valid = local.hand_roi_valid[0].flatten().tolist()
    for idx, valid in enumerate(hand_valid):
        if not valid:
            continue
        bw = abs(hand_boxes[idx, 2] - hand_boxes[idx, 0]) * (w if hand_boxes[idx].max() <= 1.5 else 1.0)
        bh = abs(hand_boxes[idx, 3] - hand_boxes[idx, 1]) * (h if hand_boxes[idx].max() <= 1.5 else 1.0)
        if math.hypot(bw, bh) < 36.0:
            tags.append('small_hand')
            break

    # 3. Large pose change & identity ambiguity from metadata if present
    pose_shift = meta.get('pose_change_score') or meta.get('mean_joint_shift')
    if pose_shift is not None and float(pose_shift) >= 0.15:
        tags.append('large_pose_change')
    src_face_sim = meta.get('source_face_pair_cosine')
    if src_face_sim is not None and float(src_face_sim) >= 0.65:
        tags.append('identity_ambiguity')

    if not tags:
        tags.append('normal')
    return tuple(dict.fromkeys(tags))


class DataPlanV91(DataPlanV7):
    """V9.1/V9.1.1 DataPlan supporting single_2ref, dual_4ref, dual_source_5ref and stratification."""

    def sample_metadata(self, sample):
        base = super().sample_metadata(sample)
        tags = sample_stratification_tags(sample)
        return {**base, 'stratification_tags': list(tags)}

    def report(self):
        base_report = super().report()
        tag_counts: dict[str, int] = {}
        for row in self.records:
            for tag in row.get('stratification_tags', ()):
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
        return {
            **base_report,
            'schema': 'native_v91_data_preflight_v1',
            'stratification_counts': tag_counts,
        }
