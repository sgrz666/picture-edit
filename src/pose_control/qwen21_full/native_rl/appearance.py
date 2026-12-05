"""Pose-invariant per-person clothing/body appearance scoring via frozen DINOv2."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from ..region_rewards import person_balance


TORSO_COCO17 = (5, 6, 11, 12)  # L_shoulder, R_shoulder, L_hip, R_hip
MIN_MASK_PIXELS = 64
MIN_CROP_SIDE = 8


def appearance_assets(model_dir):
    """Return all local DINOv2 weight/config/processor files to SHA-pin."""
    root = Path(model_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'Appearance DINOv2 directory not found: {root}')
    files = sorted(p for p in root.iterdir()
                   if p.is_file() and p.suffix in ('.safetensors', '.bin', '.json'))
    if not any(p.suffix in ('.safetensors', '.bin') for p in files):
        raise ValueError(f'Appearance DINOv2 directory lacks model weights: {root}')
    return files


def _clip_box(box, bounds):
    if box is None:
        return None
    x0, y0, x1, y1 = [float(v) for v in box]
    bx0, by0, bx1, by1 = [int(v) for v in bounds]
    left = max(bx0, int(np.floor(x0)))
    top = max(by0, int(np.floor(y0)))
    right = min(bx1, int(np.ceil(x1)))
    bottom = min(by1, int(np.ceil(y1)))
    if right - left < MIN_CROP_SIDE or bottom - top < MIN_CROP_SIDE:
        return None
    return (left, top, right, bottom)


def _torso_box_from_box(box, bounds):
    clipped = _clip_box(box, bounds)
    if clipped is None:
        return None
    x0, y0, x1, y1 = clipped
    w, h = x1 - x0, y1 - y0
    inner = (x0 + .15 * w, y0 + .15 * h, x1 - .15 * w, y0 + .72 * h)
    return _clip_box(inner, bounds)


def _torso_box_from_pose(pose, bounds):
    if pose is None:
        return None
    idx = np.asarray(TORSO_COCO17)
    valid = pose.valid[idx] & np.isfinite(pose.points[idx]).all(axis=1)
    if int(valid.sum()) >= 3:
        pts = pose.points[idx[valid]]
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        span = np.maximum(hi - lo, 8.)
        pad_x = .25 * span[0]
        pad_y = .18 * span[1]
        box = _clip_box((lo[0] - pad_x, lo[1] - pad_y, hi[0] + pad_x, hi[1] + pad_y), bounds)
        if box is not None:
            return box
    return _torso_box_from_box(pose.box, bounds)


def _normalize(vector):
    vec = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm <= 1e-12:
        return None
    return vec / norm


def _cosine(a, b):
    value = float(np.asarray(a, dtype=np.float32) @ np.asarray(b, dtype=np.float32))
    if not np.isfinite(value):
        raise ValueError('Non-finite appearance similarity')
    return float(np.clip(value, -1., 1.))


class DINOv2AppearanceMetric:
    """Frozen local DINOv2 encoder for masked/torso-aligned person appearance."""

    def __init__(self, model_dir, *, device='cpu'):
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self.model_dir = Path(model_dir).resolve()
        self.files = appearance_assets(self.model_dir)
        self.device = torch.device(device)
        self.processor = AutoImageProcessor.from_pretrained(str(self.model_dir), local_files_only=True)
        self.model = AutoModel.from_pretrained(str(self.model_dir), local_files_only=True).float().eval().to(self.device)
        self.model.requires_grad_(False)
        self._torch = torch

    def encode_crops(self, crops):
        if not crops:
            return []
        inputs = self.processor(images=[c.convert('RGB') for c in crops], return_tensors='pt',
                                size={'height': 224, 'width': 224}, do_center_crop=False)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self._torch.no_grad():
            tokens = self.model(**inputs).last_hidden_state.float()
        cls_tokens = tokens[:, 0]
        patch_mean = tokens[:, 1:].mean(dim=1) if tokens.shape[1] > 1 else cls_tokens
        cls_norm = cls_tokens / cls_tokens.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        patch_norm = patch_mean / patch_mean.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        fused = cls_norm + patch_norm
        fused = fused / fused.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return [row.cpu().numpy().astype(np.float32) for row in fused]

    def _fuse_views(self, full_crop, torso_crop):
        if full_crop is None and torso_crop is None:
            return None
        if torso_crop is None:
            return _normalize(self.encode_crops([full_crop])[0])
        if full_crop is None:
            return _normalize(self.encode_crops([torso_crop])[0])
        full_feat, torso_feat = self.encode_crops([full_crop, torso_crop])
        return _normalize(.4 * full_feat + .6 * torso_feat)

    def encode_source_person(self, image, person_mask):
        """Encode a masked source person (gray background) across full + torso views."""
        mask = np.asarray(person_mask).squeeze().astype(bool)
        if int(mask.sum()) < MIN_MASK_PIXELS:
            return None
        rgb = np.asarray(image.convert('RGB'))
        if mask.shape != rgb.shape[:2]:
            raise ValueError('Source appearance mask shape differs from source image')
        ys, xs = np.where(mask)
        box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        bounds = (0, 0, rgb.shape[1], rgb.shape[0])
        clipped = _clip_box(box, bounds)
        if clipped is None:
            return None
        masked = np.full_like(rgb, 128)
        masked[mask] = rgb[mask]
        pil = Image.fromarray(masked)
        full_crop = pil.crop(clipped)
        torso_box = _torso_box_from_box(clipped, bounds)
        torso_crop = pil.crop(torso_box) if torso_box is not None else None
        return self._fuse_views(full_crop, torso_crop)

    def encode_candidate_person(self, image, pose, bounds):
        """Encode a generated person using pose-aligned torso + body box crops."""
        if pose is None:
            return None
        rgb = image.convert('RGB')
        full_box = _clip_box(pose.box, bounds)
        torso_box = _torso_box_from_pose(pose, bounds)
        full_crop = rgb.crop(full_box) if full_box is not None else None
        torso_crop = rgb.crop(torso_box) if torso_box is not None else None
        return self._fuse_views(full_crop, torso_crop)


def score_appearance(target_features, candidate_features):
    """Score per-person appearance with 0.7*Mean + 0.3*Min and dual swap audit."""
    eligible = [i for i, feat in enumerate(target_features) if feat is not None]
    if not eligible:
        return None, {}
    seen = [i for i in eligible if i < len(candidate_features) and candidate_features[i] is not None]
    cosines = {i: _cosine(candidate_features[i], target_features[i]) for i in seen}
    scores = [(cosines[i] + 1.) / 2. if i in seen else 0. for i in eligible]
    reward = float(person_balance(scores))
    details = {
        'appearance_eligible': len(eligible),
        'appearance_missing': len(eligible) - len(seen),
        'appearance_cosine': [cosines.get(i) for i in range(len(target_features))],
        'person_appearance': dict(zip(map(str, eligible), scores, strict=True)),
        'worst_person_appearance': float(min(scores)),
    }
    if len(target_features) == 2 and len(eligible) == 2:
        source_sim = _cosine(target_features[0], target_features[1])
        details['source_appearance_similarity'] = source_sim
        details['appearance_swap'] = None
        if len(seen) == 2:
            cross = [_cosine(candidate_features[i], target_features[1 - i]) for i in (0, 1)]
            direct = [cosines[0], cosines[1]]
            gains = [cross[i] - direct[i] for i in (0, 1)]
            margin = -sum(gains)
            details['appearance_direct_cosines'] = direct
            details['appearance_cross_cosines'] = cross
            details['appearance_cross_gains'] = gains
            details['appearance_swap_margin'] = margin
            details['appearance_swap'] = bool(source_sim < .85 and margin < 0 and min(gains) > 0)
    return reward, details
