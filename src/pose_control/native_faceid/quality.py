"""Modular Identity Quality Estimator for Source faces (detector_only + composite modes).

Default mode remains 'detector_only' until composite quality is calibrated on held-out
experiments, while every sub-metric is computed and recorded for diagnostics and calibration.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np

QUALITY_MODES = ('detector_only', 'composite')


@dataclass(frozen=True)
class FaceQualityBreakdown:
    """Decomposed Source face identity reliability metrics."""

    detection_confidence: float
    face_pixel_area: float
    area_quality: float
    blur_quality: float
    alignment_quality: float
    recognition_quality: float | None
    raw_embedding_norm: float
    matching_confidence: float
    mode: str
    final_quality: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_aligned_blur_quality(aligned_bgr_112: np.ndarray) -> float:
    """Compute scale-invariant sharpness in [0, 1] on the standardized 112x112 aligned face crop."""
    if aligned_bgr_112.shape != (112, 112, 3):
        raise ValueError(f'Expected standardized (112, 112, 3) aligned crop, got {aligned_bgr_112.shape}')
    # Convert BGR -> luminance gray in [0, 255] float32.
    arr = aligned_bgr_112.astype(np.float32)
    gray = 0.114 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.299 * arr[:, :, 2]
    # Standard 4-neighbor discrete Laplacian on inner 110x110 region (pure numpy, zero OpenCV dependency).
    lap = (
        gray[0:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, 0:-2] + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    lap_var = float(np.var(lap))
    # Smooth saturating map: ~0.0 near completely flat/blurry, ~0.75 at var=250, -> 1.0 for crisp crops.
    return float(np.clip(1.0 - math.exp(-lap_var / 180.0), 0.0, 1.0))


def compute_area_quality(face_box_px: tuple[float, float, float, float]) -> tuple[float, float]:
    """Return (raw_pixel_area, smooth area_quality in [0, 1])."""
    w = max(0.0, float(face_box_px[2]) - float(face_box_px[0]))
    h = max(0.0, float(face_box_px[3]) - float(face_box_px[1]))
    area = w * h
    # Smooth saturation anchored at 64x64 px (4096 px^2 -> ~0.63; 112x112 -> ~0.95).
    q_area = 1.0 - math.exp(-area / (64.0 * 64.0)) if area > 0.0 else 0.0
    return float(area), float(np.clip(q_area, 0.0, 1.0))


def compute_alignment_quality(
    landmarks5: np.ndarray | None,
    face_box_px: tuple[float, float, float, float],
) -> float:
    """Evaluate 5-point geometric consistency without rejecting valid side-profile faces.

    Returns a bounded score in [0.35, 1.0] for geometrically plausible landmarks so profile
    views are gently down-weighted rather than falsely marked unusable.
    """
    if landmarks5 is None:
        return 0.5
    pts = np.asarray(landmarks5, dtype=np.float32)
    if pts.shape != (5, 2) or not np.isfinite(pts).all():
        return 0.0
    w = max(float(face_box_px[2]) - float(face_box_px[0]), 1.0)
    h = max(float(face_box_px[3]) - float(face_box_px[1]), 1.0)
    diag = math.hypot(w, h)

    left_eye, right_eye, nose, left_mouth, right_mouth = pts
    eye_dist = float(np.linalg.norm(right_eye - left_eye))
    eye_center = 0.5 * (left_eye + right_eye)
    mouth_center = 0.5 * (left_mouth + right_mouth)
    eye_to_mouth = float(np.linalg.norm(mouth_center - eye_center))

    # Degenerate / collapsed landmark guard.
    if eye_to_mouth < 0.08 * diag:
        return 0.25

    # Check landmarks lie reasonably inside/near face box.
    in_box = (
        (pts[:, 0] >= face_box_px[0] - 0.15 * w)
        & (pts[:, 0] <= face_box_px[2] + 0.15 * w)
        & (pts[:, 1] >= face_box_px[1] - 0.15 * h)
        & (pts[:, 1] <= face_box_px[3] + 0.15 * h)
    )
    in_ratio = float(in_box.mean())

    # Gentle yaw/profile awareness: inter-ocular distance shrinks for profile views; keep floor >= 0.45.
    eye_ratio = float(np.clip(eye_dist / max(0.32 * w, 1.0), 0.0, 1.0))
    profile_factor = 0.45 + 0.55 * eye_ratio

    # Vertical ordering (eyes above nose/mouth under upright face, relaxed for tilted heads).
    vertical_span = float(np.clip(eye_to_mouth / max(0.28 * h, 1.0), 0.0, 1.0))
    score = 0.45 * in_ratio + 0.30 * profile_factor + 0.25 * (0.4 + 0.6 * vertical_span)
    return float(np.clip(score, 0.35 if in_ratio >= 0.8 else 0.15, 1.0))


def compute_glintr100_recognition_quality(
    raw_embedding_norm: float | None,
    *,
    norm_low: float = 12.0,
    norm_high: float = 26.0,
) -> float | None:
    """Map pre-L2-normalization GlintR100 feature magnitude to [0, 1].

    Empirically verified on locked antelopev2/glintr100.onnx (SHA256 4ab1d643...):
    crisp aligned faces yield pre-L2 norm ~23-26; blur/low-res drops to ~15-21.
    Never accepts post-L2-normalized embeddings (which always have norm 1.0).
    """
    if raw_embedding_norm is None or not math.isfinite(raw_embedding_norm) or raw_embedding_norm <= 0.0:
        return None
    if abs(raw_embedding_norm - 1.0) < 1e-3:
        raise ValueError(
            'recognition_quality requires pre-L2-normalization raw feature norm, not a unit-normalized embedding'
        )
    return float(np.clip((raw_embedding_norm - norm_low) / max(norm_high - norm_low, 1e-6), 0.0, 1.0))


class BaseFaceQualityEstimator:
    """Extensible interface for Source face quality estimators (e.g. interpretable or dedicated FIQA)."""

    mode: str = 'detector_only'

    def estimate(
        self,
        *,
        detection_confidence: float,
        face_box_px: tuple[float, float, float, float],
        aligned_bgr_112: np.ndarray,
        landmarks5: np.ndarray | None,
        raw_embedding_norm: float | None,
        matching_confidence: float,
        mode: str | None = None,
    ) -> FaceQualityBreakdown:
        raise NotImplementedError


class InterpretableFaceQualityEstimator(BaseFaceQualityEstimator):
    """V9.1.1 interpretable modular quality estimator.

    - 'detector_only' (default): returns clamped detection_confidence as final_quality while
      still computing and logging all 6 sub-metrics for offline calibration.
    - 'composite': bounded weighted combination (never naive multiplication of uncalibrated scores)
      with a non-zero floor for valid profile faces.
    """

    def __init__(
        self,
        *,
        mode: str = 'detector_only',
        use_recognition_norm_in_composite: bool = True,
    ):
        if mode not in QUALITY_MODES:
            raise ValueError(f'Unsupported quality mode {mode!r}; expected one of {QUALITY_MODES}')
        self.mode = mode
        self.use_recognition_norm_in_composite = bool(use_recognition_norm_in_composite)

    def estimate(
        self,
        *,
        detection_confidence: float,
        face_box_px: tuple[float, float, float, float],
        aligned_bgr_112: np.ndarray,
        landmarks5: np.ndarray | None,
        raw_embedding_norm: float | None,
        matching_confidence: float,
        mode: str | None = None,
    ) -> FaceQualityBreakdown:
        active_mode = self.mode if mode is None else mode
        if active_mode not in QUALITY_MODES:
            raise ValueError(f'Unsupported quality mode {active_mode!r}; expected one of {QUALITY_MODES}')

        det_q = float(np.clip(detection_confidence, 0.0, 1.0))
        area_px, area_q = compute_area_quality(face_box_px)
        blur_q = compute_aligned_blur_quality(aligned_bgr_112)
        align_q = compute_alignment_quality(landmarks5, face_box_px)
        match_q = float(np.clip(matching_confidence, 0.0, 1.0))
        rec_q = (
            compute_glintr100_recognition_quality(raw_embedding_norm)
            if raw_embedding_norm is not None
            else None
        )
        raw_norm_val = 0.0 if raw_embedding_norm is None else float(raw_embedding_norm)

        if active_mode == 'detector_only':
            final_q = det_q
        else:
            # Calibrated bounded weighted average (avoids collapsing strength via chained multiplication).
            if self.use_recognition_norm_in_composite and rec_q is not None:
                weighted = (
                    0.25 * det_q
                    + 0.15 * area_q
                    + 0.18 * blur_q
                    + 0.12 * align_q
                    + 0.15 * rec_q
                    + 0.15 * match_q
                )
            else:
                weighted = (
                    0.30 * det_q
                    + 0.18 * area_q
                    + 0.22 * blur_q
                    + 0.15 * align_q
                    + 0.15 * match_q
                )
            final_q = float(np.clip(weighted, 0.0, 1.0))

        return FaceQualityBreakdown(
            detection_confidence=det_q,
            face_pixel_area=area_px,
            area_quality=area_q,
            blur_quality=blur_q,
            alignment_quality=align_q,
            recognition_quality=rec_q,
            raw_embedding_norm=raw_norm_val,
            matching_confidence=match_q,
            mode=active_mode,
            final_quality=final_q,
        )
