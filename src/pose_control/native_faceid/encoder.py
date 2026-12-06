"""Frozen multi-level Source identity encoder (GlintR100 Global + Penultimate 512x7x7),
joint one-to-one Hungarian face matching, and SHA256-provenance V2 feature cache.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image
import torch

from .contracts import FACEID_CACHE_SCHEMA, SourceFaceFeatures
from .quality import BaseFaceQualityEstimator, InterpretableFaceQualityEstimator, QUALITY_MODES

PREPROCESSING_VERSION = 'antelopev2_normcrop_112_rgb_pm1_v1'
MATCHING_VERSION = 'hungarian_roi_joint_v1'
DEFAULT_BACKBONE_NAME = 'antelopev2_glintr100_r100'
DEFAULT_DETECTOR_NAME = 'antelopev2_scrfd_10g_bnkps'


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def roi_fingerprint(
    person_box_px: tuple[float, float, float, float] | None,
    image_wh: tuple[int, int] | None = None,
) -> str:
    """Deterministic SHA256 fingerprint for a person's Source ROI box & image dimensions."""
    if person_box_px is None:
        payload = {'box': None, 'image_wh': None if image_wh is None else [int(image_wh[0]), int(image_wh[1])]}
    else:
        payload = {
            'box': [round(float(v), 2) for v in person_box_px[:4]],
            'image_wh': None if image_wh is None else [int(image_wh[0]), int(image_wh[1])],
        }
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()[:24]


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return float(inter / max(area_a + area_b - inter, 1e-6))


def _box_center_distance_norm(
    det_box: tuple[float, float, float, float],
    roi_box: tuple[float, float, float, float],
) -> float:
    dx = 0.5 * (det_box[0] + det_box[2]) - 0.5 * (roi_box[0] + roi_box[2])
    dy = 0.5 * (det_box[1] + det_box[3]) - 0.5 * (roi_box[1] + roi_box[3])
    rw = max(roi_box[2] - roi_box[0], 1.0)
    rh = max(roi_box[3] - roi_box[1], 1.0)
    half_diag = max(0.5 * math.hypot(rw, rh), 1.0)
    return float(math.hypot(dx, dy) / half_diag)


def _box_center_in(
    det_box: tuple[float, float, float, float],
    roi_box: tuple[float, float, float, float],
    margin: float = 0.25,
) -> bool:
    cx = 0.5 * (det_box[0] + det_box[2])
    cy = 0.5 * (det_box[1] + det_box[3])
    rw = max(roi_box[2] - roi_box[0], 1.0)
    rh = max(roi_box[3] - roi_box[1], 1.0)
    return (
        (roi_box[0] - margin * rw <= cx <= roi_box[2] + margin * rw)
        and (roi_box[1] - margin * rh <= cy <= roi_box[3] + margin * rh)
    )


def _hungarian_min_cost(cost: np.ndarray) -> list[int]:
    """Exact Kuhn-Munkres (Hungarian) linear assignment for rectangular cost [n_rows <= n_cols].

    Returns col_for_row[i] for each row i in 0..n_rows-1 (pure Python/numpy, zero scipy dependency).
    """
    n_rows, n_cols = cost.shape
    if n_rows == 0:
        return []
    if n_rows > n_cols:
        raise ValueError('Hungarian solver expects n_rows <= n_cols')
    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = float(cost[i0 - 1, j - 1]) - u[i0] - v[j]
                    if cur < minv[j] - 1e-12:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta - 1e-12:
                        delta = minv[j]
                        j1 = j
            for j in range(0, n_cols + 1):
                if used[j]:
                    u[int(p[j])] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    col_for_row = [-1] * n_rows
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            col_for_row[int(p[j]) - 1] = j - 1
    return col_for_row


def _find_penultimate_spatial_node(onnx_model) -> str:
    """Locate the penultimate 512x7x7 BatchNorm output immediately preceding Flatten->Gemm in GlintR100."""
    nodes = onnx_model.graph.node
    for node in reversed(nodes):
        if node.op_type == 'Flatten' and node.input:
            return str(node.input[0])
    raise ValueError('Could not locate penultimate spatial node before Flatten in ONNX backbone')


def build_dual_output_glintr100_bytes(onnx_path: Path) -> tuple[bytes, str, str]:
    """Expose both penultimate [B, 512, 7, 7] and final [B, 512] outputs in memory without mutating disk ONNX."""
    import onnx
    from onnx import TensorProto, helper

    model = onnx.load(str(onnx_path))
    final_out = str(model.graph.output[0].name)
    penult_node = _find_penultimate_spatial_node(model)
    existing = {o.name for o in model.graph.output}
    if penult_node not in existing:
        model.graph.output.append(
            helper.make_tensor_value_info(penult_node, TensorProto.FLOAT, [None, 512, 7, 7])
        )
    return model.SerializeToString(), final_out, penult_node


def assign_person_bound_detections(
    detections: Sequence[dict[str, Any]],
    *,
    person_boxes_px: Sequence[tuple[float, float, float, float] | None],
    single_person_scene: bool = False,
    min_iou: float = 0.15,
    min_score: float = 0.25,
    max_center_dist: float = 1.25,
    min_match_score: float = 0.20,
) -> list[dict[str, Any]]:
    """Jointly match all active persons in ONE Source image to face detections via one-to-one Hungarian matching.

    Guarantees:
    1. One detection in the same Source image can bind to at most ONE person.
    2. Explicit unmatched dummy slots prevent forcing low-quality / out-of-ROI candidates.
    3. Dual/multi-person scenes require explicit per-person boxes (largest-face fallback forbidden).
    4. Canonical geometric sorting makes assignment strictly invariant to input person ordering.
    """
    n_slots = len(person_boxes_px)
    if n_slots == 0:
        return []

    # Filter detections above min_score while retaining original detection index.
    valid_dets: list[tuple[int, dict[str, Any], tuple[float, float, float, float], float]] = []
    for det_idx, det in enumerate(detections):
        score = float(det.get('score', 0.0))
        if score >= min_score:
            box = tuple(float(v) for v in det['box'][:4])
            valid_dets.append((det_idx, det, box, score))

    # Canonical sort of detections so tie-breaking never depends on detector output order.
    valid_dets.sort(key=lambda item: (round(item[2][0], 3), round(item[2][1], 3), round(item[2][2], 3), round(item[2][3], 3), -round(item[3], 5)))

    if not single_person_scene and any(box is None for box in person_boxes_px):
        raise ValueError('Dual-person face binding requires explicit per-person Source ROI/box; largest-face fallback is forbidden')

    # Single-person scene without explicit box: only accept an unambiguous lone detection.
    if single_person_scene and n_slots == 1 and person_boxes_px[0] is None:
        if len(valid_dets) == 1:
            det_idx, det, _, score = valid_dets[0]
            return [{
                'matched': True,
                'detection': det,
                'detection_index': int(det_idx),
                'matching_confidence': float(np.clip(score, 0.0, 1.0)),
                'iou': 1.0,
                'center_distance': 0.0,
                'status': 'matched',
                'reason': 'ok_single_unambiguous',
            }]
        return [{
            'matched': False,
            'detection': None,
            'detection_index': None,
            'matching_confidence': 0.0,
            'iou': 0.0,
            'center_distance': None,
            'status': 'unmatched',
            'reason': 'no_detections' if not valid_dets else 'ambiguous_multiple_detections_without_roi',
        }]

    if not valid_dets:
        return [
            {
                'matched': False,
                'detection': None,
                'detection_index': None,
                'matching_confidence': 0.0,
                'iou': 0.0,
                'center_distance': None,
                'status': 'unmatched',
                'reason': 'no_detections',
            }
            for _ in range(n_slots)
        ]

    # Canonical sort of person slots by geometry so matching is invariant to input person permutation!
    canon_persons = sorted(
        [(slot_idx, tuple(float(v) for v in box[:4])) for slot_idx, box in enumerate(person_boxes_px)],
        key=lambda item: (round(item[1][0], 3), round(item[1][1], 3), round(item[1][2], 3), round(item[1][3], 3)),
    )

    k = len(canon_persons)
    m = len(valid_dets)
    # Columns 0..m-1 are real detections; columns m..m+k-1 are per-person unmatched dummy slots (cost 0.0).
    invalid_cost = 1e6
    cost = np.full((k, m + k), invalid_cost, dtype=np.float64)
    pair_metrics: dict[tuple[int, int], tuple[float, float, float]] = {}
    person_had_candidate = [False] * k

    for r_idx, (_, roi_box) in enumerate(canon_persons):
        cost[r_idx, m + r_idx] = 0.0  # Unmatched dummy option with neutral cost 0.0
        for c_idx, (_, _, det_box, det_score) in enumerate(valid_dets):
            iou = _box_iou(det_box, roi_box)
            dist = _box_center_distance_norm(det_box, roi_box)
            inside = _box_center_in(det_box, roi_box, margin=0.25)
            eligible = (iou >= min_iou) or (inside and iou > 0.02 and dist <= max_center_dist)
            if not eligible:
                continue
            dist_score = max(0.0, 1.0 - dist / max(max_center_dist, 1e-6))
            match_score = float(np.clip(0.55 * iou + 0.25 * dist_score + 0.20 * min(det_score, 1.0), 0.0, 1.0))
            if match_score < min_match_score:
                continue
            person_had_candidate[r_idx] = True
            pair_metrics[(r_idx, c_idx)] = (match_score, iou, dist)
            # Negative score so Hungarian minimizes cost == maximizes total matching score.
            cost[r_idx, c_idx] = -match_score

    chosen_cols = _hungarian_min_cost(cost)
    results: list[dict[str, Any] | None] = [None] * n_slots
    for r_idx, (orig_slot, _) in enumerate(canon_persons):
        c_idx = chosen_cols[r_idx]
        if 0 <= c_idx < m and (r_idx, c_idx) in pair_metrics:
            det_idx, det, _, _ = valid_dets[c_idx]
            match_score, iou, dist = pair_metrics[(r_idx, c_idx)]
            results[orig_slot] = {
                'matched': True,
                'detection': det,
                'detection_index': int(det_idx),
                'matching_confidence': float(match_score),
                'iou': float(iou),
                'center_distance': float(dist),
                'status': 'matched',
                'reason': 'ok',
            }
        else:
            results[orig_slot] = {
                'matched': False,
                'detection': None,
                'detection_index': None,
                'matching_confidence': 0.0,
                'iou': 0.0,
                'center_distance': None,
                'status': 'unmatched',
                'reason': 'unmatched_one_to_one_conflict' if person_had_candidate[r_idx] else 'face_not_detected_in_person_roi',
            }
    return [r for r in results if r is not None]


def select_person_bound_detection(
    detections: list[dict[str, Any]],
    *,
    person_box_px: tuple[float, float, float, float] | None,
    single_person_scene: bool = False,
    min_iou: float = 0.15,
    min_score: float = 0.25,
) -> dict[str, Any] | None:
    """Single-person compatibility wrapper backed by assign_person_bound_detections."""
    assigned = assign_person_bound_detections(
        detections,
        person_boxes_px=[person_box_px],
        single_person_scene=single_person_scene,
        min_iou=min_iou,
        min_score=min_score,
    )
    return assigned[0]['detection'] if assigned and assigned[0]['matched'] else None


class FrozenMultiLevelFaceIDEncoder:
    """Frozen AntelopeV2 SCRFD-10G + GlintR100 encoder producing Global (512) + Penultimate (49x512) ID features."""

    def __init__(
        self,
        antelope_dir: str | Path,
        *,
        providers: tuple[str, ...] = ('CPUExecutionProvider',),
        det_input_size: tuple[int, int] = (640, 640),
        min_det_score: float = 0.25,
        quality_mode: str = 'detector_only',
        quality_estimator: BaseFaceQualityEstimator | None = None,
    ):
        import onnxruntime as ort
        from insightface import model_zoo
        from insightface.utils import face_align

        if quality_mode not in QUALITY_MODES:
            raise ValueError(f'Unsupported quality_mode: {quality_mode!r}')
        self.antelope_dir = Path(antelope_dir)
        self.det_path = self.antelope_dir / 'scrfd_10g_bnkps.onnx'
        self.rec_path = self.antelope_dir / 'glintr100.onnx'
        if not self.det_path.is_file() or not self.rec_path.is_file():
            raise FileNotFoundError(f'Missing AntelopeV2 ONNX files in {self.antelope_dir}')

        self.detector_sha256 = _sha256_file(self.det_path)
        self.backbone_sha256 = _sha256_file(self.rec_path)
        self.det_input_size = (int(det_input_size[0]), int(det_input_size[1]))
        self.min_det_score = float(min_det_score)
        self.quality_mode = quality_mode
        self.quality_estimator = quality_estimator or InterpretableFaceQualityEstimator(mode=quality_mode)
        self.face_align = face_align

        det_cfg_payload = json.dumps({
            'detector': DEFAULT_DETECTOR_NAME,
            'detector_sha256': self.detector_sha256,
            'det_input_size': list(self.det_input_size),
            'min_det_score': round(self.min_det_score, 4),
        }, sort_keys=True, separators=(',', ':')).encode('utf-8')
        self.detector_config_sha256 = hashlib.sha256(det_cfg_payload).hexdigest()[:24]

        self.detector = model_zoo.get_model(str(self.det_path), providers=list(providers))
        self.detector.prepare(
            ctx_id=-1 if 'CPUExecutionProvider' in providers and providers[0] == 'CPUExecutionProvider' else 0,
            input_size=self.det_input_size,
        )

        dual_bytes, self.global_output_name, self.penult_output_name = build_dual_output_glintr100_bytes(self.rec_path)
        self.rec_session = ort.InferenceSession(dual_bytes, providers=list(providers))
        self.rec_input_name = self.rec_session.get_inputs()[0].name

    def provenance(self) -> dict[str, Any]:
        return {
            'schema': FACEID_CACHE_SCHEMA,
            'backbone': DEFAULT_BACKBONE_NAME,
            'backbone_sha256': self.backbone_sha256,
            'detector': DEFAULT_DETECTOR_NAME,
            'detector_sha256': self.detector_sha256,
            'detector_config_sha256': self.detector_config_sha256,
            'matching_version': MATCHING_VERSION,
            'quality_mode': self.quality_mode,
            'global_output_node': self.global_output_name,
            'penultimate_output_node': self.penult_output_name,
            'preprocessing_version': PREPROCESSING_VERSION,
        }

    def detect_faces(self, image_rgb: np.ndarray | Image.Image) -> list[dict[str, Any]]:
        if isinstance(image_rgb, Image.Image):
            rgb = np.asarray(image_rgb.convert('RGB'))
        else:
            rgb = np.asarray(image_rgb)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError('Expected RGB image [H, W, 3]')
        bgr = rgb[:, :, ::-1].copy()
        boxes, landmarks = self.detector.detect(bgr)
        results = []
        for box, lmk in zip(boxes, landmarks):
            results.append({
                'box': [float(v) for v in box[:4].tolist()],
                'score': float(box[4]),
                'landmarks5': np.asarray(lmk, dtype=np.float32),
            })
        return results

    def encode_aligned_bgr_with_norm(self, aligned_bgr_112: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Run frozen GlintR100 on 112x112 aligned BGR crop -> (global_id[512], local[49, 512], pre_l2_norm)."""
        if aligned_bgr_112.shape != (112, 112, 3):
            raise ValueError(f'Aligned face must be (112, 112, 3), got {aligned_bgr_112.shape}')
        rgb = aligned_bgr_112[:, :, ::-1].astype(np.float32)
        blob = ((rgb - 127.5) / 127.5).transpose(2, 0, 1)[None]
        global_raw, penult_raw = self.rec_session.run(
            [self.global_output_name, self.penult_output_name],
            {self.rec_input_name: blob},
        )
        global_vec_raw = global_raw[0].astype(np.float32)
        raw_norm = float(np.linalg.norm(global_vec_raw))
        global_vec = global_vec_raw / max(raw_norm, 1e-6)
        local_map = penult_raw[0].reshape(512, -1).T.astype(np.float32)  # [49, 512]
        norms = np.linalg.norm(local_map, axis=-1, keepdims=True)
        local_map = local_map / np.maximum(norms, 1e-6)
        return global_vec, local_map, raw_norm

    def encode_aligned_bgr(self, aligned_bgr_112: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        global_vec, local_map, _ = self.encode_aligned_bgr_with_norm(aligned_bgr_112)
        return global_vec, local_map

    def encode_persons_from_source(
        self,
        image_rgb: np.ndarray | Image.Image,
        *,
        person_boxes_px: Sequence[tuple[float, float, float, float] | None],
        single_person_scene: bool = False,
        detections: list[dict[str, Any]] | None = None,
        quality_mode: str | None = None,
    ) -> list[dict[str, Any]]:
        """Jointly match and encode all active persons within ONE Source image (one-to-one)."""
        rgb = np.asarray(image_rgb.convert('RGB')) if isinstance(image_rgb, Image.Image) else np.asarray(image_rgb)
        bgr = rgb[:, :, ::-1].copy()
        dets = self.detect_faces(rgb) if detections is None else detections
        assignments = assign_person_bound_detections(
            dets,
            person_boxes_px=person_boxes_px,
            single_person_scene=single_person_scene,
            min_score=self.min_det_score,
        )
        outputs = []
        active_q_mode = self.quality_mode if quality_mode is None else quality_mode
        for match in assignments:
            match_meta = {
                'status': match['status'],
                'detection_index': match['detection_index'],
                'matching_confidence': match['matching_confidence'],
                'iou': match['iou'],
                'center_distance': match['center_distance'],
                'reason': match['reason'],
            }
            if not match['matched'] or match['detection'] is None:
                outputs.append({
                    'valid': False,
                    'quality': 0.0,
                    'quality_breakdown': None,
                    'matching': match_meta,
                    'global_id': np.zeros((512,), dtype=np.float32),
                    'local_features': np.zeros((49, 512), dtype=np.float32),
                    'reason': match['reason'],
                })
                continue
            det = match['detection']
            aligned = self.face_align.norm_crop(bgr, landmark=det['landmarks5'], image_size=112)
            global_id, local_feats, raw_norm = self.encode_aligned_bgr_with_norm(aligned)
            q_break = self.quality_estimator.estimate(
                detection_confidence=float(det['score']),
                face_box_px=tuple(float(v) for v in det['box'][:4]),
                aligned_bgr_112=aligned,
                landmarks5=det.get('landmarks5'),
                raw_embedding_norm=raw_norm,
                matching_confidence=float(match['matching_confidence']),
                mode=active_q_mode,
            )
            outputs.append({
                'valid': True,
                'quality': float(q_break.final_quality),
                'quality_breakdown': q_break.to_dict(),
                'matching': match_meta,
                'global_id': global_id,
                'local_features': local_feats,
                'reason': 'ok',
            })
        return outputs

    def encode_person_from_source(
        self,
        image_rgb: np.ndarray | Image.Image,
        *,
        person_box_px: tuple[float, float, float, float] | None,
        single_person_scene: bool = False,
        detections: list[dict[str, Any]] | None = None,
        quality_mode: str | None = None,
    ) -> dict[str, Any]:
        """Single-person convenience wrapper backed by encode_persons_from_source."""
        return self.encode_persons_from_source(
            image_rgb,
            person_boxes_px=[person_box_px],
            single_person_scene=single_person_scene,
            detections=detections,
            quality_mode=quality_mode,
        )[0]

    def encode_batch(
        self,
        source_images: list[list[np.ndarray | Image.Image | None]],
        person_boxes_px: list[list[tuple[float, float, float, float] | None]],
        person_ids: tuple[tuple[str | None, ...], ...],
        source_sha256s: tuple[tuple[str | None, ...], ...],
        *,
        quality_mode: str | None = None,
    ) -> SourceFaceFeatures:
        """Encode a batch [B, P] of Source person faces using joint matching per shared Source image."""
        b = len(source_images)
        p = len(source_images[0]) if b else 0
        g_arr = np.zeros((b, p, 512), dtype=np.float32)
        l_arr = np.zeros((b, p, 49, 512), dtype=np.float32)
        v_arr = np.zeros((b, p), dtype=bool)
        q_arr = np.zeros((b, p), dtype=np.float32)
        metas = []
        base_prov = self.provenance()
        for row in range(b):
            reasons = ['inactive_person'] * p
            matching_rows: list[dict[str, Any] | None] = [None] * p
            quality_rows: list[dict[str, Any] | None] = [None] * p
            # Group active slots by identical Source image so shared-source persons match jointly!
            groups: dict[int, list[int]] = {}
            group_imgs: dict[int, np.ndarray | Image.Image] = {}
            for slot in range(p):
                img = source_images[row][slot]
                pid = person_ids[row][slot]
                if img is None or pid is None:
                    continue
                key = id(img)
                groups.setdefault(key, []).append(slot)
                group_imgs[key] = img
            for key, slots in groups.items():
                img = group_imgs[key]
                boxes = [person_boxes_px[row][s] for s in slots]
                encoded = self.encode_persons_from_source(
                    img,
                    person_boxes_px=boxes,
                    single_person_scene=(len(slots) == 1),
                    quality_mode=quality_mode,
                )
                for s, res in zip(slots, encoded):
                    v_arr[row, s] = res['valid']
                    q_arr[row, s] = res['quality']
                    g_arr[row, s] = res['global_id']
                    l_arr[row, s] = res['local_features']
                    reasons[s] = res['reason']
                    matching_rows[s] = res['matching']
                    quality_rows[s] = res['quality_breakdown']
            metas.append({
                **base_prov,
                'person_status': reasons,
                'person_matching': matching_rows,
                'person_quality': quality_rows,
            })
        return SourceFaceFeatures(
            global_id=torch.from_numpy(g_arr),
            local_features=torch.from_numpy(l_arr),
            valid=torch.from_numpy(v_arr),
            quality=torch.from_numpy(q_arr),
            person_ids=person_ids,
            source_sha256s=source_sha256s,
            metadata=tuple(metas),
        ).validate()


class FaceIDFeatureCache:
    """Offline V2 cache for frozen Source identity features with strict joint-matching provenance.

    Cache key binds: schema(v2), source_sha256, person_id, source_person_index, roi_fingerprint,
    matching_version, detector_config_sha256, backbone_sha256, preprocessing_version, quality_mode.
    Old V1 caches or mismatched ROI/matching/detector configs never bypass new binding logic.
    """

    def __init__(self, cache_dir: str | Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def cache_key(
        *,
        source_sha256: str,
        person_id: str,
        backbone_sha256: str,
        preprocessing_version: str = PREPROCESSING_VERSION,
        source_person_index: int = 0,
        roi_fingerprint_val: str = 'none',
        matching_version: str = MATCHING_VERSION,
        detector_config_sha256: str = '',
        quality_mode: str = 'detector_only',
    ) -> str:
        raw = '|'.join((
            FACEID_CACHE_SCHEMA,
            str(source_sha256),
            str(person_id),
            str(int(source_person_index)),
            str(roi_fingerprint_val),
            str(matching_version),
            str(detector_config_sha256),
            str(backbone_sha256),
            str(preprocessing_version),
            str(quality_mode),
        ))
        return hashlib.sha256(raw.encode('utf-8')).hexdigest()

    def path_for(self, **kwargs) -> Path:
        return self.cache_dir / f"{self.cache_key(**kwargs)}.pt"

    def save(
        self,
        *,
        source_sha256: str,
        person_id: str,
        provenance: dict[str, Any],
        result: dict[str, Any],
        source_person_index: int = 0,
        roi_fingerprint_val: str = 'none',
    ) -> Path:
        matching_ver = str(provenance.get('matching_version', MATCHING_VERSION))
        det_cfg_sha = str(provenance.get('detector_config_sha256', ''))
        q_mode = str(provenance.get('quality_mode', 'detector_only'))
        path = self.path_for(
            source_sha256=source_sha256,
            person_id=person_id,
            backbone_sha256=provenance['backbone_sha256'],
            preprocessing_version=provenance['preprocessing_version'],
            source_person_index=source_person_index,
            roi_fingerprint_val=roi_fingerprint_val,
            matching_version=matching_ver,
            detector_config_sha256=det_cfg_sha,
            quality_mode=q_mode,
        )
        payload = {
            'schema': FACEID_CACHE_SCHEMA,
            'source_sha256': source_sha256,
            'person_id': person_id,
            'source_person_index': int(source_person_index),
            'roi_fingerprint': str(roi_fingerprint_val),
            'matching_version': matching_ver,
            'detector_config_sha256': det_cfg_sha,
            'quality_mode': q_mode,
            'provenance': dict(provenance),
            'valid': bool(result['valid']),
            'quality': float(result['quality']),
            'quality_breakdown': result.get('quality_breakdown'),
            'matching': result.get('matching'),
            'global_id': torch.as_tensor(result['global_id'], dtype=torch.float32).cpu(),
            'local_features': torch.as_tensor(result['local_features'], dtype=torch.float32).cpu(),
            'reason': str(result.get('reason', 'ok')),
        }
        torch.save(payload, path)
        return path

    def load(
        self,
        *,
        source_sha256: str,
        person_id: str,
        backbone_sha256: str,
        preprocessing_version: str = PREPROCESSING_VERSION,
        source_person_index: int = 0,
        roi_fingerprint_val: str = 'none',
        matching_version: str = MATCHING_VERSION,
        detector_config_sha256: str = '',
        quality_mode: str = 'detector_only',
    ) -> dict[str, Any] | None:
        path = self.path_for(
            source_sha256=source_sha256,
            person_id=person_id,
            backbone_sha256=backbone_sha256,
            preprocessing_version=preprocessing_version,
            source_person_index=source_person_index,
            roi_fingerprint_val=roi_fingerprint_val,
            matching_version=matching_version,
            detector_config_sha256=detector_config_sha256,
            quality_mode=quality_mode,
        )
        if not path.is_file():
            return None
        payload = torch.load(path, map_location='cpu', weights_only=True)
        prov = payload.get('provenance', {})
        if (
            payload.get('schema') != FACEID_CACHE_SCHEMA
            or payload.get('source_sha256') != source_sha256
            or payload.get('person_id') != person_id
            or int(payload.get('source_person_index', -1)) != int(source_person_index)
            or payload.get('roi_fingerprint') != str(roi_fingerprint_val)
            or payload.get('matching_version') != str(matching_version)
            or payload.get('detector_config_sha256') != str(detector_config_sha256)
            or payload.get('quality_mode') != str(quality_mode)
            or prov.get('backbone_sha256') != backbone_sha256
            or prov.get('preprocessing_version') != preprocessing_version
        ):
            raise ValueError(f'FaceID V2 cache provenance mismatch: {path}')
        return payload
