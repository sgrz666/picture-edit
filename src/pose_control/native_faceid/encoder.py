"""Frozen Multi-level Source Identity Encoder with person-bound detection and feature caching."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch

from .contracts import FACEID_CACHE_SCHEMA, SourceFaceFeatures

PREPROCESSING_VERSION = 'antelopev2_normcrop_112_rgb_pm1_v1'
DEFAULT_BACKBONE_NAME = 'antelopev2_glintr100_r100'
DEFAULT_DETECTOR_NAME = 'antelopev2_scrfd_10g_bnkps'


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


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


def _box_center_in(det_box: tuple[float, float, float, float], roi_box: tuple[float, float, float, float], margin: float = 0.25) -> bool:
    cx = 0.5 * (det_box[0] + det_box[2])
    cy = 0.5 * (det_box[1] + det_box[3])
    rw = max(roi_box[2] - roi_box[0], 1.0)
    rh = max(roi_box[3] - roi_box[1], 1.0)
    return (roi_box[0] - margin * rw <= cx <= roi_box[2] + margin * rw) and (roi_box[1] - margin * rh <= cy <= roi_box[3] + margin * rh)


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


def select_person_bound_detection(
    detections: list[dict[str, Any]],
    *,
    person_box_px: tuple[float, float, float, float] | None,
    single_person_scene: bool = False,
    min_iou: float = 0.15,
    min_score: float = 0.25,
) -> dict[str, Any] | None:
    """Strictly bind a detected face to one person's Source ROI.

    Never defaults to the largest face in dual-person scenes, and never falls back
    to another person's face when detection fails.
    """
    candidates = [d for d in detections if float(d.get('score', 0.0)) >= min_score]
    if not candidates:
        return None
    if person_box_px is None:
        if not single_person_scene:
            raise ValueError('Dual-person face binding requires explicit per-person Source ROI/box; largest-face fallback is forbidden')
        if len(candidates) != 1:
            # In a single-person scene with multiple detections, require explicit ROI rather than guessing.
            return None
        return candidates[0]

    best, best_rank = None, -1.0
    for det in candidates:
        box = tuple(float(v) for v in det['box'][:4])
        iou = _box_iou(box, person_box_px)
        inside = _box_center_in(box, person_box_px)
        if iou >= min_iou or (inside and iou > 0.02):
            rank = iou + 0.1 * float(det['score'])
            if rank > best_rank:
                best_rank = rank
                best = det
    return best


class FrozenMultiLevelFaceIDEncoder:
    """Frozen AntelopeV2 SCRFD-10G + GlintR100 encoder producing Global (512) + Penultimate (49x512) ID features."""

    def __init__(
        self,
        antelope_dir: str | Path,
        *,
        providers: tuple[str, ...] = ('CPUExecutionProvider',),
        det_input_size: tuple[int, int] = (640, 640),
        min_det_score: float = 0.25,
    ):
        import onnxruntime as ort
        from insightface import model_zoo
        from insightface.utils import face_align

        self.antelope_dir = Path(antelope_dir)
        self.det_path = self.antelope_dir / 'scrfd_10g_bnkps.onnx'
        self.rec_path = self.antelope_dir / 'glintr100.onnx'
        if not self.det_path.is_file() or not self.rec_path.is_file():
            raise FileNotFoundError(f'Missing AntelopeV2 ONNX files in {self.antelope_dir}')

        self.detector_sha256 = _sha256_file(self.det_path)
        self.backbone_sha256 = _sha256_file(self.rec_path)
        self.min_det_score = float(min_det_score)
        self.face_align = face_align

        self.detector = model_zoo.get_model(str(self.det_path), providers=list(providers))
        self.detector.prepare(ctx_id=-1 if 'CPUExecutionProvider' in providers and providers[0] == 'CPUExecutionProvider' else 0,
                              input_size=det_input_size)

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

    def encode_aligned_bgr(self, aligned_bgr_112: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run frozen GlintR100 on 112x112 aligned BGR crop -> (global_id[512], local_tokens[49, 512])."""
        if aligned_bgr_112.shape != (112, 112, 3):
            raise ValueError(f'Aligned face must be (112, 112, 3), got {aligned_bgr_112.shape}')
        # Exact ArcFace/InsightFace GlintR100 contract: RGB in [-1, 1], NCHW float32.
        rgb = aligned_bgr_112[:, :, ::-1].astype(np.float32)
        blob = ((rgb - 127.5) / 127.5).transpose(2, 0, 1)[None]
        global_raw, penult_raw = self.rec_session.run(
            [self.global_output_name, self.penult_output_name],
            {self.rec_input_name: blob},
        )
        global_vec = global_raw[0].astype(np.float32)
        global_vec = global_vec / max(float(np.linalg.norm(global_vec)), 1e-6)
        # Penultimate map: [1, 512, 7, 7] -> [49, 512], per-token L2 normalized for stable cross-attention scale.
        local_map = penult_raw[0].reshape(512, -1).T.astype(np.float32)  # [49, 512]
        norms = np.linalg.norm(local_map, axis=-1, keepdims=True)
        local_map = local_map / np.maximum(norms, 1e-6)
        return global_vec, local_map

    def encode_person_from_source(
        self,
        image_rgb: np.ndarray | Image.Image,
        *,
        person_box_px: tuple[float, float, float, float] | None,
        single_person_scene: bool = False,
        detections: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Extract person-bound Global + Penultimate ID features from Source RGB only."""
        rgb = np.asarray(image_rgb.convert('RGB')) if isinstance(image_rgb, Image.Image) else np.asarray(image_rgb)
        bgr = rgb[:, :, ::-1].copy()
        dets = self.detect_faces(rgb) if detections is None else detections
        matched = select_person_bound_detection(
            dets,
            person_box_px=person_box_px,
            single_person_scene=single_person_scene,
            min_score=self.min_det_score,
        )
        if matched is None:
            return {
                'valid': False,
                'quality': 0.0,
                'global_id': np.zeros((512,), dtype=np.float32),
                'local_features': np.zeros((49, 512), dtype=np.float32),
                'reason': 'face_not_detected_in_person_roi',
            }
        # Source 5-point landmarks are strictly used for alignment preprocessing only.
        aligned = self.face_align.norm_crop(bgr, landmark=matched['landmarks5'], image_size=112)
        global_id, local_feats = self.encode_aligned_bgr(aligned)
        score = float(np.clip(matched['score'], 0.0, 1.0))
        return {
            'valid': True,
            'quality': score,
            'global_id': global_id,
            'local_features': local_feats,
            'reason': 'ok',
        }

    def encode_batch(
        self,
        source_images: list[list[np.ndarray | Image.Image | None]],
        person_boxes_px: list[list[tuple[float, float, float, float] | None]],
        person_ids: tuple[tuple[str | None, ...], ...],
        source_sha256s: tuple[tuple[str | None, ...], ...],
    ) -> SourceFaceFeatures:
        """Encode a batch [B, P] of Source person faces strictly without cross-person substitution."""
        b = len(source_images)
        p = len(source_images[0]) if b else 0
        g_arr = np.zeros((b, p, 512), dtype=np.float32)
        l_arr = np.zeros((b, p, 49, 512), dtype=np.float32)
        v_arr = np.zeros((b, p), dtype=bool)
        q_arr = np.zeros((b, p), dtype=np.float32)
        metas = []
        base_prov = self.provenance()
        for row in range(b):
            active_count = sum(1 for pid in person_ids[row] if pid is not None)
            det_cache: dict[int, list[dict[str, Any]]] = {}
            reasons = []
            for slot in range(p):
                img = source_images[row][slot]
                pid = person_ids[row][slot]
                if img is None or pid is None:
                    reasons.append('inactive_person')
                    continue
                img_key = id(img)
                if img_key not in det_cache:
                    det_cache[img_key] = self.detect_faces(img)
                res = self.encode_person_from_source(
                    img,
                    person_box_px=person_boxes_px[row][slot],
                    single_person_scene=(active_count == 1),
                    detections=det_cache[img_key],
                )
                v_arr[row, slot] = res['valid']
                q_arr[row, slot] = res['quality']
                g_arr[row, slot] = res['global_id']
                l_arr[row, slot] = res['local_features']
                reasons.append(res['reason'])
            metas.append({**base_prov, 'person_status': reasons})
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
    """Offline cache for frozen Source identity features with strict SHA256 provenance checks."""

    def __init__(self, cache_dir: str | Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def cache_key(*, source_sha256: str, person_id: str, backbone_sha256: str, preprocessing_version: str = PREPROCESSING_VERSION) -> str:
        raw = f'{FACEID_CACHE_SCHEMA}|{source_sha256}|{person_id}|{backbone_sha256}|{preprocessing_version}'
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
    ) -> Path:
        path = self.path_for(
            source_sha256=source_sha256,
            person_id=person_id,
            backbone_sha256=provenance['backbone_sha256'],
            preprocessing_version=provenance['preprocessing_version'],
        )
        payload = {
            'schema': FACEID_CACHE_SCHEMA,
            'source_sha256': source_sha256,
            'person_id': person_id,
            'provenance': dict(provenance),
            'valid': bool(result['valid']),
            'quality': float(result['quality']),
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
    ) -> dict[str, Any] | None:
        path = self.path_for(
            source_sha256=source_sha256,
            person_id=person_id,
            backbone_sha256=backbone_sha256,
            preprocessing_version=preprocessing_version,
        )
        if not path.is_file():
            return None
        payload = torch.load(path, map_location='cpu', weights_only=True)
        prov = payload.get('provenance', {})
        if (
            payload.get('schema') != FACEID_CACHE_SCHEMA
            or payload.get('source_sha256') != source_sha256
            or payload.get('person_id') != person_id
            or prov.get('backbone_sha256') != backbone_sha256
            or prov.get('preprocessing_version') != preprocessing_version
        ):
            raise ValueError(f'FaceID cache provenance mismatch: {path}')
        return payload
