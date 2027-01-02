#!/usr/bin/env python3
"""SDPose-standardized unified single+dual photo feature extractor for XHS batches.

Reads a frozen inventory JSON manifest and extracts content-addressed per-image
features into ``<cache-dir>/<model_sha>/<image_sha>.npz`` (``allow_pickle=False``).

Strict backend rules:
- Pose estimation uses ONLY ``src/evaluation/sdpose.py`` (SDPose-Wholebody + YOLO11x,
  geometry 134 -> COCO-17, ``score_threshold=0.30``, deterministic seed 42).
  KeypointRCNN and DWPose are NEVER used.
- Face detection/recognition uses InsightFace ``buffalo_l`` on CPUExecutionProvider
  (``intra_op=3, inter_op=1, allow_spinning=0, det_size=(640, 640)``).
- Foreground mask uses DeepLabV3-MobileNetV3-Large at 520px (ellipse dilation k=11).
- Background embedding uses local DINOv2 ``dinov2_vits14`` over non-person patches.

Pure geometric/image helpers are kept importable without GPU/torch dependencies so
downstream mining and offline unit tests can share exact math cleanly.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = 250_000_000


def _resolve_repo_root() -> Path:
    env = os.environ.get("PIC_EDIT_REPO")
    if env and Path(env).is_dir():
        return Path(env)
    cand = Path(__file__).resolve().parents[3]
    if (cand / "src" / "evaluation" / "sdpose.py").is_file():
        return cand
    sg_repo = Path("/home/shangguanrz/project/pic-edit")
    if (sg_repo / "src" / "evaluation" / "sdpose.py").is_file():
        return sg_repo
    return cand


REPO_ROOT = _resolve_repo_root()
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PERSON_CLASS = 15  # COCO person class in DeepLabV3
FEATURE_SCHEMA = "xhs_sdpose_single_dual_v1"
DEFAULT_MIN_FREE_GIB = 10.0


# ---------------------------------------------------------------------------
# Hashing, canonical signatures, atomic IO, and cache readback
# ---------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_signature(obj: Any) -> str:
    encoded = json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json_atomic(path: Path | str, obj: Any, *, overwrite: bool = False) -> None:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite and dst.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {dst}")
    payload = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    tmp = dst.parent / f".tmp_{dst.name}_{os.getpid()}"
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        if overwrite:
            os.replace(tmp, dst)
        else:
            try:
                os.link(tmp, dst)
                tmp.unlink()
            except FileExistsError:
                tmp.unlink(missing_ok=True)
                raise
            except OSError:
                if dst.exists():
                    tmp.unlink(missing_ok=True)
                    raise FileExistsError(f"Refusing to overwrite existing file: {dst}")
                os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def read_feature(path: Path | str, image_sha: str, model_sha: str) -> dict[str, Any]:
    """Load and verify a cached feature NPZ (binding + finiteness + no pickle)."""
    with np.load(path, allow_pickle=False) as data:
        rec: dict[str, Any] = {k: (a.item() if a.ndim == 0 else a) for k, a in data.items()}
    if rec.get("image_sha") != image_sha or rec.get("model_sha") != model_sha:
        raise ValueError(
            f"Feature binding mismatch for {path}: expected ({image_sha}, {model_sha}), "
            f"got ({rec.get('image_sha')}, {rec.get('model_sha')})"
        )
    for k, v in rec.items():
        if isinstance(v, (str, bytes)):
            continue
        arr = np.asarray(v)
        if arr.dtype.kind in ("U", "S"):
            continue
        if arr.dtype.kind == "O":
            raise ValueError(f"Object dtype disallowed in feature cache key {k!r}")
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in feature cache key {k!r} of {path}")
    return rec


def save_feature_atomic(
    cache_file: Path,
    *,
    image_sha: str,
    model_sha: str,
    result: dict[str, Any],
    rank: int = 0,
) -> dict[str, Any]:
    """Atomically write compressed NPZ inside cache dir, readback-verify, and publish."""
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    for k, v in result.items():
        if v is None:
            raise ValueError(f"Cannot store None in NPZ feature cache (key={k!r})")
    tmp = cache_file.parent / f".tmp_{image_sha}_{os.getpid()}_{rank}.npz"
    try:
        with tmp.open("wb") as f:
            np.savez_compressed(f, model_sha=model_sha, image_sha=image_sha, **result)
            f.flush()
            os.fsync(f.fileno())
        verified = read_feature(tmp, image_sha, model_sha)
        try:
            os.link(tmp, cache_file)
            tmp.unlink()
        except FileExistsError:
            tmp.unlink(missing_ok=True)
            verified = read_feature(cache_file, image_sha, model_sha)
        except OSError:
            os.replace(tmp, cache_file)
            verified = read_feature(cache_file, image_sha, model_sha)
        return verified
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Pure image, color, mask, face, and pose math (no GPU / torch imports)
# ---------------------------------------------------------------------------

def is_ui_screenshot(arr: np.ndarray) -> bool:
    """Detect top pure-white UI bars or tall dark-top mobile phone screenshots.

    Matches V12 ``two_man_pair_mine.is_ui_screenshot`` (superset of
    ``export_clean_pairs.is_ui_screenshot``).
    """
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected HxWx3 RGB array, got shape {arr.shape}")
    h, w = arr.shape[:2]
    top6 = arr[: max(1, int(h * 0.06)), :, :3]
    white_bar = float((top6.min(axis=2) >= 252).mean()) >= 0.72
    dark_phone_bar = float((top6.max(axis=2) <= 25).mean()) >= 0.70 and h > w * 1.85
    return bool(white_bar or dark_phone_bar)


def laplacian_sharpness(arr_rgb: np.ndarray, long_edge: int = 640) -> float:
    """Laplacian variance on grayscale image scaled to ``long_edge`` pixels."""
    h, w = arr_rgb.shape[:2]
    gray = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2GRAY)
    scale = float(long_edge) / float(max(w, h))
    resized = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))))
    return float(cv2.Laplacian(resized, cv2.CV_64F).var())


def background_image(pil: Image.Image, mask: np.ndarray, work: int = 512) -> tuple[Image.Image, np.ndarray]:
    """Inpaint person pixels using TELEA at ``work`` resolution; returns ``(bg_pil, mask_small_bool)``."""
    small = pil.convert("RGB").resize((work, work))
    arr = np.asarray(small)
    ms = cv2.resize(mask.astype(np.uint8), (work, work), interpolation=cv2.INTER_NEAREST)
    filled = cv2.inpaint(arr, ms * 255, 3, cv2.INPAINT_TELEA)
    return Image.fromarray(filled), ms.astype(bool)


def hsv_hist_from_mask(arr_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute normalized 32x32 HSV (H-S) histogram over ``mask == True`` pixels."""
    hsv = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2HSV)
    ms = cv2.resize(
        mask.astype(np.uint8),
        (arr_rgb.shape[1], arr_rgb.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    px = hsv[ms]
    if len(px) < 64:
        return np.zeros((32, 32), dtype=np.float32)
    hist, _, _ = np.histogram2d(
        px[:, 0].astype(np.float32),
        px[:, 1].astype(np.float32),
        bins=[32, 32],
        range=[[0, 180], [0, 256]],
    )
    hist = hist.astype(np.float32)
    s = float(hist.sum())
    return hist / s if s > 0.0 else hist


def bg_color_hist(bg_pil: Image.Image, bg_mask_small: np.ndarray) -> np.ndarray:
    """Compute normalized 32x32 HSV (H-S) histogram over non-person background pixels."""
    arr = np.asarray(bg_pil.convert("RGB"))
    ms = cv2.resize(
        bg_mask_small.astype(np.uint8),
        (arr.shape[1], arr.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    return hsv_hist_from_mask(arr, ~ms)


def hist_similarity(h1: np.ndarray, h2: np.ndarray) -> float:
    """Bhattacharyya coefficient between two normalized histograms."""
    return float(np.sum(np.sqrt(np.maximum(0.0, np.asarray(h1, dtype=np.float64) * np.asarray(h2, dtype=np.float64)))))


def mask_iou(m1: np.ndarray, m2: np.ndarray, size: int = 256) -> float:
    """Binary IoU between two foreground masks evaluated at ``size x size``."""
    a = cv2.resize(m1.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST).astype(bool)
    b = cv2.resize(m2.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST).astype(bool)
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return float(inter / union) if union else 0.0


def pose_vec(kp: np.ndarray | None) -> tuple[np.ndarray, np.ndarray] | None:
    """Torso-normalized COCO-17 pose vector; col 2 must be visibility (0/1 or >0.5)."""
    if kp is None:
        return None
    arr = np.asarray(kp, dtype=np.float64)
    if arr.shape != (17, 3):
        return None
    vis = arr[:, 2] > 0.5
    torso_idx = [5, 6, 11, 12]
    if not all(bool(vis[i]) for i in torso_idx):
        return None
    center = arr[torso_idx, :2].mean(0)
    ms = arr[[5, 6], :2].mean(0)
    mh = arr[[11, 12], :2].mean(0)
    scale = float(np.linalg.norm(ms - mh))
    if scale < 8.0:
        return None
    vec = (arr[:, :2] - center) / scale
    return vec, vis


def pose_diff(k1: np.ndarray | None, k2: np.ndarray | None) -> float | None:
    """Mean L2 distance across >=6 jointly visible non-torso COCO-17 keypoints."""
    a, b = pose_vec(k1), pose_vec(k2)
    if a is None or b is None:
        return None
    v1, m1 = a
    v2, m2 = b
    joint = (m1 & m2).copy()
    joint[[5, 6, 11, 12]] = False
    if int(joint.sum()) < 6:
        return None
    return float(np.linalg.norm(v1[joint] - v2[joint], axis=1).mean())


def match_two_faces(embs_a: np.ndarray, embs_b: np.ndarray) -> tuple[float, float, tuple[int, int]]:
    """Optimal 2x2 face pairing maximizing min similarity; returns ``(face_min, face_mean, perm)``."""
    s00 = float(np.dot(embs_a[0], embs_b[0]))
    s11 = float(np.dot(embs_a[1], embs_b[1]))
    s01 = float(np.dot(embs_a[0], embs_b[1]))
    s10 = float(np.dot(embs_a[1], embs_b[0]))
    if min(s00, s11) >= min(s01, s10):
        return min(s00, s11), 0.5 * (s00 + s11), (0, 1)
    return min(s01, s10), 0.5 * (s01 + s10), (1, 0)


def pose_array_single(
    sdpose_mod: Any,
    person: dict[str, Any],
    w: int,
    h: int,
) -> np.ndarray | None:
    """Map one SDPose geometry-134 person to ``(1, 17, 3)`` with boolean ``valid`` in col 2."""
    points, scores = sdpose_mod.coco17(person)
    valid = sdpose_mod.valid_joints(points, scores, w, h)
    if not bool(valid[:5].any()):
        return None
    # Column 2 stores boolean validity (0.0/1.0) so pose_vec does not silently apply 0.50 to raw scores.
    kp = np.column_stack((np.where(valid[:, None], points, 0.0), valid.astype(np.float32)))
    return kp[None, :, :].astype(np.float32)


def pose_array_dual(
    sdpose_mod: Any,
    people: list[dict[str, Any]],
    face_centers: list[np.ndarray],
    w: int,
    h: int,
) -> np.ndarray | None:
    """Match 2 SDPose people to 2 face centers via min head distance; returns ``(2, 17, 3)``."""
    if len(people) != 2 or len(face_centers) != 2:
        return None
    heads: list[np.ndarray] = []
    keypoints: list[np.ndarray] = []
    for p in people:
        points, scores = sdpose_mod.coco17(p)
        valid = sdpose_mod.valid_joints(points, scores, w, h)
        if not bool(valid[:5].any()):
            return None
        heads.append(np.asarray(points[:5][valid[:5]], dtype=np.float64).mean(0))
        keypoints.append(
            np.column_stack((np.where(valid[:, None], points, 0.0), valid.astype(np.float32)))
        )
    centers_arr = np.asarray(face_centers, dtype=np.float64)
    heads_arr = np.asarray(heads, dtype=np.float64)
    costs = np.linalg.norm(centers_arr[:, None, :] - heads_arr[None, :, :], axis=2)
    if float(costs[0, 0] + costs[1, 1]) > float(costs[0, 1] + costs[1, 0]):
        keypoints.reverse()
    return np.asarray(keypoints, dtype=np.float32)


# ---------------------------------------------------------------------------
# GPU / Model runtime & identity binding
# ---------------------------------------------------------------------------

def _default_model_paths() -> dict[str, Path]:
    torch_home = Path(os.environ.get("TORCH_HOME", str(Path.home() / ".cache" / "torch")))
    hub = torch_home / "hub"
    insight_home = Path(os.environ.get("INSIGHTFACE_HOME", str(Path.home() / ".cache" / "insightface")))
    faces = insight_home / "models" / "buffalo_l"
    return {
        "hub": hub,
        "dino_dir": hub / "facebookresearch_dinov2_main",
        "faces_dir": faces,
        "det_10g": faces / "det_10g.onnx",
        "w600k_r50": faces / "w600k_r50.onnx",
        "dinov2_ckpt": hub / "checkpoints" / "dinov2_vits14_pretrain.pth",
        "deeplab_ckpt": hub / "checkpoints" / "deeplabv3_mobilenet_v3_large-fc3c493d.pth",
        "sdpose_py": REPO_ROOT / "src" / "evaluation" / "sdpose.py",
        "geometry_py": REPO_ROOT / "src" / "pose_edit" / "geometry.py",
        "extract_py": Path(__file__).resolve(),
    }


def build_model_identity(sdpose_mod: Any) -> dict[str, Any]:
    """Build deterministic metadata binding SDPose, InsightFace, DINOv2, DeepLab, code, and packages."""
    import PIL
    import insightface
    import onnxruntime
    import torch
    import torchvision
    import ultralytics

    paths = _default_model_paths()
    pinned_keys = (
        "det_10g",
        "w600k_r50",
        "dinov2_ckpt",
        "deeplab_ckpt",
        "sdpose_py",
        "geometry_py",
        "extract_py",
    )
    pinned_files: dict[str, str] = {}
    for k in pinned_keys:
        p = paths[k]
        if not p.is_file():
            raise FileNotFoundError(f"Required pinned model/code file missing ({k}): {p}")
        pinned_files[str(p.resolve())] = sha256_file(p)

    dino_dir = paths["dino_dir"]
    if not dino_dir.is_dir():
        raise FileNotFoundError(f"Local DINOv2 hub repo missing: {dino_dir}")
    dino_code = {
        str(p.relative_to(dino_dir).as_posix()): sha256_file(p)
        for p in sorted(dino_dir.rglob("*.py"))
        if p.is_file()
    }

    pose_id = sdpose_mod.scoring_identity()
    return {
        "schema": FEATURE_SCHEMA,
        "pose_backend": "sdpose",
        "pose_identity": pose_id,
        "order": "geometry->coco17",
        "score_threshold": float(getattr(sdpose_mod, "DEFAULT_SCORE_THRESHOLD", 0.30)),
        "face_provider": "CPUExecutionProvider",
        "face_det_size": [640, 640],
        "pinned_files": pinned_files,
        "dino_repo_py": dino_code,
        "packages": {
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "onnxruntime": onnxruntime.__version__,
            "insightface": insightface.__version__,
            "PIL": PIL.__version__,
            "ultralytics": ultralytics.__version__,
            "cv2": cv2.__version__,
            "numpy": np.__version__,
        },
    }


class FeatureModels:
    """Lazy-loaded model bundle for GPU/CPU feature extraction."""

    def __init__(self, sdpose_mod: Any, *, device: str = "cuda:0", min_free_gib: float = DEFAULT_MIN_FREE_GIB):
        import onnxruntime as ort
        import torch
        import torchvision
        from insightface.app import FaceAnalysis

        paths = _default_model_paths()
        torch_device = torch.device(device)
        if torch_device.type == "cuda":
            free_bytes, _total_bytes = torch.cuda.mem_get_info(torch_device)
            req_bytes = int(min_free_gib * (2**30))
            if free_bytes < req_bytes:
                raise RuntimeError(
                    f"Insufficient free GPU memory on {device}: "
                    f"{free_bytes / 2**30:.2f} GiB < {min_free_gib:.2f} GiB required"
                )

        self.sdpose = sdpose_mod
        self.device = torch_device
        self.sdpose_runtime = sdpose_mod.load_scoring_runtime(device=str(torch_device))
        self.seg_model = (
            torchvision.models.segmentation.deeplabv3_mobilenet_v3_large(
                weights=torchvision.models.segmentation.DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT
            )
            .to(torch_device)
            .eval()
        )
        self.dino_model = (
            torch.hub.load(str(paths["dino_dir"]), "dinov2_vits14", source="local", pretrained=True)
            .to(torch_device)
            .eval()
        )

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 3
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.face_app = FaceAnalysis(
            name="buffalo_l",
            root=str(paths["faces_dir"].parents[1]),
            allowed_modules=["detection", "recognition"],
            providers=["CPUExecutionProvider"],
            sess_options=opts,
        )
        self.face_app.prepare(ctx_id=0, det_size=(640, 640))

    def detect_faces(self, bgr: np.ndarray) -> list[Any]:
        fs = self.face_app.get(bgr)
        fs = [f for f in fs if float(f.det_score) >= 0.50]
        fs.sort(key=lambda f: -float(f.det_score))
        return fs

    def detect_boxes(self, bgr: np.ndarray) -> tuple[int, int]:
        boxes, _scores, raw_n = self.sdpose.detect_boxes(bgr, self.sdpose_runtime)
        return int(len(boxes)), int(raw_n)

    def score_people(self, bgr: np.ndarray) -> tuple[list[dict[str, Any]], int]:
        return self.sdpose.score_people(bgr, self.sdpose_runtime, return_stats=True)

    def person_mask(self, pil: Image.Image, work: int = 520) -> np.ndarray:
        import torch

        w, h = pil.size
        small = pil.convert("RGB").resize((work, work))
        arr = (np.asarray(small, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits = self.seg_model(t)["out"][0]
        lab = logits.argmax(0).cpu().numpy().astype(np.uint8)
        m = (lab == PERSON_CLASS).astype(np.uint8)
        k = max(3, int(work * 0.02) | 1)  # 11 at work=520
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        return m.astype(bool)

    def bg_embedding(self, bg_pil: Image.Image, bg_mask_small: np.ndarray, grid: int = 16) -> np.ndarray:
        import torch
        import torchvision

        t = torchvision.transforms.functional.to_tensor(bg_pil.convert("RGB").resize((224, 224)))
        t = torchvision.transforms.functional.normalize(t, IMAGENET_MEAN.tolist(), IMAGENET_STD.tolist())
        with torch.inference_mode():
            feats = self.dino_model.forward_features(t.unsqueeze(0).to(self.device))
        patches = feats["x_norm_patchtokens"][0].cpu().numpy()
        pm = cv2.resize(bg_mask_small.astype(np.uint8), (grid, grid), interpolation=cv2.INTER_AREA)
        keep = pm.reshape(-1) < 0.3
        if int(keep.sum()) < 8:
            keep = np.ones_like(keep)
        v = patches[keep].mean(0)
        return (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)


def resolve_image_path(row: dict[str, Any], manifest_root: str | None = None) -> Path:
    if row.get("abs_path"):
        return Path(row["abs_path"])
    if manifest_root and row.get("rel"):
        return Path(manifest_root) / row["rel"]
    raise ValueError(f"Cannot resolve image path from manifest row: {row}")


def extract_one(
    row: dict[str, Any],
    models: FeatureModels,
    *,
    manifest_root: str | None = None,
) -> dict[str, Any]:
    """Extract unified single+dual features for one manifest image row."""
    img_path = resolve_image_path(row, manifest_root)
    raw = img_path.read_bytes()
    actual_sha = sha256_bytes(raw)
    if actual_sha != row["sha"]:
        raise RuntimeError(
            f"Source image SHA256 mismatch for {row.get('rel', img_path)}: "
            f"expected {row['sha']}, got {actual_sha}"
        )

    with Image.open(io.BytesIO(raw)) as im:
        pil = ImageOps.exif_transpose(im).convert("RGB")
    w, h = pil.size
    arr = np.asarray(pil)
    small = np.asarray(pil.resize((16, 16), Image.Resampling.BILINEAR), dtype=np.uint8)
    rec: dict[str, Any] = {
        "width": int(w),
        "height": int(h),
        "small": small,
    }

    if min(w, h) < 320 or is_ui_screenshot(arr):
        rec.update(status="small_or_ui", mode="none")
        return rec

    bgr = np.ascontiguousarray(arr[:, :, ::-1])
    fs50 = models.detect_faces(bgr)
    fs55 = [f for f in fs50 if float(f.det_score) >= 0.55]
    faces_ge50 = len(fs50)
    faces_ge55 = len(fs55)
    faces_ge65 = sum(1 for f in fs50 if float(f.det_score) >= 0.65)

    if fs55:
        face_bboxes = np.stack([np.asarray(f.bbox, dtype=np.float32) for f in fs55])
        face_scores = np.array([float(f.det_score) for f in fs55], dtype=np.float32)
        embs = np.stack([np.asarray(f.normed_embedding, dtype=np.float32) for f in fs55])
    else:
        face_bboxes = np.zeros((0, 4), dtype=np.float32)
        face_scores = np.zeros((0,), dtype=np.float32)
        embs = np.zeros((0, 512), dtype=np.float32)

    rec.update(
        faces=int(faces_ge55),
        faces_ge50=int(faces_ge50),
        faces_ge55=int(faces_ge55),
        faces_ge65=int(faces_ge65),
        face_bboxes=face_bboxes,
        face_scores=face_scores,
        embs=embs,
    )

    if faces_ge55 not in (1, 2):
        rec.update(status="face_count", mode="none")
        return rec

    if hasattr(models, "detect_boxes"):
        pre_fg, pre_raw = models.detect_boxes(bgr)
        if pre_raw != faces_ge55 or pre_fg != faces_ge55:
            rec.update(
                raw_persons_detected=int(pre_raw),
                fg_persons_detected=int(pre_fg),
                status="person_count",
                mode="none",
            )
            return rec

    people, raw_n = models.score_people(bgr)
    raw_persons = int(raw_n)
    fg_persons = int(len(people))
    rec.update(
        raw_persons_detected=raw_persons,
        fg_persons_detected=fg_persons,
    )

    if faces_ge55 == 1 and raw_persons == 1 and fg_persons == 1:
        mode = "single"
        ok_status = "ok_single"
        kp = pose_array_single(models.sdpose, people[0], w, h)
        if kp is None:
            rec.update(status="no_head", mode=mode)
            return rec
    elif faces_ge55 == 2 and raw_persons == 2 and fg_persons == 2:
        mode = "dual"
        ok_status = "ok_dual"
        centers = [
            (np.asarray(f.bbox[:2], dtype=np.float64) + np.asarray(f.bbox[2:], dtype=np.float64)) / 2.0
            for f in fs55
        ]
        kp = pose_array_dual(models.sdpose, people, centers, w, h)
        if kp is None:
            rec.update(status="no_head", mode=mode)
            return rec
    else:
        rec.update(status="person_count", mode="none")
        return rec

    lap = laplacian_sharpness(arr, long_edge=640)
    mask = models.person_mask(pil, work=520)
    person_frac = float(mask.mean())
    ys, xs = np.nonzero(mask)
    if len(xs) > 0:
        center = np.array([float(xs.mean()) / float(w), float(ys.mean()) / float(h)], dtype=np.float32)
    else:
        center = np.array([0.5, 0.5], dtype=np.float32)

    bg_pil, ms = background_image(pil, mask, work=512)
    bg_emb = models.bg_embedding(bg_pil, ms, grid=16)
    bg_hist = bg_color_hist(bg_pil, ms)
    person_hist = hsv_hist_from_mask(arr, mask)
    lab32 = cv2.cvtColor(np.asarray(bg_pil.resize((32, 32))), cv2.COLOR_RGB2LAB).astype(np.float32)
    mask256 = cv2.resize(mask.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST)

    rec.update(
        status=ok_status,
        mode=mode,
        kps=kp,
        lap=float(lap),
        person_frac=float(person_frac),
        center=center,
        bg=bg_emb,
        bg_hist=bg_hist,
        person_hist=person_hist,
        lab32=lab32,
        mask=mask256,
    )
    return rec


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True, help="Frozen inventory JSON manifest.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Shard output directory.")
    ap.add_argument("--cache-dir", type=Path, required=True, help="Content-addressed feature cache root.")
    ap.add_argument("--rank", type=int, default=0, help="Shard rank in [0, world).")
    ap.add_argument("--world", type=int, default=1, help="Total number of shards.")
    ap.add_argument("--limit", type=int, default=0, help="Optional max images for this shard (0 = all).")
    ap.add_argument("--device", type=str, default="cuda:0", help="Torch device (default cuda:0).")
    ap.add_argument(
        "--min-free-gib",
        type=float,
        default=DEFAULT_MIN_FREE_GIB,
        help="Minimum free GPU memory in GiB before loading models (default 10.0).",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not (0 <= args.rank < args.world):
        raise ValueError(f"Invalid shard rank/world: rank={args.rank}, world={args.world}")
    if args.limit < 0:
        raise ValueError(f"--limit must be >= 0, got {args.limit}")

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import torch
    from src.evaluation import sdpose

    cv2.setNumThreads(1)
    torch.set_num_threads(2)

    manifest_path = args.manifest.resolve(strict=True)
    plan = load_json(manifest_path)
    if "input_sha" not in plan or not isinstance(plan.get("images"), list):
        raise ValueError(f"Invalid manifest format (requires input_sha and images list): {manifest_path}")
    input_sha = str(plan["input_sha"])
    manifest_sha = sha256_file(manifest_path)
    manifest_root = plan.get("root")

    meta = build_model_identity(sdpose)
    model_sha = canonical_signature(meta)

    unique_rows = list({r["sha"]: r for r in plan["images"]}.values())
    rows = unique_rows[args.rank :: args.world]
    if args.limit > 0:
        rows = rows[: args.limit]

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_subdir = args.cache_dir / model_sha
    cache_subdir.mkdir(parents=True, exist_ok=True)

    done_path = out_dir / f"done-{args.rank}.json"
    models_path = out_dir / f"models-{args.rank}.json"
    jsonl_path = out_dir / f"features-{args.rank}.jsonl"

    if done_path.exists():
        prev = load_json(done_path)
        if (
            prev.get("model_sha") != model_sha
            or prev.get("input_sha") != input_sha
            or prev.get("world") != args.world
            or prev.get("count") != len(rows)
            or prev.get("limit", 0) != args.limit
        ):
            raise RuntimeError(f"Existing {done_path} does not match current run parameters")
        print(
            f"[rank {args.rank}/{args.world}] already completed ({len(rows)} rows, model_sha={model_sha[:12]})",
            flush=True,
        )
        return 0

    if models_path.exists():
        prev_meta = load_json(models_path)
        if canonical_signature(prev_meta) != model_sha:
            raise RuntimeError(f"Existing {models_path} has different model_sha than current run")
    else:
        write_json_atomic(models_path, meta, overwrite=False)

    print(
        f"[rank {args.rank}/{args.world}] model_sha={model_sha} input_sha={input_sha} "
        f"rows={len(rows)} device={args.device}",
        flush=True,
    )

    models: FeatureModels | None = None
    hits = 0
    status_counts: Counter[str] = Counter()
    start = time.monotonic()

    tmp_jsonl = out_dir / f".tmp_features-{args.rank}_{os.getpid()}.jsonl"
    try:
        with tmp_jsonl.open("w", encoding="utf-8", newline="\n") as log:
            for i, row in enumerate(rows, 1):
                key = row["sha"]
                cache_file = cache_subdir / f"{key}.npz"
                if cache_file.exists():
                    feat = read_feature(cache_file, key, model_sha)
                    hits += 1
                else:
                    if models is None:
                        models = FeatureModels(sdpose, device=args.device, min_free_gib=args.min_free_gib)
                    result = extract_one(row, models, manifest_root=manifest_root)
                    feat = save_feature_atomic(
                        cache_file,
                        image_sha=key,
                        model_sha=model_sha,
                        result=result,
                        rank=args.rank,
                    )

                status = str(feat["status"])
                status_counts[status] += 1
                entry = {
                    "key": key,
                    "sha": sha256_file(cache_file),
                    "status": status,
                    "mode": str(feat.get("mode", "none")),
                }
                log.write(json.dumps(entry, ensure_ascii=False) + "\n")
                log.flush()
                if i in (1, 5, 10) or i % 25 == 0 or i == len(rows):
                    elapsed = time.monotonic() - start
                    print(
                        f"[rank {args.rank}/{args.world}] {i}/{len(rows)} "
                        f"elapsed={elapsed:.1f}s hits={hits} statuses={dict(status_counts)}",
                        flush=True,
                    )
            os.fsync(log.fileno())
        os.replace(tmp_jsonl, jsonl_path)
    except BaseException:
        tmp_jsonl.unlink(missing_ok=True)
        raise

    done_obj = {
        "schema": FEATURE_SCHEMA,
        "rank": int(args.rank),
        "world": int(args.world),
        "count": int(len(rows)),
        "hits": int(hits),
        "limit": int(args.limit),
        "model_sha": model_sha,
        "input_sha": input_sha,
        "manifest_sha": manifest_sha,
        "features_jsonl_sha": sha256_file(jsonl_path),
        "status_counts": dict(sorted(status_counts.items())),
        "elapsed_sec": round(time.monotonic() - start, 2),
    }
    write_json_atomic(done_path, done_obj, overwrite=False)
    print(f"[rank {args.rank}/{args.world}] done -> {done_path}", flush=True)
    return 0


if __name__ == "__main__":
    if hasattr(os, "umask"):
        os.umask(0o077)
    raise SystemExit(main())
