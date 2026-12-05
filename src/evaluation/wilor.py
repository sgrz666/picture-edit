"""Frozen WiLoR hand detector/reconstructor for independent 3D pose scoring."""

from dataclasses import dataclass
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

import numpy as np


DEFAULT_CODE_ROOT = Path("/data/shangguanrz/models/single/wilor/code")


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wrist_relative_mpjpe(gt, pred, valid):
    """Mean wrist-relative Euclidean joint error in millimetres."""
    gt, pred, valid = np.asarray(gt, float), np.asarray(pred, float), np.asarray(valid, bool)
    if gt.shape != pred.shape or gt.shape != (21, 3) or valid.shape != (21,):
        raise ValueError("WiLoR MPJPE requires matching [21,3] joints and [21] validity")
    selected = valid & np.isfinite(gt).all(1) & np.isfinite(pred).all(1)
    if not selected.any():
        return None
    relative_gt = gt - gt[0]
    relative_pred = pred - pred[0]
    return float(np.linalg.norm(relative_pred[selected] - relative_gt[selected], axis=1).mean() * 1000.)


def match_hand_detections(detections, target_wrists):
    """Match A-L/A-R by anatomical side and nearest projected wrist."""
    if len(target_wrists) != 2:
        raise ValueError("Expected left and right target wrists")
    matched = []
    for slot, target in enumerate(target_wrists):
        target = np.asarray(target, dtype=float) if target is not None else None
        if target is None or not np.isfinite(target).all():
            matched.append(None)
            continue
        candidates = [det for det in detections if bool(det["right"]) == bool(slot)
                      and det.get("wrist_2d") is not None and np.isfinite(det["wrist_2d"]).all()]
        matched.append(min(candidates, key=lambda det: float(np.linalg.norm(det["wrist_2d"] - target)))
                       if candidates else None)
    return matched


def _project_joints(joints, cam_translation, focal_length, image_size):
    width, height = map(float, np.asarray(image_size).reshape(-1)[:2])
    points = np.asarray(joints, float) + np.asarray(cam_translation, float)
    points = points / np.maximum(points[:, 2:3], 1e-8)
    return np.stack((focal_length * points[:, 0] + width / 2,
                     focal_length * points[:, 1] + height / 2), axis=1)


@dataclass
class WiLoRRuntime:
    model: object
    detector: object
    config: object
    device: object
    code_root: Path
    provenance: dict

    def estimate(self, image_bgr):
        import torch
        from wilor.datasets.vitdet_dataset import ViTDetDataset
        from wilor.utils import recursive_to
        from wilor.utils.renderer import cam_crop_to_full

        detections = self.detector(image_bgr, conf=.25, verbose=False, device=str(self.device))[0]
        boxes, right, scores = [], [], []
        for det in detections:
            boxes.append(det.boxes.xyxy[0].cpu().numpy().astype(np.float32))
            right.append(int(det.boxes.cls[0].item()))
            scores.append(float(det.boxes.conf[0].item()))
        if not boxes:
            return []
        boxes = np.stack(boxes)
        right = np.asarray(right)
        dataset = ViTDetDataset(self.config, image_bgr, boxes, right, rescale_factor=2.0)
        loader = torch.utils.data.DataLoader(dataset, batch_size=len(boxes), shuffle=False, num_workers=0)
        batch = recursive_to(next(iter(loader)), self.device)
        with torch.inference_mode():
            output = self.model(batch)
        multiplier = 2 * batch["right"] - 1
        pred_cam = output["pred_cam"].clone()
        pred_cam[:, 1] *= multiplier
        focal = self.config.EXTRA.FOCAL_LENGTH / self.config.MODEL.IMAGE_SIZE * batch["img_size"].max()
        cam_full = cam_crop_to_full(pred_cam, batch["box_center"].float(), batch["box_size"].float(),
                                    batch["img_size"].float(), focal).cpu().numpy()
        results = []
        for index in range(len(boxes)):
            joints = output["pred_keypoints_3d"][index].cpu().numpy().astype(np.float32)
            if right[index] == 0:
                joints[:, 0] *= -1
            projected = _project_joints(joints, cam_full[index], float(focal), batch["img_size"][index].cpu().numpy())
            results.append({"right": bool(right[index]), "score": scores[index], "bbox": boxes[index],
                            "joints_3d": joints, "wrist_2d": projected[0]})
        return results


def load_runtime(code_root=DEFAULT_CODE_ROOT, *, device="cuda:0"):
    """Load the existing frozen WiLoR checkpoint without changing its training code."""
    import torch
    from ultralytics import YOLO

    if not hasattr(inspect, "getargspec"):
        inspect.getargspec = inspect.getfullargspec
    for name, value in (("bool", bool), ("int", int), ("float", float), ("complex", complex),
                        ("object", object), ("str", str), ("unicode", str)):
        if not hasattr(np, name):
            setattr(np, name, value)
    code_root = Path(code_root).resolve(strict=True)
    if str(code_root) not in sys.path:
        sys.path.insert(0, str(code_root))
    from wilor.configs import get_config
    from wilor.models import WiLoR

    config_path = code_root / "pretrained_models/model_config.yaml"
    checkpoint = code_root / "pretrained_models/wilor_final.ckpt"
    detector_path = code_root / "pretrained_models/detector.pt"
    config = get_config(str(config_path), update_cachedir=True)
    config.defrost()
    config.MODEL.BBOX_SHAPE = [192, 256]
    config.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS", None)
    config.MANO.DATA_DIR = str(code_root / "mano_data")
    config.MANO.MODEL_PATH = str(code_root / "mano_data")
    config.MANO.MEAN_PARAMS = str(code_root / "mano_data/mano_mean_params.npz")
    config.freeze()
    previous = os.getcwd()
    try:
        os.chdir(code_root)
        model = WiLoR.load_from_checkpoint(str(checkpoint), strict=False, cfg=config,
                                           init_renderer=False).to(device).eval().requires_grad_(False)
    finally:
        os.chdir(previous)
    detector = YOLO(str(detector_path)).to(device)
    provenance = {
        "backend": "wilor", "checkpoint": str(checkpoint), "checkpoint_sha256": _sha(checkpoint),
        "detector": str(detector_path), "detector_sha256": _sha(detector_path),
        "config": str(config_path), "config_sha256": _sha(config_path),
        "mano_left_sha256": _sha(code_root / "mano_data/MANO_LEFT.pkl"),
        "mano_right_sha256": _sha(code_root / "mano_data/MANO_RIGHT.pkl"),
        "training_data_note": "WiLoR config includes INTERHAND26M-TRAIN weight 0.1; validation subjects are held out.",
        "joint_units": "metres", "joint_order": "WiLoR/MANO 21", "root": "wrist joint 0",
    }
    return WiLoRRuntime(model, detector, config, torch.device(device), code_root, provenance)
