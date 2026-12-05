#!/usr/bin/env python3
"""Derive the bbox-based camera that is CONSISTENT with SMPLest-X's mesh_cam.

Rationale
---------
SMPLest-X's exported `focal_length` / `princpt` in `<name>_params.pt` are NOT the camera
used to produce `mesh_cam`. In `main/inference.py` the mesh is rendered with:

    focal   = [cfg.model.focal[0] / input_body_shape[1] * bbox[2],
               cfg.model.focal[1] / input_body_shape[0] * bbox[3]]
    princpt = [cfg.model.princpt[0] / input_body_shape[1] * bbox[2] + bbox[0],
               cfg.model.princpt[1] / input_body_shape[0] * bbox[3] + bbox[1]]

i.e. the network's constant focal/princpt scaled by the (ratio-expanded) person bbox.
This script reproduces exactly that, so the rendered mesh lines up with the photo.

Constants taken from pretrained_models/smplest_x_h/config_base.py:
    input_img_shape  = (512, 384)      input_body_shape = (256, 192)
    focal            = (5000, 5000)    princpt          = (96, 128)
    bbox_ratio       = 1.2             detection.conf   = 0.5
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

SMPLEST = Path('/home/shangguanrz/project/pic-edit/add/tools/SMPLest-X')
sys.path.insert(0, str(SMPLEST))

INPUT_BODY_SHAPE = (256, 192)      # (H, W)
INPUT_IMG_SHAPE = (512, 384)       # (H, W)
FOCAL = (5000.0, 5000.0)
PRINCPT = (96.0, 128.0)
BBOX_RATIO = 1.2
DET_CONF = 0.5


def main() -> None:
    from ultralytics import YOLO
    from utils.data_utils import process_bbox

    detector = YOLO(str(SMPLEST / 'pretrained_models/yolov8x.pt'))
    out = {}
    for name in ('pA', 'pB'):
        img = cv2.imread(str(SMPLEST / 'demo' / f'{name}.jpg'))
        if img is None:
            raise FileNotFoundError(name)
        H, W = img.shape[:2]
        xyxy = detector.predict(img, device='cuda', classes=0, conf=DET_CONF,
                                verbose=False)[0].boxes.xyxy.detach().cpu().numpy()
        if len(xyxy) == 0:
            raise RuntimeError(f'no person detected in {name}')
        areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
        xyxy = xyxy[[int(np.argmax(areas))]]
        xywh = np.array([xyxy[0, 0], xyxy[0, 1],
                         abs(xyxy[0, 2] - xyxy[0, 0]), abs(xyxy[0, 3] - xyxy[0, 1])])
        bbox = process_bbox(bbox=xywh, img_width=W, img_height=H,
                            input_img_shape=INPUT_IMG_SHAPE, ratio=BBOX_RATIO)
        fx = FOCAL[0] / INPUT_BODY_SHAPE[1] * bbox[2]
        fy = FOCAL[1] / INPUT_BODY_SHAPE[0] * bbox[3]
        cx = PRINCPT[0] / INPUT_BODY_SHAPE[1] * bbox[2] + bbox[0]
        cy = PRINCPT[1] / INPUT_BODY_SHAPE[0] * bbox[3] + bbox[1]
        out[name] = {'size': [W, H], 'yolo_xyxy': xyxy[0].tolist(),
                     'bbox_xywh': np.asarray(bbox).tolist(),
                     'focal_xy': [float(fx), float(fy)],
                     'princpt': [float(cx), float(cy)]}
        print(f'[{name}] {W}x{H}  yolo xyxy={np.round(xyxy[0],1).tolist()}  '
              f'bbox={np.round(bbox,1).tolist()}  focal=({fx:.1f},{fy:.1f}) '
              f'princpt=({cx:.1f},{cy:.1f})', flush=True)

    dst = Path('/home/shangguanrz/project/pic-edit/experiments/16-test/conditions_ab/camera.json')
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=2))
    print('wrote', dst, flush=True)


if __name__ == '__main__':
    main()
