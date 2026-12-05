#!/usr/bin/env python3
"""Diagnose the 13 geometry-rejected HIA frames (smplestx_subject_disagrees_with_hia_primary).

Read-only on the release and the geometry root. For every frame recorded in
failures.jsonl it re-runs the exact frozen detector policy (YOLOv8x, classes=0,
conf=0.5, largest-box selection, IoU<0.3 gate against the release primary box),
renders RGB + boxes evidence, and reports sibling completeness of the same clip.

Outputs (under --output, created fresh; nothing existing is overwritten):
  diag/<frame_id>_diag.png   original | annotated side-by-side
  contact_sheet.png          grid of all annotated panels
  diagnosis.json             per-frame measurements + sibling completeness
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

GREEN = (0, 200, 0)      # release primary box (BGR)
RED = (0, 0, 230)        # every YOLO detection
BLUE = (230, 120, 0)     # largest-area detection (the one the pipeline would pick)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def load_needed_rows(manifest_dir, wanted):
    rows = {}
    clip_counts = {}
    for split in ('train', 'val', 'test'):
        path = Path(manifest_dir) / f'{split}.jsonl'
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                clip_counts[row['clip_id']] = clip_counts.get(row['clip_id'], 0) + 1
                if row['frame_id'] in wanted:
                    row['_split'] = split
                    rows[row['frame_id']] = row
    return rows, clip_counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--release', type=Path, required=True)
    parser.add_argument('--geometry-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--yolo', type=Path,
                        default=Path('/home/shangguanrz/project/pic-edit/add/tools/SMPLest-X/pretrained_models/yolov8x.pt'))
    parser.add_argument('--conf', type=float, default=0.5)
    parser.add_argument('--iou-gate', type=float, default=0.3)
    parser.add_argument('--panel-width', type=int, default=880)
    args = parser.parse_args()

    out = args.output
    (out / 'diag').mkdir(parents=True, exist_ok=True)

    failures = []
    with (args.geometry_root / 'failures.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                failures.append(json.loads(line))
    wanted = {row['frame_id'] for row in failures}
    rows, clip_counts = load_needed_rows(args.release / 'manifests', wanted)
    missing_rows = sorted(wanted - set(rows))
    if missing_rows:
        raise SystemExit(f'frames absent from release manifests: {missing_rows}')

    from ultralytics import YOLO
    try:
        detector = YOLO(str(args.yolo))
        device = 'cuda'
        import torch
        if not torch.cuda.is_available():
            device = 'cpu'
    except Exception as error:  # pragma: no cover - environment fallback
        raise SystemExit(f'YOLO init failed: {error}')

    results = []
    panels = []
    for fail in sorted(failures, key=lambda r: r['frame_id']):
        frame_id = fail['frame_id']
        row = rows[frame_id]
        rgb_path = Path(row['rgb_path'])
        image = cv2.imread(str(rgb_path))
        if image is None:
            raise SystemExit(f'cannot read {rgb_path}')
        actual_sha = sha256_file(rgb_path)
        sha_ok = actual_sha == row['rgb_sha256']
        height, width = image.shape[:2]

        prediction = detector.predict(image, device=device, classes=0,
                                      conf=args.conf, save=False, verbose=False)
        boxes = prediction[0].boxes.xyxy.detach().cpu().numpy().astype(float)
        confs = prediction[0].boxes.conf.detach().cpu().numpy().astype(float)

        primary = row.get('detection', {}).get('primary_box')
        annotated = image.copy()
        for box, conf in zip(boxes, confs):
            cv2.rectangle(annotated, tuple(map(int, box[:2])), tuple(map(int, box[2:])), RED, 3)
        if boxes.size and primary is not None:
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            largest = int(np.argmax(areas))
            cv2.rectangle(annotated, tuple(map(int, boxes[largest][:2])),
                          tuple(map(int, boxes[largest][2:])), BLUE, 5)
        if primary is not None:
            cv2.rectangle(annotated, tuple(map(int, primary[:2])),
                          tuple(map(int, primary[2:])), GREEN, 5)

        # sibling completeness of the same clip
        clip = row['clip_id']
        clip_dir = args.geometry_root / 'frames' / clip
        siblings_manifest = clip_counts.get(clip, 0)
        siblings_done, siblings_failed = 0, []
        if clip_dir.is_dir():
            for record_path in clip_dir.glob('*/record.json'):
                try:
                    record = json.loads(record_path.read_text(encoding='utf-8'))
                except Exception:
                    continue
                if record.get('status') == 'complete':
                    siblings_done += 1
            for failure_path in clip_dir.glob('*/attempts/*/failure.json'):
                try:
                    payload = json.loads(failure_path.read_text(encoding='utf-8'))
                except Exception:
                    continue
                reason = payload.get('reason') or payload.get('type')
                if reason:
                    siblings_failed.append(reason)

        primary_area = None
        iou_largest = None
        best_iou = None
        largest_share = None
        if primary is not None:
            primary = np.asarray(primary, dtype=float)
            primary_area = float((primary[2] - primary[0]) * (primary[3] - primary[1]))
            if boxes.size:
                areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                largest = int(np.argmax(areas))
                iou_largest = float(box_iou(primary, boxes[largest]))
                best_iou = float(max(box_iou(primary, box) for box in boxes))
                largest_share = float(areas[largest] / (width * height))
                inter = (max(0.0, min(primary[2], boxes[largest][2]) - max(primary[0], boxes[largest][0]))
                         * max(0.0, min(primary[3], boxes[largest][3]) - max(primary[1], boxes[largest][1])))
                coverage = float(inter / primary_area) if primary_area > 0 else 0.0
            else:
                coverage = 0.0
        else:
            coverage = None

        verdict = []
        if boxes.size == 0:
            verdict.append('no_yolo_person_at_conf')
        if primary is None:
            verdict.append('missing_primary_box')
        elif boxes.size and iou_largest is not None and iou_largest < args.iou_gate:
            verdict.append(f'largest_box_iou_{iou_largest:.3f}_below_{args.iou_gate}')
        if best_iou is not None and best_iou >= args.iou_gate:
            verdict.append(f'recoverable_best_iou_{best_iou:.3f}')

        header = f'{frame_id} [{row["_split"]}] n_det={boxes.size}' + (' SHA-OK' if sha_ok else ' SHA-MISMATCH!')
        for text, color in ((header, (255, 255, 255)),):
            cv2.rectangle(annotated, (0, 0), (width, 46), (0, 0, 0), -1)
            cv2.putText(annotated, text, (12, 32), FONT, 1.0, color, 2, cv2.LINE_AA)
        if primary is not None:
            cv2.putText(annotated, 'GREEN=release primary', (12, height - 60), FONT, 0.9, GREEN, 2, cv2.LINE_AA)
            cv2.putText(annotated, 'RED=Y O L O detections  BLUE=largest', (12, height - 24), FONT, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

        scale = args.panel_width / width
        panel_pair = np.hstack([cv2.resize(image, (args.panel_width, int(height * scale))),
                                cv2.resize(annotated, (args.panel_width, int(height * scale)))])
        cv2.imwrite(str(out / 'diag' / f'{frame_id}_diag.png'), panel_pair)
        panels.append((frame_id, cv2.resize(annotated, (640, int(height * 640 / width)))))

        results.append({
            'frame_id': frame_id, 'split': row['_split'], 'clip_id': clip,
            'rgb_path': str(rgb_path), 'rgb_sha_ok': sha_ok,
            'width': width, 'height': height,
            'frame_idx': row.get('frame_idx'), 'n_frames_clip': row.get('n_frames'),
            'timestamp_sec': row.get('timestamp_sec'),
            'audit_stratum': row.get('quality', {}).get('audit_stratum'),
            'hand_a_status': row.get('hand_a_status'), 'hand_b_status': row.get('hand_b_status'),
            'detection_area_share': row.get('detection', {}).get('area_share'),
            'primary_box': [float(v) for v in primary] if primary is not None else None,
            'n_yolo_detections': int(boxes.size),
            'yolo_conf': [float(c) for c in confs.tolist()],
            'yolo_boxes': [[float(v) for v in box] for box in boxes.tolist()],
            'primary_area': primary_area,
            'iou_primary_vs_largest': iou_largest,
            'best_iou_any_detection': best_iou,
            'largest_box_area_share': largest_share,
            'primary_covered_by_largest': coverage,
            'sibling_frames_in_manifest': siblings_manifest,
            'sibling_records_complete': siblings_done,
            'sibling_failure_reasons': sorted(set(siblings_failed)),
            'verdict': verdict,
            'original_reason': fail.get('reason'),
        })
        print(f"[ok] {frame_id} det={boxes.size} iou_largest={iou_largest} best={best_iou} cov={coverage}")

    # contact sheet, 3 columns
    cols = 3
    rows_n = (len(panels) + cols - 1) // cols
    cell_w = 640
    cell_h = max(p.shape[0] for _, p in panels)
    sheet = np.full((rows_n * cell_h, cols * cell_w, 3), 24, dtype=np.uint8)
    for index, (frame_id, panel) in enumerate(panels):
        y = (index // cols) * cell_h
        x = (index % cols) * cell_w
        sheet[y:y + panel.shape[0], x:x + panel.shape[1]] = panel
    cv2.imwrite(str(out / 'contact_sheet.png'), sheet)

    summary = {
        'schema': 'hia_geometry_failure_diagnosis_v1',
        'geometry_root': str(args.geometry_root),
        'release': str(args.release),
        'yolo_model': str(args.yolo), 'conf': args.conf, 'iou_gate': args.iou_gate,
        'device': device,
        'frames': results,
    }
    (out / 'diagnosis.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding='utf-8')
    print(f"[done] {len(results)} frames -> {out}")


if __name__ == '__main__':
    main()
