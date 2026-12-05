"""Pilot 盲审材料：选中帧的清晰手裁片 + 身体拒检缩略图。

只读 pilot 记录与 PNG；输出 JPEG/CSV 到 report 目录，不修改数据集。
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "scripts"))

from hia_source import open_video, decode_indices


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _tile(images, columns=6, width=160):
    if not images:
        return np.zeros((40, width, 3), np.uint8)
    height = max(image.shape[0] for image in images)
    padded = []
    for image in images:
        if image.shape[0] < height:
            image = cv2.copyMakeBorder(image, 0, height - image.shape[0], 0, 0,
                                       cv2.BORDER_CONSTANT, value=(30, 30, 30))
        padded.append(image)
    rows = []
    for start in range(0, len(padded), columns):
        chunk = padded[start:start + columns]
        while len(chunk) < columns:
            chunk.append(np.full((height, width, 3), 30, np.uint8))
        rows.append(cv2.hconcat(chunk))
    return cv2.vconcat(rows)


def _crop(image, points, margin=.25, size=160):
    array = np.asarray(points, dtype=float)
    low, high = array.min(0), array.max(0)
    span = max(high[0] - low[0], high[1] - low[1], 8.)
    pad = span * margin
    x0, y0 = int(max(0, low[0] - pad)), int(max(0, low[1] - pad))
    x1, y1 = int(min(image.shape[1], high[0] + pad)), int(min(image.shape[0], high[1] + pad))
    if x1 <= x0 or y1 <= y0:
        return None
    crop = image[y0:y1, x0:x1]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def _label(image, text):
    canvas = image.copy()
    cv2.putText(canvas, text[:34], (3, 12), cv2.FONT_HERSHEY_SIMPLEX, .30, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(canvas, text[:34], (3, 12), cv2.FONT_HERSHEY_SIMPLEX, .30, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def audit(pool_root, out_root, pilot_clips, n_hand=60, n_body=40):
    pool_root, out_root = Path(pool_root), Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    records = []
    for clip in pilot_clips:
        path = pool_root / "records" / (clip + ".json")
        if path.is_file():
            records.append(_load(path))
    trainable, small, rows = [], [], []
    for record in records:
        for frame in record.get("frames", []):
            image = cv2.imread(frame["rgb_path"], cv2.IMREAD_COLOR)
            if image is None:
                continue
            hands = frame.get("quality", {}).get("hands", {})
            for name in ("hand_a", "hand_b"):
                hand = hands.get(name, {})
                landmarks = hand.get("landmarks21")
                if hand.get("status") != "visible_clear" or not landmarks:
                    continue
                crop = _crop(image, landmarks)
                if crop is None:
                    continue
                is_trainable = bool(hand.get("trainable"))
                label = f"{frame['frame_id'][-6:]} {name} {'T' if is_trainable else 'S'}"
                target = trainable if is_trainable else small
                if len(target) < n_hand:
                    target.append(_label(crop, label))
                    rows.append({"frame_id": frame["frame_id"], "hand": name,
                                 "trainable": is_trainable, "label": label})
    (out_root / "hand_trainable.jpg").write_bytes(
        cv2.imencode(".jpg", _tile(trainable))[1].tobytes())
    (out_root / "hand_small.jpg").write_bytes(
        cv2.imencode(".jpg", _tile(small))[1].tobytes())
    with (out_root / "hand_review.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["frame_id", "hand", "trainable", "label"])
        writer.writeheader()
        writer.writerows(rows)
    body = []
    for record in records:
        if not (record.get("body_gate") or {}).get("passed"):
            candidates = [row for row in record.get("evaluations", []) if not row.get("body_full")]
            chosen = candidates[:4]
            images = {}
            source = record.get("source") or {}
            if source.get("zip_path") and source.get("member") and chosen:
                with open_video(source) as (cap, _):
                    for index, _timestamp, image in decode_indices(cap, sorted({row["frame_idx"] for row in chosen})):
                        images[index] = image
            for row in chosen:
                image = images.get(row["frame_idx"])
                if image is None:
                    continue
                thumb = cv2.resize(image, (200, int(image.shape[0] * 200 / image.shape[1])))
                body.append(_label(thumb, f"{record['clip_id']}_{row['frame_idx']:06d} bodyF"))
                if len(body) >= n_body:
                    break
        if len(body) >= n_body:
            break
    (out_root / "body_rejects.jpg").write_bytes(
        cv2.imencode(".jpg", _tile(body, columns=5, width=200))[1].tobytes())
    summary = {"records": len(records), "trainable_crops": len(trainable),
               "small_crops": len(small), "body_rejects": len(body)}
    (out_root / "audit_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--pool", default="/data/shangguanrz/data(to-train)/hia/dense_pool")
    parser.add_argument("--out", default=str(ROOT / "report" / "audit"))
    parser.add_argument("--pilot", default="/data/shangguanrz/data(to-train)/hia/pilot_clips.json")
    parser.add_argument("--n-hand", type=int, default=60)
    parser.add_argument("--n-body", type=int, default=40)
    args = parser.parse_args()
    print(json.dumps(audit(args.pool, args.out, _load(args.pilot), args.n_hand, args.n_body),
                     ensure_ascii=False, indent=2))
