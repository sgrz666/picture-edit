"""V3 接触表：选中帧画膝盖/手点；拒检帧回解码显示糊手/身体原因。

只读 dense_pool，不写媒体到数据集；输出 JPEG 到指定 report 目录。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "scripts"))

from hia_source import open_video, decode_indices

BODY_COLORS = {
    0: (255, 255, 0), 1: (255, 255, 0), 2: (0, 255, 0), 3: (0, 255, 0), 4: (0, 255, 0),
    5: (0, 255, 0), 6: (0, 255, 0), 7: (0, 255, 0), 8: (255, 0, 255), 9: (255, 0, 255),
    10: (255, 0, 255), 11: (255, 0, 255), 12: (255, 0, 255), 13: (255, 0, 255),
    14: (200, 200, 200), 15: (200, 200, 200), 16: (200, 200, 200), 17: (200, 200, 200),
}


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _resize(image, width=360):
    height = int(image.shape[0] * width / image.shape[1])
    return cv2.resize(image, (width, max(1, height)), interpolation=cv2.INTER_AREA)


def _draw(image, row, label):
    canvas = image.copy()
    points = row.get("candidate") or []
    confidence = row.get("confidence") or []
    height, width = canvas.shape[:2]
    for index, color in BODY_COLORS.items():
        if index >= len(points) or index >= len(confidence) or confidence[index] < .3:
            continue
        x, y = points[index]
        if 0 <= x < width and 0 <= y < height:
            cv2.circle(canvas, (int(x), int(y)), 4 if index in (9, 12) else 2, color, -1)
    hands = row.get("hand_landmarks21") or {}
    for name, color in (("hand_a", (0, 0, 255)), ("hand_b", (0, 165, 255))):
        landmarks = hands.get(name)
        if not landmarks:
            continue
        for x, y in landmarks:
            if 0 <= x < width and 0 <= y < height:
                cv2.circle(canvas, (int(x), int(y)), 2, color, -1)
    canvas = _resize(canvas)
    cv2.putText(canvas, label[:60], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .38, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(canvas, label[:60], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .38, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def _tile(images, columns=4, width=360):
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


def _decode_indices(record, indices):
    source = record.get("source") or {}
    if not source.get("zip_path") or not source.get("member"):
        return {}
    wanted = sorted(set(int(index) for index in indices))
    if not wanted:
        return {}
    images = {}
    with open_video(source) as (cap, _):
        for index, _timestamp, image in decode_indices(cap, wanted):
            images[index] = image
    return images


def review(pool_root, out_root, limit=12, rejects_per_clip=4):
    pool_root, out_root = Path(pool_root), Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    records = sorted((pool_root / "records").glob("*.json"))[:limit]
    summary = {"records": len(records), "selected_sheets": [], "reject_sheets": []}
    for path in records:
        record = _load(path)
        clip = record["clip_id"]
        selected_images = []
        for row in record.get("frames", []):
            image = cv2.imread(row["rgb_path"], cv2.IMREAD_COLOR)
            if image is None:
                continue
            hands = row.get("quality", {}).get("hands", {})
            label = (f"{row['frame_id']} motion={(row.get('motion') or {}).get('motion_score')} "
                     f"mA={hands.get('hand_a', {}).get('status')} mB={hands.get('hand_b', {}).get('status')}")
            selected_images.append(_draw(image, row, label))
        if selected_images:
            sheet = _tile(selected_images)
            target = out_root / (clip + "_selected.jpg")
            cv2.imwrite(str(target), sheet)
            summary["selected_sheets"].append(str(target))
        evaluations = record.get("evaluations", [])
        reject_candidates = [row for row in evaluations
                             if row.get("hand_a_status") == "visible_blurry"
                             or row.get("hand_b_status") == "visible_blurry"]
        if not reject_candidates:
            reject_candidates = [row for row in evaluations if not row.get("body_full")]
        reject_candidates = reject_candidates[:rejects_per_clip]
        if not reject_candidates:
            continue
        decoded = _decode_indices(record, [row["frame_idx"] for row in reject_candidates])
        reject_images = []
        for row in reject_candidates:
            image = decoded.get(row["frame_idx"])
            if image is None:
                continue
            label = (f"{clip}_{row['frame_idx']:06d} body={row.get('body_full')} "
                     f"hA={row.get('hand_a_status')} hB={row.get('hand_b_status')} "
                     f"{','.join((row.get('reasons') or [])[:2])}")
            reject_images.append(_draw(image, {"candidate": [], "confidence": []}, label))
        if reject_images:
            sheet = _tile(reject_images)
            target = out_root / (clip + "_rejects.jpg")
            cv2.imwrite(str(target), sheet)
            summary["reject_sheets"].append(str(target))
    with (out_root / "review_manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--pool", default="/data/shangguanrz/data(to-train)/hia/dense_pool")
    parser.add_argument("--out", default=str(ROOT / "report" / "contact_sheets"))
    parser.add_argument("--limit", type=int, default=12)
    args = parser.parse_args()
    print(json.dumps(review(args.pool, args.out, args.limit), ensure_ascii=False, indent=2))
