"""只读重解码 HIA 发布帧，核验 ZIP 来源、原帧像素、PNG 和时间戳。"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path, PurePosixPath


SPLITS = ("train", "val", "test")
SOURCE_FIELDS = ("clip_id", "shard", "zip_path", "member", "source_key", "crc")
TIMESTAMP_KINDS = {"cap_prop_pos_msec", "index_over_fps_fallback"}
TIMESTAMP_TOLERANCE = 1.e-4


def _is_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _is_nonnegative_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_hw(value):
    return isinstance(value, (list, tuple)) and len(value) == 2 and all(
        _is_nonnegative_int(v) and v > 0 for v in value
    )


def _is_timestamp(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _source_errors(row):
    errors = []
    for field in SOURCE_FIELDS:
        value = row.get(field)
        if field == "crc":
            if not _is_nonnegative_int(value) or value > 0xFFFFFFFF:
                errors.append("crc must be the ZIP member's uint32 CRC")
        elif not isinstance(value, str) or not value:
            errors.append(f"{field} must be a non-empty source string")
    zip_path, member = row.get("zip_path"), row.get("member")
    if isinstance(zip_path, str) and zip_path:
        path = Path(zip_path)
        if path.suffix.lower() != ".zip":
            errors.append("zip_path must identify a ZIP archive")
        if row.get("shard") != path.stem:
            errors.append("shard does not match zip_path")
        if isinstance(member, str) and member:
            expected_key = f"videos/{path.name}::{member}"
            if row.get("source_key") != expected_key:
                errors.append("source_key does not match zip_path/member")
    if isinstance(member, str) and member:
        path = PurePosixPath(member)
        if path.suffix.lower() != ".mp4" or member.endswith("/"):
            errors.append("member must identify an RGB MP4")
        if path.stem != row.get("clip_id"):
            errors.append("member filename does not match clip_id")
    return errors


def compare_decoded(row, image, index, timestamp, source_kind, meta):
    """纯函数：返回不一致原因列表；空列表表示原帧通过，不进行任何 I/O。"""
    errors = _source_errors(row)
    expected_index = row.get("frame_idx")
    if not _is_nonnegative_int(expected_index) or not _is_nonnegative_int(index) or expected_index != index:
        errors.append(f"frame_idx mismatch: manifest={expected_index!r}, decoded={index!r}")
    n_frames = meta.get("n_frames")
    if not _is_nonnegative_int(n_frames) or n_frames == 0 or (_is_nonnegative_int(index) and index >= n_frames):
        errors.append("frame_idx is outside source n_frames")
    source_hash = row.get("source_video_sha256")
    if not _is_hash(source_hash) or source_hash != meta.get("source_video_sha256"):
        errors.append("source_video_sha256 mismatch")
    expected_hw, metadata_hw = row.get("original_hw"), meta.get("original_hw")
    shape = getattr(image, "shape", ())
    image_hw = list(shape[:2]) if len(shape) >= 2 else None
    if (not _is_hw(expected_hw) or not _is_hw(metadata_hw)
            or list(expected_hw) != list(metadata_hw) or image_hw != list(expected_hw)):
        errors.append(f"original_hw mismatch: manifest={expected_hw!r}, source={metadata_hw!r}, decoded={image_hw!r}")
    if len(shape) != 3 or shape[2] != 3 or str(getattr(image, "dtype", "")) != "uint8":
        errors.append("decoded image must be native uint8 BGR with 3 channels")
    expected_pixels = row.get("pixel_sha256")
    if not _is_hash(expected_pixels):
        errors.append("pixel_sha256 must be a lowercase SHA256")
    elif not hasattr(image, "tobytes") or hashlib.sha256(image.tobytes()).hexdigest() != expected_pixels:
        errors.append("pixel_sha256 mismatch against decoded RGB source")
    expected_timestamp = row.get("timestamp_sec")
    if (not _is_timestamp(expected_timestamp) or not _is_timestamp(timestamp)
            or not math.isclose(expected_timestamp, timestamp, rel_tol=0, abs_tol=TIMESTAMP_TOLERANCE)):
        errors.append(f"timestamp_sec mismatch: manifest={expected_timestamp!r}, decoded={timestamp!r}")
    if not isinstance(source_kind, str) or source_kind not in TIMESTAMP_KINDS or row.get("timestamp_source") != source_kind:
        errors.append(f"timestamp_source mismatch: manifest={row.get('timestamp_source')!r}, decoded={source_kind!r}")
    return errors


def _read_exported_png(path):
    """只读文件；返回未改变位深/通道的 PNG BGR 像素和文件 SHA256。"""
    import cv2
    import numpy as np

    if path.suffix.lower() != ".png":
        raise ValueError(f"exported rgb_path must be PNG: {path}")
    payload = path.read_bytes()
    if not payload.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"exported PNG signature is invalid: {path}")
    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"exported PNG cannot be decoded: {path}")
    return image, hashlib.sha256(payload).hexdigest()


def _error(clip_id, frame_id, errors):
    return {"clip_id": clip_id, "frame_id": frame_id, "errors": list(errors)}


def _verify_clip(task):
    root, clip_id, rows = task
    errors = []
    verified_frames = 0
    for row in rows:
        reasons = _source_errors(row)
        for field in SOURCE_FIELDS:
            if row.get(field) != rows[0].get(field):
                reasons.append(f"inconsistent clip source field {field}")
        if not _is_nonnegative_int(row.get("frame_idx")):
            reasons.append("frame_idx must be a nonnegative integer")
        if reasons:
            errors.append(_error(clip_id, row.get("frame_id"), reasons))
    if errors:
        return {"verified_frames": 0, "errors": errors}
    indices = [row.get("frame_idx") for row in rows]
    if len(set(indices)) != len(indices):
        errors.append(_error(clip_id, None, ["duplicate frame_idx within clip manifests"]))
    if errors:
        return {"verified_frames": 0, "errors": errors}

    rows = sorted(rows, key=lambda row: row["frame_idx"])
    expected = {row["frame_idx"]: row for row in rows}
    decoded = set()
    try:
        from hia_source import open_video, decode_indices

        with open_video(rows[0]) as (cap, metadata):
            timestamp_sources = {}
            for index, timestamp, image in decode_indices(cap, sorted(expected), timestamp_sources=timestamp_sources):
                if index not in expected or index in decoded:
                    errors.append(_error(clip_id, None, [f"unexpected or duplicate decoded frame_idx {index}"]))
                    continue
                decoded.add(index)
                row = expected[index]
                reasons = compare_decoded(row, image, index, timestamp, timestamp_sources.get(index), metadata)
                try:
                    value = row.get("rgb_path")
                    if not isinstance(value, str) or not value:
                        raise ValueError("rgb_path must identify an exported PNG")
                    path = Path(value)
                    if not path.is_absolute():
                        path = Path(root) / path
                    exported, exported_file_hash = _read_exported_png(path)
                    exported_shape = getattr(exported, "shape", ())
                    if (len(exported_shape) != 3 or exported_shape[2] != 3
                            or str(getattr(exported, "dtype", "")) != "uint8"
                            or list(exported_shape[:2]) != row.get("original_hw")):
                        reasons.append("exported PNG original_hw/uint8 BGR dimensions mismatch")
                    exported_pixel_hash = hashlib.sha256(exported.tobytes()).hexdigest()
                    if exported_pixel_hash != row.get("pixel_sha256"):
                        reasons.append("exported PNG pixel_sha256 mismatch")
                    if exported_pixel_hash != hashlib.sha256(image.tobytes()).hexdigest():
                        reasons.append("exported PNG pixels differ from decoded RGB source")
                    if not _is_hash(row.get("rgb_sha256")) or exported_file_hash != row["rgb_sha256"]:
                        reasons.append("exported PNG rgb_sha256 file hash mismatch")
                except Exception as exc:
                    reasons.append(f"exported PNG read failed: {type(exc).__name__}: {exc}")
                if reasons:
                    errors.append(_error(clip_id, row.get("frame_id"), reasons))
                else:
                    verified_frames += 1
        missing = sorted(set(expected) - decoded)
        if missing:
            errors.append(_error(clip_id, None, [f"source decode omitted frame_idx values: {missing}"]))
    except Exception as exc:
        errors.append(_error(clip_id, None, [f"source decode failed: {type(exc).__name__}: {exc}"]))
    return {"verified_frames": verified_frames, "errors": errors}


def _initialize_worker():
    import cv2
    cv2.setNumThreads(1)


def _reject_constant(value):
    raise ValueError(f"non-finite JSON value: {value}")


def source_verify(release_root, workers=8):
    """按 clip 重解码三个发布清单。frames/clips 为目标数，verified_* 为通过数。"""
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    root = Path(release_root)
    groups = defaultdict(list)
    errors = []
    frame_count = 0
    seen_frame_ids = set()
    for split in SPLITS:
        path = root / "manifests" / f"{split}.jsonl"
        try:
            with path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line, parse_constant=_reject_constant)
                        json.dumps(row, allow_nan=False)
                        if not isinstance(row, dict):
                            raise ValueError("manifest row must be an object")
                        frame_count += 1
                        clip_id, frame_id = row.get("clip_id"), row.get("frame_id")
                        if not isinstance(clip_id, str) or not clip_id:
                            raise ValueError("clip_id must be a non-empty string")
                        if not isinstance(frame_id, str) or not frame_id:
                            raise ValueError("frame_id must be a non-empty string")
                        if frame_id in seen_frame_ids:
                            raise ValueError(f"duplicate frame_id across manifests: {frame_id}")
                        seen_frame_ids.add(frame_id)
                        groups[clip_id].append(row)
                    except Exception as exc:
                        errors.append(_error(None, None, [f"{path}:{line_number}: {type(exc).__name__}: {exc}"]))
        except Exception as exc:
            errors.append(_error(None, None, [f"manifest read failed: {path}: {type(exc).__name__}: {exc}"]))
    if not frame_count:
        errors.append(_error(None, None, ["release contains no manifest frames to verify"]))
    tasks = [(str(root), clip_id, rows) for clip_id, rows in sorted(groups.items())]
    verified_frames = verified_clips = 0
    if workers == 1:
        results = [_verify_clip(task) for task in tasks]
    elif tasks:
        results = []
        with ProcessPoolExecutor(max_workers=workers, initializer=_initialize_worker) as executor:
            jobs = {executor.submit(_verify_clip, task): task[1] for task in tasks}
            for job in as_completed(jobs):
                try:
                    results.append(job.result())
                except Exception as exc:
                    results.append({"verified_frames": 0, "errors": [
                        _error(jobs[job], None, [f"audit worker failed: {type(exc).__name__}: {exc}"])
                    ]})
    else:
        results = []
    for result in results:
        verified_frames += result["verified_frames"]
        verified_clips += not result["errors"]
        errors.extend(result["errors"])
    errors.sort(key=lambda item: (str(item["clip_id"]), str(item["frame_id"]), str(item["errors"])))
    return {
        "passed": not errors and verified_frames == frame_count and frame_count > 0,
        "frames": frame_count, "clips": len(groups), "verified_frames": verified_frames,
        "verified_clips": verified_clips, "errors": errors,
    }


def write_report_new(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--release", required=True)
    parser.add_argument("--out", required=True, help="New source_verification.json path; existing files are rejected")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    if Path(args.out).exists():
        raise FileExistsError(f"audit report already exists: {args.out}")
    report = source_verify(args.release, workers=args.workers)
    write_report_new(args.out, report)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
