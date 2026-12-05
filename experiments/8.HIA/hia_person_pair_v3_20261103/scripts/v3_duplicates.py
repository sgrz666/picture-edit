"""流式审核 V2 main_pass 帧：像素 SHA 直连，pHash 候选经原图 RGB 确认。

只读取 per-clip JSON 和图像，不写媒体、不调用身份或姿态模型。每次只保留一个
clip 的完整记录；全局索引只保留六字段薄行，原图解码后仅缓存有界 128×128 缩略图。
"""
from __future__ import annotations

from collections import OrderedDict, defaultdict
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np


BAND_WIDTHS = (13, 13, 13, 13, 12)
HAMMING_THRESHOLD = 4
RGB_MEAN_THRESHOLD = 15.0
MAE_THRESHOLD = 5.0
NCC_THRESHOLD = .995


def _record_paths(records_root):
    directory = Path(records_root)
    if (directory / "records").is_dir():
        directory /= "records"
    paths = sorted(directory.glob("*.json"))
    if not paths:
        raise ValueError("records_root contains no per-clip JSON records")
    return directory, paths


def _read_rgb(path):
    # imdecode + fromfile also handles Windows paths containing Chinese characters.
    try:
        encoded = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
    except (OSError, cv2.error) as exc:
        raise ValueError(f"cannot decode RGB image: {path}") from exc
    if image is None:
        raise ValueError(f"cannot decode RGB image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _phash64(rgb):
    # Match the existing V1 pHash convention, without importing its identity models.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    coefficients = cv2.dct(small)[:8, :8].ravel()
    bits = coefficients > np.median(coefficients[1:])
    bits[0] = False
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def image_fingerprint(native_bgr):
    """已解码 uint8 BGR 原图 -> pixel_sha256/phash64/rgb_mean。

    像素摘要沿用 V1/V2 pipeline 的原尺寸 BGR ndarray.tobytes() 语义；
    rgb_mean 为 RGB 顺序，pHash 与 V1 32×32 灰度 DCT 约定一致。
    """
    if not isinstance(native_bgr, np.ndarray) or native_bgr.dtype != np.uint8 \
            or native_bgr.ndim != 3 or native_bgr.shape[2] != 3 or not native_bgr.size:
        raise ValueError("image must be nonempty native uint8 BGR")
    rgb = cv2.cvtColor(native_bgr, cv2.COLOR_BGR2RGB)
    return {"pixel_sha256": hashlib.sha256(native_bgr.tobytes()).hexdigest(),
            "phash64": _phash64(rgb), "rgb_mean": list(reversed(cv2.mean(native_bgr)[:3]))}


def _hash_value(value):
    if isinstance(value, bool):
        raise ValueError("phash64 must be a 64-bit integer or 16 hex characters")
    if isinstance(value, int) and 0 <= value < 2 ** 64:
        return f"{value:016x}"
    if isinstance(value, str) and len(value) == 16 and all(c in "0123456789abcdefABCDEF" for c in value):
        return value.lower()
    raise ValueError("phash64 must be a 64-bit integer or 16 hex characters")


def _mean_value(value):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError("rgb_mean must contain three finite RGB values")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
           or not 0 <= v <= 255 for v in value):
        raise ValueError("rgb_mean must contain three finite RGB values")
    return [float(v) for v in value]


def iter_thin_rows(records_root, allowed_strata=None):
    """逐 clip 读入 JSON，仅 yield 六字段薄行；None 不限层，空集合不导出帧。

    records_root 可以是 pool 根目录或 records/。仅 quality.main_pass is True
    的帧参与；缺少 pixel_sha256/phash64/rgb_mean 时从原 PNG 计算。兼容
    RGBmean 别名，但薄行统一输出 rgb_mean。像素 SHA 沿用原尺寸 BGR bytes。RGB mean
    按原尺寸计算，pHash 是 32×32 灰度 DCT 的 64 位 hex。已有合法指纹复用。
    """
    directory, paths = _record_paths(records_root)
    if isinstance(allowed_strata, str):
        raise ValueError("allowed_strata must be a collection of stratum names or None")
    allowed = None if allowed_strata is None else set(allowed_strata)
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            record = json.load(handle)
        if not isinstance(record, dict) or not isinstance(record.get("frames"), list):
            raise ValueError(f"invalid per-clip record: {path}")
        record_clip = record.get("clip_id")
        seen_clip = record_clip
        for frame in record["frames"]:
            if not isinstance(frame, dict):
                raise ValueError(f"invalid frame in {path}")
            quality = frame.get("quality", {})
            if not isinstance(quality, dict) or quality.get("main_pass") is not True:
                continue
            if allowed is not None and quality.get("audit_stratum") not in allowed:
                continue
            for field in ("frame_id", "clip_id", "rgb_path"):
                if not isinstance(frame.get(field), str) or not frame[field]:
                    raise ValueError(f"invalid {field} in {path}")
            if seen_clip is None:
                seen_clip = frame["clip_id"]
            if frame["clip_id"] != seen_clip:
                raise ValueError(f"one per-clip record must contain one clip: {path}")
            rgb_path = Path(frame["rgb_path"])
            if not rgb_path.is_absolute():
                pool_path = directory.parent / rgb_path
                rgb_path = pool_path if pool_path.is_file() else directory / rgb_path
            phash, pixel_sha = frame.get("phash64"), frame.get("pixel_sha256")
            mean = frame.get("rgb_mean", frame.get("RGBmean"))
            computed = None
            if phash is None or mean is None or pixel_sha is None:
                computed = image_fingerprint(cv2.cvtColor(_read_rgb(rgb_path), cv2.COLOR_RGB2BGR))
            phash = computed["phash64"] if phash is None else _hash_value(phash)
            mean = computed["rgb_mean"] if mean is None else _mean_value(mean)
            if pixel_sha is None:
                pixel_sha = computed["pixel_sha256"]
            elif not isinstance(pixel_sha, str) or len(pixel_sha) != 64 or any(c not in "0123456789abcdefABCDEF" for c in pixel_sha):
                raise ValueError(f"invalid pixel_sha256 in {path}")
            yield {"frame_id": frame["frame_id"], "clip_id": frame["clip_id"], "rgb_path": str(rgb_path),
                   "pixel_sha256": pixel_sha.lower(), "phash64": phash, "rgb_mean": mean}


def _bands(value):
    shift = 0
    for width in BAND_WIDTHS:
        yield (value >> shift) & ((1 << width) - 1)
        shift += width


class _ThumbnailCache:
    def __init__(self, limit, stats):
        self.limit, self.stats = limit, stats
        self.values = OrderedDict()

    def get(self, path):
        if path in self.values:
            self.stats["thumbnail_cache_hits"] += 1
            self.values.move_to_end(path)
            return self.values[path]
        rgb = _read_rgb(path)
        thumbnail = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA)
        self.stats["thumbnail_loads"] += 1
        if len(self.values) == self.limit:
            self.values.popitem(last=False)
        self.values[path] = thumbnail
        self.stats["thumbnail_cache_peak"] = max(self.stats["thumbnail_cache_peak"], len(self.values))
        return thumbnail


def _similarity(a, b):
    left, right = a.astype(np.float64), b.astype(np.float64)
    mae = float(np.mean(np.abs(left - right)))
    ac, bc = left - left.mean(), right - right.mean()
    denominator = math.sqrt(float(np.sum(ac * ac)) * float(np.sum(bc * bc)))
    ncc = float(np.sum(ac * bc) / denominator) if denominator > 1.e-6 else (1.0 if mae == 0 else 0.0)
    return mae, max(-1.0, min(1.0, ncc))


def find_duplicate_links(records_root, allowed_strata=None, *, thumbnail_cache_size=64, max_evidence=1000):
    """返回 {links, stats, evidence}；links 可直接交给 finalize_v2。

    五段 13/13/13/13/12 位倒排桶覆盖所有 Hamming<=4 的候选，因为四个变化位
    至多影响四段。仅比较跨 clip 候选，不预建全体帧对。原 RGB 均值距离<=15
    后用原图 128×128 RGB 的 MAE<=5 且 NCC>=.995 确认，才输出近重复 clip 连边。
    相同像素 SHA 只存一个索引代表、直接连边，避免完全重复帧产生全连接证据。

    stats 对所有候选计数。evidence 按确定的处理顺序最多保留 max_evidence 条；
    stats.evidence_omitted 明示截断，links 始终完整。热桶可能有大量真实候选，
    不以候选上限丢召回；只有缩略图 LRU 和证据样本有界。
    """
    for name, value, minimum in (("thumbnail_cache_size", thumbnail_cache_size, 1), ("max_evidence", max_evidence, 0)):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    stats = {"frames_indexed": 0, "clips_indexed": 0, "pixel_sha_representatives": 0,
             "exact_pixel_links": 0, "bucket_memberships": 0, "bucket_candidate_pairs": 0,
             "candidate_count": 0, "image_confirmation_count": 0, "confirmed_near_duplicate_pairs": 0,
             "confirmed_clip_links": 0, "thumbnail_loads": 0, "thumbnail_cache_hits": 0,
             "thumbnail_cache_peak": 0, "thumbnail_cache_limit": thumbnail_cache_size,
             "evidence_omitted": 0, "hamming_threshold": HAMMING_THRESHOLD,
             "rgb_mean_threshold": RGB_MEAN_THRESHOLD, "mae_threshold": MAE_THRESHOLD,
             "ncc_threshold": NCC_THRESHOLD, "band_widths": list(BAND_WIDTHS)}
    rows, hashes, pixel_owner = [], [], {}
    buckets = [defaultdict(dict) for _ in BAND_WIDTHS]
    links, exact_links, clips, evidence = set(), set(), set(), []
    thumbnails = _ThumbnailCache(thumbnail_cache_size, stats)

    def retain(a, b, method, **metrics):
        if len(evidence) == max_evidence:
            stats["evidence_omitted"] += 1
            return
        evidence.append({"clip_a": a["clip_id"], "clip_b": b["clip_id"],
                         "frame_a": a["frame_id"], "frame_b": b["frame_id"],
                         "method": method, **metrics})

    for row in iter_thin_rows(records_root, allowed_strata):
        stats["frames_indexed"] += 1
        clips.add(row["clip_id"])
        owner = pixel_owner.get(row["pixel_sha256"])
        if owner is not None:
            previous = rows[owner]
            if previous["clip_id"] != row["clip_id"]:
                link = tuple(sorted((previous["clip_id"], row["clip_id"])))
                links.add(link)
                if link not in exact_links:
                    exact_links.add(link)
                    retain(previous, row, "pixel_sha256", confirmed=True,
                           pixel_sha256=row["pixel_sha256"])
            continue
        value = int(row["phash64"], 16)
        bands = tuple(_bands(value))
        candidates = set()
        for index, band in enumerate(bands):
            # Grouping within a bucket lets a long same-clip shot be skipped at once.
            for clip, members in buckets[index].get(band, {}).items():
                if clip != row["clip_id"]:
                    candidates.update(members)
        stats["bucket_candidate_pairs"] += len(candidates)
        for index in sorted(candidates):
            previous = rows[index]
            hamming = (hashes[index] ^ value).bit_count()
            if hamming > HAMMING_THRESHOLD:
                continue
            distance = math.dist(previous["rgb_mean"], row["rgb_mean"])
            if distance > RGB_MEAN_THRESHOLD:
                continue
            stats["candidate_count"] += 1
            a, b = thumbnails.get(previous["rgb_path"]), thumbnails.get(row["rgb_path"])
            mae, ncc = _similarity(a, b)
            stats["image_confirmation_count"] += 1
            confirmed = mae <= MAE_THRESHOLD and ncc >= NCC_THRESHOLD
            if confirmed:
                links.add(tuple(sorted((previous["clip_id"], row["clip_id"]))))
                stats["confirmed_near_duplicate_pairs"] += 1
            retain(previous, row, "phash64_rgb_mean_128_rgb", hamming=hamming,
                   rgb_mean_distance=distance, mae_128_rgb=mae, ncc_128_rgb=ncc,
                   confirmed=confirmed)
        position = len(rows)
        pixel_owner[row["pixel_sha256"]] = position
        rows.append(row)
        hashes.append(value)
        for index, band in enumerate(bands):
            buckets[index][band].setdefault(row["clip_id"], []).append(position)
        stats["bucket_memberships"] += len(BAND_WIDTHS)
    stats.update(clips_indexed=len(clips), pixel_sha_representatives=len(rows),
                 exact_pixel_links=len(exact_links), confirmed_clip_links=len(links))
    return {"links": [list(link) for link in sorted(links)], "stats": stats, "evidence": evidence}

