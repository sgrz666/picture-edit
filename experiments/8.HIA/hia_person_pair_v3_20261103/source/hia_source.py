"""HIA RGB ZIP 清点、稳定抽样和无临时媒体的内存解码。"""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
import hashlib
import math
import operator
import os
from pathlib import Path, PurePosixPath
import random
from typing import Any, Iterable, Iterator, Mapping, MutableMapping
import warnings
import zipfile


DEFAULT_SEED = 20261026
EDGE_SECONDS = 0.15


def _row_sort_key(row: Mapping[str, Any]) -> tuple:
    clip_id = str(row["clip_id"])
    clip_key = (0, int(clip_id), clip_id) if clip_id.isdecimal() else (1, 0, clip_id)
    return (*clip_key, str(row.get("shard", "")), str(row.get("member", "")))


def inventory(raw_root: str | os.PathLike) -> list[dict[str, Any]]:
    """只读 videos/*.zip 的中央目录；不解压任何视频。

    source_key 相对 raw_root，因而拷贝同一原库到不同挂载点后仍稳定。
    不把 25,000 写成硬编码：调用方应核对完整库的预期数量。
    """
    video_root = Path(raw_root) / "videos"
    shards = sorted(path for path in video_root.glob("*.zip") if path.is_file())
    if not shards:
        raise FileNotFoundError(f"no video ZIP shards found in {video_root}")
    rows = []
    seen_ids: set[str] = set()
    for zip_path in shards:
        with zipfile.ZipFile(zip_path) as archive:
            for info in archive.infolist():
                member_path = PurePosixPath(info.filename)
                if info.is_dir() or member_path.suffix.lower() != ".mp4":
                    continue
                clip_id = member_path.stem
                if clip_id in seen_ids:
                    raise ValueError(f"duplicate clip_id {clip_id!r} in {zip_path}: {info.filename}")
                seen_ids.add(clip_id)
                rows.append({
                    "clip_id": clip_id,
                    "shard": zip_path.stem,
                    "zip_path": str(zip_path.resolve()),
                    "member": info.filename,
                    "source_key": f"videos/{zip_path.name}::{info.filename}",
                    "uncompressed_bytes": int(info.file_size),
                    "crc": int(info.CRC),
                })
    return sorted(rows, key=_row_sort_key)


def _nonnegative_integer(value: Any, name: str) -> int:
    try:
        converted = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a nonnegative integer") from exc
    if isinstance(value, bool) or converted < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return converted


def stratified_sample(
    rows: Iterable[Mapping[str, Any]], per_shard: int, seed: int = DEFAULT_SEED
) -> list[dict[str, Any]]:
    """每个 shard 使用独立确定性 seed；输入顺序和其他 shard 不改变抽样。"""
    per_shard = _nonnegative_integer(per_shard, "per_shard")
    grouped = defaultdict(list)
    for row in rows:
        grouped[str(row["shard"])].append(row)
    selected = []
    for shard in sorted(grouped):
        candidates = sorted(grouped[shard], key=_row_sort_key)
        # 不使用 Python hash()：它在不同进程之间会随机化。
        digest = hashlib.sha256(f"{seed}\0{shard}".encode("utf-8")).digest()
        rng = random.Random(int.from_bytes(digest, "big"))
        rng.shuffle(candidates)
        selected.extend(dict(row) for row in candidates[:per_shard])
    return sorted(selected, key=_row_sort_key)


@contextmanager
def open_video(row: Mapping[str, Any]) -> Iterator[tuple[Any, dict[str, Any]]]:
    """把单个 RGB ZIP 成员读进 Linux memfd，返回 (capture, metadata)。

    不落地临时视频；不支持 memfd 的平台明确失败，不切换到磁盘临时文件。
    原始 ZIP 永远以只读模式打开。退出 with（包括消费者异常）只 release
    capture 并 close 本次创建的匿名 fd。
    """
    if not hasattr(os, "memfd_create"):
        raise RuntimeError("open_video requires Linux os.memfd_create; no temporary-media fallback")
    import cv2

    member = str(row["member"])
    if PurePosixPath(member).suffix.lower() != ".mp4" or member.endswith("/"):
        raise ValueError(f"source member must be an MP4: {member!r}")
    with zipfile.ZipFile(row["zip_path"]) as archive:
        matches = [info for info in archive.infolist() if info.filename == member]
        if len(matches) != 1 or matches[0].is_dir():
            raise ValueError(f"source member must identify exactly one video: {member!r}")
        info = matches[0]
        for field, actual in (("uncompressed_bytes", info.file_size), ("crc", info.CRC)):
            if field in row and int(row[field]) != actual:
                raise ValueError(f"source {field} no longer matches inventory: {member!r}")
        payload = archive.read(info)
    video_sha256 = hashlib.sha256(payload).hexdigest()
    fd = None
    cap = None
    try:
        fd = os.memfd_create("hia-rgb", getattr(os, "MFD_CLOEXEC", 0))
        remaining = memoryview(payload)
        while remaining:
            count = os.write(fd, remaining)
            if count <= 0:
                raise OSError("memfd write made no progress")
            remaining = remaining[count:]
        del remaining, payload
        os.lseek(fd, 0, os.SEEK_SET)
        # One FFmpeg decode thread per clip avoids hundreds of hidden threads in a worker pool.
        cap = cv2.VideoCapture(f"/proc/self/fd/{fd}", cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        if not cap.isOpened():
            raise RuntimeError(f"could not open RGB member {member!r} from memfd")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        height = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        width = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"invalid RGB fps for {member!r}: {fps}")
        if any(not math.isfinite(value) or value < 1 for value in (frame_count, height, width)):
            raise ValueError(f"invalid RGB frame count/dimensions for {member!r}")
        yield cap, {
            "source_video_sha256": video_sha256,
            "fps": fps,
            "n_frames": int(round(frame_count)),
            "original_hw": [int(round(height)), int(round(width))],
        }
    finally:
        try:
            if cap is not None:
                cap.release()
        finally:
            if fd is not None:
                os.close(fd)


def sample_indices(
    n_frames: int, fps: float, sample_fps: float = 2, max_frames: int = 40
) -> list[int]:
    """在 RGB 原帧时间轴均匀取索引，头尾各避开 0.15 秒。

    使用 [0.15, n_frames / fps - 0.15)；保护区后没有可用帧时返回空。
    只有一个候选时选中点；超出上限时仍覆盖完整可用时间段。
    """
    n_frames = _nonnegative_integer(n_frames, "n_frames")
    max_frames = _nonnegative_integer(max_frames, "max_frames")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    if not math.isfinite(sample_fps) or sample_fps <= 0:
        raise ValueError("sample_fps must be finite and positive")
    if not n_frames or not max_frames:
        return []
    first = math.ceil(EDGE_SECONDS * fps)
    last = min(n_frames - 1, math.ceil(n_frames - EDGE_SECONDS * fps) - 1)
    if first > last:
        return []
    desired = max(1, math.ceil((n_frames / fps - 2 * EDGE_SECONDS) * sample_fps))
    count = min(max_frames, last - first + 1, desired)
    if count == 1:
        return [(first + last) // 2]
    return [first + round(index * (last - first) / (count - 1)) for index in range(count)]


def decode_indices(
    cap: Any,
    indices: Iterable[int],
    *,
    timestamp_sources: MutableMapping[int, str] | None = None,
) -> Iterator[tuple[int, float, Any]]:
    """逐序解码指定 RGB 索引，yield (frame_idx, timestamp_sec, BGR image)。

    使用 grab 跳过未选择帧，避免关键帧随机定位改变逻辑帧号。先校验完整索引
    列表（严格递增、无重复、不越界）。解码失败、帧号不符立即报错。
    PTS 来自读取该 RGB 帧后的 CAP_PROP_POS_MSEC；无效或非递增则显式记录
    index_over_fps_fallback。调用方传 timestamp_sources 可逐帧保存标记；不传时
    fallback 发 RuntimeWarning，避免把估计时间静默记成真实 PTS。真实 PTS 与
    fallback 均须严格晚于上一输出；推算时间仍不递增时立即报错。
    """
    import cv2

    if not cap.isOpened():
        raise RuntimeError("RGB capture is not open")
    frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(frame_count) or frame_count < 1:
        raise ValueError("invalid RGB frame count")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("invalid RGB fps")
    n_frames = int(round(frame_count))
    requested = [_nonnegative_integer(index, "indices") for index in indices]
    if requested != sorted(set(requested)) or any(index >= n_frames for index in requested):
        raise ValueError("indices must be unique, strictly increasing, and inside the RGB frame count")
    if not requested:
        return
    current_position = float(cap.get(cv2.CAP_PROP_POS_FRAMES))
    if not math.isfinite(current_position) or abs(current_position) > 0.1:
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
            raise RuntimeError("could not reset RGB capture to frame 0")
        if abs(float(cap.get(cv2.CAP_PROP_POS_FRAMES))) > 0.1:
            raise RuntimeError("RGB capture did not reset to frame 0")
    current_index = 0
    last_emitted_timestamp = None
    warned_fallback = False
    for frame_idx in requested:
        while current_index < frame_idx:
            if not cap.grab():
                raise RuntimeError(f"RGB decode failed while skipping frame {current_index}")
            current_index += 1
        success, image = cap.read()
        if not success or image is None or not getattr(image, "size", 0):
            raise RuntimeError(f"RGB decode failed at frame {frame_idx}")
        current_index += 1
        position = float(cap.get(cv2.CAP_PROP_POS_FRAMES))
        if not math.isfinite(position) or abs(position - current_index) > 0.1:
            raise RuntimeError(f"RGB decoded index mismatch at frame {frame_idx}: position={position}")
        pts_sec = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
        valid_pts = (
            math.isfinite(pts_sec)
            and pts_sec >= 0
            and (frame_idx == 0 or pts_sec > 0)
            and (last_emitted_timestamp is None or pts_sec > last_emitted_timestamp)
        )
        if valid_pts:
            timestamp_sec = pts_sec
            timestamp_source = "cap_prop_pos_msec"
        else:
            timestamp_sec = frame_idx / fps
            if last_emitted_timestamp is not None and timestamp_sec <= last_emitted_timestamp:
                raise RuntimeError(
                    f"nonmonotonic RGB timestamp fallback at frame {frame_idx}: "
                    f"frame_idx/fps={timestamp_sec}, previous={last_emitted_timestamp}"
                )
            timestamp_source = "index_over_fps_fallback"
            if timestamp_sources is None and not warned_fallback:
                warnings.warn(
                    "RGB PTS unavailable or nonmonotonic; timestamp fallback uses frame_idx / fps",
                    RuntimeWarning,
                    stacklevel=2,
                )
                warned_fallback = True
        if timestamp_sources is not None:
            timestamp_sources[frame_idx] = timestamp_source
        last_emitted_timestamp = timestamp_sec
        yield frame_idx, timestamp_sec, image
