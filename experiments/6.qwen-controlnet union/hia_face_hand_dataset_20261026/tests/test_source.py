"""HIA 来源契约；ZIP fixture 只有伪字节，不创建或解码媒体。"""

import binascii
import hashlib
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import pytest


SOURCE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "hia_source.py"


def load_source():
    assert SOURCE_PATH.is_file(), "hia_source.py has not been implemented"
    spec = importlib.util.spec_from_file_location("hia_source_under_test", SOURCE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_zip(path, members):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for member, content in members:
            archive.writestr(member, content)


def test_inventory_uses_only_video_zip_mp4_members_and_stable_ids(tmp_path, monkeypatch):
    source = load_source()
    write_zip(tmp_path / "videos" / "b.zip", [
        ("rgb/000010.mp4", b"ten"),
        ("rgb/000002.MP4", b"two"),
        ("README.txt", b"ignore"),
        ("rgb/000003.mp4/", b""),
        ("rgb/000011.mp4.json", b"ignore"),
    ])
    write_zip(tmp_path / "videos" / "a.zip", [("000001.mp4", b"one")])
    write_zip(tmp_path / "poses" / "a.zip", [("000099.mp4", b"pose")])

    def no_payload_reads(*args, **kwargs):
        pytest.fail("inventory must inspect only the ZIP central directory")

    monkeypatch.setattr(zipfile.ZipFile, "read", no_payload_reads)
    rows = source.inventory(tmp_path)

    assert [row["clip_id"] for row in rows] == ["000001", "000002", "000010"]
    row = rows[1]
    assert row["shard"] == "b"
    assert Path(row["zip_path"]) == tmp_path / "videos" / "b.zip"
    assert row["member"] == "rgb/000002.MP4"
    assert row["source_key"] == "videos/b.zip::rgb/000002.MP4"
    assert row["uncompressed_bytes"] == 3
    assert row["crc"] == binascii.crc32(b"two")


def test_inventory_rejects_duplicate_clip_ids(tmp_path):
    source = load_source()
    write_zip(tmp_path / "videos" / "a.zip", [("rgb/000001.mp4", b"a")])
    write_zip(tmp_path / "videos" / "b.zip", [("other/000001.mp4", b"b")])
    with pytest.raises(ValueError, match="duplicate clip_id"):
        source.inventory(tmp_path)


def test_inventory_requires_video_shards(tmp_path):
    source = load_source()
    with pytest.raises(FileNotFoundError, match="ZIP"):
        source.inventory(tmp_path)


def sample_rows():
    return [
        {"clip_id": f"{index:06d}", "shard": shard, "source_key": f"{shard}/{index}"}
        for shard, start in [("a", 0), ("b", 100)]
        for index in range(start, start + 20)
    ]


def test_sample_is_deterministic_under_row_order_and_independent_shards():
    source = load_source()
    rows = sample_rows()
    selected = source.stratified_sample(rows, per_shard=5)
    assert selected == source.stratified_sample(list(reversed(rows)), per_shard=5)
    assert len(selected) == 10
    assert len({row["source_key"] for row in selected}) == 10
    assert [row for row in selected if row["shard"] == "a"] == source.stratified_sample(
        [row for row in rows if row["shard"] == "a"], per_shard=5
    )
    assert selected != source.stratified_sample(rows, per_shard=5, seed=7)


def test_sample_handles_small_shards_and_rejects_invalid_count():
    source = load_source()
    rows = sample_rows()[:2]
    assert source.stratified_sample(rows, per_shard=9) == rows
    assert source.stratified_sample(rows, per_shard=0) == []
    with pytest.raises(ValueError, match="per_shard"):
        source.stratified_sample(rows, per_shard=-1)


def test_sample_expansion_is_a_strict_superset():
    source = load_source()
    rows = [{"clip_id": f"{index:06d}", "shard": "a"} for index in range(100)]
    for seed in range(30):
        small = source.stratified_sample(rows, per_shard=4, seed=seed)
        expanded = source.stratified_sample(rows, per_shard=40, seed=seed)
        assert {row["clip_id"] for row in small} < {row["clip_id"] for row in expanded}


def test_sample_indices_span_rgb_timeline_and_avoid_edges():
    source = load_source()
    indices = source.sample_indices(300, 30.0)
    assert len(indices) == 20
    assert indices[0] == 5
    assert indices[-1] == 295
    assert indices == sorted(set(indices))
    assert all(0.15 <= index / 30.0 < 10.0 - 0.15 for index in indices)
    gaps = [b - a for a, b in zip(indices, indices[1:])]
    assert max(gaps) - min(gaps) <= 1


def test_sample_indices_cap_count_without_repeating_indices():
    source = load_source()
    assert len(source.sample_indices(3000, 30, max_frames=40)) == 40
    indices = source.sample_indices(12, 30, sample_fps=100)
    assert indices == [5, 6, 7]
    assert source.sample_indices(300, 30, max_frames=1) == [150]


@pytest.mark.parametrize("n_frames,fps,expected", [(0, 30, []), (1, 30, []), (8, 30, []), (9, 30, []), (10, 30, [5]), (4, 2, [1, 2, 3])])
def test_sample_indices_short_clip_boundaries(n_frames, fps, expected):
    assert load_source().sample_indices(n_frames, fps) == expected


@pytest.mark.parametrize("kwargs", [
    {"n_frames": -1, "fps": 30},
    {"n_frames": 10, "fps": 0},
    {"n_frames": 10, "fps": float("nan")},
    {"n_frames": 10, "fps": 30, "sample_fps": 0},
    {"n_frames": 10, "fps": 30, "max_frames": -1},
])
def test_sample_indices_reject_invalid_metadata(kwargs):
    with pytest.raises(ValueError):
        load_source().sample_indices(**kwargs)


class FakeCapture:
    """仅模拟 capture 协议；不编码、读取或创建任何媒体文件。"""

    def __init__(self, *, pts=None, fail_at=None):
        self.position = 0
        self.pts = pts or {0: 0, 2: 82, 4: 171}
        self.fail_at = fail_at
        self.released = False
        self.image = SimpleNamespace(shape=(2, 3, 3), size=18)

    def isOpened(self):
        return not self.released

    def get(self, prop):
        return {
            1: 25.0, 2: 10.0, 3: 2.0, 4: 3.0,
            5: float(self.position), 6: self.pts.get(self.position - 1, 0),
        }[prop]

    def set(self, prop, value):
        assert prop == 5
        self.position = int(value)
        return True

    def read(self):
        if self.position == self.fail_at:
            return False, None
        self.position += 1
        return True, self.image

    def grab(self):
        if self.position == self.fail_at:
            return False
        self.position += 1
        return True

    def release(self):
        self.released = True


def fake_cv2(monkeypatch, cap=None):
    module = SimpleNamespace(
        CAP_PROP_FPS=1, CAP_PROP_FRAME_COUNT=2, CAP_PROP_FRAME_HEIGHT=3,
        CAP_PROP_FRAME_WIDTH=4, CAP_PROP_POS_FRAMES=5, CAP_PROP_POS_MSEC=6,
        CAP_FFMPEG=7, CAP_PROP_N_THREADS=8,
    )
    if cap is not None:
        def video_capture(path, backend, params):
            assert path.startswith("/proc/self/fd/")
            assert backend == module.CAP_FFMPEG
            assert params == [module.CAP_PROP_N_THREADS, 1]
            return cap

        module.VideoCapture = video_capture
    monkeypatch.setitem(sys.modules, "cv2", module)
    return module


def test_decode_returns_requested_rgb_indices_and_real_pts(monkeypatch):
    source = load_source()
    fake_cv2(monkeypatch)
    cap = FakeCapture()
    sources = {}
    decoded = list(source.decode_indices(cap, [0, 2, 4], timestamp_sources=sources))
    assert [(index, timestamp) for index, timestamp, _ in decoded] == [(0, 0.0), (2, 0.082), (4, 0.171)]
    assert all(image is cap.image for _, _, image in decoded)
    assert sources == {0: "cap_prop_pos_msec", 2: "cap_prop_pos_msec", 4: "cap_prop_pos_msec"}


def test_decode_explicitly_marks_timestamp_fallback(monkeypatch):
    source = load_source()
    fake_cv2(monkeypatch)
    sources = {}
    decoded = list(source.decode_indices(FakeCapture(pts={2: float("nan")}), [2], timestamp_sources=sources))
    assert decoded[0][1] == 2 / 25
    assert sources == {2: "index_over_fps_fallback"}
    with pytest.warns(RuntimeWarning, match="fallback"):
        list(source.decode_indices(FakeCapture(pts={2: 0}), [2]))


@pytest.mark.parametrize("recovered_pts_msec", [40, 80])
def test_decode_recovered_pts_must_follow_last_emitted_fallback(monkeypatch, recovered_pts_msec):
    source = load_source()
    fake_cv2(monkeypatch)
    cap = FakeCapture(pts={0: 0, 2: float("nan"), 4: recovered_pts_msec, 6: 250})
    sources = {}
    decoded = list(source.decode_indices(cap, [0, 2, 4, 6], timestamp_sources=sources))
    assert [timestamp for _, timestamp, _ in decoded] == [0.0, 0.08, 0.16, 0.25]
    assert sources == {
        0: "cap_prop_pos_msec", 2: "index_over_fps_fallback",
        4: "index_over_fps_fallback", 6: "cap_prop_pos_msec",
    }


def test_decode_rejects_nonmonotonic_nominal_fallback(monkeypatch):
    source = load_source()
    fake_cv2(monkeypatch)
    cap = FakeCapture(pts={2: 200, 4: float("nan")})
    sources = {}
    frames = source.decode_indices(cap, [2, 4], timestamp_sources=sources)
    assert next(frames)[1] == 0.2
    with pytest.raises(RuntimeError, match="nonmonotonic.*fallback.*4"):
        next(frames)
    assert 4 not in sources


@pytest.mark.parametrize("indices", [[-1], [10], [2, 2], [3, 1], [1.5]])
def test_decode_rejects_invalid_rgb_indices(monkeypatch, indices):
    source = load_source()
    fake_cv2(monkeypatch)
    cap = FakeCapture()
    with pytest.raises(ValueError, match="indices"):
        list(source.decode_indices(cap, indices))
    assert cap.position == 0


def test_decode_fails_loudly_on_incomplete_decode(monkeypatch):
    source = load_source()
    fake_cv2(monkeypatch)
    with pytest.raises(RuntimeError, match="decode.*2"):
        list(source.decode_indices(FakeCapture(fail_at=2), [2]))


def test_open_video_checks_single_zip_member_hash_and_closes_on_error(tmp_path, monkeypatch):
    source = load_source()
    archive_path = tmp_path / "videos" / "a.zip"
    write_zip(archive_path, [("000001.mp4", b"fake-video-bytes"), ("000002.mp4", b"other")])
    row = source.inventory(tmp_path)[0]
    cap = FakeCapture()
    fake_cv2(monkeypatch, cap)
    written = bytearray()
    closed = []
    monkeypatch.setattr(source.os, "memfd_create", lambda *args: 123, raising=False)
    monkeypatch.setattr(source.os, "write", lambda fd, data: (written.extend(data), len(data))[1])
    monkeypatch.setattr(source.os, "lseek", lambda *args: 0)
    monkeypatch.setattr(source.os, "close", lambda fd: closed.append(fd))

    with pytest.raises(RuntimeError, match="consumer failed"):
        with source.open_video(row) as (actual_cap, metadata):
            assert actual_cap is cap
            assert metadata["source_video_sha256"] == hashlib.sha256(b"fake-video-bytes").hexdigest()
            assert metadata["fps"] == 25.0
            assert metadata["n_frames"] == 10
            assert metadata["original_hw"] == [2, 3]
            assert bytes(written) == b"fake-video-bytes"
            raise RuntimeError("consumer failed")
    assert cap.released
    assert closed == [123]


def test_open_video_rejects_inventory_mismatch_before_memfd(tmp_path, monkeypatch):
    source = load_source()
    write_zip(tmp_path / "videos" / "a.zip", [("000001.mp4", b"fake")])
    row = source.inventory(tmp_path)[0]
    row["crc"] += 1
    fake_cv2(monkeypatch, FakeCapture())
    monkeypatch.setattr(source.os, "memfd_create", lambda *args: pytest.fail("must validate provenance first"), raising=False)
    with pytest.raises(ValueError, match="crc"):
        with source.open_video(row):
            pytest.fail("mismatched source opened")
