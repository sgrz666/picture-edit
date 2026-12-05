"""只读溯源验收契约；不创建任何视频或 PNG 媒体文件。"""

from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


AUDIT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "hia_audit.py"


def load_audit():
    assert AUDIT_PATH.is_file(), "hia_audit.py has not been implemented"
    spec = importlib.util.spec_from_file_location("hia_audit_under_test", AUDIT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sample():
    image = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
    meta = {"source_video_sha256": "a" * 64, "original_hw": [3, 4], "n_frames": 10, "fps": 25.0}
    row = {
        "frame_id": "000001_000002", "clip_id": "000001", "frame_idx": 2,
        "shard": "rgb_00", "zip_path": "/raw/videos/rgb_00.zip", "member": "rgb/000001.mp4",
        "source_key": "videos/rgb_00.zip::rgb/000001.mp4", "crc": 1234,
        "source_video_sha256": "a" * 64, "original_hw": [3, 4],
        "pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
        "timestamp_sec": 0.08, "timestamp_source": "cap_prop_pos_msec",
        "rgb_path": "images/000001_000002.png", "rgb_sha256": "b" * 64,
    }
    return row, image, meta


def compare(audit, row, image, meta, **overrides):
    return audit.compare_decoded(
        row, image, overrides.get("index", 2), overrides.get("timestamp", 0.08),
        overrides.get("source_kind", "cap_prop_pos_msec"), meta,
    )


def test_compare_accepts_exact_original_bgr_pixels_and_small_timestamp_tolerance():
    audit = load_audit()
    row, image, meta = sample()
    assert compare(audit, row, image, meta) == []
    assert compare(audit, row, image, meta, timestamp=0.080099) == []


@pytest.mark.parametrize("change,expected", [
    ("index", "frame_idx"), ("row_size", "original_hw"), ("meta_size", "original_hw"),
    ("image_size", "original_hw"), ("pixels", "pixel_sha256"),
    ("video_hash", "source_video_sha256"), ("timestamp", "timestamp_sec"),
    ("timestamp_kind", "timestamp_source"), ("nan_timestamp", "timestamp_sec"),
])
def test_compare_rejects_mismatched_source_frame(change, expected):
    audit = load_audit()
    row, image, meta = sample()
    options = {}
    if change == "index":
        options["index"] = 3
    elif change == "row_size":
        row["original_hw"] = [4, 3]
    elif change == "meta_size":
        meta["original_hw"] = [4, 3]
    elif change == "image_size":
        image = image[:2]
    elif change == "pixels":
        image = image.copy()
        image[0, 0, 0] += 1
    elif change == "video_hash":
        row["source_video_sha256"] = "c" * 64
    elif change == "timestamp":
        options["timestamp"] = 0.081
    elif change == "timestamp_kind":
        options["source_kind"] = "index_over_fps_fallback"
    else:
        row["timestamp_sec"] = float("nan")
    errors = compare(audit, row, image, meta, **options)
    assert errors and any(expected in error for error in errors)


@pytest.mark.parametrize("field", ["source_key", "member", "zip_path", "crc"])
def test_compare_requires_complete_zip_provenance(field):
    audit = load_audit()
    row, image, meta = sample()
    del row[field]
    assert any(field in error for error in compare(audit, row, image, meta))


def test_compare_rejects_invalid_timestamp_source_type():
    audit = load_audit()
    row, image, meta = sample()
    errors = compare(audit, row, image, meta, source_kind=[])
    assert any("timestamp_source" in error for error in errors)


@pytest.mark.parametrize("field,value", [
    ("source_key", "videos/other.zip::rgb/000001.mp4"),
    ("member", "rgb/000099.mp4"), ("shard", "other"), ("crc", -1),
])
def test_compare_rejects_wrong_zip_identity(field, value):
    audit = load_audit()
    row, image, meta = sample()
    row[field] = value
    assert any(field in error for error in compare(audit, row, image, meta))


def write_manifests(root, rows):
    folder = root / "manifests"
    folder.mkdir()
    for split in ("train", "val", "test"):
        lines = rows if split == "train" else []
        (folder / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in lines), encoding="utf-8")


def install_fake_decode(monkeypatch, images, meta):
    decoded_indices = []

    @contextmanager
    def open_video(row):
        yield object(), meta

    def decode_indices(cap, indices, *, timestamp_sources):
        decoded_indices.append(list(indices))
        for index in indices:
            timestamp_sources[index] = "cap_prop_pos_msec"
            yield index, index / 25, images[index]

    monkeypatch.setitem(sys.modules, "hia_source", SimpleNamespace(open_video=open_video, decode_indices=decode_indices))
    return decoded_indices


def test_source_verify_decodes_each_clip_once_and_checks_each_exported_png(tmp_path, monkeypatch):
    audit = load_audit()
    row, image, meta = sample()
    later = {**row, "frame_id": "000001_000004", "frame_idx": 4, "timestamp_sec": .16,
             "rgb_path": "images/000001_000004.png"}
    write_manifests(tmp_path, [later, row])
    calls = install_fake_decode(monkeypatch, {2: image, 4: image}, meta)
    read_paths = []

    def read_export(path):
        read_paths.append(path)
        return image.copy(), "b" * 64

    monkeypatch.setattr(audit, "_read_exported_png", read_export)
    result = audit.source_verify(tmp_path, workers=1)
    assert result["passed"] is True
    assert result["frames"] == result["verified_frames"] == 2
    assert result["clips"] == result["verified_clips"] == 1
    assert result["errors"] == []
    assert calls == [[2, 4]]
    assert set(read_paths) == {tmp_path / row["rgb_path"], tmp_path / later["rgb_path"]}


def test_source_verify_rejects_tampered_exported_pixels(tmp_path, monkeypatch):
    audit = load_audit()
    row, image, meta = sample()
    write_manifests(tmp_path, [row])
    install_fake_decode(monkeypatch, {2: image}, meta)
    monkeypatch.setattr(audit, "_read_exported_png", lambda path: (np.zeros_like(image), "b" * 64))
    result = audit.source_verify(tmp_path, workers=1)
    assert result["passed"] is False
    assert result["verified_frames"] == 0
    assert any("PNG" in str(error) and "pixel" in str(error) for error in result["errors"])


def test_source_verify_rejects_inconsistent_clip_source_before_decode(tmp_path, monkeypatch):
    audit = load_audit()
    row, image, meta = sample()
    other = {**row, "frame_id": "000001_000004", "frame_idx": 4, "crc": 999}
    write_manifests(tmp_path, [row, other])
    calls = install_fake_decode(monkeypatch, {2: image, 4: image}, meta)
    result = audit.source_verify(tmp_path, workers=1)
    assert result["passed"] is False
    assert any("crc" in str(error) for error in result["errors"])
    assert calls == []


def test_source_verify_reports_malformed_frame_index_without_crashing(tmp_path, monkeypatch):
    audit = load_audit()
    row, image, meta = sample()
    row["frame_idx"] = []
    write_manifests(tmp_path, [row])
    calls = install_fake_decode(monkeypatch, {}, meta)
    result = audit.source_verify(tmp_path, workers=1)
    assert result["passed"] is False
    assert any("frame_idx" in str(error) for error in result["errors"])
    assert calls == []


def test_source_verify_rejects_missing_manifest_and_empty_release(tmp_path):
    audit = load_audit()
    result = audit.source_verify(tmp_path, workers=1)
    assert result["passed"] is False
    assert result["frames"] == result["clips"] == 0
    assert result["errors"]


def test_new_report_never_overwrites_existing_file(tmp_path):
    audit = load_audit()
    output = tmp_path / "source_verification.json"
    expected = {"passed": True, "frames": 1, "clips": 1, "errors": []}
    audit.write_report_new(output, expected)
    with pytest.raises(FileExistsError):
        audit.write_report_new(output, {"passed": False})
    assert json.loads(output.read_text(encoding="utf-8")) == expected
