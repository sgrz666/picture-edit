"""全量导出帧的跨 clip 近重复候选与原图确认；不运行任何模型。"""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest


MODULE = Path(__file__).resolve().parents[1] / "scripts" / "v2_duplicates.py"


@pytest.fixture(scope="module")
def duplicates():
    assert MODULE.is_file(), "V2 needs its independent streaming duplicate audit"
    spec = importlib.util.spec_from_file_location("v2_duplicates", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def pool(tmp_path):
    records = tmp_path / "records"
    records.mkdir()

    def write(clip, image, *, frame="0", phash=None, mean=None, pixel_sha=None,
              main_pass=True, stratum="clear"):
        path = tmp_path / f"{clip}_{frame}.png"
        Image.fromarray(image).save(path)
        row = {"frame_id": f"{clip}:{frame}", "clip_id": clip, "rgb_path": str(path),
               "quality": {"main_pass": main_pass, "audit_stratum": stratum},
               "candidate": [[0, 0]] * 134}
        if phash is not None:
            row["phash64"] = f"{phash:016x}"
        if mean is not None:
            row["rgb_mean"] = list(mean)
        if pixel_sha is not None:
            row["pixel_sha256"] = pixel_sha
        record = records / f"{clip}.json"
        values = json.loads(record.read_text())["frames"] if record.exists() else []
        values.append(row)
        record.write_text(json.dumps({"clip_id": clip, "frames": values}), encoding="utf-8")
        return row

    return tmp_path, records, write


def scene():
    yy, xx = np.mgrid[:160, :192]
    channels = [110 + 35 * np.sin(xx * .13) + 25 * np.cos(yy * .17),
                120 + 25 * np.sin((xx + yy) * .11),
                130 + 30 * np.cos((xx - yy) * .09)]
    return np.stack(channels, axis=-1).astype(np.uint8)


def test_four_changed_bits_distributed_across_four_bands_are_still_found(duplicates, pool):
    _, records, write = pool
    base = 0x1234567890ABCDEF
    changed = base ^ sum(1 << shift for shift in (0, 13, 26, 39))
    write("a", scene(), phash=base, mean=(110, 120, 130), pixel_sha="a" * 64)
    write("b", scene() + 1, phash=changed, mean=(111, 121, 131), pixel_sha="b" * 64)

    result = duplicates.find_duplicate_links(records)

    assert result["links"] == [["a", "b"]]
    assert result["stats"]["candidate_count"] == 1
    assert result["stats"]["confirmed_near_duplicate_pairs"] == 1
    assert result["evidence"][0]["hamming"] == 4
    assert result["evidence"][0]["confirmed"] is True


def test_similar_mean_different_background_must_not_confirm(duplicates, pool):
    _, records, write = pool
    image = np.full((128, 128, 3), 40, dtype=np.uint8)
    image[:, :64] = 200
    different = image[:, ::-1].copy()
    # Deliberately force a candidate collision: original pixels must decide.
    write("left", image, phash=0x1234, mean=(120, 120, 120), pixel_sha="a" * 64)
    write("right", different, phash=0x1234, mean=(120, 120, 120), pixel_sha="b" * 64)

    result = duplicates.find_duplicate_links(records)

    assert result["links"] == []
    assert result["stats"]["candidate_count"] == 1
    assert result["stats"]["confirmed_near_duplicate_pairs"] == 0
    assert result["evidence"][0]["mae_128_rgb"] > 5
    assert result["evidence"][0]["ncc_128_rgb"] < .995
    assert result["evidence"][0]["confirmed"] is False


def test_true_near_duplicates_compute_missing_fingerprints_and_link(duplicates, pool):
    root, _, write = pool
    write("a", scene())
    write("b", scene() + 2)

    result = duplicates.find_duplicate_links(root)

    assert result["links"] == [["a", "b"]]
    assert result["stats"]["frames_indexed"] == 2
    assert result["stats"]["confirmed_near_duplicate_pairs"] == 1
    assert result["evidence"][0]["mae_128_rgb"] == pytest.approx(2)
    assert result["evidence"][0]["ncc_128_rgb"] >= .995


def test_frames_from_same_clip_are_skipped(duplicates, pool):
    _, records, write = pool
    write("same", scene(), frame="0")
    write("same", scene() + 1, frame="1")

    result = duplicates.find_duplicate_links(records)

    assert result["links"] == []
    assert result["stats"]["candidate_count"] == 0
    assert result["stats"]["thumbnail_loads"] == 0


def test_thin_rows_filter_main_pass_and_allowed_strata(duplicates, pool):
    root, _, write = pool
    accepted = write("allowed", scene())
    write("rejected", scene(), main_pass=False)
    write("other_stratum", scene(), stratum="uncalibrated")

    rows = list(duplicates.iter_thin_rows(root, allowed_strata={"clear"}))

    assert len(rows) == 1
    assert set(rows[0]) == {"frame_id", "clip_id", "rgb_path", "pixel_sha256", "phash64", "rgb_mean"}
    assert rows[0]["frame_id"] == accepted["frame_id"]
    assert len(rows[0]["phash64"]) == 16
    assert rows[0]["pixel_sha256"] == hashlib.sha256(scene()[:, :, ::-1].tobytes()).hexdigest()
    assert rows[0]["rgb_mean"] == pytest.approx(scene().mean(axis=(0, 1)))
    assert list(duplicates.iter_thin_rows(root, allowed_strata=set())) == []


def test_identical_pixel_sha_links_directly_without_perceptual_candidate(duplicates, pool):
    _, records, write = pool
    write("a", scene(), phash=0, mean=(0, 0, 0), pixel_sha="e" * 64)
    write("b", scene(), phash=2 ** 64 - 1, mean=(255, 255, 255), pixel_sha="e" * 64)

    result = duplicates.find_duplicate_links(records)

    assert result["links"] == [["a", "b"]]
    assert result["stats"]["exact_pixel_links"] == 1
    assert result["stats"]["thumbnail_loads"] == 0
    assert result["evidence"][0]["method"] == "pixel_sha256"


def test_missing_pixel_sha_matches_existing_opencv_bgr_digest(duplicates, pool):
    _, records, write = pool
    bgr_sha = hashlib.sha256(scene()[:, :, ::-1].tobytes()).hexdigest()
    write("a", scene(), phash=0, mean=(120, 120, 120), pixel_sha=bgr_sha)
    write("b", scene(), phash=2 ** 64 - 1, mean=(120, 120, 120))

    result = duplicates.find_duplicate_links(records)

    assert result["links"] == [["a", "b"]]
    assert result["stats"]["exact_pixel_links"] == 1
    assert result["stats"]["image_confirmation_count"] == 0


def test_existing_RGBmean_alias_is_reused(duplicates, pool):
    _, records, write = pool
    write("alias", scene(), phash=0x1234, mean=(7, 8, 9), pixel_sha="a" * 64)
    record = records / "alias.json"
    payload = json.loads(record.read_text())
    frame = payload["frames"][0]
    frame["RGBmean"] = frame.pop("rgb_mean")
    record.write_text(json.dumps(payload), encoding="utf-8")

    rows = list(duplicates.iter_thin_rows(records))

    assert rows[0]["rgb_mean"] == [7, 8, 9]


def test_public_fingerprint_uses_native_bgr_sha_and_rgb_mean(duplicates):
    image = np.full((80, 100, 3), [10, 20, 30], dtype=np.uint8)

    fingerprint = duplicates.image_fingerprint(image)

    assert fingerprint["pixel_sha256"] == hashlib.sha256(image.tobytes()).hexdigest()
    assert fingerprint["rgb_mean"] == [30., 20., 10.]
    assert len(fingerprint["phash64"]) == 16
    assert 0 <= int(fingerprint["phash64"], 16) < 2 ** 64


def test_different_flat_colors_do_not_receive_perfect_ncc(duplicates, pool):
    _, records, write = pool
    write("a", np.full((128, 128, 3), 60, dtype=np.uint8), phash=0, mean=(60, 60, 60))
    write("b", np.full((128, 128, 3), 61, dtype=np.uint8), phash=0, mean=(61, 61, 61))

    result = duplicates.find_duplicate_links(records)

    assert result["links"] == []
    assert result["stats"]["candidate_count"] == 1
    assert result["evidence"][0]["ncc_128_rgb"] == 0


def test_thumbnail_cache_and_evidence_are_bounded_without_losing_links(duplicates, pool):
    _, records, write = pool
    for index in range(5):
        write(str(index), scene() + index, phash=0x1234, mean=(120, 120, 120),
              pixel_sha=f"{index:064x}")

    result = duplicates.find_duplicate_links(records, thumbnail_cache_size=2, max_evidence=2)

    assert len(result["links"]) == 10
    assert result["stats"]["candidate_count"] == 10
    assert result["stats"]["confirmed_near_duplicate_pairs"] == 10
    assert result["stats"]["thumbnail_cache_peak"] <= 2
    assert len(result["evidence"]) == 2
    assert result["stats"]["evidence_omitted"] == 8


def test_disjoint_band_buckets_do_not_compare_every_pair(duplicates, pool):
    _, records, write = pool
    seen = [set() for _ in range(5)]
    accepted, seed = [], 0
    while len(accepted) < 40:
        value = int.from_bytes(hashlib.sha256(str(seed).encode()).digest()[:8], "little")
        seed += 1
        bands = [(value >> shift) & ((1 << width) - 1)
                 for shift, width in ((0, 13), (13, 13), (26, 13), (39, 13), (52, 12))]
        if any(band in prior for band, prior in zip(bands, seen)):
            continue
        for band, prior in zip(bands, seen):
            prior.add(band)
        accepted.append(value)
    for index, value in enumerate(accepted):
        write(str(index), scene(), phash=value, mean=(120, 120, 120), pixel_sha=f"{index:064x}")

    result = duplicates.find_duplicate_links(records)

    assert result["links"] == []
    assert result["stats"]["bucket_candidate_pairs"] == 0
    assert result["stats"]["bucket_memberships"] == 5 * 40
    assert result["stats"]["thumbnail_loads"] == 0


def test_empty_record_directory_is_rejected(duplicates, tmp_path):
    with pytest.raises(ValueError, match="per-clip"):
        duplicates.find_duplicate_links(tmp_path)

