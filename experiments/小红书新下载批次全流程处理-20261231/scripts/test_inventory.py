"""Offline unit tests for build_inventory.py (Windows & Linux compatible)."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_inventory as bi  # noqa: E402


def _make_jpeg(
    path: Path,
    size: tuple[int, int] = (32, 24),
    color: tuple[int, int, int] = (120, 40, 200),
    exif_orientation: int | None = None,
    comment: bytes | None = None,
) -> tuple[int, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, color)
    save_kwargs: dict = {"format": "JPEG", "quality": 92}
    if exif_orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = exif_orientation
        save_kwargs["exif"] = exif.tobytes()
    buf = io.BytesIO()
    im.save(buf, **save_kwargs)
    im.close()
    raw = buf.getvalue()
    if comment is not None:
        # Insert a valid JPEG COM segment right after SOI (FF D8) so byte length
        # can be controlled cleanly while remaining a valid decodable JPEG.
        assert raw[:2] == b"\xff\xd8"
        seg_len = len(comment) + 2
        com_seg = b"\xff\xfe" + seg_len.to_bytes(2, "big") + comment
        raw = raw[:2] + com_seg + raw[2:]
    path.write_bytes(raw)
    return len(raw), hashlib.sha256(raw).hexdigest()


def _write_jsonl(path: Path, rows: list[dict], trailing_raw: bytes = b"") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [(json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8") for r in rows]
    path.write_bytes(b"".join(lines) + trailing_raw)


class TestBuildInventory(unittest.TestCase):
    def test_default_batch_registry_spec(self) -> None:
        names = [b["name"] for b in bi.DEFAULT_BATCHES]
        self.assertEqual(
            names,
            [
                "20261225_single154",
                "20261225_single500_p1",
                "20261226_opencli_410",
                "20261227_recheck_beach",
                "20261227_recheck_roof",
                "20261227_single500_p1",
                "20261229_opencli_438_snap",
            ],
        )
        by_name = {b["name"]: b for b in bi.DEFAULT_BATCHES}
        self.assertEqual(by_name["20261225_single154"]["ledger"], "meta/results.jsonl")
        self.assertEqual(by_name["20261227_single500_p1"]["kind"], "xhs_downloader_multi")
        self.assertEqual(
            by_name["20261227_single500_p1"]["segments"],
            [(".", "results.jsonl"), ("续采-026", "续采-026/results.jsonl")],
        )
        self.assertTrue(by_name["20261229_opencli_438_snap"].get("live_snapshot"))
        self.assertEqual(
            bi.FORMAL_DATASET_NAMES,
            (
                "xiaohongshu(single-rl)",
                "xiaohongshu(single-sft)",
                "xiaohongshu(two)",
                "xiaohognshu(two-rl)",
            ),
        )

    def test_xhs_downloader_filtering_exif_and_anomalies(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            broot = tmp / "batch_xhs"
            ds_root = tmp / "datasets"

            # Valid verified note with 2 images (second image rotated 90 deg via EXIF tag 6).
            b1, sha1 = _make_jpeg(broot / "images/note_ok/01.jpg", size=(60, 40), color=(10, 20, 30))
            b2, sha2 = _make_jpeg(
                broot / "images/note_ok/02.jpg",
                size=(50, 30),
                color=(40, 50, 60),
                exif_orientation=6,
            )

            # Stray unreferenced files on disk MUST NOT be ingested.
            _make_jpeg(broot / "images/note_unlisted/ghost.jpg", size=(20, 20))
            _make_jpeg(broot / "partial/part_fragment.jpg", size=(20, 20))

            # Anomaly 1: file count mismatch (2 expected, 1 on disk).
            bc1, _ = _make_jpeg(broot / "images/note_cnt_bad/01.jpg", size=(20, 20))

            # Anomaly 2: total_bytes mismatch.
            bb1, _ = _make_jpeg(broot / "images/note_bytes_bad/01.jpg", size=(20, 20))

            # Anomaly 3: corrupt JPEG bytes whose length matches ledger total_bytes.
            corrupt_path = broot / "images/note_corrupt/01.jpg"
            corrupt_path.parent.mkdir(parents=True, exist_ok=True)
            corrupt_bytes = b"\xff\xd8\xff\xe0NOT_A_VALID_JPEG_STREAM"
            corrupt_path.write_bytes(corrupt_bytes)

            # Failed row that still has files on disk MUST be skipped.
            bf1, _ = _make_jpeg(broot / "images/note_failed_flag/01.jpg", size=(20, 20))

            ledger_rows = [
                {
                    "seq": 1,
                    "note_id": "note_ok",
                    "keyword": "海边单人全身写真",
                    "status": "verified",
                    "id_match": True,
                    "complete_album": True,
                    "images_expected": 2,
                    "images_verified": 2,
                    "images_corrupt": 0,
                    "total_bytes": b1 + b2,
                },
                {
                    "seq": 2,
                    "note_id": "note_vid",
                    "keyword": "海边单人全身写真",
                    "status": "video_skipped",
                    "id_match": True,
                },
                {
                    "seq": 3,
                    "note_id": "note_incomplete",
                    "status": "verified",
                    "id_match": True,
                    "complete_album": False,
                    "images_expected": 3,
                    "images_verified": 2,
                    "images_corrupt": 0,
                    "total_bytes": 100,
                },
                {
                    "seq": 4,
                    "note_id": "note_id_mismatch",
                    "status": "verified",
                    "id_match": False,
                    "complete_album": True,
                    "images_expected": 1,
                    "images_verified": 1,
                    "images_corrupt": 0,
                    "total_bytes": 100,
                },
                {
                    "seq": 5,
                    "note_id": "note_corrupt_cnt",
                    "status": "verified",
                    "id_match": True,
                    "complete_album": True,
                    "images_expected": 1,
                    "images_verified": 1,
                    "images_corrupt": 1,
                    "total_bytes": 100,
                },
                {
                    "seq": 6,
                    "note_id": "note_failed_flag",
                    "status": "verified",
                    "id_match": True,
                    "complete_album": True,
                    "images_expected": 1,
                    "images_verified": 1,
                    "images_corrupt": 0,
                    "total_bytes": bf1,
                    "failure": "cdn_error",
                },
                {
                    "seq": 7,
                    "note_id": "note_cnt_bad",
                    "status": "verified",
                    "id_match": True,
                    "complete_album": True,
                    "images_expected": 2,
                    "images_verified": 2,
                    "images_corrupt": 0,
                    "total_bytes": bc1,
                },
                {
                    "seq": 8,
                    "note_id": "note_bytes_bad",
                    "status": "verified",
                    "id_match": True,
                    "complete_album": True,
                    "images_expected": 1,
                    "images_verified": 1,
                    "images_corrupt": 0,
                    "total_bytes": bb1 + 999,
                },
                {
                    "seq": 9,
                    "note_id": "note_missing_dir",
                    "status": "verified",
                    "id_match": True,
                    "complete_album": True,
                    "images_expected": 1,
                    "images_verified": 1,
                    "images_corrupt": 0,
                    "total_bytes": 1234,
                },
                {
                    "seq": 10,
                    "note_id": "note_corrupt",
                    "status": "verified",
                    "id_match": True,
                    "complete_album": True,
                    "images_expected": 1,
                    "images_verified": 1,
                    "images_corrupt": 0,
                    "total_bytes": len(corrupt_bytes),
                },
            ]
            _write_jsonl(broot / "meta/results.jsonl", ledger_rows)

            cfg = [
                {
                    "name": "batch_xhs",
                    "kind": "xhs_downloader",
                    "root": str(broot),
                    "ledger": "meta/results.jsonl",
                    "segment_dir": ".",
                }
            ]
            manifest = bi.build_inventory(cfg, ds_root, workers=2)

            self.assertEqual(manifest["totals"]["unique_notes"], 1)
            self.assertEqual(manifest["totals"]["total_images"], 2)
            self.assertEqual(manifest["totals"]["anomalies"], 4)

            bstat = manifest["batches"][0]
            self.assertEqual(bstat["total_rows"], 10)
            self.assertEqual(bstat["verified_notes"], 1)
            self.assertEqual(bstat["skipped_video"], 1)
            self.assertEqual(bstat["failed_or_other"], 4)
            self.assertEqual(bstat["verified_images"], 2)
            self.assertEqual(bstat["total_bytes"], b1 + b2)
            self.assertEqual(bstat["max_seq"], 10)
            reasons = {a["note_id"]: a["reason"] for a in bstat["anomalies"]}
            self.assertEqual(
                reasons,
                {
                    "note_cnt_bad": "file_count_mismatch",
                    "note_bytes_bad": "total_bytes_mismatch",
                    "note_missing_dir": "missing_note_dir",
                    "note_corrupt": "image_decode_error",
                },
            )

            imgs = manifest["images"]
            self.assertEqual([i["rel"] for i in imgs], ["batch_xhs/note_ok/01.jpg", "batch_xhs/note_ok/02.jpg"])
            self.assertEqual(imgs[0]["sha"], sha1)
            self.assertEqual((imgs[0]["width"], imgs[0]["height"]), (60, 40))
            # EXIF Orientation=6 swaps raw (50, 30) -> (30, 50)
            self.assertEqual(imgs[1]["sha"], sha2)
            self.assertEqual((imgs[1]["width"], imgs[1]["height"]), (30, 50))
            self.assertEqual(imgs[0]["keyword"], "海边单人全身写真")
            self.assertFalse(imgs[0]["in_formal_dataset"])

    def test_xhs_downloader_multi_retry_fragments_and_failure_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            broot = tmp / "multi_batch"
            ds_root = tmp / "datasets"

            # Segment 1 ("."):
            # - note_retry_ok failed in trial 1 (leaving fragment in images/note_retry_ok/frag.jpg
            #   and partial1/tmp.jpg), then succeeded in images_try2/note_retry_ok/ok.jpg.
            _make_jpeg(broot / "images/note_retry_ok/frag.jpg", size=(16, 16), color=(1, 1, 1))
            _make_jpeg(broot / "partial1/tmp.jpg", size=(16, 16), color=(2, 2, 2))
            b_ok, sha_ok = _make_jpeg(
                broot / "images_try2/note_retry_ok/ok.jpg", size=(44, 33), color=(9, 99, 9)
            )

            # - note_retry_fail has files in images_try2, status="verified", BUT failure != None -> MUST exclude.
            b_fail, _ = _make_jpeg(
                broot / "images_try2/note_retry_fail/bad.jpg", size=(44, 33), color=(99, 9, 9)
            )

            _write_jsonl(
                broot / "results.jsonl",
                [
                    {
                        "seq": 1,
                        "note_id": "note_retry_ok",
                        "keyword": "街拍",
                        "trial": 2,
                        "folder": "images_try2",
                        "failure": None,
                        "status": "verified",
                        "id_match": True,
                        "complete_album": True,
                        "images_expected": 1,
                        "images_verified": 1,
                        "images_corrupt": 0,
                        "total_bytes": b_ok,
                    },
                    {
                        "seq": 2,
                        "note_id": "note_retry_fail",
                        "keyword": "街拍",
                        "trial": 2,
                        "folder": "images_try2",
                        "failure": "album_incomplete",
                        "status": "verified",
                        "id_match": True,
                        "complete_album": True,
                        "images_expected": 1,
                        "images_verified": 1,
                        "images_corrupt": 0,
                        "total_bytes": b_fail,
                    },
                ],
            )

            # Segment 2 ("续采-026"):
            seg2 = broot / "续采-026"
            b_s2, sha_s2 = _make_jpeg(seg2 / "images/note_seg2/a.jpeg", size=(36, 48), color=(80, 120, 160))
            _make_jpeg(seg2 / "images_try2/orphan/x.jpeg", size=(10, 10))
            _write_jsonl(
                seg2 / "results.jsonl",
                [
                    {
                        "seq": 26,
                        "note_id": "note_seg2",
                        "keyword": "天台写真",
                        "trial": 1,
                        "folder": "images",
                        "failure": None,
                        "status": "verified",
                        "id_match": True,
                        "complete_album": True,
                        "images_expected": 1,
                        "images_verified": 1,
                        "images_corrupt": 0,
                        "total_bytes": b_s2,
                    }
                ],
            )

            cfg = [
                {
                    "name": "20261227_single500_p1",
                    "kind": "xhs_downloader_multi",
                    "root": str(broot),
                    "segments": [
                        [".", "results.jsonl"],
                        ["续采-026", "续采-026/results.jsonl"],
                    ],
                }
            ]
            manifest = bi.build_inventory(cfg, ds_root, workers=2)
            self.assertEqual(manifest["totals"]["unique_notes"], 2)
            self.assertEqual(manifest["totals"]["total_images"], 2)
            self.assertEqual(manifest["totals"]["anomalies"], 0)
            bstat = manifest["batches"][0]
            self.assertEqual(bstat["max_seq"], 26)
            self.assertEqual(bstat["failed_or_other"], 1)
            self.assertEqual(
                [(i["rel"], i["sha"]) for i in manifest["images"]],
                [
                    ("20261227_single500_p1/note_retry_ok/ok.jpg", sha_ok),
                    ("20261227_single500_p1/note_seg2/a.jpeg", sha_s2),
                ],
            )

    def test_opencli_events_video_sha_mismatch_intra_dup_and_live_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            b_static = tmp / "opencli_static"
            b_live = tmp / "opencli_live"
            ds_root = tmp / "datasets"

            # 1) Static opencli batch:
            # - Good note with 2 images
            sz1, sh1 = _make_jpeg(
                b_static / "output/001_100/nid_good/nid_good_1.jpg", size=(30, 40), color=(20, 40, 60)
            )
            sz2, sh2 = _make_jpeg(
                b_static / "output/001_100/nid_good/nid_good_2.jpg", size=(30, 40), color=(60, 40, 20)
            )
            # - Failed attempt directory on disk (should NEVER be ingested)
            _make_jpeg(b_static / "output/001_090/nid_good/nid_good_1.jpg", size=(10, 10))
            # - Video excluded note (with mp4 + stray jpg on disk -> MUST be excluded!)
            vid_dir = b_static / "output/002_200/nid_video"
            vid_dir.mkdir(parents=True, exist_ok=True)
            (vid_dir / "nid_video_1.mp4").write_bytes(b"fake_mp4_bytes")
            _make_jpeg(vid_dir / "stray_thumb.jpg", size=(12, 12))

            # - SHA256 mismatch note (same byte length, valid JPEG, wrong SHA in ledger!)
            sz_tamper, sh_orig = _make_jpeg(
                b_static / "output/003_300/nid_sha_bad/nid_sha_bad_1.jpg",
                size=(28, 28),
                color=(100, 100, 100),
                comment=b"AAAA",
            )
            sz_tamper2, sh_new = _make_jpeg(
                b_static / "output/003_300/nid_sha_bad/nid_sha_bad_1.jpg",
                size=(28, 28),
                color=(100, 100, 100),
                comment=b"BBBB",
            )
            self.assertEqual(sz_tamper, sz_tamper2)
            self.assertNotEqual(sh_orig, sh_new)

            # - Intra-batch duplicate nid: seq 4 superseded by seq 5 (latest verified kept).
            sz_old, _ = _make_jpeg(
                b_static / "output/004_400/nid_dup/nid_dup_1.jpg", size=(20, 20), color=(1, 2, 3)
            )
            sz_new, sh_dup_new = _make_jpeg(
                b_static / "output/005_500/nid_dup/nid_dup_1.jpg", size=(25, 35), color=(3, 2, 1)
            )

            _write_jsonl(
                b_static / "output/events.jsonl",
                [
                    {"phase": "started", "pid": 123},
                    {"phase": "search", "keyword": "女生街拍全身写真", "returned": 20, "eligible": 5},
                    {"phase": "attempt", "seq": 1, "nid": "nid_good", "attempt": "001_090"},
                    {"phase": "retry", "seq": 1, "nid": "nid_good", "attempt": "001_090"},
                    {
                        "phase": "accepted",
                        "seq": 1,
                        "nid": "nid_good",
                        "attempt": "001_100",
                        "status": "verified",
                        "accepted_images": 2,
                        "files": [
                            {"name": "nid_good_1.jpg", "bytes": sz1, "sha256": sh1},
                            {"name": "nid_good_2.jpg", "bytes": sz2, "sha256": sh2},
                        ],
                    },
                    {
                        "phase": "accepted",
                        "seq": 2,
                        "nid": "nid_video",
                        "attempt": "002_200",
                        "status": "video_excluded",
                        "accepted_images": 0,
                        "files": [{"name": "nid_video_1.mp4", "bytes": 14, "sha256": "0" * 64}],
                    },
                    {
                        "phase": "accepted",
                        "seq": 3,
                        "nid": "nid_sha_bad",
                        "attempt": "003_300",
                        "status": "verified",
                        "accepted_images": 1,
                        "files": [{"name": "nid_sha_bad_1.jpg", "bytes": sz_tamper, "sha256": sh_orig}],
                    },
                    {
                        "phase": "accepted",
                        "seq": 4,
                        "nid": "nid_dup",
                        "attempt": "004_400",
                        "status": "verified",
                        "accepted_images": 1,
                        "files": [{"name": "nid_dup_1.jpg", "bytes": sz_old, "sha256": "1" * 64}],
                    },
                    {
                        "phase": "accepted",
                        "seq": 5,
                        "nid": "nid_dup",
                        "attempt": "005_500",
                        "status": "verified",
                        "accepted_images": 1,
                        "files": [{"name": "nid_dup_1.jpg", "bytes": sz_new, "sha256": sh_dup_new}],
                    },
                ],
            )

            # 2) Live snapshot opencli batch with partially written trailing line (including cut UTF-8):
            sz_live, sh_live = _make_jpeg(
                b_live / "output/087_100/nid_live/nid_live_1.jpg", size=(40, 60), color=(77, 88, 99)
            )
            _write_jsonl(
                b_live / "output/events.jsonl",
                [
                    {"phase": "continued", "base": 86},
                    {"phase": "search", "keyword": "女生街拍全身写真"},
                    {
                        "phase": "accepted",
                        "seq": 87,
                        "nid": "nid_live",
                        "attempt": "087_100",
                        "status": "verified",
                        "accepted_images": 1,
                        "files": [{"name": "nid_live_1.jpg", "bytes": sz_live, "sha256": sh_live}],
                    },
                ],
                # Mid-append partial JSON ending with an incomplete multi-byte UTF-8 sequence.
                trailing_raw=b'{"phase":"accepted","seq":88,"nid":"nid_partial","keyword":"\xe5\xa5',
            )

            cfg = [
                {
                    "name": "opencli_static",
                    "kind": "opencli_events",
                    "root": str(b_static),
                    "ledger": "output/events.jsonl",
                },
                {
                    "name": "opencli_live",
                    "kind": "opencli_events",
                    "live_snapshot": True,
                    "root": str(b_live),
                    "ledger": "output/events.jsonl",
                },
            ]
            manifest = bi.build_inventory(cfg, ds_root, workers=2)
            b0, b1 = manifest["batches"]

            # Static batch assertions:
            self.assertEqual(b0["verified_notes"], 2)  # nid_good + nid_dup
            self.assertEqual(b0["verified_images"], 3)
            self.assertEqual(b0["skipped_video"], 1)
            self.assertEqual(b0["max_seq"], 5)
            self.assertEqual(len(b0["intra_batch_duplicate_notes"]), 1)
            self.assertEqual(b0["intra_batch_duplicate_notes"][0]["kept_seq"], 5)
            self.assertEqual(len(b0["anomalies"]), 1)
            self.assertEqual(b0["anomalies"][0]["note_id"], "nid_sha_bad")
            self.assertEqual(b0["anomalies"][0]["reason"], "file_sha256_mismatch")

            # Live snapshot batch assertions:
            self.assertTrue(b1["live_snapshot"])
            self.assertTrue(b1["truncated_trailing_line"])
            self.assertEqual(b1["max_seq"], 87)
            self.assertTrue(b1["snapshot_utc"].endswith("Z"))
            self.assertEqual(b1["verified_notes"], 1)
            self.assertEqual(b1["verified_images"], 1)
            self.assertEqual(b1["anomalies"], [])

            by_rel = {i["rel"]: i for i in manifest["images"]}
            self.assertIn("opencli_static/nid_good/nid_good_1.jpg", by_rel)
            self.assertEqual(by_rel["opencli_static/nid_good/nid_good_1.jpg"]["keyword"], "女生街拍全身写真")
            self.assertEqual(by_rel["opencli_static/nid_dup/nid_dup_1.jpg"]["sha"], sh_dup_new)
            self.assertEqual(by_rel["opencli_live/nid_live/nid_live_1.jpg"]["sha"], sh_live)
            self.assertNotIn("opencli_static/nid_sha_bad/nid_sha_bad_1.jpg", by_rel)

            # Truncated trailing line MUST fail when live_snapshot=False.
            with self.assertRaises(ValueError):
                bi.read_jsonl_ledger(b_live / "output/events.jsonl", live_snapshot=False)

            # Corrupt MIDDLE line MUST still fail even when live_snapshot=True.
            corrupt_mid = tmp / "mid_corrupt.jsonl"
            corrupt_mid.write_text('{"seq":1}\n{BROKEN\n{"seq":3}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                bi.read_jsonl_ledger(corrupt_mid, live_snapshot=True)

    def test_cross_batch_dedup_and_formal_dataset_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            b1_root = tmp / "b1"
            b2_root = tmp / "b2"
            ds_root = tmp / "datasets"

            # Batch 1 has:
            # - note_shared (valid; should win cross-batch dedup over Batch 2)
            # - note_overlap_clip (2 images: 1 matches formal SHA, 1 does not; clip_id in formal)
            # - note_bad_in_b1 (corrupt in Batch 1 -> anomaly; valid copy in Batch 2 should still survive!)
            sz_s1, sh_s1 = _make_jpeg(b1_root / "images/note_shared/01.jpg", size=(32, 32), color=(11, 22, 33))
            sz_c1, sh_c1 = _make_jpeg(
                b1_root / "images/note_overlap_clip/01.jpg", size=(32, 32), color=(44, 55, 66)
            )
            sz_c2, sh_c2 = _make_jpeg(
                b1_root / "images/note_overlap_clip/02.jpg", size=(32, 32), color=(77, 88, 99)
            )
            bad_p = b1_root / "images/note_bad_in_b1/01.jpg"
            bad_p.parent.mkdir(parents=True, exist_ok=True)
            bad_p.write_bytes(b"corrupt_bytes_here")

            _write_jsonl(
                b1_root / "results.jsonl",
                [
                    {
                        "seq": 1,
                        "note_id": "note_shared",
                        "status": "verified",
                        "id_match": True,
                        "complete_album": True,
                        "images_expected": 1,
                        "images_verified": 1,
                        "images_corrupt": 0,
                        "total_bytes": sz_s1,
                    },
                    {
                        "seq": 2,
                        "note_id": "note_overlap_clip",
                        "status": "verified",
                        "id_match": True,
                        "complete_album": True,
                        "images_expected": 2,
                        "images_verified": 2,
                        "images_corrupt": 0,
                        "total_bytes": sz_c1 + sz_c2,
                    },
                    {
                        "seq": 3,
                        "note_id": "note_bad_in_b1",
                        "status": "verified",
                        "id_match": True,
                        "complete_album": True,
                        "images_expected": 1,
                        "images_verified": 1,
                        "images_corrupt": 0,
                        "total_bytes": len(b"corrupt_bytes_here"),
                    },
                ],
            )

            # Batch 2 has:
            # - note_shared (duplicate of Batch 1 -> skipped)
            # - note_overlap_sha_only (different note_id, identical image SHA in xiaohognshu(two-rl))
            # - note_bad_in_b1 (valid copy in Batch 2 -> MUST be accepted since Batch 1 failed!)
            sz_s2, sh_s2 = _make_jpeg(
                b2_root / "output/001/note_shared/note_shared_1.jpg", size=(32, 32), color=(99, 99, 99)
            )
            sz_sh, sh_formal_only = _make_jpeg(
                b2_root / "output/002/note_overlap_sha_only/n_1.jpg", size=(40, 40), color=(200, 100, 50)
            )
            sz_rec, sh_rec = _make_jpeg(
                b2_root / "output/003/note_bad_in_b1/rec_1.jpg", size=(40, 40), color=(50, 200, 100)
            )
            _write_jsonl(
                b2_root / "output/events.jsonl",
                [
                    {
                        "phase": "accepted",
                        "seq": 1,
                        "nid": "note_shared",
                        "attempt": "001",
                        "status": "verified",
                        "accepted_images": 1,
                        "files": [{"name": "note_shared_1.jpg", "bytes": sz_s2, "sha256": sh_s2}],
                    },
                    {
                        "phase": "accepted",
                        "seq": 2,
                        "nid": "note_overlap_sha_only",
                        "attempt": "002",
                        "status": "verified",
                        "accepted_images": 1,
                        "files": [{"name": "n_1.jpg", "bytes": sz_sh, "sha256": sh_formal_only}],
                    },
                    {
                        "phase": "accepted",
                        "seq": 3,
                        "nid": "note_bad_in_b1",
                        "attempt": "003",
                        "status": "verified",
                        "accepted_images": 1,
                        "files": [{"name": "rec_1.jpg", "bytes": sz_rec, "sha256": sh_rec}],
                    },
                ],
            )

            # Create formal datasets including exact spelled `xiaohognshu(two-rl)`.
            _write_jsonl(
                ds_root / "xiaohongshu(single-rl)/frames/frames.jsonl",
                [{"clip_id": "note_overlap_clip", "rgb_sha256": sh_c1}],
            )
            _write_jsonl(
                ds_root / "xiaohognshu(two-rl)/frames/frames.jsonl",
                [{"clip_id": "some_other_clip", "rgb_sha256": sh_formal_only}],
            )

            cfg = [
                {"name": "b1", "kind": "xhs_downloader", "root": str(b1_root), "ledger": "results.jsonl"},
                {"name": "b2", "kind": "opencli_events", "root": str(b2_root), "ledger": "output/events.jsonl"},
            ]
            manifest = bi.build_inventory(cfg, ds_root, workers=4)

            # Cross-batch dedup checks:
            self.assertEqual(manifest["totals"]["unique_notes"], 4)
            self.assertEqual(manifest["totals"]["total_images"], 5)  # NEVER drops formal overlaps!
            self.assertEqual(manifest["totals"]["cross_batch_duplicate_notes"], 1)
            self.assertEqual(
                manifest["duplicate_notes"],
                [{"note_id": "note_shared", "kept_batch": "b1", "skipped_batch": "b2"}],
            )
            self.assertEqual(manifest["batches"][1]["cross_batch_duplicate_notes"], ["note_shared"])

            by_rel = {i["rel"]: i for i in manifest["images"]}
            self.assertIn("b1/note_shared/01.jpg", by_rel)
            self.assertEqual(by_rel["b1/note_shared/01.jpg"]["sha"], sh_s1)
            self.assertNotIn("b2/note_shared/note_shared_1.jpg", by_rel)
            # Valid copy in b2 survived despite corrupt copy in b1:
            self.assertIn("b2/note_bad_in_b1/rec_1.jpg", by_rel)

            # Formal overlap checks:
            self.assertEqual(manifest["totals"]["formal_overlap_notes"], 1)
            self.assertEqual(manifest["totals"]["formal_overlap_shas"], 2)
            self.assertEqual(manifest["totals"]["images_in_formal_dataset"], 3)
            self.assertEqual(manifest["formal_overlap"]["overlap_note_ids"], ["note_overlap_clip"])
            self.assertEqual(
                manifest["formal_overlap"]["overlap_shas"],
                sorted([sh_c1, sh_formal_only]),
            )
            self.assertFalse(by_rel["b1/note_shared/01.jpg"]["in_formal_dataset"])
            self.assertTrue(by_rel["b1/note_overlap_clip/01.jpg"]["in_formal_dataset"])
            self.assertTrue(by_rel["b1/note_overlap_clip/02.jpg"]["in_formal_dataset"])
            self.assertTrue(by_rel["b2/note_overlap_sha_only/n_1.jpg"]["in_formal_dataset"])
            self.assertFalse(by_rel["b2/note_bad_in_b1/rec_1.jpg"]["in_formal_dataset"])

    def test_cli_end_to_end_canonical_sha_and_refuse_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            broot = tmp / "cli_batch"
            ds_root = tmp / "datasets"
            cfg_path = tmp / "batches.json"
            out1 = tmp / "out/manifest_w1.json"
            out4 = tmp / "out/manifest_w4.json"

            sz1, sh1 = _make_jpeg(broot / "images/n1/a.jpg", size=(24, 36), color=(10, 100, 200))
            sz2, sh2 = _make_jpeg(broot / "images/n1/b.jpg", size=(36, 24), color=(200, 100, 10))
            _write_jsonl(
                broot / "results.jsonl",
                [
                    {
                        "seq": 1,
                        "note_id": "n1",
                        "keyword": "测试",
                        "status": "verified",
                        "id_match": True,
                        "complete_album": True,
                        "images_expected": 2,
                        "images_verified": 2,
                        "images_corrupt": 0,
                        "total_bytes": sz1 + sz2,
                    }
                ],
            )
            cfg_path.write_text(
                json.dumps(
                    {
                        "batches": [
                            {
                                "name": "cli_batch",
                                "kind": "xhs_downloader",
                                "root": str(broot),
                                "ledger": "results.jsonl",
                            }
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc1 = bi.main(
                    [
                        "--out",
                        str(out1),
                        "--datasets-root",
                        str(ds_root),
                        "--config",
                        str(cfg_path),
                        "--workers",
                        "1",
                    ]
                )
            self.assertEqual(rc1, 0)

            with contextlib.redirect_stdout(io.StringIO()):
                rc4 = bi.main(
                    [
                        "--out",
                        str(out4),
                        "--datasets-root",
                        str(ds_root),
                        "--config",
                        str(cfg_path),
                        "--workers",
                        "4",
                    ]
                )
            self.assertEqual(rc4, 0)

            # Verify UTF-8 without BOM
            raw1 = out1.read_bytes()
            self.assertFalse(raw1.startswith(b"\xef\xbb\xbf"))
            m1 = json.loads(raw1.decode("utf-8"))
            m4 = json.loads(out4.read_text(encoding="utf-8"))

            # Canonical input_sha identical regardless of worker count
            self.assertEqual(m1["input_sha"], m4["input_sha"])
            expected_pairs = sorted(
                [("cli_batch/n1/a.jpg", sh1), ("cli_batch/n1/b.jpg", sh2)]
            )
            expected_sha = hashlib.sha256(
                json.dumps(expected_pairs, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            self.assertEqual(m1["input_sha"], expected_sha)

            # Verify all required image fields
            required_img_keys = {
                "batch",
                "note_id",
                "filename",
                "rel",
                "abs_path",
                "sha",
                "width",
                "height",
                "bytes",
                "keyword",
                "in_formal_dataset",
            }
            for item in m1["images"]:
                self.assertEqual(set(item.keys()), required_img_keys)
                self.assertTrue(Path(item["abs_path"]).is_absolute())

            # Re-running with existing --out MUST refuse to overwrite and leave file untouched
            with self.assertRaises(FileExistsError):
                bi.main(
                    [
                        "--out",
                        str(out1),
                        "--datasets-root",
                        str(ds_root),
                        "--config",
                        str(cfg_path),
                    ]
                )
            self.assertEqual(out1.read_bytes(), raw1)


if __name__ == "__main__":
    unittest.main()
