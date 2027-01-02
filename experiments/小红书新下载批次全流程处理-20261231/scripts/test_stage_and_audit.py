#!/usr/bin/env python3
"""Offline unit tests for v12c_review_helper.py and stage_and_audit.py.

Runs on Windows and Linux without GPU or server access.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import stage_and_audit as sa
import v12c_review_helper as v12c


def _make_jpeg(path: Path, size: tuple[int, int] = (240, 320), color: tuple[int, int, int] = (120, 80, 60)) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, color)
    im.save(path, format="JPEG", quality=92)
    return v12c.sha256_file(path)


def _make_png(path: Path, size: tuple[int, int] = (240, 320), color: tuple[int, int, int] = (10, 20, 30)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, color)
    im.save(path, format="PNG")


def _write_json(path: Path, obj: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n") if rows else ""
    path.write_text(text, encoding="utf-8")
    return path


def _tree_digest(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not root.exists():
        return out
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(root)).replace("\\", "/")] = v12c.sha256_file(p)
    return out


def _make_formal_dataset(
    ds_root: Path,
    frames: list[dict],
    pairs: list[dict],
    *,
    with_rl_splits: bool = False,
    geo_pair_ids: set[str] | None = None,
) -> Path:
    _write_jsonl(ds_root / "frames" / "frames.jsonl", frames)
    _write_jsonl(ds_root / "pairs" / "pairs.jsonl", pairs)
    if with_rl_splits:
        sft_rows = [p for p in pairs if p.get("is_sft")]
        rl_rows = [p for p in pairs if not p.get("is_sft")]
        _write_jsonl(ds_root / "pairs" / "sft.jsonl", sft_rows)
        _write_jsonl(ds_root / "pairs" / "rl_only.jsonl", rl_rows)
    if geo_pair_ids is not None:
        geo_rows = [{"pair_id": pid} for pid in sorted(geo_pair_ids)]
        _write_jsonl(ds_root / "pairs" / "pairs_index_geometry.jsonl", geo_rows)
    _write_json(
        ds_root / "pairs" / "summary.json",
        {
            "selected_pairs": len(pairs),
            "total_pairs": len(pairs),
            "unique_frames": len(frames),
            "pairs_with_complete_geometry": len(geo_pair_ids) if geo_pair_ids is not None else 0,
        },
    )
    return ds_root


def _populate_single_geometry(
    staged_root: Path,
    frame_row: dict,
    *,
    method: str = "sdpose_opt",
    skip_assets: set[str] | None = None,
    skel_size_override: tuple[int, int] | None = None,
    record_hw_override: tuple[int, int] | None = None,
) -> None:
    skip = skip_assets or set()
    fid = frame_row["frame_id"]
    note = frame_row["clip_id"]
    h, w = frame_row["original_hw"]
    g = staged_root / "geometry"

    if "skeleton" not in skip:
        sz = skel_size_override if skel_size_override is not None else (w, h)
        _make_png(g / "skeleton" / "sdpose_2d" / note / f"{fid}_skeleton.png", size=sz)
    if "keypoints_json" not in skip:
        _write_json(
            g / "skeleton" / "sdpose_2d_kp" / note / f"{fid}_keypoints.json",
            {"frame_id": fid, "width": w, "height": h, "valid_count": 120},
        )
    if "smplx" not in skip:
        smpl_p = g / "smplx" / method / note / f"{fid}.pt"
        smpl_p.parent.mkdir(parents=True, exist_ok=True)
        smpl_p.write_bytes(b"MOCK_SMPLX_TENSOR_PAYLOAD")
    if "depth" not in skip:
        _make_png(g / "depth" / method / note / f"{fid}_depth.png", size=(w, h))
    if "normal" not in skip:
        _make_png(g / "normal" / method / note / f"{fid}_normal.png", size=(w, h))
    if "record_json" not in skip:
        rh, rw = record_hw_override if record_hw_override is not None else (h, w)
        _write_json(
            g / "records" / note / f"{fid}.json",
            {"fid": fid, "note": note, "width": rw, "height": rh, "fg_pixels": 1234},
        )


# ---------------------------------------------------------------------------
# Tests for v12c_review_helper.py
# ---------------------------------------------------------------------------

class TestV12cReviewHelper(unittest.TestCase):
    def _build_mock_v12c_auto(self, root: Path, n_pairs: int = 23, n_sft: int = 6) -> tuple[Path, list[dict]]:
        pics_dir = root / "pics"
        auto_dir = root / "auto"
        rl_pairs: list[dict] = []
        sft_pairs: list[dict] = []

        for i in range(n_pairs):
            note_a = f"note{i:04d}aaaaaaaaaaaaaaaa"[:24]
            note_b = note_a if i % 4 != 0 else f"note{i + 100:04d}bbbbbbbbbbbbbbbb"[:24]
            pa = pics_dir / note_a / f"{note_a}_00.jpg"
            pb = pics_dir / note_b / f"{note_b}_01.jpg"
            sha_a = _make_jpeg(pa, size=(300, 400), color=((i * 11) % 250, 70, 90))
            sha_b = _make_jpeg(pb, size=(300, 400), color=(90, (i * 13 + 30) % 250, 120))

            is_sft = i < n_sft
            tiers = ["sft", "rl", "v12_rl_thresholds"] if is_sft else ["rl", "v12_rl_thresholds"]
            entry = {
                "pair_id": f"v12r2_{i:04d}deadbeef0000",
                "tiers": tiers,
                "cross_round": (i % 3 == 0),
                "dir_a": note_a,
                "dir_b": note_b,
                "src_a": pa.name,
                "src_b": pb.name,
                "src_path_a": str(pa),
                "src_path_b": str(pb),
                "sha_a": sha_a,
                "sha_b": sha_b,
                "face_min": 0.62 if is_sft else 0.44,
                "face_mean": 0.68 if is_sft else 0.49,
                "bg_sim": 0.91 if is_sft else 0.65,
                "l1_bg": 14.5 if is_sft else 33.2,
                "pose_mean": 0.35,
                "pose_diffs": [0.30, 0.40],
                "mask_pose": 0.25,
                "person_col_sim": 0.72,
                "sharpness_lap": [220.0, 210.0],
                "person_frac": [0.22, 0.24],
                "perm": [0, 1],
                "visual_review": "not_run",
                "training_approved": False,
            }
            rl_pairs.append(entry)
            if is_sft:
                sft_pairs.append(dict(entry))

        _write_json(
            auto_dir / "rl" / "pairs_manifest.json",
            {"pairs": rl_pairs, "total_pairs": len(rl_pairs), "pose_backend": "sdpose", "visual_review": "not_run"},
        )
        _write_json(
            auto_dir / "sft" / "pairs_manifest.json",
            {"pairs": sft_pairs, "total_pairs": len(sft_pairs), "pose_backend": "sdpose", "visual_review": "not_run"},
        )
        return auto_dir, rl_pairs

    def test_build_r1_r2_finalize_full_flow_and_formal_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            auto_dir, rl_pairs = self._build_mock_v12c_auto(tmp, n_pairs=23, n_sft=6)

            # 1) build-r1
            r1_dir = tmp / "r1_out"
            idx1 = v12c.build_r1(auto_dir, r1_dir)
            self.assertEqual(idx1["total_items"], 23)
            self.assertEqual(idx1["sft_items"], 6)
            self.assertEqual(idx1["total_pages"], 2)  # 4x5=20 -> 20 + 3
            self.assertEqual(idx1["pages"][0]["count"], 20)
            self.assertEqual(idx1["pages"][1]["count"], 3)
            self.assertEqual(idx1["img_h"], 260)

            # Refuse overwrite without --overwrite
            with self.assertRaises(FileExistsError):
                v12c.build_r1(auto_dir, r1_dir)

            queue = v12c.load_json(r1_dir / "queue.json")
            self.assertEqual(len(queue), 23)
            for i, e in enumerate(queue):
                self.assertEqual(e["sid"], f"v12c_{i:03d}_{e['pair_id']}")
                self.assertIn("face_min", e["metrics"])
                self.assertIn("l1_bg", e["metrics"])
            for pmeta in idx1["pages"]:
                sp = Path(pmeta["sheet_path"])
                self.assertTrue(sp.is_file())
                with Image.open(sp) as im:
                    self.assertEqual(im.mode, "RGB")
                    self.assertEqual(im.size, (pmeta["width"], pmeta["height"]))

            # 2) build-r2 (5 non-good items -> 2x2 => 2 pages: 4 + 1, >=600px/side)
            r1_verdicts_path = tmp / "r1_verdicts.jsonl"
            r1_rows = []
            for i, e in enumerate(queue):
                if i in (0, 2):
                    v, rsn = "bad", "occlusion"
                elif i in (1, 7, 15):
                    v, rsn = "review", "check hands"
                else:
                    v, rsn = "good", "clear"
                r1_rows.append({"sid": e["sid"], "verdict": v, "reason": rsn})
            _write_jsonl(r1_verdicts_path, r1_rows)

            r2_dir = tmp / "r2_out"
            with self.assertRaises(ValueError):
                v12c.build_r2(r1_dir / "queue.json", r1_verdicts_path, r2_dir, side_px=599)

            idx2 = v12c.build_r2(r1_dir / "queue.json", r1_verdicts_path, r2_dir, side_px=640)
            self.assertEqual(idx2["total_items"], 5)
            self.assertEqual(idx2["total_pages"], 2)
            self.assertEqual(idx2["pages"][0]["count"], 4)
            self.assertEqual(idx2["pages"][1]["count"], 1)
            for pmeta in idx2["pages"]:
                sp = Path(pmeta["sheet_path"])
                self.assertTrue(sp.is_file())
                with Image.open(sp) as im:
                    # 1 pair side-by-side is >= 2*640=1280 wide, >= 640 tall
                    self.assertGreaterEqual(im.width, 1280)
                    self.assertGreaterEqual(im.height, 640)

            # 3) finalize with mock formal two-person datasets containing 1 reversed duplicate!
            datasets_root = tmp / "formal_datasets"
            dup_entry = queue[3]  # an SFT+RL good pair in R1
            _make_formal_dataset(
                datasets_root / "xiaohongshu(two)",
                frames=[{"frame_id": "f_other_0", "clip_id": "n0", "rgb_sha256": "aaa"}],
                pairs=[],
            )
            _make_formal_dataset(
                datasets_root / "xiaohognshu(two-rl)",
                frames=[
                    {"frame_id": "f_dup_b", "clip_id": "n_dup", "rgb_sha256": dup_entry["sha_b"]},
                    {"frame_id": "f_dup_a", "clip_id": "n_dup", "rgb_sha256": dup_entry["sha_a"]},
                ],
                pairs=[
                    {
                        "pair_id": "existing_reversed_pair",
                        "note_id": "n_dup",
                        "source_frame_id": "f_dup_b",
                        "target_frame_id": "f_dup_a",
                    }
                ],
            )

            # R2 resolves all 5 non-good items: idx 0,2 stay bad; idx 1,7 overturned to good; idx 15 bad
            r2_verdicts_path = tmp / "r2_verdicts.jsonl"
            _write_jsonl(
                r2_verdicts_path,
                [
                    {"sid": queue[0]["sid"], "verdict": "bad", "reason": "confirmed bad"},
                    {"sid": queue[1]["sid"], "verdict": "good", "reason": "overturned good"},
                    {"sid": queue[2]["sid"], "verdict": "bad", "reason": "confirmed bad"},
                    {"sid": queue[7]["sid"], "verdict": "good", "reason": "overturned good"},
                    {"sid": queue[15]["sid"], "verdict": "bad", "reason": "blurry"},
                ],
            )

            fin_dir = tmp / "final_out"
            summ = v12c.finalize_review(
                r1_dir / "queue.json",
                r1_verdicts_path,
                r2_verdicts_path,
                fin_dir,
                datasets_root=datasets_root,
                verify_files=True,
            )
            self.assertEqual(summ["visual_review"], "passed_2round")
            self.assertEqual(summ["remaining_review"], 0)
            self.assertEqual(summ["final_counts"]["good"], 20)
            self.assertEqual(summ["final_counts"]["bad"], 3)
            self.assertEqual(summ["duplicates_in_formal_good_excluded"], 1)
            self.assertEqual(summ["approved"]["rl"]["count"], 19)  # 20 good - 1 formal dup
            # SFT was indices 0..5: 0,2 bad, 3 formal dup -> 3 approved SFT (1,4,5)
            self.assertEqual(summ["approved"]["sft"]["count"], 3)

            sft_man = v12c.load_json(fin_dir / "reviewed" / "sft" / "pairs_manifest.json")
            rl_man = v12c.load_json(fin_dir / "reviewed" / "rl" / "pairs_manifest.json")
            self.assertEqual(sft_man["visual_review"], "passed_2round")
            self.assertEqual(rl_man["visual_review"], "passed_2round")
            self.assertTrue({p["pair_id"] for p in sft_man["pairs"]} <= {p["pair_id"] for p in rl_man["pairs"]})
            self.assertNotIn(dup_entry["pair_id"], {p["pair_id"] for p in rl_man["pairs"]})

            final_rows = v12c.load_jsonl(fin_dir / "final_verdicts.jsonl")
            self.assertEqual(len(final_rows), 23)
            dup_row = [r for r in final_rows if r["pair_id"] == dup_entry["pair_id"]][0]
            self.assertEqual(dup_row["duplicate_in"], ["xiaohognshu(two-rl)"])
            self.assertFalse(dup_row["approved"])

    def test_build_r1_and_finalize_error_cases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            auto_dir, rl_pairs = self._build_mock_v12c_auto(tmp, n_pairs=4, n_sft=2)

            # Error 1: SFT contains a pair not in RL
            sft_p = auto_dir / "sft" / "pairs_manifest.json"
            bad_sft = v12c.load_json(sft_p)
            orphan = dict(bad_sft["pairs"][0])
            orphan["pair_id"] = "orphan_not_in_rl"
            bad_sft["pairs"].append(orphan)
            _write_json(sft_p, bad_sft)
            with self.assertRaisesRegex(ValueError, "NOT in RL"):
                v12c.build_r1(auto_dir, tmp / "bad_r1_1")

            # Restore valid SFT manifest
            bad_sft["pairs"].pop()
            _write_json(sft_p, bad_sft)

            # Error 2: Image tampered -> SHA mismatch
            img_p = Path(rl_pairs[0]["src_path_a"])
            orig_bytes = img_p.read_bytes()
            _make_jpeg(img_p, size=(200, 200), color=(1, 2, 3))
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                v12c.build_r1(auto_dir, tmp / "bad_r1_2")
            img_p.write_bytes(orig_bytes)

            # Build valid R1 for finalize error tests
            r1_dir = tmp / "r1_ok"
            v12c.build_r1(auto_dir, r1_dir)
            queue = v12c.load_json(r1_dir / "queue.json")
            ds_root = tmp / "formal"
            _make_formal_dataset(ds_root / "xiaohongshu(two)", [], [])
            _make_formal_dataset(ds_root / "xiaohognshu(two-rl)", [], [])

            # Error 3: Incomplete R1 coverage
            r1_inc = _write_jsonl(tmp / "r1_inc.jsonl", [{"sid": queue[0]["sid"], "verdict": "good"}])
            r2_empty = _write_jsonl(tmp / "r2_empty.jsonl", [])
            with self.assertRaisesRegex(ValueError, "missing"):
                v12c.finalize_review(r1_dir / "queue.json", r1_inc, r2_empty, tmp / "fin_e1", datasets_root=ds_root)

            # Error 4: Duplicate sid in R1
            r1_dup = _write_jsonl(
                tmp / "r1_dup.jsonl",
                [{"sid": e["sid"], "verdict": "good"} for e in queue] + [{"sid": queue[0]["sid"], "verdict": "good"}],
            )
            with self.assertRaisesRegex(ValueError, "duplicate"):
                v12c.finalize_review(r1_dir / "queue.json", r1_dup, r2_empty, tmp / "fin_e2", datasets_root=ds_root)

            # Error 5: Unknown sid in R1
            r1_unk = _write_jsonl(
                tmp / "r1_unk.jsonl",
                [{"sid": e["sid"], "verdict": "good"} for e in queue] + [{"sid": "v12c_999_unknown", "verdict": "good"}],
            )
            with self.assertRaisesRegex(ValueError, "unknown"):
                v12c.finalize_review(r1_dir / "queue.json", r1_unk, r2_empty, tmp / "fin_e3", datasets_root=ds_root)

            # Error 6: Missing R2 for R1 non-good
            r1_has_bad = _write_jsonl(
                tmp / "r1_bad.jsonl",
                [
                    {"sid": queue[0]["sid"], "verdict": "review"},
                    {"sid": queue[1]["sid"], "verdict": "good"},
                    {"sid": queue[2]["sid"], "verdict": "good"},
                    {"sid": queue[3]["sid"], "verdict": "good"},
                ],
            )
            with self.assertRaisesRegex(ValueError, "missing 1 R1 non-good"):
                v12c.finalize_review(r1_dir / "queue.json", r1_has_bad, r2_empty, tmp / "fin_e4", datasets_root=ds_root)

            # Error 7: Remaining "review" in R2
            r2_still_review = _write_jsonl(tmp / "r2_rev.jsonl", [{"sid": queue[0]["sid"], "verdict": "review"}])
            with self.assertRaisesRegex(ValueError, "invalid verdicts"):
                v12c.finalize_review(
                    r1_dir / "queue.json", r1_has_bad, r2_still_review, tmp / "fin_e5", datasets_root=ds_root
                )

    def test_v12c_cli_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            auto_dir, _ = self._build_mock_v12c_auto(tmp, n_pairs=3, n_sft=1)
            r1_dir = tmp / "cli_r1"
            r2_dir = tmp / "cli_r2"
            fin_dir = tmp / "cli_fin"
            ds_root = tmp / "cli_ds"
            _make_formal_dataset(ds_root / "xiaohongshu(two)", [], [])
            _make_formal_dataset(ds_root / "xiaohognshu(two-rl)", [], [])

            self.assertEqual(v12c.main(["build-r1", "--v12c-auto", str(auto_dir), "--out-dir", str(r1_dir)]), 0)
            queue = v12c.load_json(r1_dir / "queue.json")
            r1_v = _write_jsonl(
                tmp / "r1.jsonl",
                [
                    {"sid": queue[0]["sid"], "verdict": "good", "reason": "ok"},
                    {"sid": queue[1]["sid"], "verdict": "review", "reason": "check"},
                    {"sid": queue[2]["sid"], "verdict": "bad", "reason": "blur"},
                ],
            )
            self.assertEqual(
                v12c.main(["build-r2", "--queue", str(r1_dir / "queue.json"), "--r1-verdicts", str(r1_v), "--out-dir", str(r2_dir)]),
                0,
            )
            r2_v = _write_jsonl(
                tmp / "r2.jsonl",
                [
                    {"sid": queue[1]["sid"], "verdict": "good", "reason": "ok now"},
                    {"sid": queue[2]["sid"], "verdict": "bad", "reason": "still blur"},
                ],
            )
            self.assertEqual(
                v12c.main(
                    [
                        "finalize",
                        "--queue",
                        str(r1_dir / "queue.json"),
                        "--r1-verdicts",
                        str(r1_v),
                        "--r2-verdicts",
                        str(r2_v),
                        "--datasets-root",
                        str(ds_root),
                        "--out-dir",
                        str(fin_dir),
                    ]
                ),
                0,
            )
            self.assertTrue((fin_dir / "reviewed" / "summary.json").is_file())


# ---------------------------------------------------------------------------
# Tests for stage_and_audit.py
# ---------------------------------------------------------------------------

class TestStageAndAudit(unittest.TestCase):
    def _build_single_approved_inputs(self, tmp: Path) -> dict:
        src = tmp / "raw_single"
        n1 = "6a1b2c3d4e5f000000000001"
        n2 = "6a1b2c3d4e5f000000000002"
        n3 = "7b2c3d4e5f60000000000003"

        # Note 1: 3 images; p1 (0->1, SFT, l1_bg=0.0!) and p2 (0->2, RL-only); image 0 shared!
        # Also include a colliding idx image (n1_01.jpg vs n1_1.jpg -> both parse to idx=1, different SHA!)
        img_n1_0 = src / n1 / f"{n1}_0.jpg"
        img_n1_1 = src / n1 / f"{n1}_1.jpg"
        img_n1_01_diff = src / "alt" / f"{n1}_01.jpg"  # same parsed idx=1, different bytes!
        img_n1_2 = src / n1 / f"{n1}_2.jpg"
        img_n2_0 = src / n2 / f"{n2}_0.jpg"
        img_n2_1 = src / n2 / f"{n2}_1.jpg"
        img_n3_0 = src / n3 / f"{n3}_0.jpg"
        img_n3_1 = src / n3 / f"{n3}_1.jpg"

        shas = {
            "n1_0": _make_jpeg(img_n1_0, size=(240, 320), color=(200, 40, 40)),
            "n1_1": _make_jpeg(img_n1_1, size=(240, 320), color=(40, 200, 40)),
            "n1_01_diff": _make_jpeg(img_n1_01_diff, size=(240, 320), color=(40, 40, 200)),
            "n1_2": _make_jpeg(img_n1_2, size=(240, 320), color=(200, 200, 40)),
            "n2_0": _make_jpeg(img_n2_0, size=(320, 240), color=(180, 90, 20)),
            "n2_1": _make_jpeg(img_n2_1, size=(320, 240), color=(20, 90, 180)),
            "n3_0": _make_jpeg(img_n3_0, size=(256, 384), color=(150, 150, 150)),
            "n3_1": _make_jpeg(img_n3_1, size=(256, 384), color=(60, 120, 180)),
        }

        # Pair 1: SFT with l1_bg == 0.0 (critical falsy-zero edge case!)
        p1 = {
            "pair_id": "sp_001_l1zero",
            "note_id": n1,
            "src_path_a": str(img_n1_0),
            "src_path_b": str(img_n1_1),
            "sha_a": shas["n1_0"],
            "sha_b": shas["n1_1"],
            "bg_sim": 0.95,
            "face_sim": 0.71,
            "pose_diff": 0.42,
            "mask_pose": 0.28,
            "center_dist": 0.04,
            "l1_bg": 0.0,
            "bg_color_sim": 0.99,
            "person_col_sim": 0.78,
            "person_frac": [0.25, 0.26],
            "pfrac_ratio": 1.04,
            "ar_ratio": 1.0,
            "sharpness_lap": [250.0, 240.0],
        }
        # Pair 2: SFT normal positive l1_bg, also triggers frame_id index collision (n1_01_diff -> idx=1)
        p2 = {
            "pair_id": "sp_002_sft_normal",
            "note_id": n1,
            "src_path_a": str(img_n1_0),
            "src_path_b": str(img_n1_01_diff),
            "sha_a": shas["n1_0"],
            "sha_b": shas["n1_01_diff"],
            "bg_sim": 0.89,
            "face_sim": 0.65,
            "pose_diff": 0.51,
            "mask_pose": 0.31,
            "center_dist": 0.08,
            "l1_bg": 12.4,
            "bg_color_sim": 0.91,
            "person_col_sim": 0.66,
            "person_frac": [0.25, 0.27],
            "pfrac_ratio": 1.08,
            "ar_ratio": 1.0,
            "sharpness_lap": [250.0, 210.0],
        }
        # Pair 3: RL-only (bg_sim below SFT 0.83)
        p3 = {
            "pair_id": "sp_003_rl_only",
            "note_id": n1,
            "src_path_a": str(img_n1_0),
            "src_path_b": str(img_n1_2),
            "sha_a": shas["n1_0"],
            "sha_b": shas["n1_2"],
            "bg_sim": 0.64,
            "face_sim": 0.52,
            "pose_diff": 0.60,
            "mask_pose": 0.35,
            "center_dist": 0.12,
            "l1_bg": 34.0,
            "bg_color_sim": 0.70,
            "person_col_sim": 0.58,
            "person_frac": [0.25, 0.22],
            "pfrac_ratio": 1.13,
            "ar_ratio": 1.0,
            "sharpness_lap": [250.0, 190.0],
        }
        # Pair 4: Note 2 SFT (will test missing geometry asset)
        p4 = {
            "pair_id": "sp_004_note2_sft",
            "note_id": n2,
            "src_path_a": str(img_n2_0),
            "src_path_b": str(img_n2_1),
            "sha_a": shas["n2_0"],
            "sha_b": shas["n2_1"],
            "bg_sim": 0.88,
            "face_sim": 0.61,
            "pose_diff": 0.38,
            "mask_pose": 0.25,
            "center_dist": 0.05,
            "l1_bg": 15.0,
            "bg_color_sim": 0.87,
            "person_col_sim": 0.63,
            "person_frac": [0.30, 0.31],
            "pfrac_ratio": 1.03,
            "ar_ratio": 1.0,
            "sharpness_lap": [300.0, 290.0],
        }
        # Pair 5: Note 3 RL-only (will test resolution mismatch on skeleton)
        p5 = {
            "pair_id": "sp_005_note3_rl",
            "note_id": n3,
            "src_path_a": str(img_n3_0),
            "src_path_b": str(img_n3_1),
            "sha_a": shas["n3_0"],
            "sha_b": shas["n3_1"],
            "bg_sim": 0.60,
            "face_sim": 0.45,
            "pose_diff": 0.48,
            "mask_pose": 0.29,
            "center_dist": 0.09,
            "l1_bg": 38.0,
            "bg_color_sim": 0.65,
            "person_col_sim": 0.55,
            "person_frac": [0.20, 0.21],
            "pfrac_ratio": 1.05,
            "ar_ratio": 1.0,
            "sharpness_lap": [180.0, 175.0],
        }

        sft_json = _write_json(tmp / "approved_sft.json", {"pairs": [p1, p2, p4]})
        rl_json = _write_json(tmp / "approved_rl.json", {"pairs": [p1, p2, p3, p4, p5]})
        return {
            "sft_json": sft_json,
            "rl_json": rl_json,
            "shas": shas,
            "notes": (n1, n2, n3),
            "pairs": [p1, p2, p3, p4, p5],
        }

    def test_stage_single_dedup_schema_and_sync_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fx = self._build_single_approved_inputs(tmp)
            staged = tmp / "staged_single"

            # Refuse non-empty out-root
            non_empty = tmp / "non_empty"
            non_empty.mkdir()
            (non_empty / "existing.txt").write_text("hi", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                sa.stage_single(fx["rl_json"], fx["sft_json"], non_empty)

            # Reject SHA mismatch
            bad_sft = sa.load_json(fx["sft_json"])
            bad_sft["pairs"][0]["sha_a"] = "0" * 64
            bad_sft_path = _write_json(tmp / "bad_sft.json", bad_sft)
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                sa.stage_single(fx["rl_json"], bad_sft_path, tmp / "staged_bad_sha")

            # Run valid staging
            summary = sa.stage_single(fx["rl_json"], fx["sft_json"], staged, source_tag="xhs_new_20261231")
            self.assertEqual(summary["total_pairs"], 5)
            self.assertEqual(summary["sft_pairs"], 3)
            self.assertEqual(summary["rl_only_pairs"], 2)
            # 8 unique images across 5 pairs (n1_0 shared across p1, p2, p3!)
            self.assertEqual(summary["unique_frames"], 8)

            frames = sa.load_jsonl(staged / "frames" / "frames.jsonl")
            rel_frames = sa.load_jsonl(staged / "frames" / "frames_relative.jsonl")
            pairs = sa.load_jsonl(staged / "pairs" / "pairs.jsonl")
            sft_rows = sa.load_jsonl(staged / "pairs" / "sft.jsonl")
            rl_only_rows = sa.load_jsonl(staged / "pairs" / "rl_only.jsonl")
            geom_man = sa.load_json(staged / "geometry_manifest.json")

            self.assertEqual(len(frames), 8)
            self.assertEqual(len(rel_frames), 8)
            self.assertEqual(len(geom_man), 8)
            self.assertEqual(len(sft_rows) + len(rl_only_rows), len(pairs))

            # Verify colliding idx=1 in n1 got deterministic suffix without overwriting
            n1 = fx["notes"][0]
            n1_fids = sorted(f["frame_id"] for f in frames if f["clip_id"] == n1)
            self.assertEqual(len(n1_fids), 4)
            self.assertIn(f"{n1}_1", n1_fids)
            suffixed = [fid for fid in n1_fids if fid.startswith(f"{n1}_1_")]
            self.assertEqual(len(suffixed), 1)
            self.assertEqual(suffixed[0], f"{n1}_1_{fx['shas']['n1_01_diff'][:8]}")

            # Verify shared n1_0 frame lists all 3 referencing pair_ids
            f_n1_0 = [f for f in frames if f["frame_id"] == f"{n1}_0"][0]
            self.assertEqual(
                f_n1_0["source_pair_ids"],
                ["sp_001_l1zero", "sp_002_sft_normal", "sp_003_rl_only"],
            )
            self.assertEqual(f_n1_0["original_hw"], [320, 240])

            # Verify xhs_rl_v1 pair schema & l1_bg == 0.0 preserved accurately
            p1_row = [p for p in pairs if p["pair_id"] == "sp_001_l1zero"][0]
            self.assertEqual(p1_row["schema"], "xhs_rl_v1")
            self.assertEqual(p1_row["disk_status"], "complete")
            self.assertEqual(p1_row["screen"]["visual_review"], "passed_2round")
            self.assertEqual(p1_row["screen"]["l1_bg"], 0.0)
            for req_key in (
                "bg_sim",
                "face_sim",
                "pose_diff",
                "mask_pose",
                "center_dist",
                "l1_bg",
                "bg_color_sim",
                "person_col_sim",
                "person_frac",
                "pfrac_ratio",
                "ar_ratio",
                "resolution",
                "sharpness_lap",
                "source",
                "in_rl_mined",
                "meets_rl_gates",
                "rl_gate_fail",
                "visual_review",
            ):
                self.assertIn(req_key, p1_row["screen"])

            # Verify staged integrity passes both our checker and repo's sync_xhs_review_20261224 checker
            integ = sa.check_staged_dataset_integrity(staged, check_disk_rgb=True)
            self.assertTrue(integ["ok"], msg=f"Unexpected integrity errors: {integ['errors']}")

            sync_script = Path(__file__).resolve().parents[3] / "scripts" / "data" / "sync_xhs_review_20261224.py"
            if sync_script.is_file():
                spec = importlib.util.spec_from_file_location("sync_xhs_20261224_ref", sync_script)
                assert spec and spec.loader
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                ref_check = mod.check_dataset_integrity(staged, check_disk_rgb=True)
                self.assertTrue(ref_check["ok"], msg=f"sync checker errors: {ref_check['errors']}")

    def test_index_single_geometry_and_strict_sft_l1_zero_reporting(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fx = self._build_single_approved_inputs(tmp)
            staged = tmp / "staged_geo"
            sa.stage_single(fx["rl_json"], fx["sft_json"], staged)

            frames = sa.load_jsonl(staged / "frames" / "frames.jsonl")
            n1, n2, n3 = fx["notes"]
            for fr in frames:
                if fr["frame_id"] == f"{n2}_1":
                    # Missing depth asset
                    _populate_single_geometry(staged, fr, skip_assets={"depth"})
                elif fr["frame_id"] == f"{n3}_1":
                    # Resolution mismatch on skeleton PNG
                    _populate_single_geometry(staged, fr, skel_size_override=(100, 100))
                else:
                    _populate_single_geometry(staged, fr)

            res = sa.index_single_geometry(staged)
            self.assertEqual(res["total_frames"], 8)
            self.assertEqual(res["frames_with_geometry"], 6)
            self.assertEqual(res["geometry_missing_frames"], 2)
            # Only p1, p2, p3 (note1) have both ends complete & resolution-matched
            self.assertEqual(res["pairs_with_complete_geometry"], 3)

            gmiss = sa.load_jsonl(staged / "pairs" / "geometry_missing_frames.jsonl")
            gmiss_by_fid = {r["frame_id"]: r for r in gmiss}
            self.assertIn(f"{n2}_1", gmiss_by_fid)
            self.assertIn("depth", gmiss_by_fid[f"{n2}_1"]["missing_assets"])
            self.assertIn(f"{n3}_1", gmiss_by_fid)
            self.assertTrue(any("skeleton" in m for m in gmiss_by_fid[f"{n3}_1"]["resolution_mismatches"]))

            # Verify strict_metrics.jsonl and l1_bg == 0.0 handling vs prepare_v911_exact!
            strict_rows = sa.load_jsonl(staged / "pairs" / "strict_metrics.jsonl")
            by_pid = {r["pair_id"]: r for r in strict_rows}

            # p1 has l1_bg == 0.0 and complete geometry -> passes strict, excluded by prepare_v911_exact!
            self.assertTrue(by_pid["sp_001_l1zero"]["l1_bg_is_zero"])
            self.assertTrue(by_pid["sp_001_l1zero"]["passes_strict_metrics"])
            self.assertTrue(by_pid["sp_001_l1zero"]["strict_sft_ready"])
            self.assertFalse(by_pid["sp_001_l1zero"]["passes_prepare_v911_exact_metrics"])
            self.assertFalse(by_pid["sp_001_l1zero"]["prepare_v911_exact_ready"])

            # p2 has positive l1_bg=12.4 and complete geometry -> passes both!
            self.assertTrue(by_pid["sp_002_sft_normal"]["strict_sft_ready"])
            self.assertTrue(by_pid["sp_002_sft_normal"]["prepare_v911_exact_ready"])

            # p3 fails strict bg_sim & l1_bg
            self.assertFalse(by_pid["sp_003_rl_only"]["passes_strict_metrics"])
            self.assertIn("bg_sim", by_pid["sp_003_rl_only"]["strict_fail_reasons"])
            self.assertIn("l1_bg", by_pid["sp_003_rl_only"]["strict_fail_reasons"])

            # p4 passes strict metrics (and has v911 required files: s_dep + t_sk + smplx + kp, only missing target depth!)
            self.assertTrue(by_pid["sp_004_note2_sft"]["passes_strict_metrics"])
            self.assertFalse(by_pid["sp_004_note2_sft"]["has_complete_geometry"])
            self.assertFalse(by_pid["sp_004_note2_sft"]["strict_sft_ready"])
            self.assertTrue(by_pid["sp_004_note2_sft"]["has_v911_required_geometry"])

            ss = res["strict_sft_summary"]
            self.assertEqual(ss["strict_metrics_pass"], 3)  # p1, p2, p4
            self.assertEqual(ss["strict_sft_ready"], 2)  # p1, p2
            self.assertEqual(ss["prepare_v911_exact_metrics_pass"], 2)  # p2, p4
            self.assertEqual(ss["l1_bg_zero_count"], 1)
            self.assertEqual(ss["l1_bg_zero_excluded_by_v911_falsy_bug"], 1)

            # Integrity must still pass after indexing geometry
            integ = sa.check_staged_dataset_integrity(staged, check_disk_rgb=True)
            self.assertTrue(integ["ok"], msg=f"Integrity errors after geometry index: {integ['errors']}")

    def test_dryrun_merge_audit_readonly_dedup_collisions_and_holdout(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fx = self._build_single_approved_inputs(tmp)
            staged = tmp / "staged_single"
            sa.stage_single(fx["rl_json"], fx["sft_json"], staged)
            frames = sa.load_jsonl(staged / "frames" / "frames.jsonl")
            for fr in frames:
                _populate_single_geometry(staged, fr)
            sa.index_single_geometry(staged)

            n1, n2, n3 = fx["notes"]
            shas = fx["shas"]

            # Build mock formal datasets root with:
            # 1) Exact directed duplicate of p1 (n1_0 -> n1_1)
            # 2) Reversed duplicate of p3 (n1_2 -> n1_0)
            # 3) Frame ID collision on f"{n2}_0" (same frame_id, DIFFERENT rgb_sha256!)
            # 4) Pre-existing unique formal pair so before counts are non-trivial
            ds_root = tmp / "formal_datasets"
            _make_formal_dataset(
                ds_root / "xiaohongshu(single-rl)",
                frames=[
                    {"frame_id": "formal_f0", "clip_id": n1, "rgb_sha256": shas["n1_0"]},
                    {"frame_id": "formal_f1", "clip_id": n1, "rgb_sha256": shas["n1_1"]},
                    {"frame_id": "formal_f2", "clip_id": n1, "rgb_sha256": shas["n1_2"]},
                    {"frame_id": f"{n2}_0", "clip_id": "other_note", "rgb_sha256": "deadbeef" * 8},
                    {"frame_id": "formal_f9", "clip_id": "formal_only_note", "rgb_sha256": "cafebabe" * 8},
                ],
                pairs=[
                    {
                        "pair_id": "old_exact_p1",
                        "note_id": n1,
                        "source_frame_id": "formal_f0",
                        "target_frame_id": "formal_f1",
                        "is_sft": True,
                    },
                    {
                        "pair_id": "old_rev_p3",
                        "note_id": n1,
                        "source_frame_id": "formal_f2",
                        "target_frame_id": "formal_f0",
                        "is_sft": False,
                    },
                    {
                        "pair_id": "old_unrelated",
                        "note_id": "formal_only_note",
                        "source_frame_id": f"{n2}_0",
                        "target_frame_id": "formal_f9",
                        "is_sft": False,
                    },
                ],
                with_rl_splits=True,
                geo_pair_ids={"old_exact_p1", "old_unrelated"},
            )
            _make_formal_dataset(
                ds_root / "xiaohongshu(single-sft)",
                frames=[
                    {"frame_id": "formal_f0", "clip_id": n1, "rgb_sha256": shas["n1_0"]},
                    {"frame_id": "formal_f1", "clip_id": n1, "rgb_sha256": shas["n1_1"]},
                ],
                pairs=[
                    {
                        "pair_id": "old_exact_p1",
                        "note_id": n1,
                        "source_frame_id": "formal_f0",
                        "target_frame_id": "formal_f1",
                        "is_sft": True,
                    }
                ],
                geo_pair_ids={"old_exact_p1"},
            )
            _make_formal_dataset(ds_root / "xiaohongshu(two)", [], [])
            _make_formal_dataset(ds_root / "xiaohognshu(two-rl)", [], [])

            # Mock V12c reviewed output
            v12c_rev = tmp / "v12c_final"
            v12c_pair = {
                "pair_id": "v12r2_new_001",
                "dir_a": "two_note_a",
                "dir_b": "two_note_a",
                "src_a": "two_note_a_0.jpg",
                "src_b": "two_note_a_1.jpg",
                "sha_a": "11" * 32,
                "sha_b": "22" * 32,
            }
            _write_json(
                v12c_rev / "reviewed" / "sft" / "pairs_manifest.json",
                {"visual_review": "passed_2round", "total_pairs": 1, "pairs": [v12c_pair]},
            )
            _write_json(
                v12c_rev / "reviewed" / "rl" / "pairs_manifest.json",
                {"visual_review": "passed_2round", "total_pairs": 1, "pairs": [v12c_pair]},
            )

            # Holdout notes file matching n3 by 8-char prefix!
            holdout_txt = tmp / "holdout.txt"
            holdout_txt.write_text(f"{n3[:8]}ffffffffffffffff\n", encoding="utf-8")

            # Empty lock dir — audit MUST NOT create lock files in it!
            lock_dir = tmp / "locks"
            lock_dir.mkdir()

            before_formal_digest = _tree_digest(ds_root)
            before_lock_digest = _tree_digest(lock_dir)

            audit_dir = tmp / "audit_out"
            report = sa.dryrun_merge_audit(
                datasets_root=ds_root,
                out_dir=audit_dir,
                staged_single=staged,
                v12c_reviewed=v12c_rev,
                lock_dir=lock_dir,
                holdout_notes_paths=[holdout_txt],
            )

            # Assert 100% read-only on formal datasets AND lock_dir!
            self.assertEqual(before_formal_digest, _tree_digest(ds_root))
            self.assertEqual(before_lock_digest, _tree_digest(lock_dir))
            self.assertTrue(report["formal_datasets_unchanged_during_audit"])
            self.assertTrue((audit_dir / "dryrun_merge_report.json").is_file())
            self.assertTrue(Path(report["formal_snapshot_path"]).is_file())

            # Snapshot has all 4 formal datasets
            snap = sa.load_json(Path(report["formal_snapshot_path"]))
            for name in sa.FORMAL_DATASETS:
                self.assertTrue(snap["datasets"][name]["exists"])

            # Check single -> single-rl projection
            proj = report["projections"]["staged_single_into_single_rl"]
            dedup = proj["deduplication"]
            self.assertEqual(dedup["frame_sha_overlap_count"], 3)  # n1_0, n1_1, n1_2
            self.assertEqual(dedup["frame_id_collision_count"], 1)
            self.assertEqual(dedup["frame_id_collisions"][0]["frame_id"], f"{n2}_0")
            self.assertEqual(dedup["exact_directed_pair_overlap_count"], 1)  # p1
            self.assertEqual(dedup["reversed_pair_overlap_count"], 1)  # p3
            self.assertEqual(dedup["reversed_pair_ids"], ["sp_003_rl_only"])
            self.assertEqual(dedup["unordered_pair_overlap_count"], 2)  # p1 + p3

            # Note overlap & holdout prefix match
            no = proj["note_overlap"]
            self.assertEqual(no["target_dataset_overlap_count"], 1)  # n1
            self.assertEqual(no["holdout_prefix8_overlap_notes"], [n3])
            self.assertEqual(no["holdout_affected_pair_ids"], ["sp_005_note3_rl"])

            # Exact before / net_new / after projected counts:
            # 5 staged pairs - 2 dup (p1, p3) = 3 net new (p2[sft], p4[sft], p5[rl_only])
            # Needed new frames for p2, p4, p5: n1_01_diff, n2_0, n2_1, n3_0, n3_1 = 5 (n1_0 already in formal)
            # All 3 net new pairs have complete geometry!
            pc = proj["projected_counts"]
            self.assertEqual(pc["before"]["frames"], 5)
            self.assertEqual(pc["before"]["pairs"], 3)
            self.assertEqual(pc["before"]["sft"], 1)
            self.assertEqual(pc["before"]["rl_only"], 2)
            self.assertEqual(pc["before"]["pairs_index_geometry"], 2)
            self.assertEqual(pc["net_new"]["frames"], 5)
            self.assertEqual(pc["net_new"]["pairs"], 3)
            self.assertEqual(pc["net_new"]["sft"], 2)
            self.assertEqual(pc["net_new"]["rl_only"], 1)
            self.assertEqual(pc["net_new"]["pairs_index_geometry"], 3)
            self.assertEqual(pc["after"]["frames"], 10)
            self.assertEqual(pc["after"]["pairs"], 6)
            self.assertEqual(pc["after"]["sft"], 3)
            self.assertEqual(pc["after"]["rl_only"], 3)
            self.assertEqual(pc["after"]["pairs_index_geometry"], 5)

            # Blockers caught -> ready_for_authorized_merge is False
            self.assertFalse(proj["merge_safe_on_dedup"])
            self.assertFalse(report["overall"]["ready_for_authorized_merge"])
            self.assertTrue(report["overall"]["all_staged_integrity_ok"])

            # Check V12c projection
            vproj = report["projections"]["v12c_rl_into_two_rl"]
            self.assertEqual(vproj["projected_counts"]["net_new"]["pairs"], 1)
            self.assertEqual(vproj["projected_counts"]["net_new"]["frames"], 2)
            self.assertTrue(vproj["merge_safe_on_dedup"])

    def test_staged_integrity_catches_mutations(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fx = self._build_single_approved_inputs(tmp)
            staged = tmp / "staged_mut"
            sa.stage_single(fx["rl_json"], fx["sft_json"], staged)
            for fr in sa.load_jsonl(staged / "frames" / "frames.jsonl"):
                _populate_single_geometry(staged, fr)
            sa.index_single_geometry(staged)

            self.assertTrue(sa.check_staged_dataset_integrity(staged)["ok"])

            # Mutation 1: break sft + rl_only == pairs
            sft_p = staged / "pairs" / "sft.jsonl"
            orig_sft = sa.load_jsonl(sft_p)
            _write_jsonl(sft_p, orig_sft[:-1])
            rep = sa.check_staged_dataset_integrity(staged)
            self.assertFalse(rep["ok"])
            self.assertTrue(any("sft" in e and "rl_only" in e for e in rep["errors"]))
            _write_jsonl(sft_p, orig_sft)

            # Mutation 2: delete one geometry depth file referenced by pairs_index_geometry
            geo_rows = sa.load_jsonl(staged / "pairs" / "pairs_index_geometry.jsonl")
            dep_p = Path(geo_rows[0]["source"]["depth"])
            dep_bytes = dep_p.read_bytes()
            dep_p.unlink()
            rep2 = sa.check_staged_dataset_integrity(staged)
            self.assertFalse(rep2["ok"])
            self.assertTrue(any("pairs_index_geometry" in e for e in rep2["errors"]))
            dep_p.write_bytes(dep_bytes)

            # Mutation 3: dangling frame reference & path outside frames/images/
            pairs_p = staged / "pairs" / "pairs.jsonl"
            orig_pairs = sa.load_jsonl(pairs_p)
            broken = [dict(r) for r in orig_pairs]
            broken[0]["source_frame_id"] = "nonexistent_fid"
            broken[0]["source_rgb_path"] = str(tmp / "outside.jpg")
            _write_jsonl(pairs_p, broken)
            rep3 = sa.check_staged_dataset_integrity(staged)
            self.assertFalse(rep3["ok"])
            self.assertTrue(any("missing source_frame_id" in e for e in rep3["errors"]))
            self.assertTrue(any("outside" in e for e in rep3["errors"]))


if __name__ == "__main__":
    unittest.main()
