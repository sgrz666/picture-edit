#!/usr/bin/env python3
"""Offline unit tests for note_review_helper.py and stage_and_audit.py compatibility."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import note_review_helper as NRH  # noqa: E402
import stage_and_audit as SAA  # noqa: E402


def _make_jpeg(
    path: Path,
    size: tuple[int, int] = (320, 420),
    color: tuple[int, int, int] = (120, 80, 60),
    exif_orientation: int | None = None,
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, color)
    save_kwargs: dict[str, object] = {"format": "JPEG", "quality": 92}
    if exif_orientation is not None:
        exif = Image.Exif()
        exif[274] = exif_orientation
        save_kwargs["exif"] = exif.tobytes()
    im.save(path, **save_kwargs)
    return NRH.sha256_file(path)


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n") if rows else ""
    path.write_text(text, encoding="utf-8")
    return path


def _make_single_pair(
    *,
    sid: str,
    pair_id: str,
    note_id: str,
    batch: str,
    path_a: Path,
    sha_a: str,
    path_b: Path,
    sha_b: str,
    in_sft: bool = True,
    in_rl_strict: bool = True,
    bg_sim: float = 0.90,
    face_sim: float = 0.72,
    pose_diff: float = 0.48,
    l1_bg: float = 11.5,
    person_col_sim: float = 0.80,
) -> dict:
    tiers = (["sft"] if in_sft else []) + (["rl"] if in_rl_strict else [])
    return {
        "sid": sid,
        "pair_id": pair_id,
        "mode": "single",
        "primary_tier": "sft" if in_sft else "rl",
        "tiers": tiers,
        "in_sft": in_sft,
        "in_rl_strict": in_rl_strict,
        "in_rl_union": in_sft or in_rl_strict,
        "passes_legacy_sft": in_sft,
        "batch": batch,
        "target_batch": batch,
        "note_id": note_id,
        "target_note_id": note_id,
        "cross_note": False,
        "rel_a": f"{batch}/{note_id}/{path_a.name}",
        "rel_b": f"{batch}/{note_id}/{path_b.name}",
        "src_a": path_a.name,
        "src_b": path_b.name,
        "src_path_a": str(path_a),
        "src_path_b": str(path_b),
        "sha_a": sha_a,
        "sha_b": sha_b,
        "bg_sim": bg_sim,
        "face_sim": face_sim,
        "face_scores": [0.85, 0.84],
        "pose_diff": pose_diff,
        "mask_pose": 0.25,
        "center_dist": 0.04,
        "l1_bg": l1_bg,
        "bg_color_sim": 0.92,
        "person_col_sim": person_col_sim,
        "person_frac": [0.30, 0.31],
        "pfrac_ratio": 1.03,
        "ar_ratio": 1.0,
        "resolution": [[320, 420], [320, 420]],
        "sharpness_lap": [180.0, 195.0],
        "visual_review": "not_run",
        "training_approved": False,
    }


def _make_dual_pair(
    *,
    sid: str,
    pair_id: str,
    note_id: str,
    batch: str,
    path_a: Path,
    sha_a: str,
    path_b: Path,
    sha_b: str,
    in_sft: bool = False,
    in_rl_strict: bool = True,
) -> dict:
    tiers = (["sft"] if in_sft else []) + (["rl"] if in_rl_strict else [])
    return {
        "sid": sid,
        "pair_id": pair_id,
        "mode": "dual",
        "primary_tier": "sft" if in_sft else "rl",
        "tiers": tiers,
        "in_sft": in_sft,
        "in_rl_strict": in_rl_strict,
        "in_rl_union": in_sft or in_rl_strict,
        "batch": batch,
        "target_batch": batch,
        "note_id": note_id,
        "target_note_id": note_id,
        "cross_note": False,
        "rel_a": f"{batch}/{note_id}/{path_a.name}",
        "rel_b": f"{batch}/{note_id}/{path_b.name}",
        "src_a": path_a.name,
        "src_b": path_b.name,
        "src_path_a": str(path_a),
        "src_path_b": str(path_b),
        "sha_a": sha_a,
        "sha_b": sha_b,
        "bg_sim": 0.87,
        "face_sim": 0.68,
        "face_min": 0.63,
        "face_mean": 0.68,
        "pose_diff": 0.42,
        "pose_mean": 0.42,
        "mask_pose": 0.22,
        "center_dist": 0.05,
        "l1_bg": 13.0,
        "bg_color_sim": 0.89,
        "person_col_sim": 0.78,
        "person_frac": [0.40, 0.41],
        "pfrac_ratio": 1.02,
        "ar_ratio": 1.0,
        "resolution": [[320, 420], [320, 420]],
        "sharpness_lap": [170.0, 175.0],
        "visual_review": "not_run",
        "training_approved": False,
    }


class TestNoteReviewHelper(unittest.TestCase):
    def _build_rich_queue(self, root: Path) -> tuple[Path, dict[str, dict]]:
        """Build a realistic queue exercising all single-note & dual rules."""
        imgs = root / "imgs"
        items: list[dict] = []

        # Note 1 (good note, 3 frames -> 3 pairs: clean, burst_dup auto-guard, low_face+low_pcol auto-guard)
        n1 = "67a100000000000000000001"
        n1_frames = [
            (imgs / n1 / f"{n1}_00.jpg", _make_jpeg(imgs / n1 / f"{n1}_00.jpg", (420, 320), (40, 90, 160), exif_orientation=6)),
            (imgs / n1 / f"{n1}_01.jpg", _make_jpeg(imgs / n1 / f"{n1}_01.jpg", (320, 420), (60, 110, 180))),
            (imgs / n1 / f"{n1}_02.jpg", _make_jpeg(imgs / n1 / f"{n1}_02.jpg", (320, 420), (80, 130, 200))),
        ]
        # Pair (0, 1): SFT-only clean pair (must land in BOTH approved_single_sft and approved_single_rl!)
        items.append(
            _make_single_pair(
                sid="xhs_single_sft_0001_n1_01",
                pair_id="single_n1_01",
                note_id=n1,
                batch="batch_a",
                path_a=n1_frames[0][0],
                sha_a=n1_frames[0][1],
                path_b=n1_frames[1][0],
                sha_b=n1_frames[1][1],
                in_sft=True,
                in_rl_strict=False,
                pose_diff=0.52,
                l1_bg=12.0,
                face_sim=0.75,
                person_col_sim=0.82,
            )
        )
        # Pair (0, 2): triggers burst_dup auto-guard (pose < 0.26 and l1_bg < 10.0)
        items.append(
            _make_single_pair(
                sid="xhs_single_rl_0001_n1_02",
                pair_id="single_n1_02",
                note_id=n1,
                batch="batch_a",
                path_a=n1_frames[0][0],
                sha_a=n1_frames[0][1],
                path_b=n1_frames[2][0],
                sha_b=n1_frames[2][1],
                in_sft=False,
                in_rl_strict=True,
                pose_diff=0.22,
                l1_bg=7.5,
                face_sim=0.71,
                person_col_sim=0.79,
            )
        )
        # Pair (1, 2): triggers low_face (<0.50) AND low_person_col (<0.56)
        items.append(
            _make_single_pair(
                sid="xhs_single_rl_0002_n1_12",
                pair_id="single_n1_12",
                note_id=n1,
                batch="batch_a",
                path_a=n1_frames[1][0],
                sha_a=n1_frames[1][1],
                path_b=n1_frames[2][0],
                sha_b=n1_frames[2][1],
                in_sft=False,
                in_rl_strict=True,
                pose_diff=0.49,
                l1_bg=14.0,
                face_sim=0.46,
                person_col_sim=0.51,
            )
        )

        # Note 2 (whole-note bad, 2 frames -> 1 pair)
        n2 = "67a200000000000000000002"
        n2_f0 = imgs / n2 / f"{n2}_00.jpg"
        n2_f1 = imgs / n2 / f"{n2}_01.jpg"
        n2_s0 = _make_jpeg(n2_f0, (320, 420), (180, 40, 40))
        n2_s1 = _make_jpeg(n2_f1, (320, 420), (200, 60, 60))
        items.append(
            _make_single_pair(
                sid="xhs_single_sft_0002_n2_01",
                pair_id="single_n2_01",
                note_id=n2,
                batch="batch_a",
                path_a=n2_f0,
                sha_a=n2_s0,
                path_b=n2_f1,
                sha_b=n2_s1,
                in_sft=True,
                in_rl_strict=True,
            )
        )

        # Note 3 (mixed note, 7 frames -> wraps cleanly to 2 rows on Note Sheet!)
        # Exercises bad_frames=[2,5], review_frames=[3], outfit_groups=[[0,1,2],[4,6]], review_pairs=[[0,1]]
        n3 = "67a300000000000000000003"
        n3_frames = []
        for idx in range(7):
            p = imgs / n3 / f"{n3}_{idx:02d}.jpg"
            s = _make_jpeg(p, (320, 420), (30 + idx * 25, 140, 90))
            n3_frames.append((p, s))
        n3_pair_specs = [
            ("xhs_single_sft_0003_n3_02", "single_n3_02", 0, 2, True, True),   # bad_frame (2)
            ("xhs_single_rl_0003_n3_45", "single_n3_45", 4, 5, False, True),   # bad_frame (5)
            ("xhs_single_rl_0004_n3_04", "single_n3_04", 0, 4, False, True),   # cross outfit_group (G0 vs G1)
            ("xhs_single_rl_0005_n3_03", "single_n3_03", 0, 3, False, True),   # review_frame (3)
            ("xhs_single_sft_0004_n3_01", "single_n3_01", 0, 1, True, True),   # review_pair [0,1] (same G0)
            ("xhs_single_sft_0005_n3_46", "single_n3_46", 4, 6, True, True),   # clean same G1 -> good
        ]
        for sid, pid, a, b, is_sft, is_rl in n3_pair_specs:
            items.append(
                _make_single_pair(
                    sid=sid,
                    pair_id=pid,
                    note_id=n3,
                    batch="batch_b",
                    path_a=n3_frames[a][0],
                    sha_a=n3_frames[a][1],
                    path_b=n3_frames[b][0],
                    sha_b=n3_frames[b][1],
                    in_sft=is_sft,
                    in_rl_strict=is_rl,
                )
            )

        # Note 4 (mixed note with empty annotations -> fail-safe all pairs to review)
        n4 = "67a400000000000000000004"
        n4_f0 = imgs / n4 / f"{n4}_00.jpg"
        n4_f1 = imgs / n4 / f"{n4}_01.jpg"
        n4_s0 = _make_jpeg(n4_f0, (320, 420), (90, 90, 190))
        n4_s1 = _make_jpeg(n4_f1, (320, 420), (110, 110, 210))
        items.append(
            _make_single_pair(
                sid="xhs_single_rl_0006_n4_01",
                pair_id="single_n4_01",
                note_id=n4,
                batch="batch_b",
                path_a=n4_f0,
                sha_a=n4_s0,
                path_b=n4_f1,
                sha_b=n4_s1,
                in_sft=False,
                in_rl_strict=True,
            )
        )

        # Note 5 (outfit_groups specified, frame 2 unlisted -> fail-safe (0,2) to review, (0,1) good)
        n5 = "67a500000000000000000005"
        n5_frames = [
            (imgs / n5 / f"{n5}_00.jpg", _make_jpeg(imgs / n5 / f"{n5}_00.jpg", (320, 420), (50, 160, 120))),
            (imgs / n5 / f"{n5}_01.jpg", _make_jpeg(imgs / n5 / f"{n5}_01.jpg", (320, 420), (70, 180, 140))),
            (imgs / n5 / f"{n5}_02.jpg", _make_jpeg(imgs / n5 / f"{n5}_02.jpg", (320, 420), (90, 200, 160))),
        ]
        items.append(
            _make_single_pair(
                sid="xhs_single_rl_0007_n5_01",
                pair_id="single_n5_01",
                note_id=n5,
                batch="batch_b",
                path_a=n5_frames[0][0],
                sha_a=n5_frames[0][1],
                path_b=n5_frames[1][0],
                sha_b=n5_frames[1][1],
                in_sft=False,
                in_rl_strict=True,
            )
        )
        items.append(
            _make_single_pair(
                sid="xhs_single_rl_0008_n5_02",
                pair_id="single_n5_02",
                note_id=n5,
                batch="batch_b",
                path_a=n5_frames[0][0],
                sha_a=n5_frames[0][1],
                path_b=n5_frames[2][0],
                sha_b=n5_frames[2][1],
                in_sft=False,
                in_rl_strict=True,
            )
        )

        # Dual pairs (3 pairs: good, bad, review)
        for d_idx, (is_sft, is_rl) in enumerate([(True, True), (False, True), (True, False)], 1):
            dn = f"67d00000000000000000000{d_idx}"
            pa = imgs / dn / f"{dn}_00.jpg"
            pb = imgs / dn / f"{dn}_01.jpg"
            sa = _make_jpeg(pa, (360, 480), (140, 70 + d_idx * 30, 110))
            sb = _make_jpeg(pb, (360, 480), (160, 90 + d_idx * 30, 130))
            items.append(
                _make_dual_pair(
                    sid=f"xhs_dual_{d_idx:04d}_{dn[:8]}",
                    pair_id=f"dual_p{d_idx:04d}",
                    note_id=dn,
                    batch="batch_dual",
                    path_a=pa,
                    sha_a=sa,
                    path_b=pb,
                    sha_b=sb,
                    in_sft=is_sft,
                    in_rl_strict=is_rl,
                )
            )

        q_path = root / "review_queue.json"
        NRH.atomic_write_json(
            q_path,
            {
                "schema": "xhs_review_queue_v1",
                "pose_backend": "sdpose",
                "total_pairs": len(items),
                "single_pairs": sum(1 for x in items if x["mode"] == "single"),
                "dual_pairs": sum(1 for x in items if x["mode"] == "dual"),
                "items": items,
            },
        )
        return q_path, {it["sid"]: it for it in items}

    def test_full_end_to_end_and_stage_and_audit_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            q_path, by_sid = self._build_rich_queue(root)

            # 1) build-r1
            r1_dir = root / "r1"
            r1_sum = NRH.build_r1(q_path, r1_dir, workers=4)
            self.assertEqual(r1_sum["total_queue_pairs"], 16)
            self.assertEqual(r1_sum["total_single_pairs"], 13)
            self.assertEqual(r1_sum["total_single_notes"], 5)
            self.assertEqual(r1_sum["total_single_frames"], 3 + 2 + 7 + 2 + 3)
            self.assertEqual(r1_sum["total_dual_pairs"], 3)
            self.assertEqual(r1_sum["total_dual_sheets"], 1)
            self.assertGreaterEqual(r1_sum["total_single_note_sheets"], 2)

            # Verify Note Sheet image dimensions (~1520 x <=1950) & SHAs
            single_idx = NRH.load_json(r1_dir / "single_notes_index.json")
            self.assertEqual(single_idx["queue_sha"], r1_sum["queue_sha"])
            self.assertEqual(len(single_idx["notes"]), 5)
            for page in single_idx["pages"]:
                pfile = r1_dir / page["page_file"]
                self.assertTrue(pfile.is_file())
                self.assertEqual(NRH.sha256_file(pfile), page["page_sha"])
                with Image.open(pfile) as im:
                    self.assertEqual(im.width, 1520)
                    self.assertLessEqual(im.height, 1950)

            # Verify deterministic frame ordering within notes (filename sorted)
            for note in single_idx["notes"]:
                fnames = [fr["filename"] for fr in note["frames"]]
                self.assertEqual(fnames, sorted(fnames))
                self.assertEqual([fr["fidx"] for fr in note["frames"]], list(range(len(fnames))))

            # Verify Dual A|B sheet exists and SHA matches
            dual_idx = NRH.load_json(r1_dir / "dual_index.json")
            self.assertEqual(dual_idx["total_items"], 3)
            self.assertEqual(len(dual_idx["pages"]), 1)
            dp_file = r1_dir / dual_idx["pages"][0]["page_file"]
            self.assertTrue(dp_file.is_file())
            self.assertEqual(NRH.sha256_file(dp_file), dual_idx["pages"][0]["page_sha"])

            # Refuse overwrite of non-empty r1_dir
            with self.assertRaises(FileExistsError):
                NRH.build_r1(q_path, r1_dir, workers=4)

            # 2) expand-r1 (default auto_guard=True, r2_scope="non_good")
            single_note_v = _write_jsonl(
                root / "single_note_verdicts.jsonl",
                [
                    {"note_id": "67a100000000000000000001", "note_verdict": "good", "reason": "同人同装姿态清晰"},
                    {"note_id": "67a200000000000000000002", "note_verdict": "bad", "reason": "整篇AIGC拼图"},
                    {
                        "note_id": "67a300000000000000000003",
                        "note_verdict": "mixed",
                        "reason": "两套穿搭且帧2/5模糊",
                        "bad_frames": [2, 5],
                        "review_frames": [3],
                        "outfit_groups": [[0, 1, 2], [4, 6]],
                        "review_pairs": [[0, 1]],
                    },
                    {"note_id": "67a400000000000000000004", "note_verdict": "mixed", "reason": "不确定需逐对看"},
                    {
                        "note_id": "67a500000000000000000005",
                        "note_verdict": "mixed",
                        "reason": "漏标帧2分组",
                        "outfit_groups": [[0, 1]],
                    },
                ],
            )
            dual_r1_v = _write_jsonl(
                root / "dual_r1_verdicts.jsonl",
                [
                    {"sid": "xhs_dual_0001_67d00000", "verdict": "good", "reason": "双人清晰"},
                    {"sid": "xhs_dual_0002_67d00000", "verdict": "bad", "reason": "背景穿帮"},
                    {"sid": "xhs_dual_0003_67d00000", "verdict": "review", "reason": "手部待高清看"},
                ],
            )

            out_r1_pairs = root / "r1_pair_verdicts.jsonl"
            out_r2_dir = root / "r2_sheets"
            r2_idx = NRH.expand_r1(
                r1_dir=r1_dir,
                single_note_verdicts_path=single_note_v,
                dual_r1_verdicts_path=dual_r1_v,
                out_r1_pair_verdicts_path=out_r1_pairs,
                out_r2_dir=out_r2_dir,
                workers=4,
            )

            # Verify expanded per-pair verdicts cover all 16 queue items with exact expected derivation
            r1_rows = [json.loads(line) for line in out_r1_pairs.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(r1_rows), 16)
            r1_map = {r["sid"]: r for r in r1_rows}

            self.assertEqual(r1_map["xhs_single_sft_0001_n1_01"]["verdict"], "good")
            self.assertEqual(r1_map["xhs_single_sft_0001_n1_01"]["r1_source"], "single_note_good")
            self.assertEqual(r1_map["xhs_single_rl_0001_n1_02"]["verdict"], "review")
            self.assertEqual(r1_map["xhs_single_rl_0001_n1_02"]["r1_source"], "single_auto_guard")
            self.assertEqual(r1_map["xhs_single_rl_0001_n1_02"]["auto_guard_triggers"], ["burst_dup"])
            self.assertEqual(r1_map["xhs_single_rl_0002_n1_12"]["verdict"], "review")
            self.assertEqual(r1_map["xhs_single_rl_0002_n1_12"]["auto_guard_triggers"], ["low_face", "low_person_col"])

            self.assertEqual(r1_map["xhs_single_sft_0002_n2_01"]["verdict"], "bad")
            self.assertEqual(r1_map["xhs_single_sft_0002_n2_01"]["r1_source"], "single_note_bad")

            self.assertEqual(r1_map["xhs_single_sft_0003_n3_02"]["verdict"], "bad")
            self.assertEqual(r1_map["xhs_single_sft_0003_n3_02"]["r1_source"], "single_bad_frame")
            self.assertEqual(r1_map["xhs_single_rl_0003_n3_45"]["verdict"], "bad")
            self.assertEqual(r1_map["xhs_single_rl_0003_n3_45"]["r1_source"], "single_bad_frame")
            self.assertEqual(r1_map["xhs_single_rl_0004_n3_04"]["verdict"], "bad")
            self.assertEqual(r1_map["xhs_single_rl_0004_n3_04"]["r1_source"], "single_outfit_group")
            self.assertEqual(r1_map["xhs_single_rl_0005_n3_03"]["verdict"], "review")
            self.assertEqual(r1_map["xhs_single_rl_0005_n3_03"]["r1_source"], "single_review_frame")
            self.assertEqual(r1_map["xhs_single_sft_0004_n3_01"]["verdict"], "review")
            self.assertEqual(r1_map["xhs_single_sft_0004_n3_01"]["r1_source"], "single_review_pair")
            self.assertEqual(r1_map["xhs_single_sft_0005_n3_46"]["verdict"], "good")

            self.assertEqual(r1_map["xhs_single_rl_0006_n4_01"]["verdict"], "review")
            self.assertEqual(r1_map["xhs_single_rl_0006_n4_01"]["r1_source"], "single_mixed_fallback")
            self.assertEqual(r1_map["xhs_single_rl_0007_n5_01"]["verdict"], "good")
            self.assertEqual(r1_map["xhs_single_rl_0008_n5_02"]["verdict"], "review")
            self.assertEqual(r1_map["xhs_single_rl_0008_n5_02"]["r1_source"], "single_outfit_unlisted")

            self.assertEqual(r1_map["xhs_dual_0001_67d00000"]["verdict"], "good")
            self.assertEqual(r1_map["xhs_dual_0002_67d00000"]["verdict"], "bad")
            self.assertEqual(r1_map["xhs_dual_0003_67d00000"]["verdict"], "review")

            # 4 good pairs, 12 non-good pairs -> 3 Round 2 pages (2x2 = 4 pairs/page, >=640px/side)
            self.assertEqual(r2_idx["auto_guard_triggered_count"], 2)
            self.assertEqual(
                r2_idx["auto_guard_trigger_breakdown"],
                {"burst_dup": 1, "low_face": 1, "low_person_col": 1},
            )
            self.assertEqual(r2_idx["total_items"], 12)
            self.assertEqual(len(r2_idx["selected_sids"]), 12)
            self.assertEqual(len(r2_idx["pages"]), 3)
            self.assertEqual(r2_idx["img_box"], [640, 800])
            for page in r2_idx["pages"]:
                pf = out_r2_dir / page["page_file"]
                self.assertTrue(pf.is_file())
                self.assertEqual(NRH.sha256_file(pf), page["page_sha"])
                with Image.open(pf) as im2:
                    self.assertGreaterEqual(im2.width, 2500)

            # 3) finalize: rescue 2 pairs in R2 (1 single review, 1 dual review), confirm others bad
            rescued = {"xhs_single_sft_0004_n3_01", "xhs_dual_0003_67d00000"}
            r2_v_rows = [
                {
                    "sid": sid,
                    "verdict": "good" if sid in rescued else "bad",
                    "reason": "高清复核通过" if sid in rescued else "高清确认淘汰",
                }
                for sid in r2_idx["selected_sids"]
            ]
            r2_v_path = _write_jsonl(root / "r2_verdicts.jsonl", r2_v_rows)

            final_dir = root / "final"
            summary = NRH.finalize_verdicts(
                queue_path=q_path,
                r1_pair_verdicts_path=out_r1_pairs,
                r2_verdicts_path=r2_v_path,
                r2_index_path=out_r2_dir / "index.json",
                out_dir=final_dir,
            )

            # 4 R1 good + 2 R2 rescued = 6 final good, 10 final bad
            self.assertEqual(summary["final_counts"], {"bad": 10, "good": 6})
            self.assertEqual(summary["r2_selected_count"], 12)
            for fname, digest in summary["output_shas"].items():
                self.assertEqual(NRH.sha256_file(final_dir / fname), digest)

            s_sft = NRH.load_json(final_dir / "approved_single_sft.json")
            s_rl = NRH.load_json(final_dir / "approved_single_rl.json")
            d_sft = NRH.load_json(final_dir / "approved_dual_sft.json")
            d_rl = NRH.load_json(final_dir / "approved_dual_rl.json")

            # Approved single SFT: n1_01 (SFT-only!), n3_01 (rescued R2), n3_46 (R1 good)
            self.assertEqual(
                {p["sid"] for p in s_sft["pairs"]},
                {"xhs_single_sft_0001_n1_01", "xhs_single_sft_0004_n3_01", "xhs_single_sft_0005_n3_46"},
            )
            # Approved single RL (union): SFT ones + n5_01 (RL-only R1 good)
            self.assertEqual(
                {p["sid"] for p in s_rl["pairs"]},
                {
                    "xhs_single_sft_0001_n1_01",
                    "xhs_single_sft_0004_n3_01",
                    "xhs_single_sft_0005_n3_46",
                    "xhs_single_rl_0007_n5_01",
                },
            )
            # Approved dual SFT & RL (union): dual_0001 (SFT+RL) + dual_0003 (SFT-only rescued R2)
            self.assertEqual(
                {p["sid"] for p in d_sft["pairs"]},
                {"xhs_dual_0001_67d00000", "xhs_dual_0003_67d00000"},
            )
            self.assertEqual(
                {p["sid"] for p in d_rl["pairs"]},
                {"xhs_dual_0001_67d00000", "xhs_dual_0003_67d00000"},
            )
            self.assertTrue(all(p["training_approved"] is True for p in s_rl["pairs"]))
            # Verify visual_review provenance distinguishes R1 vs R2 approval
            s_sft_by_sid = {p["sid"]: p for p in s_sft["pairs"]}
            self.assertEqual(s_sft_by_sid["xhs_single_sft_0001_n1_01"]["visual_review"], "approved_r1")
            self.assertEqual(s_sft_by_sid["xhs_single_sft_0004_n3_01"]["visual_review"], "approved_r2")

            # 4) Prove direct seamless compatibility with stage_and_audit.py!
            staged_root = root / "staged_single"
            stage_res = SAA.stage_single(
                final_dir / "approved_single_rl.json",
                final_dir / "approved_single_sft.json",
                staged_root,
                link_mode="copy",
            )
            self.assertEqual(stage_res["total_pairs"], 4)
            self.assertEqual(stage_res["sft_pairs"], 3)
            self.assertEqual(stage_res["rl_only_pairs"], 1)
            integrity = SAA.check_staged_dataset_integrity(staged_root, check_disk_rgb=True)
            self.assertTrue(integrity["ok"], msg=f"stage_and_audit integrity failed: {integrity}")
            self.assertEqual(integrity["pairs"], 4)
            self.assertEqual(len(by_sid), 16)

    def test_r2_scopes_and_auto_guard_toggle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            q_path, _ = self._build_rich_queue(root)
            r1_dir = root / "r1"
            NRH.build_r1(q_path, r1_dir, workers=4)

            single_note_v = _write_jsonl(
                root / "single_note_verdicts.jsonl",
                [
                    {"note_id": "67a100000000000000000001", "note_verdict": "good", "reason": "ok"},
                    {"note_id": "67a200000000000000000002", "note_verdict": "bad", "reason": "拼图"},
                    {
                        "note_id": "67a300000000000000000003",
                        "note_verdict": "mixed",
                        "reason": "mixed",
                        "bad_frames": [2, 5],
                        "review_frames": [3],
                        "outfit_groups": [[0, 1, 2], [4, 6]],
                        "review_pairs": [[0, 1]],
                    },
                    {"note_id": "67a400000000000000000004", "note_verdict": "good", "reason": "ok"},
                    {"note_id": "67a500000000000000000005", "note_verdict": "good", "reason": "ok"},
                ],
            )
            dual_r1_v = _write_jsonl(
                root / "dual_r1_verdicts.jsonl",
                [
                    {"sid": "xhs_dual_0001_67d00000", "verdict": "good", "reason": "ok"},
                    {"sid": "xhs_dual_0002_67d00000", "verdict": "bad", "reason": "bad dual"},
                    {"sid": "xhs_dual_0003_67d00000", "verdict": "review", "reason": "check"},
                ],
            )

            # A) r2_scope="review_only" with auto_guard=False:
            #    only n3_03 (review_frame), n3_01 (review_pair), dual_0003 (dual review) -> 3 pairs!
            r2_ro = NRH.expand_r1(
                r1_dir=r1_dir,
                single_note_verdicts_path=single_note_v,
                dual_r1_verdicts_path=dual_r1_v,
                out_r1_pair_verdicts_path=root / "r1_ro.jsonl",
                out_r2_dir=root / "r2_ro",
                workers=4,
                auto_guard=False,
                r2_scope="review_only",
            )
            self.assertEqual(r2_ro["auto_guard_triggered_count"], 0)
            self.assertEqual(
                set(r2_ro["selected_sids"]),
                {"xhs_single_rl_0005_n3_03", "xhs_single_sft_0004_n3_01", "xhs_dual_0003_67d00000"},
            )
            # Finalizing review_only works cleanly: R1 bad stays bad, all 3 R2 reviews become binary
            r2_ro_v = _write_jsonl(
                root / "r2_ro_verdicts.jsonl",
                [{"sid": s, "verdict": "good", "reason": "ok"} for s in r2_ro["selected_sids"]],
            )
            sum_ro = NRH.finalize_verdicts(
                queue_path=q_path,
                r1_pair_verdicts_path=root / "r1_ro.jsonl",
                r2_verdicts_path=r2_ro_v,
                r2_index_path=root / "r2_ro" / "index.json",
                out_dir=root / "final_ro",
            )
            # 5 R1 bad (n2_01, n3_02, n3_45, n3_04, dual_0002) remain bad; 11 good!
            self.assertEqual(sum_ro["final_counts"], {"bad": 5, "good": 11})

            # B) r2_scope="review_and_frame_bad" with auto_guard=False:
            #    skips ONLY whole-note bad (n2_01); includes 3 review + 3 frame/outfit bad + 1 dual bad = 7 pairs
            r2_fb = NRH.expand_r1(
                r1_dir=r1_dir,
                single_note_verdicts_path=single_note_v,
                dual_r1_verdicts_path=dual_r1_v,
                out_r1_pair_verdicts_path=root / "r1_fb.jsonl",
                out_r2_dir=root / "r2_fb",
                workers=4,
                auto_guard=False,
                r2_scope="review_and_frame_bad",
            )
            self.assertNotIn("xhs_single_sft_0002_n2_01", r2_fb["selected_sids"])
            self.assertEqual(len(r2_fb["selected_sids"]), 7)

    def test_queue_formats_and_multipage_dual_sheets(self) -> None:
        """Verify load_queue handles dict['pairs'] and plain list, and dual 4x5 paginates 22 pairs -> 2 sheets."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            imgs = root / "imgs"
            dual_items = []
            for idx in range(1, 23):
                dn = f"67d10000000000000000{idx:04d}"
                pa = imgs / f"{dn}_a.jpg"
                pb = imgs / f"{dn}_b.jpg"
                sa = _make_jpeg(pa, (280, 360), (idx * 10 % 255, 80, 140))
                sb = _make_jpeg(pb, (280, 360), (140, 80, idx * 10 % 255))
                dual_items.append(
                    _make_dual_pair(
                        sid=f"xhs_dual_{idx:04d}",
                        pair_id=f"dual_p{idx:04d}",
                        note_id=dn,
                        batch="b_dual",
                        path_a=pa,
                        sha_a=sa,
                        path_b=pb,
                        sha_b=sb,
                    )
                )

            # Format 1: dict with "pairs"
            q_pairs = root / "queue_pairs.json"
            NRH.atomic_write_json(q_pairs, {"schema": "custom", "pairs": dual_items})
            res1 = NRH.build_r1(q_pairs, root / "r1_pairs", workers=4)
            self.assertEqual(res1["total_single_notes"], 0)
            self.assertEqual(res1["total_dual_pairs"], 22)
            self.assertEqual(res1["total_dual_sheets"], 2)

            # Format 2: plain JSON list
            q_list = root / "queue_list.json"
            NRH.atomic_write_json(q_list, dual_items[:2])
            res2 = NRH.build_r1(q_list, root / "r1_list", workers=2)
            self.assertEqual(res2["total_dual_pairs"], 2)
            self.assertEqual(res2["total_dual_sheets"], 1)

            # 0-single expand-r1 with empty single_note_verdicts.jsonl works cleanly
            empty_single_v = _write_jsonl(root / "empty_single.jsonl", [])
            dual_v = _write_jsonl(
                root / "dual2.jsonl",
                [
                    {"sid": "xhs_dual_0001", "verdict": "good", "reason": "ok"},
                    {"sid": "xhs_dual_0002", "verdict": "good", "reason": "ok"},
                ],
            )
            r2_zero = NRH.expand_r1(
                r1_dir=root / "r1_list",
                single_note_verdicts_path=empty_single_v,
                dual_r1_verdicts_path=dual_v,
                out_r1_pair_verdicts_path=root / "r1_list_pairs.jsonl",
                out_r2_dir=root / "r2_zero",
                workers=2,
            )
            self.assertEqual(r2_zero["total_items"], 0)
            self.assertEqual(r2_zero["pages"], [])
            self.assertEqual(r2_zero["selected_sids"], [])

    def test_strict_validation_and_error_cases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            q_path, by_sid = self._build_rich_queue(root)
            r1_dir = root / "r1"
            NRH.build_r1(q_path, r1_dir, workers=4)

            all_notes = [
                "67a100000000000000000001",
                "67a200000000000000000002",
                "67a300000000000000000003",
                "67a400000000000000000004",
                "67a500000000000000000005",
            ]
            good_dual = _write_jsonl(
                root / "dual_ok.jsonl",
                [
                    {"sid": "xhs_dual_0001_67d00000", "verdict": "good", "reason": "ok"},
                    {"sid": "xhs_dual_0002_67d00000", "verdict": "bad", "reason": "bad"},
                    {"sid": "xhs_dual_0003_67d00000", "verdict": "review", "reason": "rev"},
                ],
            )

            # 1) Missing note_id in single-note verdicts
            sn_missing = _write_jsonl(
                root / "sn_missing.jsonl",
                [{"note_id": nid, "note_verdict": "good"} for nid in all_notes[:-1]],
            )
            with self.assertRaises(ValueError):
                NRH.expand_r1(
                    r1_dir=r1_dir,
                    single_note_verdicts_path=sn_missing,
                    dual_r1_verdicts_path=good_dual,
                    out_r1_pair_verdicts_path=root / "err_p1.jsonl",
                    out_r2_dir=root / "err_r2_1",
                )

            # 2) Duplicate note_id
            sn_dup = _write_jsonl(
                root / "sn_dup.jsonl",
                [{"note_id": nid, "note_verdict": "good"} for nid in all_notes + [all_notes[0]]],
            )
            with self.assertRaises(ValueError):
                NRH.expand_r1(
                    r1_dir=r1_dir,
                    single_note_verdicts_path=sn_dup,
                    dual_r1_verdicts_path=good_dual,
                    out_r1_pair_verdicts_path=root / "err_p2.jsonl",
                    out_r2_dir=root / "err_r2_2",
                )

            # 3) Unknown note_id
            sn_unk = _write_jsonl(
                root / "sn_unk.jsonl",
                [{"note_id": nid, "note_verdict": "good"} for nid in all_notes]
                + [{"note_id": "unknown_note_999", "note_verdict": "good"}],
            )
            with self.assertRaises(ValueError):
                NRH.expand_r1(
                    r1_dir=r1_dir,
                    single_note_verdicts_path=sn_unk,
                    dual_r1_verdicts_path=good_dual,
                    out_r1_pair_verdicts_path=root / "err_p3.jsonl",
                    out_r2_dir=root / "err_r2_3",
                )

            # 4) Overlapping frame in outfit_groups
            sn_overlap = _write_jsonl(
                root / "sn_overlap.jsonl",
                [
                    {
                        "note_id": all_notes[0],
                        "note_verdict": "mixed",
                        "outfit_groups": [[0, 1], [1, 2]],
                    }
                ]
                + [{"note_id": nid, "note_verdict": "good"} for nid in all_notes[1:]],
            )
            with self.assertRaises(ValueError):
                NRH.expand_r1(
                    r1_dir=r1_dir,
                    single_note_verdicts_path=sn_overlap,
                    dual_r1_verdicts_path=good_dual,
                    out_r1_pair_verdicts_path=root / "err_p4.jsonl",
                    out_r2_dir=root / "err_r2_4",
                )

            # 5) Out-of-range frame index in bad_frames
            sn_oob = _write_jsonl(
                root / "sn_oob.jsonl",
                [{"note_id": all_notes[0], "note_verdict": "mixed", "bad_frames": [99]}]
                + [{"note_id": nid, "note_verdict": "good"} for nid in all_notes[1:]],
            )
            with self.assertRaises(ValueError):
                NRH.expand_r1(
                    r1_dir=r1_dir,
                    single_note_verdicts_path=sn_oob,
                    dual_r1_verdicts_path=good_dual,
                    out_r1_pair_verdicts_path=root / "err_p5.jsonl",
                    out_r2_dir=root / "err_r2_5",
                )

            # 6) Missing dual sid in dual_r1_verdicts
            sn_ok = _write_jsonl(
                root / "sn_ok.jsonl",
                [{"note_id": nid, "note_verdict": "good"} for nid in all_notes],
            )
            dual_missing = _write_jsonl(
                root / "dual_missing.jsonl",
                [{"sid": "xhs_dual_0001_67d00000", "verdict": "good"}],
            )
            with self.assertRaises(ValueError):
                NRH.expand_r1(
                    r1_dir=r1_dir,
                    single_note_verdicts_path=sn_ok,
                    dual_r1_verdicts_path=dual_missing,
                    out_r1_pair_verdicts_path=root / "err_p6.jsonl",
                    out_r2_dir=root / "err_r2_6",
                )

            # Build valid expand-r1 to test finalize strict error cases
            r1_pairs = root / "r1_ok_pairs.jsonl"
            r2_dir = root / "r2_ok"
            r2_idx = NRH.expand_r1(
                r1_dir=r1_dir,
                single_note_verdicts_path=sn_ok,
                dual_r1_verdicts_path=good_dual,
                out_r1_pair_verdicts_path=r1_pairs,
                out_r2_dir=r2_dir,
                workers=4,
            )
            selected = list(r2_idx["selected_sids"])
            self.assertGreaterEqual(len(selected), 3)

            # 7) Finalize: missing R2 sid from selected_sids
            r2_partial = _write_jsonl(
                root / "r2_partial.jsonl",
                [{"sid": s, "verdict": "good"} for s in selected[:-1]],
            )
            with self.assertRaises(ValueError):
                NRH.finalize_verdicts(
                    queue_path=q_path,
                    r1_pair_verdicts_path=r1_pairs,
                    r2_verdicts_path=r2_partial,
                    r2_index_path=r2_dir / "index.json",
                    out_dir=root / "fin_err1",
                )

            # 8) Finalize: leftover "review" verdict in R2 -> hard error (0 review allowed)
            r2_leftover_rev = _write_jsonl(
                root / "r2_rev.jsonl",
                [{"sid": selected[0], "verdict": "review"}]
                + [{"sid": s, "verdict": "good"} for s in selected[1:]],
            )
            with self.assertRaises(ValueError):
                NRH.finalize_verdicts(
                    queue_path=q_path,
                    r1_pair_verdicts_path=r1_pairs,
                    r2_verdicts_path=r2_leftover_rev,
                    r2_index_path=r2_dir / "index.json",
                    out_dir=root / "fin_err2",
                )

            # 9) Finalize: tampered r2_index dropping a review sid -> caught as unresolved review
            bad_idx = NRH.load_json(r2_dir / "index.json")
            bad_idx["selected_sids"] = [s for s in selected if s != "xhs_dual_0003_67d00000"]
            bad_idx_path = root / "bad_r2_index.json"
            NRH.atomic_write_json(bad_idx_path, bad_idx)
            r2_matching_bad_idx = _write_jsonl(
                root / "r2_matching_bad.jsonl",
                [{"sid": s, "verdict": "bad"} for s in bad_idx["selected_sids"]],
            )
            with self.assertRaises(ValueError):
                NRH.finalize_verdicts(
                    queue_path=q_path,
                    r1_pair_verdicts_path=r1_pairs,
                    r2_verdicts_path=r2_matching_bad_idx,
                    r2_index_path=bad_idx_path,
                    out_dir=root / "fin_err3",
                )

            # 10) Finalize: duplicate or unknown sid in R2 verdicts
            r2_dup = _write_jsonl(
                root / "r2_dup.jsonl",
                [{"sid": s, "verdict": "good"} for s in selected] + [{"sid": selected[0], "verdict": "good"}],
            )
            with self.assertRaises(ValueError):
                NRH.finalize_verdicts(
                    queue_path=q_path,
                    r1_pair_verdicts_path=r1_pairs,
                    r2_verdicts_path=r2_dup,
                    r2_index_path=r2_dir / "index.json",
                    out_dir=root / "fin_err4",
                )

            r2_unk = _write_jsonl(
                root / "r2_unk.jsonl",
                [{"sid": s, "verdict": "good"} for s in selected] + [{"sid": "unknown_sid_xxx", "verdict": "bad"}],
            )
            with self.assertRaises(ValueError):
                NRH.finalize_verdicts(
                    queue_path=q_path,
                    r1_pair_verdicts_path=r1_pairs,
                    r2_verdicts_path=r2_unk,
                    r2_index_path=r2_dir / "index.json",
                    out_dir=root / "fin_err5",
                )

            # 11) Finalize: r1_verdicts_sha mismatch caught when R1 verdicts file is altered after expand-r1
            r1_altered = root / "r1_altered.jsonl"
            r1_altered.write_text(r1_pairs.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            r2_all_good = _write_jsonl(
                root / "r2_all_good.jsonl",
                [{"sid": s, "verdict": "good"} for s in selected],
            )
            with self.assertRaises(ValueError):
                NRH.finalize_verdicts(
                    queue_path=q_path,
                    r1_pair_verdicts_path=r1_altered,
                    r2_verdicts_path=r2_all_good,
                    r2_index_path=r2_dir / "index.json",
                    out_dir=root / "fin_err6",
                )

            # 12) Finalize: missing R1 sid (when r2_index doesn't pin r1_verdicts_sha)
            r1_missing = _write_jsonl(
                root / "r1_missing.jsonl",
                [json.loads(ln) for ln in r1_pairs.read_text(encoding="utf-8").splitlines() if ln.strip()][:-1],
            )
            idx_no_r1_sha = NRH.load_json(r2_dir / "index.json")
            idx_no_r1_sha.pop("r1_verdicts_sha", None)
            idx_no_r1_sha_path = root / "idx_no_r1_sha.json"
            NRH.atomic_write_json(idx_no_r1_sha_path, idx_no_r1_sha)
            with self.assertRaises(ValueError):
                NRH.finalize_verdicts(
                    queue_path=q_path,
                    r1_pair_verdicts_path=r1_missing,
                    r2_verdicts_path=r2_all_good,
                    r2_index_path=idx_no_r1_sha_path,
                    out_dir=root / "fin_err7",
                )

            # 13) Image SHA tamper caught by BOTH expand-r1 (on R2 image) and build-r1 before creating outputs
            tampered_sid = selected[0]
            Path(by_sid[tampered_sid]["src_path_a"]).write_bytes(b"corrupted image bytes")
            tamper_r1_pairs = root / "tamper_r1_pairs.jsonl"
            tamper_r2_out = root / "tamper_r2"
            with self.assertRaises(ValueError):
                NRH.expand_r1(
                    r1_dir=r1_dir,
                    single_note_verdicts_path=sn_ok,
                    dual_r1_verdicts_path=good_dual,
                    out_r1_pair_verdicts_path=tamper_r1_pairs,
                    out_r2_dir=tamper_r2_out,
                    workers=4,
                )
            self.assertFalse(tamper_r1_pairs.exists())
            self.assertFalse(tamper_r2_out.exists())

            tamper_out = root / "r1_tampered"
            with self.assertRaises(ValueError):
                NRH.build_r1(q_path, tamper_out, workers=4)
            self.assertFalse(tamper_out.exists())

    def test_cli_smoke_all_subcommands(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            q_path, _ = self._build_rich_queue(root)
            r1_dir = root / "cli_r1"
            r1_pairs = root / "cli_r1_pairs.jsonl"
            r2_dir = root / "cli_r2"
            final_dir = root / "cli_final"

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc1 = NRH.main(["build-r1", "--queue", str(q_path), "--out-dir", str(r1_dir), "--workers", "4"])
            self.assertEqual(rc1, 0)
            out1 = json.loads(buf.getvalue())
            self.assertEqual(out1["total_queue_pairs"], 16)

            single_idx = NRH.load_json(r1_dir / "single_notes_index.json")
            dual_idx = NRH.load_json(r1_dir / "dual_index.json")
            sn_v = _write_jsonl(
                root / "cli_sn.jsonl",
                [{"note_id": n["note_id"], "note_verdict": "good", "reason": "ok"} for n in single_idx["notes"]],
            )
            du_v = _write_jsonl(
                root / "cli_du.jsonl",
                [{"sid": s, "verdict": "good", "reason": "ok"} for s in dual_idx["sids"]],
            )

            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = NRH.main(
                    [
                        "expand-r1",
                        "--r1-dir",
                        str(r1_dir),
                        "--single-note-verdicts",
                        str(sn_v),
                        "--dual-r1-verdicts",
                        str(du_v),
                        "--out-r1-pair-verdicts",
                        str(r1_pairs),
                        "--out-r2-dir",
                        str(r2_dir),
                        "--workers",
                        "4",
                    ]
                )
            self.assertEqual(rc2, 0)
            out2 = json.loads(buf2.getvalue())
            # 2 auto-guard pairs triggered on Note 1
            self.assertEqual(out2["total_items"], 2)

            r2_v = _write_jsonl(
                root / "cli_r2_v.jsonl",
                [{"sid": s, "verdict": "bad", "reason": "confirmed"} for s in out2["selected_sids"]],
            )
            buf3 = io.StringIO()
            with contextlib.redirect_stdout(buf3):
                rc3 = NRH.main(
                    [
                        "finalize",
                        "--queue",
                        str(q_path),
                        "--r1-pair-verdicts",
                        str(r1_pairs),
                        "--r2-verdicts",
                        str(r2_v),
                        "--r2-index",
                        str(r2_dir / "index.json"),
                        "--out-dir",
                        str(final_dir),
                    ]
                )
            self.assertEqual(rc3, 0)
            out3 = json.loads(buf3.getvalue())
            self.assertEqual(out3["final_counts"], {"bad": 2, "good": 14})


if __name__ == "__main__":
    unittest.main()
