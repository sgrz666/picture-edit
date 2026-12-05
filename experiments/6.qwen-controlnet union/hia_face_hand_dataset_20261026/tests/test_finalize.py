"""划分、配对和落盘校验的轻量回归测试；仅使用临时合成资源。"""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock
import zlib


MODULE = Path(__file__).resolve().parents[1] / "scripts" / "hia_finalize.py"
spec = importlib.util.spec_from_file_location("hia_finalize", MODULE)
finalizer = importlib.util.module_from_spec(spec)
if MODULE.exists():
    spec.loader.exec_module(finalizer)


def _png(path, salt):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    pixels = b"".join(b"\0" + bytes([salt % 256, 80, 120]) * 100 for _ in range(120))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 100, 120, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))


class FinalizeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.serial = 0

    def tearDown(self):
        self.tmp.cleanup()

    def frame(self, clip, index=0, shot="shot0", video=None, variant=0):
        self.serial += 1
        stem = f"{clip}_{index}_{self.serial}"
        rgb = self.root / (stem + ".png")
        _png(rgb, self.serial)
        body = [[50, 12], [50, 30], [40, 30], [30, 40], [20 + variant * 8, 50],
                [60, 30], [70, 40], [80 - variant * 8, 50], [43, 65], [42, 85],
                [40, 105], [57, 65], [58, 85], [60, 105], [47, 10], [45, 12], [53, 10], [55, 12]]
        points = body + [[50, 50] for _ in range(116)]
        confidence = [0.95] * 134
        pose = self.root / (stem + ".json")
        pose.write_text(json.dumps({"candidate": points, "confidence": confidence}), encoding="utf-8")
        return {"frame_id": stem, "clip_id": clip, "shard": "rgb_00.zip", "frame_idx": index,
                "timestamp_sec": index / 10, "shot_id": shot,
                "source_video_sha256": video or hashlib.sha256(clip.encode()).hexdigest(),
                "original_hw": [120, 100], "rgb_path": str(rgb),
                "rgb_sha256": hashlib.sha256(rgb.read_bytes()).hexdigest(), "pose_path": str(pose),
                "candidate": points, "confidence": confidence, "quality": {"strict_pass": True}}

    def build(self, frames, name="out", **kwargs):
        self.assertTrue(hasattr(finalizer, "finalize_dataset"), "finalize_dataset 尚未实现")
        out = self.root / name
        summary = finalizer.finalize_dataset(frames, out, **kwargs)
        rows = {split: [json.loads(line) for line in (out / "manifests" / f"{split}.jsonl").read_text().splitlines()]
                for split in ("train", "val", "test")}
        return out, summary, rows

    def test_duplicate_video_sha_is_atomic(self):
        frames = [self.frame("clip_a", video="a" * 64), self.frame("clip_b", video="a" * 64)]
        frames += [self.frame("clip_c"), self.frame("clip_d")]
        out, _, rows = self.build(frames)
        memberships = {row["clip_id"]: split for split, values in rows.items() for row in values}
        self.assertEqual(memberships["clip_a"], memberships["clip_b"])
        self.assertTrue(all(rows.values()))
        self.assertTrue(finalizer.verify_dataset(out)["ok"])

    def test_frozen_split_conflict_quarantines_entire_connected_group(self):
        frames = [self.frame("000000", video="b" * 64), self.frame("000555", video="b" * 64),
                  self.frame("other", video="b" * 64), self.frame("000777")]
        out, summary, rows = self.build(frames)
        self.assertEqual([r["clip_id"] for values in rows.values() for r in values], ["000777"])
        registry = json.loads((out / "split_registry.json").read_text())
        self.assertEqual(len(registry["conflicts"]), 1)
        self.assertEqual(summary["quarantined_frames"], 3)
        self.assertTrue(finalizer.verify_dataset(out)["ok"])

    def test_duplicate_rgb_and_identity_links_are_transitive(self):
        a, b, c = self.frame("alpha"), self.frame("beta"), self.frame("gamma")
        b["rgb_path"], b["rgb_sha256"] = a["rgb_path"], a["rgb_sha256"]
        out, _, rows = self.build([a, b, c], identity_links=[("beta", "gamma")])
        self.assertEqual(sum(bool(values) for values in rows.values()), 1)
        self.assertTrue(finalizer.verify_dataset(out)["ok"])

    def test_pairing_never_crosses_shots_or_uses_neighbour_duplicate_pose(self):
        frames = [self.frame("000000", index=0, variant=0), self.frame("000000", index=5, variant=2),
                  self.frame("000000", index=10, shot="other", variant=3),
                  self.frame("000000", index=1, variant=4), self.frame("000000", index=20, variant=0)]
        out, _, _ = self.build(frames, max_pairs_per_clip=1)
        pairs = [json.loads(x) for x in (out / "pairs_train.jsonl").read_text().splitlines()]
        self.assertEqual(len(pairs), 1)
        pair = pairs[0]
        by_id = {r["frame_id"]: r for r in frames}
        source, target = by_id[pair["source_frame_id"]], by_id[pair["target_frame_id"]]
        self.assertEqual(source["shot_id"], target["shot_id"])
        self.assertGreaterEqual(abs(source["timestamp_sec"] - target["timestamp_sec"]), .3)
        self.assertGreaterEqual(pair["distance"], .06)
        self.assertNotIn("identity_consistency", pair)
        self.assertTrue(finalizer.verify_dataset(out)["ok"])

    def test_strict_false_is_rejected_before_any_manifest_is_written(self):
        self.assertTrue(hasattr(finalizer, "finalize_dataset"), "finalize_dataset 尚未实现")
        frame = self.frame("bad")
        frame["quality"]["strict_pass"] = False
        with self.assertRaisesRegex(ValueError, "strict_pass"):
            finalizer.finalize_dataset([frame], self.root / "out")
        self.assertFalse((self.root / "out" / "summary.json").exists())

    def test_frozen_assignments_are_preserved(self):
        _, _, rows = self.build([self.frame("000000"), self.frame("000555"), self.frame("000777")])
        self.assertEqual([r["clip_id"] for r in rows["train"]], ["000000"])
        self.assertEqual([r["clip_id"] for r in rows["val"]], ["000555"])
        self.assertEqual([r["clip_id"] for r in rows["test"]], ["000777"])

    def test_reproducible_with_reversed_input_and_refuses_overwrite(self):
        frames = [self.frame(f"clip_{i}") for i in range(12)]
        out, summary, _ = self.build(frames)
        other, _, _ = self.build(list(reversed(frames)), name="out2")
        for split in ("train", "val", "test"):
            self.assertEqual((out / "manifests" / f"{split}.jsonl").read_bytes(),
                             (other / "manifests" / f"{split}.jsonl").read_bytes())
        self.assertEqual(summary["schema"], "hia_rgb_pose_v1")
        with self.assertRaises(FileExistsError):
            finalizer.finalize_dataset(frames, out)

    def test_verify_detects_bad_hash_and_png_dimensions(self):
        frame = self.frame("clip")
        out, _, _ = self.build([frame])
        _png(Path(frame["rgb_path"]), 250)
        result = finalizer.verify_dataset(out)
        self.assertFalse(result["ok"])
        self.assertTrue(any("SHA256" in e for e in result["errors"]))
        self.assertTrue(finalizer.verify_dataset(out, check_hashes=False)["ok"])

    def test_verify_rejects_invalid_pose_shape_and_nonfinite_json(self):
        frame = self.frame("clip")
        out, _, _ = self.build([frame])
        Path(frame["pose_path"]).write_text('{"candidate": [], "confidence": [NaN]}', encoding="utf-8")
        self.assertFalse(finalizer.verify_dataset(out)["ok"])

    def test_verify_returns_passed_alias_and_reports_dimension_mismatch(self):
        frame = self.frame("clip")
        out, _, _ = self.build([frame])
        self.assertIs(finalizer.verify_dataset(out).get("passed"), True)
        frame["original_hw"] = [121, 100]
        row = next(json.loads(line) for split in ("train", "val", "test")
                   for line in (out / "manifests" / f"{split}.jsonl").read_text().splitlines())
        row["original_hw"] = [121, 100]
        manifest = out / "manifests" / f"{row['split']}.jsonl"
        manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
        result = finalizer.verify_dataset(out)
        self.assertIs(result["passed"], False)
        self.assertTrue(any("dimensions" in error for error in result["errors"]))

    def test_nonfinite_summary_is_rejected(self):
        out, _, _ = self.build([self.frame("clip")])
        summary = json.loads((out / "summary.json").read_text())
        summary["bad"] = float("inf")
        (out / "summary.json").write_text(json.dumps(summary).replace("Infinity", "1e999"), encoding="utf-8")
        self.assertFalse(finalizer.verify_dataset(out)["ok"])

    def test_corrupt_registry_reports_error_without_crash(self):
        out, _, _ = self.build([self.frame("clip")])
        registry = json.loads((out / "split_registry.json").read_text())
        registry["groups"][0]["clip_ids"] = None
        (out / "split_registry.json").write_text(json.dumps(registry), encoding="utf-8")
        self.assertFalse(finalizer.verify_dataset(out)["ok"])

    def test_too_few_common_joints_and_translation_only_are_not_pairs(self):
        a, b, c = self.frame("000000", 0), self.frame("000000", 10), self.frame("000000", 20, variant=3)
        b["candidate"] = [[x + 1, y + 1] for x, y in b["candidate"]]
        Path(b["pose_path"]).write_text(json.dumps({"candidate": b["candidate"], "confidence": b["confidence"]}), encoding="utf-8")
        c["confidence"][:18] = [.95 if i in (1, 8, 11) else .1 for i in range(18)]
        Path(c["pose_path"]).write_text(json.dumps({"candidate": c["candidate"], "confidence": c["confidence"]}), encoding="utf-8")
        out, summary, _ = self.build([a, b, c])
        self.assertEqual(summary["splits"]["train"]["pairs"], 0)
        self.assertTrue(finalizer.verify_dataset(out)["ok"])

    def test_existing_other_stage_outputs_are_allowed(self):
        out = self.root / "out"
        out.mkdir()
        (out / "progress.json").write_text("{}", encoding="utf-8")
        finalizer.finalize_dataset([self.frame("clip")], out)
        self.assertEqual((out / "progress.json").read_text(), "{}")

    def test_simcc_raw_response_above_one_and_negative_are_preserved(self):
        frame = self.frame("raw_simcc")
        frame["confidence"] = [1.1] * 133 + [-.1]
        frame["candidate"][-1] = [-10, -10]
        semantics = "dwpose_simcc_raw_response_not_probability"
        frame["confidence_semantics"] = semantics
        Path(frame["pose_path"]).write_text(json.dumps({"candidate": frame["candidate"],
            "confidence": frame["confidence"], "confidence_semantics": semantics}), encoding="utf-8")
        try:
            out, _, rows = self.build([frame])
        except ValueError as error:
            self.fail(f"finite raw SimCC response must be accepted without clipping: {error}")
        exported = next(row for values in rows.values() for row in values)
        self.assertEqual(exported["confidence"], frame["confidence"])
        self.assertEqual(exported["confidence_semantics"], semantics)
        self.assertTrue(finalizer.verify_dataset(out)["ok"])

    def test_nonfinite_or_boolean_simcc_response_is_rejected(self):
        for index, invalid in enumerate((float("nan"), float("inf"), float("-inf"), True)):
            with self.subTest(invalid=invalid):
                frame = self.frame(f"bad_simcc_{index}")
                frame["confidence"][0] = invalid
                with self.assertRaisesRegex(ValueError, "confidence"):
                    finalizer.finalize_dataset([frame], self.root / f"bad_{index}")

    def test_unselected_champ_anchor_freezes_linked_selected_clip(self):
        frame = self.frame("new_hia_clip")
        out, summary, rows = self.build([frame], identity_links=[("new_hia_clip", "000555")])
        self.assertEqual([row["clip_id"] for row in rows["val"]], ["new_hia_clip"])
        self.assertEqual(summary["input_frames"], 1)
        self.assertEqual(summary["splits"]["val"]["clips"], 1)
        registry = json.loads((out / "split_registry.json").read_text())
        self.assertEqual(registry["groups"][0]["clip_ids"], ["000555", "new_hia_clip"])
        self.assertTrue(finalizer.verify_dataset(out)["ok"])

    def test_conflicting_unselected_champ_anchors_quarantine_selected_clip(self):
        frame = self.frame("new_hia_clip")
        out, summary, rows = self.build([frame], identity_links=[("new_hia_clip", "000555"),
                ("new_hia_clip", "000000")])
        self.assertFalse(any(rows.values()))
        self.assertEqual(summary["quarantined_frames"], 1)
        registry = json.loads((out / "split_registry.json").read_text())
        self.assertEqual(registry["conflicts"][0]["clip_ids"], ["000000", "000555", "new_hia_clip"])
        self.assertTrue(finalizer.verify_dataset(out)["ok"])

    def test_unknown_non_champ_identity_link_is_rejected(self):
        frame = self.frame("selected_clip")
        for links in ([('selected_clip', 'typo_clip')], [('typo_clip', 'typo_clip')]):
            with self.subTest(links=links), self.assertRaisesRegex(ValueError, "unknown.*clip"):
                finalizer.finalize_dataset([frame], self.root / "out", identity_links=links)
        self.assertFalse((self.root / "out" / "summary.json").exists())

    def test_verify_detects_champ_anchor_link_missing_from_group(self):
        out, _, _ = self.build([self.frame("selected_clip")])
        registry = json.loads((out / "split_registry.json").read_text())
        registry["identity_links"] = [["000555", "selected_clip"]]
        (out / "split_registry.json").write_text(json.dumps(registry), encoding="utf-8")
        self.assertFalse(finalizer.verify_dataset(out)["ok"])

    def test_negative_simcc_body_responses_are_not_common_trusted_joints(self):
        frames = [self.frame("000000", 0), self.frame("000000", 10, variant=3)]
        for frame in frames:
            frame["confidence"][:18] = [1.1 if i in (1, 2, 5, 8, 11) else -.1 for i in range(18)]
            Path(frame["pose_path"]).write_text(json.dumps({"candidate": frame["candidate"],
                "confidence": frame["confidence"]}), encoding="utf-8")
        out, summary, _ = self.build(frames)
        self.assertEqual(summary["splits"]["train"]["pairs"], 0)
        self.assertTrue(finalizer.verify_dataset(out)["ok"])

    def visual_evidence(self, frames, out_name="out", verdict="pass"):
        root = self.root / out_name
        root.mkdir(exist_ok=True)
        evidence = {"review_type": "model_visual_review_not_human_annotation", "reviews": [
            {"frame_id": frame["frame_id"], "verdict": verdict, "reviewer": "test_model_visual_reviewer",
             "evidence": "synthetic fixture only"} for frame in frames]}
        path = root / "quality_review.json"
        path.write_text(json.dumps(evidence), encoding="utf-8")
        evidence_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        for frame in frames:
            frame["quality"]["visual_review"] = {"verdict": verdict,
                "reviewer": "test_model_visual_reviewer", "evidence_sha256": evidence_sha}
        return path

    def test_visual_review_required_rejects_unreviewed_and_uncertain(self):
        for index, review in enumerate((None, {"verdict": "uncertain", "reviewer": "model", "evidence_sha256": "a" * 64},
                                       {"verdict": "pass", "reviewer": "", "evidence_sha256": "a" * 64},
                                       {"verdict": "pass", "reviewer": "model", "evidence_sha256": "bad"})):
            with self.subTest(review=review):
                frame = self.frame(f"visual_{index}")
                frame["quality"]["calibration_status"] = "uncalibrated_initial"
                if review is not None:
                    frame["quality"]["visual_review"] = review
                try:
                    with self.assertRaisesRegex(ValueError, "visual_review"):
                        finalizer.finalize_dataset([frame], self.root / f"visual_out_{index}", require_visual_review=True)
                except TypeError as error:
                    self.fail(f"required visual review gate is not available: {error}")
                self.assertFalse((self.root / f"visual_out_{index}" / "summary.json").exists())

    def test_bound_visual_pass_is_accepted_and_recorded(self):
        frame = self.frame("reviewed")
        self.visual_evidence([frame])
        try:
            out, summary, _ = self.build([frame], require_visual_review=True)
        except TypeError as error:
            self.fail(f"required visual review gate is not available: {error}")
        self.assertIs(summary["require_visual_review"], True)
        self.assertTrue(finalizer.verify_dataset(out)["passed"])

    def test_verify_rejects_visual_evidence_file_tampering(self):
        frame = self.frame("reviewed")
        path = self.visual_evidence([frame])
        try:
            out, _, _ = self.build([frame], require_visual_review=True)
        except TypeError as error:
            self.fail(f"required visual review gate is not available: {error}")
        evidence = json.loads(path.read_text())
        evidence["reviews"][0]["evidence"] = "modified after export"
        path.write_text(json.dumps(evidence), encoding="utf-8")
        report = finalizer.verify_dataset(out, check_hashes=False)
        self.assertFalse(report["passed"])
        self.assertTrue(any("visual_review" in error and "SHA256" in error for error in report["errors"]))

    def test_verify_rejects_visual_frame_not_passed_in_bound_evidence(self):
        frame = self.frame("reviewed")
        self.visual_evidence([frame], verdict="uncertain")
        frame["quality"]["visual_review"]["verdict"] = "pass"
        try:
            out, _, _ = self.build([frame], require_visual_review=True)
        except TypeError as error:
            self.fail(f"required visual review gate is not available: {error}")
        report = finalizer.verify_dataset(out)
        self.assertFalse(report["passed"])
        self.assertTrue(any("visual_review" in error and "pass" in error for error in report["errors"]))

    def local_pose(self, frame, finger_delta=0, face_delta=0, hand_offset=92):
        # Wrist 0 -> middle MCP 9 has a 10 px reference length.
        hand = [[25, 75]] + [[20 - j, 70 - 2 * j] for j in range(4)]
        hand += [[22, 65 - 3 * j] for j in range(4)]
        hand += [[25, 65 - 3 * j] for j in range(4)]
        hand += [[28, 66 - 3 * j] for j in range(4)]
        hand += [[31, 68 - 3 * j] for j in range(4)]
        for index in (2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20):
            hand[index][0] += finger_delta
        frame["candidate"][hand_offset:hand_offset + 21] = hand
        face = [[45 + i % 10, 25 + i // 10] for i in range(68)]
        face[36], face[45], face[30] = [45, 29], [55, 29], [50, 33]
        for index in range(48, 68):
            face[index][1] += face_delta
        frame["candidate"][24:92] = face
        self.save_pose(frame)

    def save_pose(self, frame):
        payload = {"candidate": frame["candidate"], "confidence": frame["confidence"]}
        for key in ("keypoint_valid_mask", "confidence_for_training", "keypoint_visibility_policy"):
            if key in frame:
                payload[key] = frame[key]
        Path(frame["pose_path"]).write_text(json.dumps(payload), encoding="utf-8")

    def test_finger_motion_with_static_body_is_admitted_for_either_hand(self):
        for hand_offset, field in ((92, "hand_a_distance"), (113, "hand_b_distance")):
            with self.subTest(field=field):
                frames = [self.frame("000000", 0), self.frame("000000", 10)]
                self.local_pose(frames[0], hand_offset=hand_offset)
                self.local_pose(frames[1], finger_delta=1.5, hand_offset=hand_offset)
                out, summary, _ = self.build(frames, name=field)
                pairs = [json.loads(line) for line in (out / "pairs_train.jsonl").read_text().splitlines()]
                self.assertEqual(len(pairs), 1, "static body must not hide a changed finger pose")
                pair = pairs[0]
                self.assertAlmostEqual(pair["body_distance"], 0)
                self.assertGreaterEqual(pair[field], .10)
                self.assertEqual(pair["selection_reason"], [field.removesuffix("_distance")])
                self.assertLess(pair["distance"], .06, "sort score must not override an independently passed hand gate")
                self.assertEqual(summary["pair_config"]["min_hand_distance"], .10)
                self.assertTrue(finalizer.verify_dataset(out)["passed"])

    def test_expression_motion_with_static_body_is_admitted(self):
        frames = [self.frame("000000", 0), self.frame("000000", 10)]
        self.local_pose(frames[0])
        self.local_pose(frames[1], face_delta=3)
        out, _, _ = self.build(frames)
        pairs = [json.loads(line) for line in (out / "pairs_train.jsonl").read_text().splitlines()]
        self.assertEqual(len(pairs), 1, "expression changes must survive body-pose deduplication")
        self.assertEqual(pairs[0]["selection_reason"], ["face"])
        self.assertGreaterEqual(pairs[0]["face_distance"], .06)
        self.assertTrue(finalizer.verify_dataset(out)["passed"])

    def test_near_identical_full_pose_does_not_make_a_pair(self):
        frames = [self.frame("000000", 0), self.frame("000000", 10)]
        self.local_pose(frames[0])
        self.local_pose(frames[1], finger_delta=.1, face_delta=.1)
        out, summary, _ = self.build(frames)
        self.assertEqual(summary["splits"]["train"]["pairs"], 0)
        self.assertTrue(finalizer.verify_dataset(out)["passed"])

    def test_untrusted_local_motion_does_not_admit_pair(self):
        frames = [self.frame("000000", 0), self.frame("000000", 10)]
        self.local_pose(frames[0])
        self.local_pose(frames[1], finger_delta=8, face_delta=8)
        frames[1]["confidence"][92 + 10:113] = [-.1] * 11
        frames[1]["confidence"][24 + 20:92] = [-.1] * 48
        self.save_pose(frames[1])
        out, summary, _ = self.build(frames)
        self.assertEqual(summary["splits"]["train"]["pairs"], 0)
        self.assertTrue(finalizer.verify_dataset(out)["passed"])

    def test_verify_recomputes_local_distances_and_selection_reason(self):
        frames = [self.frame("000000", 0), self.frame("000000", 10, variant=2)]
        self.local_pose(frames[0])
        self.local_pose(frames[1], finger_delta=2)
        out, _, _ = self.build(frames)
        path = out / "pairs_train.jsonl"
        pair = json.loads(path.read_text().strip())
        self.assertIn("hand_a_distance", pair)
        for field, value in (("hand_a_distance", pair["hand_a_distance"] + .5),
                             ("selection_reason", ["body"]), ("distance", pair["distance"] + .5)):
            with self.subTest(field=field):
                modified = {**pair, field: value}
                path.write_text(json.dumps(modified) + "\n", encoding="utf-8")
                result = finalizer.verify_dataset(out)
                self.assertFalse(result["passed"])
                self.assertTrue(any(field in error for error in result["errors"]))

    def test_invalid_local_anchor_is_none_and_cannot_supply_motion(self):
        frames = [self.frame("000000", 0), self.frame("000000", 10, variant=2)]
        self.local_pose(frames[0])
        self.local_pose(frames[1], finger_delta=8, face_delta=8)
        frames[1]["confidence"][92 + 9] = -.1
        frames[1]["confidence"][24 + 45] = -.1
        self.save_pose(frames[1])
        out, _, _ = self.build(frames)
        pair = json.loads((out / "pairs_train.jsonl").read_text().strip())
        self.assertIsNone(pair["hand_a_distance"])
        self.assertIsNone(pair["face_distance"])
        self.assertEqual(pair["selection_reason"], ["body"])
        self.assertTrue(finalizer.verify_dataset(out)["passed"])

    def test_valid_finger_motion_can_pair_without_usable_body_anchors(self):
        frames = [self.frame("000000", 0), self.frame("000000", 10)]
        self.local_pose(frames[0])
        self.local_pose(frames[1], finger_delta=2)
        for frame in frames:
            frame["confidence"][:18] = [-.1] * 18
            self.save_pose(frame)
        out, _, _ = self.build(frames)
        pairs = [json.loads(line) for line in (out / "pairs_train.jsonl").read_text().splitlines()]
        self.assertEqual(len(pairs), 1)
        self.assertIsNone(pairs[0]["body_distance"])
        self.assertEqual(pairs[0]["selection_reason"], ["hand_a"])
        self.assertTrue(finalizer.verify_dataset(out)["passed"])

    def test_local_translation_and_scale_do_not_fake_finger_or_expression_motion(self):
        frames = [self.frame("000000", 0), self.frame("000000", 10)]
        for frame in frames:
            self.local_pose(frame)
        for index in range(92, 113):
            x, y = frames[1]["candidate"][index]
            frames[1]["candidate"][index] = [(x - 25) * 1.2 + 30, (y - 75) * 1.2 + 80]
        for index in range(24, 92):
            x, y = frames[1]["candidate"][index]
            frames[1]["candidate"][index] = [(x - 50) * 1.2 + 52, (y - 33) * 1.2 + 34]
        self.save_pose(frames[1])
        out, summary, _ = self.build(frames)
        self.assertEqual(summary["splits"]["train"]["pairs"], 0)
        self.assertTrue(finalizer.verify_dataset(out)["passed"])

    def test_local_motion_threshold_is_configurable_and_recorded(self):
        frames = [self.frame("000000", 0), self.frame("000000", 10)]
        self.local_pose(frames[0])
        self.local_pose(frames[1], finger_delta=1.5)
        out, summary, _ = self.build(frames, min_hand_distance=.2, min_face_distance=.1)
        self.assertEqual(summary["splits"]["train"]["pairs"], 0)
        self.assertEqual(summary["pair_config"]["min_hand_distance"], .2)
        self.assertEqual(summary["pair_config"]["min_face_distance"], .1)
        self.assertTrue(finalizer.verify_dataset(out)["passed"])

    def test_historical_body_only_manifest_remains_verifiable(self):
        frames = [self.frame("000000", 0), self.frame("000000", 10, variant=2)]
        out, _, _ = self.build(frames)
        summary_path = out / "summary.json"
        summary = json.loads(summary_path.read_text())
        summary["pair_config"].pop("motion_distance_schema")
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        path = out / "pairs_train.jsonl"
        pair = json.loads(path.read_text().strip())
        for key in ("body_distance", "hand_a_distance", "hand_b_distance", "face_distance", "selection_reason"):
            pair.pop(key)
        path.write_text(json.dumps(pair) + "\n", encoding="utf-8")
        self.assertTrue(finalizer.verify_dataset(out)["passed"])

    def test_metadata_write_failure_leaves_no_published_targets(self):
        out = self.root / "interrupted"
        frames = [self.frame("clip")]
        with mock.patch("os.fsync", side_effect=[None, None, OSError("simulated staging disk failure")]):
            with self.assertRaisesRegex(OSError, "staging disk failure"):
                finalizer.finalize_dataset(frames, out)
        targets = [out / "split_registry.json", out / "summary.json"]
        targets += [out / "manifests" / f"{split}.jsonl" for split in ("train", "val", "test")]
        targets += [out / f"pairs_{split}.jsonl" for split in ("train", "val", "test")]
        self.assertFalse(any(path.exists() for path in targets))
        self.assertTrue(list((out / ".metadata_staging").iterdir()), "failed staged metadata must be retained")

    def test_preexisting_metadata_target_is_preserved_without_publication(self):
        out = self.root / "existing"
        out.mkdir()
        sentinel = b'{"previous_output":"keep exactly"}\n'
        (out / "summary.json").write_bytes(sentinel)
        with self.assertRaises(FileExistsError):
            finalizer.finalize_dataset([self.frame("clip")], out)
        self.assertEqual((out / "summary.json").read_bytes(), sentinel)
        self.assertFalse((out / "split_registry.json").exists())
        self.assertFalse((out / ".metadata_staging").exists())

    def test_successful_metadata_publication_retains_staged_hardlinks(self):
        out, _, _ = self.build([self.frame("clip")])
        self.assertTrue((out / ".metadata_staging").is_dir(), "metadata staging has not been implemented")
        staged = list((out / ".metadata_staging").iterdir())
        targets = [out / "split_registry.json", out / "summary.json"]
        targets += [out / "manifests" / f"{split}.jsonl" for split in ("train", "val", "test")]
        targets += [out / f"pairs_{split}.jsonl" for split in ("train", "val", "test")]
        self.assertEqual(len(staged), len(targets))
        for target in targets:
            with self.subTest(target=target.name):
                self.assertEqual(sum(os.path.samefile(stage, target) for stage in staged), 1)
        self.assertTrue(finalizer.verify_dataset(out)["passed"])

    def pair_balance_fixture(self, paired_count=3, ratios=(.8, .1, .1), donor="train"):
        frames = [self.frame(f"balance_{index}") for index in range(12)]
        _, _, initial_rows = self.build(frames, name="assignment_probe", ratios=ratios)
        selected = sorted(row["clip_id"] for row in initial_rows[donor])[:paired_count]
        for clip in selected:
            frames.append(self.frame(clip, 10, variant=2))
        return frames

    def build_balanced(self, frames, **kwargs):
        try:
            return self.build(frames, ensure_split_pairs=True, **kwargs)
        except TypeError as error:
            self.fail(f"ensure_split_pairs is not implemented: {error}")

    def test_ensure_split_pairs_moves_whole_train_groups_deterministically(self):
        frames = self.pair_balance_fixture()
        initial, _, _ = self.build(frames, name="before")
        self.assertEqual((initial / "pairs_val.jsonl").read_text(), "")
        self.assertEqual((initial / "pairs_test.jsonl").read_text(), "")
        out, summary, rows = self.build_balanced(frames)
        other, _, _ = self.build_balanced(list(reversed(frames)), name="reversed")
        self.assertIs(summary["ensure_split_pairs"], True)
        self.assertTrue(all(summary["splits"][split]["pairs"] >= 1 for split in ("train", "val", "test")))
        registry = json.loads((out / "split_registry.json").read_text())
        self.assertEqual(summary["split_adjustments"], registry["split_adjustments"])
        self.assertEqual(len(summary["split_adjustments"]), 2)
        self.assertEqual([entry["to_split"] for entry in summary["split_adjustments"]], ["val", "test"])
        for entry in summary["split_adjustments"]:
            self.assertEqual(entry["from_split"], "train")
        for split in ("train", "val", "test"):
            self.assertEqual((out / "manifests" / f"{split}.jsonl").read_bytes(),
                             (other / "manifests" / f"{split}.jsonl").read_bytes())
        memberships = {row["clip_id"]: split for split, values in rows.items() for row in values}
        self.assertEqual(len(memberships), 12)
        self.assertTrue(finalizer.verify_dataset(out)["passed"])

    def test_ensure_split_pairs_rejects_fewer_than_three_pair_capable_groups(self):
        frames = self.pair_balance_fixture(paired_count=2)
        try:
            with self.assertRaisesRegex(ValueError, "3.*pair"):
                finalizer.finalize_dataset(frames, self.root / "out", ensure_split_pairs=True)
        except TypeError as error:
            self.fail(f"ensure_split_pairs is not implemented: {error}")
        self.assertFalse((self.root / "out" / "summary.json").exists())

    def test_ensure_split_pairs_never_moves_champ_frozen_groups(self):
        frames = []
        for clip in ("000000", "000111", "000222"):
            frames.extend([self.frame(clip, 0), self.frame(clip, 10, variant=2)])
        frames.extend([self.frame("000555"), self.frame("000777")])
        try:
            with self.assertRaisesRegex(ValueError, "frozen"):
                finalizer.finalize_dataset(frames, self.root / "out", ensure_split_pairs=True)
        except TypeError as error:
            self.fail(f"ensure_split_pairs is not implemented: {error}")
        self.assertFalse((self.root / "out" / "summary.json").exists())

    def test_ensure_split_pairs_can_redistribute_eval_surplus_to_train(self):
        ratios = (.1, .8, .1)
        frames = self.pair_balance_fixture(ratios=ratios, donor="val")
        out, summary, _ = self.build_balanced(frames, ratios=ratios)
        self.assertTrue(all(summary["splits"][split]["pairs"] >= 1 for split in ("train", "val", "test")))
        self.assertEqual({entry["from_split"] for entry in summary["split_adjustments"]}, {"val"})
        self.assertTrue(finalizer.verify_dataset(out)["passed"])

    def test_verify_requires_nonzero_pairs_when_ensure_split_pairs_is_set(self):
        frames = self.pair_balance_fixture()
        out, _, _ = self.build_balanced(frames)
        (out / "pairs_val.jsonl").write_text("", encoding="utf-8")
        path = out / "summary.json"
        summary = json.loads(path.read_text())
        summary["splits"]["val"]["pairs"] = 0
        path.write_text(json.dumps(summary), encoding="utf-8")
        report = finalizer.verify_dataset(out)
        self.assertFalse(report["passed"])
        self.assertTrue(any("ensure_split_pairs" in error and "val" in error for error in report["errors"]))

    def add_visibility(self, frame):
        height, width = frame["original_hw"]
        frame["keypoint_valid_mask"] = [score >= .3 and 0 <= xy[0] < width and 0 <= xy[1] < height
            for xy, score in zip(frame["candidate"], frame["confidence"])]
        frame["confidence_for_training"] = [raw if valid else 0 for raw, valid in
            zip(frame["confidence"], frame["keypoint_valid_mask"])]
        frame["keypoint_visibility_policy"] = "bounds_and_raw_response_v1"
        self.save_pose(frame)

    def test_correct_visibility_mask_allows_trusted_cropped_body_and_foot(self):
        frame = self.frame("cropped")
        frame["candidate"][10] = [40, 155]
        frame["candidate"][20] = [45, 180]
        raw_points = [list(xy) for xy in frame["candidate"]]
        raw_confidence = list(frame["confidence"])
        self.add_visibility(frame)
        try:
            out, summary, rows = self.build([frame])
        except ValueError as error:
            self.fail(f"correctly masked body/foot crop must be accepted: {error}")
        exported = next(row for values in rows.values() for row in values)
        self.assertEqual(exported["candidate"], raw_points)
        self.assertEqual(exported["confidence"], raw_confidence)
        self.assertIs(exported["keypoint_valid_mask"][20], False)
        self.assertEqual(exported["confidence_for_training"][20], 0)
        self.assertEqual(summary["keypoint_visibility_policy"], "bounds_and_raw_response_v1")
        self.assertEqual(summary["pair_config"]["keypoint_visibility_policy"], "bounds_and_raw_response_v1")
        self.assertTrue(finalizer.verify_dataset(out)["passed"])

    def test_legacy_contract_still_rejects_unmasked_trusted_cropped_foot(self):
        frame = self.frame("unmasked")
        frame["candidate"][20] = [45, 180]
        with self.assertRaisesRegex(ValueError, "outside"):
            finalizer.finalize_dataset([frame], self.root / "out")

    def test_visibility_mask_and_effective_scores_cannot_be_forged(self):
        for field in ("keypoint_valid_mask", "confidence_for_training", "keypoint_visibility_policy"):
            with self.subTest(field=field):
                frame = self.frame("forged_" + field)
                frame["candidate"][20] = [45, 180]
                self.add_visibility(frame)
                if field == "keypoint_valid_mask":
                    frame[field][20] = True
                elif field == "confidence_for_training":
                    frame[field][20] = .95
                else:
                    frame[field] = "pretend_all_visible"
                with self.assertRaisesRegex(ValueError, "visibility|valid_mask|confidence_for_training"):
                    finalizer.finalize_dataset([frame], self.root / field)

    def test_visual_regions_out_of_bounds_remain_rejected_even_if_masked(self):
        for index in (24, 92, 113):
            with self.subTest(index=index):
                frame = self.frame(f"invalid_roi_{index}")
                frame["candidate"][index] = [-10, 20]
                self.add_visibility(frame)
                with self.assertRaisesRegex(ValueError, "outside"):
                    finalizer.finalize_dataset([frame], self.root / str(index))

    def test_masked_body_coordinates_cannot_fake_motion(self):
        frames = [self.frame("000000", 0), self.frame("000000", 10)]
        frames[0]["candidate"][4] = [125, 50]
        frames[1]["candidate"][4] = [195, 50]
        for frame in frames:
            self.add_visibility(frame)
        try:
            out, summary, _ = self.build(frames)
        except ValueError as error:
            self.fail(f"masked body points must not participate in motion: {error}")
        self.assertEqual(summary["splits"]["train"]["pairs"], 0)
        self.assertTrue(finalizer.verify_dataset(out)["passed"])

    def test_verify_compares_pose_visibility_annotations_with_manifest(self):
        frame = self.frame("annotated")
        self.add_visibility(frame)
        out, _, _ = self.build([frame])
        path = Path(frame["pose_path"])
        pose = json.loads(path.read_text())
        pose["confidence_for_training"][20] = 0
        path.write_text(json.dumps(pose), encoding="utf-8")
        report = finalizer.verify_dataset(out)
        self.assertFalse(report["passed"])
        self.assertTrue(any("confidence_for_training" in error for error in report["errors"]))

    def test_video_split_protocol_is_explicit_and_keeps_champ_freezing(self):
        frames = [self.frame("000000"), self.frame("000555"), self.frame("000777")]
        try:
            out, summary, rows = self.build(frames, split_protocol="video")
        except TypeError as error:
            self.fail(f"split_protocol metadata interface is missing: {error}")
        registry = json.loads((out / "split_registry.json").read_text())
        self.assertEqual(summary["split_protocol"], "video")
        self.assertEqual(registry["split_protocol"], "video")
        self.assertIs(summary["identity"]["same_person_may_cross_splits"], True)
        self.assertIs(summary["identity"]["cross_identity_independence_verified"], False)
        self.assertEqual([row["clip_id"] for row in rows["train"]], ["000000"])
        self.assertEqual([row["clip_id"] for row in rows["val"]], ["000555"])
        self.assertEqual([row["clip_id"] for row in rows["test"]], ["000777"])
        self.assertTrue(finalizer.verify_dataset(out)["passed"])

    def test_default_split_protocol_remains_identity(self):
        out, summary, _ = self.build([self.frame("identity_default")])
        self.assertEqual(summary.get("split_protocol"), "identity")
        self.assertIs(summary["identity"].get("same_person_may_cross_splits"), False)
        self.assertEqual(json.loads((out / "split_registry.json").read_text())["split_protocol"], "identity")
        self.assertTrue(finalizer.verify_dataset(out)["passed"])

    def test_verify_rejects_split_protocol_mismatch_and_forged_identity_metadata(self):
        out, summary, _ = self.build([self.frame("protocol_guard")])
        registry_path = out / "split_registry.json"
        registry = json.loads(registry_path.read_text())
        registry["split_protocol"] = "video"
        registry_path.write_text(json.dumps(registry), encoding="utf-8")
        report = finalizer.verify_dataset(out)
        self.assertFalse(report["passed"])
        self.assertTrue(any("split_protocol" in error for error in report["errors"]))
        registry["split_protocol"] = "identity"
        registry_path.write_text(json.dumps(registry), encoding="utf-8")
        summary["identity"]["same_person_may_cross_splits"] = True
        (out / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        self.assertFalse(finalizer.verify_dataset(out)["passed"])

    def test_unknown_split_protocol_is_rejected(self):
        try:
            with self.assertRaisesRegex(ValueError, "split_protocol"):
                finalizer.finalize_dataset([self.frame("invalid_protocol")], self.root / "out", split_protocol="random")
        except TypeError as error:
            self.fail(f"split_protocol metadata interface is missing: {error}")
        self.assertFalse((self.root / "out" / "summary.json").exists())


if __name__ == "__main__":
    unittest.main()
