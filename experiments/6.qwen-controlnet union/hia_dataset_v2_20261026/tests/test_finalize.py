"""V2分层质量、视频隔离、监督mask和有界配对契约。"""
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

MODULE = Path(__file__).resolve().parents[1] / "scripts" / "v2_finalize.py"
spec = importlib.util.spec_from_file_location("v2_finalize", MODULE)
V = importlib.util.module_from_spec(spec)
if MODULE.exists():
    spec.loader.exec_module(V)


def png(path, salt):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    raw = (b"\0" + bytes([salt % 255, 70, 90]) * 100) * 120
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB",100,120,8,2,0,0,0))
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


class FinalizeV2Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.records = self.root / "records"
        self.records.mkdir()
        self.audit = {"gate_id": "gate-v2", "gate_config_sha256": "a" * 64,
                      "strata": {"clear": {"approved": True, "reviewed_frames": 20, "reviewed_videos": 8}}}
        self.serial = 0

    def tearDown(self):
        self.temp.cleanup()

    def frame(self, clip, index=0, variant=0, hand_status="visible_clear", swapped=False):
        self.serial += 1
        fid = f"{clip}_{index:06d}"
        image, pose = self.root / f"{fid}.png", self.root / f"{fid}.json"
        png(image, self.serial)
        body = [[50,12],[50,30],[40,30],[30,40],[20+variant*5,50],[60,30],[70,40],[80-variant*5,50],
                [43,65],[42,85],[40,105],[57,65],[58,85],[60,105],[47,10],[45,12],[53,10],[55,12]]
        points = body + [[50,50] for _ in range(116)]
        raw = [1.1] * 134
        usable = hand_status == "visible_clear"
        hands = {name: {"status": hand_status if name == "hand_a" else "visible_clear", "usable": usable if name == "hand_a" else True,
                        "evidence": {"method": "visibility_gate", "reason": "fixture visibility evidence"}}
                 for name in ("hand_a", "hand_b")}
        slices = {"hand_a": [113,134] if swapped else [92,113], "hand_b": [92,113] if swapped else [113,134]}
        mask = [True] * 134
        if not usable:
            start, end = slices["hand_a"]
            mask[start:end] = [False] * 21
        losses = {"body": 1, "face": 1, "hand_a": int(usable), "hand_b": 1}
        quality = {"main_pass": hand_status not in ("visible_blurry", "unknown"), "strict_subset": usable,
                   "face": {"usable": True}, "hands": hands, "loss_mask": losses,
                   "audit_stratum": "clear", "gate_id": "gate-v2", "gate_config_sha256": "a" * 64}
        frame = {"frame_id": fid, "clip_id": clip, "shard": "rgb_00.zip", "frame_idx": index,
                 "timestamp_sec": index/30, "shot_id": "shot0", "original_hw": [120,100],
                 "source_video_sha256": hashlib.sha256(clip.encode()).hexdigest(), "rgb_path": str(image),
                 "rgb_sha256": hashlib.sha256(image.read_bytes()).hexdigest(), "pose_path": str(pose),
                 "candidate": points, "confidence": raw, "quality": quality, "face_usable": True,
                 "hand_a_usable": usable, "hand_b_usable": True, "hand_a_status": hand_status, "hand_b_status": "visible_clear",
                 "loss_mask": losses, "hand_block_slices": slices, "valid_keypoint_mask": mask,
                 "effective_confidence": [score if valid else 0 for score, valid in zip(raw,mask)]}
        self.save_pose(frame)
        return frame

    def save_pose(self, row):
        keys = ("candidate", "confidence", "valid_keypoint_mask", "effective_confidence", "hand_block_slices")
        Path(row["pose_path"]).write_text(json.dumps({key: row[key] for key in keys}), encoding="utf-8")

    def build(self, frames, name="out", **kwargs):
        self.assertTrue(hasattr(V, "finalize_v2"), "finalize_v2 must be implemented")
        grouped = {}
        for frame in frames:
            grouped.setdefault(frame["clip_id"], []).append(frame)
        for clip, values in grouped.items():
            (self.records / f"{clip}.json").write_text(json.dumps({"clip_id": clip, "frames": values}), encoding="utf-8")
        out = self.root / name
        summary = V.finalize_v2(self.records, out, self.audit, **kwargs)
        return out, summary

    def rows(self, path):
        return [json.loads(line) for line in path.read_text().splitlines() if line]

    def test_occluded_hand_main_pass_is_not_strict_and_block_is_masked(self):
        frames = [self.frame("a",0,hand_status="occluded",swapped=True), self.frame("a",15,variant=3,hand_status="occluded",swapped=True)]
        out, summary = self.build(frames)
        self.assertEqual(summary["splits"]["train"]["frames"], 2)
        self.assertEqual(summary["strict_splits"]["train"]["frames"], 0)
        self.assertTrue(V.verify_v2(out)["passed"])
        row = self.rows(out / "manifests/train.jsonl")[0]
        self.assertEqual(row["effective_confidence"][113:134], [0]*21)
        self.assertNotIn("visual_review", row["quality"])

    def test_visible_blurry_cannot_be_disguised_by_zero_auxiliary_loss(self):
        frame = self.frame("blur", hand_status="visible_blurry")
        frame["quality"]["main_pass"] = True
        with self.assertRaisesRegex(ValueError, "visible_blurry|main_pass"):
            self.build([frame])

    def test_fake_occlusion_without_evidence_is_rejected(self):
        frame = self.frame("hidden", hand_status="occluded")
        frame["quality"]["hands"]["hand_a"]["evidence"] = {}
        with self.assertRaisesRegex(ValueError, "evidence"):
            self.build([frame])

    def test_unapproved_stratum_or_wrong_gate_cannot_export(self):
        frame = self.frame("gate")
        self.audit["strata"]["clear"]["approved"] = False
        with self.assertRaisesRegex(ValueError, "stratum"):
            self.build([frame])
        self.audit["strata"]["clear"]["approved"] = True
        frame["quality"]["gate_config_sha256"] = "b"*64
        with self.assertRaisesRegex(ValueError, "gate"):
            self.build([frame])

    def test_forged_mask_effective_loss_or_strict_flag_is_rejected(self):
        for field in ("valid_keypoint_mask", "effective_confidence", "loss_mask", "strict_subset"):
            with self.subTest(field=field):
                frame = self.frame("forged", hand_status="out_of_frame")
                if field == "valid_keypoint_mask": frame[field][92] = True
                elif field == "effective_confidence": frame[field][92] = 1.1
                elif field == "loss_mask": frame[field] = {"face":1,"hand_a":1,"hand_b":1}
                else: frame["quality"][field] = True
                with self.assertRaises(ValueError): self.build([frame])

    def test_duplicate_source_and_frozen_conflicts_are_atomic(self):
        a, b = self.frame("000000"), self.frame("000555")
        b["source_video_sha256"] = a["source_video_sha256"]
        out, summary = self.build([a,b,self.frame("free")])
        self.assertEqual(summary["quarantined_frames"], 2)
        self.assertEqual(len(json.loads((out/"split_registry.json").read_text())["conflicts"]),1)
        self.assertTrue(V.verify_v2(out)["passed"])

    def test_caller_frozen_registry_is_preserved(self):
        out, _ = self.build([self.frame("published"),self.frame("other")], frozen_splits={"published":"test"})
        self.assertEqual(self.rows(out/"manifests/test.jsonl")[0]["clip_id"],"published")
        self.assertTrue(V.verify_v2(out)["passed"])

    def test_pairs_are_bounded_per_target_and_strict_subset_is_real(self):
        frames = [self.frame("clip",index*15,variant=index%4) for index in range(12)]
        out, _ = self.build(frames, max_sources_per_target=2, source_candidate_budget=5)
        pairs = self.rows(out/"pairs_train.jsonl")
        self.assertTrue(pairs)
        counts = {}
        for pair in pairs: counts[pair["target_frame_id"]] = counts.get(pair["target_frame_id"],0)+1
        self.assertLessEqual(max(counts.values()),2)
        self.assertEqual(self.rows(out/"strict/pairs_train.jsonl"),pairs)
        self.assertTrue(V.verify_v2(out)["passed"])

    def test_verify_detects_png_pose_and_gate_audit_tampering(self):
        frame = self.frame("tamper")
        out, _ = self.build([frame])
        pose = json.loads(Path(frame["pose_path"]).read_text())
        pose["effective_confidence"][0] = 0
        Path(frame["pose_path"]).write_text(json.dumps(pose))
        self.assertFalse(V.verify_v2(out)["passed"])
        self.save_pose(frame)
        audit = json.loads((out/"quality_gate_audit.json").read_text())
        audit["strata"]["clear"]["reviewed_frames"] += 1
        (out/"quality_gate_audit.json").write_text(json.dumps(audit))
        self.assertFalse(V.verify_v2(out)["passed"])

    def test_metadata_stages_before_publication_and_never_overwrites(self):
        frame = self.frame("safe")
        with mock.patch("os.fsync", side_effect=OSError("disk fault")):
            with self.assertRaisesRegex(OSError,"disk fault"): self.build([frame])
        self.assertFalse((self.root/"out/summary.json").exists())
        out, _ = self.build([frame],name="good")
        before = (out/"summary.json").read_bytes()
        with self.assertRaises(FileExistsError): self.build([frame],name="good")
        self.assertEqual((out/"summary.json").read_bytes(),before)

    def native_hand(self,frame,delta=0):
        points=[[25,75]]+[[20-j,70-2*j] for j in range(4)]+[[22,65-3*j] for j in range(4)]
        points += [[25,65-3*j] for j in range(4)]+[[28,66-3*j] for j in range(4)]+[[31,68-3*j] for j in range(4)]
        for index in (2,3,4,6,7,8,10,11,12,14,15,16,18,19,20): points[index][0]+=delta
        frame["hand_raw_pose_usable"]={"hand_a":False,"hand_b":True}
        frame["hand_landmarks21"]={"hand_a":points,"hand_b":None}
        frame["hand_landmarks_source"]="mediapipe_native_crop"
        start,end=frame["hand_block_slices"]["hand_a"]
        frame["valid_keypoint_mask"][start:end]=[False]*21
        frame["effective_confidence"][start:end]=[0]*21
        self.save_pose(frame)

    def test_native_clear_hand_can_supply_motion_while_raw_block_is_masked(self):
        a,b=self.frame("native",0),self.frame("native",15)
        self.native_hand(a); self.native_hand(b,delta=2)
        try: out,summary=self.build([a,b])
        except ValueError as exc: self.fail(f"actual clear native hand must not depend on misleading raw DWPose: {exc}")
        pairs=self.rows(out/"pairs_train.jsonl")
        self.assertEqual(len(pairs),2)
        self.assertEqual(summary["strict_splits"]["train"]["frames"],2)
        self.assertEqual(pairs[0]["selection_reason"],["hand_a"])
        self.assertGreaterEqual(pairs[0]["hand_a_distance"],.1)
        self.assertTrue(V.verify_v2(out)["passed"])

    def test_native_landmarks_never_supply_fake_confidence_or_out_of_frame_points(self):
        frame=self.frame("bad_native")
        self.native_hand(frame)
        frame["hand_landmarks21"]["hand_a"][0]=[-1,20]
        with self.assertRaisesRegex(ValueError,"landmarks|native"):
            self.build([frame])

    def test_strict_manifest_tampering_is_rejected(self):
        out,_=self.build([self.frame("strict")])
        (out/"strict/manifests/train.jsonl").write_text("",encoding="utf-8")
        self.assertFalse(V.verify_v2(out)["passed"])

    def test_rgb_duplicates_are_grouped_without_arcface_identity_merging(self):
        a,b=self.frame("a"),self.frame("b")
        b["rgb_path"],b["rgb_sha256"]=a["rgb_path"],a["rgb_sha256"]
        out,_=self.build([a,b,self.frame("c"),self.frame("d")])
        membership={row["clip_id"]:s for s in ("train","val","test") for row in self.rows(out/f"manifests/{s}.jsonl")}
        self.assertEqual(membership["a"],membership["b"])
        self.assertEqual(len(set(membership.values())),3)
        self.assertTrue(V.verify_v2(out)["passed"])

    def test_pairs_do_not_cross_shots_and_strict_pairs_have_both_strict_ends(self):
        frames=[self.frame("mixed",0),self.frame("mixed",15,variant=3),self.frame("mixed",30,variant=2,hand_status="occluded")]
        out,_=self.build(frames)
        main=self.rows(out/"pairs_train.jsonl"); strict=self.rows(out/"strict/pairs_train.jsonl")
        self.assertGreater(len(main),len(strict)); self.assertEqual(len(strict),2)
        frames[1]["shot_id"]="different"
        frames[2]["shot_id"]="third"
        other,_=self.build(frames,name="other")
        self.assertEqual(self.rows(other/"pairs_train.jsonl"),[])

    def test_source_candidate_work_is_bounded_and_export_is_reproducible(self):
        frames=[self.frame("dense",15*i,variant=i%4) for i in range(20)]
        with mock.patch.object(V,"_motion",wraps=V._motion) as distance:
            out,_=self.build(frames,source_candidate_budget=5)
        self.assertLessEqual(distance.call_count,20*5)
        other,_=self.build(list(reversed(frames)),name="reordered",source_candidate_budget=5)
        self.assertEqual((out/"pairs_train.jsonl").read_bytes(),(other/"pairs_train.jsonl").read_bytes())

    def test_png_corruption_is_reported_and_non_main_candidates_are_skipped(self):
        good,bad=self.frame("good"),self.frame("blur",hand_status="visible_blurry")
        out,summary=self.build([good,bad])
        self.assertEqual(summary["skipped_non_main_frames"],1)
        Path(good["rgb_path"]).write_bytes(b"not PNG")
        report=V.verify_v2(out)
        self.assertFalse(report["passed"])
        self.assertTrue(any("PNG" in error for error in report["errors"]))

    def make_small_clear_hand(self,frame,delta=0):
        self.native_hand(frame,delta)
        frame["quality"]["hands"]["hand_a"]["usable"]=False
        frame["hand_a_usable"]=False
        frame["quality"]["strict_subset"]=False
        frame["loss_mask"]["hand_a"]=0
        frame["quality"]["hands"]["hand_a"]["evidence"]={"reason":"clear pixels; below strict 48x24 supervision budget"}
        self.save_pose(frame)

    def test_small_visible_clear_native_hand_is_main_non_strict_without_hand_supervision(self):
        a,b=self.frame("small",0),self.frame("small",15,variant=3)
        self.make_small_clear_hand(a); self.make_small_clear_hand(b,delta=4)
        try: out,summary=self.build([a,b])
        except ValueError as exc: self.fail(f"clear small hands must remain in main without fine-detail supervision: {exc}")
        self.assertEqual(summary["splits"]["train"]["frames"],2)
        self.assertEqual(summary["strict_splits"]["train"]["frames"],0)
        pairs=self.rows(out/"pairs_train.jsonl")
        self.assertTrue(pairs)
        self.assertTrue(all(pair["hand_a_distance"] is None for pair in pairs))
        self.assertTrue(all(pair["target_loss_mask"]["hand_a"]==0 for pair in pairs))
        self.assertTrue(V.verify_v2(out)["passed"])

    def test_body_loss_is_derived_from_trusted_body_point_count(self):
        frame=self.frame("body_mask")
        frame["quality"]["body"]={"trusted_inframe_body_points":5}
        frame["loss_mask"]["body"]=0
        try: out,_=self.build([frame])
        except ValueError as exc: self.fail(f"body loss must be disabled for fewer than 6 trusted body points: {exc}")
        self.assertTrue(V.verify_v2(out)["passed"])
        frame["loss_mask"]["body"]=1
        with self.assertRaisesRegex(ValueError,"loss_mask|body"):
            self.build([frame],name="forged_body")

    def test_occluded_hand_cannot_claim_usable_true(self):
        frame=self.frame("fake_usable",hand_status="occluded")
        frame["quality"]["hands"]["hand_a"]["usable"]=True
        frame["hand_a_usable"]=True
        with self.assertRaisesRegex(ValueError,"usable|status"):
            self.build([frame])

    def test_unapproved_valid_stratum_can_be_deferred_without_entering_main(self):
        good,pending=self.frame("good"),self.frame("pending")
        pending["quality"]["audit_stratum"]="rare"
        try: out,summary=self.build([good,pending],defer_unapproved_strata=True)
        except TypeError as exc: self.fail(f"defer interface is missing: {exc}")
        self.assertEqual(summary["deferred_by_stratum"],{"rare":1})
        self.assertEqual(summary["deferred_frames"],1)
        self.assertEqual(sum(v["frames"] for v in summary["splits"].values()),1)
        self.assertEqual(self.rows(out/"deferred_frames.jsonl")[0]["frame_id"],pending["frame_id"])
        self.assertTrue(V.verify_v2(out)["passed"])

    def test_defer_never_hides_invalid_derived_fields(self):
        pending=self.frame("forged_pending")
        pending["quality"]["audit_stratum"]="rare"
        pending["valid_keypoint_mask"][0]=False
        try:
            with self.assertRaisesRegex(ValueError,"valid_keypoint_mask"):
                self.build([pending],defer_unapproved_strata=True)
        except TypeError as exc: self.fail(f"defer interface is missing: {exc}")

    def test_verify_rejects_deferred_count_or_approval_tampering(self):
        pending=self.frame("pending")
        pending["quality"]["audit_stratum"]="rare"
        try: out,summary=self.build([self.frame("good"),pending],defer_unapproved_strata=True)
        except TypeError as exc: self.fail(f"defer interface is missing: {exc}")
        path=out/"deferred_frames.jsonl"
        row=self.rows(path)[0]
        row["quality"]["audit_stratum"]="clear"
        path.write_text(json.dumps(row)+"\n",encoding="utf-8")
        self.assertFalse(V.verify_v2(out)["passed"])
        row["quality"]["audit_stratum"]="rare"
        path.write_text(json.dumps(row)+"\n",encoding="utf-8")
        summary["deferred_frames"]=2
        summary["deferred_by_stratum"]={"rare":2}
        (out/"summary.json").write_text(json.dumps(summary),encoding="utf-8")
        report=V.verify_v2(out)
        self.assertFalse(report["passed"])
        self.assertTrue(any("deferred records count" in error for error in report["errors"]))


if __name__ == "__main__": unittest.main()
