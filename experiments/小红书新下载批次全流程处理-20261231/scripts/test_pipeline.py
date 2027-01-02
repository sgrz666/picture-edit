#!/usr/bin/env python3
"""Offline unit tests for the SDPose XHS feature-extraction, pair-mining, and review pipeline.

Runs on Windows or Linux without GPU or external model weights using synthetic images
and mocked feature caches.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_review_sheets as BRS  # noqa: E402
import extract_features as EF  # noqa: E402
import mine_pairs as MP  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic helpers
# ---------------------------------------------------------------------------

COCO17_FROM_GEOMETRY134 = (0, 16, 14, 17, 15, 5, 2, 6, 3, 7, 4, 11, 8, 12, 9, 13, 10)


class FakeSDPose:
    """Minimal pure-numpy mirror of ``src.evaluation.sdpose`` coco17/valid_joints."""

    DEFAULT_SCORE_THRESHOLD = 0.30

    @staticmethod
    def coco17(person: dict) -> tuple[np.ndarray, np.ndarray]:
        slots = list(COCO17_FROM_GEOMETRY134)
        return np.asarray(person["points"])[slots], np.asarray(person["scores"])[slots]

    @staticmethod
    def valid_joints(points: np.ndarray, scores: np.ndarray, width: int, height: int) -> np.ndarray:
        return (
            np.isfinite(scores)
            & (scores >= FakeSDPose.DEFAULT_SCORE_THRESHOLD)
            & np.isfinite(points).all(1)
            & (points >= 0).all(1)
            & (points < [width, height]).all(1)
        )


def make_geometry134_person(
    *,
    cx: float = 400.0,
    cy: float = 500.0,
    arm_dx: float = 0.0,
    score: float = 0.35,
    head_score: float | None = None,
) -> dict:
    """Create a 134-slot geometry-order person whose COCO-17 torso & limbs are well-formed."""
    pts17 = np.array(
        [
            [cx, cy - 180],          # 0 nose
            [cx - 15, cy - 190],     # 1 L_eye
            [cx + 15, cy - 190],     # 2 R_eye
            [cx - 30, cy - 185],     # 3 L_ear
            [cx + 30, cy - 185],     # 4 R_ear
            [cx - 60, cy - 100],     # 5 L_shoulder
            [cx + 60, cy - 100],     # 6 R_shoulder
            [cx - 95 - arm_dx, cy - 20],   # 7 L_elbow
            [cx + 95 + arm_dx, cy - 20],   # 8 R_elbow
            [cx - 120 - arm_dx, cy + 50],  # 9 L_wrist
            [cx + 120 + arm_dx, cy + 50],  # 10 R_wrist
            [cx - 45, cy + 50],      # 11 L_hip
            [cx + 45, cy + 50],      # 12 R_hip
            [cx - 50, cy + 170],     # 13 L_knee
            [cx + 50, cy + 170],     # 14 R_knee
            [cx - 55, cy + 290],     # 15 L_ankle
            [cx + 55, cy + 290],     # 16 R_ankle
        ],
        dtype=np.float64,
    )
    sc17 = np.full((17,), score, dtype=np.float64)
    if head_score is not None:
        sc17[:5] = head_score

    pts134 = np.zeros((134, 2), dtype=np.float64)
    sc134 = np.zeros((134,), dtype=np.float64)
    for coco_i, geom_slot in enumerate(COCO17_FROM_GEOMETRY134):
        pts134[geom_slot] = pts17[coco_i]
        sc134[geom_slot] = sc17[coco_i]
    return {"points": pts134, "scores": sc134}


def make_coco17_kp(arm_dx: float = 0.0, cx: float = 400.0, cy: float = 500.0) -> np.ndarray:
    """Create a (17, 3) COCO-17 array with boolean 1.0 visibility in col 2."""
    person = make_geometry134_person(cx=cx, cy=cy, arm_dx=arm_dx, score=0.35)
    kp = EF.pose_array_single(FakeSDPose, person, 900, 1200)
    assert kp is not None
    return kp[0]


def make_unit_vec(dim: int, idx_weights: dict[int, float]) -> np.ndarray:
    v = np.zeros((dim,), dtype=np.float32)
    for i, w in idx_weights.items():
        v[i] = w
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def make_hist(peak_h: int, peak_s: int) -> np.ndarray:
    h = np.zeros((32, 32), dtype=np.float32)
    h[peak_h, peak_s] = 1.0
    return h


def make_mask256(x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    m = np.zeros((256, 256), dtype=np.uint8)
    m[y0:y1, x0:x1] = 1
    return m


def make_distinct_small(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)


def save_synthetic_jpg(path: Path, size: tuple[int, int], color: tuple[int, int, int]) -> tuple[str, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :] = color
    # Add mild texture so JPEG is non-trivial
    arr[::8, ::8] = (255 - color[0], 255 - color[1], 255 - color[2])
    Image.fromarray(arr).save(path, format="JPEG", quality=90)
    raw = path.read_bytes()
    return hashlib.sha256(raw).hexdigest(), len(raw)


# ---------------------------------------------------------------------------
# Unit tests: pure image/mask/face/pose helpers
# ---------------------------------------------------------------------------

class TestPureHelpers(unittest.TestCase):
    def test_is_ui_screenshot(self) -> None:
        clean = np.full((800, 600, 3), 120, dtype=np.uint8)
        self.assertFalse(EF.is_ui_screenshot(clean))

        white_bar = clean.copy()
        white_bar[:48, :, :] = 254
        self.assertTrue(EF.is_ui_screenshot(white_bar))

        tall_dark = np.full((2000, 1000, 3), 120, dtype=np.uint8)
        tall_dark[:120, :, :] = 10
        self.assertTrue(EF.is_ui_screenshot(tall_dark))

        # Non-tall image with dark top is NOT a phone screenshot
        normal_dark = np.full((800, 600, 3), 120, dtype=np.uint8)
        normal_dark[:48, :, :] = 10
        self.assertFalse(EF.is_ui_screenshot(normal_dark))

    def test_sdpose_boolean_col2_with_score_035(self) -> None:
        # Raw SDPose score 0.35 (>= 0.30, < 0.50) MUST be valid and usable by pose_vec / pose_diff!
        p_a = make_geometry134_person(arm_dx=0.0, score=0.35)
        p_b = make_geometry134_person(arm_dx=60.0, score=0.35)
        kp_a = EF.pose_array_single(FakeSDPose, p_a, 900, 1200)
        kp_b = EF.pose_array_single(FakeSDPose, p_b, 900, 1200)
        self.assertIsNotNone(kp_a)
        self.assertIsNotNone(kp_b)
        assert kp_a is not None and kp_b is not None
        self.assertEqual(kp_a.shape, (1, 17, 3))
        # Col 2 is strictly 1.0 (boolean validity), NOT raw 0.35
        self.assertTrue(np.all(kp_a[0, :, 2] == 1.0))

        self.assertAlmostEqual(EF.pose_diff(kp_a[0], kp_a[0]), 0.0, places=6)
        diff = EF.pose_diff(kp_a[0], kp_b[0])
        self.assertIsNotNone(diff)
        assert diff is not None
        self.assertGreater(diff, 0.10)

        # Raw score 0.25 (< 0.30) must fail valid_joints -> no head -> None
        p_low = make_geometry134_person(arm_dx=0.0, score=0.25)
        self.assertIsNone(EF.pose_array_single(FakeSDPose, p_low, 900, 1200))

        # Valid torso at 0.35 but missing head (<0.30) -> returns None
        p_nohead = make_geometry134_person(arm_dx=0.0, score=0.35, head_score=0.20)
        self.assertIsNone(EF.pose_array_single(FakeSDPose, p_nohead, 900, 1200))

    def test_pose_array_dual_face_matching(self) -> None:
        left_p = make_geometry134_person(cx=250.0, cy=500.0, arm_dx=0.0, score=0.35)
        right_p = make_geometry134_person(cx=650.0, cy=500.0, arm_dx=40.0, score=0.35)
        # Provide people in reversed order relative to face_centers [left, right]
        face_centers = [np.array([250.0, 320.0]), np.array([650.0, 320.0])]
        kps = EF.pose_array_dual(FakeSDPose, [right_p, left_p], face_centers, 900, 1200)
        self.assertIsNotNone(kps)
        assert kps is not None
        self.assertEqual(kps.shape, (2, 17, 3))
        # Person 0 must now be the left person (nose x ~ 250), person 1 right (nose x ~ 650)
        self.assertAlmostEqual(float(kps[0, 0, 0]), 250.0, places=2)
        self.assertAlmostEqual(float(kps[1, 0, 0]), 650.0, places=2)
        self.assertTrue(np.all(kps[:, :, 2] == 1.0))

    def test_match_two_faces(self) -> None:
        e0 = make_unit_vec(8, {0: 1.0})
        e1 = make_unit_vec(8, {1: 1.0})
        # Swapped in b
        fmin, fmean, perm = EF.match_two_faces(np.stack([e0, e1]), np.stack([e1, e0]))
        self.assertEqual(perm, (1, 0))
        self.assertAlmostEqual(fmin, 1.0, places=5)
        self.assertAlmostEqual(fmean, 1.0, places=5)

        # Direct order in b
        fmin2, fmean2, perm2 = EF.match_two_faces(np.stack([e0, e1]), np.stack([e0, e1]))
        self.assertEqual(perm2, (0, 1))
        self.assertAlmostEqual(fmin2, 1.0, places=5)

    def test_hist_and_mask_iou(self) -> None:
        red = np.zeros((100, 100, 3), dtype=np.uint8)
        red[:, :, 0] = 220
        red[:, :, 1] = 30
        red[:, :, 2] = 30
        blue = np.zeros((100, 100, 3), dtype=np.uint8)
        blue[:, :, 0] = 30
        blue[:, :, 1] = 30
        blue[:, :, 2] = 220
        mask = np.ones((100, 100), dtype=bool)

        h_red = EF.hsv_hist_from_mask(red, mask)
        h_blue = EF.hsv_hist_from_mask(blue, mask)
        self.assertAlmostEqual(EF.hist_similarity(h_red, h_red), 1.0, places=5)
        self.assertAlmostEqual(EF.hist_similarity(h_red, h_blue), 0.0, places=5)

        tiny_mask = np.zeros((100, 100), dtype=bool)
        tiny_mask[:5, :5] = True  # 25 < 64 px
        self.assertEqual(float(EF.hsv_hist_from_mask(red, tiny_mask).sum()), 0.0)

        m1 = make_mask256(0, 0, 128, 128)
        m2 = make_mask256(64, 0, 192, 128)
        self.assertAlmostEqual(EF.mask_iou(m1, m1), 1.0, places=5)
        self.assertAlmostEqual(EF.mask_iou(m1, m2), 1.0 / 3.0, places=4)
        m3 = make_mask256(128, 128, 256, 256)
        self.assertAlmostEqual(EF.mask_iou(m1, m3), 0.0, places=5)

    def test_extract_one_classification_with_mock_models(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_path = root / "n1_01.jpg"
            sha, nbytes = save_synthetic_jpg(img_path, (800, 1000), (110, 140, 170))
            row = {"rel": "n1/n1_01.jpg", "abs_path": str(img_path), "sha": sha, "bytes": nbytes}

            class MockModels:
                sdpose = FakeSDPose

                def __init__(self, faces, people, raw_n):
                    self._faces = faces
                    self._people = people
                    self._raw_n = raw_n

                def detect_faces(self, bgr):
                    return self._faces

                def score_people(self, bgr):
                    return self._people, self._raw_n

                def person_mask(self, pil, work=520):
                    w, h = pil.size
                    m = np.zeros((h, w), dtype=bool)
                    m[200:800, 200:600] = True
                    return m

                def bg_embedding(self, bg_pil, bg_mask_small, grid=16):
                    return make_unit_vec(384, {0: 1.0})

            face1 = SimpleNamespace(
                det_score=0.82,
                bbox=np.array([350.0, 280.0, 450.0, 380.0], dtype=np.float32),
                normed_embedding=make_unit_vec(512, {0: 1.0}),
            )
            person1 = make_geometry134_person(cx=400.0, cy=500.0, score=0.35)

            # ok_single
            out_s = EF.extract_one(row, MockModels([face1], [person1], 1))
            self.assertEqual(out_s["status"], "ok_single")
            self.assertEqual(out_s["mode"], "single")
            self.assertEqual(out_s["kps"].shape, (1, 17, 3))
            self.assertEqual(out_s["embs"].shape, (1, 512))
            self.assertEqual(out_s["faces_ge65"], 1)

            # 0 faces -> face_count (never runs heavy pose/seg)
            out_0 = EF.extract_one(row, MockModels([], [], 0))
            self.assertEqual(out_0["status"], "face_count")

            # 1 face but 2 YOLO people -> person_count
            out_pc = EF.extract_one(row, MockModels([face1], [person1, person1], 2))
            self.assertEqual(out_pc["status"], "person_count")

            # SHA mismatch aborts
            bad_row = dict(row, sha="0" * 64)
            with self.assertRaises(RuntimeError):
                EF.extract_one(bad_row, MockModels([face1], [person1], 1))


# ---------------------------------------------------------------------------
# Unit tests: dedup, single/dual gating, formal exclusion, full mining
# ---------------------------------------------------------------------------

class TestMiningAndGating(unittest.TestCase):
    def test_near_duplicate_dedup_mad_lt_3(self) -> None:
        base = np.full((16, 16, 3), 100, dtype=np.uint8)
        near = np.full((16, 16, 3), 102, dtype=np.uint8)  # MAD vs base = 2.0 < 3.0
        far = np.full((16, 16, 3), 105, dtype=np.uint8)   # MAD vs near = 3.0 (not < 3.0)
        recs = [
            {"rel": "b/low.jpg", "width": 640, "height": 800, "small": base, "extract_status": "ok_single", "final_status": "ok_single", "duplicate_of": None},
            {"rel": "a/high.jpg", "width": 1080, "height": 1440, "small": near, "extract_status": "ok_single", "final_status": "ok_single", "duplicate_of": None},
            {"rel": "c/tie_b.jpg", "width": 1080, "height": 1440, "small": base, "extract_status": "ok_single", "final_status": "ok_single", "duplicate_of": None},
            {"rel": "d/far.jpg", "width": 800, "height": 1000, "small": far, "extract_status": "ok_single", "final_status": "ok_single", "duplicate_of": None},
            {"rel": "e/ui.jpg", "width": 1080, "height": 1440, "small": base, "extract_status": "small_or_ui", "final_status": "small_or_ui", "duplicate_of": None},
        ]
        kept = MP.dedup_records(recs)
        kept_rels = [r["rel"] for r in kept]
        self.assertEqual(kept_rels, ["a/high.jpg", "d/far.jpg"])
        by_rel = {r["rel"]: r for r in recs}
        self.assertEqual(by_rel["b/low.jpg"]["final_status"], "duplicate")
        self.assertEqual(by_rel["b/low.jpg"]["duplicate_of"], "a/high.jpg")
        self.assertEqual(by_rel["c/tie_b.jpg"]["final_status"], "duplicate")
        self.assertEqual(by_rel["e/ui.jpg"]["final_status"], "small_or_ui")

    def test_single_and_dual_tier_edge_cases_including_l1_zero(self) -> None:
        # l1_bg == 0.0 MUST PASS Single SFT and Single RL!
        base = {
            "bg_sim": 0.90,
            "l1_bg": 0.0,
            "person_col_sim": 0.60,
            "face_sim": 0.55,
            "pfrac_ratio": 1.10,
            "mask_pose": 0.35,
            "center_dist": 0.10,
            "min_dim": 800,
            "min_lap": 150.0,
        }
        in_sft, leg_sft, in_rl, in_union = MP.evaluate_single_tiers(base)
        self.assertEqual((in_sft, leg_sft, in_rl, in_union), (True, True, True, True))

        # SFT-only (mask_pose > 0.60) still belongs to RL-union!
        sft_only = dict(base, mask_pose=0.68, center_dist=0.28)
        self.assertEqual(MP.evaluate_single_tiers(sft_only), (True, True, False, True))

        # Legacy SFT diagnostic (0.825 / 27.0 / 0.51): NOT formal SFT, passes legacy diagnostic & RL
        legacy = dict(base, bg_sim=0.825, l1_bg=27.0, person_col_sim=0.51)
        self.assertEqual(MP.evaluate_single_tiers(legacy), (False, True, True, True))

        # RL-only (bg=0.60, l1=40, min_dim=640, min_lap=85)
        rl_only = dict(base, bg_sim=0.60, l1_bg=40.0, person_col_sim=0.50, face_sim=0.43, min_dim=640, min_lap=85.0)
        self.assertEqual(MP.evaluate_single_tiers(rl_only), (False, False, True, True))

        # Dual l1_bg == 0.0 MUST PASS Dual SFT and Dual RL
        d_sft = {"face_min": 0.55, "face_mean": 0.60, "bg_sim": 0.88, "l1_bg": 0.0, "person_col_sim": 0.55, "min_lap": 120.0}
        self.assertEqual(MP.evaluate_dual_tiers(d_sft), (True, True, True))

        d_rl = {"face_min": 0.40, "face_mean": 0.45, "bg_sim": 0.60, "l1_bg": 40.0, "person_col_sim": 0.50, "min_lap": 85.0}
        self.assertEqual(MP.evaluate_dual_tiers(d_rl), (False, True, True))

    def _build_synthetic_extraction(self, root: Path) -> tuple[Path, Path, Path, dict[str, str]]:
        """Create synthetic manifest, 2 shards, and content-addressed .npz cache files."""
        imgs_dir = root / "images"
        cache_dir = root / "cache"
        feat_dir = root / "features"
        feat_dir.mkdir(parents=True, exist_ok=True)

        meta = {"schema": EF.FEATURE_SCHEMA, "pose_backend": "sdpose", "test": True}
        model_sha = EF.canonical_signature(meta)

        # Shared helpers for deterministic synthetic feature dicts
        bg_same = make_unit_vec(384, {0: 1.0})
        bg_rl = make_unit_vec(384, {0: 0.65, 1: 0.76})  # dot with bg_same = 0.65
        lab_a = np.full((32, 32, 3), 100.0, dtype=np.float32)
        lab_rl = np.full((32, 32, 3), 130.0, dtype=np.float32)  # L1 = 30.0 (<=45, >26)
        hist_same = make_hist(5, 10)
        e_id1 = make_unit_vec(512, {0: 1.0})
        e_id2 = make_unit_vec(512, {1: 1.0})
        e_id1_rl = make_unit_vec(512, {0: 0.45, 2: 0.893})  # dot with e_id1 = 0.45

        specs = [
            # Single note S1: S1_a + S1_b -> Single SFT+RL (l1_bg == 0.0!)
            #                 S1_a + S1_c -> Single SFT-only (mask_pose > 0.60, center_dist > 0.22)
            #                 S1_a + S1_d -> Single RL-only (bg=0.65, l1=30, face=0.45, min_dim=640, lap=85)
            ("b1", "note_s1_aaaaaaaa", "S1_a.jpg", (800, 1000), {
                "status": "ok_single", "mode": "single", "faces": 1, "faces_ge50": 1, "faces_ge55": 1, "faces_ge65": 1,
                "raw_persons_detected": 1, "fg_persons_detected": 1,
                "face_scores": np.array([0.85], np.float32), "embs": e_id1[None, :],
                "kps": make_coco17_kp(arm_dx=0.0)[None, :, :], "lap": 150.0, "person_frac": 0.25,
                "center": np.array([0.50, 0.50], np.float32), "bg": bg_same, "bg_hist": hist_same,
                "person_hist": hist_same, "lab32": lab_a, "mask": make_mask256(60, 40, 180, 220),
            }),
            ("b1", "note_s1_aaaaaaaa", "S1_b.jpg", (800, 1000), {
                "status": "ok_single", "mode": "single", "faces": 1, "faces_ge50": 1, "faces_ge55": 1, "faces_ge65": 1,
                "raw_persons_detected": 1, "fg_persons_detected": 1,
                "face_scores": np.array([0.82], np.float32), "embs": e_id1[None, :],
                "kps": make_coco17_kp(arm_dx=120.0)[None, :, :], "lap": 140.0, "person_frac": 0.26,
                "center": np.array([0.55, 0.50], np.float32), "bg": bg_same, "bg_hist": hist_same,
                "person_hist": hist_same, "lab32": lab_a, "mask": make_mask256(95, 40, 215, 220),
            }),
            ("b1", "note_s1_aaaaaaaa", "S1_c.jpg", (800, 1000), {
                "status": "ok_single", "mode": "single", "faces": 1, "faces_ge50": 1, "faces_ge55": 1, "faces_ge65": 1,
                "raw_persons_detected": 1, "fg_persons_detected": 1,
                "face_scores": np.array([0.80], np.float32), "embs": e_id1[None, :],
                "kps": make_coco17_kp(arm_dx=-110.0)[None, :, :], "lap": 135.0, "person_frac": 0.25,
                "center": np.array([0.80, 0.50], np.float32), "bg": bg_same, "bg_hist": hist_same,
                "person_hist": hist_same, "lab32": lab_a, "mask": make_mask256(165, 40, 255, 220),
            }),
            ("b1", "note_s1_aaaaaaaa", "S1_d.jpg", (640, 800), {
                "status": "ok_single", "mode": "single", "faces": 1, "faces_ge50": 1, "faces_ge55": 1, "faces_ge65": 1,
                "raw_persons_detected": 1, "fg_persons_detected": 1,
                "face_scores": np.array([0.78], np.float32), "embs": e_id1_rl[None, :],
                "kps": make_coco17_kp(arm_dx=150.0)[None, :, :], "lap": 88.0, "person_frac": 0.26,
                "center": np.array([0.56, 0.50], np.float32), "bg": bg_rl, "bg_hist": hist_same,
                "person_hist": hist_same, "lab32": lab_rl, "mask": make_mask256(100, 40, 220, 220),
            }),
            # Single note S2 (same identity as S1_a, different note -> MUST NOT pair with S1!)
            ("b1", "note_s2_bbbbbbbb", "S2_a.jpg", (800, 1000), {
                "status": "ok_single", "mode": "single", "faces": 1, "faces_ge50": 1, "faces_ge55": 1, "faces_ge65": 1,
                "raw_persons_detected": 1, "fg_persons_detected": 1,
                "face_scores": np.array([0.85], np.float32), "embs": e_id1[None, :],
                "kps": make_coco17_kp(arm_dx=120.0)[None, :, :], "lap": 150.0, "person_frac": 0.25,
                "center": np.array([0.55, 0.50], np.float32), "bg": bg_same, "bg_hist": hist_same,
                "person_hist": hist_same, "lab32": lab_a, "mask": make_mask256(95, 40, 215, 220),
            }),
            # Dual note D1 + Dual note D2 (intra-note SFT AND cross-note RL!)
            ("b2", "note_d1_cccccccc", "D1_a.jpg", (900, 1200), {
                "status": "ok_dual", "mode": "dual", "faces": 2, "faces_ge50": 2, "faces_ge55": 2, "faces_ge65": 2,
                "raw_persons_detected": 2, "fg_persons_detected": 2,
                "face_scores": np.array([0.80, 0.78], np.float32), "embs": np.stack([e_id1, e_id2]),
                "kps": np.stack([make_coco17_kp(arm_dx=0.0, cx=250.0), make_coco17_kp(arm_dx=0.0, cx=650.0)]),
                "lap": 150.0, "person_frac": 0.35, "center": np.array([0.50, 0.50], np.float32),
                "bg": bg_same, "bg_hist": hist_same, "person_hist": hist_same, "lab32": lab_a,
                "mask": make_mask256(30, 40, 210, 230),
            }),
            ("b2", "note_d1_cccccccc", "D1_b.jpg", (900, 1200), {
                "status": "ok_dual", "mode": "dual", "faces": 2, "faces_ge50": 2, "faces_ge55": 2, "faces_ge65": 2,
                "raw_persons_detected": 2, "fg_persons_detected": 2,
                "face_scores": np.array([0.79, 0.77], np.float32), "embs": np.stack([e_id2, e_id1]),  # swapped order!
                "kps": np.stack([make_coco17_kp(arm_dx=130.0, cx=650.0), make_coco17_kp(arm_dx=-110.0, cx=250.0)]),
                "lap": 130.0, "person_frac": 0.36, "center": np.array([0.53, 0.50], np.float32),
                "bg": bg_same, "bg_hist": hist_same, "person_hist": hist_same, "lab32": lab_a,
                "mask": make_mask256(70, 40, 245, 230),
            }),
            ("b2", "note_d2_dddddddd", "D2_a.jpg", (900, 1200), {
                "status": "ok_dual", "mode": "dual", "faces": 2, "faces_ge50": 2, "faces_ge55": 2, "faces_ge65": 2,
                "raw_persons_detected": 2, "fg_persons_detected": 2,
                "face_scores": np.array([0.70, 0.68], np.float32), "embs": np.stack([e_id1_rl, e_id2]),
                "kps": np.stack([make_coco17_kp(arm_dx=160.0, cx=250.0), make_coco17_kp(arm_dx=140.0, cx=650.0)]),
                "lap": 90.0, "person_frac": 0.37, "center": np.array([0.55, 0.50], np.float32),
                "bg": bg_rl, "bg_hist": hist_same, "person_hist": hist_same, "lab32": lab_rl,
                "mask": make_mask256(80, 40, 250, 230),
            }),
            # Rejected small_or_ui image to test 100% disposition accounting
            ("b2", "note_ui_eeeeeeee", "UI_1.jpg", (200, 200), {
                "status": "small_or_ui", "mode": "none",
            }),
        ]

        manifest_images = []
        shas_by_name: dict[str, str] = {}
        cache_shas: dict[str, str] = {}
        for idx, (batch, note_id, fname, size, feat_payload) in enumerate(specs, 1):
            img_path = imgs_dir / batch / note_id / fname
            color = ((idx * 37) % 230 + 10, (idx * 67) % 230 + 10, (idx * 97) % 230 + 10)
            sha, nbytes = save_synthetic_jpg(img_path, size, color)
            rel = f"{batch}/{note_id}/{fname}"
            shas_by_name[fname] = sha
            manifest_images.append(
                {
                    "batch": batch,
                    "note_id": note_id,
                    "rel": rel,
                    "abs_path": str(img_path),
                    "sha": sha,
                    "width": size[0],
                    "height": size[1],
                    "bytes": nbytes,
                }
            )
            full_feat = dict(feat_payload, width=size[0], height=size[1], small=make_distinct_small(idx * 101))
            cache_file = cache_dir / model_sha / f"{sha}.npz"
            EF.save_feature_atomic(cache_file, image_sha=sha, model_sha=model_sha, result=full_feat, rank=0)
            cache_shas[sha] = EF.sha256_file(cache_file)

        input_sha = EF.canonical_signature(manifest_images)
        manifest_path = root / "manifest.json"
        EF.write_json_atomic(manifest_path, {"input_sha": input_sha, "images": manifest_images})

        # Write 2 shards
        world = 2
        for rank in range(world):
            EF.write_json_atomic(feat_dir / f"models-{rank}.json", meta)
            shard_rows = manifest_images[rank::world]
            jsonl_path = feat_dir / f"features-{rank}.jsonl"
            with jsonl_path.open("w", encoding="utf-8", newline="\n") as f:
                for r in shard_rows:
                    f.write(json.dumps({"key": r["sha"], "sha": cache_shas[r["sha"]], "status": "ok"}) + "\n")
            EF.write_json_atomic(
                feat_dir / f"done-{rank}.json",
                {
                    "rank": rank,
                    "world": world,
                    "count": len(shard_rows),
                    "hits": 0,
                    "model_sha": model_sha,
                    "input_sha": input_sha,
                    "features_jsonl_sha": EF.sha256_file(jsonl_path),
                },
            )
        return manifest_path, feat_dir, cache_dir, shas_by_name

    def test_end_to_end_mining_and_formal_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            manifest_path, feat_dir, cache_dir, shas = self._build_synthetic_extraction(root)

            # First run without formal datasets
            out_dir = root / "mined_all"
            summary = MP.run_mining(
                manifest_path=manifest_path,
                features_dir=feat_dir,
                cache_dir=cache_dir,
                out_dir=out_dir,
                formal_datasets_dir=None,
            )
            # Refuses overwrite if out_dir exists
            with self.assertRaises(FileExistsError):
                MP.run_mining(
                    manifest_path=manifest_path,
                    features_dir=feat_dir,
                    cache_dir=cache_dir,
                    out_dir=out_dir,
                )

            # Check single pairs: S1_a+S1_b (sft+rl), S1_a+S1_c (sft-only), S1_a+S1_d (rl-only),
            # plus S1_b+S1_c (sft-only) / S1_b+S1_d (rl-only) depending on pose_diff; S2 MUST NOT pair!
            s_all = EF.load_json(out_dir / "single/all/pairs_manifest.json")["pairs"]
            s_sft = EF.load_json(out_dir / "single/sft/pairs_manifest.json")["pairs"]
            s_rl = EF.load_json(out_dir / "single/rl/pairs_manifest.json")["pairs"]
            s_rl_u = EF.load_json(out_dir / "single/rl_union/pairs_manifest.json")["pairs"]
            self.assertEqual(len(s_rl_u), len(s_all))
            # Verify no pair contains S2_a
            self.assertTrue(all(shas["S2_a.jpg"] not in (p["sha_a"], p["sha_b"]) for p in s_all))
            # Verify S1_a + S1_b passed strict SFT with l1_bg == 0.0
            ab = [p for p in s_sft if {p["sha_a"], p["sha_b"]} == {shas["S1_a.jpg"], shas["S1_b.jpg"]}]
            self.assertEqual(len(ab), 1)
            self.assertEqual(ab[0]["l1_bg"], 0.0)
            self.assertEqual(ab[0]["tiers"], ["sft", "rl"])
            # Verify S1_a + S1_c is SFT-only (in sft & rl_union, NOT in strict rl)
            ac_sft = [p for p in s_sft if {p["sha_a"], p["sha_b"]} == {shas["S1_a.jpg"], shas["S1_c.jpg"]}]
            ac_rl = [p for p in s_rl if {p["sha_a"], p["sha_b"]} == {shas["S1_a.jpg"], shas["S1_c.jpg"]}]
            ac_u = [p for p in s_rl_u if {p["sha_a"], p["sha_b"]} == {shas["S1_a.jpg"], shas["S1_c.jpg"]}]
            self.assertEqual(len(ac_sft), 1)
            self.assertEqual(len(ac_rl), 0)
            self.assertEqual(len(ac_u), 1)
            self.assertEqual(ac_sft[0]["tiers"], ["sft"])
            # Verify S1_a + S1_d is RL-only
            ad_rl = [p for p in s_rl if {p["sha_a"], p["sha_b"]} == {shas["S1_a.jpg"], shas["S1_d.jpg"]}]
            self.assertEqual(len(ad_rl), 1)
            self.assertEqual(ad_rl[0]["tiers"], ["rl"])

            # Check dual pairs: D1_a+D1_b (intra-note SFT+RL), D1_a+D2_a (cross-note RL-only)
            d_sft = EF.load_json(out_dir / "dual/sft/pairs_manifest.json")["pairs"]
            d_rl = EF.load_json(out_dir / "dual/rl/pairs_manifest.json")["pairs"]
            d_ab = [p for p in d_sft if {p["sha_a"], p["sha_b"]} == {shas["D1_a.jpg"], shas["D1_b.jpg"]}]
            self.assertEqual(len(d_ab), 1)
            self.assertEqual(d_ab[0]["perm"], [1, 0])
            self.assertFalse(d_ab[0]["cross_note"])
            d_cross = [p for p in d_rl if {p["sha_a"], p["sha_b"]} == {shas["D1_a.jpg"], shas["D2_a.jpg"]}]
            self.assertEqual(len(d_cross), 1)
            self.assertTrue(d_cross[0]["cross_note"])
            self.assertEqual(d_cross[0]["tiers"], ["rl"])

            # 100% image disposition accounting
            disp = EF.load_json(out_dir / "image_disposition.json")["images"]
            self.assertEqual(len(disp), 9)
            self.assertEqual(summary["images"]["total"], 9)

            # Now build a mock formal datasets dir containing reversed (S1_b, S1_a) and reversed (D1_b, D1_a)
            formal_root = root / "formal_datasets"
            for ds_name, pair_shas in (
                ("xiaohongshu(single-rl)", [(shas["S1_b.jpg"], shas["S1_a.jpg"])]),
                ("xiaohongshu(single-sft)", []),
                ("xiaohongshu(two)", [(shas["D1_b.jpg"], shas["D1_a.jpg"])]),
                ("xiaohognshu(two-rl)", []),
            ):
                (formal_root / ds_name / "frames").mkdir(parents=True, exist_ok=True)
                (formal_root / ds_name / "pairs").mkdir(parents=True, exist_ok=True)
                frames_lines = []
                pairs_lines = []
                for pi, (sa, sb) in enumerate(pair_shas):
                    fa, fb = f"f_{pi}_a", f"f_{pi}_b"
                    frames_lines.append(json.dumps({"frame_id": fa, "rgb_sha256": sa}))
                    frames_lines.append(json.dumps({"frame_id": fb, "rgb_sha256": sb}))
                    pairs_lines.append(json.dumps({"source_frame_id": fa, "target_frame_id": fb}))
                (formal_root / ds_name / "frames/frames.jsonl").write_text("\n".join(frames_lines) + "\n", encoding="utf-8")
                (formal_root / ds_name / "pairs/pairs.jsonl").write_text("\n".join(pairs_lines) + "\n", encoding="utf-8")

            out_excl = root / "mined_excl"
            summary_excl = MP.run_mining(
                manifest_path=manifest_path,
                features_dir=feat_dir,
                cache_dir=cache_dir,
                out_dir=out_excl,
                formal_datasets_dir=formal_root,
            )
            s_sft_excl = EF.load_json(out_excl / "single/sft/pairs_manifest.json")["pairs"]
            d_sft_excl = EF.load_json(out_excl / "dual/sft/pairs_manifest.json")["pairs"]
            self.assertEqual([p for p in s_sft_excl if {p["sha_a"], p["sha_b"]} == {shas["S1_a.jpg"], shas["S1_b.jpg"]}], [])
            self.assertEqual([p for p in d_sft_excl if {p["sha_a"], p["sha_b"]} == {shas["D1_a.jpg"], shas["D1_b.jpg"]}], [])
            self.assertEqual(summary_excl["single"]["gates"]["excluded_formal_dataset"], 1)
            self.assertEqual(summary_excl["dual"]["gates"]["excluded_formal_dataset"], 1)

            # Tampering with shard features-0.jsonl must fail verification
            (feat_dir / "features-0.jsonl").write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                MP.run_mining(
                    manifest_path=manifest_path,
                    features_dir=feat_dir,
                    cache_dir=cache_dir,
                    out_dir=root / "mined_tampered",
                )


# ---------------------------------------------------------------------------
# Unit tests: Round 1 / Round 2 sheet building & strict aggregation
# ---------------------------------------------------------------------------

class TestReviewSheetsAndAggregation(unittest.TestCase):
    def _make_queue(self, root: Path) -> tuple[Path, list[dict]]:
        imgs = root / "imgs"
        items = []
        specs = [
            ("new20261231_single_sft_0001_aaaa1111", "single", ["sft"], True, False, True),
            ("new20261231_single_rl_0001_aaaa2222", "single", ["rl"], False, True, True),
            ("new20261231_dual_sft_0001_bbbb1111", "dual", ["sft", "rl"], True, True, True),
            ("new20261231_dual_rl_0001_bbbb2222", "dual", ["rl"], False, True, True),
        ]
        for idx, (sid, mode, tiers, in_sft, in_rl_s, in_rl_u) in enumerate(specs, 1):
            pa = imgs / f"{sid}_a.jpg"
            pb = imgs / f"{sid}_b.jpg"
            sa, _ = save_synthetic_jpg(pa, (720, 960), (40 * idx, 80, 160))
            sb, _ = save_synthetic_jpg(pb, (720, 960), (160, 80, 40 * idx))
            items.append(
                {
                    "sid": sid,
                    "pair_id": f"{mode}_p{idx:04d}",
                    "mode": mode,
                    "tiers": tiers,
                    "in_sft": in_sft,
                    "in_rl_strict": in_rl_s,
                    "in_rl_union": in_rl_u,
                    "note_id": f"note_{idx:04d}",
                    "target_note_id": f"note_{idx:04d}",
                    "src_path_a": str(pa),
                    "src_path_b": str(pb),
                    "sha_a": sa,
                    "sha_b": sb,
                    "bg_sim": 0.88,
                    "face_sim": 0.62,
                    "l1_bg": 12.5,
                    "pose_diff": 0.48,
                }
            )
        q_path = root / "review_queue.json"
        EF.write_json_atomic(q_path, {"schema": "xhs_review_queue_v1", "total_pairs": len(items), "items": items})
        return q_path, items

    def test_round1_round2_and_aggregate_happy_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            q_path, items = self._make_queue(root)

            # Round 1 sheets
            r1_dir = root / "r1_sheets"
            idx1 = BRS.build_round1(q_path, r1_dir)
            self.assertEqual(idx1["total_items"], 4)
            self.assertEqual(len(idx1["pages"]), 1)
            p1_file = r1_dir / idx1["pages"][0]["page_file"]
            self.assertTrue(p1_file.is_file())
            self.assertEqual(EF.sha256_file(p1_file), idx1["pages"][0]["page_sha"])
            with self.assertRaises(FileExistsError):
                BRS.build_round1(q_path, r1_dir)

            # Round 1 verdicts: 0=good (single sft-only), 1=review (single rl), 2=bad (dual sft+rl), 3=good (dual rl)
            r1_v = root / "r1_verdicts.jsonl"
            r1_rows = [
                {"sid": items[0]["sid"], "verdict": "good", "reason": "clean"},
                {"sid": items[1]["sid"], "verdict": "review", "reason": "check hand"},
                {"sid": items[2]["sid"], "verdict": "bad", "reason": "blurry bg"},
                {"sid": items[3]["sid"], "verdict": "good", "reason": "clean dual"},
            ]
            r1_v.write_text("\n".join(json.dumps(r) for r in r1_rows) + "\n", encoding="utf-8")

            # Round 2 sheets: only items[1] (review) and items[2] (bad)
            r2_dir = root / "r2_sheets"
            idx2 = BRS.build_round2(q_path, r1_v, r2_dir)
            self.assertEqual(idx2["total_items"], 2)
            self.assertEqual(len(idx2["pages"]), 1)
            r2_sids = [x["sid"] for x in idx2["pages"][0]["items"]]
            self.assertEqual(r2_sids, [items[1]["sid"], items[2]["sid"]])
            self.assertGreaterEqual(idx2["img_box"][0], 600)
            self.assertGreaterEqual(idx2["img_box"][1], 600)
            with Image.open(r2_dir / idx2["pages"][0]["page_file"]) as im2:
                self.assertGreaterEqual(im2.width, 2500)

            # Round 2 verdicts: items[1] -> good, items[2] -> bad
            r2_v = root / "r2_verdicts.jsonl"
            r2_rows = [
                {"sid": items[1]["sid"], "verdict": "good", "reason": "hand ok at full res"},
                {"sid": items[2]["sid"], "verdict": "bad", "reason": "confirmed bad"},
            ]
            r2_v.write_text("\n".join(json.dumps(r) for r in r2_rows) + "\n", encoding="utf-8")

            # Aggregate
            agg_dir = root / "final"
            summary = BRS.aggregate_verdicts(q_path, r1_v, r2_v, agg_dir)
            self.assertEqual(summary["final_counts"], {"bad": 1, "good": 3})

            s_sft = EF.load_json(agg_dir / "approved_single_sft.json")
            s_rl = EF.load_json(agg_dir / "approved_single_rl.json")
            d_sft = EF.load_json(agg_dir / "approved_dual_sft.json")
            d_rl = EF.load_json(agg_dir / "approved_dual_rl.json")
            # Single SFT-only (items[0]) is approved for BOTH single_sft and single_rl (union)!
            self.assertEqual([p["sid"] for p in s_sft["pairs"]], [items[0]["sid"]])
            self.assertEqual([p["sid"] for p in s_rl["pairs"]], [items[0]["sid"], items[1]["sid"]])
            self.assertEqual([p["sid"] for p in d_sft["pairs"]], [])
            self.assertEqual([p["sid"] for p in d_rl["pairs"]], [items[3]["sid"]])
            self.assertTrue(all(p["training_approved"] is True for p in s_rl["pairs"]))
            # Verify SHA checksums in summary match actual files
            for fname, digest in summary["output_shas"].items():
                self.assertEqual(EF.sha256_file(agg_dir / fname), digest)

    def test_round1_sha_tamper_and_aggregate_strict_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            q_path, items = self._make_queue(root)

            # 1) Missing sid in Round 1
            r1_missing = root / "r1_missing.jsonl"
            r1_missing.write_text(json.dumps({"sid": items[0]["sid"], "verdict": "good"}) + "\n", encoding="utf-8")
            r2_empty = root / "r2_empty.jsonl"
            r2_empty.write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                BRS.aggregate_verdicts(q_path, r1_missing, r2_empty, root / "err1")

            # 2) Duplicate sid in Round 1
            r1_dup = root / "r1_dup.jsonl"
            dup_rows = [{"sid": it["sid"], "verdict": "good"} for it in items] + [{"sid": items[0]["sid"], "verdict": "good"}]
            r1_dup.write_text("\n".join(json.dumps(r) for r in dup_rows) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                BRS.aggregate_verdicts(q_path, r1_dup, r2_empty, root / "err2")

            # 3) Unknown sid in Round 1
            r1_unk = root / "r1_unk.jsonl"
            unk_rows = [{"sid": it["sid"], "verdict": "good"} for it in items] + [{"sid": "unknown_sid", "verdict": "good"}]
            r1_unk.write_text("\n".join(json.dumps(r) for r in unk_rows) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                BRS.aggregate_verdicts(q_path, r1_unk, r2_empty, root / "err3")

            # 4) Round 1 bad/review missing from Round 2
            r1_flagged = root / "r1_flagged.jsonl"
            fl_rows = [
                {"sid": items[0]["sid"], "verdict": "good"},
                {"sid": items[1]["sid"], "verdict": "bad"},
                {"sid": items[2]["sid"], "verdict": "review"},
                {"sid": items[3]["sid"], "verdict": "good"},
            ]
            r1_flagged.write_text("\n".join(json.dumps(r) for r in fl_rows) + "\n", encoding="utf-8")
            r2_partial = root / "r2_partial.jsonl"
            r2_partial.write_text(json.dumps({"sid": items[1]["sid"], "verdict": "bad"}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                BRS.aggregate_verdicts(q_path, r1_flagged, r2_partial, root / "err4")

            # 5) Round 2 leftover "review" verdict MUST raise ValueError (0 review allowed!)
            r2_review = root / "r2_review.jsonl"
            r2_review.write_text(
                "\n".join(
                    [
                        json.dumps({"sid": items[1]["sid"], "verdict": "bad"}),
                        json.dumps({"sid": items[2]["sid"], "verdict": "review"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                BRS.aggregate_verdicts(q_path, r1_flagged, r2_review, root / "err5")

            # 6) Duplicate / unknown sid in Round 2
            r2_dup = root / "r2_dup.jsonl"
            r2_dup.write_text(
                "\n".join(
                    [
                        json.dumps({"sid": items[1]["sid"], "verdict": "bad"}),
                        json.dumps({"sid": items[2]["sid"], "verdict": "good"}),
                        json.dumps({"sid": items[2]["sid"], "verdict": "good"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                BRS.aggregate_verdicts(q_path, r1_flagged, r2_dup, root / "err6")

            # 7) Image SHA tamper caught before Round 1 rendering
            Path(items[0]["src_path_a"]).write_bytes(b"tampered bytes")
            with self.assertRaises(ValueError):
                BRS.build_round1(q_path, root / "err_tamper")


if __name__ == "__main__":
    unittest.main()
