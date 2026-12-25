"""缓存、跨轮配对和分档的离线回归。只使用合成字节和数值，不联网。"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
import cache_binding
import auto
import features
import mine


class Cache(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name) / "old.pkl"
        self.base.write_bytes(b"untagged cache must never be opened")
        self.root = Path(tmp.name) / "pictures"
        self.note = self.root / "first"
        self.note.mkdir(parents=True)
        (self.note / "a.jpg").write_bytes(b"A")
        self.build = Mock(return_value=[1])

    def use(self, model="sdpose", force=False):
        return cache_binding.cached(self.base, self.root, {"model": model}, self.build, force)[1]

    def test_growth_and_same_name(self):
        first = self.use()
        self.assertEqual(first, self.use())
        self.build.assert_called_once()
        (self.note / "b.jpg").write_bytes(b"B")
        second = self.use()
        self.assertNotEqual(first, second)
        (self.note / "b.jpg").write_bytes(b"C")
        third = self.use()
        self.assertNotEqual(second, third)
        self.assertNotEqual(third, self.use("changed"))
        self.assertNotEqual(third, self.use(force=True))
        self.assertEqual(self.build.call_count, 5)
        self.assertEqual(self.base.read_bytes(), b"untagged cache must never be opened")

    def test_interrupted_or_damaged(self):
        first = self.use()
        first.with_suffix(".pkl").write_bytes(b"short")
        self.assertNotEqual(first, self.use())
        self.assertEqual(self.build.call_count, 2)

    def test_race(self):
        def change():
            (self.note / "late.jpg").write_bytes(b"D")
            return []
        self.build.side_effect = change
        with self.assertRaisesRegex(RuntimeError, "changed"):
            self.use()
        self.assertFalse(list(Path(self.base.parent).rglob("*.json")))

    def test_feature_hash(self):
        file = self.root / "fixture.npz"
        np.savez(file, image_sha="img", model_sha="model", status="ok")
        self.assertEqual(features.read_feature(file, "img", "model")["status"], "ok")
        for img, model in (("new", "model"), ("img", "changed")):
            with self.assertRaises(ValueError):
                features.read_feature(file, img, model)


class Matching(unittest.TestCase):
    @staticmethod
    def frame(name, new, pixel, w=500):
        return dict(rel=name + "/image.jpg", sha=name, status="ok", new=new,
                    small=np.full((16, 16, 3), pixel, dtype=np.uint8),
                    width=w, height=w, person_frac=.4, lap=160, kps=[None, None],
                    embs=None, bg=np.array([1.]), lab32=np.array([1.]), person_hist=None, mask=None)

    def test_delta_and_previous(self):
        rows = [self.frame("a", False, 0), self.frame("b", False, 10), self.frame("c", True, 20)]
        m = Mock()
        m.match_two_faces.return_value = (.65, .7, (1, 0))
        m.PM.pose_diff.return_value = .3
        m.B.hist_similarity.return_value = .95
        m.B.mask_iou.return_value = .3
        keep, _ = mine.select(rows, m, {("a", "c")})
        self.assertEqual([(r["dir_a"], r["dir_b"]) for r in keep], [("b", "c")])
        self.assertTrue(keep[0]["cross_round"])
        data = {r["rel"]: dict(r, faces=2, raw_persons_detected=2) for r in rows}
        self.assertEqual(auto.validate(keep, data, mine.TIERS), {keep[0]["pair_id"]})
        data["c/image.jpg"]["new"] = False
        with self.assertRaisesRegex(ValueError, "wrong round"):
            auto.validate(keep, data, mine.TIERS)

    def test_reject_reverse_pair(self):
        item = dict(pair_id="ab", sha_a="a", sha_b="b", dir_a="x", dir_b="y",
                    src_a="1.jpg", src_b="2.jpg", src_path_a=str(mine.PICS/"x/1.jpg"),
                    src_path_b=str(mine.PICS/"y/2.jpg"), cross_round=False, tiers=["rl"])
        sources = {path: dict(status="ok", sha=key, raw_persons_detected=2, faces=2, new=True)
                   for path,key in [("x/1.jpg","a"), ("y/2.jpg","b")]}
        with self.assertRaisesRegex(ValueError, "duplicate"):
            auto.validate([item,dict(item, pair_id="ba", sha_a="b", sha_b="a")], sources, mine.TIERS)

    def test_shard_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            launcher = Mock()
            launcher.poll.return_value = 1
            with self.assertRaisesRegex(RuntimeError, "worker failed"):
                auto.wait_for_workers(Path(directory), 2, launcher)

    def test_joint_dedup(self):
        rows = [self.frame("a", False, 1), self.frame("b", True, 2, 600), self.frame("c", True, 18)]
        self.assertEqual([x["sha"] for x in mine.dedup(rows)], ["b", "c"])
        self.assertEqual(rows[0]["duplicate_of"], rows[1]["rel"])

    def test_thresholds(self):
        s = dict(face_min=.38, face_mean=.42, bg_sim=.55, l1_bg=45, person_col_sim=.50, sharpness_lap=[80, 81])
        self.assertTrue(mine.passes(s, mine.RL))
        self.assertFalse(mine.passes(s, mine.SFT))
        self.assertFalse(mine.passes(dict(s, bg_sim=.54), mine.RL))
        self.assertTrue(mine.passes(dict(s, bg_sim=.54), mine.HIST))
        self.assertFalse(mine.pose_ok(dict(pose_mean=.17, pose_diffs=[.2, .14])))

    def test_face_permutation_and_missing_head(self):
        sd = Mock()
        sd.coco17.side_effect = lambda p: (np.full((17, 2), p), np.ones(17))
        sd.valid_joints.return_value = np.ones(17, dtype=bool)
        out = features.pose_array(sd, [10, 100], [[100, 100], [10, 10]], 200, 200)
        self.assertEqual(out[0, 0, 0], 100)
        sd.valid_joints.return_value = np.zeros(17, dtype=bool)
        self.assertIsNone(features.pose_array(sd, [10, 100], [[100, 100], [10, 10]], 200, 200))


if __name__ == "__main__":
    unittest.main()
