from collections import Counter
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_had import prepare_split, prompt_group, prompt_key, split_train
from review import Choice, Selector, dhash_shards, square_crop, write_page
from verify_review import ReviewParser, verify_control_crop


def row(corpus, filename, key, source_hash):
    return {"corpus": corpus, "image": filename, "prompt_key": key, "source_sha256": source_hash}


def example_train_prompt(prefix):
    return next(f"{prefix} {index}" for index in range(100)
                if split_train(f"{prefix} {index}", set()) == "train")


class StageOneTests(unittest.TestCase):
    def test_unannotated_crop_rejects_adjacent_had_hand_outside_target_box(self):
        _, window = square_crop(Image.new("RGB", (300, 300)), [100, 100, 200, 200])
        with self.assertRaisesRegex(ValueError, "crop includes another HAD hand"):
            verify_control_crop(window, [{"box": [210, 110, 250, 160]}], "H-test")
        verify_control_crop(window, [{"box": [240, 110, 260, 160]}], "H-test")

    def test_prompt_normalization_and_sealed_test_exclusion(self):
        self.assertEqual(prompt_key(" Ａ\tRoad\nStraße "), "a road strasse")
        self.assertEqual(split_train("a road strasse", {"a road strasse"}), "exclude")

    def test_exact_source_conflict_excludes_entire_lower_priority_group(self):
        key = example_train_prompt("train")
        rows = [
            row("train_ALL", "train/first.png", key, "hash1"),
            row("train_ALL", "train/other.png", key, "hash2"),
            row("val_ALL", "val/a.png", "test", "hash1"),
        ]
        duplicates = prepare_split(rows)
        self.assertEqual(rows[0]["group"], prompt_group(key))
        self.assertIn("duplicate_source_sha256", rows[0]["exclusions"])
        self.assertIn("cross_split_source_sha256_group", rows[1]["exclusions"])
        self.assertEqual(rows[2]["exclusions"], [])
        self.assertEqual(duplicates[0]["retained"], "val/a.png")

    def test_same_split_exact_duplicate_keeps_first_filename(self):
        key = example_train_prompt("another")
        rows = [
            row("train_ALL", "train/mj_00006338.png", key, "hash"),
            row("train_ALL", "train/mj_00006337.png", key, "hash"),
        ]
        duplicates = prepare_split(rows)
        self.assertEqual(rows[0]["exclusions"], ["duplicate_source_sha256"])
        self.assertFalse(rows[1]["exclusions"])
        self.assertEqual(duplicates[0]["retained"], rows[1]["image"])

    def test_four_bit_dhash_neighbor_has_an_unchanged_shard(self):
        fingerprint = 0xB314321045AF4E36
        with_four_mutations = fingerprint ^ (1 << 2) ^ (1 << 16) ^ (1 << 39) ^ (1 << 63)
        self.assertEqual(len(set(dhash_shards(fingerprint)) & set(dhash_shards(with_four_mutations))), 1)

    def test_edge_crop_is_square_and_neutral_outside_canvas(self):
        original = Image.new("RGB", (32, 40), (200, 100, 50))
        crop, window = square_crop(original, [0, 0, 10, 20])
        self.assertEqual(crop.size, (448, 448))
        self.assertEqual(window, [-13.0, -8.0, 23.0, 28.0])
        self.assertEqual(crop.getpixel((0, 0)), (128, 128, 128))
        self.assertEqual(crop.getpixel((224, 224)), (200, 100, 50))

    def test_html_hides_supervisor_only_fields(self):
        rows = [{"hand_id": "H-A12", "locator_image": "images/H-A12-locator.png",
                 "crop_image": "images/H-A12-crop.png", "generator": "hidden-value",
                 "original_level": "severe"}]
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)
            write_page(target, rows)
            html = (target / "index.html").read_text(encoding="utf-8")
        parser = ReviewParser()
        parser.feed(html)
        self.assertEqual(parser.articles, ["H-A12"])
        self.assertEqual(Counter(parser.links), Counter(parser.locators))
        self.assertNotIn("hidden-value", html)
        self.assertNotIn("severe", html)

    def test_pair_does_not_publish_a_control_when_reference_crop_conflicts(self):
        selector, control, anchor, annotation, _ = self.pair_fixture()
        selector.crop_identity = Mock(side_effect=[("control-sha", ("control.png", 2)), False])
        remaining = {"severe": 20, "mild": 10}
        self.assertFalse(selector.pair_control(control, [(anchor, annotation)], remaining))
        selector.add.assert_not_called()
        self.assertEqual(remaining["severe"], 20)

    def test_pair_records_the_accepted_reference_and_decrements_its_class(self):
        selector, control, anchor, annotation, annotated_choice = self.pair_fixture()
        selector.crop_identity = Mock(side_effect=[("control-sha", ("control.png", 2)),
                                                  ("anchor-sha", ("anchor.png", 3))])
        remaining = {"severe": 20, "mild": 10}
        self.assertTrue(selector.pair_control(control, [(anchor, annotation)], remaining))
        self.assertEqual(remaining["severe"], 19)
        (first, _), (second, _) = [call.args for call in selector.add.call_args_list]
        self.assertIs(first, annotated_choice)
        self.assertEqual(second.evidence["reference_hand_short_side"], 96)
        self.assertEqual(second.evidence["reference_generator"], "mj")

    def pair_fixture(self):
        selector = Selector.__new__(Selector)
        selector.available = Mock(return_value=True)
        selector.exclude = Mock()
        selector.add = Mock()
        selector.control_hands = Mock(return_value=[({"box": [0, 0, 90, 100]}, 1, 0.0)])
        control = {"group": "first", "image": "control.png", "dhash64": "0", "size": [512, 512]}
        anchor = {"group": "second", "image": "anchor.png", "dhash64": "ffffffffffffffff",
                  "size": [512, 512], "generator": "mj", "source_sha256": "abc"}
        annotation = {"level": "severe", "box": [0, 0, 90, 90]}
        reference = Choice(anchor, "severe", [0, 0, 96, 96], annotation, "fixture", {})
        selector.annotated_choice = Mock(return_value=reference)
        return selector, control, anchor, annotation, reference


if __name__ == "__main__":
    unittest.main()
