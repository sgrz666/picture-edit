"""Read back the exported blind page, candidates, and HAD split inventory."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from html.parser import HTMLParser
import json
import math
from pathlib import Path

from PIL import Image, ImageChops

from prepare_had import ROOT, read_rows, sha256, short_side, write_json
from review import CROP_PIXELS, MIN_HAND_SIDE, QUOTAS, intersect, square_crop


class ReviewParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.locators = []
        self.links = []
        self.articles = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "article":
            self.articles.append(values["id"])
        elif tag == "img":
            self.locators.append(values["src"])
        elif tag == "a":
            self.links.append(values["href"])
        elif tag in {"script", "iframe", "link", "object", "embed"}:
            raise ValueError(f"Unexpected external or script-capable HTML element: {tag}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_control_crop(square, annotation, hand_id):
    require(not any(intersect(square, hand["box"]) > 0 for hand in annotation),
            f"Unannotated crop includes another HAD hand: {hand_id}")


def verify(directory, dataset):
    manifest = read_rows(directory / "candidates.jsonl")
    original = read_rows(directory / "audit" / "original_labels.jsonl")
    split = file_json(directory / "split_audit.json")
    source = file_json(directory / "source.json")
    inventory = Path(split["population_inventory"])
    population_path = inventory / "population.jsonl"
    require(sha256(population_path) == split["population"]["population_sha256"],
            "Population readback hash mismatch")
    population = read_rows(population_path)
    by_image = {row["image"]: row for row in population}
    require(len(by_image) == len(population), "Repeated paths in inventory")
    require(Counter(row["corpus"] for row in population) == {"train_ALL": 33374, "val_ALL": 4180},
            "HAD canonical split sizes changed")

    require(source["training_gate"] == "closed" and source["training_authorization"] == "unverified",
            "Training authorization gate is not closed")
    require(source["archive_measured_sha256"] == source["archive_reference_sha256"],
            "No matching measured archive digest")
    split_keys = {
        split_name: {row["group"] for row in population
                     if row["split"] == split_name and not row["exclusions"]}
        for split_name in ("train", "dev", "test")
    }
    split_shas = {
        split_name: {row["source_sha256"] for row in population
                     if row["split"] == split_name and not row["exclusions"]}
        for split_name in split_keys
    }
    for first, second in (("train", "dev"), ("train", "test"), ("dev", "test")):
        require(not split_keys[first] & split_keys[second], f"Prompt group leakage: {first}/{second}")
        require(not split_shas[first] & split_shas[second], f"Original SHA leakage: {first}/{second}")

    identifiers = [row["hand_id"] for row in manifest]
    origin_ids = [row["hand_id"] for row in original]
    annotated = {row["hand_id"]: (row, hidden) for row, hidden in zip(manifest, original)
                 if hidden["source"] in {"severe", "mild"}}
    used_references = set()
    require(len(set(identifiers)) == len(identifiers), "Repeated review identifier")
    require(identifiers == origin_ids, "Blind and supervisor row ordering differs")
    require(len({row["group"] for row in manifest}) == len(manifest), "Repeated prompt group")
    require(len({row["source_sha256"] for row in manifest}) == len(manifest), "Repeated source hash")
    require(len({row["crop_pixels_sha256"] for row in manifest}) == len(manifest), "Repeated crop pixels")

    html = (directory / "review" / "index.html").read_text(encoding="utf-8")
    parser = ReviewParser()
    parser.feed(html)
    require(parser.articles == identifiers, "Review page contains wrong IDs or order")
    slots = []
    counts = Counter()
    methods = Counter()
    strict_controls_checked = 0
    for row, hidden in zip(manifest, original):
        hand_id = row["hand_id"]
        src = by_image[hidden["image"]]
        require(src["split"] == "train" and not src["exclusions"], f"Wrong split: {hand_id}")
        require(src["source_sha256"] == row["source_sha256"] and src["group"] == row["group"],
                f"Wrong source binding: {hand_id}")
        require(row["source_size"] == src["size"] and row["split"] == src["split"],
                f"Wrong source metadata: {hand_id}")
        require(hidden["human_localization"] == "pending" and hidden["human_structure_label"] is None,
                f"Unexpected verified label: {hand_id}")
        require(row["hand_box_status"] == "draft_pending_human_localization", f"Wrong status: {hand_id}")
        require(hidden["annotation_sha256"] == src["annotation_sha256"] and
                hidden["annotation_sha256"] == sha256(dataset / hidden["annotation"]),
                f"Annotation SHA mismatch: {hand_id}")
        x1, y1, x2, y2 = row["hand_box_xyxy"]
        width, height = row["source_size"]
        require(all(map(math.isfinite, (x1, y1, x2, y2))) and 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height,
                f"Invalid hand box: {hand_id}")
        if hidden["source"] == "unannotated":
            require(hidden["original_level"] is None and hidden["original_hand_box_xyxy"] is None
                    and hidden["original_hand_instance_id"] is None, f"Unannotated provenance: {hand_id}")
            require(all(intersect(row["hand_box_xyxy"], hand["box"]) == 0 for hand in src["local_hands"]),
                    f"Unannotated box overlaps HAD annotation: {hand_id}")
            require(not src["global_hand_issue"] and short_side(row["hand_box_xyxy"]) >= MIN_HAND_SIDE,
                    f"Unannotated hand fails minimum size or has global hand annotation: {hand_id}")
            require(hidden["generator"] == hidden["evidence"]["reference_generator"],
                    f"Unannotated hand generator mismatch: {hand_id}")
            ref_id = hidden["evidence"]["reference_hand_id"]
            require(ref_id in annotated and ref_id not in used_references, f"Missing or repeated reference: {hand_id}")
            reference, reference_origin = annotated[ref_id]
            require(reference_origin["generator"] == hidden["generator"], f"Reference generator mismatch: {hand_id}")
            used_references.add(ref_id)
            ref_side = short_side(reference["hand_box_xyxy"])
            require(ref_side == hidden["evidence"]["reference_hand_short_side"], f"Reference side mismatch: {hand_id}")
            require(all(1 / 1.35 - 1e-8 <= size / source_dim <= 1.35 + 1e-8
                        for size, source_dim in zip(row["source_size"], reference["source_size"])),
                    f"Reference image size mismatch: {hand_id}")
            ratio = short_side(row["hand_box_xyxy"]) / ref_side
            require(0.60 - 1e-8 <= ratio <= 1.67 + 1e-8, f"Unannotated scale mismatch: {hand_id}")
        else:
            require(hidden["original_level"] == hidden["source"] and any(
                hand["instance_id"] == hidden["original_hand_instance_id"]
                and hand["box"] == hidden["original_hand_box_xyxy"]
                and hand["level"] == hidden["original_level"]
                and short_side(hand["box"]) >= MIN_HAND_SIDE for hand in src["local_hands"]
            ), f"Original annotation is missing or too small: {hand_id}")
        counts[hidden["source"]] += 1
        methods[hidden["hand_box_method"]] += 1

        require(row["locator_image"] == f"images/{hand_id}-locator.png" and
                row["crop_image"] == f"images/{hand_id}-crop.png", f"Naming leaks metadata: {hand_id}")
        slots.extend((row["locator_image"], row["crop_image"]))
        full = directory / "review" / row["locator_image"]
        crop = directory / "review" / row["crop_image"]
        require(sha256(full) == row["locator_sha256"] and sha256(crop) == row["crop_sha256"],
                f"PNG checksum mismatch: {hand_id}")
        require(sha256(dataset / hidden["image"]) == row["source_sha256"], f"Wrong source SHA: {hand_id}")
        with Image.open(dataset / hidden["image"]) as raw, Image.open(crop) as patch, Image.open(full) as loc:
            require(loc.size == raw.size == tuple(row["source_size"]), f"Wrong locator size: {hand_id}")
            require(patch.size == (CROP_PIXELS, CROP_PIXELS), f"Wrong crop size: {hand_id}")
            require(not patch.info and not loc.info, f"Exported PNG exposes metadata: {hand_id}")
            expected, square = square_crop(raw.convert("RGB"), row["hand_box_xyxy"])
            require(row["crop_window_xyxy"] == square and ImageChops.difference(patch, expected).getbbox() is None,
                    f"Crop geometry or pixels differ: {hand_id}")
            if split.get("strict_control_crop") and hidden["source"] == "unannotated":
                verify_control_crop(square, src["local_hands"], hand_id)
                strict_controls_checked += 1
            require(hashlib.sha256(patch.tobytes()).hexdigest() == row["crop_pixels_sha256"],
                    f"Wrong pixel SHA: {hand_id}")
            require(ImageChops.difference(raw.convert("RGB"), loc).getbbox() is not None,
                    f"Locator lacks a visible overlay: {hand_id}")
    require(parser.links == slots == parser.locators, "Review page has unexpected or missing image references")
    require(len(slots) == len(set(slots)), "Repeated image references")
    require(set(slots) == {f"images/{path.name}" for path in (directory / "review" / "images").iterdir()},
            "Unexpected file in blind assets")
    require(all(counts[key] == split["candidate_counts"][key] for key in QUOTAS),
            "Candidate quota tally disagrees with the audit")
    require(dict(methods) == split["localization_methods"], "Localization tally disagrees with the audit")
    blocked = read_rows(directory / "audit" / "candidate_exclusions.jsonl")
    conflict_groups = {entry["group"] for entry in blocked
                       if entry["reason"] == "held_out_full_image_dhash_pending_review"}
    require(not conflict_groups & {row["group"] for row in manifest},
            "Candidate in a group with a held-out perceptual near-duplicate")
    return {
        "integrity": "passed",
        "candidate_quota_met": dict(counts) == QUOTAS,
        "counts": {key: counts[key] for key in QUOTAS},
        "images_verified": len(slots),
        "strict_control_crops_checked": strict_controls_checked,
        "prompt_group_overlap": 0,
        "source_sha256_overlap": 0,
        "localization_methods": methods,
        "human_verified": 0,
        "training_gate": source["training_gate"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    cfg = parser.parse_args()
    result = verify(cfg.review, cfg.dataset)
    write_json(cfg.output, result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
