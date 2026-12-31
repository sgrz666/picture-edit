"""Propose HAD hand locations and render a local, anonymous Stage 1 review."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys

from PIL import Image, ImageDraw
from PIL.PngImagePlugin import PngInfo

from prepare_had import ROOT, SEED, dhash, read_rows, sha256, short_side, size_bin, write_json, write_rows


QUOTAS = {"severe": 20, "mild": 10, "unannotated": 30}
PROJECT = Path("/home/shangguanrz/project/pic-edit")
CROP_PIXELS = 448
PHASH_MAX_DISTANCE = 4
PHASH_SHARDS = ((0, 13), (13, 13), (26, 13), (39, 13), (52, 12))
SLOTS = {"left": slice(92, 113), "right": slice(113, 134)}
MIN_HAND_SIDE = 80
ANNOTATION_VERSION = "HAD original archive, per-file SHA256"
DRAFT = "待人工核框"
MIN_PERSON_AREA = 5000
IMAGE_MATCH_RATIO = 1.35
HAND_MATCH_RATIO = (0.60, 1.67)
GENERATOR_SEARCH_TARGETS = {"dalle2": 2, "dalle3": 6, "mj": 13, "sdxl": 9}
HAND_CUES = re.compile(r"\b(?:hands?|fingers?|fists?|palms?|gripp\w*|grasp\w*|holding|clutch\w*|handshake|sign language)\b", re.I)


@dataclass
class Choice:
    row: dict
    kind: str
    hand_box: list
    annotation: dict | None
    method: str
    evidence: dict


def intersect(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def box_area(a):
    return (a[2] - a[0]) * (a[3] - a[1])


def enclosing(a, b):
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def expand(box, fraction, size):
    x1, y1, x2, y2 = box
    d = max(x2 - x1, y2 - y1) * fraction
    return [float(max(0, x1 - d)), float(max(0, y1 - d)),
            float(min(size[0], x2 + d)), float(min(size[1], y2 + d))]


def anonymous_id(seed, row, box):
    material = json.dumps([seed, row["source_sha256"], box], separators=(",", ":"))
    return "H-" + hashlib.sha256(material.encode("ascii")).hexdigest()[:12].upper()


def square_crop(image, hand_box):
    x1, y1, x2, y2 = hand_box
    side = 1.8 * max(x2 - x1, y2 - y1)
    step = side / CROP_PIXELS
    left = (x1 + x2 - side) / 2
    top = (y1 + y2 - side) / 2
    crop = image.transform(
        (CROP_PIXELS, CROP_PIXELS), Image.Transform.AFFINE,
        (step, 0, left, 0, step, top),
        resample=Image.Resampling.BICUBIC, fillcolor=(128, 128, 128),
    )
    return crop, [left, top, left + side, top + side]


def locator(image, hand_box):
    marked = image.copy()
    draw = ImageDraw.Draw(marked)
    line = max(2, round(min(image.size) / 200))
    draw.rectangle(hand_box, outline=(30, 30, 30), width=line + 3)
    draw.rectangle(hand_box, outline=(246, 217, 64), width=line)
    return marked


def d_distance(first, second):
    return (first ^ second).bit_count()


def dhash_shards(value):
    return [(offset, (value >> offset) & ((1 << bits) - 1)) for offset, bits in PHASH_SHARDS]


class Selector:
    def __init__(self, root, rows, sdpose, runtime, np, pose_log, accepted_log, prior_pose_rows):
        self.root = root
        self.sdpose = sdpose
        self.runtime = runtime
        self.np = np
        self.pose_log = pose_log
        self.accepted_log = accepted_log
        self.rng = random.Random(SEED)
        self.rows = [row for row in rows if row["split"] == "train" and not row["exclusions"]]
        self.rng.shuffle(self.rows)
        self.held_out = [(int(row["dhash64"], 16), row) for row in rows
                         if row["split"] in {"dev", "test"} and not row["exclusions"]]
        self.held_out_buckets = defaultdict(list)
        for index, (fingerprint, _) in enumerate(self.held_out):
            for shard in dhash_shards(fingerprint):
                self.held_out_buckets[shard].append(index)
        self.matches = []
        self.exclusions = []
        self.exclusion_keys = set()
        self.cache = {}
        self.prior_poses = {row["image"]: row for row in prior_pose_rows}
        self.near_duplicate_checks = {}
        self.blocked_groups = set()
        self.selected_groups = set()
        self.selected_images = set()
        self.selected_original_shas = set()
        self.selected_crop_shas = set()
        self.crop_near_duplicates = []
        self.crops = []
        self.reused_pose_rows = 0

    def exclude(self, row, reason, **details):
        key = (row["image"], reason)
        if key not in self.exclusion_keys:
            self.exclusion_keys.add(key)
            self.exclusions.append({"image": row["image"], "group": row["group"],
                                    "reason": reason, **details})

    def scan_group_near_duplicates(self, rows):
        for row in rows:
            key = row["source_sha256"]
            if key in self.near_duplicate_checks:
                continue
            number = int(row["dhash64"], 16)
            # Up to four different bits cannot change all five disjoint shards.
            neighbors = {index for shard in dhash_shards(number)
                         for index in self.held_out_buckets.get(shard, ())}
            risk = [
                {"image": other["image"], "split": other["split"], "distance": d_distance(number, other_hash)}
                for other_hash, other in (self.held_out[index] for index in sorted(neighbors))
                if d_distance(number, other_hash) <= PHASH_MAX_DISTANCE
            ]
            self.near_duplicate_checks[key] = risk
            if risk:
                self.blocked_groups.add(row["group"])
                self.exclude(row, "held_out_full_image_dhash_pending_review",
                             nearest=sorted(risk, key=lambda match: match["distance"])[:12],
                             matching_images=len(risk))

    def available(self, row):
        if row["group"] in self.selected_groups or row["source_sha256"] in self.selected_original_shas:
            return False
        if row["group"] in self.blocked_groups:
            self.exclude(row, "held_out_dhash_conflict_prompt_group")
            return False
        fingerprint = int(row["dhash64"], 16)
        for selected in self.matches:
            related = selected.row
            distance = d_distance(fingerprint, int(related["dhash64"], 16))
            if distance <= PHASH_MAX_DISTANCE:
                self.exclude(row, "candidate_full_image_dhash_pending_review",
                             other_image=related["image"], distance=distance)
                return False
        return True

    def pose_hands(self, row):
        if row["image"] not in self.cache:
            cached = self.prior_poses.get(row["image"])
            if cached is not None:
                if cached["source_sha256"] != row["source_sha256"]:
                    raise ValueError(f"Source SHA differs from cached pose proposal: {row['image']}")
                self.reused_pose_rows += 1
                return self.cache_pose(row, cached["hands"], cached["raw_persons_detected"],
                                       cached["fg_persons_detected"], "validated_prior")
            with Image.open(self.root / row["image"]) as original:
                rgb = self.np.array(original.convert("RGB"))
            people, detected_people = self.sdpose.score_people(
                rgb[:, :, ::-1].copy(), self.runtime, min_area=MIN_PERSON_AREA, return_stats=True
            )
            predicted = []
            width, height = row["size"]
            for person_index, person in enumerate(people):
                for side, slots in SLOTS.items():
                    points = person["points"][slots]
                    valid = self.sdpose.valid_joints(points, person["scores"][slots], width, height)
                    if not valid[0] or valid.sum() < 6:
                        continue
                    low = points[valid].min(axis=0)
                    high = points[valid].max(axis=0)
                    if (high - low).min() < 2:
                        continue
                    box = expand([*low, *high], 0.16, row["size"])
                    tips = [4, 8, 12, 16, 20]
                    predicted.append({"box": box, "side": side, "person_index": person_index,
                                      "valid_joints": int(valid.sum()),
                                      "valid_fingertips": int(valid[tips].sum()),
                                      "wrist": [float(value) for value in points[0]]})
            return self.cache_pose(row, predicted, detected_people, len(people), "current_run")
        return self.cache[row["image"]]

    def cache_pose(self, row, hands, detected_people, fg_people, provenance):
        result = (hands, detected_people)
        self.cache[row["image"]] = result
        self.pose_log.write(json.dumps({
            "image": row["image"], "source_sha256": row["source_sha256"], "hands": hands,
            "raw_persons_detected": detected_people, "fg_persons_detected": fg_people,
            "provenance": provenance,
        }, ensure_ascii=False) + "\n")
        self.pose_log.flush()
        if len(self.cache) % 20 == 0:
            print(f"SDPose inspected {len(self.cache)} images, accepted {len(self.matches)} proposals", flush=True)
        return result

    def crop_identity(self, choice, first_choice=None):
        with Image.open(self.root / choice.row["image"]) as original:
            crop, _ = square_crop(original.convert("RGB"), choice.hand_box)
        pixel_hash = hashlib.sha256(crop.tobytes()).hexdigest()
        if pixel_hash in self.selected_crop_shas or (first_choice and pixel_hash == first_choice[0]):
            self.exclude(choice.row, "duplicate_crop_pixels_sha256")
            return False
        fingerprint = int(dhash(crop), 16)
        comparison = self.crops if first_choice is None else [*self.crops, first_choice[1]]
        for selected, prior_hash in comparison:
            distance = d_distance(fingerprint, prior_hash)
            if distance <= PHASH_MAX_DISTANCE:
                self.crop_near_duplicates.append({"image": choice.row["image"], "other_image": selected,
                                                  "distance": distance, "status": "pending_review"})
                self.exclude(choice.row, "candidate_crop_dhash_pending_review",
                             other_image=selected, distance=distance)
                return False
        return pixel_hash, (choice.row["image"], fingerprint)

    def add(self, choice, identity):
        pixel_hash, crop_fingerprint = identity
        self.crops.append(crop_fingerprint)
        self.selected_crop_shas.add(pixel_hash)
        self.selected_original_shas.add(choice.row["source_sha256"])
        self.selected_groups.add(choice.row["group"])
        self.selected_images.add(choice.row["image"])
        self.matches.append(choice)
        self.accepted_log.write(json.dumps({
            "image": choice.row["image"], "source_sha256": choice.row["source_sha256"],
            "hand_id": anonymous_id(SEED, choice.row, choice.hand_box), "source": choice.kind,
            "hand_box_xyxy": choice.hand_box, "hand_box_method": choice.method,
            "annotation": choice.annotation, "evidence": choice.evidence,
        }, ensure_ascii=False) + "\n")
        self.accepted_log.flush()

    def annotated_choice(self, row, annotation):
        raw_box = annotation["box"]
        predicted, people = self.pose_hands(row)
        matches = [(intersect(raw_box, hand["box"]) / min(box_area(raw_box), box_area(hand["box"])), hand)
                   for hand in predicted if intersect(raw_box, hand["box"]) > 0]
        matches.sort(key=lambda entry: entry[0], reverse=True)
        if matches and matches[0][0] >= 0.35 and (len(matches) == 1 or matches[0][0] - matches[1][0] >= 0.12):
            overlap, hand = matches[0]
            box = enclosing(hand["box"], expand(raw_box, 0, row["size"]))
            method = "sdpose_proposal_matched_had_anchor"
            evidence = {"pose": hand, "anchor_overlap": overlap, "person_detections": people}
        else:
            # Keep a search region for an undetected severe hand. The reviewer
            # still needs to draw and verify the actual whole-hand box.
            box = expand(raw_box, 0.18, row["size"])
            method = "had_anchor_search_region_needs_manual_box"
            evidence = {"proposed_hands": len(predicted), "person_detections": people,
                        "manual_box_required": True}
        return Choice(row, annotation["level"], box, annotation, method, evidence)

    def controls_rank(self, row):
        hands = row["local_hands"]
        has_large_anchor = any(short_side(hand["box"]) >= MIN_HAND_SIDE for hand in hands)
        if len(hands) == 1 and has_large_anchor:
            return 0
        document = json.loads((self.root / row["annotation"]).read_bytes())
        hand_cue = HAND_CUES.search(document["image"]["prompt"]) is not None
        if not hands and hand_cue:
            return 1
        if len(hands) < 2 and hand_cue:
            return 2
        if has_large_anchor:
            return 3
        return 4 if not hands else 5

    @staticmethod
    def image_scale_distance(first, second):
        return [abs(math.log(a / b)) for a, b in zip(first["size"], second["size"])]

    def control_hands(self, row):
        predicted, people = self.pose_hands(row)
        hands = []
        for hand in predicted:
            box = hand["box"]
            if short_side(box) < MIN_HAND_SIDE or any(intersect(box, annotation["box"]) > 0
                                                     for annotation in row["local_hands"]):
                continue
            contact = max((intersect(box, other["box"]) / box_area(box)
                           for other in predicted if other is not hand), default=0)
            hands.append((hand, people, contact))
        return sorted(hands, key=lambda entry: not (entry[0]["valid_fingertips"] <= 3 or entry[2] > 0.03))

    def pair_control(self, row, anchors, remaining):
        for hand, people, contact in self.control_hands(row):
            box = hand["box"]
            side = short_side(box)
            control = Choice(row, "unannotated", box, None, "sdpose_unannotated_proposal", {})
            control_identity = self.crop_identity(control)
            if not control_identity:
                continue
            candidates = []
            for anchor, annotation in anchors:
                level = annotation["level"]
                if not remaining[level] or row["group"] == anchor["group"] or not self.available(anchor):
                    continue
                original_side = short_side(annotation["box"])
                if original_side > side / HAND_MATCH_RATIO[0]:
                    continue
                image_distance = self.image_scale_distance(row, anchor)
                if max(image_distance) <= math.log(IMAGE_MATCH_RATIO):
                    candidates.append((
                        -(remaining[level] / QUOTAS[level]),
                        abs(math.log(original_side / side)) + sum(image_distance),
                        anchor, annotation,
                    ))
            for _, _, anchor, annotation in sorted(candidates, key=lambda entry: entry[:2]):
                if d_distance(int(row["dhash64"], 16), int(anchor["dhash64"], 16)) <= PHASH_MAX_DISTANCE:
                    self.exclude(row, "pair_full_image_dhash_pending_review", other_image=anchor["image"])
                    continue
                reference = self.annotated_choice(anchor, annotation)
                ref_scale = short_side(reference.hand_box)
                ratio = side / ref_scale
                if not HAND_MATCH_RATIO[0] <= ratio <= HAND_MATCH_RATIO[1]:
                    continue
                ref_identity = self.crop_identity(reference, first_choice=control_identity)
                if not ref_identity:
                    continue
                control.evidence = {
                    "pose": hand, "person_detections": people, "reference_generator": anchor["generator"],
                    "reference_image_size": anchor["size"], "reference_hand_short_side": ref_scale,
                    "reference_hand_id": anonymous_id(SEED, anchor, reference.hand_box),
                    "nearby_proposal_overlap_fraction": contact,
                }
                self.add(reference, ref_identity)
                self.add(control, control_identity)
                remaining[reference.kind] -= 1
                return True
        self.exclude(row, "no_separate_unannotated_proposal_matching_scale")
        return False

    def paired_sampling(self, attempts, known_controls):
        anchors = defaultdict(list)
        for row in self.rows:
            if row["group"] in self.blocked_groups:
                self.exclude(row, "held_out_dhash_conflict_prompt_group")
                continue
            for annotation in row["local_hands"]:
                if annotation["level"] in ("severe", "mild") and short_side(annotation["box"]) >= MIN_HAND_SIDE:
                    anchors[row["generator"]].append((row, annotation))

        rows_by_generator = defaultdict(list)
        for row in self.rows:
            if row["generator"] in anchors and row["group"] not in self.blocked_groups and not row["global_hand_issue"]:
                rows_by_generator[row["generator"]].append(row)
        remaining = {level: QUOTAS[level] for level in ("severe", "mild")}
        paired = Counter()
        considered = set()
        scan_counts = Counter()

        def scan(rows, generator, target, budget):
            for row in rows:
                if paired[generator] >= target or sum(remaining.values()) == 0 or budget <= 0:
                    break
                if row["image"] in considered or not self.available(row):
                    continue
                considered.add(row["image"])
                scan_counts[generator] += 1
                budget -= 1
                if self.pair_control(row, anchors[generator], remaining):
                    paired[generator] += 1
                    print(f"{generator}: {paired[generator]} pairs, remaining {remaining}", flush=True)

        for generator, target in GENERATOR_SEARCH_TARGETS.items():
            candidates = rows_by_generator[generator]
            earlier = [row for row in candidates if row["image"] in known_controls or (
                row["image"] in self.prior_poses and any(
                    short_side(hand["box"]) >= MIN_HAND_SIDE for hand in self.prior_poses[row["image"]]["hands"]
                )
            )]
            earlier.sort(key=lambda row: row["image"] not in known_controls)
            scan(earlier, generator, target, len(earlier))
        # Finish the planned coverage where the two earlier runs found controls.
        # Hard-to-match generators can contribute additional pairs from cached
        # proposals without blocking completion on a fixed generator quota.
        ranked = {}
        for generator in ("mj", "sdxl", "dalle3", "dalle2"):
            if not sum(remaining.values()):
                break
            ranked[generator] = sorted(rows_by_generator[generator], key=self.controls_rank)
            target = GENERATOR_SEARCH_TARGETS[generator]
            scan(ranked[generator], generator, target, attempts)
        for generator in ("mj", "sdxl", "dalle3", "dalle2"):
            if not sum(remaining.values()):
                break
            scan(ranked[generator], generator, QUOTAS["unannotated"], attempts)
        return paired, scan_counts

    def run(self, attempts, known_controls):
        eligible = defaultdict(list)
        for row in self.rows:
            for hand in row["local_hands"]:
                eligible[(hand["level"], size_bin(short_side(hand["box"])))].append((row, hand))
        # Check every eligible training image before selecting whole groups.
        self.scan_group_near_duplicates(self.rows)
        pairs, scans = self.paired_sampling(attempts, known_controls)
        self.rng.shuffle(self.matches)
        reserve = []
        for level in ("severe", "mild"):
            for row, hand in eligible[level, "48_to_79"]:
                if not row["group"] in self.blocked_groups:
                    reserve.append({"image": row["image"], "group": row["group"], "level": level,
                                    "instance_id": hand["instance_id"], "short_side_px": short_side(hand["box"])})
        eligible_counts = {f"{kind}/{bin_name}": len(records) for (kind, bin_name), records in eligible.items()}
        return eligible_counts, reserve, pairs, scans


def render_choices(out, root, choices):
    assets = out / "review" / "images"
    assets.mkdir(parents=True)
    neutral = []
    audit = []
    for choice in choices:
        row = choice.row
        hand_id = anonymous_id(SEED, row, choice.hand_box)
        crop_path = assets / f"{hand_id}-crop.png"
        locator_path = assets / f"{hand_id}-locator.png"
        path = root / row["image"]
        if sha256(path) != row["source_sha256"]:
            raise ValueError(f"Source changed after hashing: {path}")
        with Image.open(path) as source:
            rgb = source.convert("RGB")
            rgb.info.clear()
            crop, square = square_crop(rgb, choice.hand_box)
            crop.save(crop_path, pnginfo=PngInfo())
            locator(rgb, choice.hand_box).save(locator_path, pnginfo=PngInfo())
        item = {
            "hand_id": hand_id,
            "split": "train",
            "group": row["group"],
            "source_sha256": row["source_sha256"],
            "source_size": row["size"],
            "hand_box_xyxy": choice.hand_box,
            "hand_box_status": "draft_pending_human_localization",
            "crop_window_xyxy": square,
            "crop_size": [CROP_PIXELS, CROP_PIXELS],
            "crop_sha256": sha256(crop_path),
            "crop_pixels_sha256": hashlib.sha256(crop.tobytes()).hexdigest(),
            "locator_sha256": sha256(locator_path),
            "crop_image": str(crop_path.relative_to(out / "review").as_posix()),
            "locator_image": str(locator_path.relative_to(out / "review").as_posix()),
            "annotation_version": ANNOTATION_VERSION,
        }
        neutral.append(item)
        audit.append({
            "hand_id": hand_id, "source": choice.kind, "image": row["image"],
            "generator": row["generator"], "annotation": row["annotation"],
            "annotation_sha256": row["annotation_sha256"],
            "original_hand_instance_id": None if choice.annotation is None else choice.annotation["instance_id"],
            "original_hand_box_xyxy": None if choice.annotation is None else choice.annotation["box"],
            "original_level": None if choice.annotation is None else choice.annotation["level"],
            "hand_box_method": choice.method, "evidence": choice.evidence,
            "human_localization": "pending", "human_structure_label": None,
        })
    return neutral, audit


def write_page(directory, rows):
    with (directory / "index.html").open("x", encoding="utf-8") as page:
        page.write("""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HAD 单手定位盲审</title>
<style>
body {max-width: 1150px; margin: 2rem auto; padding: 0 1rem; color: #17202b; font: 16px/1.6 system-ui, sans-serif;}
header p {max-width: 69ch;}
article {border-top: 1px solid #d6dbe2; margin-top: 1.75rem;}
.views {display: grid; grid-template-columns: 1fr 1fr; gap: 1rem;}
figure {margin: 0; min-width: 0;}
img {max-width: 100%; max-height: 520px; display: block; object-fit: contain; object-position: left;}
figcaption {margin-top: .35rem;}
@media (max-width: 600px) {.views {grid-template-columns: 1fr;}}
</style>
<header>
<h1>HAD 单手定位盲审</h1>
<p>先看左侧整图里的黄框，确认指定的是哪只手。再看无标记裁片，检查是否包含手腕、掌缘、可见手指和遮挡物。点击图片可查看完整像素。</p>
<p>请用匿名编号记录定位结果与可见依据。错人、错手或两手无法区分时，注明需要补框。握拳、并指或遮挡本身不能判为结构异常。可判性与画质单独记录。</p>
</header>
<main>
""")
        for item in rows:
            hand_id = item["hand_id"]
            page.write(f"""<article id="{hand_id}">
<h2>{hand_id}</h2>
<div class="views">
<figure><a href="{item['locator_image']}"><img loading="lazy" src="{item['locator_image']}" alt="整图中的手部定位"></a><figcaption>定位整图</figcaption></figure>
<figure><a href="{item['crop_image']}"><img loading="lazy" src="{item['crop_image']}" alt="无标记手部裁片"></a><figcaption>无标记裁片</figcaption></figure>
</div>
</article>
""")
        page.write("</main>\n</html>\n")


def generate(args):
    import numpy as np

    sys.path.insert(0, str(args.project))
    from src.evaluation import sdpose

    if args.device.startswith("cuda") and not args.device_uuid:
        raise ValueError("Provide the physical GPU UUID used with CUDA_VISIBLE_DEVICES")
    if args.device.startswith("cuda") and os.environ.get("CUDA_VISIBLE_DEVICES") != args.device_uuid:
        raise ValueError("CUDA_VISIBLE_DEVICES must bind exactly the recorded GPU UUID")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    args.output.mkdir(exist_ok=False)
    audit_dir = args.output / "audit"
    audit_dir.mkdir()
    rows = read_rows(args.inventory / "population.jsonl")
    population = json.loads((args.inventory / "population_stats.json").read_text(encoding="utf-8"))
    if population["population_sha256"] != sha256(args.inventory / "population.jsonl"):
        raise ValueError("Population manifest checksum mismatch")
    prior_poses = read_rows(args.prior_pose_cache) if args.prior_pose_cache else []
    known_controls = {row["image"] for row in read_rows(args.prior_review_labels) if row["source"] == "unannotated"} \
        if args.prior_review_labels else set()
    runtime = sdpose.load_scoring_runtime(device=args.device)
    write_json(args.output / "source.json", json.loads((args.inventory / "source.json").read_text(encoding="utf-8")))
    with (audit_dir / "pose_proposals.jsonl").open("x", encoding="utf-8") as pose_log, \
            (audit_dir / "accepted_proposals_private.jsonl").open("x", encoding="utf-8") as accepted_log:
        select = Selector(args.dataset, rows, sdpose, runtime, np, pose_log, accepted_log, prior_poses)
        eligible, reserve, pairs, scans = select.run(args.max_attempts, known_controls)
    neutral, original = render_choices(args.output, args.dataset, select.matches)
    write_page(args.output / "review", neutral)
    write_rows(args.output / "candidates.jsonl", neutral)
    write_rows(audit_dir / "original_labels.jsonl", original)
    write_rows(audit_dir / "candidate_exclusions.jsonl", select.exclusions)
    write_rows(audit_dir / "manual_boxes_pending.jsonl",
               [{"hand_id": item["hand_id"], "status": DRAFT, "method": item["hand_box_method"]}
                for item in original])
    write_rows(audit_dir / "small_hand_reserve_48_to_79.jsonl", reserve)

    counts = Counter(choice.kind for choice in select.matches)
    positive_bins = Counter(f"{choice.kind}/{size_bin(short_side(choice.annotation['box']))}"
                            for choice in select.matches if choice.annotation is not None)
    write_json(args.output / "split_audit.json", {
        "population_inventory": str(args.inventory),
        "population": population,
        "candidate_counts": {key: counts[key] for key in QUOTAS},
        "planned_counts": QUOTAS,
        "candidate_shortfalls": {key: QUOTAS[key] - counts[key] for key in QUOTAS},
        "candidate_generators_by_origin": {
            origin: Counter(choice.row["generator"] for choice in select.matches if choice.kind == origin)
            for origin in QUOTAS
        },
        "matched_unannotated_scales": [
            {"hand_id": item["hand_id"],
             "hand_short_side_px": short_side(choice.hand_box),
             "reference_short_side_px": choice.evidence["reference_hand_short_side"],
             "source_size": choice.row["size"], "reference_size": choice.evidence["reference_image_size"]}
            for item, choice in zip(neutral, select.matches) if choice.kind == "unannotated"
        ],
        "localization_methods": Counter(choice.method for choice in select.matches),
        "pose_scanned_images": len(select.cache),
        "prior_pose_cache": {"path": str(args.prior_pose_cache), "sha256": sha256(args.prior_pose_cache),
                             "available": len(prior_poses), "reused": select.reused_pose_rows}
        if args.prior_pose_cache else None,
        "prior_review_labels": {"path": str(args.prior_review_labels), "sha256": sha256(args.prior_review_labels),
                                "known_control_sources": len(known_controls)}
        if args.prior_review_labels else None,
        "pose_min_person_area_px2": MIN_PERSON_AREA,
        "new_control_scan_budget_per_generator_pass": args.max_attempts,
        "unannotated_search_targets_by_generator": GENERATOR_SEARCH_TARGETS,
        "unannotated_pairs_by_generator": pairs,
        "unannotated_source_images_scanned_by_generator": scans,
        "unannotated_matching": {
            "generation_and_image_scale": "same generator, each original dimension within 1/1.35 to 1.35 times",
            "hand_scale": "short side >=80 px and 0.60 to 1.67 times paired annotation proposal",
            "unannotated_ranking": "prompt keywords only guide search order, never hand status or labels",
            "pairing": "control-first, select an independently eligible annotated reference after verifying both scales; one-to-one",
            "generator_targets": "pilot coverage used to finish candidate quotas; not a frequency estimate",
        },
        "human_localizations_verified": 0,
        "human_labels_verified": 0,
        "manual_box_fallback_count": sum(choice.method == "had_anchor_search_region_needs_manual_box"
                                         for choice in select.matches),
        "split_seed": SEED,
        "annotated_scale_sampling": {
            name: {"eligible_before_dhash_screen": denominator, "selected": positive_bins[name],
                   "sample_rate": positive_bins[name] / denominator}
            for name, denominator in sorted(eligible.items())
        },
        "small_hand_reserve_count": len(reserve),
        "unannotated_scale_denominator": "未知。原始标注不提供全部未标手，不能计算全池入选率。",
        "phash": {
            "method": "64-bit luminance dHash", "hamming_distance_max": PHASH_MAX_DISTANCE,
            "images_checked_against_held_out": len(select.near_duplicate_checks),
            "blocked_training_prompt_groups": len(select.blocked_groups),
            "rejected_crop_near_duplicate_pairs": select.crop_near_duplicates,
            "image_conflicts": "audit/candidate_exclusions.jsonl",
        },
        "cross_split_limits": [
            "HAD 无可靠人物 ID。本阶段按提示词、原图文件 SHA256 和候选原图感知哈希筛查。",
            "开发集与封存测试集没有裁片。裁片 SHA256 和感知哈希只在本批候选内检查。",
            "候选无人工结构标签。未标手可能有结构缺陷。",
        ],
        "pose_backend": "sdpose",
        "pose_device": args.device,
        "pose_device_uuid": args.device_uuid,
        "pose_slot_order": "geometry",
        "pose_score_threshold": sdpose.DEFAULT_SCORE_THRESHOLD,
        "pose_model": sdpose.scoring_identity(),
        "pose_proposals_sha256": sha256(audit_dir / "pose_proposals.jsonl"),
        "pose_wrapper_sha256": sha256(Path(sdpose.__file__)),
        "review_script_sha256": sha256(Path(__file__)),
        "stage": "stage_1_pending_human_review",
    })
    print(f"Saved {len(neutral)} proposals to {args.output}: {dict(counts)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--device-uuid")
    parser.add_argument("--max-attempts", type=int, default=65)
    parser.add_argument("--prior-pose-cache", type=Path, help="Frozen pose_proposals.jsonl from this exact backend and threshold")
    parser.add_argument("--prior-review-labels", type=Path, help="Previous supervisor manifest, used only to prioritize control search")
    generate(parser.parse_args())


if __name__ == "__main__":
    main()
