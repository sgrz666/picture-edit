"""Stage 2 pool locking, dev/train candidate sampling via SDPose+YOLO11x, and full+crop dedup audit."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import random
import sys

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from had_stage2_common import (
    CROP_PIXELS,
    DEV_QUOTAS,
    EXPECTED_GPU_UUID,
    MIN_HAND_SIDE,
    PHASH_MAX_DISTANCE,
    PILOT_QUOTAS,
    POPULATION_SHA256,
    ROOT,
    SEALED_TEST_QUOTAS,
    SEED,
    STAGE1_V2_FIXED_INPUTS,
    box_area,
    build_usage_document,
    crop_oob_fraction,
    d_distance,
    deterministic_id_digest,
    dhash,
    intersect,
    other_had_hands_in_crop,
    other_pose_hands_in_crop,
    read_rows,
    sha256,
    short_side,
    size_bin,
    square_crop,
    summarize_confounders,
    write_json,
    write_rows,
)
from review import (
    ANNOTATION_VERSION,
    DRAFT,
    HAND_CUES,
    HAND_MATCH_RATIO,
    IMAGE_MATCH_RATIO,
    MIN_PERSON_AREA,
    PROJECT,
    SLOTS,
    Choice,
    anonymous_id,
    dhash_shards,
    enclosing,
    expand,
    locator,
)


def build_dhash_index(rows: list[dict], field: str = "dhash64") -> tuple[list[tuple[int, dict]], dict]:
    items = [(int(r[field], 16), r) for r in rows]
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, (fp, _) in enumerate(items):
        for shard in dhash_shards(fp):
            buckets[shard].append(idx)
    return items, buckets


def query_dhash_neighbors(
    fp: int,
    items: list[tuple[int, dict]],
    buckets: dict,
    max_distance: int = PHASH_MAX_DISTANCE,
) -> list[tuple[int, dict]]:
    candidate_idxs = {idx for shard in dhash_shards(fp) for idx in buckets.get(shard, ())}
    hits = []
    for idx in sorted(candidate_idxs):
        other_fp, other_row = items[idx]
        dist = d_distance(fp, other_fp)
        if dist <= max_distance:
            hits.append((dist, other_row))
    return hits


def pool_scale_stats(rows: list[dict]) -> dict:
    groups_all = {r["group"] for r in rows}
    groups_ge80 = set()
    groups_48_79 = set()
    groups_ge80_sev = set()
    groups_ge80_mild = set()
    groups_ge80_isolated_sev = set()
    groups_ge80_isolated_mild = set()
    boxes_by_level_bin = Counter()
    small_48_79_by_gen_level = Counter()
    ge80_by_gen_level = Counter()

    for r in rows:
        for h in r["local_hands"]:
            side = short_side(h["box"])
            sbin = size_bin(side)
            level = h["level"]
            boxes_by_level_bin[f"{level}/{sbin}"] += 1
            if sbin == "ge80":
                groups_ge80.add(r["group"])
                ge80_by_gen_level[f"{r['generator']}/{level}"] += 1
                win = _crop_window_only(h["box"])
                others = other_had_hands_in_crop(win, r["local_hands"], target_instance_id=h["instance_id"])
                if level == "severe":
                    groups_ge80_sev.add(r["group"])
                    if not others:
                        groups_ge80_isolated_sev.add(r["group"])
                elif level == "mild":
                    groups_ge80_mild.add(r["group"])
                    if not others:
                        groups_ge80_isolated_mild.add(r["group"])
            elif sbin == "48_to_79":
                groups_48_79.add(r["group"])
                small_48_79_by_gen_level[f"{r['generator']}/{level}"] += 1

    return {
        "images": len(rows),
        "groups": len(groups_all),
        "generators": dict(sorted(Counter(r["generator"] for r in rows).items())),
        "groups_with_ge80_annotated_hand": len(groups_ge80),
        "groups_with_ge80_severe": len(groups_ge80_sev),
        "groups_with_ge80_mild": len(groups_ge80_mild),
        "groups_with_ge80_isolated_severe_no_other_had_in_crop": len(groups_ge80_isolated_sev),
        "groups_with_ge80_isolated_mild_no_other_had_in_crop": len(groups_ge80_isolated_mild),
        "groups_with_48_to_79_small_hand": len(groups_48_79),
        "boxes_by_level_and_size_bin": dict(sorted(boxes_by_level_bin.items())),
        "ge80_boxes_by_generator_and_level": dict(sorted(ge80_by_gen_level.items())),
        "small_48_to_79_boxes_by_generator_and_level": dict(sorted(small_48_79_by_gen_level.items())),
    }


def _crop_window_only(hand_box: list[float]) -> list[float]:
    x1, y1, x2, y2 = hand_box
    side = 1.8 * max(x2 - x1, y2 - y1)
    left = (x1 + x2 - side) / 2.0
    top = (y1 + y2 - side) / 2.0
    return [left, top, left + side, top + side]


def verify_cross_pool_isolation(
    train_rows: list[dict],
    dev_rows: list[dict],
    test_rows: list[dict],
    max_distance: int = PHASH_MAX_DISTANCE,
) -> dict:
    """Verify zero group, source SHA256, and dHash <=4 leakage across locked pools."""
    pools = {"train": train_rows, "dev": dev_rows, "test": test_rows}
    group_sets = {k: {r["group"] for r in v} for k, v in pools.items()}
    sha_sets = {k: {r["source_sha256"] for r in v} for k, v in pools.items()}

    group_overlaps = {}
    sha_overlaps = {}
    dhash_overlaps = {}
    for left, right in (("train", "dev"), ("train", "test"), ("dev", "test")):
        pair_key = f"{left}_vs_{right}"
        group_overlaps[pair_key] = len(group_sets[left] & group_sets[right])
        sha_overlaps[pair_key] = len(sha_sets[left] & sha_sets[right])
        items_r, buckets_r = build_dhash_index(pools[right], "dhash64")
        hits = 0
        for row in pools[left]:
            neighbors = query_dhash_neighbors(int(row["dhash64"], 16), items_r, buckets_r, max_distance)
            hits += len(neighbors)
        dhash_overlaps[pair_key] = hits

    if any(group_overlaps.values()) or any(sha_overlaps.values()) or any(dhash_overlaps.values()):
        raise ValueError(
            f"Cross-pool isolation check failed: groups={group_overlaps}, "
            f"shas={sha_overlaps}, dhash={dhash_overlaps}"
        )
    return {
        "prompt_group_overlaps": group_overlaps,
        "source_sha256_overlaps": sha_overlaps,
        "full_image_dhash_le4_overlaps": dhash_overlaps,
        "dhash_threshold": max_distance,
    }


def lock_pools(
    *,
    stage1_v2_dir: Path,
    output_dir: Path,
    dataset_root: Path = ROOT,
    hadm_repo_dir: Path | None = None,
    verify_stage1_shas: bool = True,
) -> dict:
    """Lock clean train, dev_eligible, and sealed test pools into splits.lock.json + usage.json."""
    if verify_stage1_shas:
        for rel_path, expected_sha in STAGE1_V2_FIXED_INPUTS.items():
            actual = sha256(stage1_v2_dir / rel_path)
            if actual != expected_sha:
                raise ValueError(f"Fixed Stage 1 v2 input SHA256 mismatch for {rel_path}: {actual} != {expected_sha}")

    split_audit = json.loads((stage1_v2_dir / "split_audit.json").read_text(encoding="utf-8"))
    inventory_dir = Path(split_audit["population_inventory"])
    population_path = inventory_dir / "population.jsonl"
    pop_sha = sha256(population_path)
    if verify_stage1_shas and pop_sha != POPULATION_SHA256:
        raise ValueError(f"population.jsonl SHA256 mismatch: {pop_sha} != {POPULATION_SHA256}")

    population = read_rows(population_path)
    exclusions = read_rows(stage1_v2_dir / "audit" / "candidate_exclusions.jsonl")
    dev_eligible = read_rows(stage1_v2_dir / "audit" / "dev_eligible.jsonl")
    stage1_cands = read_rows(stage1_v2_dir / "candidates.jsonl")

    blocked_train_groups = {
        r["group"] for r in exclusions if r.get("reason") == "held_out_full_image_dhash_pending_review"
    }
    train_clean = [
        r for r in population
        if r["split"] == "train" and not r["exclusions"] and r["group"] not in blocked_train_groups
    ]
    test_sealed = [r for r in population if r["split"] == "test" and not r["exclusions"]]

    # Verify dev_eligible is strictly a subset of population active dev rows.
    pop_dev_by_img = {r["image"]: r for r in population if r["split"] == "dev" and not r["exclusions"]}
    for row in dev_eligible:
        ref = pop_dev_by_img.get(row["image"])
        if ref is None or ref["source_sha256"] != row["source_sha256"] or ref["group"] != row["group"]:
            raise ValueError(f"dev_eligible row disagrees with population.jsonl: {row['image']}")

    if verify_stage1_shas:
        if len(blocked_train_groups) != 493:
            raise ValueError(f"Expected 493 held train groups, got {len(blocked_train_groups)}")
        if len({r["group"] for r in train_clean}) != 3982 or len(train_clean) != 19960:
            raise ValueError(f"Unexpected clean train pool size: {len(train_clean)}")
        if len({r["group"] for r in dev_eligible}) != 474 or len(dev_eligible) != 2431:
            raise ValueError(f"Unexpected dev_eligible pool size: {len(dev_eligible)}")
        if len({r["group"] for r in test_sealed}) != 1241 or len(test_sealed) != 4180:
            raise ValueError(f"Unexpected sealed test pool size: {len(test_sealed)}")

    isolation = verify_cross_pool_isolation(train_clean, dev_eligible, test_sealed)

    audit_dir = output_dir / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    # Deterministic sampling order locked under SEED = 20270101.
    stage1_groups = {c["group"] for c in stage1_cands}
    train_residual_groups = sorted({r["group"] for r in train_clean} - stage1_groups)
    dev_groups = sorted({r["group"] for r in dev_eligible})
    test_groups = sorted({r["group"] for r in test_sealed})
    random.Random(SEED).shuffle(train_residual_groups)
    random.Random(SEED).shuffle(dev_groups)

    train_pool_path = audit_dir / "train_pool_clean.jsonl"
    dev_pool_path = audit_dir / "dev_pool_eligible.jsonl"
    sealed_lock_path = audit_dir / "sealed_test_lock.jsonl"
    for p in (train_pool_path, dev_pool_path, sealed_lock_path):
        if p.exists():
            p.unlink()
    write_rows(train_pool_path, train_clean)
    write_rows(dev_pool_path, dev_eligible)
    # Sealed test lock contains ONLY group/SHA256/dhash64 for leakage prevention — zero labels/images!
    write_rows(
        sealed_lock_path,
        [
            {"group": r["group"], "source_sha256": r["source_sha256"], "dhash64": r["dhash64"]}
            for r in sorted(test_sealed, key=lambda x: (x["group"], x["source_sha256"]))
        ],
    )

    train_stats = pool_scale_stats(train_clean)
    dev_stats = pool_scale_stats(dev_eligible)
    test_stats = pool_scale_stats(test_sealed)

    splits_lock = {
        "schema_version": "had-splits-lock-v2",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "stage1_v2_dir": str(stage1_v2_dir),
        "population_inventory": str(inventory_dir),
        "fixed_inputs_sha256": {
            "population.jsonl": pop_sha,
            "stage1_v2_candidates.jsonl": sha256(stage1_v2_dir / "candidates.jsonl"),
            "stage1_v2_dev_eligible.jsonl": sha256(stage1_v2_dir / "audit" / "dev_eligible.jsonl"),
            "stage1_v2_candidate_exclusions.jsonl": sha256(stage1_v2_dir / "audit" / "candidate_exclusions.jsonl"),
        },
        "quarantine": {
            "held_train_groups_dhash_pending_review": len(blocked_train_groups),
            "held_dev_groups_dhash_pending_review": int(split_audit["dev_test"]["dev_groups_held"]),
            "held_dev_images_dhash_pending_review": int(split_audit["dev_test"]["dev_images_held"]),
        },
        "pools": {
            "train_clean": {
                **train_stats,
                "stage1_v2_used_groups": len(stage1_groups),
                "residual_unused_groups": len(train_residual_groups),
                "residual_group_order_sha256": deterministic_id_digest(train_residual_groups),
                "pool_file": str(train_pool_path),
                "pool_sha256": sha256(train_pool_path),
                "pilot_target_quotas": PILOT_QUOTAS,
            },
            "dev_eligible": {
                **dev_stats,
                "group_order_sha256": deterministic_id_digest(dev_groups),
                "pool_file": str(dev_pool_path),
                "pool_sha256": sha256(dev_pool_path),
                "target_quotas": DEV_QUOTAS,
            },
            "sealed_test": {
                "images": test_stats["images"],
                "groups": test_stats["groups"],
                "generators": test_stats["generators"],
                "groups_with_ge80_annotated_hand": test_stats["groups_with_ge80_annotated_hand"],
                "groups_with_48_to_79_small_hand": test_stats["groups_with_48_to_79_small_hand"],
                "group_set_sha256": deterministic_id_digest(test_groups),
                "lock_file": str(sealed_lock_path),
                "lock_sha256": sha256(sealed_lock_path),
                "future_target_quotas": SEALED_TEST_QUOTAS,
                "status": "sealed_metadata_only_no_crops_no_answers_read",
            },
        },
        "cross_pool_isolation": isolation,
        "limitations": [
            "HAD 缺乏可靠的人物 ID、任务 ID 与候选组独立 ID；本关按提示词组、原图 SHA256 与整图 64-bit dHash (≤4) 隔离。",
            "封存测试集尚无 448×448 手部裁片，本关只锁组摘要并核验整图无泄漏，裁片级排重在正式对照前由评测方补验。",
            "小手 (48–79 px) 仅记录独立统计，主补采优先使用短边 ≥80 px 手位。",
        ],
    }
    lock_path = output_dir / "splits.lock.json"
    if lock_path.exists():
        lock_path.unlink()
    write_json(lock_path, splits_lock)

    usage_doc = build_usage_document(dataset_root=dataset_root, hadm_repo_dir=hadm_repo_dir)
    usage_path = output_dir / "usage.json"
    if usage_path.exists():
        usage_path.unlink()
    write_json(usage_path, usage_doc)
    return splits_lock


class PoolSampler:
    """Deterministic SDPose+YOLO11x candidate sampler for dev batch 1 and train/dev replenishment."""

    def __init__(
        self,
        *,
        dataset_root: Path,
        split_name: str,
        pool_rows: list[dict],
        other_pool_rows: list[dict],
        sealed_lock_rows: list[dict],
        existing_manifests: list[dict],
        existing_crop_hashes: set[str],
        existing_crop_dhashes: list[tuple[str, int]],
        sdpose_module,
        sdpose_runtime,
        np_module,
        pose_log,
        prior_pose_rows: list[dict],
        seed: int = SEED,
        prefer_single_hand_positives: bool = True,
    ):
        self.root = dataset_root
        self.split_name = split_name
        self.sdpose = sdpose_module
        self.runtime = sdpose_runtime
        self.np = np_module
        self.pose_log = pose_log
        self.seed = seed
        self.prefer_single_hand_positives = prefer_single_hand_positives
        self.rng = random.Random(seed)

        self.rows = list(pool_rows)
        self.rng.shuffle(self.rows)

        # Cross-split full-image dHash guard (other active pool + sealed test lock).
        self.guard_rows = list(other_pool_rows) + list(sealed_lock_rows)
        self.guard_items, self.guard_buckets = build_dhash_index(self.guard_rows, "dhash64")

        self.selected_groups = {m["group"] for m in existing_manifests}
        self.selected_source_shas = {m["source_sha256"] for m in existing_manifests}
        self.selected_full_dhashes: list[tuple[str, int]] = []
        for m in existing_manifests:
            if "dhash64" in m:
                self.selected_full_dhashes.append((m["hand_id"], int(m["dhash64"], 16)))
        self.selected_crop_pixels = set(existing_crop_hashes)
        self.selected_crop_dhashes = list(existing_crop_dhashes)

        self.prior_poses = {r["image"]: r for r in prior_pose_rows}
        self.pose_cache: dict[str, tuple[list[dict], int]] = {}
        self.reused_pose_rows = 0
        self.matches: list[Choice] = []
        self.exclusions: list[dict] = []
        self.exclusion_keys: set[tuple[str, str]] = set()

    def exclude(self, row: dict, reason: str, **details):
        key = (row["image"], reason)
        if key not in self.exclusion_keys:
            self.exclusion_keys.add(key)
            self.exclusions.append({"image": row["image"], "group": row["group"], "reason": reason, **details})

    def available(self, row: dict) -> bool:
        if row["group"] in self.selected_groups or row["source_sha256"] in self.selected_source_shas:
            return False
        fp = int(row["dhash64"], 16)
        guard_hits = query_dhash_neighbors(fp, self.guard_items, self.guard_buckets, PHASH_MAX_DISTANCE)
        if guard_hits:
            self.exclude(row, "cross_split_full_image_dhash_le4", distance=guard_hits[0][0])
            return False
        for prior_label, prior_fp in self.selected_full_dhashes:
            dist = d_distance(fp, prior_fp)
            if dist <= PHASH_MAX_DISTANCE:
                self.exclude(row, "candidate_full_image_dhash_le4", other=prior_label, distance=dist)
                return False
        return True

    def pose_hands(self, row: dict) -> tuple[list[dict], int]:
        if row["image"] not in self.pose_cache:
            cached = self.prior_poses.get(row["image"])
            if cached is not None:
                if cached["source_sha256"] != row["source_sha256"]:
                    raise ValueError(f"Pose cache SHA mismatch: {row['image']}")
                self.reused_pose_rows += 1
                return self._record_pose(
                    row, cached["hands"], cached["raw_persons_detected"], cached["fg_persons_detected"], "validated_prior"
                )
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
                    predicted.append({
                        "box": box,
                        "side": side,
                        "person_index": person_index,
                        "valid_joints": int(valid.sum()),
                        "valid_fingertips": int(valid[tips].sum()),
                        "wrist": [float(v) for v in points[0]],
                    })
            return self._record_pose(row, predicted, detected_people, len(people), "current_run")
        return self.pose_cache[row["image"]]

    def _record_pose(self, row, hands, detected_people, fg_people, provenance):
        res = (hands, detected_people)
        self.pose_cache[row["image"]] = res
        self.pose_log.write(
            json.dumps(
                {
                    "image": row["image"],
                    "source_sha256": row["source_sha256"],
                    "hands": hands,
                    "raw_persons_detected": detected_people,
                    "fg_persons_detected": fg_people,
                    "provenance": provenance,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        self.pose_log.flush()
        if len(self.pose_cache) % 25 == 0:
            print(
                f"[{self.split_name}] SDPose inspected {len(self.pose_cache)} images, selected {len(self.matches)}",
                flush=True,
            )
        return res

    def check_crop_identity(self, choice: Choice, extra_crop=None):
        with Image.open(self.root / choice.row["image"]) as original:
            crop, window = square_crop(original.convert("RGB"), choice.hand_box)
        # Strictly enforce zero HAD hand intersection inside the FULL 1.8x crop window for unannotated controls!
        if choice.kind == "unannotated":
            hits = other_had_hands_in_crop(window, choice.row["local_hands"])
            if hits:
                self.exclude(choice.row, "unannotated_crop_window_intersects_had_hand", hits=len(hits))
                return None
        pixel_hash = hashlib.sha256(crop.tobytes()).hexdigest()
        if pixel_hash in self.selected_crop_pixels or (extra_crop and pixel_hash == extra_crop[0]):
            self.exclude(choice.row, "duplicate_crop_pixels_sha256")
            return None
        fp = int(dhash(crop), 16)
        cmp_list = self.selected_crop_dhashes if extra_crop is None else [*self.selected_crop_dhashes, extra_crop[1]]
        for other_label, other_fp in cmp_list:
            dist = d_distance(fp, other_fp)
            if dist <= PHASH_MAX_DISTANCE:
                self.exclude(choice.row, "candidate_crop_dhash_le4", other=other_label, distance=dist)
                return None
        return pixel_hash, (choice.row["image"], fp), window

    def accept(self, choice: Choice, identity):
        pixel_hash, crop_fp, _ = identity
        self.selected_crop_pixels.add(pixel_hash)
        self.selected_crop_dhashes.append(crop_fp)
        self.selected_groups.add(choice.row["group"])
        self.selected_source_shas.add(choice.row["source_sha256"])
        self.selected_full_dhashes.append((choice.row["image"], int(choice.row["dhash64"], 16)))
        self.matches.append(choice)

    def annotated_choice(self, row: dict, annotation: dict) -> Choice:
        raw_box = annotation["box"]
        predicted, people = self.pose_hands(row)
        matches = [
            (intersect(raw_box, hand["box"]) / min(box_area(raw_box), box_area(hand["box"])), hand)
            for hand in predicted
            if intersect(raw_box, hand["box"]) > 0
        ]
        matches.sort(key=lambda entry: entry[0], reverse=True)
        if matches and matches[0][0] >= 0.35 and (len(matches) == 1 or matches[0][0] - matches[1][0] >= 0.12):
            overlap, hand = matches[0]
            box = enclosing(hand["box"], expand(raw_box, 0, row["size"]))
            method = "sdpose_proposal_matched_had_anchor"
            evidence = {"pose": hand, "anchor_overlap": overlap, "person_detections": people}
        else:
            box = expand(raw_box, 0.18, row["size"])
            method = "had_anchor_search_region_needs_manual_box"
            evidence = {"proposed_hands": len(predicted), "person_detections": people, "manual_box_required": True}
        win = _crop_window_only(box)
        other_had = other_had_hands_in_crop(win, row["local_hands"], target_instance_id=annotation["instance_id"])
        other_pose = other_pose_hands_in_crop(win, box, predicted)
        evidence["other_had_in_crop"] = len(other_had)
        evidence["other_pose_in_crop"] = len(other_pose)
        return Choice(row, annotation["level"], box, annotation, method, evidence)

    def control_hands(self, row: dict) -> list[tuple[dict, int, float, int]]:
        predicted, people = self.pose_hands(row)
        hands = []
        for hand in predicted:
            box = hand["box"]
            if short_side(box) < MIN_HAND_SIDE:
                continue
            win = _crop_window_only(box)
            if other_had_hands_in_crop(win, row["local_hands"]):
                continue
            contact = max(
                (intersect(box, other["box"]) / box_area(box) for other in predicted if other is not hand),
                default=0.0,
            )
            other_pose = len(other_pose_hands_in_crop(win, box, predicted))
            hands.append((hand, people, contact, other_pose))
        # Prioritize hard-normal hands: fewer fingertips (grip/fist/occlusion) or benign neighbor-hand contact!
        return sorted(
            hands,
            key=lambda e: (not (e[0]["valid_fingertips"] <= 3 or e[2] > 0.03 or e[3] > 0), -e[3], -e[2]),
        )

    def controls_rank(self, row: dict) -> int:
        hands = row["local_hands"]
        has_large_anchor = any(short_side(h["box"]) >= MIN_HAND_SIDE for h in hands)
        doc = json.loads((self.root / row["annotation"]).read_bytes())
        hand_cue = HAND_CUES.search(doc["image"]["prompt"]) is not None
        if not hands and hand_cue:
            return 0
        if not hands:
            return 1
        if len(hands) == 1 and hand_cue:
            return 2
        if has_large_anchor:
            return 3
        return 4

    @staticmethod
    def image_scale_distance(first: dict, second: dict) -> list[float]:
        return [abs(math.log(a / b)) for a, b in zip(first["size"], second["size"])]

    def sample(
        self,
        *,
        severe_target: int,
        mild_target: int,
        unannotated_target: int,
        max_attempts_per_generator: int = 120,
    ) -> dict:
        # Build anchor pools by generator, preferring isolated single-hand positives first!
        anchors_by_gen: dict[str, list[tuple[int, dict, dict]]] = defaultdict(list)
        for row in self.rows:
            for ann in row["local_hands"]:
                if ann["level"] in ("severe", "mild") and short_side(ann["box"]) >= MIN_HAND_SIDE:
                    win = _crop_window_only(ann["box"])
                    other_had = len(other_had_hands_in_crop(win, row["local_hands"], target_instance_id=ann["instance_id"]))
                    oob_pen = 1 if crop_oob_fraction(win, row["size"]) >= 0.20 else 0
                    priority = (other_had, oob_pen) if self.prefer_single_hand_positives else (0, oob_pen)
                    anchors_by_gen[row["generator"]].append((priority[0] * 10 + priority[1], row, ann))
        for gen in anchors_by_gen:
            anchors_by_gen[gen].sort(key=lambda item: item[0])

        remaining = {"severe": severe_target, "mild": mild_target, "unannotated": unannotated_target}
        paired_target = min(severe_target + mild_target, unannotated_target)
        paired_done = 0
        scans = Counter()

        # Phase 1: Paired generator+scale sampling (unannotated control <-> severe/mild anchor).
        if paired_target > 0:
            rows_by_gen: dict[str, list[dict]] = defaultdict(list)
            for row in self.rows:
                if row["generator"] in anchors_by_gen and not row["global_hand_issue"]:
                    rows_by_gen[row["generator"]].append(row)
            # Target proportional generator allocation matching available >=80px anchors.
            gen_order = sorted(
                rows_by_gen.keys(),
                key=lambda g: len({r["group"] for _, r, _ in anchors_by_gen[g]}),
                reverse=True,
            )
            ranked_by_gen = {g: sorted(rows_by_gen[g], key=self.controls_rank) for g in gen_order}
            # Round-robin across generators so no single generator monopolizes the dev/replenish batch.
            gen_cursors = {g: 0 for g in gen_order}
            gen_budget = {g: max_attempts_per_generator for g in gen_order}
            made_progress = True
            while paired_done < paired_target and (remaining["severe"] + remaining["mild"]) > 0 and made_progress:
                made_progress = False
                for gen in gen_order:
                    if paired_done >= paired_target or (remaining["severe"] + remaining["mild"]) <= 0:
                        break
                    while gen_cursors[gen] < len(ranked_by_gen[gen]) and gen_budget[gen] > 0:
                        row = ranked_by_gen[gen][gen_cursors[gen]]
                        gen_cursors[gen] += 1
                        if not self.available(row):
                            continue
                        gen_budget[gen] -= 1
                        scans[gen] += 1
                        if self._try_pair_control(row, anchors_by_gen[gen], remaining):
                            paired_done += 1
                            made_progress = True
                            break

        # Phase 2: Independent replenishment for any remaining positive or unannotated targets.
        for level in ("severe", "mild"):
            if remaining[level] <= 0:
                continue
            all_anchors = [
                (prio, row, ann)
                for gen_list in anchors_by_gen.values()
                for prio, row, ann in gen_list
                if ann["level"] == level
            ]
            all_anchors.sort(key=lambda x: x[0])
            for _, row, ann in all_anchors:
                if remaining[level] <= 0:
                    break
                if not self.available(row):
                    continue
                choice = self.annotated_choice(row, ann)
                ident = self.check_crop_identity(choice)
                if not ident:
                    continue
                self.accept(choice, ident)
                remaining[level] -= 1

        if remaining["unannotated"] > 0:
            ctrl_rows = sorted(
                [r for r in self.rows if not r["global_hand_issue"]],
                key=self.controls_rank,
            )
            attempts = 0
            for row in ctrl_rows:
                if remaining["unannotated"] <= 0 or attempts >= max_attempts_per_generator * 4:
                    break
                if not self.available(row):
                    continue
                attempts += 1
                scans[row["generator"]] += 1
                for hand, people, contact, other_pose in self.control_hands(row):
                    ctrl = Choice(
                        row,
                        "unannotated",
                        hand["box"],
                        None,
                        "sdpose_unannotated_proposal",
                        {
                            "pose": hand,
                            "person_detections": people,
                            "nearby_proposal_overlap_fraction": contact,
                            "other_had_in_crop": 0,
                            "other_pose_in_crop": other_pose,
                        },
                    )
                    ident = self.check_crop_identity(ctrl)
                    if ident:
                        self.accept(ctrl, ident)
                        remaining["unannotated"] -= 1
                        break

        self.rng.shuffle(self.matches)
        return {
            "requested": {"severe": severe_target, "mild": mild_target, "unannotated": unannotated_target},
            "selected": dict(Counter(c.kind for c in self.matches)),
            "shortfalls": remaining,
            "paired_count": paired_done,
            "scans_by_generator": dict(scans),
            "pose_scanned_images": len(self.pose_cache),
            "reused_pose_rows": self.reused_pose_rows,
        }

    def _try_pair_control(self, row: dict, anchors: list[tuple[int, dict, dict]], remaining: dict) -> bool:
        for hand, people, contact, other_pose in self.control_hands(row):
            box = hand["box"]
            side = short_side(box)
            ctrl = Choice(row, "unannotated", box, None, "sdpose_unannotated_proposal", {})
            ctrl_ident = self.check_crop_identity(ctrl)
            if not ctrl_ident:
                continue
            candidates = []
            for prio, anchor, ann in anchors:
                level = ann["level"]
                if remaining[level] <= 0 or row["group"] == anchor["group"] or not self.available(anchor):
                    continue
                orig_side = short_side(ann["box"])
                if orig_side > side / HAND_MATCH_RATIO[0]:
                    continue
                img_dist = self.image_scale_distance(row, anchor)
                if max(img_dist) <= math.log(IMAGE_MATCH_RATIO):
                    candidates.append((
                        prio,
                        -remaining[level],
                        abs(math.log(orig_side / side)) + sum(img_dist),
                        anchor,
                        ann,
                    ))
            candidates.sort(key=lambda e: e[:3])
            for _, _, _, anchor, ann in candidates:
                if d_distance(int(row["dhash64"], 16), int(anchor["dhash64"], 16)) <= PHASH_MAX_DISTANCE:
                    self.exclude(row, "pair_full_image_dhash_le4", other_image=anchor["image"])
                    continue
                ref = self.annotated_choice(anchor, ann)
                ref_side = short_side(ref.hand_box)
                ratio = side / ref_side
                if not (HAND_MATCH_RATIO[0] <= ratio <= HAND_MATCH_RATIO[1]):
                    continue
                ref_ident = self.check_crop_identity(ref, extra_crop=ctrl_ident)
                if not ref_ident:
                    continue
                ctrl.evidence = {
                    "pose": hand,
                    "person_detections": people,
                    "reference_generator": anchor["generator"],
                    "reference_image_size": anchor["size"],
                    "reference_hand_short_side": ref_side,
                    "reference_hand_id": anonymous_id(SEED, anchor, ref.hand_box),
                    "nearby_proposal_overlap_fraction": contact,
                    "other_had_in_crop": 0,
                    "other_pose_in_crop": other_pose,
                }
                self.accept(ref, ref_ident)
                self.accept(ctrl, ctrl_ident)
                remaining[ref.kind] -= 1
                remaining["unannotated"] -= 1
                return True
        self.exclude(row, "no_matching_scale_pair")
        return False


def render_sampled_choices(
    *,
    output_dir: Path,
    assets_subdir: str,
    dataset_root: Path,
    split_name: str,
    choices: list[Choice],
) -> tuple[list[dict], list[dict]]:
    assets_dir = output_dir / assets_subdir / "images"
    assets_dir.mkdir(parents=True, exist_ok=True)
    neutral: list[dict] = []
    originals: list[dict] = []
    for choice in choices:
        row = choice.row
        hand_id = anonymous_id(SEED, row, choice.hand_box)
        crop_path = assets_dir / f"{hand_id}-crop.png"
        locator_path = assets_dir / f"{hand_id}-locator.png"
        img_path = dataset_root / row["image"]
        if sha256(img_path) != row["source_sha256"]:
            raise ValueError(f"Source image SHA256 mismatch: {img_path}")
        with Image.open(img_path) as raw:
            rgb = raw.convert("RGB")
            rgb.info.clear()
            crop_img, square = square_crop(rgb, choice.hand_box)
            crop_img.save(crop_path, pnginfo=PngInfo())
            locator(rgb, choice.hand_box).save(locator_path, pnginfo=PngInfo())
        neutral.append({
            "hand_id": hand_id,
            "split": split_name,
            "group": row["group"],
            "source_sha256": row["source_sha256"],
            "source_size": row["size"],
            "hand_box_xyxy": choice.hand_box,
            "hand_box_status": "draft_pending_human_localization",
            "crop_window_xyxy": square,
            "crop_size": [CROP_PIXELS, CROP_PIXELS],
            "crop_sha256": sha256(crop_path),
            "crop_pixels_sha256": hashlib.sha256(crop_img.tobytes()).hexdigest(),
            "locator_sha256": sha256(locator_path),
            "crop_image": f"images/{hand_id}-crop.png",
            "locator_image": f"images/{hand_id}-locator.png",
            "annotation_version": ANNOTATION_VERSION,
        })
        originals.append({
            "hand_id": hand_id,
            "source": choice.kind,
            "image": row["image"],
            "generator": row["generator"],
            "annotation": row["annotation"],
            "annotation_sha256": row["annotation_sha256"],
            "original_hand_instance_id": None if choice.annotation is None else choice.annotation["instance_id"],
            "original_hand_box_xyxy": None if choice.annotation is None else choice.annotation["box"],
            "original_level": None if choice.annotation is None else choice.annotation["level"],
            "hand_box_method": choice.method,
            "evidence": choice.evidence,
            "human_localization": "pending",
            "human_structure_label": None,
        })
    return neutral, originals


def dedup_audit(
    *,
    split_specs: list[tuple[str, Path, Path]],
    population_path: Path,
    sealed_lock_path: Path,
    output_path: Path,
    max_distance: int = PHASH_MAX_DISTANCE,
) -> dict:
    """Exhaustive full-image & crop SHA256 + dHash audit across all generated splits and sealed test."""
    pop_by_sha = {r["source_sha256"]: r for r in read_rows(population_path) if not r["exclusions"]}
    sealed_rows = read_rows(sealed_lock_path)
    sealed_groups = {r["group"] for r in sealed_rows}
    sealed_shas = {r["source_sha256"] for r in sealed_rows}
    sealed_items, sealed_buckets = build_dhash_index(sealed_rows, "dhash64")

    records = []
    for split_name, manifest_path, assets_root in split_specs:
        for row in read_rows(manifest_path):
            crop_p = assets_root / row["crop_image"]
            if not crop_p.is_file():
                raise FileNotFoundError(f"Missing crop PNG during dedup audit: {crop_p}")
            if sha256(crop_p) != row["crop_sha256"]:
                raise ValueError(f"Crop SHA256 mismatch during dedup audit: {row['hand_id']}")
            with Image.open(crop_p) as im:
                if im.size != (CROP_PIXELS, CROP_PIXELS):
                    raise ValueError(f"Wrong crop size for {row['hand_id']}: {im.size}")
                pix_sha = hashlib.sha256(im.tobytes()).hexdigest()
                if pix_sha != row["crop_pixels_sha256"]:
                    raise ValueError(f"Crop pixel SHA256 mismatch: {row['hand_id']}")
                crop_dh = dhash(im)
            pop_row = pop_by_sha.get(row["source_sha256"])
            full_dh = pop_row["dhash64"] if pop_row else row.get("source_dhash64")
            if not full_dh:
                raise ValueError(f"Missing full-image dhash64 for {row['hand_id']}")
            records.append({
                "split": split_name,
                "hand_id": row["hand_id"],
                "group": row["group"],
                "source_sha256": row["source_sha256"],
                "crop_sha256": row["crop_sha256"],
                "crop_pixels_sha256": row["crop_pixels_sha256"],
                "full_dhash64": full_dh,
                "crop_dhash64": crop_dh,
            })

    exact_collisions = defaultdict(list)
    dhash_near_dups = {"full_image": [], "crop_image": [], "vs_sealed_test_full_image": []}

    for left, right in combinations(records, 2):
        same_split = left["split"] == right["split"]
        tag = f"{left['split']}_within" if same_split else f"{left['split']}_vs_{right['split']}"
        for field in ("hand_id", "group", "source_sha256", "crop_sha256", "crop_pixels_sha256"):
            if left[field] == right[field]:
                exact_collisions[field].append({"pair": tag, "left": left["hand_id"], "right": right["hand_id"]})
        fd = d_distance(int(left["full_dhash64"], 16), int(right["full_dhash64"], 16))
        if fd <= max_distance:
            dhash_near_dups["full_image"].append({
                "pair": tag, "left": left["hand_id"], "right": right["hand_id"], "distance": fd,
            })
        cd = d_distance(int(left["crop_dhash64"], 16), int(right["crop_dhash64"], 16))
        if cd <= max_distance:
            dhash_near_dups["crop_image"].append({
                "pair": tag, "left": left["hand_id"], "right": right["hand_id"], "distance": cd,
            })

    sealed_group_hits = []
    sealed_sha_hits = []
    for rec in records:
        if rec["group"] in sealed_groups:
            sealed_group_hits.append(rec["hand_id"])
        if rec["source_sha256"] in sealed_shas:
            sealed_sha_hits.append(rec["hand_id"])
        hits = query_dhash_neighbors(int(rec["full_dhash64"], 16), sealed_items, sealed_buckets, max_distance)
        for dist, _ in hits:
            dhash_near_dups["vs_sealed_test_full_image"].append({
                "split": rec["split"], "hand_id": rec["hand_id"], "distance": dist,
            })

    report = {
        "schema_version": "had-dedup-audit-v2",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "dhash_threshold": max_distance,
        "counts_by_split": dict(Counter(r["split"] for r in records)),
        "total_crops_verified": len(records),
        "sealed_test_images_checked_full_image": len(sealed_rows),
        "exact_collisions": {
            k: len(exact_collisions[k])
            for k in ("hand_id", "group", "source_sha256", "crop_sha256", "crop_pixels_sha256")
        },
        "sealed_test_group_overlaps": len(sealed_group_hits),
        "sealed_test_source_sha256_overlaps": len(sealed_sha_hits),
        "dhash_near_duplicate_counts": {k: len(v) for k, v in dhash_near_dups.items()},
        "dhash_near_duplicate_details": dhash_near_dups,
        "passed": (
            not any(exact_collisions.values())
            and not sealed_group_hits
            and not sealed_sha_hits
            and not any(dhash_near_dups.values())
        ),
        "coverage_and_limits": [
            "已对所有已生成裁片（训练集与开发集）完成整图与 448×448 裁片的 SHA256、像素 SHA256 与 64-bit dHash (≤4) 全量交叉排重。",
            "已对所有已生成候选整图与封存测试集 4,180 张整图完成提示词组、原图 SHA256 与 64-bit dHash (≤4) 全量核验。",
            "HAD 缺乏可靠的人物 ID、任务 ID 与候选组独立 ID；未核人物级重复范围已照实登记。",
            "封存测试集尚无裁片，封存集裁片级排重将在正式对照前由评测方补验。",
        ],
    }
    if output_path.exists():
        output_path.unlink()
    write_json(output_path, report)
    if not report["passed"]:
        raise ValueError(f"Dedup audit failed: {json.dumps(report, ensure_ascii=False)}")
    return report


def run_sample_cli(args):
    import numpy as np

    sys.path.insert(0, str(args.project))
    from src.evaluation import sdpose

    if args.device.startswith("cuda"):
        if not args.device_uuid:
            raise ValueError("Provide --device-uuid when using CUDA")
        if os.environ.get("CUDA_VISIBLE_DEVICES") != args.device_uuid:
            raise ValueError("CUDA_VISIBLE_DEVICES must equal --device-uuid")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    lock = json.loads(args.splits_lock.read_text(encoding="utf-8"))
    if args.split == "dev":
        pool_rows = read_rows(Path(lock["pools"]["dev_eligible"]["pool_file"]))
        other_rows = read_rows(Path(lock["pools"]["train_clean"]["pool_file"]))
    else:
        pool_rows = read_rows(Path(lock["pools"]["train_clean"]["pool_file"]))
        other_rows = read_rows(Path(lock["pools"]["dev_eligible"]["pool_file"]))
    sealed_rows = read_rows(Path(lock["pools"]["sealed_test"]["lock_file"]))

    pop_by_sha = {
        r["source_sha256"]: r
        for r in read_rows(Path(lock["population_inventory"]) / "population.jsonl")
        if not r["exclusions"]
    }
    existing_manifests = []
    existing_crop_hashes = set()
    existing_crop_dhashes = []
    for m_path in args.existing_manifests or []:
        for row in read_rows(m_path):
            enriched = dict(row)
            if row["source_sha256"] in pop_by_sha:
                enriched["dhash64"] = pop_by_sha[row["source_sha256"]]["dhash64"]
            existing_manifests.append(enriched)
            existing_crop_hashes.add(row["crop_pixels_sha256"])
    for crop_dir in args.existing_crop_dirs or []:
        for png in sorted(crop_dir.glob("*-crop.png")):
            with Image.open(png) as im:
                existing_crop_dhashes.append((png.name, int(dhash(im), 16)))

    prior_poses = []
    for cache_path in args.prior_pose_cache or []:
        if cache_path.is_file():
            prior_poses.extend(read_rows(cache_path))

    args.output.mkdir(parents=True, exist_ok=True)
    audit_dir = args.output / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    runtime = sdpose.load_scoring_runtime(device=args.device)
    pose_log_path = audit_dir / f"{args.split}_pose_proposals.jsonl"
    with pose_log_path.open("w", encoding="utf-8") as pose_log:
        sampler = PoolSampler(
            dataset_root=args.dataset,
            split_name=args.split,
            pool_rows=pool_rows,
            other_pool_rows=other_rows,
            sealed_lock_rows=sealed_rows,
            existing_manifests=existing_manifests,
            existing_crop_hashes=existing_crop_hashes,
            existing_crop_dhashes=existing_crop_dhashes,
            sdpose_module=sdpose,
            sdpose_runtime=runtime,
            np_module=np,
            pose_log=pose_log,
            prior_pose_rows=prior_poses,
            seed=args.seed,
            prefer_single_hand_positives=not args.no_prefer_single_hand,
        )
        stats = sampler.sample(
            severe_target=args.severe,
            mild_target=args.mild,
            unannotated_target=args.unannotated,
            max_attempts_per_generator=args.max_attempts,
        )

    assets_subdir = args.review_subdir
    neutral, originals = render_sampled_choices(
        output_dir=args.output,
        assets_subdir=assets_subdir,
        dataset_root=args.dataset,
        split_name=args.split,
        choices=sampler.matches,
    )
    cand_out = args.output / f"{args.split}_candidates.jsonl"
    orig_out = audit_dir / f"{args.split}_original_labels.jsonl"
    excl_out = audit_dir / f"{args.split}_exclusions.jsonl"
    pend_out = audit_dir / f"{args.split}_manual_boxes_pending.jsonl"
    for p, rows in (
        (cand_out, neutral),
        (orig_out, originals),
        (excl_out, sampler.exclusions),
        (
            pend_out,
            [
                {"hand_id": o["hand_id"], "status": DRAFT, "method": o["hand_box_method"]}
                for o in originals
            ],
        ),
    ):
        if p.exists():
            p.unlink()
        write_rows(p, rows)

    # Confounder report on newly sampled candidates.
    conf_records = []
    for c, o in zip(neutral, originals, strict=True):
        ev = o["evidence"]
        conf_records.append({
            "origin": o["source"],
            "generator": o["generator"],
            "hand_short_side_bin": size_bin(short_side(c["hand_box_xyxy"])),
            "crop_oob_fraction": crop_oob_fraction(c["crop_window_xyxy"], c["source_size"]),
            "other_had_hands_in_crop": ev.get("other_had_in_crop", 0),
            "other_pose_hands_in_crop": ev.get("other_pose_in_crop"),
            "visible_neighbor_hand": None,
        })

    summary = {
        **stats,
        "split": args.split,
        "seed": args.seed,
        "prefer_single_hand_positives": not args.no_prefer_single_hand,
        "localization_methods": dict(Counter(o["hand_box_method"] for o in originals)),
        "manual_box_fallback_count": sum(
            o["hand_box_method"] == "had_anchor_search_region_needs_manual_box" for o in originals
        ),
        "confounders_by_origin": summarize_confounders(conf_records, "origin"),
        "pose_backend": "sdpose",
        "pose_device": args.device,
        "pose_device_uuid": args.device_uuid,
        "pose_slot_order": "geometry",
        "pose_score_threshold": sdpose.DEFAULT_SCORE_THRESHOLD,
        "pose_model": sdpose.scoring_identity(),
        "candidates_path": str(cand_out),
        "candidates_sha256": sha256(cand_out),
        "pose_proposals_sha256": sha256(pose_log_path),
    }
    sum_path = audit_dir / f"{args.split}_sampling_summary.json"
    if sum_path.exists():
        sum_path.unlink()
    write_json(sum_path, summary)
    print(json.dumps(summary, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_lock = sub.add_parser("lock-pools", help="Lock clean train/dev/sealed-test pools and generate usage.json")
    p_lock.add_argument("--stage1-v2", type=Path, required=True)
    p_lock.add_argument("--output", type=Path, required=True)
    p_lock.add_argument("--dataset", type=Path, default=ROOT)
    p_lock.add_argument("--hadm-repo", type=Path)
    p_lock.add_argument("--skip-fixed-sha-check", action="store_true")

    p_samp = sub.add_parser("sample", help="Sample dev batch 1 or replenish train/dev pool via SDPose+YOLO11x")
    p_samp.add_argument("--splits-lock", type=Path, required=True)
    p_samp.add_argument("--split", choices=("train", "dev"), required=True)
    p_samp.add_argument("--output", type=Path, required=True)
    p_samp.add_argument("--review-subdir", default="review_dev")
    p_samp.add_argument("--dataset", type=Path, default=ROOT)
    p_samp.add_argument("--project", type=Path, default=PROJECT)
    p_samp.add_argument("--device", default="cuda:0")
    p_samp.add_argument("--device-uuid", default=EXPECTED_GPU_UUID)
    p_samp.add_argument("--severe", type=int, default=20)
    p_samp.add_argument("--mild", type=int, default=10)
    p_samp.add_argument("--unannotated", type=int, default=30)
    p_samp.add_argument("--max-attempts", type=int, default=120)
    p_samp.add_argument("--seed", type=int, default=SEED)
    p_samp.add_argument("--no-prefer-single-hand", action="store_true")
    p_samp.add_argument("--existing-manifests", type=Path, nargs="*")
    p_samp.add_argument("--existing-crop-dirs", type=Path, nargs="*")
    p_samp.add_argument("--prior-pose-cache", type=Path, nargs="*")

    p_dedup = sub.add_parser("dedup-audit", help="Run full-image & crop SHA256 + dHash cross-split audit")
    p_dedup.add_argument("--splits-lock", type=Path, required=True)
    p_dedup.add_argument("--split-spec", action="append", required=True, help="split:manifest_jsonl:assets_root")
    p_dedup.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "lock-pools":
        res = lock_pools(
            stage1_v2_dir=args.stage1_v2,
            output_dir=args.output,
            dataset_root=args.dataset,
            hadm_repo_dir=args.hadm_repo,
            verify_stage1_shas=not args.skip_fixed_sha_check,
        )
        print(json.dumps({"locked": True, "pools": {k: v["images"] for k, v in res["pools"].items()}}, ensure_ascii=False))
    elif args.cmd == "sample":
        run_sample_cli(args)
    elif args.cmd == "dedup-audit":
        lock = json.loads(args.splits_lock.read_text(encoding="utf-8"))
        specs = []
        for raw in args.split_spec:
            name, mpath, aroot = raw.split(":", 2)
            specs.append((name, Path(mpath), Path(aroot)))
        report = dedup_audit(
            split_specs=specs,
            population_path=Path(lock["population_inventory"]) / "population.jsonl",
            sealed_lock_path=Path(lock["pools"]["sealed_test"]["lock_file"]),
            output_path=args.output,
        )
        print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
