#!/usr/bin/env python3
"""Audit, prepare, freeze and summarize the locked three-candidate Spatial NFT review."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import io
from itertools import combinations
import json
import math
from pathlib import Path
import re
import sys

from PIL import Image


LOCKS = {
    "manifest": "f45b5a6600720f3105338a1a71f960e5f3733af883093ad68d9fa2e42c7b6677",
    "eval": {
        "validation_20": "c072c196e8cb885d13f5370c04bfba545329b6e9a927080628c6983dbb1f47cf",
        "regression_4": "63ecd42e432e7bb7a037b34e8e7e7171102ecf487bbf26a3c0e8943e65d0a644",
    },
    "legacy": "55e8709969a842f5934f225d6864337bdfc4200de8f69959b598f54318b65a1b",
    "key": "804c378d5fd6ebfff596fb34b2518828a879bf483243b2de722847333e9703af",
    "config": "d81ede007be3d04c53b2427a98168d6dea0b0ab3e32868df51eb6ad713ccf58c",
    "study_pose": "2b5ac85628a7689a7481c6c4ff5bed2805507128df3babdec473c250d64d7a34",
    "study_config": "6410a52fbfc1a9e6fcc94f02a1047d1cad7ebecb53a4b93ad702df02beb16f51",
}
INSTRUCTIONS = Path(__file__).resolve().parents[2] / "docs" / "双人手部匿名评阅说明_20270101.md"
INSTRUCTIONS_SHA = "8824ce0613033f4e2c832d25bc687999c949a3829e11c62eebab52ab209c4a7c"
CANDIDATES = ("CAND_A", "CAND_B", "CAND_C")
ARMS = {"parent", "sft", "arm_d_u01"}
HAND_SLOTS = {f"p{person}:{side}_hand" for person in (1, 2) for side in ("left", "right")}
INTERACTION = "p1_p2:interaction"
DEFECTS = ("defect_fused_fingers", "defect_extra_or_missing_finger", "defect_wrist_disconnect",
           "finger_gap_adhesion", "gesture_deviation")
SCORE = "structure_score_0_to_4"
ANSWERS = {
    "hand": {"visibility_class", "miss_cause", SCORE, "evidence_note", *DEFECTS},
    "interaction": {"contact_applicable", "contact_interpenetration", SCORE, "evidence_note"},
}
IDENTIFIERS = {"row_id", "split", "group_id", "anonymous_id", "region_id", "full_image_rel",
               "full_image_sha256", "crop_image_rel", "crop_image_sha256", "crop_box_xyxy_valid",
               "crop_box_source"}
BINDINGS = {"hand": IDENTIFIERS | {"target_box_1000", "detector_present"}, "interaction": IDENTIFIERS}
FREEZE_SCHEMA = "spatial_nft_blind_review_freeze_v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_bytes(path, expected):
    require(isinstance(expected, str) and re.fullmatch("[0-9a-f]{64}", expected), f"Invalid SHA256 for {path}")
    data = path.read_bytes()
    require(digest(data) == expected, f"SHA256 mismatch: {path}")
    return data


def unique_fields(pairs):
    result = dict(pairs)
    require(len(pairs) == len(result), "Duplicate JSON field")
    return result


def decode(data):
    return json.loads(data.decode("utf-8-sig"), object_pairs_hook=unique_fields)


def checked_json(path, expected):
    return decode(checked_bytes(path, expected))


def check_new(path):
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Output already exists: {path}")


def save_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def save_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)


def save_csv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def table_rows(path, data, kind):
    expected = BINDINGS[kind] | ANSWERS[kind]
    is_csv = path.suffix.lower() == ".csv"
    if is_csv:
        reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
        require(reader.fieldnames and len(reader.fieldnames) == len(expected)
                and set(reader.fieldnames) == expected, f"Unexpected CSV columns: {path}")
        rows = list(reader)
    else:
        require(path.suffix.lower() == ".json", f"Expected CSV or JSON: {path}")
        rows = decode(data)
    require(isinstance(rows, list) and rows, f"Empty or invalid rating table: {path}")
    result, identities = {}, set()
    for row in rows:
        require(isinstance(row, dict) and set(row) == expected and None not in row.values(),
                f"Unexpected row columns or null values: {path}")
        for name in ("row_id", "split", "group_id", "region_id", "anonymous_id"):
            require(isinstance(row[name], str) and row[name], f"Invalid identity in {path}")
        row_id = row["row_id"]
        slot = (row["split"], row["group_id"], row["region_id"], row["anonymous_id"])
        require(row_id not in result and slot not in identities, f"Duplicate row or candidate slot: {row_id}")
        identities.add(slot)
        if is_csv:
            row["crop_box_xyxy_valid"] = decode(row["crop_box_xyxy_valid"].encode())
            if kind == "hand":
                row["target_box_1000"] = decode(row["target_box_1000"].encode())
                original = row["detector_present"]
                require(original in ("True", "False"), f"Invalid detector binding: {row_id}")
                row["detector_present"] = original == "True"
        for name in ("crop_box_xyxy_valid", "target_box_1000"):
            if name in row:
                box = row[name]
                require(isinstance(box, list) and len(box) == 4 and all(type(x) is int for x in box),
                        f"Invalid {name}: {row_id}")
        if kind == "hand":
            require(type(row["detector_present"]) is bool, f"Invalid detector binding: {row_id}")
        result[row_id] = row
    return result


@dataclass
class Pack:
    path: Path
    manifest: dict
    tables: dict
    assets: dict
    candidate_shas: dict

    @property
    def run(self):
        return self.path.parents[1]


def anonymous_png(data, name):
    with Image.open(io.BytesIO(data)) as image:
        require(image.format == "PNG" and not image.is_animated and not image.info,
                f"Unexpected PNG metadata or format: {name}")
        return image.convert("RGB")


def read_pack(path):
    manifest = checked_json(path / "manifest_blind.json", LOCKS["manifest"])
    require(manifest["schema"] == "independent_blind_hand_review_pack_v1", "Unknown blind pack schema")
    require(set(manifest["counts"]) == set(LOCKS["eval"]), "Unexpected blind pack splits")
    tables, assets, full_rows, candidate_shas = {}, {}, defaultdict(list), {}
    for kind in ANSWERS:
        versions = {}
        for fmt in ("csv", "json"):
            rel = f"blind_{kind}_rating_template.{fmt}"
            expected = manifest["templates"][f"{kind}_{fmt}_sha256"]
            versions[fmt] = table_rows(path / rel, checked_bytes(path / rel, expected), kind)
            assets[rel] = expected
        rows = tables[kind] = versions["json"]
        require(rows == versions["csv"], f"CSV and JSON {kind} templates differ")
        require(len(rows) == manifest[f"total_{kind}_rows"], f"Wrong {kind} count")
        triplets, tasks_by_split = defaultdict(set), defaultdict(set)
        for row_id, row in rows.items():
            split, gid, candidate, region = (row[name] for name in ("split", "group_id", "anonymous_id", "region_id"))
            require(split in manifest["counts"] and re.fullmatch(r"[A-Za-z0-9_-]+", gid)
                    and candidate in CANDIDATES and region in (HAND_SLOTS if kind == "hand" else {INTERACTION}),
                    f"Invalid anonymous identity: {row_id}")
            require(row_id == f"{split}__{gid}__{candidate}__{region}", f"Mismatched row ID: {row_id}")
            require(all(row[name] == "" for name in ANSWERS[kind]), f"Template is already filled: {row_id}")
            full_rel = f"full_images/{split}/{gid}/{candidate}.png"
            crop_rel = f"{kind}_crops/{split}/{gid}/{candidate}_{region.replace(':', '_')}.png"
            require(row["full_image_rel"] == full_rel and row["crop_image_rel"] == crop_rel,
                    f"Image belongs to a different task, candidate or region: {row_id}")
            full_sha = row["full_image_sha256"]
            require(assets.setdefault(full_rel, full_sha) == full_sha, f"Inconsistent full image SHA: {row_id}")
            assets[crop_rel] = row["crop_image_sha256"]
            full_rows[full_rel].append(row)
            candidate_shas[split, gid, candidate] = full_sha
            triplets[split, gid, region].add(candidate)
            tasks_by_split[split].add(gid)
        require(all(candidates == set(CANDIDATES) for candidates in triplets.values()), f"Incomplete {kind} triplet")
        counted = Counter(split for split, _, _ in triplets)
        for split, counts in manifest["counts"].items():
            key = "target_build_anchors_hand_slots" if kind == "hand" else "target_interaction_pairs"
            task_key = "pairs" if kind == "hand" else key
            require(counted[split] == counts[key] and len(tasks_by_split[split]) == counts[task_key]
                    and counted[split] * 3 == counts[f"blind_{kind}_rows_3arms"], f"{split}: incorrect {kind} coverage")
    for full_rel, rows in full_rows.items():
        image = anonymous_png(checked_bytes(path / full_rel, assets[full_rel]), full_rel)
        for row in rows:
            x0, y0, x1, y1 = row["crop_box_xyxy_valid"]
            require(0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height,
                    f"Crop is outside the valid image: {row['row_id']}")
            crop_rel = row["crop_image_rel"]
            crop = anonymous_png(checked_bytes(path / crop_rel, assets[crop_rel]), crop_rel)
            expected = image.crop((x0, y0, x1, y1))
            require(crop.size == expected.size and crop.tobytes() == expected.tobytes(),
                    f"Crop pixels differ from the listed region: {row['row_id']}")
    return Pack(path, manifest, tables, assets, candidate_shas)


def verify_legacy_script(run):
    expected = LOCKS["legacy"]
    checked_bytes(run / "scripts" / "unblind_and_summarize.py", expected)
    return expected


def historical_anchors(run):
    root = run / "snapshot"
    package = root / "src" / "pose_control" / "qwen21_semantic_rl"
    cfg_path = run / "input" / "联合D组.json"
    checked_bytes(cfg_path, LOCKS["config"])
    checked_bytes(package / "study_pose.py", LOCKS["study_pose"])
    checked_bytes(package / "config.py", LOCKS["study_config"])
    sys.path.insert(0, str(root))
    from src.pose_control.qwen21_semantic_rl import config, study_pose
    require(Path(study_pose.__file__).resolve() == (package / "study_pose.py").resolve()
            and Path(config.__file__).resolve() == (package / "config.py").resolve(),
            "Anchor code did not load from the historical snapshot")
    cfg = config.load_config(cfg_path).region

    def rebuild(group, hw):
        return {a.region_id: a.bbox for a in study_pose.build_anchors(group["target_people"], hw=hw, cfg=cfg)
                if a.expected_visible and a.region_id in HAND_SLOTS | {INTERACTION}}

    return rebuild, {name: LOCKS[name] for name in ("config", "study_pose", "study_config")}


def valid_crop(box, hw, rect, margin):
    height, width = hw
    left, top, right, bottom = rect
    w, h = right - left, bottom - top
    x0, y0, x1, y1 = (p / 1000 * size - offset for p, size, offset in
                      zip(box, (width, height, width, height), (left, top, left, top), strict=True))
    dx, dy = max(x1 - x0, 1) * margin, max(y1 - y0, 1) * margin
    start_x = max(0, min(w - 1, math.floor(x0 - dx)))
    start_y = max(0, min(h - 1, math.floor(y0 - dy)))
    return (start_x, start_y, max(start_x + 1, min(w, math.ceil(x1 + dx))),
            max(start_y + 1, min(h, math.ceil(y1 + dy))))


def eval_groups(root, pack):
    groups = {}
    for split, expected in LOCKS["eval"].items():
        folder = root / f"eval_{split}"
        evaluation = checked_json(folder / "eval.json", expected)
        require(evaluation["evaluator"]["pose_backend"] == "sdpose", f"Unexpected pose backend: {split}")
        catalogs = {Path(row["path"]).resolve(): row["sha256"] for row in evaluation["manifests"]}
        require(len(catalogs) == len(evaluation["manifests"]) == pack.manifest["counts"][split]["pairs"],
                f"Unexpected condition manifest count: {split}")
        for group in evaluation["groups"]:
            gid = group["group_id"]
            require((split, gid) not in groups and set(group["arms"]) == ARMS, f"Invalid evaluation task: {gid}")
            groups[split, gid] = (folder, group, catalogs)
    require(set(groups) == {(split, gid) for split, gid, _ in pack.candidate_shas},
            "Evaluation and anonymous task sets differ")
    return groups


def verify_eval_images(pack, split, gid, folder, group):
    actual = Counter()
    height, width = group["hw"]
    for arm in group["arms"].values():
        left, top, right, bottom = arm["valid_rect"]
        require(0 <= left < right <= width and 0 <= top < bottom <= height
                and arm["output_hw"] == [bottom - top, right - left], f"Invalid canvas/valid rect: {gid}")
        for field, size in (("image", (right - left, bottom - top)), ("canvas_image", (width, height))):
            record = arm[field]
            path = folder / record["path"]
            data = checked_bytes(path, record["sha256"])
            with Image.open(io.BytesIO(data)) as image:
                require(image.size == size, f"Image size differs from the evaluation canvas: {path}")
        actual[arm["image"]["sha256"]] += 1
    expected = Counter(pack.candidate_shas[split, gid, candidate] for candidate in CANDIDATES)
    require(expected == actual, f"Anonymous image SHA256 multiset differs from the evaluation: {split}/{gid}")


def verify_regions(split, gid, group, anchors, observed):
    require({region for s, g, region in observed if (s, g) == (split, gid)} == set(anchors),
            f"Anonymous regions differ from historical build_anchors: {gid}")
    for region, target in anchors.items():
        rows = observed[split, gid, region]
        hand = region in HAND_SLOTS
        if hand:
            require(all(tuple(row["target_box_1000"]) == tuple(target) for row in rows),
                    f"Target anchor box differs: {gid}/{region}")
        expected = Counter()
        for arm in group["arms"].values():
            ref = arm["reference_regions"].get(region) or {}
            box = ref.get("bbox_1000")
            if hand:
                source = "candidate_sdpose_canvas_corrected" if box else "target_anchor_fallback_on_miss"
                detector = bool(ref.get("detectable", False))
            else:
                source = "candidate_interaction_box" if box else "target_interaction_anchor"
                detector = None
            projected = valid_crop(box or target, group["hw"], arm["valid_rect"], 0.25 if hand else 0.20)
            expected[source, projected, detector] += 1
        actual = Counter((row["crop_box_source"], tuple(row["crop_box_xyxy_valid"]), row.get("detector_present"))
                         for row in rows)
        require(actual == expected, f"Crop boxes differ from historical canvas projections: {gid}/{region}")


def verify_geometry(pack, root):
    rebuild, anchor_shas = historical_anchors(pack.run)
    observed = defaultdict(list)
    for rows in pack.tables.values():
        for row in rows.values():
            observed[row["split"], row["group_id"], row["region_id"]].append(row)
    skeletons, manifest_shas = {}, {}
    for (split, gid), (folder, group, catalogs) in eval_groups(root, pack).items():
        verify_eval_images(pack, split, gid, folder, group)
        pose = group["pose"]
        pose_path = Path(pose["path"]).resolve()
        data = checked_bytes(pose_path, pose["sha256"])
        anonymous_png(data, pose_path)
        for arm in group["arms"].values():
            refs = [ref for ref in arm["sampler"]["condition"]["references"] if ref["role"] == "pose"]
            require(len(refs) == 1 and Path(refs[0]["path"]).resolve() == pose_path
                    and refs[0]["sha256"] == pose["sha256"], f"Sampler pose reference mismatch: {gid}")
        manifest_path = pose_path.with_name("manifest.json")
        require(manifest_path in catalogs, f"Pose has no locked condition manifest: {gid}")
        manifest_shas[f"{split}/{gid}"] = catalogs[manifest_path]
        catalog = checked_json(manifest_path, catalogs[manifest_path])
        require(catalog["pose_backend"] == "sdpose" and catalog["manifest_sha256"] == group["manifest_sha256"]
                and catalog["hw"] == group["hw"] and len(catalog["groups"]) == 1,
                f"Condition manifest does not bind the evaluation task: {gid}")
        condition = catalog["groups"][0]
        require(condition["group_id"] == gid and (manifest_path.parent / condition["pose"]["path"]).resolve() == pose_path
                and condition["pose"]["sha256"] == pose["sha256"], f"Condition pose mismatch: {gid}")
        verify_regions(split, gid, group, rebuild(condition, tuple(group["hw"])), observed)
        skeletons[split, gid] = (pose_path, pose["sha256"])
    return skeletons, {"anchor_inputs": anchor_shas, "condition_manifests": manifest_shas}


def overlap(first, second):
    ax, ay, bx, by = first
    cx, cy, dx, dy = second
    intersection = max(0, min(bx, dx) - max(ax, cx)) * max(0, min(by, dy) - max(ay, cy))
    return intersection / min((bx - ax) * (by - ay), (dx - cx) * (dy - cy))


def review_queue(pack):
    slots, displayed = defaultdict(dict), defaultdict(list)
    flagged, pairs = defaultdict(set), {}
    fallback, small = 0, 0
    for row in pack.tables["hand"].values():
        task = row["split"], row["group_id"]
        region = row["region_id"]
        box = tuple(row["target_box_1000"])
        require(0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000
                and slots[task].setdefault(region, box) == box, f"Invalid or inconsistent target box: {row['row_id']}")
        displayed[task].append(row)
        if row["crop_box_source"] == "target_anchor_fallback_on_miss":
            fallback += 1
            flagged[task, region].add("target_box_fallback")
        x0, y0, x1, y1 = row["crop_box_xyxy_valid"]
        if min(x1 - x0, y1 - y0) < 32:
            small += 1
            flagged[task, region].add("short_crop_side")
    for task, regions in slots.items():
        for first, second in combinations(sorted(regions), 2):
            ratio = overlap(regions[first], regions[second])
            if ratio >= 0.70:
                pairs[(*task, first, second)] = ratio
                flagged[task, first].add(f"target_overlap:{second}")
                flagged[task, second].add(f"target_overlap:{first}")
    queue = []
    for task in sorted({task for task, _ in flagged}):
        for row in sorted(displayed[task], key=lambda r: (r["region_id"], r["anonymous_id"])):
            reasons = flagged.get((task, row["region_id"]), {"adjacent_slot"})
            queue.append({**{key: row[key] for key in
                             ("split", "group_id", "region_id", "anonymous_id", "full_image_rel", "crop_image_rel")},
                          "review_reason": "|".join(sorted(reasons))})
    within = sum(a.split(":")[0] == b.split(":")[0] for _, _, a, b in pairs)
    stats = {"target_box_overlap_pairs": len(pairs), "same_person": within, "cross_person": len(pairs) - within,
             "target_overlap_tasks": len({(s, g) for s, g, _, _ in pairs}), "fallback_rows": fallback,
             "short_crop_rows": small, "queued_rows": len(queue)}
    return queue, stats, [{"split": s, "group_id": g, "regions": [a, b], "overlap_min_area": pairs[s, g, a, b]}
                          for s, g, a, b in sorted(pairs)]


def audit(pack_path, eval_root, out):
    check_new(out)
    pack = read_pack(pack_path)
    legacy = verify_legacy_script(pack.run)
    skeletons, geometry = verify_geometry(pack, eval_root)
    _, queue, overlaps = review_queue(pack)
    result = {
        "schema": "spatial_nft_blind_material_audit_v1", "status": "passed",
        "counts": {"tasks": len(skeletons), "full_images": len(pack.candidate_shas),
                   "hands": len(pack.tables["hand"]), "interactions": len(pack.tables["interaction"]),
                   "crop_pixels_verified": sum(map(len, pack.tables.values())), "skeletons": len(skeletons)},
        "input_sha256": {"legacy_script": legacy, "manifest": LOCKS["manifest"], "eval": LOCKS["eval"],
                         "instructions": digest(checked_bytes(INSTRUCTIONS, INSTRUCTIONS_SHA)),
                         "tool": sha(Path(__file__)), **geometry},
        "review_queue": queue, "target_box_overlaps": overlaps,
        "anonymous_file_sha256": dict(sorted(pack.assets.items())),
        "skeleton_sha256": {f"{s}/{g}": record[1] for (s, g), record in sorted(skeletons.items())},
    }
    save_json(out, result)
    return result


def prepare(pack_path, eval_root, out):
    check_new(out)
    pack = read_pack(pack_path)
    skeletons, _ = verify_geometry(pack, eval_root)
    queue, _, _ = review_queue(pack)
    instructions = checked_bytes(INSTRUCTIONS, INSTRUCTIONS_SHA)
    out.mkdir()
    expected = {}
    for rel, checksum in sorted(pack.assets.items()):
        if not rel.endswith(".json"):
            save_bytes(out / rel, checked_bytes(pack.path / rel, checksum))
            expected[rel] = checksum
    skeleton_table = []
    for (split, gid), (source, checksum) in sorted(skeletons.items()):
        rel = f"skeletons/{split}/{gid}.png"
        save_bytes(out / rel, checked_bytes(source, checksum))
        expected[rel] = checksum
        skeleton_table.append({"split": split, "group_id": gid, "skeleton_rel": rel})
    save_csv(out / "skeletons.csv", ("split", "group_id", "skeleton_rel"), skeleton_table)
    save_csv(out / "review_queue.csv",
             ("split", "group_id", "region_id", "anonymous_id", "full_image_rel", "crop_image_rel", "review_reason"),
             queue)
    save_bytes(out / "instructions.md", instructions)
    inventory = {path.relative_to(out).as_posix() for path in out.rglob("*") if path.is_file()}
    require(inventory == expected.keys() | {"skeletons.csv", "review_queue.csv", "instructions.md"}
            and all(sha(out / rel) == checksum for rel, checksum in expected.items()),
            "Prepared reviewer inventory or file hashes differ from the audited materials")
    return {"files": len(inventory), "tasks": len(skeletons), "review_queue_rows": len(queue)}


def tri_state(value, label):
    require(type(value) is bool or value in ("true", "false", "na"), f"Invalid ternary answer: {label}")
    return {"true": True, "false": False, "na": None}[value] if type(value) is not bool else value


def score(value, label):
    require(value == "na" or (type(value) in (int, str) and str(value) in ("0", "1", "2", "3", "4")),
            f"Expected an integer 0–4 or na: {label}")
    return None if value == "na" else int(value)


def rating_answers(row, kind):
    label = row["row_id"]
    note = row["evidence_note"]
    require(isinstance(note, str) and note.strip() and note.strip().lower() not in {"na", "n/a", "none", "?"},
            f"Missing visual evidence: {label}")
    value = score(row[SCORE], label)
    if kind == "interaction":
        contact = tri_state(row["contact_applicable"], label)
        penetration = tri_state(row["contact_interpenetration"], label)
        require((value is not None and penetration is not None) if contact is True
                else (value is None and penetration is None), f"Contact and interaction answers disagree: {label}")
        return {SCORE: value, "contact_applicable": contact, "contact_interpenetration": penetration,
                "evidence_note": note.strip()}
    visibility, cause = row["visibility_class"], row["miss_cause"]
    defects = {name: tri_state(row[name], label) for name in DEFECTS}
    if visibility in ("visible", "partially_visible"):
        expected_cause = "none" if row["detector_present"] else "detector_miss"
        require(value is not None and cause == expected_cause, f"Visible hand needs a score and matching cause: {label}")
    elif visibility == "missing_abnormal":
        require(value == 0 and cause == "real_missing_hand"
                and all(defects[name] is None for name in ("defect_fused_fingers", "defect_extra_or_missing_finger",
                                                           "finger_gap_adhesion", "gesture_deviation")),
                f"Abnormal absence requires score 0 and na for unseen details: {label}")
    else:
        compatible = {"occluded_normal": {"normal_occlusion", "out_of_frame"},
                      "low_resolution_unassessable": {"low_resolution"}, "assignment_uncertain": {"ambiguous_slot"}}
        require(isinstance(visibility, str) and isinstance(cause, str) and cause in compatible.get(visibility, ())
                and value is None and all(flag is None for flag in defects.values()),
                f"Unassessable hand requires na and a matching cause: {label}")
    return {SCORE: value, "visibility_class": visibility, "miss_cause": cause, **defects, "evidence_note": note.strip()}


def checked_ratings(pack, kind, path, expected):
    rows = table_rows(path, checked_bytes(path, expected), kind)
    template = pack.tables[kind]
    require(rows.keys() == template.keys(), f"{kind} scores have missing or extra rows")
    result = {}
    for row_id, original in template.items():
        row = rows[row_id]
        require(all(row[name] == original[name] for name in BINDINGS[kind]), f"Changed rating binding: {row_id}")
        result[row_id] = original | rating_answers(row, kind)
    return result


def freeze(pack_path, hand, interaction, hand_sha256, interaction_sha256, out):
    check_new(out)
    pack = read_pack(pack_path)
    records = {"hand": {"path": str(hand.resolve()), "sha256": hand_sha256},
               "interaction": {"path": str(interaction.resolve()), "sha256": interaction_sha256}}
    rows = {kind: checked_ratings(pack, kind, Path(record["path"]), record["sha256"])
            for kind, record in records.items()}
    review = {kind: {"rows": len(table), "structure_unassessable": sum(row[SCORE] is None for row in table.values())}
              for kind, table in rows.items()}
    receipt = {
        "schema": FREEZE_SCHEMA, "status": "passed", "manifest_sha256": LOCKS["manifest"],
        "templates_sha256": pack.manifest["templates"],
        "instructions_sha256": digest(checked_bytes(INSTRUCTIONS, INSTRUCTIONS_SHA)),
        "tool_sha256": sha(Path(__file__)), "ratings": records, "validation": review,
    }
    save_json(out, receipt)
    return receipt | {"freeze_sha256": sha(out)}


def checked_key(key_path, expected, pack, groups):
    require(expected == LOCKS["key"], "Mapping SHA256 differs from the preapproved digest")
    key = checked_json(key_path, expected)
    require(key["schema"] == "independent_blind_hand_review_private_key_v1"
            and Path(key["blind_pack_dir"]).resolve() == pack.path.resolve(), "Mapping belongs to a different pack")
    require(set(key["pairs"]) == {f"{split}/{gid}" for split, gid in groups}, "Mapping task set differs")
    mapping = {}
    for (split, gid), (folder, group, _) in groups.items():
        entry = key["pairs"][f"{split}/{gid}"]
        arms = entry["anon_to_arm"]
        require((entry["split"], entry["group_id"]) == (split, gid) and set(arms) == set(CANDIDATES)
                and set(arms.values()) == ARMS and set(entry["files"]) == set(CANDIDATES),
                f"Mapping must be one-to-one within {split}/{gid}")
        for candidate, arm_name in arms.items():
            files = entry["files"][candidate]
            arm = group["arms"][arm_name]
            require(files["arm"] == arm_name
                    and Path(files["source_path"]).resolve() == (folder / arm["image"]["path"]).resolve()
                    and files["full_sha256"] == arm["image"]["sha256"] == pack.candidate_shas[split, gid, candidate]
                    and files["canvas_sha256"] == arm["canvas_image"]["sha256"],
                    f"Mapping image or canvas binding differs: {split}/{gid}/{candidate}")
            mapping[split, gid, candidate] = arm_name
    return mapping


def paired_binary(values):
    common = [(a, b) for a, b in values if a is not None and b is not None]
    ref_assessable = sum(a is not None for a, _ in values)
    cand_assessable = sum(b is not None for _, b in values)
    appeared = sum(not a and b for a, b in common)
    disappeared = sum(a and not b for a, b in common)
    ref_severe = sum(a for a, _ in common)
    cand_severe = sum(b for _, b in common)
    n = len(common)
    return {
        "units": len(values), "reference_assessable": ref_assessable, "candidate_assessable": cand_assessable,
        "coverage_delta": cand_assessable - ref_assessable,
        "coverage_warning": "Candidate assessable coverage decreased." if cand_assessable < ref_assessable else None,
        "reference_only": ref_assessable - n, "candidate_only": cand_assessable - n,
        "neither_assessable": len(values) - ref_assessable - cand_assessable + n, "common": n,
        "reference_on_common": ref_severe if n else None, "candidate_on_common": cand_severe if n else None,
        "reference_rate_on_common": ref_severe / n if n else None, "candidate_rate_on_common": cand_severe / n if n else None,
        "appeared": appeared if n else None, "disappeared": disappeared if n else None,
        "net": appeared - disappeared if n else None, "evidence": "assessable" if n else "insufficient",
    }


def compare(tasks, reference):
    hands, tasks_with_defects, contact, penetration = [], [], [], []
    by_task = {}
    for gid, regions in sorted(tasks.items()):
        severity, applicable, intersections, slots = [], [], [], {}
        for region, arms in sorted(regions.items()):
            before, after = arms[reference], arms["arm_d_u01"]
            scores = before[SCORE], after[SCORE]
            if region == INTERACTION:
                applicable.append((before["contact_applicable"], after["contact_applicable"]))
                intersections.append((before["contact_interpenetration"], after["contact_interpenetration"]))
            else:
                severity.append(tuple(None if x is None else x <= 1 for x in scores))
            slots[region] = {"reference": before, "candidate": after}
        hands.extend(severity)
        contact.extend(applicable)
        penetration.extend(intersections)
        # Use a common assessable hand set for the paired task indicator.
        common = [(a, b) for a, b in severity if a is not None and b is not None]
        task_pair = tuple(any(side) for side in zip(*common)) if common else (None, None)
        tasks_with_defects.append(task_pair)
        observed_by_arm = [any(x is True for x in side) if any(x is not None for x in side) else None
                           for side in zip(*severity)]
        by_task[gid] = {"hands": paired_binary(severity), "any_severe_on_common_slots": list(task_pair),
                        "any_observed_severe_per_arm": observed_by_arm, "regions": slots}
    return {"hands": paired_binary(hands), "tasks_with_severe_on_common_slots": paired_binary(tasks_with_defects),
            "contact": {
                "reference": {label: sum(a is value for a, _ in contact)
                              for label, value in (("yes", True), ("no", False), ("unknown", None))},
                "candidate": {label: sum(b is value for _, b in contact)
                              for label, value in (("yes", True), ("no", False), ("unknown", None))},
                "common_applicable": sum(a is True and b is True for a, b in contact),
                "penetration_on_common_applicable": paired_binary(penetration),
            }, "by_task": by_task}


def summarize(pack_path, eval_root, frozen, freeze_sha256, key, key_sha256, out):
    check_new(out)
    receipt = checked_json(frozen, freeze_sha256)
    require(receipt["schema"] == FREEZE_SCHEMA and receipt["status"] == "passed"
            and receipt["tool_sha256"] == sha(Path(__file__)) and receipt["manifest_sha256"] == LOCKS["manifest"]
            and receipt["instructions_sha256"] == digest(checked_bytes(INSTRUCTIONS, INSTRUCTIONS_SHA)),
            "Freeze receipt does not bind this review and tool")
    pack = read_pack(pack_path)
    require(receipt["templates_sha256"] == pack.manifest["templates"], "Frozen templates differ")
    require(set(receipt["ratings"]) == set(ANSWERS), "Freeze receipt must cover both rating tables")
    tables = {kind: checked_ratings(pack, kind, Path(record["path"]), record["sha256"])
              for kind, record in receipt["ratings"].items()}
    groups = eval_groups(eval_root, pack)
    for (split, gid), (folder, group, _) in groups.items():
        verify_eval_images(pack, split, gid, folder, group)
    mapping = checked_key(key, key_sha256, pack, groups)

    by_split = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for rows in tables.values():
        for row in rows.values():
            split, gid, candidate = (row[name] for name in ("split", "group_id", "anonymous_id"))
            by_split[split][gid][row["region_id"]][mapping[split, gid, candidate]] = row
    result = {
        "schema": "spatial_nft_blind_review_summary_v1", "freeze_sha256": freeze_sha256,
        "private_key_sha256": key_sha256, "eval_sha256": LOCKS["eval"],
        "reviewed_rows": {kind: len(table) for kind, table in tables.items()},
        "comparisons": {split: {f"u01_vs_{arm}": compare(by_split[split], arm) for arm in ("parent", "sft")}
                        for split in sorted(LOCKS["eval"])},
    }
    save_json(out, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "prepare", "freeze", "summarize"):
        command = commands.add_parser(name)
        command.add_argument("--pack", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        if name != "freeze":
            command.add_argument("--eval-root", type=Path, required=True)
        if name == "freeze":
            for table in ("hand", "interaction"):
                command.add_argument(f"--{table}", type=Path, required=True)
                command.add_argument(f"--{table}-sha256", required=True)
        if name == "summarize":
            command.add_argument("--freeze", dest="frozen", type=Path, required=True)
            command.add_argument("--freeze-sha256", required=True)
            command.add_argument("--key", type=Path, required=True)
            command.add_argument("--key-sha256", required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    args["pack_path"] = args.pop("pack")
    functions = {"audit": audit, "prepare": prepare, "freeze": freeze, "summarize": summarize}
    try:
        result = functions[command](**args)
    except (ValueError, KeyError, TypeError, OSError, csv.Error) as exc:
        parser.exit(1, f"{command} failed: {exc}\n")
    print(json.dumps({"status": "passed", "output": str(args["out"]),
                      "sha256": sha(args["out"]) if args["out"].is_file() else None,
                      "counts": result.get("counts", result.get("reviewed_rows", result.get("validation")))},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
