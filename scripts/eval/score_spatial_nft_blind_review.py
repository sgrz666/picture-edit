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


V2_PACK_SCHEMA = "independent_blind_hand_review_pack_v2"
V2_FREEZE_SCHEMA = "spatial_nft_blind_review_freeze_v2"
V2_KEY_SCHEMA = "independent_blind_hand_review_private_key_v2"
V2_SUMMARY_SCHEMA = "spatial_nft_blind_review_summary_v2"
V2_PAIRWISE_FREEZE_SCHEMA = "spatial_nft_blind_pairwise_freeze_v2"
V2_PAIRWISE_SUMMARY_SCHEMA = "spatial_nft_blind_pairwise_summary_v2"
V2_CANDIDATES_BY_ARMS = {
    2: ("CAND_A", "CAND_B"),
    4: ("CAND_A", "CAND_B", "CAND_C", "CAND_D"),
}
V2_IDENTIFIERS = IDENTIFIERS | {"eval_seed"}
V2_BINDINGS = {
    "hand": V2_IDENTIFIERS | {"target_box_1000", "detector_present"},
    "interaction": V2_IDENTIFIERS,
}
V2_PAIRWISE_BINDINGS = {
    "row_id", "split", "group_id", "eval_seed", "region_id",
    "left_anonymous_id", "right_anonymous_id",
    "left_crop_rel", "left_crop_sha256",
    "right_crop_rel", "right_crop_sha256",
    "selection_reason",
}
V2_PAIRWISE_ANSWERS = {"pairwise_verdict", "evidence_note"}


def v2_table_rows(path, data, kind):
    expected = V2_BINDINGS[kind] | ANSWERS[kind]
    is_csv = path.suffix.lower() == ".csv"
    if is_csv:
        reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
        require(reader.fieldnames and len(reader.fieldnames) == len(expected)
                and set(reader.fieldnames) == expected, f"Unexpected v2 CSV columns: {path}")
        rows = list(reader)
    else:
        require(path.suffix.lower() == ".json", f"Expected CSV or JSON: {path}")
        rows = decode(data)
    require(isinstance(rows, list) and rows, f"Empty or invalid v2 rating table: {path}")
    result, identities = {}, set()
    for row in rows:
        require(isinstance(row, dict) and set(row) == expected and None not in row.values(),
                f"Unexpected v2 row columns or null values: {path}")
        for name in ("row_id", "split", "group_id", "region_id", "anonymous_id"):
            require(isinstance(row[name], str) and row[name], f"Invalid v2 identity in {path}")
        if is_csv:
            raw_seed = row["eval_seed"]
            require(isinstance(raw_seed, str) and re.fullmatch(r"[0-9]+", raw_seed), f"Invalid v2 eval_seed: {row['row_id']}")
            row["eval_seed"] = int(raw_seed)
            row["crop_box_xyxy_valid"] = decode(row["crop_box_xyxy_valid"].encode())
            if kind == "hand":
                row["target_box_1000"] = decode(row["target_box_1000"].encode())
                original = row["detector_present"]
                require(original in ("True", "False"), f"Invalid detector binding: {row['row_id']}")
                row["detector_present"] = original == "True"
        require(type(row["eval_seed"]) is int and row["eval_seed"] >= 0, f"Invalid v2 eval_seed: {row['row_id']}")
        row_id = row["row_id"]
        slot = (row["split"], row["group_id"], row["eval_seed"], row["region_id"], row["anonymous_id"])
        require(row_id not in result and slot not in identities, f"Duplicate v2 row or multi-seed slot: {row_id}")
        identities.add(slot)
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
class V2Pack:
    path: Path
    manifest_sha256: str
    manifest: dict
    tables: dict
    assets: dict
    candidate_shas: dict
    candidates: tuple


def v2_read_pack(path: Path, *, expected_manifest_sha256: str) -> V2Pack:
    manifest = checked_json(path / "manifest_blind_v2.json", expected_manifest_sha256)
    require(manifest.get("schema") == V2_PACK_SCHEMA, "Unknown v2 blind pack schema")
    num_arms = manifest.get("num_arms")
    require(num_arms in V2_CANDIDATES_BY_ARMS, "v2 blind pack supports strictly 2-arm or 4-arm reviews (3-arm uses v1 lock)")
    candidates = V2_CANDIDATES_BY_ARMS[num_arms]
    arms = manifest.get("arms")
    require(isinstance(arms, list) and len(arms) == num_arms and len(set(arms)) == num_arms
            and all(isinstance(a, str) and a for a in arms), "Invalid v2 arm declarations")
    seeds = manifest.get("seeds")
    require(isinstance(seeds, list) and seeds and len(set(seeds)) == len(seeds)
            and all(type(s) is int and s >= 0 for s in seeds), "Invalid v2 seed list")
    splits_meta = manifest.get("splits")
    require(isinstance(splits_meta, dict) and splits_meta, "Missing v2 splits metadata")

    # Optional 4-arm cross-round baseline image consistency verification (Step 1 vs Step 5 SFT/Step16)
    baseline_pins = manifest.get("baseline_consistency_pins")
    if baseline_pins is not None:
        require(num_arms == 4 and isinstance(baseline_pins, dict) and baseline_pins,
                "Invalid baseline_consistency_pins")
        for key_label, pair_shas in baseline_pins.items():
            require(isinstance(pair_shas, dict) and pair_shas.get("round1_sha256") == pair_shas.get("round2_sha256")
                    and re.fullmatch(r"[0-9a-f]{64}", str(pair_shas.get("round1_sha256") or "")),
                    f"Baseline image drift between rounds at {key_label}")

    has_interactions = bool(manifest.get("has_interactions", False))
    active_kinds = ("hand", "interaction") if has_interactions else ("hand",)
    tables, assets, full_rows, candidate_shas = {}, {}, defaultdict(list), {}
    for kind in active_kinds:
        versions = {}
        for fmt in ("csv", "json"):
            rel = f"blind_{kind}_rating_template_v2.{fmt}"
            expected = manifest["templates"][f"{kind}_{fmt}_sha256"]
            versions[fmt] = v2_table_rows(path / rel, checked_bytes(path / rel, expected), kind)
            assets[rel] = expected
        rows = tables[kind] = versions["json"]
        require(rows == versions["csv"], f"v2 CSV and JSON {kind} templates differ")
        require(len(rows) == manifest[f"total_{kind}_rows"], f"Wrong v2 {kind} row count")
        groups_by_slot, task_seeds_by_split = defaultdict(set), defaultdict(set)
        for row_id, row in rows.items():
            split, gid, ev_seed, candidate, region = (
                row["split"], row["group_id"], row["eval_seed"], row["anonymous_id"], row["region_id"]
            )
            require(split in splits_meta and re.fullmatch(r"[A-Za-z0-9_-]+", gid)
                    and ev_seed in seeds and candidate in candidates
                    and region in (HAND_SLOTS if kind == "hand" else {INTERACTION}),
                    f"Invalid v2 anonymous identity: {row_id}")
            require(row_id == f"{split}__{gid}__seed{ev_seed}__{candidate}__{region}",
                    f"Mismatched v2 row ID: {row_id}")
            require(all(row[name] == "" for name in ANSWERS[kind]), f"v2 template is already filled: {row_id}")
            full_rel = f"full_images/{split}/{gid}/seed{ev_seed}/{candidate}.png"
            crop_rel = f"{kind}_crops/{split}/{gid}/seed{ev_seed}/{candidate}_{region.replace(':', '_')}.png"
            require(row["full_image_rel"] == full_rel and row["crop_image_rel"] == crop_rel,
                    f"v2 image belongs to a different task, seed, candidate or region: {row_id}")
            full_sha = row["full_image_sha256"]
            require(assets.setdefault(full_rel, full_sha) == full_sha, f"Inconsistent v2 full SHA: {row_id}")
            assets[crop_rel] = row["crop_image_sha256"]
            full_rows[full_rel].append(row)
            candidate_shas[split, gid, ev_seed, candidate] = full_sha
            groups_by_slot[split, gid, ev_seed, region].add(candidate)
            task_seeds_by_split[split].add((gid, ev_seed))
        require(all(cands == set(candidates) for cands in groups_by_slot.values()),
                f"Incomplete v2 {kind} arm tuple")
        for split, sp_info in splits_meta.items():
            if kind == "hand":
                expected_task_seeds = sp_info["pairs"] * len(sp_info.get("seeds", seeds))
                require(len(task_seeds_by_split[split]) == expected_task_seeds,
                        f"v2 {split}: missing task-seed combinations")
                slot_n = sum(1 for s, _, _, _ in groups_by_slot if s == split)
                require(slot_n == sp_info["target_hand_slots_across_seeds"]
                        and slot_n * num_arms == sp_info["blind_hand_rows"],
                        f"v2 {split}: incorrect hand coverage")
            else:
                slot_n = sum(1 for s, _, _, _ in groups_by_slot if s == split)
                require(slot_n == sp_info.get("target_interaction_slots_across_seeds", 0)
                        and slot_n * num_arms == sp_info.get("blind_interaction_rows", 0),
                        f"v2 {split}: incorrect interaction coverage")

    for full_rel, rows in full_rows.items():
        image = anonymous_png(checked_bytes(path / full_rel, assets[full_rel]), full_rel)
        for row in rows:
            x0, y0, x1, y1 = row["crop_box_xyxy_valid"]
            require(0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height,
                    f"v2 crop outside valid image: {row['row_id']}")
            crop_rel = row["crop_image_rel"]
            crop = anonymous_png(checked_bytes(path / crop_rel, assets[crop_rel]), crop_rel)
            expected_crop = image.crop((x0, y0, x1, y1))
            require(crop.size == expected_crop.size and crop.tobytes() == expected_crop.tobytes(),
                    f"v2 crop pixels differ from listed region: {row['row_id']}")
    return V2Pack(path, expected_manifest_sha256, manifest, tables, assets, candidate_shas, candidates)


def v2_checked_ratings(pack: V2Pack, kind: str, path: Path, expected_sha: str):
    rows = v2_table_rows(path, checked_bytes(path, expected_sha), kind)
    template = pack.tables[kind]
    require(rows.keys() == template.keys(), f"v2 {kind} scores have missing or extra rows")
    result = {}
    for row_id, original in template.items():
        row = rows[row_id]
        require(all(row[name] == original[name] for name in V2_BINDINGS[kind]), f"Changed v2 binding: {row_id}")
        result[row_id] = original | rating_answers(row, kind)
    return result


def v2_audit(pack_path: Path, manifest_sha256: str, out: Path):
    check_new(out)
    pack = v2_read_pack(pack_path, expected_manifest_sha256=manifest_sha256)
    result = {
        "schema": "spatial_nft_blind_material_audit_v2",
        "status": "passed",
        "manifest_sha256": manifest_sha256,
        "num_arms": pack.manifest["num_arms"],
        "arms": pack.manifest["arms"],
        "seeds": pack.manifest["seeds"],
        "counts": {
            "task_seed_candidates": len(pack.candidate_shas),
            "hands": len(pack.tables["hand"]),
            "interactions": len(pack.tables.get("interaction", {})),
            "crop_pixels_verified": sum(len(t) for t in pack.tables.values()),
        },
        "tool_sha256": sha(Path(__file__)),
        "anonymous_file_sha256": dict(sorted(pack.assets.items())),
    }
    save_json(out, result)
    return result


def v2_freeze(
    pack_path: Path,
    manifest_sha256: str,
    hand: Path,
    hand_sha256: str,
    out: Path,
    *,
    interaction: Path | None = None,
    interaction_sha256: str | None = None,
):
    check_new(out)
    pack = v2_read_pack(pack_path, expected_manifest_sha256=manifest_sha256)
    records = {"hand": {"path": str(hand.resolve()), "sha256": hand_sha256}}
    if "interaction" in pack.tables:
        require(interaction is not None and interaction_sha256 is not None,
                "v2 pack includes interactions; --interaction and --interaction-sha256 are required")
        records["interaction"] = {"path": str(interaction.resolve()), "sha256": interaction_sha256}
    else:
        require(interaction is None, "v2 pack has no interaction table")
    rows = {kind: v2_checked_ratings(pack, kind, Path(rec["path"]), rec["sha256"]) for kind, rec in records.items()}
    review = {
        kind: {"rows": len(table), "structure_unassessable": sum(row[SCORE] is None for row in table.values())}
        for kind, table in rows.items()
    }
    receipt = {
        "schema": V2_FREEZE_SCHEMA,
        "status": "passed",
        "manifest_sha256": manifest_sha256,
        "num_arms": pack.manifest["num_arms"],
        "seeds": pack.manifest["seeds"],
        "templates_sha256": pack.manifest["templates"],
        "tool_sha256": sha(Path(__file__)),
        "ratings": records,
        "validation": review,
    }
    save_json(out, receipt)
    return receipt | {"freeze_sha256": sha(out)}


def v2_checked_key(key_path: Path, expected_sha: str, pack: V2Pack):
    key = checked_json(key_path, expected_sha)
    require(key.get("schema") == V2_KEY_SCHEMA, "Unknown v2 private key schema")
    require(key.get("manifest_sha256") == pack.manifest_sha256, "v2 key belongs to a different pack manifest")
    expected_arms = set(pack.manifest["arms"])
    expected_task_seeds = {(s, g, sd) for s, g, sd, _ in pack.candidate_shas}
    entries = key.get("entries")
    require(isinstance(entries, dict), "Missing v2 key entries")
    require(set(entries.keys()) == {f"{s}/{g}/seed{sd}" for s, g, sd in expected_task_seeds},
            "v2 key task-seed set differs from pack")
    mapping = {}
    for split, gid, ev_seed in sorted(expected_task_seeds):
        kstr = f"{split}/{gid}/seed{ev_seed}"
        entry = entries[kstr]
        anon_to_arm = entry.get("anon_to_arm") or {}
        files = entry.get("files") or {}
        require((entry.get("split"), entry.get("group_id"), entry.get("eval_seed")) == (split, gid, ev_seed)
                and set(anon_to_arm.keys()) == set(pack.candidates)
                and set(anon_to_arm.values()) == expected_arms
                and set(files.keys()) == set(pack.candidates),
                f"v2 key must be one-to-one within {kstr}")
        for cand, arm_name in anon_to_arm.items():
            frec = files[cand]
            require(frec.get("arm") == arm_name
                    and frec.get("full_sha256") == pack.candidate_shas[split, gid, ev_seed, cand],
                    f"v2 key image SHA binding differs: {kstr}/{cand}")
            mapping[split, gid, ev_seed, cand] = arm_name
    return mapping


def _v2_compare_multiseed(by_task_seed: dict, *, candidate_arm: str, reference_arm: str, seeds: list[int]) -> dict:
    """Compute per-seed and cross-seed directional metrics & LOTO strictly per Stage D.4 protocol."""
    by_seed = {}
    task_dirs_by_seed = defaultdict(dict)  # seed -> {gid: direction_score}
    all_severity_pairs = []
    any_coverage_drop = False
    any_severe_appeared = False

    for ev_seed in seeds:
        tasks_in_seed = sorted({gid for gid, sd in by_task_seed if sd == ev_seed})
        per_task = {}
        seed_dirs = {}
        seed_sev_pairs = []
        raw_imp = raw_dec = raw_tie = raw_common = 0
        cov_delta_total = 0
        seed_cov_drop = False
        sev_app = sev_dis = 0

        for gid in tasks_in_seed:
            regions = by_task_seed[gid, ev_seed]
            hand_scores = []
            sev_pairs = []
            for region, arms_map in sorted(regions.items()):
                if region == INTERACTION:
                    continue
                ref_row, cand_row = arms_map[reference_arm], arms_map[candidate_arm]
                rs, cs = ref_row[SCORE], cand_row[SCORE]
                hand_scores.append((rs, cs))
                sev_pairs.append((None if rs is None else rs <= 1, None if cs is None else cs <= 1))

            ref_n = sum(a is not None for a, _ in hand_scores)
            cand_n = sum(b is not None for _, b in hand_scores)
            common_pairs = [(a, b) for a, b in hand_scores if a is not None and b is not None]
            imp = sum(b > a for a, b in common_pairs)
            dec = sum(b < a for a, b in common_pairs)
            tie = sum(b == a for a, b in common_pairs)
            cn = len(common_pairs)
            direction = (imp - dec) / cn if cn > 0 else None
            sev_stat = paired_binary(sev_pairs)

            cov_delta = cand_n - ref_n
            cov_delta_total += cov_delta
            if cand_n < ref_n:
                seed_cov_drop = True
            raw_imp += imp
            raw_dec += dec
            raw_tie += tie
            raw_common += cn
            if sev_stat["appeared"]:
                sev_app += sev_stat["appeared"]
            if sev_stat["disappeared"]:
                sev_dis += sev_stat["disappeared"]
            seed_sev_pairs.extend(sev_pairs)
            all_severity_pairs.extend(sev_pairs)
            if direction is not None:
                seed_dirs[gid] = direction
                task_dirs_by_seed[ev_seed][gid] = direction

            per_task[gid] = {
                "reference_assessable": ref_n,
                "candidate_assessable": cand_n,
                "coverage_delta": cov_delta,
                "common_assessable": cn,
                "improved": imp,
                "tied": tie,
                "declined": dec,
                "direction_score": direction,
                "evidence": "assessable" if cn > 0 else "unassessable",
                "severe_0_1": sev_stat,
            }

        task_equal_mean = (sum(seed_dirs.values()) / len(seed_dirs)) if seed_dirs else None
        loto = {}
        for drop_gid in sorted(seed_dirs):
            rem = [v for k, v in seed_dirs.items() if k != drop_gid]
            loto[drop_gid] = (sum(rem) / len(rem)) if rem else None
        loto_vals = [v for v in loto.values() if v is not None]
        loto_all_pos = bool(loto_vals) and all(v > 0 for v in loto_vals)
        if seed_cov_drop:
            any_coverage_drop = True
        if sev_app > 0:
            any_severe_appeared = True

        by_seed[str(ev_seed)] = {
            "eval_seed": ev_seed,
            "total_tasks": len(tasks_in_seed),
            "assessable_tasks": len(seed_dirs),
            "task_equal_mean_direction": task_equal_mean,
            "raw_win_tie_loss": {"improved": raw_imp, "tied": raw_tie, "declined": raw_dec, "common": raw_common},
            "coverage_delta_total": cov_delta_total,
            "coverage_dropped": seed_cov_drop,
            "severe_0_1": {
                "appeared": sev_app,
                "disappeared": sev_dis,
                "net": sev_app - sev_dis,
                "paired": paired_binary(seed_sev_pairs),
            },
            "leave_one_task_out": loto,
            "loto_min_direction": min(loto_vals) if loto_vals else None,
            "loto_all_positive": loto_all_pos,
            "by_task": per_task,
        }

    # Cross-seed common assessable tasks (exact intersection across all locked seeds)
    seed_task_sets = [set(task_dirs_by_seed[s].keys()) for s in seeds]
    common_tasks = sorted(set.intersection(*seed_task_sets)) if seed_task_sets else []
    per_task_cross_seed = {
        gid: sum(task_dirs_by_seed[s][gid] for s in seeds) / len(seeds)
        for gid in common_tasks
    }
    across_mean = (sum(per_task_cross_seed.values()) / len(per_task_cross_seed)) if per_task_cross_seed else None
    across_loto = {}
    for drop_gid in common_tasks:
        rem = [v for k, v in per_task_cross_seed.items() if k != drop_gid]
        across_loto[drop_gid] = (sum(rem) / len(rem)) if rem else None
    across_loto_vals = [v for v in across_loto.values() if v is not None]
    across_loto_all_pos = bool(across_loto_vals) and all(v > 0 for v in across_loto_vals)

    per_seed_means = [by_seed[str(s)]["task_equal_mean_direction"] for s in seeds]
    all_seeds_positive = all(m is not None and m > 0 for m in per_seed_means)
    all_seeds_loto_positive = all(by_seed[str(s)]["loto_all_positive"] for s in seeds)
    if any_severe_appeared:
        verdict = "harm_detected"
    elif any_coverage_drop:
        verdict = "insufficient_evidence"
    elif all_seeds_positive and all_seeds_loto_positive and across_loto_all_pos and len(common_tasks) >= 2:
        verdict = "recommend_expanded_replication"
    elif any(m is not None and m < 0 for m in per_seed_means):
        verdict = "insufficient_evidence"
    else:
        verdict = "insufficient_evidence"

    return {
        "candidate_arm": candidate_arm,
        "reference_arm": reference_arm,
        "seeds": list(seeds),
        "by_seed": by_seed,
        "across_seeds_common_tasks": {
            "common_task_ids": common_tasks,
            "common_task_count": len(common_tasks),
            "per_task_mean_direction": per_task_cross_seed,
            "task_equal_mean_direction": across_mean,
            "leave_one_task_out": across_loto,
            "loto_min_direction": min(across_loto_vals) if across_loto_vals else None,
            "loto_all_positive": across_loto_all_pos,
        },
        "overall_severe_0_1": paired_binary(all_severity_pairs),
        "all_seeds_positive": all_seeds_positive,
        "any_coverage_drop": any_coverage_drop,
        "any_severe_appeared": any_severe_appeared,
        "verdict": verdict,
    }


def v2_summarize(
    pack_path: Path,
    manifest_sha256: str,
    frozen: Path,
    freeze_sha256: str,
    key: Path,
    key_sha256: str,
    out: Path,
    *,
    comparisons: list[tuple[str, str]] | None = None,
):
    check_new(out)
    receipt = checked_json(frozen, freeze_sha256)
    require(receipt.get("schema") == V2_FREEZE_SCHEMA and receipt.get("status") == "passed"
            and receipt.get("tool_sha256") == sha(Path(__file__))
            and receipt.get("manifest_sha256") == manifest_sha256,
            "v2 freeze receipt does not bind this pack and tool")
    pack = v2_read_pack(pack_path, expected_manifest_sha256=manifest_sha256)
    require(receipt["templates_sha256"] == pack.manifest["templates"], "v2 frozen templates differ")
    require(set(receipt["ratings"]) == set(pack.tables), "v2 freeze receipt table set differs from pack")
    tables = {
        kind: v2_checked_ratings(pack, kind, Path(rec["path"]), rec["sha256"])
        for kind, rec in receipt["ratings"].items()
    }
    mapping = v2_checked_key(key, key_sha256, pack)

    by_split = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for rows in tables.values():
        for row in rows.values():
            split, gid, ev_seed, cand = row["split"], row["group_id"], row["eval_seed"], row["anonymous_id"]
            by_split[split][gid, ev_seed][row["region_id"]][mapping[split, gid, ev_seed, cand]] = row

    arms = list(pack.manifest["arms"])
    if comparisons is None:
        comparisons = [tuple(pair) for pair in (pack.manifest.get("comparisons") or [])]
        if not comparisons:
            if len(arms) == 2:
                comparisons = [(arms[1], arms[0])]
            else:
                # 4-arm default: compare final arm against every earlier arm plus step1 vs baselines
                comparisons = [(arms[-1], ref) for ref in arms[:-1]]
    for cand_arm, ref_arm in comparisons:
        require(cand_arm in arms and ref_arm in arms and cand_arm != ref_arm,
                f"Invalid v2 comparison pair: {(cand_arm, ref_arm)}")

    out_comparisons = {}
    for split in sorted(pack.manifest["splits"]):
        sp_seeds = list(pack.manifest["splits"][split].get("seeds", pack.manifest["seeds"]))
        out_comparisons[split] = {
            f"{cand_arm}_vs_{ref_arm}": _v2_compare_multiseed(
                by_split[split], candidate_arm=cand_arm, reference_arm=ref_arm, seeds=sp_seeds,
            )
            for cand_arm, ref_arm in comparisons
        }

    result = {
        "schema": V2_SUMMARY_SCHEMA,
        "manifest_sha256": manifest_sha256,
        "freeze_sha256": freeze_sha256,
        "private_key_sha256": key_sha256,
        "num_arms": pack.manifest["num_arms"],
        "arms": arms,
        "seeds": pack.manifest["seeds"],
        "reviewed_rows": {kind: len(table) for kind, table in tables.items()},
        "comparisons": out_comparisons,
    }
    save_json(out, result)
    return result


def v2_pairwise_adjudicate(
    template_path: Path,
    template_sha256: str,
    submission_path: Path,
    submission_sha256: str,
    key_path: Path,
    key_sha256: str,
    out: Path,
):
    """Verify, freeze, and summarize blinded side-by-side pairwise adjudication keeping disagreements explicitly."""
    check_new(out)
    tmpl = checked_json(template_path, template_sha256)
    require(isinstance(tmpl, list) and tmpl, "Empty pairwise adjudication template")
    sub_bytes = checked_bytes(submission_path, submission_sha256)
    if submission_path.suffix.lower() == ".csv":
        reader = csv.DictReader(io.StringIO(sub_bytes.decode("utf-8-sig"), newline=""), strict=True)
        expected_cols = V2_PAIRWISE_BINDINGS | V2_PAIRWISE_ANSWERS
        require(reader.fieldnames and set(reader.fieldnames) == expected_cols, "Unexpected pairwise CSV columns")
        sub_rows = list(reader)
        for r in sub_rows:
            r["eval_seed"] = int(r["eval_seed"])
    else:
        sub_rows = decode(sub_bytes)
    require(isinstance(sub_rows, list) and len(sub_rows) == len(tmpl), "Pairwise row count mismatch")
    tmpl_by_id = {r["row_id"]: r for r in tmpl}
    require(len(tmpl_by_id) == len(tmpl), "Duplicate row_id in pairwise template")
    key = checked_json(key_path, key_sha256)
    require(key.get("schema") == "spatial_nft_blind_pairwise_key_v2", "Unknown pairwise key schema")

    seen = set()
    counts = Counter()
    disagreements = []
    details = []
    for row in sub_rows:
        rid = row["row_id"]
        require(rid in tmpl_by_id and rid not in seen, f"Unknown or duplicate pairwise row: {rid}")
        seen.add(rid)
        orig = tmpl_by_id[rid]
        for col in V2_PAIRWISE_BINDINGS:
            require(row[col] == orig[col], f"Modified pairwise binding {col} at {rid}")
        verdict = row["pairwise_verdict"]
        require(verdict in ("left_better", "right_better", "tie", "unassessable"), f"Invalid pairwise verdict: {rid}")
        note = str(row["evidence_note"]).strip()
        require(note and note.lower() not in {"na", "n/a", "none", "?"}, f"Missing pairwise evidence_note: {rid}")
        krec = key["rows"][rid]
        if verdict == "left_better":
            winner = krec["left_arm"]
        elif verdict == "right_better":
            winner = krec["right_arm"]
        else:
            winner = verdict
        counts[winner] += 1
        first_pass = krec.get("first_pass_direction")
        agreed = (first_pass is None) or (
            (first_pass == "improved" and winner == krec["candidate_arm"])
            or (first_pass == "declined" and winner == krec["reference_arm"])
            or (first_pass == "tied" and winner == "tie")
        )
        rec = {
            "row_id": rid,
            "split": orig["split"],
            "group_id": orig["group_id"],
            "eval_seed": orig["eval_seed"],
            "region_id": orig["region_id"],
            "selection_reason": orig["selection_reason"],
            "pairwise_winner": winner,
            "first_pass_direction": first_pass,
            "agreed_with_first_pass": agreed,
            "evidence_note": note,
        }
        details.append(rec)
        if not agreed:
            disagreements.append(rec)

    result = {
        "schema": V2_PAIRWISE_SUMMARY_SCHEMA,
        "template_sha256": template_sha256,
        "submission_sha256": submission_sha256,
        "key_sha256": key_sha256,
        "total_rows": len(details),
        "winner_counts": dict(counts),
        "disagreement_count": len(disagreements),
        "disagreements": disagreements,
        "details": details,
    }
    save_json(out, result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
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

    for name in ("v2-audit", "v2-freeze", "v2-summarize"):
        command = commands.add_parser(name)
        command.add_argument("--pack", type=Path, required=True)
        command.add_argument("--manifest-sha256", required=True)
        command.add_argument("--out", type=Path, required=True)
        if name == "v2-freeze":
            command.add_argument("--hand", type=Path, required=True)
            command.add_argument("--hand-sha256", required=True)
            command.add_argument("--interaction", type=Path, default=None)
            command.add_argument("--interaction-sha256", default=None)
        if name == "v2-summarize":
            command.add_argument("--freeze", dest="frozen", type=Path, required=True)
            command.add_argument("--freeze-sha256", required=True)
            command.add_argument("--key", type=Path, required=True)
            command.add_argument("--key-sha256", required=True)

    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    args["pack_path"] = args.pop("pack")
    functions = {
        "audit": audit,
        "prepare": prepare,
        "freeze": freeze,
        "summarize": summarize,
        "v2-audit": v2_audit,
        "v2-freeze": v2_freeze,
        "v2-summarize": v2_summarize,
    }
    try:
        result = functions[command](**args)
    except (ValueError, KeyError, TypeError, OSError, csv.Error) as exc:
        parser.exit(1, f"{command} failed: {exc}\n")
    print(json.dumps({"status": "passed", "output": str(args["out"]),
                      "sha256": sha(args["out"]) if args["out"].is_file() else None,
                      "counts": result.get("counts", result.get("reviewed_rows", result.get("validation")))},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    main()
