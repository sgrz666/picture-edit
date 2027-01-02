"""Export an independent, blinded HAD localization revision from the supervisor's frozen inputs."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from itertools import combinations
import json
from pathlib import Path
import random
import shutil

from PIL import Image

from audit_dev_neighbors import REVIEWED_PAIRS_SHA256, audit_pairs
from prepare_had import ROOT, SEED, dhash, read_rows, sha256, short_side, write_json, write_rows
from review import (Choice, PHASH_MAX_DISTANCE, QUOTAS, anonymous_id, intersect, render_choices,
                    write_page)
from verify_review import require, verify

SEED_V2 = SEED + 1
CONTROL = "unannotated"
CONTROL_PAIRS = {"mj": 13, "sdxl": 9, "dalle3": 6, "dalle2": 2}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def other_annotations(window, row):
    return [hand["instance_id"] for hand in row["local_hands"] if intersect(window, hand["box"]) > 0]


def location_choice(item, private, candidate, by_image, blocked):
    row = by_image[item["image"]]
    box = [float(item[key]) for key in ("x1", "y1", "x2", "y2")]
    require(row["split"] == "train" and not row["exclusions"] and row["group"] not in blocked,
            f"Excluded selection at {item['slot']}")
    require(row["generator"] == private["generator"], "Generator changed")
    require(short_side(box) >= 80, "Draft short side below 80")
    replacement = row["image"] != private["image"]
    if replacement:
        require(private["source"] == CONTROL, "Changed an annotated source")
    annotation = None
    if private["source"] != CONTROL:
        annotation = next(hand for hand in row["local_hands"]
                          if hand["instance_id"] == private["original_hand_instance_id"])
        require(annotation["box"] == private["original_hand_box_xyxy"]
                and annotation["level"] == private["source"]
                and intersect(box, annotation["box"]) > 0, "Wrong HAD anchor")
    if replacement:
        method = "ai_visual_replacement"
    elif box == candidate["hand_box_xyxy"]:
        method = "sdpose_retained_after_ai_review"
    elif "search_region" in private["hand_box_method"]:
        method = "ai_visual_box_from_had_anchor"
    else:
        method = "ai_visual_redraw"
    evidence = {"actor": "AI", "prior_slot": int(item["slot"]), "prior_hand_id": private["hand_id"],
                "target": item["target_note"], "change_reason": item["change_reason"]}
    return Choice(row, private["source"], box, annotation, method, evidence)


def find_conflicts(subset, field):
    for left, right in combinations(subset, 2):
        dist = (int(left[field], 16) ^ int(right[field], 16)).bit_count()
        if dist <= PHASH_MAX_DISTANCE:
            raise ValueError(f"Near duplicates: {field}, {left['hand_id']}, {right['hand_id']}")


def audit_candidates(out, manifest, hidden, population):
    by_image = {r["image"]: r for r in population}
    identities = []
    for item, source in zip(manifest, hidden, strict=True):
        row = by_image[source["image"]]
        require(row["corpus"] == "train_ALL", "Wrong corpus")
        if source["source"] == CONTROL:
            hits = other_annotations(item["crop_window_xyxy"], row)
            require(not hits, f"Mixed crop {item['hand_id']} includes HAD hand(s) {hits}")
        with Image.open(out / "review" / item["crop_image"]) as im:
            identities.append({"hand_id": item["hand_id"], "crop_dhash": dhash(im),
                               "source_dhash": row["dhash64"]})
    find_conflicts(identities, "crop_dhash")
    find_conflicts(identities, "source_dhash")
    write_rows(out / "audit" / "fingerprints.jsonl", identities)


def bind_pairs(choices, prior):
    references = {record["hand_id"]: obj for record, obj in zip(prior, choices, strict=True)
                  if obj.kind != CONTROL}
    for origin, choice in zip(prior, choices, strict=True):
        if choice.kind == CONTROL:
            ref = references.pop(origin["evidence"]["reference_hand_id"])
            choice.evidence.update(
                reference_generator=ref.row["generator"], reference_image_size=ref.row["size"],
                reference_hand_short_side=short_side(ref.hand_box),
                reference_hand_id=anonymous_id(SEED, ref.row, ref.hand_box),
            )
    require(not references, "Unpaired anchor")


def generate(cfg):
    old, out = cfg.prior, cfg.output
    audit = out / "audit"
    if out.exists():
        raise FileExistsError(out)
    old_manifest = read_rows(old / "candidates.jsonl")
    old_labels = read_rows(old / "audit" / "original_labels.jsonl")
    previous = json.loads((old / "split_audit.json").read_text())
    inventory = Path(previous["population_inventory"])
    population_path = inventory / "population.jsonl"
    digest = sha256(population_path)
    supervisor = json.loads(cfg.statistics.read_text(encoding="utf-8"))
    require(sha256(cfg.neighbors) == REVIEWED_PAIRS_SHA256, "Near-duplicate review input changed")
    warnings = json.loads(cfg.neighbors.read_text(encoding="utf-8"))
    require(digest == warnings["population_sha256"] == previous["population"]["population_sha256"],
            "Supervisor and inventory differ")
    require(sha256(old / "candidates.jsonl") == supervisor["candidates_sha256"], "Stale supervisor report")
    population = read_rows(population_path)
    by_image = {r["image"]: r for r in population}
    blocked_rows = read_rows(old / "audit" / "candidate_exclusions.jsonl")
    blocked = {row["group"] for row in blocked_rows if row["reason"] == "held_out_full_image_dhash_pending_review"}
    require(len(blocked) == supervisor["train_groups_held"], "Blocked training groups changed")

    edits, inspection = read_csv(cfg.edits), read_csv(cfg.inspection)
    require(len(edits) == len(inspection) == len(old_manifest) == len(old_labels) == 60, "Incomplete inputs")
    choices, crosswalk, changed = [], [], Counter()
    for i, (edit, check, draft, original) in enumerate(zip(edits, inspection, old_manifest, old_labels), 1):
        require(int(edit["slot"]) == int(check["盲审顺序"]) == i and
                edit["old_id"] == check["匿名编号"] == draft["hand_id"] == original["hand_id"] and
                check["原裁片SHA256"] == draft["crop_sha256"] == sha256(old / "review" / draft["crop_image"]),
                f"Wrong supervisor binding at {i}")
        choice = location_choice(edit, original, draft, by_image, blocked)
        old_hits = other_annotations(draft["crop_window_xyxy"], by_image[original["image"]])
        if original["source"] == CONTROL:
            require(len(old_hits) == int(check["未标手裁片与其他HAD手框相交数"]), "Supervisor collision mismatch")
        elif original["original_hand_instance_id"] not in old_hits:
            raise ValueError("Old positive lost its anchor")
        choice.evidence["supervisor_action"] = check["复核操作"]
        choice.evidence["supervisor_note"] = check["画面依据或注意事项"]
        choice.evidence["priority"] = edit["priority"]
        if choice.method == "sdpose_retained_after_ai_review":
            require(check["复核操作"] == "常规人工核框", "Required correction missing")
        choices.append(choice)
        action = "保留"
        if choice.row["image"] != original["image"]:
            action = "同层替换"
        elif choice.hand_box != draft["hand_box_xyxy"]:
            action = "补框" if "search_region" in original["hand_box_method"] else "重框"
        require(not old_hits or original["source"] != CONTROL or action != "保留",
                f"Control with neighboring HAD annotation was retained at {i}")
        changed[action] += 1
        crosswalk.append({
            "旧序号": i, "旧编号": draft["hand_id"], "新编号": anonymous_id(SEED, choice.row, choice.hand_box),
            "处理": action, "原复核": check["复核操作"], "原目标": original["image"],
            "新目标": choice.row["image"], "原框": json.dumps(draft["hand_box_xyxy"]),
            "新框": json.dumps(choice.hand_box), "改动原因": edit["change_reason"], "定位依据": edit["target_note"],
            "优先级": edit["priority"], "原裁片SHA256": draft["crop_sha256"],
            "旧未标裁窗相交数": len(old_hits) if original["source"] == CONTROL else "",
        })
    require(Counter(x.kind for x in choices) == QUOTAS, "Missing source stratum")
    require(Counter(x.row["generator"] for x in choices if x.kind == CONTROL) == CONTROL_PAIRS,
            "Generator quotas changed")
    bind_pairs(choices, old_labels)
    random.Random(SEED_V2).shuffle(choices)
    audit.mkdir(parents=True)
    dev = audit_pairs(population, warnings, cfg.dataset, audit)
    neutral, original = render_choices(out, cfg.dataset, choices)
    audit_candidates(out, neutral, original, population)
    by_id = {rec["hand_id"]: (i, rec) for i, rec in enumerate(neutral, 1)}
    for entry in crosswalk:
        pos, rec = by_id[entry["新编号"]]
        entry["新序号"] = pos
        entry["新裁片SHA256"] = rec["crop_sha256"]
        entry["新未标裁窗相交数"] = 0 if entry["旧未标裁窗相交数"] != "" else ""
        require((entry["处理"] == "保留") == (entry["原裁片SHA256"] == rec["crop_sha256"]),
                "A changed crop has identical output, or a retained one changed")
    write_csv(audit / "changes.csv", crosswalk)
    write_csv(audit / "ai_localization.csv", [
        {"新序号": i, "匿名编号": item["hand_id"], "目标与可见依据": item["evidence"]["target"],
         "优先级": item["evidence"]["priority"], "框坐标": json.dumps(row["hand_box_xyxy"]),
         "标注来源": "AI 辅助定位", "人工核框": "待复核", "人工结构结论": ""}
        for i, (row, item) in enumerate(zip(neutral, original), 1)])
    write_page(out / "review", neutral)
    write_rows(out / "candidates.jsonl", neutral)
    write_rows(audit / "original_labels.jsonl", original)
    write_rows(audit / "candidate_exclusions.jsonl", blocked_rows)
    write_rows(audit / "manual_boxes_pending.jsonl",
               ({"hand_id": item["hand_id"], "status": "待人工核框"} for item in neutral))
    shutil.copyfile(old / "source.json", out / "source.json")
    write_json(out / "split_audit.json", {
        "population_inventory": str(inventory), "population": previous["population"],
        "prior_snapshot": str(old), "prior_manifest_sha256": supervisor["candidates_sha256"],
        "inputs": {p.name: sha256(p) for p in (cfg.edits, cfg.inspection, cfg.statistics, cfg.neighbors,
                                              old / "audit" / "original_labels.jsonl", old / "source.json")},
        "candidate_counts": Counter(x.kind for x in choices),
        "candidate_generators_by_origin": {key: Counter(x.row["generator"] for x in choices
                                                        if x.kind == key) for key in QUOTAS},
        "localization_methods": Counter(x.method for x in choices), "change_counts": changed,
        "manual_box_fallback_count": 0, "human_localizations_verified": 0, "human_labels_verified": 0,
        "control_crop_annotated_hand_intersections": 0,
        "original_control_crops_with_intersection": sum(bool(t["旧未标裁窗相交数"]) for t in crosswalk),
        "original_held_train_groups": len(blocked), "dev_test": dev,
        "order_seed": SEED_V2, "training_gate": "closed", "stage": "stage_1_v2_awaiting_review",
        "strict_control_crop": True,
        "page_sha256": sha256(out / "review" / "index.html"),
        "candidates_sha256": sha256(out / "candidates.jsonl"),
        "limitations": ["定位来自 AI 看图初审，HAD 原标不作为结构答案，实际人物身份未核实。",
                        "留出集还没有手裁片，裁片相似度检查限于本批。"],
    })
    result = verify(out, cfg.dataset)
    require(result["candidate_quota_met"], "Quota readback failed")
    write_json(out / "verification.json", result)
    print(json.dumps([result, changed, dev], ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=ROOT)
    parser.add_argument("--edits", type=Path, required=True)
    parser.add_argument("--inspection", type=Path, required=True)
    parser.add_argument("--statistics", type=Path, required=True)
    parser.add_argument("--neighbors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    generate(parser.parse_args())
