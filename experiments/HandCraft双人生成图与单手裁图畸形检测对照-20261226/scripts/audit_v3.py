"""Bind HandCraft inputs to the existing V3 blind labels and verify native crop pixels."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from PIL import Image


BLIND_SHA = "3679d8fb9e9bc91a0c7ba400577f310067a9c92553268eb708dca6a8e2d286b4"
HAND_SLOTS = {
    "p1:left_hand": ("07_cand_p1_left_hand", "08_cand_p1_left_hand"),
    "p1:right_hand": ("08_cand_p1_right_hand", "09_cand_p1_right_hand"),
    "p2:left_hand": ("09_cand_p2_left_hand", "10_cand_p2_left_hand"),
    "p2:right_hand": ("10_cand_p2_right_hand", "11_cand_p2_right_hand"),
}
LABEL_COUNTS = {
    "natural_separated": 108,
    "normal_closed_fingers": 64,
    "narrow_adhesion": 18,
    "fused_fingers": 4,
    "unassessable_occluded": 126,
}


def digest(data):
    return sha256(data).hexdigest()


def read_json(path):
    raw = path.read_bytes()
    return json.loads(raw), digest(raw)


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def require(ok, description):
    if not ok:
        raise ValueError(description)


def image_and_sha(path):
    raw = path.read_bytes()
    with Image.open(BytesIO(raw)) as image:
        require(image.format == "PNG", f"Expected PNG: {path}")
        rgb = image.convert("RGB")
    return rgb, digest(raw)


def v3_normalized_box(box, size):
    """Use the integer rounding and clipping rule recorded by the V3 preparer."""
    w, h = size
    x0 = max(0, min(w - 1, int(round(float(box[0]) * w / 1000))))
    y0 = max(0, min(h - 1, int(round(float(box[1]) * h / 1000))))
    x1 = max(x0 + 1, min(w, int(round(float(box[2]) * w / 1000))))
    y1 = max(y0 + 1, min(h, int(round(float(box[3]) * h / 1000))))
    return [x0, y0, x1, y1]


def audit(root):
    blind_file = root / "data/v3_blind_visual_reference.json"
    blind, blind_sha = read_json(blind_file)
    require(blind_sha == BLIND_SHA, "Frozen V3 blind reference SHA mismatch")
    index, index_sha = read_json(root / "dataset/index_anon.json")
    private, private_sha = read_json(root / "private/task_anonymization_map.json")
    task_keys = [f"Task_{number:03}" for number in range(1, 11)]
    candidate_keys = [f"C{number:02}" for number in range(1, 9)]
    require(sorted(blind["tasks"]) == task_keys, "Unexpected frozen blind-reference tasks")
    require(sorted(private["by_anon_id"]) == task_keys, "Unexpected private mapping tasks")
    require([entry["anon_task_id"] for entry in index["tasks"]] == task_keys, "Unexpected V3 index tasks")
    totals = Counter()
    labels = Counter()
    tasks = []
    for entry in index["tasks"]:
        tid = entry["anon_task_id"]
        label_task = blind["tasks"][tid]
        expected_label_keys = {f"{cid}_{region}" for cid in candidate_keys for region in HAND_SLOTS}
        require(set(label_task["finger_separation"]) == expected_label_keys, f"{tid}: hand labels")
        require(sorted(label_task["whole_body"]) == candidate_keys, f"{tid}: whole-body labels")
        manifest_path = root / "dataset" / tid / "task_manifest_anon.json"
        require(Path(entry["manifest_path"]) == manifest_path, f"{tid}: index path")
        manifest, manifest_sha = read_json(manifest_path)
        require(manifest["anon_task_id"] == tid, f"{tid}: manifest task ID")
        require(sorted(manifest["candidates"]) == candidate_keys, f"{tid}: candidate IDs")
        require(sorted(manifest["read_order"]) == candidate_keys, f"{tid}: candidate read order")
        provenance = private["by_anon_id"][tid]
        require(provenance["anon_task_id"] == tid, f"{tid}: private mapping task ID")
        origin = private["by_orig_id"][provenance["orig_task_id"]]
        require(origin == provenance, f"{tid}: private mapping is not reversible")
        historical_ws = None
        board_cells = {}
        if entry["source_split"] == "v2_core_5tasks":
            parent_manifest = Path(provenance["v2_source_dir"]) / "task_manifest.json"
            parent, parent_sha = read_json(parent_manifest)
            require(parent["task_id"] == provenance["orig_task_id"], f"{tid}: V2 parent task")
            parent_candidates = parent["candidates"]
        else:
            require(entry["source_split"] == "hard_sample_pool", f"{tid}: unknown provenance")
            historical_ws = Path(provenance["source_dir"]) / "judge_workspace"
            parent, parent_sha = read_json(historical_ws / "manifest.json")
            parent_candidates = {item["candidate_id"]: item for item in parent["candidates"]}
            for cells in (parent.get("roi_boards") or {}).values():
                for cell in cells:
                    board_cells[cell["column"], cell["region_id"]] = cell.get("crop_xyxy")
        require(parent["group_id"] == provenance["group_id"], f"{tid}: parent group ID")
        require(parent["read_order"] == manifest["read_order"], f"{tid}: parent read order")
        require(parent.get("person_mapping", []) == manifest["person_mapping"], f"{tid}: person mapping drift")
        totals["tasks_with_explicit_person_mapping"] += bool(manifest["person_mapping"])
        source_path = Path(manifest["references"]["source_path"])
        source_image, source_sha = image_and_sha(source_path)
        require(source_sha == manifest["source_sha256"] and list(source_image.size) == manifest["source_wh"],
                f"{tid}: source image integrity")
        view_assets = {"source_a": {"path": str(source_path), "sha256": source_sha}}
        for field, name in (("target_gt", "target_gt_b"), ("target_pose", "target_skeleton")):
            assets = provenance["human_review_assets"]
            path_text = assets.get(f"{field}_path")
            if path_text and Path(path_text).is_file():
                view_assets[name] = {"path": path_text, "sha256": digest(Path(path_text).read_bytes())}
                totals[f"review_{name}_available"] += 1
            else:
                reason = assets.get(f"{field}_missing_reason") or "referenced file absent on disk"
                view_assets[name] = {"missing_reason": reason}
        candidate_rows = []
        for cid in candidate_keys:
            candidate = manifest["candidates"][cid]
            parent_candidate = parent_candidates[cid]
            tag = f"{tid}/{cid}"
            require(candidate["candidate_id"] == parent_candidate["candidate_id"] == cid, f"{tag}: candidate binding")
            full_path = Path(candidate["full_path"])
            require(full_path == manifest_path.parent / "candidates" / cid / "02_candidate_full.png",
                    f"{tag}: full path binding")
            full, full_sha = image_and_sha(full_path)
            require(full_sha == candidate["full_sha256"] and list(full.size) == candidate["full_wh"],
                    f"{tag}: full image integrity")
            if historical_ws is None:
                upstream_full = Path(parent_candidate["full_path"])
                require(full_sha == parent_candidate["full_sha256"], f"{tag}: V2 full SHA")
            else:
                upstream_full = historical_ws / "candidates" / cid / "full.png"
            require(full_sha == digest(upstream_full.read_bytes()), f"{tag}: upstream full file differs")
            totals["full_png_verified"] += 1
            hands = []
            for rid, (slot, old_slot) in HAND_SLOTS.items():
                hand = candidate["rois"][slot]
                hand_tag = f"{tag}/{rid}"
                require(hand["available"] and hand["region_id"] == rid, f"{hand_tag}: hand-slot binding")
                path = Path(hand["path"])
                require(path == full_path.parent / "rois" / f"{slot}.png", f"{hand_tag}: path binding")
                box = hand["crop_xyxy"]
                x0, y0, x1, y1 = box
                require(all(type(value) is int for value in box), f"{hand_tag}: crop pixel box must be integral")
                require(0 <= x0 < x1 <= full.width and 0 <= y0 < y1 <= full.height, f"{hand_tag}: out-of-bounds box")
                require(hand["orig_wh"] == list(full.size), f"{hand_tag}: original canvas")
                roi, roi_sha = image_and_sha(path)
                require(roi.size == (x1 - x0, y1 - y0) == (hand["width"], hand["height"]), f"{hand_tag}: crop dimensions")
                roi_rgb = roi.tobytes()
                require(roi_sha == hand["png_sha256"] and digest(roi_rgb) == hand["pixels_sha256"], f"{hand_tag}: crop SHA")
                require(roi_rgb == full.crop(box).tobytes(), f"{hand_tag}: crop is not the specified full-image pixel slice")
                if historical_ws is None:
                    upstream_hand = parent_candidate["rois"][old_slot]
                    require(upstream_hand["region_id"] == rid, f"{hand_tag}: V2 region ID")
                    require(box == upstream_hand["crop_xyxy"], f"{hand_tag}: V2 crop box")
                    require(roi_sha == upstream_hand["png_sha256"] == digest(Path(upstream_hand["path"]).read_bytes()),
                            f"{hand_tag}: V2 crop SHA")
                    crop_binding = "v2_roi_manifest"
                else:
                    upstream_box = board_cells.get((cid, rid))
                    crop_binding = "rollout_roi_boards"
                    if upstream_box is None:
                        upstream_box = v3_normalized_box(parent_candidate["roi_boxes_1000"][rid.replace(":", "_")], full.size)
                        crop_binding = "rollout_roi_boxes_1000"
                    require(box == upstream_box, f"{hand_tag}: rollout crop box")
                totals[crop_binding] += 1
                label_key = f"{cid}_{rid}"
                label = label_task["finger_separation"][label_key]
                labels[label] += 1
                person, side = rid.split(":")
                hands.append({"region_id": rid, "person_id": person, "side": side.removesuffix("_hand"),
                              "path": str(path), "png_sha256": roi_sha, "rgb_sha256": hand["pixels_sha256"],
                              "crop_xyxy": box, "wh": list(roi.size), "crop_binding": crop_binding,
                              "v3_label": label, "v3_note": label_task["finger_notes"].get(label_key)})
            candidate_rows.append({"candidate_id": cid, "full_png_path": str(full_path), "full_png_sha256": full_sha,
                                   "full_wh": list(full.size), "hands": hands})
        tasks.append({"task_id": tid, "task_manifest_sha256": manifest_sha, "upstream_manifest_sha256": parent_sha,
                      "source_split": entry["source_split"], "review_only_assets": view_assets, "candidates": candidate_rows})
    require(dict(labels) == LABEL_COUNTS, "Unexpected V3 hand label totals")
    require(totals["full_png_verified"] == 80, "Unexpected full-image count")
    totals["hand_png_box_pixel_slot_verified"] = sum(totals[k] for k in (
        "v2_roi_manifest", "rollout_roi_boards", "rollout_roi_boxes_1000"))
    require(totals["hand_png_box_pixel_slot_verified"] == 320, "Unexpected hand count")
    summary = {"schema": "handcraft_node1_input_manifest_v1", "v3_blind_reference_path": str(blind_file),
               "v3_blind_reference_sha256": blind_sha, "v3_index_sha256": index_sha, "v3_private_mapping_sha256": private_sha,
               "counts": dict(totals), "v3_hand_labels": dict(labels),
               "person_mapping_scope": "Checked archived p1/p2 and left/right slot bindings; no independent person or pose reassignment.",
               "review_only_assets_are_detector_inputs": False}
    return {**summary, "tasks": tasks}, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    manifest, summary = audit(args.v3_root)
    write_json(args.output, manifest)
    write_json(args.summary, summary)
    print(json.dumps(summary["counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
