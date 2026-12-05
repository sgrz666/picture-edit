"""Read existing HIA/TikTok releases and write a compact, reproducible inventory.

The only output is --output. Source images, geometry and release metadata are never
changed. Path coverage is measured on every frame; image decoding is sampled and
must not be interpreted as a semantic quality review.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Iterable


SPLITS = ("train", "val", "test")
ROOT = Path("/data/shangguanrz/pic-edit-datasets")
HIA_MODALITIES = {
    "rgb": "rgb_path", "dwpose_2d_json": "pose_path", "smplx_params": "smplx_params_path",
    "dwpose_3d": "dwpose_3d_path", "normal": "normal_path", "depth": "depth_path",
    "camera": "camera_path",
}
TIKTOK_MODALITIES = {
    "rgb": "rgb", "person_mask": "person_mask", "densepose": "densepose",
    "dwpose_2d_png": "dwpose_png", "dwpose_2d_json": "dwpose_json",
    "normal": "normal", "depth_vis": "depth_vis", "smplx_mask": "smplx_mask",
    "smplx_params": "paths.smplestx_params", "frame_map": "paths.smplestx_frame_map",
    "raw_depth": "paths.raw_depth", "dwpose_3d": "dwpose_3d",
}


def read_json(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_number}: expected an object")
                yield row


def field(row, name):
    for part in name.split("."):
        if not isinstance(row, dict):
            return None
        row = row.get(part)
    return row


def file_nonempty(path):
    if not isinstance(path, str) or not path:
        return False
    candidate = Path(path)
    return candidate.is_file() and candidate.stat().st_size > 0


def pose_shape_valid(path, kind):
    try:
        data = read_json(Path(path))
        points = data.get("candidate" if kind == "hia" else "keypoints_norm", [])
        scores = data.get("confidence" if kind == "hia" else "scores", [])
        return len(points) == len(scores) == 134 and all(len(point) == 2 for point in points)
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def hand_mapping_key(row):
    return json.dumps({name: row.get(name) for name in ("hand_block_slices", "hand_body_wrist_indices")},
                      sort_keys=True)


def hand_mapping_distribution(counts):
    return [{**json.loads(key), "frames": count} for key, count in counts.most_common()]


def summarize_rows(records: Iterable[dict], kind: str, image_samples: int = 0):
    modalities = HIA_MODALITIES if kind == "hia" else TIKTOK_MODALITIES
    coverage = {name: {"declared": 0, "existing_nonempty": 0, "missing_examples": []}
                for name in modalities}
    count = 0
    identifiers, videos, groups, hashes, schemas, keys = set(), set(), set(), set(), Counter(), set()
    pose_shape = {"checked": 0, "valid": 0, "invalid_examples": []}
    usability = Counter()
    hand_mappings = Counter()
    decode = {"sampled": 0, "decoded": 0, "invalid_examples": [],
              "scope": "first N available RGB frames per split; no geometry semantic validation"}
    for row in records:
        count += 1
        keys.update(row)
        if kind == "hia":
            identifiers.add(row["frame_id"])
            videos.add(row["clip_id"])
            groups.add(row.get("group_id", row["clip_id"]))
            if row.get("source_video_sha256"):
                hashes.add(row["source_video_sha256"])
            schemas[str(row.get("schema"))] += 1
            for name in ("face_usable", "hand_a_usable", "hand_b_usable"):
                usability[name] += int(bool(row.get(name)))
            if row.get("hand_block_slices") or row.get("hand_body_wrist_indices"):
                hand_mappings[hand_mapping_key(row)] += 1
        else:
            identifiers.add((row["sequence_id"], row["stem"]))
            videos.add(row["sequence_id"])
            groups.add(row.get("source_video_group", row["sequence_id"]))
        for name, key in modalities.items():
            path = field(row, key)
            current = coverage[name]
            current["declared"] += int(bool(path))
            if file_nonempty(path):
                current["existing_nonempty"] += 1
            elif path and len(current["missing_examples"]) < 3:
                current["missing_examples"].append(path)
        pose_path = field(row, modalities["dwpose_2d_json"])
        pose_shape["checked"] += 1
        if file_nonempty(pose_path) and pose_shape_valid(pose_path, kind):
            pose_shape["valid"] += 1
        elif len(pose_shape["invalid_examples"]) < 3:
            pose_shape["invalid_examples"].append(pose_path)
        rgb_path = field(row, modalities["rgb"])
        if decode["sampled"] < image_samples and file_nonempty(rgb_path):
            decode["sampled"] += 1
            try:
                from PIL import Image
                with Image.open(rgb_path) as image:
                    image.load()
                    if min(image.size) < 1:
                        raise ValueError("empty dimensions")
                    decode["decoded"] += 1
            except (OSError, ValueError, ImportError) as error:
                decode["invalid_examples"].append({"path": rgb_path, "error": str(error)})
    for current in coverage.values():
        current["coverage_rate"] = current["existing_nonempty"] / count if count else None
        current["declared_path_validity_rate"] = (
            current["existing_nonempty"] / current["declared"] if current["declared"] else None)
    return {"frames": count, "unique_frames": len(identifiers),
            "duplicate_frame_rows": count - len(identifiers),
            "videos_or_sequences": len(videos), "source_groups": len(groups),
            "source_video_hashes": len(hashes), "schemas": dict(schemas), "keys": sorted(keys),
            "modalities": coverage, "pose_json_shape": pose_shape,
            "usable_region_frames": dict(usability), "rgb_decode_sample": decode,
            "hand_mapping_distribution": hand_mapping_distribution(hand_mappings)}


def summarize_pairs(path: Path, kind: str):
    count, ids, targets, clips = 0, set(), set(), set()
    self_pairs, mismatched_splits = 0, 0
    expected_split = path.stem.replace("pairs_", "").replace("_pairs", "")
    for row in rows(path):
        count += 1
        ids.add(row["pair_id"])
        if kind == "hia":
            targets.add(row["target_frame_id"])
            clips.add(row["clip_id"])
            self_pairs += int(row["source_frame_id"] == row["target_frame_id"])
        else:
            targets.add((row["sequence_id"], row["target_stem"]))
            clips.add(row["sequence_id"])
            self_pairs += int(row["source_stem"] == row["target_stem"])
        mismatched_splits += int(row.get("split") != expected_split)
    return {"pairs": count, "unique_pair_ids": len(ids), "unique_targets": len(targets),
            "videos_or_sequences_with_pairs": len(clips), "self_pairs": self_pairs,
            "split_label_mismatches": mismatched_splits}


def summarize_hia_records(directory: Path):
    result = Counter(videos=0, evaluated_frames=0, saved_frames=0,
                     main_pass_evaluations=0, strict_pass_evaluations=0, records_with_error_field=0)
    invalid = []
    for path in sorted(directory.glob("*.json")):
        try:
            record = read_json(path)
            result["videos"] += 1
            evaluations = record.get("evaluations", [])
            result["evaluated_frames"] += len(evaluations)
            result["saved_frames"] += len(record.get("frames", []))
            result["main_pass_evaluations"] += sum(bool(row.get("main_pass")) for row in evaluations)
            result["strict_pass_evaluations"] += sum(bool(row.get("strict_subset")) for row in evaluations)
            result["records_with_error_field"] += int(bool(record.get("error") or record.get("errors")))
        except (OSError, ValueError, TypeError, AttributeError) as error:
            invalid.append({"path": str(path), "error": str(error)})
    return {**dict(result), "invalid_records": invalid[:10], "invalid_record_count": len(invalid),
            "source": str(directory), "staging_excluded": True}


def describe(path: Path):
    stat = path.stat()
    return {"path": str(path), "bytes": stat.st_size,
            "mtime_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()}


def summarize_release(release: Path, kind: str, images: int):
    splits = {}
    for split in SPLITS:
        manifest = release / "manifests" / f"{split}.jsonl" if kind == "hia" else release / f"{split}.jsonl"
        pair = release / f"pairs_{split}.jsonl" if kind == "hia" else release.parent / (
            "pairs_strict_v1" if release.name == "strict_visual_v1" else "pairs") / f"{split}_pairs.jsonl"
        print(f"inventory {manifest}", flush=True)
        result = summarize_rows(rows(manifest), kind, images)
        result.update(summarize_pairs(pair, kind))
        result["manifest"] = describe(manifest)
        result["pair_manifest"] = describe(pair)
        splits[split] = result
    totals = {key: sum(result[key] for result in splits.values())
              for key in ("frames", "unique_frames", "videos_or_sequences", "source_groups", "pairs")}
    return {"splits": splits, "totals": totals,
            "count_scope": "videos/groups totals sum disjoint released splits, not raw pool size"}


def quality_evidence(full: Path, small: Path):
    path = full / "release" / "quality_gate_audit.json"
    audit = read_json(path)
    strata = audit.get("strata", {})
    sources = sorted({source for value in strata.values() for source in value.get("review_sources", [])})
    indices = []
    for source in sources:
        index_path = small / source / "index.json"
        if index_path.is_file():
            data = read_json(index_path)
            indices.append({"index": describe(index_path), "human_confirmed": data.get("human_confirmed"),
                            "selected_records": len(data.get("records", [])),
                            "pages": len(data.get("pages", [])),
                            "existing_page_files": sum(file_nonempty(item) for item in data.get("pages", [])),
                            "coverage": data.get("coverage", {})})
    return {"audit": describe(path), "strata": len(strata),
            "approved_strata_claimed": sum(bool(value.get("approved")) for value in strata.values()),
            "pool_frames_claimed": sum(value.get("pool_frames", 0) for value in strata.values()),
            "reviewed_frames_claimed": sum(value.get("reviewed_frames", 0) for value in strata.values()),
            "same_audit_as_small_release": path.read_bytes() == (
                small / "release_v2" / "quality_gate_audit.json").read_bytes(),
            "review_sources": indices,
            "independent_full_release_human_review_verified": False,
            "finding": "16 approved flags reuse small-pool strata; referenced display indices have human_confirmed=false. Display pages exist, but this light audit found no independent human confirmation; expanded-pool QC remains to be recorded."}


def raw_tiktok_inventory(root: Path):
    source = root / "TikTok_dataset" / "TikTok_dataset"
    geometry = root / "TikTok_3d_assets_native"
    count = Counter(sequences=0, rgb_frames=0, smplx_params_files=0, geometry_done_markers=0,
                    geometry_done_pass=0, frames_with_normal_depth_mask=0)
    for sequence in sorted(source.iterdir()):
        images = sequence / "images"
        if not images.is_dir():
            continue
        count["sequences"] += 1
        rgb = {path.stem for path in images.iterdir() if path.is_file()}
        count["rgb_frames"] += len(rgb)
        asset = geometry / sequence.name
        count["smplx_params_files"] += int(file_nonempty(str(asset / "smplestx" / "params.pt")))
        marker = asset / "_ASSETS_DONE.json"
        if marker.is_file():
            count["geometry_done_markers"] += 1
            count["geometry_done_pass"] += int(read_json(marker).get("status") == "PASS")
        complete = rgb
        for name in ("normal", "depth_vis", "smplx_mask"):
            directory = asset / name
            stems = {path.stem for path in directory.glob("*") if path.is_file() and path.stat().st_size}
            count[name + "_frames"] += len(stems)
            complete = complete & stems
        count["frames_with_normal_depth_mask"] += len(complete)
    count["dwpose_png_files"] = sum(1 for _ in (root / "TikTok_v3" / "dwpose_v1").glob("*/dwpose/*.png"))
    count["dwpose_json_files"] = sum(1 for _ in (root / "TikTok_v3" / "dwpose_v1").glob("*/dwpose_json/*.json"))
    return dict(count)


def build_hand_mapping_report(dataset_root: Path):
    release = dataset_root / "HIA_processed_v2_full_20261027" / "release"
    all_counts, splits, examples = Counter(), {}, {}
    for split in SPLITS:
        manifest = release / "manifests" / f"{split}.jsonl"
        counts = Counter()
        for row in rows(manifest):
            key = hand_mapping_key(row)
            counts[key] += 1
            examples.setdefault(key, [])
            if len(examples[key]) < 3:
                examples[key].append(row["frame_id"])
        all_counts.update(counts)
        splits[split] = {"frames": sum(counts.values()), "manifest": describe(manifest),
                         "distribution": hand_mapping_distribution(counts)}
    distribution = hand_mapping_distribution(all_counts)
    for item in distribution:
        key = json.dumps({name: item[name] for name in ("hand_block_slices", "hand_body_wrist_indices")},
                         sort_keys=True)
        item["example_frame_ids"] = examples[key]
    return {"schema": "hia_hand_mapping_inventory_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "frames": sum(all_counts.values()), "distribution": distribution, "splits": splits,
            "finding": "HIA hand_a/hand_b body-wrist identities are fixed by hand_body_wrist_indices. Raw 21-point blocks can reverse; validate masks against each frame's declared hand_block_slices instead of rejecting reversed raw blocks."}


def build_report(dataset_root: Path, image_samples: int):
    full = dataset_root / "HIA_processed_v2_full_20261027"
    small = dataset_root / "HIA_processed_v2_20261026"
    tiktok = dataset_root / "TikTokDataset"
    report = {"schema": "hia_tiktok_inventory_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
              "source_mutation": False, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "validation_scope": "All released path existence/nonzero sizes and all 134x2 DWPose JSON shapes checked. RGB decode sampled only. No full media hashes or geometric correctness audit performed."}
    log = subprocess.run(["git", "-C", "/home/shangguanrz/project/pic-edit", "log", "-3", "--oneline"],
                         capture_output=True, text=True, check=False)
    processes = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, check=False)
    report["remote_repository_recent_log"] = log.stdout.splitlines()
    report["active_processing_commands"] = [line for line in processes.stdout.splitlines()
        if any(name in line for name in ("hia_geometry.py", "hia_v2_pipeline.py", "build_tiktok_3d"))
        and not line.lstrip().startswith(str(os.getpid()) + " ")][:10]
    report["hia_full"] = {
        "root": str(full), "main": summarize_release(full / "release", "hia", image_samples),
        "strict": summarize_release(full / "release" / "strict", "hia", image_samples),
        "record_totals": summarize_hia_records(full / "dense_pool" / "records"),
        "run_summary": read_json(sorted((full / "dense_pool").glob("run_summary_*.json"))[-1]),
        "release_summary": read_json(full / "release" / "summary.json"),
        "prior_verification": read_json(full / "provenance" / "release_verification.json"),
        "canonical_rgb_files": sum(1 for _ in (full / "dense_pool" / "images").glob("*/*.png")),
        "canonical_pose_files": sum(1 for _ in (full / "dense_pool" / "poses").glob("*/*.json")),
        "ready_marker_present": any(full.rglob("*READY*")),
        "pipeline_log_tail": (full / "pipeline_run.log").read_text(errors="replace").splitlines()[-12:],
        "split_policy": {"unit": "video/duplicate group", "same_person_may_cross_splits": True,
                         "cross_identity_independence_verified": False}}
    report["hia_small"] = {
        "root": str(small), "main": summarize_release(small / "release_v2", "hia", image_samples),
        "strict": summarize_release(small / "release_v2" / "strict", "hia", image_samples),
        "record_totals": summarize_hia_records(small / "dense_pool_v1" / "records"),
        "run_summary": read_json(sorted((small / "dense_pool_v1").glob("run_summary_*.json"))[-1])}
    manifests = tiktok / "TikTok_v3" / "manifests"
    report["tiktok"] = {
        "root": str(tiktok), "usable": summarize_release(manifests / "splits", "tiktok", image_samples),
        "strict": summarize_release(manifests / "strict_visual_v1", "tiktok", image_samples),
        "raw_inventory": raw_tiktok_inventory(tiktok),
        "strict_filter": read_json(manifests / "strict_visual_v1" / "strict_visual_summary.json"),
        "geometry_filter": read_json(manifests / "geometry_filter_summary.json"),
        "split_policy": read_json(manifests / "split_summary.json")["policy"],
        "stale_legacy_split_summary": read_json(tiktok / "splits" / "split_summary.json")}
    report["quality_review_evidence"] = quality_evidence(full, small)
    report["comparison_limits"] = [
        "HIA strict and TikTok strict are different gates: HIA requires usable face plus both usable hands; TikTok strict removes face/hand/global blur from its geometry-valid usable pool.",
        "HIA video/duplicate groups and TikTok raw-source-video groups are different units. Neither count should be presented as a verified distinct-person count.",
        "HIA pair policy permits up to four sources per target with distance/time gates; TikTok strict uses two sources per target. Pair counts are not independent frame counts.",
        "HIA full scanned 25000 source clips and evaluated 740457 sampled frames; the released 22276 RGB frames are filtered outputs, not all decoded frames.",
        "TikTok normal/depth are SMPL-X mesh renders; depth_vis is a visualization, not stored raw metric depth. DWPose JSONs here contain 2D coordinates.",
        "Hidden staging files are excluded from canonical counts; recursive raw file counts can double-count HIA hardlinked staging images.",
        "Legacy TikTok root splits cover 219 sequences and do not describe current raw 340-sequence disk inventory."]
    report["remaining_work"] = [
        "HIA full release has no full-pool SMPL-X/3D DWPose/depth/normal/camera paths. Showcase geometry is a small demonstration and does not fill release modalities.",
        "Record independent stratified human QC on the expanded HIA pool; approved flags in the inherited audit do not verify this.",
        "Publish geometry-aligned manifests and train/eval input checks against the current Native V5 interface after geometry generation."]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-samples", type=int, default=8)
    parser.add_argument("--hand-mapping-only", action="store_true",
                        help="Only count HIA declared raw hand blocks and body wrist identities")
    arguments = parser.parse_args()
    if arguments.output.exists():
        parser.error("output exists; use a new output name to preserve prior reports")
    report = (build_hand_mapping_report(arguments.dataset_root) if arguments.hand_mapping_only
              else build_report(arguments.dataset_root, arguments.image_samples))
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    summary = ({"frames": report["frames"], "distribution": report["distribution"]}
               if arguments.hand_mapping_only else
               {"hia_main": report["hia_full"]["main"]["totals"],
                "hia_strict": report["hia_full"]["strict"]["totals"],
                "tiktok_strict": report["tiktok"]["strict"]["totals"]})
    print(json.dumps({"output": str(arguments.output), **summary}, ensure_ascii=False))


if __name__ == "__main__":
    main()
