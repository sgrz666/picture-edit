"""Versioned HIA RGB/wholebody curation; never modifies source media."""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import contextlib
import hashlib
import io
import inspect
import json
import os
from pathlib import Path
import sys
import time
import uuid

import cv2
import numpy as np

from hia_source import inventory, stratified_sample, open_video, sample_indices, decode_indices
from hia_quality import analyze_frame, DEFAULT_THRESHOLDS

REPO = Path("/home/shangguanrz/project/pic-edit")
DWROOT = REPO / "add/tools/dwpose_mimicmotion_official"
MODELS = REPO / "models/antelopev2"
_STATE = {}


def write_json_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    staging = path.parent / ".metadata_staging"
    staging.mkdir(exist_ok=True)
    staged = staging / (path.name + "." + uuid.uuid4().hex)
    with staged.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.link(staged, path)


def digest_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def init_models(threads):
    import onnxruntime as ort
    sys.path.insert(0, str(DWROOT))
    from dwpose.onnxdet import inference_detector
    from dwpose.onnxpose import inference_pose
    from insightface import model_zoo
    cv2.setNumThreads(1)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    providers = ["CPUExecutionProvider"]
    det = ort.InferenceSession(str(DWROOT / "models/yolox_l.onnx"), sess_options=opts, providers=providers)
    pose = ort.InferenceSession(str(DWROOT / "models/dw-ll_ucoco_384.onnx"), sess_options=opts, providers=providers)
    with contextlib.redirect_stdout(io.StringIO()):
        face = model_zoo.get_model(str(MODELS / "scrfd_10g_bnkps.onnx"), providers=providers, sess_options=opts)
        face.prepare(ctx_id=-1, input_size=(640, 640), det_thresh=0.65)
    _STATE.update(det=det, pose=pose, face=face,
                  inference_detector=inference_detector, inference_pose=inference_pose)


def estimate(image):
    boxes = _STATE["inference_detector"](_STATE["det"], image)
    n = len(boxes)
    if n != 1:
        return np.zeros((134, 2)), np.zeros(134), n
    kp, scores = _STATE["inference_pose"](_STATE["pose"], boxes, image)
    info = np.concatenate((kp, scores[..., None]), axis=-1)
    neck = np.mean(info[:, [5, 6]], axis=1)
    neck[:, 2] = np.logical_and(info[:, 5, 2] > .3, info[:, 6, 2] > .3).astype(float)
    info = np.insert(info, 17, neck, axis=1)
    src = [17, 6, 8, 10, 7, 9, 12, 14, 16, 13, 15, 2, 1, 4, 3]
    dst = [1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17]
    info[:, dst] = info[:, src]
    return info[0, :, :2], info[0, :, 2], n


def sharp_rank(quality):
    values = []
    for region in quality.get("regions", {}).values():
        metric = region.get("metrics", {})
        values.append(float(metric.get("laplacian_var", metric.get("lap_var", 0))))
    return min(values) if values else 0.


def process_clip(task):
    row, settings = task
    started = time.monotonic()
    root = Path(settings["out"])
    clip_id = row["clip_id"]
    record_path = root / "records" / f"{clip_id}.json"
    if record_path.exists():
        saved = json.loads(record_path.read_text())
        if saved["settings_fingerprint"] != settings["fingerprint"] or saved["source"] != row:
            raise RuntimeError("existing record has different configuration: " + str(record_path))
        return {"clip_id": clip_id, "cached": True, "frames": len(saved["frames"]), "elapsed_sec": 0}
    frames, evaluations, accepted = [], [], []
    previous_hist = None
    shot_id = 0
    with open_video(row) as (cap, meta):
        indices = sample_indices(meta["n_frames"], meta["fps"], settings["sample_fps"], settings["max_frames"])
        timestamp_sources = {}
        for index, timestamp, image in decode_indices(cap, indices, timestamp_sources=timestamp_sources):
            hsv = cv2.cvtColor(cv2.resize(image, (96, 160)), cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            cut_score = 0. if previous_hist is None else float(cv2.compareHist(previous_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
            if cut_score > .65:
                shot_id += 1
            previous_hist = hist
            # A cheap independent face gate precedes the more expensive wholebody model.
            face_boxes, face_kp = _STATE["face"].detect(image, max_num=0)
            good = face_boxes[:, 4] >= .7 if len(face_boxes) else np.zeros(0, dtype=bool)
            face_boxes = face_boxes[good]
            face_kp = face_kp[good] if face_kp is not None else None
            face_reason = None
            if len(face_boxes) != 1:
                face_reason = "independent_face_detector_not_exactly_one"
            elif face_boxes[0, 2] - face_boxes[0, 0] < settings["min_detected_face_width"]:
                face_reason = "independent_face_detector_too_small"
            if face_reason:
                kp, confidence = np.zeros((134, 2)), np.zeros(134)
                quality = {"strict_pass": False, "reject_reasons": [face_reason], "regions": {},
                           "threshold_status": "uncalibrated_initial", "wholebody_skipped_by_face_prefilter": True}
            else:
                kp, confidence, n = estimate(image)
                quality = analyze_frame(image, kp, confidence, n, thresholds=settings["thresholds"])
            quality["independent_face_detector"] = {"count": len(face_boxes), "boxes": face_boxes.tolist()}
            evaluation = {"frame_idx": index, "timestamp_sec": timestamp,
                          "timestamp_source": timestamp_sources.get(index), "shot_id": f"{clip_id}:s{shot_id:03d}",
                          "scene_cut_score": cut_score, "quality": quality,
                          "raw_response_min": float(confidence.min()), "raw_response_max": float(confidence.max())}
            evaluations.append(evaluation)
            if quality["strict_pass"]:
                accepted.append((image.copy(), kp, confidence, evaluation, face_kp[0]))
        # Greedy quality ranking followed by a temporal spacing floor. Pairing applies pose diversity later.
        accepted.sort(key=lambda item: (-sharp_rank(item[3]["quality"]), item[3]["frame_idx"]))
        selected = []
        for item in accepted:
            if all(abs(item[3]["timestamp_sec"] - old[3]["timestamp_sec"]) >= .25 for old in selected):
                selected.append(item)
            if len(selected) >= settings["max_keep"]:
                break
        for image, kp, confidence, evaluation, landmarks in sorted(selected, key=lambda item: item[3]["frame_idx"]):
            frame_id = f"{clip_id}_{evaluation['frame_idx']:06d}"
            rgb_path = root / "images" / clip_id / f"{frame_id}.png"
            rgb_path.parent.mkdir(parents=True, exist_ok=True)
            ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 2])
            if not ok:
                raise RuntimeError("PNG encoding failed")
            encoded_bytes = encoded.tobytes()
            if rgb_path.exists():
                if digest_file(rgb_path) != hashlib.sha256(encoded_bytes).hexdigest():
                    raise RuntimeError("partial output differs: " + str(rgb_path))
            else:
                with rgb_path.open("xb") as handle:
                    handle.write(encoded_bytes)
            pose_path = root / "poses" / clip_id / f"{frame_id}.json"
            pose_record = {"candidate": kp.tolist(), "confidence": confidence.tolist(),
                           "layout": "body18_foot6_face68_hand21_hand21", "coordinate_space": "original_pixel",
                           "confidence_semantics": "dwpose_simcc_raw_response_not_probability"}
            if pose_path.exists():
                if json.loads(pose_path.read_text()) != pose_record:
                    raise RuntimeError("partial pose output differs: " + str(pose_path))
            else:
                write_json_new(pose_path, pose_record)
            frames.append({**row, **evaluation, "source_video_sha256": meta["source_video_sha256"],
                           "fps": meta["fps"], "n_frames": meta["n_frames"], "original_hw": list(image.shape[:2]),
                           "frame_id": frame_id, "rgb_path": str(rgb_path), "rgb_sha256": digest_file(rgb_path),
                           "pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest(), "pose_path": str(pose_path),
                           "candidate": kp.tolist(), "confidence": confidence.tolist(), "face_landmarks5": landmarks.tolist()})
    result = {"clip_id": clip_id, "source": row, "metadata": meta, "settings_fingerprint": settings["fingerprint"],
              "elapsed_sec": round(time.monotonic() - started, 3), "evaluations": evaluations, "frames": frames}
    write_json_new(record_path, result)
    return {"clip_id": clip_id, "frames": len(frames), "candidates": len(evaluations),
            "strict_before_spacing": len(accepted), "elapsed_sec": result["elapsed_sec"]}


def load_frames(pool):
    frames = []
    for path in sorted((Path(pool) / "records").glob("*.json")):
        frames.extend(json.loads(path.read_text())["frames"])
    return frames


def identity_links(frames, similarity=.55):
    # Each clip may have multiple views. Use the sharpest face as its representative.
    groups = {}
    for frame in frames:
        if frame.get("face_embedding") and (frame["clip_id"] not in groups or sharp_rank(frame["quality"]) > sharp_rank(groups[frame["clip_id"]]["quality"])):
            groups[frame["clip_id"]] = frame
    ids = sorted(groups)
    vectors = np.array([groups[key]["face_embedding"] for key in ids], dtype=np.float32)
    links, suspects = [], []
    if not ids:
        return links, suspects
    for start in range(0, len(ids), 256):
        sim = vectors[start:start + 256] @ vectors.T
        for local, global_i in enumerate(range(start, min(start + 256, len(ids)))):
            for j in np.flatnonzero(sim[local] >= .42):
                if j <= global_i:
                    continue
                value = float(sim[local, j])
                rec = {"clip_a": ids[global_i], "clip_b": ids[j], "cosine": round(value, 6)}
                suspects.append(rec)
                if value >= similarity:
                    links.append([ids[global_i], ids[j]])
    return links, suspects


def main():
    parser = argparse.ArgumentParser(__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    inv = sub.add_parser("inventory")
    inv.add_argument("--raw", required=True)
    inv.add_argument("--out", required=True)
    run = sub.add_parser("run")
    run.add_argument("--raw", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--per-shard", type=int, default=4)
    run.add_argument("--workers", type=int, default=8)
    run.add_argument("--threads", type=int, default=2)
    run.add_argument("--sample-fps", type=float, default=2)
    run.add_argument("--max-frames", type=int, default=24)
    run.add_argument("--max-keep", type=int, default=12)
    run.add_argument("--min-detected-face-width", type=float, default=112)
    run.add_argument("--config")
    run.add_argument("--seed", type=int, default=20261026)
    run.add_argument("--clips-file", help="JSON list of clip IDs for a dense follow-up pass")
    final = sub.add_parser("finalize")
    final.add_argument("--pool", required=True)
    final.add_argument("--out", required=True)
    final.add_argument("--identity-threshold", type=float, default=.55)
    final.add_argument("--review", required=True, help="Versioned frame-by-frame visual review JSON")
    final.add_argument("--exclude-calibration-pool")
    final.add_argument("--additional-pool", action="append", default=[])
    final.add_argument("--split-protocol", choices=["identity", "video"], default="identity")
    verify = sub.add_parser("verify")
    verify.add_argument("--out", required=True)
    status = sub.add_parser("status")
    status.add_argument("--pool", required=True)
    ident = sub.add_parser("audit-identity")
    ident.add_argument("--pool", required=True)
    ident.add_argument("--out", required=True)
    ident.add_argument("--limit", type=int, default=24)
    expand = sub.add_parser("expand-selection")
    expand.add_argument("--raw", required=True)
    expand.add_argument("--out", required=True)
    expand.add_argument("--per-shard", type=int, default=200)
    expand.add_argument("--exclude-pool", action="append", default=[])
    args = parser.parse_args()
    if args.command == "expand-selection":
        sources = inventory(Path(args.raw))
        selected = stratified_sample(sources, per_shard=args.per_shard, seed=20261026)
        excluded = {path.stem for pool in args.exclude_pool for path in (Path(pool) / "records").glob("*.json")}
        ids = [row["clip_id"] for row in selected if row["clip_id"] not in excluded]
        write_json_new(args.out, ids)
        print(json.dumps({"source_videos": len(sources), "new_videos": len(ids), "excluded_processed": len(excluded)}), flush=True)
    elif args.command == "inventory":
        rows = inventory(Path(args.raw))
        write_json_new(args.out, {"created_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "videos": len(rows), "rows": rows})
        print(json.dumps({"videos": len(rows), "shards": len({r['shard'] for r in rows})}), flush=True)
    elif args.command == "run":
        root = Path(args.out)
        root.mkdir(parents=True, exist_ok=True)
        thresholds = json.loads(Path(args.config).read_text()) if args.config else {}
        settings = {"out": str(root), "sample_fps": args.sample_fps, "max_frames": args.max_frames,
                    "max_keep": args.max_keep, "min_detected_face_width": args.min_detected_face_width,
                    "thresholds": thresholds, "algorithm": "hia_v1_20261026",
                    "source_code_sha256": digest_file(Path(__file__).with_name("hia_source.py")),
                    "quality_code_sha256": digest_file(Path(__file__).with_name("hia_quality.py")),
                    "processing_code_sha256": hashlib.sha256((inspect.getsource(process_clip) + inspect.getsource(estimate)
                        + inspect.getsource(sharp_rank) + inspect.getsource(init_models)).encode()).hexdigest(),
                    "dwpose_wrapper_sha256": {str(path): digest_file(path) for path in (DWROOT / "dwpose/onnxdet.py", DWROOT / "dwpose/onnxpose.py")},
                    "seed": args.seed, "opencv_version": cv2.__version__,
                    "model_sha256": {str(path): digest_file(path) for path in (
                        DWROOT / "models/yolox_l.onnx", DWROOT / "models/dw-ll_ucoco_384.onnx",
                        MODELS / "scrfd_10g_bnkps.onnx", MODELS / "glintr100.onnx")}}
        settings["fingerprint"] = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
        config_path = root / "config.json"
        if config_path.exists():
            if json.loads(config_path.read_text()) != settings:
                raise RuntimeError("pool configuration differs; choose a new output pool")
        else:
            write_json_new(config_path, settings)
        all_sources = inventory(Path(args.raw))
        if args.clips_file:
            wanted = set(json.loads(Path(args.clips_file).read_text()))
            rows = [row for row in all_sources if row["clip_id"] in wanted]
            if len(rows) != len(wanted):
                raise ValueError("clips file contains unknown source IDs")
        else:
            rows = stratified_sample(all_sources, per_shard=args.per_shard, seed=args.seed)
        # Interleave shards so interrupted or progressive runs still cover all 25 source shards.
        from collections import defaultdict
        by_shard = defaultdict(list)
        for row in rows:
            by_shard[row["shard"]].append(row)
        rows = [group[index] for index in range(max(map(len, by_shard.values()), default=0))
                for _, group in sorted(by_shard.items()) if index < len(group)]
        log_path = root / "logs" / (time.strftime("run_%Y%m%d_%H%M%S") + ".jsonl")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        write_json_new(log_path.with_suffix(".selection.json"), {"seed": args.seed, "selected_videos": len(rows),
                       "source_inventory_videos": len(all_sources), "clip_ids": [row["clip_id"] for row in rows],
                       "clips_file": args.clips_file, "per_shard": args.per_shard})
        print(json.dumps({"selected_videos": len(rows), "workers": args.workers, "pool": str(root)}), flush=True)
        failures = 0
        with log_path.open("x", encoding="utf-8") as log, futures.ProcessPoolExecutor(max_workers=args.workers, initializer=init_models, initargs=(args.threads,)) as executor:
            jobs = {executor.submit(process_clip, (row, settings)): row for row in rows}
            for count, job in enumerate(futures.as_completed(jobs), 1):
                try:
                    result = job.result()
                except Exception as error:
                    result = {"clip_id": jobs[job]["clip_id"], "error": type(error).__name__ + ": " + str(error)}
                    failures += 1
                log.write(json.dumps(result, allow_nan=False) + "\n")
                log.flush()
                print(json.dumps({"done": count, "total": len(rows), **result}), flush=True)
        print(json.dumps({"finished": True, "errors": failures, "records": len(list((root / 'records').glob('*.json'))), "frames": len(load_frames(root))}), flush=True)
        if failures:
            sys.exit(1)
    elif args.command == "finalize":
        from hia_finalize import finalize_dataset, verify_dataset
        frames = load_frames(args.pool)
        for pool in args.additional_pool:
            frames.extend(load_frames(pool))
        unique = {}
        for frame in frames:
            if frame["frame_id"] in unique:
                prior = unique[frame["frame_id"]]
                keys = ("pixel_sha256", "rgb_sha256", "clip_id", "source_key", "member", "crc", "source_video_sha256",
                        "original_hw", "frame_idx", "timestamp_sec", "timestamp_source", "shot_id", "candidate", "confidence", "quality")
                if any(frame.get(key) != prior.get(key) for key in keys) or json.loads(Path(frame["pose_path"]).read_text()) != json.loads(Path(prior["pose_path"]).read_text()):
                    raise RuntimeError("two pools disagree on immutable frame metadata: " + frame["frame_id"])
            unique[frame["frame_id"]] = frame
        frames = list(unique.values())
        review = json.loads(Path(args.review).read_text(encoding="utf-8"))
        reviewed = {row["frame_id"]: row for row in review["reviews"]}
        if len(reviewed) != len(review["reviews"]):
            raise ValueError("duplicate frame IDs in visual review evidence")
        if any(row.get("verdict") not in {"pass", "reject", "uncertain"} for row in review["reviews"]):
            raise ValueError("invalid visual review verdict")
        if set(reviewed) - {frame["frame_id"] for frame in frames}:
            raise ValueError("review evidence refers to frames outside the supplied pools: " + str(sorted(set(reviewed) - {frame["frame_id"] for frame in frames})))
        excluded = {path.stem for path in (Path(args.exclude_calibration_pool) / "records").glob("*.json")} if args.exclude_calibration_pool else set()
        all_frames = frames
        frames = [frame for frame in frames if reviewed.get(frame["frame_id"], {}).get("verdict") == "pass" and frame["clip_id"] not in excluded]
        invalid_pose_frames = []
        masked_body_foot_frames = []
        valid_frames = []
        for frame in frames:
            xy, confidence = np.asarray(frame["candidate"]), np.asarray(frame["confidence"])
            h, w = frame["original_hw"]
            in_frame = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
            invalid = (confidence >= .3) & ~in_frame
            if invalid[24:].any():
                invalid_pose_frames.append(frame["frame_id"])
            else:
                mask = (confidence >= .3) & in_frame
                frame["keypoint_valid_mask"] = mask.tolist()
                frame["confidence_for_training"] = np.where(mask, confidence, 0.0).tolist()
                frame["keypoint_visibility_policy"] = "bounds_and_raw_response_v1"
                frame["keypoint_visibility_counts"] = {"body": int(mask[:18].sum()), "foot": int(mask[18:24].sum()),
                    "face": int(mask[24:92].sum()), "hand_a": int(mask[92:113].sum()), "hand_b": int(mask[113:134].sum())}
                if invalid[:24].any():
                    masked_body_foot_frames.append({"frame_id": frame["frame_id"], "masked_indices": np.flatnonzero(invalid).tolist()})
                valid_frames.append(frame)
        frames = valid_frames
        from hia_identity import build_identity_audit
        identity_audit = build_identity_audit(frames, threads=2)
        if not identity_audit.get("operational_complete", identity_audit["audit_complete"]):
            raise RuntimeError("identity audit incomplete: " + json.dumps(identity_audit.get("errors", [])))
        links = identity_audit["links"]
        if args.split_protocol == "video":
            links = [[row["clip_a"], row["clip_b"]] for row in identity_audit["neighbors"] if row["method"] == "phash64_rgb_mean"]
        root = Path(args.out)
        root.mkdir(parents=True, exist_ok=True)
        write_json_new(root / "quality_review.json", review)
        evidence_hash = digest_file(root / "quality_review.json")
        for frame in frames:
            frame["quality"]["visual_review"] = {"verdict": "pass", "reviewer": reviewed[frame["frame_id"]].get("reviewer", review.get("reviewer", "Codex native ROI inspection")),
                                                  "evidence_sha256": evidence_hash}
            raw_pose_path = frame["pose_path"]
            annotated_pose = json.loads(Path(raw_pose_path).read_text())
            for key in ("keypoint_valid_mask", "confidence_for_training", "keypoint_visibility_policy"):
                annotated_pose[key] = frame[key]
            annotated_path = root / "poses" / frame["clip_id"] / (frame["frame_id"] + ".json")
            write_json_new(annotated_path, annotated_pose)
            frame["raw_pose_path"] = raw_pose_path
            frame["raw_pose_sha256"] = digest_file(raw_pose_path)
            frame["pose_path"] = str(annotated_path)
        write_json_new(root / "selection_audit.json", {"automated_candidates": len(all_frames), "selected_review_pass": len(frames),
                       "not_pass_or_excluded": len(all_frames) - len(frames), "excluded_calibration_clips": sorted(excluded),
                       "invalid_trusted_pose_frames": invalid_pose_frames,
                       "masked_body_foot_frames": masked_body_foot_frames,
                       "keypoint_visibility_policy": "bounds_and_raw_response_v1",
                       "split_protocol": args.split_protocol,
                       "review_input_sha256": digest_file(args.review), "pool": args.pool, "additional_pools": args.additional_pool})
        write_json_new(root / "identity_audit.json", identity_audit)
        result = finalize_dataset(frames, root, identity_links=links, require_visual_review=True, ensure_split_pairs=True,
                                  split_protocol=args.split_protocol)
        report = verify_dataset(root, check_hashes=True)
        write_json_new(root / "verification.json", report)
        print(json.dumps({"summary": result, "verification": report}), flush=True)
        if not report.get("passed", False):
            sys.exit(1)
        write_json_new(root / "STRUCTURE_VERIFIED.json", {"passed": True, "verification_sha256": digest_file(root / "verification.json"),
                       "source_roundtrip_required_before_ready": True})
    elif args.command == "audit-identity":
        from hia_identity import build_identity_audit
        frames = load_frames(args.pool)[:args.limit]
        audit = build_identity_audit(frames, threads=1)
        write_json_new(args.out, audit)
        print(json.dumps({"frames": len(frames), "audit_complete": audit["audit_complete"],
                          "errors": audit["errors"], "links": len(audit["links"])}), flush=True)
    elif args.command == "status":
        from collections import Counter
        records = [json.loads(path.read_text()) for path in sorted((Path(args.pool) / "records").glob("*.json"))]
        evaluations = [row for record in records for row in record["evaluations"]]
        reasons = Counter(reason for row in evaluations for reason in row["quality"]["reject_reasons"])
        metrics = {}
        for name in ("face", "hand_a", "hand_b"):
            metrics[name] = {}
            for key in ("laplacian_var", "gradient_mean", "laplacian_retention_sigma1", "native_width_px", "native_height_px"):
                values = [row["quality"]["regions"][name].get("metrics", {}).get(key) for row in evaluations if name in row["quality"].get("regions", {})]
                values = [value for value in values if value is not None]
                metrics[name][key] = np.percentile(values, [5, 25, 50, 75, 95]).tolist() if values else []
        print(json.dumps({"videos_processed": len(records), "candidates": len(evaluations), "exported_frames": sum(len(record["frames"]) for record in records),
                          "strict_pass_before_spacing": sum(row["quality"]["strict_pass"] for row in evaluations), "reject_reasons": reasons,
                          "metric_percentiles_5_25_50_75_95": metrics}), flush=True)
    else:
        from hia_finalize import verify_dataset
        report = verify_dataset(Path(args.out), check_hashes=True)
        print(json.dumps(report, ensure_ascii=False), flush=True)
        if not report.get("passed", report.get("ok", False)):
            sys.exit(1)


if __name__ == "__main__":
    main()
