"""V3 密集抽帧：全候选评估 -> 运动选帧 -> 第二遍解码只落选中帧。

复用 v2 的 memfd 解码、DWPose/SCRFD/MediaPipe 模型与原子写；新增膝盖以上
身体门、脸 presence-only、单手 trainable 手门、运动幅度选帧与 record 断点续跑。
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import queue
import random
import sys
import threading
import time
import uuid

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "scripts"))

from hia_source import inventory, stratified_sample, open_video, sample_indices, decode_indices
from v3_body import body_state, video_body_gate
from v3_frame_quality import assess_face_presence, assess_frame_v3
from v3_hands import HandDetector, raw_hand_mapping
from v3_models import ModelRunner, DWROOT, FACE_ROOT
from v3_motion import motion_scores, select_frames, selection_summary
from v3_quality import DEFAULT_CONFIG


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for data in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def json_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    staging = path.parent / ".metadata_staging"
    staging.mkdir(exist_ok=True)
    temp = staging / (uuid.uuid4().hex + "_" + path.name)
    with temp.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        handle.flush()
        os.fsync(handle.fileno())
    os.link(temp, path)


def save_png(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError("PNG encoder failed")
    payload = encoded.tobytes()
    digest = hashlib.sha256(payload).hexdigest()
    if path.exists():
        if sha_file(path) != digest:
            raise RuntimeError("existing output differs: " + str(path))
    else:
        staging = path.parent / ".image_staging"
        staging.mkdir(exist_ok=True)
        temp = staging / (uuid.uuid4().hex + ".png")
        with temp.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temp, path)
    return digest


def raw_hand_alignment(points, responses, mp_points, forearm):
    points, responses, mp_points = np.asarray(points), np.asarray(responses), np.asarray(mp_points)
    reliable = responses >= .3
    if mp_points.shape != (21, 2) or points.shape != (21, 2) or int(reliable.sum()) < 12 or not reliable[0]:
        return False, {"reason": "insufficient_raw_hand_support"}
    diagonal = max(20., float(np.linalg.norm(mp_points.max(0) - mp_points.min(0))))
    distances = np.linalg.norm(points - mp_points, axis=1)
    mean, p90 = float(np.mean(distances[reliable]) / diagonal), float(np.percentile(distances[reliable], 90) / diagonal)
    root = float(distances[0])
    metrics = {"raw_points": int(reliable.sum()), "root_distance_px": root,
               "mean_diagonal_ratio": mean, "p90_diagonal_ratio": p90}
    return bool(root <= max(12., forearm * .35) and mean <= .25 and p90 <= .4), metrics


def filtered_quality_config(raw):
    """assess_frame/_configuration 只接受 v2 已有键；v3 body 扩展键单独传给 body_state。"""
    result = json.loads(json.dumps(DEFAULT_CONFIG))
    for section in ("body", "face", "hand"):
        values = (raw or {}).get(section, {})
        for key, value in values.items():
            if key in result[section]:
                result[section][key] = value
    return result


class CPUStage:
    def __init__(self, settings):
        self.settings = settings
        self.local = threading.local()
        self.instances = []
        self.instance_lock = threading.Lock()

    def close(self):
        for detector in self.instances:
            detector.close()

    def __call__(self, image, detection, base):
        started = time.perf_counter()
        body = body_state(detection, image.shape[:2], self.settings["body_config"])
        face = assess_face_presence(image, detection, self.settings["quality_config"])
        hands = {}
        if body["full_above_knee"] and face["usable"]:
            if not hasattr(self.local, "hands"):
                self.local.hands = HandDetector(self.settings["hand_model"])
                with self.instance_lock:
                    self.instances.append(self.local.hands)
            hands = self.local.hands.detect(image, detection)
        quality = assess_frame_v3(image, detection, hands, body, face, self.settings["quality_config"])
        quality["gate_id"] = self.settings["gate_id"]
        quality["gate_config_sha256"] = self.settings["gate_config_sha256"]
        frame = {**base, "candidate": detection["candidate"], "confidence": detection["confidence"],
                 "quality": quality,
                 "detection": {key: value for key, value in detection.items() if key not in ("candidate", "confidence")},
                 "independent_hands": hands,
                 "cpu_stage_sec": time.perf_counter() - started}
        if quality["main_pass"]:
            frame["pixel_sha256"] = hashlib.sha256(image.tobytes()).hexdigest()
            coefficients = cv2.dct(cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (32, 32),
                                              interpolation=cv2.INTER_AREA).astype(np.float32))[:8, :8].ravel()
            bits = coefficients > np.median(coefficients[1:])
            bits[0] = False
            frame["phash64"] = f"{int.from_bytes(np.packbits(bits).tobytes(), 'big'):016x}"
            frame["rgb_mean"] = list(reversed(cv2.mean(image)[:3]))
            frame["face_usable"] = bool(quality["face"].get("usable"))
            frame["loss_mask"] = quality["loss_mask"]
            xy, scores = np.asarray(frame["candidate"]), np.asarray(frame["confidence"])
            height, width = image.shape[:2]
            valid = (scores >= .3) & (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
            mapping = raw_hand_mapping(xy, scores)
            native, raw_usable, raw_agreement = {}, {}, {}
            for name, wrist in (("hand_a", 4), ("hand_b", 7)):
                hand = quality["hands"].get(name, {})
                usable = bool(hand.get("usable"))
                frame[name + "_usable"], frame[name + "_status"] = usable, hand.get("status", "unknown")
                points = hand.get("landmarks21") if usable else None
                native[name] = points
                start, end = mapping[name]
                elbow = 3 if wrist == 4 else 6
                forearm = max(16., float(np.linalg.norm(xy[wrist] - xy[elbow])))
                aligned, agreement = (raw_hand_alignment(xy[start:end], scores[start:end], points, forearm)
                                      if usable and points is not None else (False, {"reason": "hand_not_supervised"}))
                raw_agreement[name] = agreement
                raw_usable[name] = bool(aligned)
                if not usable or not aligned:
                    valid[start:end] = False
            frame.update(hand_block_slices=mapping, hand_body_wrist_indices={"hand_a": 4, "hand_b": 7},
                         hand_raw_pose_usable=raw_usable, hand_landmarks21=native,
                         hand_raw_alignment_evidence=raw_agreement,
                         hand_landmarks_source="mediapipe_native_crop",
                         valid_keypoint_mask=valid.tolist(),
                         effective_confidence=np.where(valid, scores, 0.).tolist(),
                         keypoint_visibility_policy="bounds_raw_region_usability_v3")
        return frame


def decode_producer(rows, settings, output, stop):
    for source in rows:
        if stop.is_set():
            break
        record = Path(settings["out"]) / "records" / (source["clip_id"] + ".json")
        if record.exists():
            cached = json.loads(record.read_text())
            if cached.get("fingerprint") != settings["fingerprint"]:
                output.put(("error", source, "existing clip configuration differs"))
                return
            output.put(("cached", source, len(cached.get("frames", []))))
            continue
        try:
            output.put(("start", source, None))
            with open_video(source) as (cap, meta):
                output.put(("meta", source, meta))
                indices = sample_indices(meta["n_frames"], meta["fps"],
                                         settings["sample_fps"], settings["max_frames"] or 1000000)
                stamp_sources = {}
                previous_hist, shot = None, 0
                for index, timestamp, image in decode_indices(cap, indices, timestamp_sources=stamp_sources):
                    if stop.is_set():
                        return
                    hsv = cv2.cvtColor(cv2.resize(image, (96, 160)), cv2.COLOR_BGR2HSV)
                    hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
                    cv2.normalize(hist, hist)
                    difference = 0. if previous_hist is None else float(cv2.compareHist(previous_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
                    if difference > .65:
                        shot += 1
                    previous_hist = hist
                    base = {**source, **meta, "frame_id": f"{source['clip_id']}_{index:06d}",
                            "frame_idx": index, "timestamp_sec": timestamp,
                            "timestamp_source": stamp_sources[index],
                            "original_hw": list(image.shape[:2]),
                            "shot_id": f"{source['clip_id']}:s{shot:03d}",
                            "scene_cut_score": difference}
                    output.put(("frame", base, image))
            output.put(("end", source, {"meta": meta}))
        except Exception as error:
            output.put(("error", source, type(error).__name__ + ": " + str(error)))
    output.put(("done", None, None))


def _compact_evaluation(frame):
    quality = frame["quality"]
    motion = frame.get("motion") or {}
    body = quality.get("body") or {}
    hands = quality.get("hands") or {}
    return {
        "frame_idx": frame["frame_idx"],
        "timestamp_sec": frame["timestamp_sec"],
        "shot_id": frame["shot_id"],
        "scene_cut_score": frame.get("scene_cut_score"),
        "main_pass": bool(quality.get("main_pass")),
        "strict_subset": bool(quality.get("strict_subset")),
        "audit_stratum": quality.get("audit_stratum"),
        "face_usable": bool((quality.get("face") or {}).get("usable")),
        "body_full": bool(body.get("full_above_knee")),
        "body_span_ratio": body.get("body_span_ratio"),
        "knee_a_source": body.get("knee_a_source"),
        "knee_b_source": body.get("knee_b_source"),
        "hand_a_status": (hands.get("hand_a") or {}).get("status"),
        "hand_b_status": (hands.get("hand_b") or {}).get("status"),
        "hand_a_trainable": bool((hands.get("hand_a") or {}).get("trainable")),
        "hand_b_trainable": bool((hands.get("hand_b") or {}).get("trainable")),
        "motion_score": motion.get("motion_score"),
        "motion_percentile": motion.get("motion_percentile"),
        "reasons": quality.get("reasons") or [],
    }


POSE_FIELDS = ("candidate", "confidence", "valid_keypoint_mask", "effective_confidence",
               "hand_block_slices", "hand_raw_pose_usable", "hand_landmarks21",
               "hand_landmarks_source")


def _pose_record(frame):
    record = {key: frame[key] for key in POSE_FIELDS}
    record.update(coordinate_space="original_pixel",
                  raw_response_semantics="dwpose_simcc_not_probability",
                  keypoint_visibility_policy="bounds_raw_region_usability_v3")
    return record


def _write_selected(root, current, meta, selected, body_gate, frames, settings):
    """第二遍解码选中的索引，写 PNG/pose，回填 frame 路径与哈希。"""
    selected = sorted(selected, key=lambda frame: frame["frame_idx"])
    by_index = {frame["frame_idx"]: frame for frame in selected}
    indices = sorted(by_index)
    with open_video(current) as (cap, decoded_meta):
        if (decoded_meta["source_video_sha256"] != meta["source_video_sha256"]
                or decoded_meta["n_frames"] != meta["n_frames"]):
            raise RuntimeError("source video changed between passes")
        for index, timestamp, image in decode_indices(cap, indices):
            frame = by_index[index]
            if abs(timestamp - frame["timestamp_sec"]) > 1e-3:
                raise RuntimeError(f"timestamp changed between passes at frame {index}")
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            if digest != frame.get("pixel_sha256"):
                raise RuntimeError(f"pixel hash changed between passes at frame {index}")
            frame_id = frame["frame_id"]
            rgb = root / "persons" / current["clip_id"] / "frames" / (frame_id + ".png")
            pose = root / "persons" / current["clip_id"] / "poses" / (frame_id + ".json")
            frame["rgb_path"] = str(rgb)
            frame["rgb_sha256"] = save_png(rgb, image)
            pose_record = _pose_record(frame)
            if pose.exists():
                if json.loads(pose.read_text()) != pose_record:
                    raise RuntimeError("existing pose differs: " + str(pose))
            else:
                json_new(pose, pose_record)
            frame["pose_path"] = str(pose)
    return selected


def run(args):
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    raw_config = json.loads(Path(args.config).read_text())
    quality_config = filtered_quality_config(raw_config)
    body_config = raw_config.get("body", {})
    config_sha = hashlib.sha256(json.dumps(quality_config, sort_keys=True).encode()).hexdigest()
    settings = {"out": str(root), "sample_fps": args.sample_fps,
                "max_frames": args.max_frames, "max_frames_per_video": args.max_frames_per_video,
                "min_frames": args.min_frames, "min_gap": args.min_gap,
                "min_body_distance": args.min_body_distance, "delta_sec": args.delta_sec,
                "quality_config": quality_config, "body_config": body_config,
                "gate_id": args.gate_id, "gate_config_sha256": config_sha,
                "hand_model": args.hand_model, "hand_model_sha256": sha_file(args.hand_model),
                "code_sha256": {name: sha_file(Path(__file__).parent / name)
                                for name in ("v3_pipeline.py", "v3_models.py", "v3_hands.py",
                                             "v3_quality.py", "v3_frame_quality.py",
                                             "v3_body.py", "v3_motion.py")},
                "model_sha256": {str(path): sha_file(path) for path in
                                 (DWROOT / "models/yolox_l.onnx", DWROOT / "models/dw-ll_ucoco_384.onnx",
                                  FACE_ROOT / "scrfd_10g_bnkps.onnx")},
                "source_sha256": sha_file(ROOT / "source/hia_source.py"),
                "raw_config_sha256": hashlib.sha256(json.dumps(raw_config, sort_keys=True).encode()).hexdigest()}
    settings["fingerprint"] = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    if (root / "config.json").exists():
        if json.loads((root / "config.json").read_text()) != settings:
            raise RuntimeError("existing pool configuration differs; choose a new version")
    else:
        json_new(root / "config.json", settings)

    sources = inventory(args.raw)
    if args.clips_file:
        selected_ids = set(json.loads(Path(args.clips_file).read_text()))
        rows = [row for row in sources if row["clip_id"] in selected_ids]
        if len(rows) != len(selected_ids):
            raise ValueError("unknown source clip IDs")
    else:
        rows = stratified_sample(sources, args.per_shard, seed=args.seed)
    if args.limit_videos:
        random.Random(args.seed).shuffle(rows)
        rows = rows[:args.limit_videos]
    json_new(root / ("selection_" + time.strftime("%Y%m%d_%H%M%S") + ".json"),
             {"clip_ids": [row["clip_id"] for row in rows], "source_total": len(sources), "seed": args.seed})
    print(json.dumps({"videos": len(rows), "sampling_fps": args.sample_fps,
                      "max_frames": args.max_frames, "provider": "cuda",
                      "workers": args.workers, "gate_id": args.gate_id,
                      "gate_config_sha256": config_sha}), flush=True)

    model = ModelRunner(provider="cuda", threads=2)
    json_new(root / ("runtime_" + time.strftime("%Y%m%d_%H%M%S") + ".json"),
             {"providers": model.get_providers(), "versions": model.versions,
              "provider_options": model.provider_options,
              "model_sha256": {key: sha_file(path) for key, path in model.model_paths.items()}})
    data_queue, stop = queue.Queue(maxsize=args.queue_size), threading.Event()
    producer = threading.Thread(target=decode_producer, args=(rows, settings, data_queue, stop), daemon=True)
    producer.start()
    stage = CPUStage(settings)
    current, current_meta, pending, collected, counts = None, None, [], [], Counter()
    errors, started = [], time.monotonic()
    rejected_path = root / "rejected_videos.jsonl"
    with rejected_path.open("a", encoding="utf-8") as rejected_handle:
        try:
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                while True:
                    kind, payload, image = data_queue.get()
                    if kind == "done":
                        break
                    if kind == "error":
                        errors.append({"clip_id": payload["clip_id"], "error": image})
                        print(json.dumps(errors[-1]), flush=True)
                        continue
                    if kind == "cached":
                        counts["cached_videos"] += 1
                        counts["cached_frames"] += image
                        continue
                    if kind == "start":
                        current, current_meta, pending, collected = payload, None, [], []
                    elif kind == "meta":
                        current_meta = image
                    elif kind == "frame":
                        detection = model.infer(image)
                        detection["area_share"] = detection["primary_image_area_share"]
                        pending.append(executor.submit(stage, image, detection, payload))
                        counts["evaluated_frames"] += 1
                        if len(pending) >= args.queue_size:
                            collected.append(pending.pop(0).result())
                    elif kind == "end":
                        source, meta = payload, image["meta"]
                        collected.extend(future.result() for future in pending)
                        collected.sort(key=lambda frame: frame["frame_idx"])
                        motion_scores(collected, delta_sec=args.delta_sec,
                                      min_gap=min(.1, args.delta_sec * .5), max_gap=max(.7, args.delta_sec * 3))
                        selected = select_frames(collected, max_frames=args.max_frames_per_video,
                                                 min_frames=args.min_frames, min_gap=args.min_gap,
                                                 min_body_distance=args.min_body_distance)
                        body_gate = video_body_gate([frame["quality"]["body"] for frame in collected],
                                                    body_config)
                        if not body_gate["passed"]:
                            selected = []
                        if selected:
                            for frame in selected:
                                frame["person_id"] = source["clip_id"]
                            selected = _write_selected(root, source, meta, selected, body_gate, collected, settings)
                        summary = selection_summary(collected, selected)
                        record = {"clip_id": source["clip_id"], "person_id": source["clip_id"],
                                  "source": source, "meta": meta, "fingerprint": settings["fingerprint"],
                                  "gate_id": args.gate_id, "gate_config_sha256": config_sha,
                                  "body_gate": body_gate, "selection": summary,
                                  "frames": selected,
                                  "evaluations": [_compact_evaluation(frame) for frame in collected]}
                        json_new(root / "records" / (source["clip_id"] + ".json"), record)
                        counts.update(videos=1, selected_frames=len(selected),
                                      main_frames=sum(1 for frame in collected
                                                      if frame["quality"]["main_pass"]),
                                      rejected_videos=int(not selected))
                        if not selected:
                            reason = "too_few_frames" if body_gate["passed"] else "knee_framing_insufficient"
                            if body_gate["passed"] and summary["main_pass"] >= args.min_frames:
                                reason = "selection_failed"
                            rejected_handle.write(json.dumps({
                                "schema": "hia_rejected_v3", "clip_id": source["clip_id"],
                                "shard": source.get("shard"), "source_key": source.get("source_key"),
                                "evaluated": len(collected), "body_frames": body_gate["body_frames"],
                                "body_rate": body_gate["body_rate"], "main_frames": summary["main_pass"],
                                "selected": 0, "reject_reasons": [reason],
                                "gate_id": args.gate_id,
                                "gate_config_sha256": config_sha}, ensure_ascii=False) + "\n")
                            rejected_handle.flush()
                        print(json.dumps({"clip_id": source["clip_id"], **counts,
                                          "selected": len(selected),
                                          "elapsed_sec": round(time.monotonic() - started, 1)}), flush=True)
        finally:
            stop.set()
            stage.close()
    report = {**counts, "errors": errors, "elapsed_sec": round(time.monotonic() - started, 3),
              "providers": model.get_providers()}
    json_new(root / ("run_summary_" + time.strftime("%Y%m%d_%H%M%S") + ".json"), report)
    print(json.dumps(report), flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} source videos failed; see run report")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--hand-model", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--gate-id", default="hia_kneeup_v3_hand_strict_1")
    parser.add_argument("--sample-fps", type=float, default=15.)
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--max-frames-per-video", type=int, default=40)
    parser.add_argument("--min-frames", type=int, default=4)
    parser.add_argument("--min-gap", type=float, default=.12)
    parser.add_argument("--min-body-distance", type=float, default=.01)
    parser.add_argument("--delta-sec", type=float, default=.25)
    parser.add_argument("--per-shard", type=int, default=120)
    parser.add_argument("--clips-file")
    parser.add_argument("--limit-videos", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--queue-size", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261103)
    run(parser.parse_args())
