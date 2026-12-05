"""HIA/CHAMP 联合防泄漏审计：多视角 ArcFace + 原图 pHash64/RGBmean。

只读已有 PNG 与 ONNX，不下载、不安装、不改输入 frames。cosine >=.42
保守合组，>=.55 标 high；这不是身份真值或已校准的身份分类器。所有已有
frame.face_embedding 均参与比较。缺失 embedding 在 finalize 单进程复用
一套 CPU Scrfd/ArcFace 补算；有有效原生 face_landmarks5 时省去重复检测。
CHAMP 从均匀 5 帧开始逐轮加倍候选范围，最多保存 5 个成功 embedding；
必要时只读检查全 clip。近重复每 clip 均匀最多 3 帧，仅是抽样防线。
技术故障与全帧穷尽后仍无可用脸的身份覆盖限制分开报告；后者不能证明
未知身份没有泄漏，也不取消 source 视频原有的冻结 split 约束。
"""

from __future__ import annotations

from collections import defaultdict
import contextlib
import io
from numbers import Integral
from pathlib import Path

import cv2
import numpy as np


MODEL_ROOT = Path("/home/shangguanrz/project/pic-edit/models/antelopev2")
MODEL_FILES = ("scrfd_10g_bnkps.onnx", "glintr100.onnx")
CHAMP_ANCHORS = tuple(f"{index * 111:06d}" for index in range(10))
DEFAULT_CHAMP_ROOT = "/data/shangguanrz/pic-edit-datasets/CHAMP_pilot_20261024"
_BYTE_COUNTS = np.array([value.bit_count() for value in range(256)], dtype=np.uint8)


class _FaceNotEvaluable(ValueError):
    def __init__(self, evidence):
        super().__init__("face_not_exactly_one_above_threshold")
        self.evidence = evidence


def _ref(item, index=0):
    clip = str(item.get("clip_id", ""))
    return {"clip_id": clip, "frame_id": str(item.get("frame_id", f"{clip}:{index}"))}


def _unit_vector(value):
    vector = np.asarray(value, dtype=np.float64)
    if vector.ndim != 1 or len(vector) < 2 or not np.isfinite(vector).all():
        raise ValueError("embedding must be a finite nonempty vector")
    scale = float(np.max(np.abs(vector)))
    if scale <= 0:
        raise ValueError("embedding has zero norm")
    scaled = vector / scale
    return scaled / np.linalg.norm(scaled)


def link_vectors(items, link_threshold=.42, high_threshold=.55, block_size=256):
    """对所有输入帧做分块 cosine，返回每对 clip 的最高分证据与保守 links。

    items 为含 clip_id/frame_id/face_embedding 的字典列表。不选代表帧，
    不创建整库 N×N 矩阵；非法 embedding 计入 errors，绝不变成零向量。
    """
    if not isinstance(block_size, Integral) or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    if not 0 <= link_threshold <= high_threshold <= 1:
        raise ValueError("invalid cosine thresholds")
    vectors, records, errors = [], [], []
    dimension = None
    for index, item in enumerate(items):
        reference = _ref(item, index)
        try:
            if not reference["clip_id"]:
                raise ValueError("clip_id is missing")
            vector = _unit_vector(item.get("face_embedding"))
            if dimension is not None and len(vector) != dimension:
                raise ValueError("embedding dimension mismatch")
            dimension = len(vector)
        except (ValueError, TypeError, OverflowError) as exc:
            errors.append({**reference, "reason": "invalid_face_embedding", "detail": str(exc)})
            continue
        records.append(reference)
        vectors.append(vector)
    strongest = {}
    if vectors:
        matrix = np.stack(vectors)
        count = len(records)
        for start in range(0, count, block_size):
            for other in range(start, count, block_size):
                similarity = matrix[start:start + block_size] @ matrix[other:other + block_size].T
                # 浮点边界容差只处理点积舍入，不把接近但低于 .42 的值升级。
                rows, columns = np.nonzero(similarity + 1e-12 >= link_threshold)
                for row, column in zip(rows.tolist(), columns.tolist()):
                    left_index, right_index = start + row, other + column
                    if right_index <= left_index:
                        continue
                    left, right = records[left_index], records[right_index]
                    if left["clip_id"] == right["clip_id"]:
                        continue
                    score = float(np.clip(similarity[row, column], -1.0, 1.0))
                    if left["clip_id"] > right["clip_id"]:
                        left, right = right, left
                    pair = (left["clip_id"], right["clip_id"])
                    if pair not in strongest or score > strongest[pair]["cosine"]:
                        strongest[pair] = {
                            "clip_a": pair[0], "clip_b": pair[1], "cosine": score,
                            "frame_a": left["frame_id"], "frame_b": right["frame_id"],
                            "strength": "high" if score + 1e-12 >= high_threshold else "conservative",
                            "method": "arcface_all_frame_cosine",
                        }
    return {"links": [list(pair) for pair in sorted(strongest)],
            "neighbors": [strongest[pair] for pair in sorted(strongest)],
            "valid_embeddings": len(records), "embedding_dimension": dimension,
            "errors": errors, "link_threshold": float(link_threshold),
            "high_threshold": float(high_threshold), "block_size": int(block_size)}


def image_fingerprint(image):
    """原生 uint8 BGR 图像 -> 32×32 DCT 的 64bit pHash 与原图 RGB 均值。"""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or not image.size or image.dtype != np.uint8:
        raise ValueError("image must be nonempty native uint8 BGR")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    low_resolution = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    coefficients = cv2.dct(low_resolution)[:8, :8].ravel()
    threshold = float(np.median(coefficients[1:]))
    bits = coefficients > threshold
    bits[0] = False  # DC 对亮度极敏感，仅用于确定 64bit 容器中的固定零位。
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    bgr_mean = cv2.mean(image)[:3]
    return {"phash64": f"{value:016x}", "rgb_mean": [float(value) for value in reversed(bgr_mean)],
            "original_hw": [int(image.shape[0]), int(image.shape[1])]}


def _sample_evenly(values, limit):
    if len(values) <= limit:
        return list(values)
    return [values[int(index)] for index in np.rint(np.linspace(0, len(values) - 1, limit)).astype(int)]


def _read_png(path):
    if not path:
        raise ValueError("png_path_missing")
    path = Path(path)
    if path.suffix.lower() != ".png":
        raise ValueError("not_original_png")
    if not path.is_file():
        raise ValueError("png_not_found")
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("png_decode_failed")
    return image


def near_duplicate_links(frames, max_per_clip=3, hamming_threshold=4, rgb_mean_threshold=15.0, block_size=256, full_export_audit=False):
    """默认每clip抽3张；显式full_export_audit检查全部传入帧并返回全部候选对。"""
    if not isinstance(full_export_audit, bool) or not isinstance(max_per_clip, Integral) or max_per_clip < 1 or (not full_export_audit and max_per_clip > 3) or not isinstance(block_size, Integral) or block_size < 1:
        raise ValueError("sampling must be 1..3 and block_size positive")
    grouped = defaultdict(list)
    for index, frame in enumerate(frames):
        grouped[str(frame.get("clip_id", ""))].append((index, frame))
    if full_export_audit and any(len(values) > max_per_clip for values in grouped.values()):
        raise ValueError("full export audit cannot subsample a supplied clip")
    records, fingerprints, errors, selected = [], [], [], 0
    for clip in sorted(grouped):
        ordered = sorted(grouped[clip], key=lambda item: (item[1].get("frame_idx", 0), str(item[1].get("frame_id", "")), str(item[1].get("rgb_path", ""))))
        for index, frame in _sample_evenly(ordered, max_per_clip):
            selected += 1
            reference = _ref(frame, index)
            try:
                if not clip:
                    raise ValueError("clip_id_missing")
                fingerprint = image_fingerprint(_read_png(frame.get("rgb_path")))
            except (ValueError, TypeError, OSError, cv2.error) as exc:
                errors.append({**reference, "reason": str(exc)})
                continue
            records.append(reference)
            fingerprints.append(fingerprint)
    strongest, all_candidates = {}, []
    if fingerprints:
        hashes = np.array([int(item["phash64"], 16) for item in fingerprints], dtype=np.uint64)
        means = np.array([item["rgb_mean"] for item in fingerprints], dtype=np.float64)
        for start in range(0, len(records), block_size):
            for other in range(start, len(records), block_size):
                xor = np.bitwise_xor(hashes[start:start + block_size, None], hashes[None, other:other + block_size])
                distances = _BYTE_COUNTS[xor.view(np.uint8).reshape(xor.shape + (8,))].sum(axis=-1)
                differences = means[start:start + block_size, None, :] - means[None, other:other + block_size, :]
                color_distances = np.linalg.norm(differences, axis=-1)
                rows, columns = np.nonzero((distances <= hamming_threshold) & (color_distances <= rgb_mean_threshold))
                for row, column in zip(rows.tolist(), columns.tolist()):
                    left_index, right_index = start + row, other + column
                    if right_index <= left_index:
                        continue
                    left, right = records[left_index], records[right_index]
                    if left["clip_id"] == right["clip_id"]:
                        continue
                    if left["clip_id"] > right["clip_id"]:
                        left, right = right, left
                    pair = (left["clip_id"], right["clip_id"])
                    score = (int(distances[row, column]), float(color_distances[row, column]))
                    candidate = {"clip_a": pair[0], "clip_b": pair[1], "frame_a": left["frame_id"], "frame_b": right["frame_id"],
                                 "hamming": score[0], "rgb_mean_distance": score[1], "strength": "conservative", "method": "phash64_rgb_mean"}
                    if full_export_audit:
                        all_candidates.append(candidate)
                    previous = strongest.get(pair)
                    if previous is None or score < (previous["hamming"], previous["rgb_mean_distance"]):
                        strongest[pair] = {"clip_a": pair[0], "clip_b": pair[1],
                                           "frame_a": left["frame_id"], "frame_b": right["frame_id"],
                                           "hamming": score[0], "rgb_mean_distance": score[1],
                                           "strength": "conservative", "method": "phash64_rgb_mean"}
    return {"links": [list(pair) for pair in sorted(strongest)],
            "neighbors": all_candidates if full_export_audit else [strongest[pair] for pair in sorted(strongest)],
            "sampled_frames": selected, "fingerprinted_frames": len(records), "errors": errors,
            "method": "phash64_rgb_mean", "max_per_clip": int(max_per_clip),
            "hamming_threshold": int(hamming_threshold), "rgb_mean_threshold": float(rgb_mean_threshold)}


def _load_anchor_models(threads):
    """明确检查本地模型；只用 CPU，不触发 insightface 自动下载入口。"""
    paths = [MODEL_ROOT / filename for filename in MODEL_FILES]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("required local ONNX models missing: " + ", ".join(missing))
    import onnxruntime as ort
    from insightface import model_zoo
    from insightface.utils.face_align import norm_crop
    options = ort.SessionOptions()
    options.intra_op_num_threads = int(threads)
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    providers = ["CPUExecutionProvider"]
    with contextlib.redirect_stdout(io.StringIO()):
        detector = model_zoo.get_model(str(paths[0]), providers=providers, sess_options=options)
        detector.prepare(ctx_id=-1, input_size=(640, 640), det_thresh=.65)
        arcface = model_zoo.get_model(str(paths[1]), providers=providers, sess_options=options)
        arcface.prepare(ctx_id=-1)
    return detector, arcface, norm_crop


def _extract_embedding(image, models, landmarks=None):
    detector, arcface, norm_crop = models
    if landmarks is None:
        boxes, keypoints = detector.detect(image, max_num=0)
        boxes = np.asarray(boxes)
        if boxes.ndim != 2 or boxes.shape[1] < 5 or not np.isfinite(boxes).all():
            raise ValueError("invalid_scrfd_output")
        good = boxes[:, 4] >= .7
        if int(np.sum(good)) != 1:
            raise _FaceNotEvaluable({"detected_faces": int(len(boxes)),
                                     "faces_above_threshold": int(np.sum(good)),
                                     "max_detector_score": float(np.max(boxes[:, 4])) if len(boxes) else None,
                                     "face_score_threshold": .7})
        if keypoints is None:
            raise ValueError("invalid_scrfd_landmarks")
        landmarks = np.asarray(keypoints)[good][0]
        score = float(boxes[good][0, 4])
        method = "scrfd_exact_one_arcface"
    else:
        score = None  # 原生 5 点由 runner >=.7 独立人脸门禁提供，此处不伪造分数。
        method = "cached_native_landmarks5_arcface"
    landmarks = np.asarray(landmarks, dtype=np.float64)
    if landmarks.shape != (5, 2) or not np.isfinite(landmarks).all():
        raise ValueError("invalid_face_landmarks5")
    height, width = image.shape[:2]
    if np.any(landmarks < 0) or np.any(landmarks[:, 0] >= width) or np.any(landmarks[:, 1] >= height):
        raise ValueError("face_landmarks5_outside_image")
    vector = _unit_vector(np.asarray(arcface.get_feat(norm_crop(image, landmark=landmarks))).ravel())
    return vector.tolist(), {"method": method, "detector_score": score}


def _frame_embeddings(frames, models):
    enriched, samples = [], []
    existing, computed, failures = 0, 0, 0
    for index, frame in enumerate(frames):
        sample = _ref(frame, index)
        try:
            if frame.get("face_embedding") is not None:
                vector = _unit_vector(frame["face_embedding"]).tolist()
                sample.update(method="existing_face_embedding", status="ok")
                existing += 1
            else:
                image = _read_png(frame.get("rgb_path"))
                if models is None:
                    raise ValueError("embedding_models_unavailable")
                vector, info = _extract_embedding(image, models, frame.get("face_landmarks5"))
                sample.update(info, status="ok")
                computed += 1
            enriched.append({**frame, "face_embedding": vector})
        except Exception as exc:
            # ORT 的 Fail/InvalidArgument 等错误类型不保证继承 RuntimeError。
            # 逐帧记录异常并阻止 audit_complete，避免坏帧中断全批证据汇总。
            failures += 1
            sample.update(status="failed", reason=str(exc))
        samples.append(sample)
    return enriched, {"total_frames": len(frames), "existing_embeddings": existing,
                      "computed_embeddings": computed, "failed_embeddings": failures, "samples": samples}


def _anchor_embeddings(champ_root, models, model_status, model_error):
    root = Path(champ_root)
    evidence = {"status": model_status, "expected_clips": len(CHAMP_ANCHORS),
                "clips_with_embeddings": 0, "max_successful_embeddings_per_clip": 5,
                "initial_uniform_samples": 5,
                "search_policy": "uniform_5_then_double_until_5_successes_or_all_pngs_examined",
                "face_score_threshold": .7, "require_exactly_one_face": True,
                "providers": ["CPUExecutionProvider"],
                "models": [str(MODEL_ROOT / name) for name in MODEL_FILES], "clips": []}
    if model_error:
        evidence["model_error"] = model_error
    embeddings, pngs = [], []
    for clip in CHAMP_ANCHORS:
        paths = sorted(path for path in (root / "frames" / clip / "rgb").glob("*.png") if path.is_file())
        record = {"clip_id": clip, "available_pngs": len(paths), "sampled_frames": 0,
                  "successful_embeddings": 0, "face_not_evaluable_frames": 0,
                  "technical_failure_frames": 0, "search_rounds": [], "samples": []}
        seen = set()
        budget = min(len(paths), 5)
        while budget:
            round_record = {"uniform_target_frames": budget, "new_frames_examined": 0,
                            "successful_embeddings_before": record["successful_embeddings"]}
            for path in _sample_evenly(paths, budget):
                if path in seen:
                    continue
                seen.add(path)
                round_record["new_frames_examined"] += 1
                frame = {"clip_id": clip, "frame_id": f"champ:{clip}:{path.stem}", "rgb_path": str(path)}
                pngs.append(frame)
                sample = {"frame_id": frame["frame_id"], "rgb_path": str(path)}
                try:
                    if models is None:
                        raise ValueError("embedding_models_unavailable")
                    embedding, info = _extract_embedding(_read_png(path), models)
                    embeddings.append({**frame, "face_embedding": embedding})
                    record["successful_embeddings"] += 1
                    sample.update(info, status="ok")
                except Exception as exc:
                    coverage = isinstance(exc, _FaceNotEvaluable) or str(exc) == "face_landmarks5_outside_image"
                    kind = "identity_coverage" if coverage else "technical_error"
                    sample.update(status="not_evaluable" if coverage else "failed", reason=str(exc), failure_kind=kind)
                    if isinstance(exc, _FaceNotEvaluable):
                        sample.update(exc.evidence)
                    record["face_not_evaluable_frames" if coverage else "technical_failure_frames"] += 1
                record["samples"].append(sample)
                if record["successful_embeddings"] == 5:
                    break
            round_record["successful_embeddings_after"] = record["successful_embeddings"]
            record["search_rounds"].append(round_record)
            if record["successful_embeddings"] == 5 or budget == len(paths) or models is None:
                break
            budget = min(len(paths), budget * 2)
        record["sampled_frames"] = len(seen)
        record["all_frames_examined"] = bool(paths and len(seen) == len(paths))
        if record["successful_embeddings"]:
            evidence["clips_with_embeddings"] += 1
        if models is None:
            record.update(status="model_unavailable", reason=model_status)
        elif not paths:
            record.update(status="missing_anchor_media", reason="no_anchor_pngs")
        elif record["technical_failure_frames"]:
            record.update(status="technical_failure", reason="anchor_frame_processing_failed")
        elif record["successful_embeddings"]:
            record["status"] = "ok"
        else:
            record.update(status="identity_not_evaluable", reason="no_usable_single_face_after_full_scan")
        evidence["clips"].append(record)
    technical = [clip for clip in evidence["clips"] if clip["status"] not in ("ok", "identity_not_evaluable")]
    evidence["coverage_limitations"] = [
        {"clip_id": clip["clip_id"], "reason": clip["reason"], "examined_frames": clip["sampled_frames"],
         "available_pngs": clip["available_pngs"], "identity_evaluable": False,
         "unknown_identity_is_not_no_leakage": True}
        for clip in evidence["clips"] if clip["status"] == "identity_not_evaluable"
    ]
    evidence["processing_complete"] = bool(models is not None and not technical)
    evidence["identity_coverage_complete"] = evidence["clips_with_embeddings"] == len(CHAMP_ANCHORS)
    if models is not None:
        found = evidence["clips_with_embeddings"]
        if technical:
            evidence["status"] = "partial_anchor_failure" if found else "anchor_processing_failed"
        else:
            evidence["status"] = "complete" if found == len(CHAMP_ANCHORS) else "no_identity_coverage" if found == 0 else "partial_identity_coverage"
    return embeddings, pngs, evidence


def build_identity_audit(frames, champ_root=DEFAULT_CHAMP_ROOT, threads=2):
    """联合候选帧与外部 CHAMP 锚点，返回可直接给 finalizer 的 links。

    audit_complete=False 阻止声称身份防泄漏覆盖完整；operational_complete
    单独表示读取/模型/推理流程有无技术故障。无可用脸只列 coverage_limitations，
    仍应保持 source 视频冻结 split，不能把未知身份解释成没有泄漏。
    """
    if not isinstance(threads, Integral) or isinstance(threads, bool) or threads < 1:
        raise ValueError("threads must be a positive integer")
    frames = list(frames)
    models, model_status, model_error = None, "complete", None
    try:
        models = _load_anchor_models(threads)
    except FileNotFoundError as exc:
        model_status, model_error = "models_missing", str(exc)
    except ImportError as exc:
        model_status, model_error = "model_dependencies_unavailable", str(exc)
    except Exception as exc:
        model_status, model_error = "model_initialization_failed", f"{type(exc).__name__}: {exc}"
    enriched, frame_evidence = _frame_embeddings(frames, models)
    anchor_vectors, anchor_pngs, anchor_evidence = _anchor_embeddings(champ_root, models, model_status, model_error)
    vectors = link_vectors(enriched + anchor_vectors)
    duplicates = near_duplicate_links(frames + anchor_pngs)
    links = sorted({tuple(pair) for pair in vectors["links"] + duplicates["links"]})
    errors = []
    if not anchor_evidence["processing_complete"]:
        errors.append({"stage": "anchors", "reason": anchor_evidence["status"]})
    errors.extend({"stage": "frame_embedding", **sample} for sample in frame_evidence["samples"] if sample["status"] != "ok")
    errors.extend({"stage": "cosine", **error} for error in vectors["errors"])
    errors.extend({"stage": "near_duplicate", **error} for error in duplicates["errors"])
    coverage_limitations = anchor_evidence["coverage_limitations"]
    identity_coverage_complete = bool(anchor_evidence["identity_coverage_complete"] and not frame_evidence["failed_embeddings"] and not vectors["errors"])
    audit_complete = not errors and not coverage_limitations
    return {
        "links": [list(pair) for pair in links],
        "neighbors": vectors["neighbors"] + duplicates["neighbors"],
        "audit_complete": audit_complete,
        "operational_complete": not errors,
        "identity_coverage_complete": identity_coverage_complete,
        "status": "complete" if audit_complete else "incomplete" if errors else "identity_coverage_limited",
        "errors": errors, "coverage_limitations": coverage_limitations,
        "source_split_freeze_still_applicable": True,
        "anchor_evidence": anchor_evidence, "frame_embedding_evidence": frame_evidence,
        "embedding_evidence": {key: value for key, value in vectors.items() if key not in ("links", "neighbors")},
        "near_duplicate_evidence": {key: value for key, value in duplicates.items() if key not in ("links", "neighbors")},
        "methods": {
            "identity": "All available frame embeddings, L2 cosine, blocked dot products; any >=0.42 conservatively grouped, >=0.55 high.",
            "anchors": "10 external frozen CHAMP clips; start with 5 uniform native PNGs, double candidate coverage until 5 valid embeddings or all PNGs examined; CPU Scrfd exact1 score>=0.7 + ArcFace.",
            "near_duplicate": "Up to 3 uniformly sampled native PNGs per clip including CHAMP; 32x32 DCT pHash64 hamming<=4 and original RGBmean Euclidean distance<=15.",
            "limits": "Conservative leakage grouping, not identity ground truth; sampled pHash cannot exclude unsampled duplicates. No usable face after exhaustive scan is an identity coverage limitation, not model failure or proof of no leakage; source-video frozen splits still apply.",
        },
    }
