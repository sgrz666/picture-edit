"""V2 持久 YOLOX / DWPose / SCRFD；默认强制 CUDA，不静默回退 CPU。

模型库均 lazy import。primary_area_share 是主框占所有检测人框面积之和的比例；
primary_image_area_share 是主框面积 / (H * W)。坐标与原始 SimCC response 不裁剪，
仅新增 neck 沿用 V1 的双肩 >.3 合成规则。无人物时显式返回零 pose，不做整图推理。
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time
import traceback


REPO = Path("/home/shangguanrz/project/pic-edit")
DWROOT = REPO / "add/tools/dwpose_mimicmotion_official"
FACE_ROOT = REPO / "models/antelopev2"
FACE_THRESHOLD = .6


def map134(candidate, confidence):
    """COCO wholebody133 -> V1 body18+foot6+face68+hand21+hand21，返回 ndarray。"""
    import numpy as np

    points, scores = np.asarray(candidate, dtype=float), np.asarray(confidence, dtype=float)
    if points.shape == (1, 133, 2):
        points = points[0]
    if scores.shape == (1, 133):
        scores = scores[0]
    if points.shape != (133, 2) or scores.shape != (133,):
        raise ValueError(f"expected one wholebody133 pose, got {points.shape}/{scores.shape}")
    if not np.isfinite(points).all() or not np.isfinite(scores).all():
        raise ValueError("pose coordinates and raw responses must be finite")
    info = np.concatenate((points, scores[:, None]), axis=-1)
    neck = info[[5, 6]].mean(axis=0)
    neck[2] = float(scores[5] > .3 and scores[6] > .3)
    info = np.insert(info, 17, neck, axis=0)
    src = [17, 6, 8, 10, 7, 9, 12, 14, 16, 13, 15, 2, 1, 4, 3]
    dst = [1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17]
    info[dst] = info[src]
    return info[:, :2].copy(), info[:, 2].copy()


def select_primary(person_boxes, image_hw=None):
    """选择最大人框，保留检测原始次序和全部框，不在这里判多人是否可接受。"""
    import numpy as np

    boxes = np.asarray(person_boxes, dtype=float)
    if boxes.size == 0:
        return {"person_boxes": [], "n_persons": 0, "primary_box": None, "primary_index": None,
                "primary_area_share": 0., "primary_image_area_share": 0.,
                "second_to_primary_ratio": 0., "detector_found": False}
    if boxes.ndim != 2 or boxes.shape[1] != 4 or not np.isfinite(boxes).all():
        raise ValueError("person_boxes must be finite Nx4 boxes")
    wh = boxes[:, 2:] - boxes[:, :2]
    if (wh <= 0).any():
        raise ValueError("person_boxes must have positive width and height")
    areas = wh[:, 0] * wh[:, 1]
    order = sorted(range(len(boxes)), key=lambda i: (-areas[i], i))
    primary = order[0]
    image_share = None
    if image_hw is not None:
        if len(image_hw) != 2 or any(not math.isfinite(v) or v <= 0 for v in image_hw):
            raise ValueError("image_hw must contain positive height and width")
        image_share = float(areas[primary] / (image_hw[0] * image_hw[1]))
    return {"person_boxes": boxes.tolist(), "n_persons": len(boxes), "primary_box": boxes[primary].tolist(),
            "primary_index": int(primary), "primary_area_share": float(areas[primary] / areas.sum()),
            "primary_image_area_share": image_share,
            "second_to_primary_ratio": float(areas[order[1]] / areas[primary]) if len(order) > 1 else 0.,
            "detector_found": True}


def select_face(face_boxes, landmarks5, primary_box, threshold=FACE_THRESHOLD):
    """主框内人脸按面积、分数、原序号排序；保留全部检测数及主框内候选数。"""
    import numpy as np

    boxes = np.asarray(face_boxes, dtype=float)
    result = {"face": None, "face_candidate_count": 0, "face_total_detections": len(boxes),
              "face_unique": False, "face_candidates": []}
    if boxes.size == 0 or primary_box is None:
        return result
    if boxes.ndim != 2 or boxes.shape[1] != 5 or not np.isfinite(boxes).all():
        raise ValueError("SCRFD faces must be finite Nx5 boxes/scores")
    points = np.asarray(landmarks5, dtype=float)
    if points.shape != (len(boxes), 5, 2) or not np.isfinite(points).all():
        raise ValueError("SCRFD must return five finite landmarks per face")
    px0, py0, px1, py1 = primary_box
    eligible = []
    for i, box in enumerate(boxes):
        x0, y0, x1, y1, score = box
        if x1 <= x0 or y1 <= y0:
            raise ValueError("SCRFD box has nonpositive area")
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if score >= threshold and px0 <= cx < px1 and py0 <= cy < py1:
            eligible.append(i)
    eligible.sort(key=lambda i: (-(boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1]), -boxes[i, 4], i))
    result["face_candidates"] = [
        {"bbox_xyxy": boxes[i, :4].tolist(), "landmarks5": points[i].tolist(), "score": float(boxes[i, 4])}
        for i in eligible
    ]
    result["face_candidate_count"] = len(eligible)
    result["face_unique"] = len(eligible) == 1
    result["face"] = result["face_candidates"][0] if eligible else None
    return result


def cuda_options(gpu_memory_gb=2):
    if isinstance(gpu_memory_gb, bool) or not math.isfinite(gpu_memory_gb) or gpu_memory_gb <= 0:
        raise ValueError("gpu_memory_gb must be finite and positive")
    return {"device_id": "0", "gpu_mem_limit": str(int(gpu_memory_gb * 1024 ** 3)),
            "arena_extend_strategy": "kSameAsRequested", "cudnn_conv_algo_search": "HEURISTIC",
            "cudnn_conv_use_max_workspace": "0", "do_copy_in_default_stream": "1"}


def require_provider(session, requested, name):
    actual = list(session.get_providers())
    expected = "CUDAExecutionProvider" if requested == "cuda" else "CPUExecutionProvider"
    if not actual or actual[0] != expected:
        raise RuntimeError(f"{name}: requested {expected}, actual providers {actual}; silent CUDA/CPU fallback refused")
    return actual


class ModelRunner:
    """三个持久 session。CPU 仅能通过 provider='cpu' 显式选择，CUDA 失败立即报错。

    gpu_memory_gb 控制每个 ORT CUDA arena，不是操作系统对总显存的硬配额；
    cuDNN/context 等额外分配仍须通过真实显存采样核验。默认禁用最大 conv workspace。
    """

    def __init__(self, provider="cuda", threads=2, gpu_memory_gb=2):
        if provider not in {"cuda", "cpu"}:
            raise ValueError("provider must be cuda or explicitly requested cpu")
        if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
            raise ValueError("threads must be a positive integer")
        options = cuda_options(gpu_memory_gb)
        started = time.perf_counter()
        self.provider, self.threads = provider, threads
        self.gpu_memory_gb = gpu_memory_gb
        # PyTorch 先装载其 CUDA/cuDNN 共享库，再导入 ORT，避免 provider 依赖缺失。
        import torch
        import onnxruntime as ort
        import cv2

        if provider == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        if provider == "cuda" and "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError(f"CUDA requested but ORT available providers are {ort.get_available_providers()}")
        if provider == "cuda" and hasattr(ort, "preload_dlls"):
            ort.preload_dlls(cuda=True, cudnn=True, msvc=False)
        self.versions = {"torch": torch.__version__, "torch_cuda": torch.version.cuda,
                         "onnxruntime": ort.__version__, "opencv": cv2.__version__}
        self.available_providers = list(ort.get_available_providers())
        if str(DWROOT) not in sys.path:
            sys.path.insert(0, str(DWROOT))
        from dwpose.onnxdet import inference_detector
        from dwpose.onnxpose import inference_pose
        from insightface import model_zoo

        self.inference_detector = inference_detector
        self.inference_pose = inference_pose
        cv2.setNumThreads(1)
        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = threads
        session_options.inter_op_num_threads = 1
        session_options.log_severity_level = 3
        providers = [("CUDAExecutionProvider", options), "CPUExecutionProvider"] if provider == "cuda" else ["CPUExecutionProvider"]
        self.model_paths = {"person": str(DWROOT / "models/yolox_l.onnx"),
                            "pose": str(DWROOT / "models/dw-ll_ucoco_384.onnx"),
                            "face": str(FACE_ROOT / "scrfd_10g_bnkps.onnx")}
        for path in self.model_paths.values():
            if not Path(path).is_file():
                raise FileNotFoundError(f"preexisting model file missing: {path}")
        self.person_session = ort.InferenceSession(self.model_paths["person"], sess_options=session_options, providers=providers)
        require_provider(self.person_session, provider, "person")
        self.pose_session = ort.InferenceSession(self.model_paths["pose"], sess_options=session_options, providers=providers)
        require_provider(self.pose_session, provider, "pose")
        self.face_detector = model_zoo.get_model(self.model_paths["face"], providers=providers, sess_options=session_options)
        if self.face_detector is None:
            raise RuntimeError("preexisting SCRFD model could not be loaded")
        self.face_detector.prepare(ctx_id=0 if provider == "cuda" else -1,
                                   input_size=(640, 640), det_thresh=FACE_THRESHOLD)
        self.providers = self.get_providers()
        self.provider_options = {}
        for name, session in self._sessions().items():
            if hasattr(session, "disable_fallback"):
                session.disable_fallback()
            self.provider_options[name] = session.get_provider_options()
        self.timings = {"init_sec": time.perf_counter() - started, "frames": 0, "total_infer_sec": 0.}

    def _sessions(self):
        return {"person": self.person_session, "pose": self.pose_session, "face": self.face_detector.session}

    def get_providers(self):
        return {name: require_provider(session, self.provider, name) for name, session in self._sessions().items()}

    def _finish(self, result, started, stages):
        self.providers = self.get_providers()
        stages["total_sec"] = time.perf_counter() - started
        result["timings"] = stages
        self.timings["frames"] += 1
        self.timings["total_infer_sec"] += stages["total_sec"]
        self.timings["last_frame_sec"] = stages["total_sec"]
        return result

    def infer(self, image):
        """输入原生 uint8 BGR；输出仅由 JSON 友好的 dict/list/number/bool/None 构成。"""
        import numpy as np

        if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
            raise ValueError("infer expects a nonempty uint8 BGR image")
        self.get_providers()
        started = time.perf_counter()
        boxes = self.inference_detector(self.person_session, image)
        after_person = time.perf_counter()
        result = select_primary(boxes, image.shape[:2])
        result.update({"candidate": np.zeros((134, 2)).tolist(), "confidence": np.zeros(134).tolist(),
                       "face": None, "face_candidate_count": 0, "face_total_detections": 0,
                       "face_unique": False, "face_candidates": []})
        stages = {"person_sec": after_person - started, "pose_sec": 0., "face_sec": 0.}
        if not result["detector_found"]:
            return self._finish(result, started, stages)
        points, scores = self.inference_pose(self.pose_session, np.asarray([result["primary_box"]]), image)
        candidate, confidence = map134(points, scores)
        result["candidate"], result["confidence"] = candidate.tolist(), confidence.tolist()
        after_pose = time.perf_counter()
        stages["pose_sec"] = after_pose - after_person
        face_boxes, landmarks = self.face_detector.detect(image, max_num=0)
        result.update(select_face(face_boxes, landmarks, result["primary_box"]))
        stages["face_sec"] = time.perf_counter() - after_pose
        return self._finish(result, started, stages)


def _memory_snapshot(torch):
    free, total = torch.cuda.mem_get_info(0)
    return {"free_bytes": int(free), "total_bytes": int(total), "used_bytes": int(total - free)}


def benchmark(release_root, out, limit=20, provider="cuda", threads=2, gpu_memory_gb=2):
    """读取既有 V1 PNG 做小批实测，仅以 x 模式写唯一新报告；初始化失败也留诊断。"""
    out, release_root = Path(out), Path(release_root)
    if out.exists():
        raise FileExistsError(out)
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("benchmark limit must be a positive integer")
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "provider_requested": provider,
              "release_root": str(release_root), "frames_requested": limit, "passed": False,
              "gpu_memory_gb_per_session": gpu_memory_gb,
              "memory_semantics": "global CUDA free memory includes concurrent tasks; ORT limit applies per-session arena",
              "source_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "frames": []}
    started = time.perf_counter()
    try:
        import torch
        import cv2
        frames = [json.loads(line) for split in ("train", "val", "test")
                  for line in (release_root / "manifests" / f"{split}.jsonl").read_text().splitlines() if line.strip()]
        frames.sort(key=lambda row: row["frame_id"])
        chosen, seen = [], set()
        for row in frames:
            if row["clip_id"] not in seen:
                chosen.append(row)
                seen.add(row["clip_id"])
        chosen_ids = {row["frame_id"] for row in chosen}
        chosen.extend(row for row in frames if row["frame_id"] not in chosen_ids)
        chosen = chosen[:limit]
        if len(chosen) != limit:
            raise ValueError(f"only {len(chosen)} PNG rows available; requested {limit}")
        if provider == "cuda":
            report["memory_before_init"] = _memory_snapshot(torch)
        runner = ModelRunner(provider=provider, threads=threads, gpu_memory_gb=gpu_memory_gb)
        report.update({"versions": runner.versions, "models": runner.model_paths,
                       "providers": runner.get_providers(), "provider_options": runner.provider_options,
                       "initialization_sec": runner.timings["init_sec"]})
        if provider == "cuda":
            report["memory_after_init"] = _memory_snapshot(torch)
        for row in chosen:
            path = Path(row["rgb_path"])
            if not path.is_absolute():
                path = release_root / path
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise RuntimeError(f"benchmark PNG decode failed: {path}")
            output = runner.infer(image)
            json.dumps(output, allow_nan=False)
            record = {"frame_id": row["frame_id"], "rgb_path": str(path), "shape": list(image.shape),
                      "rgb_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "n_persons": output["n_persons"], "primary_index": output["primary_index"],
                      "face_candidate_count": output["face_candidate_count"], "timings": output["timings"]}
            if provider == "cuda":
                record["cuda_memory"] = _memory_snapshot(torch)
            report["frames"].append(record)
        durations = [row["timings"]["total_sec"] for row in report["frames"]]
        report.update({"passed": True, "frames_completed": len(durations), "providers": runner.get_providers(),
                       "mean_frame_sec": statistics.mean(durations), "median_frame_sec": statistics.median(durations),
                       "steady_mean_frame_sec": statistics.mean(durations[1:]) if len(durations) > 1 else durations[0],
                       "inference_frames_per_sec": len(durations) / sum(durations), "runner_timings": runner.timings})
        if provider == "cuda":
            snapshots = [report["memory_before_init"], report["memory_after_init"],
                         *[row["cuda_memory"] for row in report["frames"]]]
            report["maximum_observed_global_used_bytes"] = max(row["used_bytes"] for row in snapshots)
            report["observed_global_delta_bytes"] = report["maximum_observed_global_used_bytes"] - snapshots[0]["used_bytes"]
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        report["frames_completed"] = len(report["frames"])
    report["wall_sec"] = time.perf_counter() - started
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--benchmark-release", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--provider", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--gpu-memory-gb", type=float, default=2)
    args = parser.parse_args(argv)
    result = benchmark(args.benchmark_release, args.out, args.limit, args.provider, args.threads, args.gpu_memory_gb)
    print(json.dumps({key: value for key, value in result.items() if key not in {"frames", "traceback", "provider_options"}}, ensure_ascii=False), flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
