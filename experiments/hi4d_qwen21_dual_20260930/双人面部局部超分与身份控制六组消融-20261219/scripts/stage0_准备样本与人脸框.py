"""Stage 0 (qwen21 env, CPU): Prepare 2 validation scenes (close-up + long-shot), canvases, and locked SCRFD face boxes."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from insightface import model_zoo
from PIL import Image

from src.data.canvas_contract import CanvasSpec

VAL_JSONL = Path(
    "/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/"
    "native-v911-xiaohongshu-dual-sft-rl-20261208-v1/rl-direct-v1/data/validation.jsonl"
)
DETECTOR_ONNX = Path("/data/shangguanrz/pic-edit-models/repo-models/antelopev2/scrfd_10g_bnkps.onnx")

SCENES = [
    ("近景_海边双人", 2, "pair_026_6a_6adc927f"),
    ("远景_草地展开", 10, "author3_video_sft_vpair_110_6a12ff96"),
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def detect_two_faces_lr(det, img_path: Path) -> list[dict]:
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        raise RuntimeError(f"Failed to read {img_path}")
    boxes, landmarks = det.detect(bgr)
    if len(boxes) < 2:
        raise RuntimeError(f"Expected >=2 faces in {img_path}, got {len(boxes)}")
    top2 = np.argsort(-boxes[:, 4])[:2]
    items = []
    for idx in top2:
        b = boxes[idx].tolist()
        lm = landmarks[idx].tolist()
        items.append({"box": b, "landmarks5": lm, "cx": 0.5 * (b[0] + b[2])})
    items.sort(key=lambda x: x["cx"])
    return items


def main(exp_dir: Path) -> None:
    data_dir = exp_dir / "data"
    input_dir = exp_dir / "input"
    data_dir.mkdir(parents=True, exist_ok=True)
    input_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in VAL_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    det = model_zoo.get_model(str(DETECTOR_ONNX), providers=["CPUExecutionProvider"], sess_options=opts)
    det.prepare(ctx_id=-1, input_size=(640, 640))

    manifest = {"detector_onnx": str(DETECTOR_ONNX), "detector_sha256": sha256_file(DETECTOR_ONNX), "scenes": {}}
    for scene_name, val_idx, expected_pid in SCENES:
        row = rows[val_idx]
        assert row["pair_id"] == expected_pid, f"val[{val_idx}]={row['pair_id']} != {expected_pid}"
        qc = json.loads(Path(row["qwen_condition"]["path"]).read_text(encoding="utf-8"))
        v4 = json.loads(Path(row["v4_manifest"]["path"]).read_text(encoding="utf-8"))

        raw_src = Path(qc["images"][0]["file"]["path"])
        raw_pose = Path(qc["images"][1]["file"]["path"])
        raw_tgt = Path(v4["target_rgb"]["path"])
        src_canvas_spec = CanvasSpec.from_record(qc["images"][0]["canvas"])
        tgt_canvas_spec = CanvasSpec.from_record(qc["images"][1]["canvas"])

        sc_dir = input_dir / scene_name
        sc_dir.mkdir(parents=True, exist_ok=True)

        # Render exact 576x768 canvases matching U100 contract
        with Image.open(raw_src) as im:
            raw_size = list(im.size)
            src_canvas = src_canvas_spec.image(im.convert("RGB"), fill=(128, 128, 128))
        src_canvas_p = sc_dir / "src_canvas.png"
        src_canvas.save(src_canvas_p)

        with Image.open(raw_pose) as im:
            im = im.convert("RGB")
            if qc["images"][1]["space"] == "original":
                pose_canvas = tgt_canvas_spec.image(im, fill=0)
            else:
                pose_canvas = im.copy()
        pose_canvas_p = sc_dir / "pose_combined.png"
        pose_canvas.save(pose_canvas_p)

        with Image.open(raw_tgt) as im:
            tgt_canvas = tgt_canvas_spec.image(im.convert("RGB"), fill=(128, 128, 128))
        tgt_canvas_p = sc_dir / "tgt_canvas.png"
        tgt_canvas.save(tgt_canvas_p)

        raw_src_faces = detect_two_faces_lr(det, raw_src)
        canvas_src_faces = detect_two_faces_lr(det, src_canvas_p)
        canvas_tgt_faces = detect_two_faces_lr(det, tgt_canvas_p)

        manifest["scenes"][scene_name] = {
            "scene_name": scene_name,
            "val_index": val_idx,
            "pair_id": expected_pid,
            "qwen_condition_path": row["qwen_condition"]["path"],
            "qwen_condition_sha256": row["qwen_condition"]["sha256"],
            "source_canvas_id": qc["images"][0]["canvas_id"],
            "target_canvas_id": qc["target_canvas_id"],
            "raw_source_path": str(raw_src),
            "raw_source_sha256": sha256_file(raw_src),
            "raw_source_size": raw_size,
            "src_canvas_path": str(src_canvas_p),
            "src_canvas_sha256": sha256_file(src_canvas_p),
            "pose_canvas_path": str(pose_canvas_p),
            "pose_canvas_sha256": sha256_file(pose_canvas_p),
            "tgt_canvas_path": str(tgt_canvas_p),
            "tgt_canvas_sha256": sha256_file(tgt_canvas_p),
            "raw_source_faces_lr": raw_src_faces,
            "canvas_source_faces_lr": canvas_src_faces,
            "canvas_target_faces_lr": canvas_tgt_faces,
        }
        w_raw = [round(f["box"][2] - f["box"][0], 1) for f in raw_src_faces]
        w_can = [round(f["box"][2] - f["box"][0], 1) for f in canvas_src_faces]
        print(f"Prepared {scene_name} ({expected_pid}): raw_w={w_raw}, canvas_w={w_can}", flush=True)

    out_path = data_dir / "scenes.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
