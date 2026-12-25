"""服务器双人照片配对入口的缓存校验。旧的无签名 pkl 只保留，不读取。"""
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import uuid
from functools import lru_cache


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def images(root):
    root = Path(root).resolve(strict=True)
    files = sorted(p for p in root.glob("*/*") if p.parent.name != "review"
                   and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and p.is_file())
    if not files:
        raise ValueError("no input pictures")
    return {str(p.relative_to(root)): digest(p) for p in files}


def key(binding):
    return hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()


def cached(base, root, identity, compute, force=False):
    """只接受已完整写入且与当前文件内容相符的缓存，重建使用独立文件。"""
    before = images(root)
    binding = dict(root=str(Path(root).resolve()), inputs=before, identity=identity)
    directory = Path(str(base) + ".sdpose") / key(binding)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not force:
        for meta in sorted(directory.glob("*.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True):
            try:
                record = json.loads(meta.read_text())
            except json.JSONDecodeError:
                continue  # 另一进程还未写完
            data = meta.with_suffix(".pkl")
            if (record.get("binding") != binding or not data.is_file()
                    or digest(data) != record.get("sha256")):
                continue
            with data.open("rb") as stream:
                rows = pickle.load(stream)
            if len(rows) != record["count"] or images(root) != before:
                raise RuntimeError("cache or source changed during read")
            print("[cache hit]", data, flush=True)
            return rows, meta
    rows = compute()
    if images(root) != before:
        raise RuntimeError("pictures changed while extracting, rerun after download")
    data = directory / (uuid.uuid4().hex + ".pkl")
    with data.open("xb") as stream:
        pickle.dump(rows, stream, protocol=5)
    meta = data.with_suffix(".json")
    with meta.open("x") as stream:
        json.dump(dict(binding=binding, count=len(rows), sha256=digest(data)), stream, sort_keys=True)
    print("[cache built]", data, flush=True)
    return rows, meta


@lru_cache(maxsize=1)
def scoring():
    sys.path.insert(0, "/home/shangguanrz/project/pic-edit")
    from src.evaluation import sdpose
    return sdpose


def model_binding(directory, minimum, face_score):
    sdpose = scoring()
    from src.pose_edit import geometry
    import cv2, insightface, numpy, onnxruntime, PIL, torch, torchvision, ultralytics
    hub = Path.home() / ".cache/torch/hub"
    face = Path.home() / ".cache/insightface/models/buffalo_l"
    paths = [Path(__file__), Path(geometry.__file__), Path(sdpose.__file__),
             *(directory / name for name in ("two_man_pair_mine.py", "pair_mine.py", "bg_pair_screen.py")),
             hub / "checkpoints/dinov2_vits14_pretrain.pth",
             hub / "checkpoints/deeplabv3_mobilenet_v3_large-fc3c493d.pth",
             face / "det_10g.onnx", face / "w600k_r50.onnx",
             *(hub / "facebookresearch_dinov2_main").rglob("*.py")]
    return dict(pose_backend="sdpose", pose=sdpose.scoring_identity(), min_dim=minimum,
                face_min=face_score, files={str(p): digest(p) for p in paths},
                versions={p.__name__: p.__version__ for p in
                          (cv2, insightface, numpy, onnxruntime, PIL, torch, torchvision, ultralytics)})


def setup_models(pm, bg):
    import onnxruntime as ort
    import torch
    from insightface.app import FaceAnalysis
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    pm._APP = FaceAnalysis(name="buffalo_l", root=str(Path.home()/".cache/insightface"),
                           allowed_modules=["detection", "recognition"],
                           providers=["CPUExecutionProvider"], sess_options=options)
    pm._APP.prepare(ctx_id=0, det_size=(640, 640))
    repo = Path.home() / ".cache/torch/hub/facebookresearch_dinov2_main"
    bg._DINO = torch.hub.load(str(repo), "dinov2_vits14", source="local", pretrained=True).to(bg._DEVICE).eval()
    return scoring().load_scoring_runtime(device="cuda:0")


def keypoints(pil, faces, runtime):
    import numpy as np
    sdpose = scoring()
    people = sdpose.score_people(np.ascontiguousarray(np.asarray(pil)[:, :, ::-1]), runtime)
    if len(people) != 2:
        return None
    heads, result = [], []
    for person in people:
        points, scores = sdpose.coco17(person)
        valid = sdpose.valid_joints(points, scores, *pil.size)
        if not valid[:5].any():
            return None
        heads.append(points[:5][valid[:5]].mean(axis=0))
        result.append(np.column_stack((np.where(valid[:, None], points, 0.), valid)))
    centers = np.stack([(f.bbox[:2]+f.bbox[2:])/2 for f in faces])
    cost = np.linalg.norm(centers[:, None] - np.stack(heads)[None, :], axis=2)
    return result if cost.trace() <= cost[:, ::-1].trace() else result[::-1]
