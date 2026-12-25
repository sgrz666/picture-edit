"""V12 双人特征。缓存按图像字节、模型、代码和环境绑定，跨轮重新枚举。"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageOps
from inventory import BASE, PICS, load, save, sha, signature

REPO = Path("/home/shangguanrz/project/pic-edit")
HUB = Path.home() / ".cache/torch/hub"
DINO = HUB / "facebookresearch_dinov2_main"
FACES = Path.home() / ".cache/insightface/models/buffalo_l"
PIN = {
    FACES / "det_10g.onnx": "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
    FACES / "w600k_r50.onnx": "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
    HUB / "checkpoints/dinov2_vits14_pretrain.pth": "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9",
    HUB / "checkpoints/deeplabv3_mobilenet_v3_large-fc3c493d.pth": "fc3c493d68e89cc31ef488c803d5d7dd2f3190fb570598faa49fef69be8e5e70",
    REPO / "src/evaluation/sdpose.py": "a4921274395bb8602f7b9e1c92bb34636af3496a4782e99c461f716fb7540185",
    REPO / "src/pose_edit/geometry.py": "fd2745120e908a94c8a9f514e07a057278700e025ef49a24a0c6d29b019d9396",
}
POSE_SHA = "71781e5e92cf21e50ba1e1fa7aa8a3acb52f4872946f88e3eeea4c49b85b5e01"


def identity(sdpose):
    import torch, torchvision, onnxruntime, insightface, PIL, ultralytics
    pose = sdpose.scoring_identity()
    if signature(pose) != POSE_SHA or any(sha(p) != h for p, h in PIN.items()):
        raise RuntimeError("model or scoring code changed")
    files = [Path(__file__), BASE / "scripts/inventory.py", *(BASE / "source").glob("*.py"),
             *DINO.rglob("*.py")]
    return dict(pose_backend="sdpose", pose=pose, order="geometry->coco17", face_provider="CPUExecutionProvider",
                files={str(p): h for p, h in PIN.items()}, code={str(p): sha(p) for p in files},
                packages={m.__name__: m.__version__ for m in
                          (torch, torchvision, onnxruntime, insightface, PIL, ultralytics, cv2, np)})


def pose_array(sdpose, people, centers, w, h):
    heads, keypoints = [], []
    for p in people:
        points, scores = sdpose.coco17(p)
        valid = sdpose.valid_joints(points, scores, w, h)
        if not valid[:5].any():
            return None
        heads.append(points[:5][valid[:5]].mean(0))
        # pose_diff 接受第三列为可见标志，不能再次对置信度套历史 0.5 门限。
        keypoints.append(np.column_stack((np.where(valid[:, None], points, 0.), valid)))
    costs = np.linalg.norm(np.array(centers)[:, None] - np.array(heads)[None, :], axis=2)
    if costs[0, 0] + costs[1, 1] > costs[0, 1] + costs[1, 0]:
        keypoints.reverse()
    return np.array(keypoints)


def extract(row, sdpose, runtime, m):
    raw = (PICS / row["rel"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["sha"]:
        raise RuntimeError("source changed: " + row["rel"])
    with Image.open(io.BytesIO(raw)) as im:
        pil = ImageOps.exif_transpose(im).convert("RGB")
    w, h = pil.size
    arr = np.asarray(pil)
    rec = dict(width=w, height=h, small=np.array(pil.resize((16, 16), Image.Resampling.BILINEAR)))
    if min(w, h) < 320 or m.is_ui_screenshot(arr):
        return dict(rec, status="small_or_ui")
    fs = [f for f in m.PM.faces_of(pil) if f.det_score >= .55]
    rec["faces"] = len(fs)
    if len(fs) != 2:
        return dict(rec, status="face_count")
    people, n = sdpose.score_people(np.ascontiguousarray(arr[:, :, ::-1]), runtime, return_stats=True)
    rec.update(raw_persons_detected=n, fg_persons_detected=len(people))
    if n != 2 or len(people) != 2:
        return dict(rec, status="person_count")
    centers = [(f.bbox[:2] + f.bbox[2:]) / 2 for f in fs]
    kp = pose_array(sdpose, people, centers, w, h)
    if kp is None:
        return dict(rec, status="no_head")
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    scale = 640 / max(w, h)
    lap = cv2.Laplacian(cv2.resize(gray, (int(w*scale), int(h*scale))), cv2.CV_64F).var()
    mask = m.B.person_mask(pil)
    bg, ms = m.B.background_image(pil, mask)
    lab = cv2.cvtColor(np.asarray(bg.resize((32, 32))), cv2.COLOR_RGB2LAB).astype(np.float32)
    return dict(rec, status="ok", kps=kp, lap=lap, embs=np.stack([f.normed_embedding for f in fs]),
                bg=m.B.bg_embedding(bg, ms), person_frac=mask.mean(), lab32=lab,
                person_hist=m.hsv_hist_from_mask(arr, mask),
                mask=cv2.resize(mask.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST))


def read_feature(file, image_sha, model_sha):
    with np.load(file, allow_pickle=False) as data:
        d = {k: a.item() if a.ndim == 0 else a for k, a in data.items()}
    if d["image_sha"] != image_sha or d["model_sha"] != model_sha:
        raise ValueError("feature binding mismatch")
    if any(not np.isfinite(v).all() for v in d.values() if not isinstance(v, str)):
        raise ValueError("nonfinite feature")
    return d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("rank", type=int)
    parser.add_argument("world", type=int)
    args = parser.parse_args()
    if not 0 <= args.rank < args.world or Path(args.run).name != args.run:
        parser.error("invalid shard")
    import torch
    sys.path[:0] = [str(REPO), str(BASE / "source")]
    from src.evaluation import sdpose
    import two_man_pair_mine as m
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    plan = load(BASE / "data/v12.json")
    root = BASE / "output" / args.run
    meta = identity(sdpose)
    tag = signature(meta)
    print("model", tag, "input", plan["input_sha"], flush=True)
    cache = BASE / "data/cache" / tag
    cache.mkdir(parents=True, exist_ok=True)
    save(root / f"models-{args.rank}.json", meta)
    rows = list({r["sha"]: r for r in plan["images"]}.values())[args.rank::args.world]
    runtime = None
    start = time.monotonic()
    hits = 0
    with (root / f"features-{args.rank}.jsonl").open("x") as log:
        for i, row in enumerate(rows, 1):
            key = row["sha"]
            file = cache / (key + ".npz")
            if not file.exists():
                if runtime is None:
                    if torch.cuda.mem_get_info()[0] < 16 * 2**30:
                        raise RuntimeError("insufficient free GPU memory")
                    runtime = sdpose.load_scoring_runtime(device="cuda:0")
                    m.B._DINO = torch.hub.load(str(DINO), "dinov2_vits14", source="local",
                                               pretrained=True).to("cuda:0").eval()
                    import onnxruntime as ort
                    from insightface.app import FaceAnalysis
                    opts = ort.SessionOptions()
                    opts.intra_op_num_threads = 3
                    opts.inter_op_num_threads = 1
                    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
                    app = FaceAnalysis(name="buffalo_l", root=str(FACES.parents[1]),
                                       allowed_modules=["detection", "recognition"],
                                       providers=["CPUExecutionProvider"], sess_options=opts)
                    app.prepare(ctx_id=0, det_size=(640, 640))
                    m.PM._APP = app
                result = extract(row, sdpose, runtime, m)
                tmp = root / f"{key}.npz"
                with tmp.open("xb") as f:
                    np.savez_compressed(f, model_sha=tag, image_sha=key, **result)
                read_feature(tmp, key, tag)
                os.link(tmp, file)
            else:
                hits += 1
            d = read_feature(file, key, tag)
            print(json.dumps(dict(key=key, sha=sha(file), status=d["status"])), file=log, flush=True)
            if i in (1, 5, 10) or i % 25 == 0 or i == len(rows):
                print(i, "/", len(rows), round(time.monotonic()-start, 1), "s, hits", hits, flush=True)
    save(root / f"done-{args.rank}.json", dict(count=len(rows), hits=hits, world=args.world,
                                               model=tag, plan=signature(plan)))


if __name__ == "__main__":
    os.umask(0o077)
    main()
