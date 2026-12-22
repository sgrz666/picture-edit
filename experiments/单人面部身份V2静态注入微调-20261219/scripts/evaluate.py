"""Predeclare single-person boxes before rendering. Never match by similarity."""

from collections import defaultdict
from statistics import mean
from pathlib import Path
import subprocess
import math
import torch
import numpy as np
from PIL import Image

from assets import ANTELOPE, W600, digest, require, verify, write, read, rows
from engine import sample, to_device
from src.pose_control.native_faceid.encoder import FrozenMultiLevelFaceIDEncoder
from src.evaluation.sdpose import SDPOSE_PYTHON
from scripts.train.train_qwen21_native_full_v911_faceid_10k import _load_w600k


def balanced(records):
    groups = defaultdict(list)
    for r in records:
        groups[r["note"]].append(0.0 if r["w600k"] is None else (1.0 + r["w600k"]) / 2)
    return mean(mean(v) for v in groups.values())


def iou(a, b):
    def area(x):
        return max(0, x[2] - x[0]) * max(0, x[3] - x[1])

    inter = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return inter / max(area(a) + area(b) - inter, 1.0e-6)


def select(detections, box):
    choices = [
        (iou(f["box"], box), f["score"], i)
        for i, f in enumerate(detections)
        if f["score"] >= 0.30 and iou(f["box"], box) >= 0.10
    ]
    return detections[max(choices)[-1]] if choices else None


def avg(values):
    values = [x for x in values if x is not None]
    return mean(values) if values else None


class Evaluation:
    def __init__(self):
        self.enc = FrozenMultiLevelFaceIDEncoder(ANTELOPE)
        self.embed = _load_w600k(W600)

    def features(self, im, lm):
        face = self.enc.face_align.norm_crop(
            np.asarray(im)[:, :, ::-1].copy(), landmark=np.asarray(lm, np.float32), image_size=112
        )
        g, _ = self.enc.encode_aligned_bgr(face)
        w = self.embed(face)
        require(all(np.isfinite(x).all() and np.linalg.norm(x) > 0.9 for x in (g, w)), "invalid embedding")
        return g, w, Image.fromarray(face[:, :, ::-1])

    def prepare(self, engine, split, folder):
        folder.mkdir()
        refs = {}
        for row in rows(split):
            d = sample(row, False)
            pid = d["key"]
            rec = d["v"]["source_rgb"]
            with Image.open(verify(rec)) as im:
                src = im.convert("RGB")
            entry = engine.frames[Path(rec["path"]).stem]
            require(entry["rgb_sha256"] == rec["sha256"] and entry["valid"], pid)
            gs, ws, aligned = self.features(src, entry["landmarks5"])
            aligned.save(folder / (pid + "-source.png"))
            with Image.open(verify(d["v"]["target_rgb"])) as im:
                gt = im.convert("RGB")
                require(gt.size == d["can"].original_hw[::-1], pid)
            gt.save(folder / (pid + "-target.png"))
            h, w = d["can"].canvas_hw
            box = (np.array(d["box"]) * [w, h, w, h] - list(d["can"].offset_xy) * 2).tolist()
            require(iou(box, box) > 0.99, pid)
            anchor = select(self.enc.detect_faces(gt), box)
            refs[pid] = dict(
                row=row, box=box, gs=gs, ws=ws, anchor=anchor, valid_rect=(0, 0, *gt.size), src=rec
            )
        write(
            folder / "fixed.json",
            {
                k: dict(
                    box=v["box"],
                    note=v["row"]["note_id"],
                    valid_rect=v["valid_rect"],
                    source=v["src"],
                    target_sha=digest(folder / (k + "-target.png")),
                )
                for k, v in refs.items()
            },
        )
        torch.cuda.empty_cache()
        subprocess.run(
            [SDPOSE_PYTHON, str(Path(__file__).with_name("pose.py")), str(folder), "--prepare"], check=True
        )
        return refs

    @torch.no_grad()
    def measure(self, engine, refs, folder, name, gain):
        dest = folder / name
        dest.mkdir()
        records = []
        for pid, ref in refs.items():
            d = to_device(sample(ref["row"], False), engine.device)
            require("target_latent" not in d["pair"], pid)
            im = engine.generate(d, gain)
            path = dest / (pid + ".png")
            im.save(path)
            dets = self.enc.detect_faces(im)
            face = select(dets, ref["box"])
            glint = w = nme = None
            if face is not None:
                g, vec, crop = self.features(im, face["landmarks5"])
                glint, w = float(g @ ref["gs"]), float(vec @ ref["ws"])
                crop.save(dest / (pid + "-face.png"))
                if ref["anchor"] is not None:
                    box = ref["anchor"]["box"]
                    nme = float(
                        np.linalg.norm(face["landmarks5"] - ref["anchor"]["landmarks5"], axis=1).mean()
                        / max(1.0, math.hypot(box[2] - box[0], box[3] - box[1]))
                    )
            r = dict(
                pair=pid,
                note=d["note"],
                w600k=w,
                glint=glint,
                nme=nme,
                assigned=face is not None,
                detected=len(dets),
                support=int((d["roi"] > 0).sum()),
                sha256=digest(path),
            )
            write(dest / (pid + ".json"), r)
            records.append(r)
            print(name, len(records), pid, w, flush=True)
        torch.cuda.empty_cache()
        subprocess.run([SDPOSE_PYTHON, str(Path(__file__).with_name("pose.py")), str(dest)], check=True)
        metrics = dict(
            score=balanced(records),
            raw_w600k=avg(x["w600k"] for x in records),
            glint=avg(x["glint"] for x in records),
            nme=avg(x["nme"] for x in records),
            misses=sum(not x["assigned"] for x in records),
            count=len(records),
            pose=read(dest / "pose.json")["summary"],
            rows=records,
        )
        write(dest / "metrics.json", metrics)
        return metrics


def compare(old, new):
    a = {x["pair"]: x for x in old["rows"]}
    b = {x["pair"]: x for x in new["rows"]}
    require(a.keys() == b.keys(), "different pairs")
    result = {"score_delta": new["score"] - old["score"]}
    for name in ("w600k", "glint", "nme"):
        delta = [b[k][name] - v[name] for k, v in a.items() if None not in (v[name], b[k][name])]
        result[name] = dict(n=len(delta), delta=avg(delta), increased=sum(x > 0 for x in delta))
    return result
