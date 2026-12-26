"""Fixed-input HandRefiner study. Uses only SDPose for person and hand localization."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch
from PIL import Image

MODEL = Path("/data/shangguanrz/models/HandRefiner")
BEACH = Path("/data/shangguanrz/pic-edit-experiments/two/workflow-v2/experiments")
CACHE = BEACH / "4.beach1123-foundhand-hand-refinement/data/baseline_sdpose.json"
PINS = {
    "models/inpaint_depth_control.ckpt": "24f3c49d8069f283edf1d403b820ec6a6e410ba82fc7de5022d4befd5548ee50",
    "MeshGraphormer/models/graphormer_release/graphormer_hand_state_dict.bin": "b78081d105dc730c179eb0e2366bea999ceb4363070bb3aa1ae31fcf878a8a41",
    "MeshGraphormer/models/hrnet/hrnetv2_w64_imagenet_pretrained.pth": "41ed675bcd1f4f4b62a49bad64901f08f8b67ed744b715da87738f926dae685c",
    "MeshGraphormer/src/modeling/data/MANO_RIGHT.pkl": "45d60aa3b27ef9107a7afd4e00808f307fd91111e1cfa35afd5c4a62de264767",
    "control_depth_inpaint.yaml": "2e8076566e018fefbd5450f4312d3f8e486acc1cc6903336b4ef1a0b533ab6c0",
    "preprocessor/meshgraphormer.py": "082543b5acc4f22d86c46ff1cf12662097fe10e0a11d22d16d229c234ff9713a",
    "cldm/ddim_hacked.py": "4b1ceeb7ab4a2541c27a3c938fca25ea36d7cbd2a4d28a1d8f1ec2d2ad86215f",
}
ARMS = {"040": "1_深度控制040", "055": "2_深度控制055", "075": "3_深度控制075"}
POS = "close-up photo of a realistic human hand, natural skin texture, anatomically correct fingers, candid photography"
NEG = ("fake 3D rendered image, longbody, lowres, bad anatomy, bad hands, missing fingers, "
       "extra digit, fewer digits, cropped, worst quality, low quality, blue")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def write(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def png(path, arr):
    with path.open("xb") as f:
        Image.fromarray(arr).save(f, format="PNG")


def select(record):
    """Geometry slots 92–112/113–133. V3 annotations localize defects, never drive depth."""
    w, h = record["image_wh"]
    faces, hands, skipped = [], [], []
    for i, p in enumerate(record["people"][:2]):
        xy, sc = np.array(p["points"]), np.array(p["scores"])
        assert xy.shape == (134, 2) and sc.shape == (134,)
        ok = (np.isfinite(xy).all(1) & np.isfinite(sc) & (sc >= .30)
              & (xy >= 0).all(1) & (xy < [w, h]).all(1))
        face = xy[24:92][ok[24:92]]
        if len(face) >= 12:
            faces.append(cv2.convexHull(np.rint(face).astype(np.int32)))
        for side, start in (("L", 92), ("R", 113)):
            pts = xy[start:start + 21][ok[start:start + 21]]
            name = f"det{i}_{side}"
            if len(pts) < 8 or np.ptp(pts, axis=0).max() < 32:
                skipped.append(name)
                continue
            center = (pts.max(0) + pts.min(0)) / 2
            span = float(np.ptp(pts, axis=0).max())
            hands.append(dict(id=name, side=side, center=center, span=span, pts=pts))
    targets = record.get("targets")
    unmatched = []
    if targets is not None:
        # Match annotated windows to detections in image space, independent of person order.
        matches = []
        for t in targets:
            x, y, u, v = t["box"]
            center = np.array([(x+u)/2, (y+v)/2])
            for j, d in enumerate(hands):
                dx, dy = d["center"]
                if x <= dx < u and y <= dy < v:
                    distance = np.linalg.norm(center-d["center"]) / max(u-x, v-y)
                    side = "L" if "left" in t["id"] else "R"
                    matches.append((distance + .12*(d["side"] != side), j, t["id"]))
        used, assigned = set(), set()
        for _, j, name in sorted(matches):
            if j in used or name in assigned:
                continue
            hands[j]["target"] = name
            used.add(j)
            assigned.add(name)
        hands = [d for d in hands if "target" in d]
        unmatched = [t["id"] for t in targets if t["id"] not in assigned]
    return hands, faces, skipped, unmatched


class Locator:
    """Supply SDPose extents and anatomical side to the official mesh renderer, one hand at a time."""
    def detect(self, image):
        marks = [SimpleNamespace(x=float(x)/512, y=float(y)/512, z=0.) for x, y in self.pts]
        # The upstream depth sorter reads slot 9 even when only a single hand is passed.
        side = SimpleNamespace(category_name="Left" if self.side == "L" else "Right")
        return SimpleNamespace(hand_landmarks=[marks + [marks[0]] * max(0, 10-len(marks))],
                               handedness=[[side]])


class Refiner:
    def __init__(self):
        for file, expected in PINS.items():
            if sha(MODEL / file) != expected:
                raise ValueError(file)
        os.chdir(MODEL)
        for d in (MODEL, MODEL/"MeshGraphormer", MODEL/"preprocessor"):
            sys.path.insert(0, str(d))
        from cldm.model import create_model, load_state_dict
        from cldm.ddim_hacked import DDIMSampler
        from preprocessor.meshgraphormer import MeshGraphormerMediapipe, vision, true_hand_category

        assert true_hand_category == {"Left": "left", "Right": "right"}
        self.locator = Locator()
        with patch.object(vision.HandLandmarker, "create_from_options", return_value=self.locator):
            self.mesh = MeshGraphormerMediapipe()
        assert self.mesh.detector is self.locator
        model = create_model("control_depth_inpaint.yaml").cpu()
        keys = model.load_state_dict(load_state_dict("models/inpaint_depth_control.ckpt", location="cpu"),
                                     strict=False)
        print("Load state", str(keys)[:500], flush=True)
        if [k for k in keys.missing_keys if not k.endswith("position_ids")]:
            raise RuntimeError(keys.missing_keys)
        self.model = model.eval().cuda()
        self.sampler = DDIMSampler(self.model)
        scales = torch.tensor([int(a)/100 for a in ARMS], device="cuda").view(-1, 1, 1, 1)
        self.model.control_scales = [scales] * 13
        self.emb = [self.model.get_learned_conditioning([s] * len(ARMS)) for s in (POS, NEG)]

    @torch.no_grad()
    def infer(self, image, mask, depth, seed):
        # All three strengths share VAE samples, initial noise and the x0 re-noising sequence.
        torch.manual_seed(seed)
        model, n = self.model, len(ARMS)
        x = torch.tensor(image, device="cuda", dtype=torch.float32).permute(2, 0, 1)[None]/127.5 - 1
        m = torch.tensor(mask, device="cuda", dtype=torch.float32)[None, None]/255
        z_m = model.get_first_stage_encoding(model.encode_first_stage(x * (1-m)))
        z = model.get_first_stage_encoding(model.encode_first_stage(x))
        m = torch.nn.functional.interpolate(m, size=(64, 64))
        cat = torch.cat([m, z_m], dim=1).repeat(n, 1, 1, 1)
        control = torch.tensor(depth, device="cuda", dtype=torch.float32)[None, None].repeat(n, 3, 1, 1)/255
        cond, uncond = [dict(c_concat=[cat], c_control=[control], c_crossattn=[e]) for e in self.emb]
        torch.manual_seed(seed)
        noise = torch.randn_like(z).repeat(n, 1, 1, 1)
        # q_sample receives singleton x0 and batched equal timesteps, broadcasting one noise draw.
        out, _ = self.sampler.sample(50, n, (4, 64, 64), cond, verbose=False, eta=0.,
                                     unconditional_guidance_scale=9., unconditional_conditioning=uncond,
                                     x0=z, mask=m, x_T=noise)
        decoded = model.decode_first_stage(out)
        if not torch.isfinite(decoded).all():
            raise RuntimeError("Non-finite decode")
        return ((decoded.permute(0, 2, 3, 1) * 127.5 + 127.5).clamp(0, 255).byte().cpu().numpy())

    def process(self, rec, dest):
        file = rec["image_path"]
        assert rec["image_sha256"] == sha(file)
        original = np.array(Image.open(file).convert("RGB"))
        h, w = original.shape[:2]
        assert [w, h] == rec["image_wh"]
        hands, faces, skipped, unmatched = select(rec)
        dest.mkdir(parents=True, exist_ok=False)
        protected = np.zeros((h, w), np.uint8)
        for face in faces:
            cv2.fillConvexPoly(protected, face, 255)
        protected = cv2.dilate(protected, np.ones((7, 7), np.uint8))
        total = np.zeros((h, w), np.float32)
        acc = np.zeros((len(ARMS), h, w, 3), np.float32)
        meta = dict(sample=rec["sample"], baseline=file, baseline_sha256=sha(file), image_wh=[w,h],
                    skipped=skipped, unmatched=unmatched, rois=[], outputs={}, targets=rec.get("targets", []))
        hand_boxes = []
        for hand in hands:
            size = min(w, h, max(144, int(round(3.25 * hand["span"]))))
            x, y = np.clip(np.rint(hand["center"] - size/2).astype(int), 0, [w-size, h-size]).tolist()
            hand_boxes.append((x, y, x + size, y + size, size))
        for idx_h, hand in enumerate(hands):
            began = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            x, y, x2, y2, size = hand_boxes[idx_h]
            sub = np.s_[y:y+size, x:x+size]
            tags = []
            if np.any(protected[sub] > 0):
                tags.append("near_face")
            for j_h, (ox, oy, ox2, oy2, _) in enumerate(hand_boxes):
                if j_h != idx_h and max(x, ox) < min(x2, ox2) and max(y, oy) < min(y2, oy2):
                    tags.append("hands_overlap")
                    break
            roi = dest / hand["id"]
            roi.mkdir()
            tile = cv2.resize(original[sub], (512, 512), interpolation=cv2.INTER_CUBIC)
            png(roi/"input.png", tile)
            self.locator.pts = (hand["pts"]-[x,y])*(512/size)
            self.locator.side = hand["side"]
            seed = int(hashlib.sha256((rec["sample"]+"/"+hand["id"]).encode()).hexdigest()[:7], 16)
            info = dict(id=hand["id"], target=hand.get("target"), box=[x,y,x+size,y+size],
                        span=hand["span"], seed=seed, tags=tags, status="depth_failed")
            meta["rois"].append(info)
            depth, mask, _ = self.mesh.get_depth(str(roi), "input.png", 30)
            if depth is None or not np.any(depth):
                info["seconds"] = round(time.monotonic()-began, 3)
                continue
            png(roi/"depth.png", depth)
            png(roi/"mask.png", mask)
            # Restrict the composite to the reconstructed silhouette and original finger bones.
            support = (depth > 0).astype(np.uint8)
            hull = cv2.convexHull(np.rint(self.locator.pts).astype(np.int32))
            cv2.fillConvexPoly(support, hull, 1)
            soft = cv2.dilate(support, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
            soft = cv2.GaussianBlur(soft.astype(np.float32), (35, 35), 6) * (mask > 0)
            alpha = cv2.resize(soft, (size, size), interpolation=cv2.INTER_AREA)
            alpha[protected[sub] > 0] = 0
            alpha[alpha < 1/255] = 0
            if not np.any(alpha):
                info["status"] = "face_protected"
                info["seconds"] = round(time.monotonic()-began, 3)
                continue
            generated = self.infer(tile, mask, depth, seed)
            for j, a in enumerate(ARMS):
                png(roi/(a+".png"), generated[j])
                down = cv2.resize(generated[j], (size, size), interpolation=cv2.INTER_AREA)
                acc[j][sub] += down * alpha[...,None]
            total[sub] += alpha
            peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
            info.update(status="ok", depth_pixels=int((depth > 0).sum()),
                        alpha_pixels=int((alpha > 0).sum()),
                        seconds=round(time.monotonic()-began, 3),
                        peak_vram_mb=peak_vram_mb)
            print("ROI", rec["sample"], info, flush=True)
        alpha = total.clip(0, 1)
        png(dest/"alpha.png", np.ceil(alpha*255).astype(np.uint8))
        for j, (a, name) in enumerate(ARMS.items()):
            pixels = original * (1-alpha[...,None]) + acc[j] / np.maximum(total[...,None], 1.)
            image = np.rint(pixels).clip(0,255).astype(np.uint8)
            delta = (image != original).any(2)
            outside_changed = int((delta & (alpha == 0)).sum())
            face_changed = int((delta & (protected > 0)).sum())
            assert outside_changed == 0 and face_changed == 0
            path = dest / (name+".png")
            png(path, image)
            meta["outputs"][a] = dict(path=str(path), sha256=sha(path),
                                      changed_pixels=int(delta.sum()),
                                      outside_mask_changed_pixels=outside_changed,
                                      face_protected_changed_pixels=face_changed)
        write(dest/"result.json", meta)
        print("DONE", rec["sample"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cohort", choices=["beach","v3"], default="beach")
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    cache = CACHE if args.cohort == "beach" else root/"data/v3.json"
    if args.cohort == "beach":
        assert sha(cache) == "346ffd109ce1ff1a14a2d9995467c906dd402ff16fba10ccfed6957147b279bc"
    data = read(cache)
    identity = data["scoring_identity"]
    assert identity["backend"] == "sdpose" and identity["order"] == "geometry"
    assert identity["score_threshold"] == .30 and identity["detector"] == "YOLO11x"
    if args.cohort == "beach":
        records = [data["records"][f"exp8_no_b_pose_depth/t{i:02d}/seed_42"]
                   for i in [10, 8, 3, 6, 2, 11, 14, 1, 4, 5, 7, 9, 12, 13]]
    else:
        records = list(data["records"].values())
    start, count = map(int,args.shard.split("/"))
    assert 0 <= start < count
    selected = records[start::count]
    for rec in selected:
        assert sha(rec["image_path"]) == rec["image_sha256"]
        hands, _, skipped, unmatched = select(rec)
        print("PLAN", rec["sample"], [(h["id"], h.get("target")) for h in hands], skipped, unmatched, flush=True)
    if args.audit:
        return
    os.environ.update(HF_HOME="/data/shangguanrz/.cache/huggingface", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1")
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    stamp = dict(model=str(MODEL), sha256=PINS, script_sha256=sha(__file__), cache_sha256=sha(cache),
                 torch=torch.__version__, device=torch.cuda.get_device_name(), positive=POS, negative=NEG,
                 arms=ARMS, steps=50, cfg=9., pose_backend="sdpose", scoring_identity=identity,
                 ids=[r["sample"] for r in selected])
    engine = Refiner()
    write(root/"data"/f"{args.cohort}_{start}of{count}.json", stamp)
    for rec in selected:
        engine.process(rec, root/"output"/rec["sample"])


if __name__ == "__main__":
    main()
