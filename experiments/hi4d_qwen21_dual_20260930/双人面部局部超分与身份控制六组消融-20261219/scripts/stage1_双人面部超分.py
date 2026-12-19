"""Stage 1 (kandinsky-sr env, GPU): Build Kandinsky-ImageSR-2.0 (x2_c0) face SR crops for A (left) and B (right)."""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
from PIL import Image

MODEL_DIR = Path("/data/shangguanrz/models/Kandinsky-ImageSR-2.0")
UPSCALE_FACTOR = 2
CREATIVITY = 0
PAD = 0.25
REF_SIZE = 256


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def expand_box(xyxy: list[float], width: int, height: int, pad: float = PAD) -> list[int]:
    x1, y1, x2, y2 = [float(v) for v in xyxy[:4]]
    side = max(x2 - x1, y2 - y1) * (1.0 + 2.0 * pad)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    nx1 = max(0, int(math.floor(cx - 0.5 * side)))
    ny1 = max(0, int(math.floor(cy - 0.5 * side)))
    nx2 = min(width, int(math.ceil(cx + 0.5 * side)))
    ny2 = min(height, int(math.ceil(cy + 0.5 * side)))
    if nx2 <= nx1 or ny2 <= ny1:
        raise ValueError(f"Invalid expanded box {[nx1, ny1, nx2, ny2]}")
    return [nx1, ny1, nx2, ny2]


def square_letterbox(img: Image.Image, target: int = REF_SIZE, fill=(128, 128, 128)) -> Image.Image:
    w, h = img.size
    scale = target / float(max(w, h))
    nw = max(1, min(target, int(round(w * scale))))
    nh = max(1, min(target, int(round(h * scale))))
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target, target), fill)
    canvas.paste(resized, ((target - nw) // 2, (target - nh) // 2))
    return canvas


def main(exp_dir: Path) -> None:
    scenes_meta = json.loads((exp_dir / "data" / "scenes.json").read_text(encoding="utf-8"))

    from kandinsky_image_sr import KandinskyImageSRPipeline

    t0 = time.perf_counter()
    pipe = KandinskyImageSRPipeline.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16).to("cuda")
    print(f"Loaded Kandinsky-ImageSR-2.0 in {time.perf_counter() - t0:.1f}s", flush=True)

    sr_manifest = {
        "model_dir": str(MODEL_DIR),
        "upscale_factor": UPSCALE_FACTOR,
        "creativity": CREATIVITY,
        "pad": PAD,
        "ref_size": REF_SIZE,
        "scenes": {},
    }

    for scene_name, info in scenes_meta["scenes"].items():
        raw_src = Path(info["raw_source_path"])
        sc_dir = exp_dir / "input" / scene_name
        with Image.open(raw_src) as im:
            orig = im.convert("RGB")
        w, h = orig.size
        faces_out = []
        for idx, role in enumerate(("A", "B")):
            box = info["raw_source_faces_lr"][idx]["box"]
            ex = expand_box(box, w, h, pad=PAD)
            crop = orig.crop(tuple(ex))
            crop_p = sc_dir / f"{role}_face_crop_raw.png"
            crop.save(crop_p)

            t1 = time.perf_counter()
            with torch.inference_mode():
                sr_img = pipe(
                    crop,
                    upscale_factor=UPSCALE_FACTOR,
                    creativity=CREATIVITY,
                ).images[0].convert("RGB")
            dt = time.perf_counter() - t1

            sr_raw_p = sc_dir / f"{role}_face_sr_x2_c0.png"
            sr_img.save(sr_raw_p)

            sr_256 = square_letterbox(sr_img, target=REF_SIZE)
            sr_256_p = sc_dir / f"{role}_face_sr256.png"
            sr_256.save(sr_256_p)

            faces_out.append({
                "role": role,
                "person_index": idx,
                "expanded_box": ex,
                "crop_size": list(crop.size),
                "sr_size": list(sr_img.size),
                "crop_path": str(crop_p),
                "sr_raw_path": str(sr_raw_p),
                "sr_raw_sha256": sha256_file(sr_raw_p),
                "sr_256_path": str(sr_256_p),
                "sr_256_sha256": sha256_file(sr_256_p),
                "seconds": round(dt, 2),
            })
            print(f"{scene_name} {role}: crop={crop.size} -> sr={sr_img.size} ({dt:.1f}s)", flush=True)
        sr_manifest["scenes"][scene_name] = faces_out

    out_p = exp_dir / "data" / "sr_manifest.json"
    out_p.write_text(json.dumps(sr_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_p}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
