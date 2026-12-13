#!/usr/bin/env python3
"""Kandinsky ImageSR 2.0 单图超分：×2, creativity=8。"""
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image

SRC = sys.argv[1]
DST = sys.argv[2]
SCALE = int(sys.argv[3]) if len(sys.argv) > 3 else 2
CREATIVITY = int(sys.argv[4]) if len(sys.argv) > 4 else 8

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("ISR_MODEL_PATH", "/data/shangguanrz/models/Kandinsky-ImageSR-2.0")

from kandinsky_image_sr import KandinskyImageSRPipeline

MODEL_DIR = os.environ["ISR_MODEL_PATH"]
print(f"[sr] model={MODEL_DIR} scale={SCALE} creativity={CREATIVITY}", flush=True)

t0 = time.time()
pipe = KandinskyImageSRPipeline.from_pretrained(
    MODEL_DIR, dtype=torch.bfloat16, local_files_only=True
).to("cuda")
print(f"[sr] model loaded in {time.time()-t0:.1f}s; upscale_factors={pipe.upscale_factors}", flush=True)

img = Image.open(SRC).convert("RGB")
print(f"[sr] input size={img.size}", flush=True)

t1 = time.time()
out = pipe(img, upscale_factor=SCALE, creativity=CREATIVITY).images[0]
Path(DST).parent.mkdir(parents=True, exist_ok=True)
out.save(DST)
print(f"[sr] done in {time.time()-t1:.1f}s; output size={out.size} -> {DST}", flush=True)
