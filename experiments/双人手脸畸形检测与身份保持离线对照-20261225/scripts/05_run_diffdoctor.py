#!/usr/bin/env python3
"""Run DiffDoctor (SegFormer mit-b5 artifact heatmap detector) on strictly anonymous full images.

Follows locked ali-vilab/DiffDoctor@8332a2207c9d331686c7cb2175a3903cae7db626 ad_inference.py:
- Loads nvidia/mit-b5 SegFormer backbone + ad_pytorch_model.bin (out_channels=1).
- Resizes input to 512x512 per official preprocessing (recording orig_wh & model_input_wh=[512,512]).
- Saves raw float16 probability maps in heatmaps/<anon_id>.npy for exact ROI inverse-mapping & evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import transformers
from torchvision import transforms
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_completed_ids(jsonl_path: Path) -> set[str]:
    done: set[str] = set()
    if not jsonl_path.is_file():
        return done
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                obj = json.loads(line)
                if "anon_id" in obj:
                    done.add(obj["anon_id"])
    return done


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm-name", default="6_异常热图_DiffDoctor")
    parser.add_argument("--mit-b5-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    hm_dir = args.out_dir / "heatmaps"
    hm_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.out_dir / "predictions.jsonl"
    meta_path = args.out_dir / "run_meta.json"

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    items = manifest["items"]
    if args.limit > 0:
        items = items[: args.limit]

    done_ids = load_completed_ids(results_path)
    pending = [x for x in items if x["anon_id"] not in done_ids]
    print(f"[{args.arm_name}] Total={len(items)} Completed={len(done_ids)} Pending={len(pending)}", flush=True)
    if not pending:
        return

    torch.cuda.reset_peak_memory_stats()
    t_load0 = time.perf_counter()
    preprocessor = SegformerImageProcessor.from_pretrained(str(args.mit_b5_dir), local_files_only=True)
    model = SegformerForSemanticSegmentation.from_pretrained(str(args.mit_b5_dir), local_files_only=True)
    model.decode_head.classifier = nn.Conv2d(model.decode_head.classifier.in_channels, 1, kernel_size=1)
    state = torch.load(str(args.checkpoint), map_location="cpu")
    model.load_state_dict(state, strict=True)
    model.to("cuda:0").eval()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - t_load0
    print(f"[{args.arm_name}] Loaded in {load_seconds:.2f}s on {torch.cuda.get_device_name(0)}", flush=True)

    run_started = time.perf_counter()
    to_tensor = transforms.ToTensor()

    with torch.inference_mode(), results_path.open("a", encoding="utf-8") as out_f:
        for idx, row in enumerate(pending, 1):
            t0 = time.perf_counter()
            img_bgr = cv2.imread(row["png_path"])
            if img_bgr is None:
                raise RuntimeError(f"cv2.imread failed: {row['png_path']}")
            orig_h, orig_w = img_bgr.shape[:2]
            resized = cv2.resize(img_bgr, (512, 512))
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            tensor = to_tensor(rgb)
            processed = preprocessor(tensor, return_tensors="pt", do_rescale=False)["pixel_values"].to("cuda:0")
            logits = model(processed).logits
            up = nn.functional.interpolate(logits, size=processed.shape[-2:], mode="bilinear", align_corners=False)
            prob = torch.sigmoid(up)[0, 0].float().cpu().numpy()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0

            hm_path = hm_dir / f"{row['anon_id']}.npy"
            np.save(hm_path, prob.astype(np.float16))

            rec = {
                "anon_id": row["anon_id"],
                "stage": row["stage"],
                "arm_name": args.arm_name,
                "input_format": "png",
                "input_sha256": row["png_sha256"],
                "orig_wh": [int(orig_w), int(orig_h)],
                "model_input_wh": [512, 512],
                "heatmap_path": str(hm_path),
                "heatmap_shape": [int(prob.shape[0]), int(prob.shape[1])],
                "elapsed_s": round(elapsed, 4),
                "stats": {
                    "mean": round(float(prob.mean()), 6),
                    "max": round(float(prob.max()), 6),
                    "p95": round(float(np.percentile(prob, 95)), 6),
                    "p99": round(float(np.percentile(prob, 99)), 6),
                    "frac_ge_03": round(float((prob >= 0.3).mean()), 6),
                    "frac_ge_05": round(float((prob >= 0.5).mean()), 6),
                    "frac_ge_07": round(float((prob >= 0.7).mean()), 6),
                },
                "parse_error": None,
            }
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if idx % 16 == 0 or idx == len(pending):
                out_f.flush()
                print(f"[{args.arm_name}] {idx}/{len(pending)} done | peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)

    meta = {
        "arm_name": args.arm_name,
        "mit_b5_dir": str(args.mit_b5_dir),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "manifest": str(args.manifest),
        "manifest_sha256": sha256_file(args.manifest),
        "script_sha256": sha256_file(Path(__file__)),
        "decoder": f"cv2 {cv2.__version__} resize(512,512) BGR->RGB",
        "model_input_wh": [512, 512],
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "gpu_name": torch.cuda.get_device_name(0),
        "load_seconds": round(load_seconds, 3),
        "batch_run_seconds": round(time.perf_counter() - run_started, 3),
        "items_processed_this_run": len(pending),
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[{args.arm_name}] Finished! peak_vram={meta['peak_vram_gb']}GB", flush=True)


if __name__ == "__main__":
    main()
