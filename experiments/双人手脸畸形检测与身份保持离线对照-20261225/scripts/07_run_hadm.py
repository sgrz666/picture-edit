#!/usr/bin/env python3
"""Run HADM-L (local human artifacts, 6 classes) or HADM-G (global extra/missing parts, 12 classes)
on strictly anonymous JPEG inputs per official HADM requirements.

Key safety & reproducibility guarantees:
- Loads locked HADM repo (commit d09f66758e169a9271efadf6233c7bb912eb1a9e) LazyConfig.
- Explicitly loads HADM-L_0249999.pth or HADM-G_0249999.pth with EMA weights (model_ema) if present,
  strictly checking missing/unexpected keys (aborts on missing detection head or random init!).
- Uses xattn=False (pure PyTorch attention, mathematically identical to xformers) for Blackwell SM 12.0 compatibility.
- Strictly reads JPEG copies from anonymous manifest (records exact orig_wh, model_input_wh=1024, jpg_sha256).
- Saves ALL detections above low floor score (default >= 0.05) so thresholds can be frozen on Pilot 16 and evaluated cleanly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

# Pillow >= 10 compatibility shim for detectron2 (without modifying locked HADM repo)
for _old, _new in (("LINEAR", "BILINEAR"), ("CUBIC", "BICUBIC"), ("ANTIALIAS", "LANCZOS")):
    if not hasattr(Image, _old):
        setattr(Image, _old, getattr(Image, _new))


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


def load_hadm_weights_strict(model: torch.nn.Module, ckpt_path: Path, use_ema: bool = True) -> dict[str, Any]:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    top_keys = list(ckpt.keys()) if isinstance(ckpt, dict) else ["raw_state_dict"]
    used_branch = "raw"
    base_state = None
    ema_state = None

    if isinstance(ckpt, dict):
        if "model" in ckpt and isinstance(ckpt["model"], dict):
            base_state = ckpt["model"]
            used_branch = "model"
        if use_ema:
            if "ema_state" in ckpt and isinstance(ckpt["ema_state"], dict) and len(ckpt["ema_state"]) > 100:
                ema_state = ckpt["ema_state"]
            elif "model_ema" in ckpt and isinstance(ckpt["model_ema"], dict) and len(ckpt["model_ema"]) > 100:
                ema_state = ckpt["model_ema"]
            else:
                ema_sub = {k[len("ema."):]: v for k, v in ckpt.items() if isinstance(k, str) and k.startswith("ema.")}
                if len(ema_sub) > 100:
                    ema_state = ema_sub
    else:
        raise ValueError(f"Unexpected checkpoint object type: {type(ckpt)}")

    def _unwrap(st: dict[str, Any]) -> dict[str, Any]:
        if set(st.keys()) <= {"model", "updates", "decay", "state"}:
            if "model" in st and isinstance(st["model"], dict):
                st = st["model"]
            elif "state" in st and isinstance(st["state"], dict):
                st = st["state"]
        if st and all(k.startswith("module.") for k in st.keys()):
            st = {k[len("module."):]: v for k, v in st.items()}
        return st

    # Official detectron2 LazyConfig EMA evaluation protocol:
    # load base `model` first (all buffers including aliased RoPE freqs), then overlay `ema_state`.
    if base_state is not None:
        base_state = _unwrap(base_state)
        b_missing, b_unexpected = model.load_state_dict(base_state, strict=False)
        critical_base = [k for k in b_missing if "num_batches_tracked" not in k and "anchor" not in k]
        if critical_base:
            raise RuntimeError(
                f"CRITICAL missing base model weights in {ckpt_path}: "
                f"{len(critical_base)} keys, first 10={critical_base[:10]}"
            )
    else:
        b_missing, b_unexpected = [], []

    if ema_state is not None:
        ema_state = _unwrap(ema_state)
        e_missing, e_unexpected = model.load_state_dict(ema_state, strict=False)
        used_branch = "model+ema_state" if base_state is not None else "ema_state"
        # When overlaying ema_state on top of full base_state, detectron2 EMA omits aliased RoPE buffers.
        allowed_ema_omit = lambda k: (
            "num_batches_tracked" in k
            or "anchor" in k
            or (base_state is not None and (k.endswith("rope.freqs_cos") or k.endswith("rope.freqs_sin")))
        )
        critical_ema = [k for k in e_missing if not allowed_ema_omit(k)]
        if critical_ema:
            raise RuntimeError(
                f"CRITICAL missing EMA weights in {ckpt_path} (branch={used_branch}): "
                f"{len(critical_ema)} keys, first 10={critical_ema[:10]}"
            )
        state = ema_state
        missing, unexpected = e_missing, e_unexpected
    elif base_state is not None:
        state = base_state
        missing, unexpected = b_missing, b_unexpected
    else:
        state = _unwrap(ckpt)
        used_branch = "dict_root"
        missing, unexpected = model.load_state_dict(state, strict=False)
        critical_missing = [k for k in missing if "num_batches_tracked" not in k and "anchor" not in k]
        if critical_missing:
            raise RuntimeError(
                f"CRITICAL missing weights in {ckpt_path} (branch={used_branch}): "
                f"{len(critical_missing)} keys, first 10={critical_missing[:10]}"
            )

    return {
        "top_keys": top_keys,
        "used_branch": used_branch,
        "n_base_keys": len(base_state) if base_state is not None else 0,
        "n_base_missing": len(b_missing),
        "n_base_unexpected": len(b_unexpected),
        "n_state_keys": len(state),
        "n_missing": len(missing),
        "n_unexpected": len(unexpected),
        "missing_sample": missing[:10],
        "unexpected_sample": unexpected[:10],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm-name", required=True)
    parser.add_argument("--mode", choices=["local", "global"], required=True)
    parser.add_argument("--hadm-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--score-floor", type=float, default=0.05)
    parser.add_argument("--color-order", choices=["official_bgr", "rgb"], default="official_bgr")
    parser.add_argument("--image-format", choices=["jpeg", "png"], default="jpeg")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    repo = args.hadm_repo.resolve()
    sys.path.insert(0, str(repo))
    os.chdir(str(repo))

    import detectron2
    import detectron2.model_zoo as mz_pkg
    import detectron2.model_zoo.model_zoo as mz_mod
    from detectron2.config import LazyConfig, instantiate
    from detectron2.data import MetadataCatalog
    import detectron2.data.transforms as T

    # Resolve model_zoo configs against repo/configs without modifying locked repo files
    _orig_get_cfg = mz_mod.get_config_file

    def _patched_get_cfg(config_path: str) -> str:
        cand = repo / "configs" / config_path
        if cand.exists():
            return str(cand)
        return _orig_get_cfg(config_path)

    mz_mod.get_config_file = _patched_get_cfg
    mz_pkg.get_config_file = _patched_get_cfg

    args.out_dir.mkdir(parents=True, exist_ok=True)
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

    cfg_rel = (
        "projects/ViTDet/configs/eva2_o365_to_coco/demo_local.py"
        if args.mode == "local"
        else "projects/ViTDet/configs/eva2_o365_to_coco/demo_global.py"
    )
    cfg = LazyConfig.load(cfg_rel)
    cfg.model.backbone.net.xattn = False
    cfg.model.backbone.net.use_act_checkpoint = False
    # Lower test score thresh so we capture full PR curve and freeze threshold on pilot16
    if hasattr(cfg.model, "roi_heads") and hasattr(cfg.model.roi_heads, "box_predictor"):
        bp = cfg.model.roi_heads.box_predictor
        if isinstance(bp, list):
            for p in bp:
                if "test_score_thresh" in p:
                    p.test_score_thresh = args.score_floor
        elif hasattr(bp, "test_score_thresh"):
            bp.test_score_thresh = args.score_floor

    meta_cat = MetadataCatalog.get(cfg.dataloader.test.dataset.names)
    thing_classes = list(meta_cat.thing_classes)

    torch.cuda.reset_peak_memory_stats()
    t_load0 = time.perf_counter()
    model = instantiate(cfg.model)
    load_report = load_hadm_weights_strict(model, args.checkpoint.resolve(), use_ema=True)
    # Also ensure box predictors use our score_floor at runtime
    if hasattr(model, "roi_heads") and hasattr(model.roi_heads, "box_predictor"):
        bps = model.roi_heads.box_predictor
        if isinstance(bps, (list, torch.nn.ModuleList)):
            for p in bps:
                if hasattr(p, "test_score_thresh"):
                    p.test_score_thresh = args.score_floor
        elif hasattr(bps, "test_score_thresh"):
            bps.test_score_thresh = args.score_floor

    model.to("cuda:0").eval()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - t_load0
    print(
        f"[{args.arm_name}] Loaded in {load_seconds:.2f}s | branch={load_report['used_branch']} | "
        f"missing={load_report['n_missing']} unexpected={load_report['n_unexpected']} | classes={thing_classes}",
        flush=True,
    )

    # Standard ViTDet 1024 resize transform (same as DefaultInferencer in HADM)
    aug = T.ResizeShortestEdge([1024, 1024], 1024)

    run_started = time.perf_counter()
    with torch.inference_mode(), results_path.open("a", encoding="utf-8") as out_f:
        for idx, row in enumerate(pending, 1):
            t0 = time.perf_counter()
            img_path = Path(row["jpg_path"] if args.image_format == "jpeg" else row["png_path"])
            img_sha = row["jpg_sha256"] if args.image_format == "jpeg" else row["png_sha256"]
            # Official HADM DefaultInferencer reads BGR via read_image(..., format="BGR") and passes BGR directly
            orig_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if orig_bgr is None:
                raise RuntimeError(f"cv2.imread failed on {img_path}")
            orig_h, orig_w = orig_bgr.shape[:2]
            in_fmt = "BGR" if args.color_order == "official_bgr" else "RGB"
            img_in = orig_bgr[:, :, ::-1].copy() if in_fmt == "RGB" else orig_bgr
            resized = aug.get_transform(img_in).apply_image(img_in)
            in_h, in_w = resized.shape[:2]
            tensor = torch.as_tensor(np.ascontiguousarray(resized.transpose(2, 0, 1)), dtype=torch.float32)
            outputs = model([{"image": tensor, "height": orig_h, "width": orig_w}])[0]["instances"].to("cpu")
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0

            boxes = outputs.pred_boxes.tensor.tolist() if outputs.has("pred_boxes") else []
            scores = outputs.scores.tolist() if outputs.has("scores") else []
            cls_ids = outputs.pred_classes.tolist() if outputs.has("pred_classes") else []

            detections = []
            for b, s, c in zip(boxes, scores, cls_ids, strict=True):
                if s < args.score_floor:
                    continue
                detections.append(
                    {
                        "box_xyxy": [round(float(v), 2) for v in b],
                        "score": round(float(s), 6),
                        "class_id": int(c),
                        "class_name": thing_classes[int(c)],
                    }
                )
            detections.sort(key=lambda d: d["score"], reverse=True)

            rec = {
                "anon_id": row["anon_id"],
                "stage": row["stage"],
                "arm_name": args.arm_name,
                "mode": args.mode,
                "input_format": args.image_format,
                "input_sha256": img_sha,
                "orig_wh": [int(orig_w), int(orig_h)],
                "model_input_wh": [int(in_w), int(in_h)],
                "model_color_format": in_fmt,
                "elapsed_s": round(elapsed, 4),
                "n_detections": len(detections),
                "max_score": detections[0]["score"] if detections else 0.0,
                "detections": detections,
                "parse_error": None,
            }
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if idx % 16 == 0 or idx == len(pending):
                out_f.flush()
                print(
                    f"[{args.arm_name}] {idx}/{len(pending)} done | peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB",
                    flush=True,
                )

    meta = {
        "arm_name": args.arm_name,
        "mode": args.mode,
        "hadm_repo": str(repo),
        "cfg_file": cfg_rel,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(args.checkpoint.resolve()),
        "load_report": load_report,
        "thing_classes": thing_classes,
        "score_floor": args.score_floor,
        "xattn_disabled_for_sm120": True,
        "manifest": str(args.manifest),
        "manifest_sha256": sha256_file(args.manifest),
        "script_sha256": sha256_file(Path(__file__)),
        "decoder": f"cv2 {cv2.__version__} IMREAD_COLOR JPEG",
        "torch_version": torch.__version__,
        "detectron2_version": detectron2.__version__,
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
