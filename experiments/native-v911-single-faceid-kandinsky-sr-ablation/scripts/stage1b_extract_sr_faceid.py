#!/usr/bin/env python3
"""Stage 1b: Extract GlintR100 Global+Penultimate FaceID cache from Kandinsky SR faces.

Run in qwen21 env:
  PYTHONPATH=/home/shangguanrz/project/pic-edit \
    /home/shangguanrz/nihaochen/envs/qwen21/bin/python stage1b_extract_sr_faceid.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pose_control.native_faceid.encoder import FrozenMultiLevelFaceIDEncoder

DEFAULT_OUT_DIR = Path(
    "/data/shangguanrz/pic-edit-experiments/one/native-v911-single-faceid-kandinsky-sr-ablation-20261208"
)
DEFAULT_ANTELOPE = Path("/data/shangguanrz/pic-edit-models/repo-models/antelopev2")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lap_var(aligned_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--antelope-dir", type=Path, default=DEFAULT_ANTELOPE)
    args = ap.parse_args()

    manifest = json.loads((args.out_dir / "sr_manifest.json").read_text(encoding="utf-8"))
    frames = manifest["frames"]
    fid_out_dir = args.out_dir / "faceid_sr_frames"
    fid_out_dir.mkdir(parents=True, exist_ok=True)

    enc = FrozenMultiLevelFaceIDEncoder(
        args.antelope_dir, providers=("CPUExecutionProvider",), quality_mode="detector_only"
    )

    cos_list = []
    orig_sharp_list = []
    sr_sharp_list = []
    fallback_count = 0
    summary_rows = {}

    for fid in sorted(frames.keys()):
        rec = frames[fid]
        sr_p = Path(rec["files"]["sr_face_x2_c0"]["path"])
        orig_fid = torch.load(rec["orig_faceid_pt"], map_location="cpu", weights_only=True)

        with Image.open(sr_p) as im:
            sr_rgb = np.asarray(im.convert("RGB"))
        sh, sw = sr_rgb.shape[:2]

        # Pad by 25% gray border so SCRFD reliably detects faces even near crop boundary
        pad_x = max(16, int(round(sw * 0.25)))
        pad_y = max(16, int(round(sh * 0.25)))
        padded_rgb = cv2.copyMakeBorder(
            sr_rgb, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=(128, 128, 128)
        )
        dets = enc.detect_faces(padded_rgb)
        chosen = None
        if dets:
            # Pick face closest to center with high score
            cx0, cy0 = padded_rgb.shape[1] * 0.5, padded_rgb.shape[0] * 0.5
            chosen = max(
                dets,
                key=lambda d: float(d["score"]) - 0.15 * (
                    abs(0.5 * (d["box"][0] + d["box"][2]) - cx0) / max(sw, 1)
                    + abs(0.5 * (d["box"][1] + d["box"][3]) - cy0) / max(sh, 1)
                ),
            )

        if chosen is None or float(chosen["score"]) < 0.20:
            # Fallback: detect on source_sr_pasteback full image (guaranteed same context)
            pb_p = Path(rec["files"]["source_sr_pasteback"]["path"])
            with Image.open(pb_p) as im:
                pb_rgb = np.asarray(im.convert("RGB"))
            dets2 = enc.detect_faces(pb_rgb)
            if not dets2:
                raise RuntimeError(f"SCRFD failed on both sr_face and pasteback for {fid}")
            ox1, oy1, ox2, oy2 = rec["detected_box_xyxy"]
            ocx, ocy = 0.5 * (ox1 + ox2), 0.5 * (oy1 + oy2)
            chosen = min(
                dets2,
                key=lambda d: abs(0.5 * (d["box"][0] + d["box"][2]) - ocx)
                + abs(0.5 * (d["box"][1] + d["box"][3]) - ocy),
            )
            bgr_for_align = pb_rgb[:, :, ::-1].copy()
            used_source = "pasteback_fallback"
            fallback_count += 1
        else:
            bgr_for_align = padded_rgb[:, :, ::-1].copy()
            used_source = "sr_face_crop"

        aligned = enc.face_align.norm_crop(bgr_for_align, landmark=chosen["landmarks5"], image_size=112)
        g_vec, l_feat = enc.encode_aligned_bgr(aligned)
        g_t = torch.from_numpy(np.asarray(g_vec, dtype=np.float32))
        l_t = torch.from_numpy(np.asarray(l_feat, dtype=np.float32))

        orig_g = orig_fid["global_id"].float()
        g_norm = g_t / (g_t.norm() + 1e-12)
        og_norm = orig_g / (orig_g.norm() + 1e-12)
        cos = float(torch.dot(g_norm, og_norm).item())
        sr_sharp = lap_var(aligned)
        orig_sharp = float(orig_fid["sharpness"])

        cos_list.append(cos)
        orig_sharp_list.append(orig_sharp)
        sr_sharp_list.append(sr_sharp)

        payload = {
            "schema": "native_faceid_feature_cache_v2",
            "frame_id": fid,
            "rgb_sha256": sha256_file(sr_p),
            "global_id": g_t,
            "local_features": l_t,
            "valid": True,
            "quality": float(chosen["score"]),
            "det_score": float(chosen["score"]),
            "sharpness": sr_sharp,
            "box": [float(v) for v in chosen["box"]],
            "sr_cos_vs_orig": round(cos, 5),
            "extract_source": used_source,
        }
        out_pt = fid_out_dir / f"{fid}.pt"
        tmp = out_pt.with_suffix(f".{os.getpid()}.tmp")
        torch.save(payload, tmp)
        os.replace(tmp, out_pt)

        summary_rows[fid] = {
            "pt_path": str(out_pt),
            "cos_vs_orig": round(cos, 4),
            "det_score": round(float(chosen["score"]), 4),
            "orig_sharpness": round(orig_sharp, 2),
            "sr_sharpness": round(sr_sharp, 2),
            "extract_source": used_source,
        }

    report = {
        "total_frames": len(summary_rows),
        "fallback_count": fallback_count,
        "glint_cos_sr_vs_orig": {
            "mean": round(statistics.mean(cos_list), 4),
            "median": round(statistics.median(cos_list), 4),
            "min": round(min(cos_list), 4),
            "max": round(max(cos_list), 4),
        },
        "sharpness_orig_mean": round(statistics.mean(orig_sharp_list), 2),
        "sharpness_sr_mean": round(statistics.mean(sr_sharp_list), 2),
        "per_frame": summary_rows,
    }
    (args.out_dir / "sr_faceid_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[stage1b DONE] {len(summary_rows)}/52 extracted (fallback={fallback_count}) | "
        f"Glint cos(SR, Orig) mean={report['glint_cos_sr_vs_orig']['mean']} "
        f"med={report['glint_cos_sr_vs_orig']['median']} min={report['glint_cos_sr_vs_orig']['min']} | "
        f"sharpness {report['sharpness_orig_mean']} -> {report['sharpness_sr_mean']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
