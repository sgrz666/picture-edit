"""Stage 1b (qwen21 env, GPU): Extract SR GlintR100 FaceID features and encode 2-Ref & 4-Ref-FaceSR Qwen conditions."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from src.pose_control.native_faceid.encoder import FrozenMultiLevelFaceIDEncoder
from src.pose_control.qwen21_full.native_v5 import conditioning as v5_cond
from src.pose_control.qwen21_full.native_v6 import conditioning as v6_cond
from src.pose_control.qwen21_full.native_v6 import pose_layout as v6_layout

ANTELOPE_DIR = Path("/data/shangguanrz/pic-edit-models/repo-models/antelopev2")
QWEN_MODEL_DIR = Path("/data/shangguanrz/pic-edit-models/Qwen-Image-2.1")

PROMPT_2REF = (
    "Edit the two people in <image1> to match the shared pose in <image2>. "
    "Preserve each person's identity, clothing and the background of <image1>."
)
PROMPT_4REF_SR = (
    "Edit the two people in <image1> to match the shared pose in <image2>. "
    "Preserve the exact facial identity and fine facial features of the person on the left in <image1> "
    "using the close-up face <image3>, and preserve the exact facial identity and fine facial features "
    "of the person on the right in <image1> using the close-up face <image4>. "
    "Preserve each person's clothing and the background of <image1>."
)


def register_dual_4ref_faces() -> None:
    roles = ("source", "combined_pose", "source_face", "source_face")
    v5_cond.ROLES["dual_4ref_faces"] = roles
    if roles not in v6_layout.REFERENCE_ROLE_LAYOUTS:
        v6_layout.REFERENCE_ROLE_LAYOUTS = (*v6_layout.REFERENCE_ROLE_LAYOUTS, roles)


def lap_var(aligned_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def extract_single_sr_face(enc: FrozenMultiLevelFaceIDEncoder, sr_path: Path):
    with Image.open(sr_path) as im:
        sr_rgb = np.asarray(im.convert("RGB"))
    sh, sw = sr_rgb.shape[:2]
    pad_x = max(24, int(round(sw * 0.25)))
    pad_y = max(24, int(round(sh * 0.25)))
    padded_rgb = cv2.copyMakeBorder(
        sr_rgb, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=(128, 128, 128)
    )
    dets = enc.detect_faces(padded_rgb)
    if not dets:
        raise RuntimeError(f"SCRFD failed on SR face {sr_path}")
    cx0, cy0 = padded_rgb.shape[1] * 0.5, padded_rgb.shape[0] * 0.5
    chosen = max(
        dets,
        key=lambda d: float(d["score"])
        - 0.15
        * (
            abs(0.5 * (d["box"][0] + d["box"][2]) - cx0) / max(sw, 1)
            + abs(0.5 * (d["box"][1] + d["box"][3]) - cy0) / max(sh, 1)
        ),
    )
    bgr = padded_rgb[:, :, ::-1].copy()
    aligned = enc.face_align.norm_crop(bgr, landmark=chosen["landmarks5"], image_size=112)
    g_vec, l_feat = enc.encode_aligned_bgr(aligned)
    return {
        "global_id": torch.from_numpy(np.asarray(g_vec, dtype=np.float32)),
        "local_features": torch.from_numpy(np.asarray(l_feat, dtype=np.float32)),
        "valid": True,
        "quality": float(chosen["score"]),
        "sharpness": lap_var(aligned),
    }


def extract_orig_canvas_faces(enc: FrozenMultiLevelFaceIDEncoder, src_canvas: Path, faces_lr: list[dict]):
    bgr = cv2.imread(str(src_canvas))
    out = []
    for f in faces_lr:
        lm = np.asarray(f["landmarks5"], dtype=np.float32)
        aligned = enc.face_align.norm_crop(bgr, landmark=lm, image_size=112)
        g_vec, _ = enc.encode_aligned_bgr(aligned)
        v = np.asarray(g_vec, dtype=np.float32)
        v = v / max(float(np.linalg.norm(v)), 1e-8)
        out.append((v, lap_var(aligned)))
    return out


@torch.no_grad()
def encode_custom_pair(
    pipe,
    *,
    profile: str,
    prompt_text: str,
    images: list[Image.Image],
    reference_roles: list[str],
    reference_canvas_ids: list[str],
    target_canvas_id: str,
    target_token_hw: tuple[int, int],
) -> dict:
    device = next(pipe.text_encoder.parameters()).device
    embeds, mask, image_mask = pipe.encode_prompt(prompt_text, image=images, device=device)
    if mask is None:
        mask = torch.ones(embeds.shape[:2], device=device, dtype=torch.bool)
    vae_device = next(pipe.vae.parameters()).device

    def encode_img(im: Image.Image) -> torch.Tensor:
        val = pipe.image_processor.preprocess(im.convert("RGBA"), width=im.width, height=im.height)
        val = val.unsqueeze(2).to(device=vae_device, dtype=pipe.vae.dtype)
        lat = pipe._encode_vae_image(val, torch.Generator(device=vae_device).manual_seed(0))
        return lat.flatten(3).squeeze(2).transpose(1, 2).cpu().contiguous()

    refs = [encode_img(im) for im in images]
    th, tw = target_token_hw
    grids = [(im.height // 16, im.width // 16) for im in images]
    pair = {
        "qwen_condition_profile": profile,
        "reference_latents": torch.cat(refs, dim=1),
        "reference_token_hws": grids,
        "reference_roles": list(reference_roles),
        "reference_canvas_ids": list(reference_canvas_ids),
        "target_canvas_id": target_canvas_id,
        "source_latent": refs[0],
        "source_token_hw": tuple(grids[0]),
        "target_token_hw": (th, tw),
        "prompt_embeds": embeds.cpu().contiguous(),
        "prompt_mask": mask.cpu().bool(),
        "img_mask": torch.cat(
            (image_mask.cpu().bool(), torch.ones(1, th * tw // 4, dtype=torch.bool)), dim=1
        ),
        "prompt_sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
        "prompt_text": prompt_text,
    }
    v5_cond.validate_pair(pair)
    v6_cond.validate_pair(pair)
    return pair


def main(exp_dir: Path) -> None:
    register_dual_4ref_faces()
    data_dir = exp_dir / "data"
    scenes_meta = json.loads((data_dir / "scenes.json").read_text(encoding="utf-8"))
    sr_meta = json.loads((data_dir / "sr_manifest.json").read_text(encoding="utf-8"))

    # Part 1: Extract SR FaceID features (CPU)
    enc = FrozenMultiLevelFaceIDEncoder(
        ANTELOPE_DIR, providers=("CPUExecutionProvider",), quality_mode="detector_only"
    )
    fid_summary = {}
    for scene_name, info in scenes_meta["scenes"].items():
        orig_vecs = extract_orig_canvas_faces(
            enc, Path(info["src_canvas_path"]), info["canvas_source_faces_lr"]
        )
        sr_faces = sr_meta["scenes"][scene_name]
        per_person = []
        cos_mat = [[0.0, 0.0], [0.0, 0.0]]
        for idx in range(2):
            sr_p = Path(sr_faces[idx]["sr_raw_path"])
            feat = extract_single_sr_face(enc, sr_p)
            v = feat["global_id"].numpy()
            v = v / max(float(np.linalg.norm(v)), 1e-8)
            for j in range(2):
                cos_mat[idx][j] = float(np.dot(v, orig_vecs[j][0]))
            feat["rgb_sha256"] = sr_faces[idx]["sr_raw_sha256"]
            feat["orig_sharpness"] = orig_vecs[idx][1]
            feat["cos_to_orig_self"] = cos_mat[idx][idx]
            feat["cos_to_orig_other"] = cos_mat[idx][1 - idx]
            per_person.append(feat)
        assert cos_mat[0][0] > cos_mat[0][1] and cos_mat[1][1] > cos_mat[1][0], f"Person swap in {scene_name}: {cos_mat}"
        assert cos_mat[0][0] > 0.65 and cos_mat[1][1] > 0.65, f"Low SR->orig cosine in {scene_name}: {cos_mat}"
        pt_path = data_dir / f"sr_faceid_{scene_name}.pt"
        torch.save({"schema": "native_faceid_feature_cache_v2", "people": per_person, "cos_matrix": cos_mat}, pt_path)
        fid_summary[scene_name] = {
            "pt_path": str(pt_path),
            "cos_matrix": cos_mat,
            "orig_sharpness": [round(p["orig_sharpness"], 1) for p in per_person],
            "sr_sharpness": [round(p["sharpness"], 1) for p in per_person],
            "sr_det_quality": [round(p["quality"], 4) for p in per_person],
        }
        print(f"SR FaceID {scene_name}: cos_diag={[round(cos_mat[0][0],4), round(cos_mat[1][1],4)]}, sharp={fid_summary[scene_name]['orig_sharpness']}->{fid_summary[scene_name]['sr_sharpness']}", flush=True)

    (data_dir / "sr_faceid_summary.json").write_text(
        json.dumps(fid_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Part 2: Encode 2-Ref and 4-Ref-FaceSR Qwen conditions (text_encoder + VAE only, no transformer)
    from diffusers import QwenImage21Pipeline

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    pipe = QwenImage21Pipeline.from_pretrained(
        str(QWEN_MODEL_DIR),
        transformer=None,
        dtype=torch.bfloat16,
        local_files_only=True,
    )
    pipe.text_encoder.to(device).eval()
    pipe.vae.to(device).eval()
    print(f"Loaded Qwen text_encoder+VAE in {time.perf_counter() - t0:.1f}s", flush=True)

    cond_summary = {}
    for scene_name, info in scenes_meta["scenes"].items():
        sr_faces = sr_meta["scenes"][scene_name]
        src_im = Image.open(info["src_canvas_path"]).convert("RGB")
        pose_im = Image.open(info["pose_canvas_path"]).convert("RGB")
        fa_im = Image.open(sr_faces[0]["sr_256_path"]).convert("RGB")
        fb_im = Image.open(sr_faces[1]["sr_256_path"]).convert("RGB")
        th, tw = src_im.height // 16, src_im.width // 16

        pair_2ref = encode_custom_pair(
            pipe,
            profile="single_2ref",
            prompt_text=PROMPT_2REF,
            images=[src_im, pose_im],
            reference_roles=["source", "target_pose"],
            reference_canvas_ids=[info["source_canvas_id"], info["target_canvas_id"]],
            target_canvas_id=info["target_canvas_id"],
            target_token_hw=(th, tw),
        )
        p2 = data_dir / f"cond_2ref_{scene_name}.pt"
        torch.save(pair_2ref, p2)

        pair_4ref = encode_custom_pair(
            pipe,
            profile="dual_4ref_faces",
            prompt_text=PROMPT_4REF_SR,
            images=[src_im, pose_im, fa_im, fb_im],
            reference_roles=["source", "combined_pose", "source_face", "source_face"],
            reference_canvas_ids=[
                info["source_canvas_id"],
                info["target_canvas_id"],
                f"sr_face_a_256:{sr_faces[0]['sr_256_sha256'][:12]}",
                f"sr_face_b_256:{sr_faces[1]['sr_256_sha256'][:12]}",
            ],
            target_canvas_id=info["target_canvas_id"],
            target_token_hw=(th, tw),
        )
        p4 = data_dir / f"cond_4ref_sr_{scene_name}.pt"
        torch.save(pair_4ref, p4)
        cond_summary[scene_name] = {
            "cond_2ref": str(p2),
            "cond_4ref_sr": str(p4),
            "ref_tokens_2ref": int(pair_2ref["reference_latents"].shape[1]),
            "ref_tokens_4ref_sr": int(pair_4ref["reference_latents"].shape[1]),
        }
        print(f"Encoded conditions for {scene_name}: 2ref={cond_summary[scene_name]['ref_tokens_2ref']}t, 4ref_sr={cond_summary[scene_name]['ref_tokens_4ref_sr']}t", flush=True)

    (data_dir / "cond_summary.json").write_text(
        json.dumps(cond_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Stage 1b complete.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
