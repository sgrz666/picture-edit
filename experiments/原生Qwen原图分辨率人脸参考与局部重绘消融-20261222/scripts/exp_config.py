"""Shared configuration, locked sample registry, donor map, and face crop builders.

Experiment: 原生Qwen原图分辨率人脸参考与局部重绘消融-20261222
Strictly zero-Adapter for Group A & B; historical V2 diagnostic only in Group C.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path("/home/shangguanrz/project/pic-edit")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SERVER_EXP_ROOT = Path(
    "/data/shangguanrz/pic-edit-experiments/one/原生Qwen原图分辨率人脸参考与局部重绘消融-20261222"
)
UPSTREAM_HR_ROOT = Path(
    "/data/shangguanrz/pic-edit-experiments/one/原生Qwen高分辨率姿态编辑与人脸身份保持-20261221"
)
QWEN_MODEL_DIR = Path("/data/shangguanrz/pic-edit-models/Qwen-Image-2.1")
EXPECTED_QWEN_FP = "ee1727122c0e8f0533199fc284224de93dda7db5362c4485c4ff9be6e2adfaa5"

V2_CKPT_PATH = Path(
    "/data/shangguanrz/pic-edit-experiments/one/"
    "单人面部身份V2静态注入微调-20261219/20261219T1643Z/sft4000/update_04000.pt"
)
EXPECTED_V2_SHA = "32b9abca8ef5477074a1d3aae264fa69a9974244626826dda3f23561fc5712ff"
V2_TRAIN_V1_DIR = Path(
    "/data/shangguanrz/pic-edit-experiments/one/"
    "单人面部身份V2静态注入微调-20261219/20261219T1643Z/train_v1"
)
DATA_10K_DIR = Path(
    "/data/shangguanrz/pic-edit-experiments/one/native-v911-single-faceid-xhs-10k/data"
)

UNION_CKPT_PATH = Path(
    "/data/shangguanrz/pic-edit-experiments/one/qwen21_union_migration_v1/"
    "models/Qwen-Image-2.1-Fun-Controlnet-Union/Qwen-Image-2.1-Fun-Controlnet-Union.safetensors"
)
EXPECTED_UNION_SHA = "65d6b66d734da9e7ff5ef04e7db3a133553a52a3f29a7fcb3e9cce8fa21dcfcd"
VIDEOX_DIR = Path(
    "/data/shangguanrz/pic-edit-experiments/one/qwen21_union_migration_v1/source/VideoX-Fun"
)
UNION_ENV_PYTHON = Path(
    "/data/shangguanrz/pic-edit-experiments/one/qwen21_union_migration_v1/env/bin/python"
)

SDPOSE_PYTHON = Path(
    "/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python"
)
SDPOSE_MODEL_DIR = Path("/data/shangguanrz/models/SDpose/SDPose-Wholebody")
ANTELOPE_DIR = Path("/data/shangguanrz/pic-edit-models/repo-models/antelopev2")
W600K_PATH = Path("/data/shangguanrz/models/insightface/models/buffalo_l/w600k_r50.onnx")

# Stage 1 Pilot 8 pairs (exact list from Section 7 of task spec)
PILOT8_IDS = [
    "pair_079_6aaf5958",  # 极小脸但原生身份较好
    "pair_342_69e3542a",  # 极小脸身份漂移
    "pair_847_690c877b",  # 极小脸、模板化
    "pair_1122_6aa38162", # 红帽、笑容、牙齿与眼态
    "pair_845_6857cfaa",  # 小脸、大位移与分身风险
    "pair_228_6a61e37b",  # 鼻梁痣等个人特征
    "pair_293_6846b316",  # 表情变化与五官还原
    "pair_518_6acccb62",  # 大脸高质量正对照
]

PILOT8_NOTES = {
    "pair_079_6aaf5958": "极小脸但原生身份较好",
    "pair_342_69e3542a": "极小脸身份漂移",
    "pair_847_690c877b": "极小脸、模板化",
    "pair_1122_6aa38162": "红帽、笑容、牙齿与眼态",
    "pair_845_6857cfaa": "小脸、大位移与分身风险",
    "pair_228_6a61e37b": "鼻梁痣等个人特征",
    "pair_293_6846b316": "表情变化与五官还原",
    "pair_518_6acccb62": "大脸高质量正对照",
}

# Fixed distinct-identity donor bijection across val_16 (inherited from P0 manifest)
DONOR_MAP = {
    "pair_518_6acccb62": "pair_342_69e3542a",
    "pair_469_690609d1": "pair_1238_6ad4db27",
    "pair_1247_6ac6949b": "pair_845_6857cfaa",
    "pair_897_6911ecf8": "pair_1290_6789f52b",
    "pair_1290_6789f52b": "pair_897_6911ecf8",
    "pair_228_6a61e37b": "pair_079_6aaf5958",
    "pair_489_6a9956ea": "pair_847_690c877b",
    "pair_1238_6ad4db27": "pair_469_690609d1",
    "pair_293_6846b316": "pair_349_6aec48bf",
    "pair_1086_6833ee27": "pair_1122_6aa38162",
    "pair_349_6aec48bf": "pair_293_6846b316",
    "pair_079_6aaf5958": "pair_228_6a61e37b",
    "pair_1122_6aa38162": "pair_1086_6833ee27",
    "pair_845_6857cfaa": "pair_1247_6ac6949b",
    "pair_342_69e3542a": "pair_518_6acccb62",
    "pair_847_690c877b": "pair_489_6a9956ea",
}

PROMPT_A0_ORIG = (
    "Change the person's pose to match <image2>. "
    "Preserve the identity, face, clothing and background in <image1>."
)
PROMPT_A0_NEW = (
    "Change the person's pose to match <image2>. "
    "Image <image1> provides the person's identity, clothing, hairstyle, and background. "
    "Image <image2> provides the target body pose, head orientation, and hand posture. "
    "Strictly preserve the person's eye shape, nose structure, lip shape, face shape, and distinctive personal features from <image1>. "
    "Naturally adapt head angle and facial expression to match the target pose in <image2> while keeping authentic photographic realism."
)
PROMPT_3REF = (
    "Change the person's pose to match <image2>. "
    "Image <image1> provides the person's identity, clothing, hairstyle, and background. "
    "Image <image2> provides the target body pose, head orientation, and hand posture. "
    "Image <image3> is a facial detail reference of the person in <image1>; "
    "strictly preserve the person's eye shape, nose structure, lip shape, face shape, and distinctive personal features. "
    "Naturally adapt head angle and facial expression to match the target pose in <image2> while keeping authentic photographic realism."
)

GROUP_A_ARMS = [
    {"code": "A0",  "folder": "A0_原生原图基线",       "label": "A0: 原生原图基线 (旧Prompt, 复用)", "n_ref": 2, "ref3_mode": None,            "prompt": PROMPT_A0_ORIG, "reuse_upstream_d": True},
    {"code": "A0p", "folder": "A0p_原生原图新提示词",   "label": "A0p: 原生原图 + 新Prompt (2图对照)", "n_ref": 2, "ref3_mode": None,            "prompt": PROMPT_A0_NEW,  "reuse_upstream_d": False},
    {"code": "A1",  "folder": "A1_三图重复源图对照",    "label": "A1: 三图 Source原图重复对照",       "n_ref": 3, "ref3_mode": "source_dup",    "prompt": PROMPT_3REF,    "reuse_upstream_d": False},
    {"code": "A2",  "folder": "A2_三图紧裁人脸",       "label": "A2: 三图 紧裁人脸 (1.15x 原像素)",  "n_ref": 3, "ref3_mode": "tight_1.15x",   "prompt": PROMPT_3REF,    "reuse_upstream_d": False},
    {"code": "A3",  "folder": "A3_三图完整头部",       "label": "A3: 三图 完整头部 (1.8x 原像素)",   "n_ref": 3, "ref3_mode": "head_1.8x",     "prompt": PROMPT_3REF,    "reuse_upstream_d": False},
    {"code": "A4",  "folder": "A4_三图对齐人脸",       "label": "A4: 三图 五点对齐人脸 (256x256)",   "n_ref": 3, "ref3_mode": "aligned_256",   "prompt": PROMPT_3REF,    "reuse_upstream_d": False},
    {"code": "A5",  "folder": "A5_三图高清放大人脸",    "label": "A5: 三图 确定性放大紧裁人脸 (512)", "n_ref": 3, "ref3_mode": "upscaled_512",  "prompt": PROMPT_3REF,    "reuse_upstream_d": False},
    {"code": "A6",  "folder": "A6_三图他人人脸诊断",    "label": "A6: 三图 他人人脸 (诊断对照, 512)", "n_ref": 3, "ref3_mode": "donor_512",     "prompt": PROMPT_3REF,    "reuse_upstream_d": False},
]
GROUP_A_BY_CODE = {a["code"]: a for a in GROUP_A_ARMS}

GROUP_B_ARMS = [
    {"code": "B0", "folder": "B0_原生整图基线",           "label": "B0: 原生整图基线 (复用A0)"},
    {"code": "B1", "folder": "B1_局部插值放大缩回对照",    "label": "B1: 局部插值放大再缩回 (无生成)"},
    {"code": "B2", "folder": "B2_局部Qwen重绘无额外源脸",  "label": "B2: 局部Union重绘 (无额外Source Face)"},
    {"code": "B3", "folder": "B3_局部Qwen重绘加源脸",      "label": "B3: 局部Union重绘 + Source Face"},
    {"code": "B4", "folder": "B4_局部Qwen重绘加源脸与骨架", "label": "B4: 局部Union重绘 + Source Face + 局部骨架"},
    {"code": "B3n", "folder": "B3n_局部原生Qwen编辑加源脸", "label": "B3n: 局部原生Qwen多图编辑 + Source Face (无Union对照)"},
    {"code": "B5", "folder": "B5_最优参考加最优局部重绘",   "label": "B5: 第一组最优参考 + 最优局部重绘"},
]
GROUP_B_BY_CODE = {a["code"]: a for a in GROUP_B_ARMS}

GROUP_C_ARMS = [
    {"code": "C0", "folder": "C0_原生Qwen原图基线",       "label": "C0: 原生Qwen原图基线 (复用)",      "mode": "off",     "strength": 0.0, "layers": (3, 7, 11, 15, 19, 23, 27, 31)},
    {"code": "C1", "folder": "C1_V2正确ID原图",          "label": "C1: V2 正确ID (强度1.0 全层)",     "mode": "correct", "strength": 1.0, "layers": (3, 7, 11, 15, 19, 23, 27, 31)},
    {"code": "C2", "folder": "C2_V2他人ID原图",          "label": "C2: V2 他人ID (强度1.0 全层)",     "mode": "donor",   "strength": 1.0, "layers": (3, 7, 11, 15, 19, 23, 27, 31)},
    {"code": "C3", "folder": "C3_V2零身份输入原图",       "label": "C3: V2 零身份输入 (强度1.0 全层)", "mode": "zero",    "strength": 1.0, "layers": (3, 7, 11, 15, 19, 23, 27, 31)},
    {"code": "C4", "folder": "C4_V2仅深层注入原图",       "label": "C4: V2 正确ID 仅深层(27,31)",      "mode": "correct", "strength": 1.0, "layers": (27, 31)},
    {"code": "C5", "folder": "C5_V2降低强度0.30原图",     "label": "C5: V2 正确ID 降强度(0.30 全层)",  "mode": "correct", "strength": 0.3, "layers": (3, 7, 11, 15, 19, 23, 27, 31)},
    {"code": "C6", "folder": "C6_V2提高强度2.00原图",     "label": "C6: V2 正确ID 提强度(2.00 全层)",  "mode": "correct", "strength": 2.0, "layers": (3, 7, 11, 15, 19, 23, 27, 31)},
]
GROUP_C_BY_CODE = {a["code"]: a for a in GROUP_C_ARMS}


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def load_val16_specs() -> list[dict]:
    """Load locked val_16 specs from upstream high-res study, ordered with pilot8 first."""
    upstream_samples = json.loads((UPSTREAM_HR_ROOT / "data/samples.json").read_text(encoding="utf8"))["val_16"]
    by_id = {sp["pair_id"]: sp for sp in upstream_samples}
    ordered_ids = list(PILOT8_IDS) + [sp["pair_id"] for sp in upstream_samples if sp["pair_id"] not in PILOT8_IDS]
    out = []
    for pid in ordered_ids:
        sp = dict(by_id[pid])
        sp["is_pilot8"] = pid in PILOT8_IDS
        sp["pilot8_note"] = PILOT8_NOTES.get(pid, "")
        sp["donor_id"] = DONOR_MAP[pid]
        out.append(sp)
    return out


def crop_box_scaled(
    img_pil: Image.Image,
    bbox_xyxy: list[float],
    scale: float,
    shift_y_frac: float = 0.0,
) -> tuple[Image.Image, list[int]]:
    """Deterministic aspect-preserving box crop clamped inside image bounds."""
    w, h = img_pil.size
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2) + shift_y_frac * bh
    nw, nh = bw * scale, bh * scale
    nx1 = max(0, int(round(cx - 0.5 * nw)))
    ny1 = max(0, int(round(cy - 0.5 * nh)))
    nx2 = min(w, int(round(cx + 0.5 * nw)))
    ny2 = min(h, int(round(cy + 0.5 * nh)))
    if nx2 <= nx1 + 4:
        nx1, nx2 = max(0, int(x1)), min(w, int(x2) + 4)
    if ny2 <= ny1 + 4:
        ny1, ny2 = max(0, int(y1)), min(h, int(y2) + 4)
    return img_pil.crop((nx1, ny1, nx2, ny2)), [nx1, ny1, nx2, ny2]


def align_face_5pt_direct(img_pil: Image.Image, landmarks5: list[list[float]], size: int = 256) -> Image.Image:
    """Direct 5-point similarity alignment from raw full-res RGB to size x size (zero 112 bottleneck)."""
    src_pts = np.asarray(landmarks5, dtype=np.float32)
    arc_ref_112 = np.array(
        [
            [38.2946, 51.6963],
            [73.5318, 51.5014],
            [56.0252, 71.7366],
            [41.5493, 92.3655],
            [70.7299, 92.2041],
        ],
        dtype=np.float32,
    )
    dst_pts = arc_ref_112 * (float(size) / 112.0)
    m, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.LMEDS)
    if m is None:
        m = cv2.getAffineTransform(src_pts[:3], dst_pts[:3])
    rgb_np = np.asarray(img_pil.convert("RGB"))
    warped = cv2.warpAffine(
        rgb_np, m, (size, size), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101
    )
    return Image.fromarray(warped)


def pad_to_multiple32(img_pil: Image.Image, fill=(128, 128, 128), min_side: int = 256) -> tuple[Image.Image, dict]:
    """Pad right/bottom to multiple of 32 (and >= min_side to stay above Qwen3-VL min_pixels) without ANY pixel scaling."""
    w, h = img_pil.size
    pw = max(min_side, ((w + 31) // 32) * 32)
    ph = max(min_side, ((h + 31) // 32) * 32)
    canvas = Image.new("RGB", (pw, ph), fill)
    # Center the native-pixel crop inside the padded canvas without interpolation
    ox = (pw - w) // 2
    oy = (ph - h) // 2
    canvas.paste(img_pil, (ox, oy))
    return canvas, {
        "orig_wh": [w, h],
        "padded_wh": [pw, ph],
        "token_hw": [ph // 16, pw // 16],
        "valid_rect": [ox, oy, ox + w, oy + h],
        "min_side_floor": min_side,
    }


def deterministic_upscale_lanczos(img_pil: Image.Image, target_long_side: int = 512) -> tuple[Image.Image, dict]:
    """Deterministic Lanczos upscale keeping aspect ratio, rounded to multiple of 32 (zero gray bars, zero SR)."""
    w, h = img_pil.size
    if w >= h:
        new_w = target_long_side
        new_h = max(32, int(round((h * (target_long_side / float(w))) / 32.0)) * 32)
    else:
        new_h = target_long_side
        new_w = max(32, int(round((w * (target_long_side / float(h))) / 32.0)) * 32)
    up = img_pil.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)
    return up, {
        "crop_wh": [w, h],
        "upscaled_wh": [new_w, new_h],
        "scale_x": round(new_w / float(w), 4),
        "scale_y": round(new_h / float(h), 4),
        "method": "PIL.Image.Resampling.LANCZOS",
    }


def build_ref3_image(
    mode: str,
    sp: dict,
    donor_sp: dict,
    src_padded_pil: Image.Image,
) -> tuple[Image.Image, dict]:
    """Build exact 3rd reference image and full provenance metadata for Group A."""
    if mode == "source_dup":
        w, h = src_padded_pil.size
        return src_padded_pil, {
            "mode": mode,
            "source_pair_id": sp["pair_id"],
            "raw_face_wh": [
                round(sp["source_bbox_xyxy"][2] - sp["source_bbox_xyxy"][0], 2),
                round(sp["source_bbox_xyxy"][3] - sp["source_bbox_xyxy"][1], 2),
            ],
            "crop_wh": [sp["source_rgb"]["hw"][1], sp["source_rgb"]["hw"][0]],
            "model_input_wh": [w, h],
            "interpolation": "none",
        }

    target_sp = donor_sp if mode == "donor_512" else sp
    raw_src = Image.open(target_sp["source_rgb"]["path"]).convert("RGB")
    bbox = target_sp["source_bbox_xyxy"]
    lm5 = target_sp["source_landmarks5"]
    raw_fw = round(bbox[2] - bbox[0], 2)
    raw_fh = round(bbox[3] - bbox[1], 2)

    if mode == "tight_1.15x":
        crop, box = crop_box_scaled(raw_src, bbox, scale=1.15, shift_y_frac=0.0)
        padded, pmeta = pad_to_multiple32(crop, fill=(128, 128, 128))
        return padded, {
            "mode": mode,
            "source_pair_id": target_sp["pair_id"],
            "raw_face_wh": [raw_fw, raw_fh],
            "crop_box_xyxy": box,
            "crop_wh": [crop.width, crop.height],
            "model_input_wh": pmeta["padded_wh"],
            "interpolation": "none_native_pad32",
        }
    if mode == "head_1.8x":
        # Shift slightly upward (-0.12*bh) to include full hair/hat/ears/chin
        crop, box = crop_box_scaled(raw_src, bbox, scale=1.80, shift_y_frac=-0.12)
        padded, pmeta = pad_to_multiple32(crop, fill=(128, 128, 128))
        return padded, {
            "mode": mode,
            "source_pair_id": target_sp["pair_id"],
            "raw_face_wh": [raw_fw, raw_fh],
            "crop_box_xyxy": box,
            "crop_wh": [crop.width, crop.height],
            "model_input_wh": pmeta["padded_wh"],
            "interpolation": "none_native_pad32",
        }
    if mode == "aligned_256":
        aligned = align_face_5pt_direct(raw_src, lm5, size=256)
        return aligned, {
            "mode": mode,
            "source_pair_id": target_sp["pair_id"],
            "raw_face_wh": [raw_fw, raw_fh],
            "crop_wh": [256, 256],
            "model_input_wh": [256, 256],
            "interpolation": "5pt_similarity_warp_cubic_256",
        }
    if mode in ("upscaled_512", "donor_512"):
        crop, box = crop_box_scaled(raw_src, bbox, scale=1.15, shift_y_frac=0.0)
        up, umeta = deterministic_upscale_lanczos(crop, target_long_side=512)
        return up, {
            "mode": mode,
            "source_pair_id": target_sp["pair_id"],
            "raw_face_wh": [raw_fw, raw_fh],
            "crop_box_xyxy": box,
            "crop_wh": umeta["crop_wh"],
            "model_input_wh": umeta["upscaled_wh"],
            "upscale_meta": umeta,
            "interpolation": "deterministic_lanczos_512",
        }
    raise ValueError(f"Unknown ref3 mode: {mode}")
