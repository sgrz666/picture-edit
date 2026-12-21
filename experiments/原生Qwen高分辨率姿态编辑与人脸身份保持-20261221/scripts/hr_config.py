"""Configuration, sample registry, canvas contract plan, and model lock for native Qwen-Image-2.1 high-res study."""

from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path
import sys

# Paths on server
SERVER_EXP_ROOT = Path(
    "/data/shangguanrz/pic-edit-experiments/one/原生Qwen高分辨率姿态编辑与人脸身份保持-20261221"
)
QWEN_MODEL_DIR = Path("/data/shangguanrz/pic-edit-models/Qwen-Image-2.1")
EXPECTED_QWEN_FP = "ee1727122c0e8f0533199fc284224de93dda7db5362c4485c4ff9be6e2adfaa5"
DATA_10K_DIR = Path("/data/shangguanrz/pic-edit-experiments/one/native-v911-single-faceid-xhs-10k/data")
P0_MANIFEST_PATH = Path(
    "/data/shangguanrz/pic-edit-experiments/one/单人面部身份V3前置诊断与迁移审计-20261221/p0_20261221/manifest.json"
)
V2_SFT4000_VAL_NATIVE = Path(
    "/data/shangguanrz/pic-edit-experiments/one/单人面部身份V2静态注入微调-20261219/20261219T1643Z/sft4000/验证集/原生Qwen"
)
V2_SFT4000_TEST_NATIVE = Path(
    "/data/shangguanrz/pic-edit-experiments/one/单人面部身份V2静态注入微调-20261219/20261219T1643Z/sft4000/测试集/原生Qwen"
)
V2_TRAIN_V1_DIR = Path(
    "/data/shangguanrz/pic-edit-experiments/one/单人面部身份V2静态注入微调-20261219/20261219T1643Z/train_v1"
)
DS_ROOTS = [
    Path("/data/shangguanrz/datasets/xiaohongshu(single-rl)"),
    Path("/data/shangguanrz/datasets/xiaohongshu(single)"),
]
PROMPT_TEXT = (
    "Change the person's pose to match <image2>. "
    "Preserve the identity, face, clothing and background in <image1>."
)

PILOT4_IDS = [
    "pair_1122_6aa38162",  # Priority #1 (Stage 1 red beanie smiling girl)
    "pair_293_6846b316",
    "pair_349_6aec48bf",
    "pair_518_6acccb62",
]

SPECIAL6_IDS = [
    "pair_504_6a99518c",
    "pair_533_69e1f95c",
    "pair_625_683035f6",
    "pair_461_69cf2df4",
    "pair_416_69cf2df4",
    "pair_1223_6a8c1c0f",
]


@dataclass(frozen=True)
class ResArm:
    code: str          # "A".."F"
    folder: str        # Chinese folder name per Section 4
    label: str
    source_res: str    # "512" | "1024" | "1536" | "native"
    pose_res: str      # "512" | "1024" | "1536" | "native"
    output_res: str    # "512" | "1024" | "1536" | "native"

    def to_dict(self):
        return asdict(self)


ARMS = [
    ResArm("A", "1_输入512输出512", "A: 512→512 (历史原生基线)", "512", "512", "512"),
    ResArm("B", "2_原图输入输出512", "B: 原图Source→512输出", "native", "512", "512"),
    ResArm("C", "3_输入512原图输出", "C: 512 Source→原图输出", "512", "native", "native"),
    ResArm("D", "4_原图输入原图输出", "D: 原图→原图 (原生上限)", "native", "native", "native"),
    ResArm("E", "5_输入1024输出1024", "E: 1024→1024", "1024", "1024", "1024"),
    ResArm("F", "6_输入1536输出1536", "F: 1536→1536", "1536", "1536", "1536"),
]
ARM_BY_CODE = {a.code: a for a in ARMS}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_canvas(original_hw: tuple[int, int], mode: str):
    """Build canonical CanvasSpec without upscaling or aspect distortion.

    - 'native': native_pad(original_hw, pad_multiple=32, center=False)
    - '512': matches historical hia_training.canvas_for(original_hw, 512) bit-for-bit!
    - '1024' / '1536': if max(hw) <= long_side, falls back to native_pad(pad_multiple=32)
      so we never artificially upscale and F==D equivalence is exact; otherwise shrinks
      long edge to long_side, aspect-preserving, centered, padded to multiple of 32.
    """
    from src.data.canvas_contract import CanvasSpec, native_pad

    h, w = int(original_hw[0]), int(original_hw[1])
    if mode == "native":
        return native_pad((h, w), pad_multiple=32, center=False)
    long_side = int(mode)
    if long_side != 512 and max(h, w) <= long_side:
        return native_pad((h, w), pad_multiple=32, center=False)
    scale = min(1.0, long_side / max(h, w))
    resized = (max(1, round(h * scale)), max(1, round(w * scale)))
    canvas = (((resized[0] + 31) // 32) * 32, ((resized[1] + 31) // 32) * 32)
    offset = ((canvas[1] - resized[1]) // 2, (canvas[0] - resized[0]) // 2)
    return CanvasSpec((h, w), resized, canvas, offset, policy="aspect_preserving")


def locate_raw_skeleton(note_id: str, target_stem: str) -> Path:
    for dr in DS_ROOTS:
        p = dr / f"geometry/skeleton/sdpose_2d/{note_id}/{target_stem}_skeleton.png"
        if p.is_file():
            return p
    raise FileNotFoundError(f"Raw full-res SDPose skeleton not found for {note_id}/{target_stem}")


def load_all_sample_specs() -> tuple[list[dict], list[dict]]:
    """Return (val16_specs, special6_specs) with verified disk paths and native sizes."""
    from PIL import Image

    val_rows = {
        r["pair_id"]: r
        for r in [json.loads(l) for l in (DATA_10K_DIR / "val_40.jsonl").read_text(encoding="utf8").splitlines() if l.strip()]
    }
    test_rows = {
        r["pair_id"]: r
        for r in [json.loads(l) for l in (DATA_10K_DIR / "test_64.jsonl").read_text(encoding="utf8").splitlines() if l.strip()]
    }
    p0_manifest = json.loads(P0_MANIFEST_PATH.read_text(encoding="utf8"))
    val16_tags = {x["pair_id"]: x["tags"] for x in p0_manifest["val16"]}
    # Put pilot4 first so Stage 1 & Stage 2 run in exact priority order
    ordered_val16 = list(PILOT4_IDS) + [x["pair_id"] for x in p0_manifest["val16"] if x["pair_id"] not in PILOT4_IDS]
    frames = json.loads((DATA_10K_DIR / "frame_faceid_index.json").read_text(encoding="utf8"))

    def build_one(pid: str, row: dict, split_group: str, tags: list[str]) -> dict:
        v4 = json.loads(Path(row["v4_manifest"]["path"]).read_text(encoding="utf8"))
        cond = json.loads(Path(row["qwen_condition"]["path"]).read_text(encoding="utf8"))
        src_p = Path(v4["source_rgb"]["path"])
        tgt_p = Path(v4["target_rgb"]["path"])
        skel_raw_p = locate_raw_skeleton(row["note_id"], tgt_p.stem)
        guide_512_p = Path(cond["images"][1]["file"]["path"])

        with Image.open(src_p) as im:
            src_wh = im.size
        with Image.open(tgt_p) as im:
            tgt_wh = im.size
        with Image.open(skel_raw_p) as im:
            skel_wh = im.size
        assert skel_wh == tgt_wh, f"Raw skeleton size {skel_wh} != target size {tgt_wh} for {pid}"

        sf = frames[src_p.stem]
        tf = frames[tgt_p.stem]
        assert sf["rgb_sha256"] == v4["source_rgb"]["sha256"], f"Source SHA mismatch {pid}"
        assert tf["rgb_sha256"] == v4["target_rgb"]["sha256"], f"Target SHA mismatch {pid}"

        return {
            "pair_id": pid,
            "note_id": row["note_id"],
            "split_group": split_group,
            "is_pilot4": pid in PILOT4_IDS,
            "tags": tags,
            "source_rgb": {"path": str(src_p), "sha256": v4["source_rgb"]["sha256"], "hw": [src_wh[1], src_wh[0]]},
            "target_rgb": {"path": str(tgt_p), "sha256": v4["target_rgb"]["sha256"], "hw": [tgt_wh[1], tgt_wh[0]]},
            "raw_skeleton": {"path": str(skel_raw_p), "sha256": sha256_file(skel_raw_p), "hw": [skel_wh[1], skel_wh[0]]},
            "guide_512": {"path": str(guide_512_p), "sha256": cond["images"][1]["file"]["sha256"]},
            "qwen_cache_512": row["qwen_cache"],
            "v4_manifest": row["v4_manifest"],
            "source_landmarks5": sf["landmarks5"],
            "source_bbox_xyxy": sf.get("box") or sf.get("bbox_xyxy"),
            "target_landmarks5": tf["landmarks5"],
            "target_bbox_xyxy": tf.get("box") or tf.get("bbox_xyxy"),
            "prompt_text": cond["prompt"]["text"],
            "prompt_sha256": cond["prompt"]["sha256"],
        }

    val16_specs = [build_one(pid, val_rows[pid], "val_16", val16_tags[pid]) for pid in ordered_val16]
    spec6_tags = {
        "pair_504_6a99518c": ["眼镜", "历史失败"],
        "pair_533_69e1f95c": ["帽檐", "眼睛重影", "历史失败"],
        "pair_625_683035f6": ["大脸", "笑容", "历史失败"],
        "pair_461_69cf2df4": ["手遮脸", "历史失败"],
        "pair_416_69cf2df4": ["手遮嘴", "历史失败"],
        "pair_1223_6a8c1c0f": ["笑容", "眼形", "历史失败"],
    }
    special6_specs = [build_one(pid, test_rows[pid], "special_test6", spec6_tags[pid]) for pid in SPECIAL6_IDS]
    return val16_specs, special6_specs
