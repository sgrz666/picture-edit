#!/usr/bin/env python3
"""Prepare a synthetic SDPose calibration case and run one DeepSeek Judge pair."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gc
from io import BytesIO
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pose_control.qwen21_semantic_rl.config import assert_no_secrets, load_config, sha256_bytes, sha256_json


SCHEMA = "semantic_judge_smoke_assets_v1"
CANVAS = (512, 512)
SEED = 42
STEPS = 20
FACE_IOU_MIN = 0.10
GENERATOR = "vanilla_qwen_image_2_1_t2i"
SOURCE_PROMPT = (
    "A sharp photorealistic studio reference photo of one fictional adult woman, centered and looking at the camera. "
    "Waist-up framing shows the whole head and both hands at chest height on either side of her torso. "
    "Both open palms face the camera, with distinct relaxed fingers and visible wrists. "
    "Chestnut bob haircut, teal long-sleeved blouse, light gray seamless background, soft even lighting."
)
EDIT_PROMPT = "Match the upper-body pose guide and preserve the person's face, hair, clothing and background."
ASSETS = {"source": ("source.png", "synthetic_qwen_t2i"), "pose": ("pose.png", "pose_skeleton_render")}


class SmokeError(RuntimeError):
    """A calibration failure with an operator-facing message safe to report."""


def _absolute_path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise argparse.ArgumentTypeError("an absolute path is required")
    return path


def _write_json(path: Path, payload: dict) -> None:
    assert_no_secrets(payload, context=path.name)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _generate_source(cfg, device_name: str):
    import torch

    from src.pose_control.qwen21_semantic_rl.runtime import load_pipeline

    device = torch.device(device_name)
    if device.type != "cuda" or not torch.cuda.is_available() or cfg.rl.precision != "bf16":
        raise SmokeError("Source preparation requires CUDA and bf16 precision")
    pipe, base_sha, policy_version, _ = load_pipeline(cfg, device_name, train_lora=False)
    width, height = CANVAS
    try:
        # Explicit sigmas honor the step count even when the model registers a default grid.
        image = pipe(
            prompt=SOURCE_PROMPT, width=width, height=height, output_resolution=width,
            num_inference_steps=STEPS, sigmas=[index / STEPS for index in range(STEPS, 0, -1)],
            generator=torch.Generator(device=device).manual_seed(SEED), true_cfg_scale=1.0,
        ).images[0].convert("RGB")
        if image.size != CANVAS or pipe.num_timesteps != STEPS:
            raise SmokeError("Qwen output canvas or denoising step count differed from the fixture")
        generation = {
            "kind": GENERATOR, "base_manifest_sha256": base_sha, "policy_version": policy_version,
            "seed": SEED, "steps": STEPS, "precision": "bf16", "device": str(device),
            "prompt": SOURCE_PROMPT, "sigmas": pipe.scheduler.sigmas.detach().cpu().tolist(),
        }
        return image, generation
    finally:
        del pipe
        gc.collect()
        with torch.cuda.device(device):
            torch.cuda.empty_cache()


def _region_prior(points, visible, start: int, stop: int, *, min_joints: int, min_diagonal: float = 0) -> dict:
    width, height = CANVAS
    region = points[start:stop][visible[start:stop]]
    record = {
        "slots_half_open": [start, stop], "visible_joints": len(region), "diagonal_px": None,
        "bbox_px": None, "bbox_1000": None, "eligible": False,
    }
    if len(region) < 2:
        return record
    left, top = region.min(axis=0)
    right, bottom = region.max(axis=0)
    if left >= right or top >= bottom:
        return record
    diagonal = math.hypot(right - left, bottom - top)
    box = (math.floor(left), math.floor(top), min(width, math.floor(right) + 1), min(height, math.floor(bottom) + 1))
    record.update(
        diagonal_px=diagonal,
        bbox_px=list(box),
        bbox_1000=[box[0] * 1000 // width, box[1] * 1000 // height,
                   math.ceil(box[2] * 1000 / width), math.ceil(box[3] * 1000 / height)],
        eligible=len(region) >= min_joints and diagonal >= min_diagonal,
    )
    return record


def _estimate_pose(image, python: Path, device: str, cfg):
    import numpy as np

    from src.evaluation import sdpose
    from src.pose_control.qwen21_full.native_rl import pose_worker
    from src.pose_edit import geometry

    with pose_worker.SDPoseWorker(python, device=device) as worker:
        detected = worker.detect(image)
        identity = worker.identity
    if len(detected["people"]) != 1:
        raise SmokeError("SDPose must return one person for the calibration image")
    person = detected["people"][0]
    points = np.asarray(person["points"], dtype=float)
    scores = np.asarray(person["scores"], dtype=float)
    if points.shape != (134, 2) or scores.shape != (134,):
        raise SmokeError("SDPose returned an unexpected geometry slot layout")
    visible = sdpose.valid_joints(points, scores, *image.size)
    masked_points = np.where(visible[:, None], points, np.nan)
    guide = geometry.render_poseguide(masked_points, image.size)
    hand_limits = {"min_joints": cfg.region.min_hand_joints, "min_diagonal": cfg.region.min_hand_diagonal_px}
    priors = {
        "face": _region_prior(points, visible, 24, 92, min_joints=cfg.region.min_face_joints),
        "left_hand": _region_prior(points, visible, 92, 113, **hand_limits),
        "right_hand": _region_prior(points, visible, 113, 134, **hand_limits),
    }
    if not priors["face"]["eligible"]:
        raise SmokeError("SDPose did not find an eligible face in the calibration image")
    record = {
        "pose_backend": sdpose.POSE_BACKEND, "estimator": "SDPose-Wholebody", "detector": "YOLO11x",
        "slot_layout": "geometry", "slot_count": 134, "min_joint_confidence": sdpose.DEFAULT_SCORE_THRESHOLD,
        "worker_environment": identity, "raw_detections": detected["raw_detections"],
        "person_box_px": person["box_xyxy"], "valid_mask": visible.tolist(),
        "visible_points_px": [point.tolist() if ok else None for point, ok in zip(points, visible)],
        "joint_confidences": scores.tolist(), "local_regions": priors,
        "code_sha256": {module.__name__: sha256_bytes(Path(module.__file__).read_bytes())
                        for module in (sdpose, pose_worker, geometry)},
    }
    return guide, record


def _prepare(args, cfg) -> int:
    if not args.sdpose_python.is_file():
        raise SmokeError("SDPose Python does not exist at the supplied path")
    args.output.mkdir(parents=True, exist_ok=False)
    source, generation = _generate_source(cfg, args.device)
    source.save(args.output / ASSETS["source"][0])
    pose, estimator = _estimate_pose(source, args.sdpose_python, args.device, cfg)
    pose.save(args.output / ASSETS["pose"][0])
    manifest = {
        "schema": SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(), "canvas_wh": list(CANVAS),
        "generation": generation, "pose_estimator": estimator, "calibration_candidate": "same_as_source",
        "edit_prompt": EDIT_PROMPT,
        "assets": {
            role: {"path": name, "upload_class": upload_class,
                   "sha256": sha256_bytes((args.output / name).read_bytes())}
            for role, (name, upload_class) in ASSETS.items()
        },
    }
    manifest["manifest_sha256"] = sha256_json(manifest)
    _write_json(args.output / "manifest.json", manifest)
    print("Prepared manifest.json, source.png and pose.png")
    return 0


def _load_manifest(path: Path, cfg):
    from PIL import Image

    from src.pose_control.qwen21_semantic_rl.judge.auth import ImageAsset
    from src.pose_control.qwen21_semantic_rl.judge.schema import validate_box

    manifest = json.loads(path.read_bytes())
    manifest_sha = manifest.pop("manifest_sha256")
    if manifest["schema"] != SCHEMA or sha256_json(manifest) != manifest_sha:
        raise SmokeError("Smoke manifest schema or SHA256 differs")
    generation = manifest["generation"]
    estimator = manifest["pose_estimator"]
    if (manifest["canvas_wh"] != list(CANVAS) or manifest["calibration_candidate"] != "same_as_source"
            or manifest["edit_prompt"] != EDIT_PROMPT or generation["kind"] != GENERATOR
            or generation["prompt"] != SOURCE_PROMPT or generation["seed"] != SEED
            or generation["steps"] != STEPS or generation["precision"] != "bf16"
            or generation["base_manifest_sha256"] != cfg.base_manifest_sha256
            or estimator["pose_backend"] != "sdpose" or estimator["slot_layout"] != "geometry"
            or estimator["slot_count"] != 134 or estimator["min_joint_confidence"] != 0.30):
        raise SmokeError("Expected a pinned Qwen T2I and SDPose calibration manifest")
    prior = estimator["local_regions"]["face"]
    if prior["eligible"] is not True:
        raise SmokeError("Manifest lacks an eligible SDPose face")
    validate_box(prior["bbox_1000"])

    if manifest["assets"].keys() != ASSETS.keys():
        raise SmokeError("Manifest must contain only the synthetic source and its pose guide")
    assets = {}
    for role, (name, upload_class) in ASSETS.items():
        entry = manifest["assets"][role]
        location = path.parent / name
        if entry["path"] != name or entry["upload_class"] != upload_class or location.is_symlink():
            raise SmokeError("Asset path or upload class differs from the prepared fixture")
        raw = location.read_bytes()
        if sha256_bytes(raw) != entry["sha256"]:
            raise SmokeError("Synthetic asset SHA256 differs from the manifest")
        with Image.open(BytesIO(raw)) as image:
            if image.format != "PNG" or image.size != CANVAS:
                raise SmokeError("Calibration assets must be 512-square PNG images")
        label = "source image" if role == "source" else "target pose guide"
        assets[role] = ImageAsset(label, location, upload_class, entry["sha256"])
    return manifest_sha, assets, prior["bbox_1000"]


def _calibrate(output: Path, asset, baseline: list[int], data: dict) -> dict:
    from PIL import Image, ImageDraw

    from src.pose_control.qwen21_semantic_rl.judge.auth import bbox_to_pixels

    region = next(row for row in data["regions"] if row["region_id"] == "face")
    bbox = region["bbox"]
    iou = None
    if bbox is not None:
        ax1, ay1, ax2, ay2 = baseline
        bx1, by1, bx2, by2 = bbox
        overlap = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
        union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - overlap
        iou = overlap / union
    record = {
        "sdpose_face_bbox_1000": baseline, "judge_face_bbox_1000": bbox, "iou": iou,
        "threshold": FACE_IOU_MIN, "passed": region["evaluable"] and iou is not None and iou >= FACE_IOU_MIN,
    }
    raw = asset.path.read_bytes()
    if sha256_bytes(raw) != asset.sha256:
        raise SmokeError("Calibration image changed after Judge evaluation")
    with Image.open(BytesIO(raw)) as photo:
        overlay = photo.convert("RGB")
    draw = ImageDraw.Draw(overlay)
    for box, label, color in ((baseline, "SDPose", "cyan"), (bbox, "Judge", "orange")):
        if box is not None:
            pixels = bbox_to_pixels(box, *overlay.size)
            draw.rectangle(pixels, outline=color, width=2)
            draw.text((pixels[0], max(0, pixels[1] - 12)), label, fill=color, stroke_width=1, stroke_fill="black")
    name = "bbox_overlay.png"
    overlay.save(output / name)
    record["overlay"] = {"path": name, "sha256": sha256_bytes((output / name).read_bytes())}
    return record


def _judge(args, cfg) -> int:
    from src.pose_control.qwen21_semantic_rl.judge.auth import ImageAsset
    from src.pose_control.qwen21_semantic_rl.judge.backends import BackendError
    from src.pose_control.qwen21_semantic_rl.judge.budget import BudgetExceeded
    from src.pose_control.qwen21_semantic_rl.judge.client import JudgeClient
    from src.pose_control.qwen21_semantic_rl.judge.critique import critique_image
    from src.pose_control.qwen21_semantic_rl.judge.rubric import RubricLock, generate_rubric
    from src.pose_control.qwen21_semantic_rl.judge.schema import RegionSpec

    if cfg.judge.backend != "deepseek":
        raise SmokeError("The live smoke requires the DeepSeek Judge backend")
    manifest_sha, assets, prior = _load_manifest(args.input, cfg)
    args.output.mkdir(parents=True, exist_ok=False)
    source, pose = assets["source"], assets["pose"]
    generated = ImageAsset("generated image", source.path, source.upload_class, source.sha256)
    regions = (RegionSpec("face", "person_0", "face", expected_visible=True, bbox=None),)
    repeat_index = int(manifest_sha[:16], 16)
    report = {
        "schema": "semantic_judge_smoke_result_v1", "input_manifest_sha256": manifest_sha,
        "judge_backend": cfg.judge.backend, "model": cfg.judge.model, "mode": 3, "repeat_index": repeat_index,
        "status": "invalid", "error": None, "rubric_lock": None, "calibration": None,
        "requests": {stage: {"status": "not_run", "attempts": 0} for stage in ("rubric", "critique")},
        "budget_before": None, "budget_after": None,
    }

    class RecordingClient(JudgeClient):
        def evaluate(self, *call_args, schema_name, **call_kwargs):
            report["requests"][schema_name] = {"status": "started", "attempts": None}
            result = super().evaluate(*call_args, schema_name=schema_name, **call_kwargs)
            report["requests"][schema_name] = result.record()
            return result

    client = None
    try:
        client = RecordingClient(cfg.judge)
        report["model_revision"] = client.backend.revision
        if client.ledger is not None:
            report["budget_before"] = client.ledger.summary()
        rubric = generate_rubric(client, source, pose, EDIT_PROMPT, regions, repeat_index=repeat_index)
        if isinstance(rubric, RubricLock):
            report["rubric_lock"] = asdict(rubric)
            critique = critique_image(client, rubric, generated, source=source, pose=pose, mode=3,
                                      repeat_index=repeat_index)
            if critique.status == "ok":
                report["calibration"] = _calibrate(args.output, generated, prior, critique.data)
                if report["calibration"]["passed"]:
                    report["status"] = "ok"
                else:
                    report["error"] = "face_bbox_gate_failed"
            else:
                report["error"] = "critique_invalid"
        else:
            report["error"] = "rubric_invalid"
    except BudgetExceeded:
        report["error"] = "budget_exceeded"
    except BackendError as exc:
        report["error"] = exc.code
    except Exception as exc:
        report["error"] = type(exc).__name__
    finally:
        if client is not None and client.ledger is not None:
            report["budget_after"] = client.ledger.summary()
        _write_json(args.output / "judge.json", report)
    print(f"Saved judge.json ({report['status']})")
    return 0 if report["status"] == "ok" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "semantic_feedback_rl.yaml")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Generate and hash one synthetic SDPose fixture")
    prepare.add_argument("--output", type=_absolute_path, required=True)
    prepare.add_argument("--device", default="cuda:0")
    prepare.add_argument("--sdpose-python", type=_absolute_path, required=True)
    prepare.set_defaults(run=_prepare)
    judge = commands.add_parser("judge", help="Submit one locked fixture for face-bbox calibration")
    judge.add_argument("--input", type=_absolute_path, required=True)
    judge.add_argument("--output", type=_absolute_path, required=True)
    judge.set_defaults(run=_judge)
    args = parser.parse_args(argv)
    try:
        return args.run(args, load_config(args.config))
    except SmokeError as exc:
        print(f"{args.command} failed ({exc})", file=sys.stderr)
    except Exception as exc:
        print(f"{args.command} failed ({type(exc).__name__})", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
