"""Lock a real Source/Target pair on native Qwen canvases as a Stage 1 catalog.

The default output content has Source A's original dimensions. Model padding is internal.
An explicit token budget reproduces the older scaled-target experiment.
"""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops

from src.data.canvas_contract import ASPECT_PRESERVING, CanvasSpec, native_pad
from src.pose_control.qwen21_full.native_rl import background as background_protocol
from src.pose_control.qwen21_full.native_rl.background import SourceBackground

from .config import SemanticRLConfig, sha256_bytes, sha256_json
from .judge_study import POSE_UPLOAD_CLASS
from .source_foreground import PersonForegroundSegmenter
from .synthetic_data import _write_image, _write_json


PROFILE = "real_pair_v1"
_CANVAS_SCHEMA = "semantic_rl_real_pair_canvas_v1"
_BACKGROUND_SCHEMA = "semantic_rl_real_pair_background_v1"


@dataclass(frozen=True)
class RealFrame:
    frame_id: str
    path: Path
    sha256: str
    image: Image.Image


def load_frame(path: str | Path, expected_sha256: str, frame_id: str) -> RealFrame:
    """Read one dataset frame after its SHA256 matches the dataset manifest."""
    location = Path(path).resolve(strict=True)
    data = location.read_bytes()
    if sha256_bytes(data) != expected_sha256:
        raise ValueError(f"Dataset frame SHA256 differs for {frame_id}")
    with Image.open(BytesIO(data)) as image:
        image.load()
        return RealFrame(frame_id, location, expected_sha256, image.convert("RGB"))


def detect_people(worker, image: Image.Image) -> tuple[list[dict], int]:
    """SDPose people ordered left to right, as the condition anchors expect."""
    detection = worker.detect(image)
    people = sorted(detection["people"], key=lambda row: row["box_xyxy"][0] + row["box_xyxy"][2])
    return people, detection["raw_detections"]


def plan_target_canvas(
    source_hw: tuple[int, int], target_hw: tuple[int, int], *, max_tokens: int | None = None, min_tokens: int = 256,
) -> CanvasSpec:
    """Match Source A's pixels unless the caller explicitly requests a budgeted canvas."""
    source_canvas = native_pad(tuple(source_hw))
    target_canvas = native_pad(tuple(target_hw))
    if background_protocol._mapping(source_canvas, target_canvas) is None:
        raise ValueError("Source and target frames do not share one content aspect")
    if max_tokens is None:
        if source_canvas.original_hw == target_canvas.original_hw:
            return source_canvas
        return CanvasSpec(target_canvas.original_hw, source_canvas.original_hw, source_canvas.canvas_hw,
                          source_canvas.offset_xy, ASPECT_PRESERVING, source_canvas.stride)
    if type(max_tokens) is not int or max_tokens < min_tokens:
        raise ValueError("No target canvas satisfies the token budget")
    for step in range(1000, 0, -1):
        content = (round(target_hw[0] * step / 1000), round(target_hw[1] * step / 1000))
        padded = native_pad(content)
        spec = CanvasSpec(tuple(target_hw), content, padded.canvas_hw, padded.offset_xy, ASPECT_PRESERVING, padded.stride)
        if spec.token_count > max_tokens:
            continue
        if spec.token_count < min_tokens:
            break
        return spec
    raise ValueError("No target canvas satisfies the token budget")


def render_pose_guide(people: list[dict], size: tuple[int, int]) -> Image.Image:
    from src.evaluation.sdpose import valid_joints
    from src.pose_edit.geometry import render_poseguide

    width, height = size
    guide = Image.new("RGB", size)
    for person in people:
        points = np.asarray(person["points"], dtype=float)
        scores = np.asarray(person["scores"], dtype=float)
        visible = valid_joints(points, scores, width, height)
        person_image = render_poseguide(np.where(visible[:, None], points, np.nan), guide.size)
        guide = ImageChops.lighter(guide, person_image)
    return guide


def _mask_image(mask: np.ndarray) -> Image.Image:
    return Image.fromarray(mask.astype(np.uint8) * 255, mode="L")


def _read_mask(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L")) > 127


def _verified(catalog_dir: Path, record: dict) -> Path:
    path = catalog_dir / record["path"]
    if sha256_bytes(path.read_bytes()) != record["sha256"]:
        raise ValueError(f"Catalog asset SHA256 differs: {record['path']}")
    return path


def build_catalog(
    output: Path, *, cfg: SemanticRLConfig, base_sha: str, group_id: str, prompt: str, upload_class: str,
    source: RealFrame, target: RealFrame, worker, segmenter: PersonForegroundSegmenter | None = None,
    max_tokens: int | None = None, provenance: dict | None = None,
    immutable_constraints: list[str] | None = None, action_evidence: list[dict] | None = None,
    person_mapping: list[list[str]] | None = None,
) -> dict:
    """Write source.png, pose.png, target.png, the optional foregrounds and a hash-bound manifest."""
    from src.evaluation import sdpose
    from src.pose_control.qwen21_full.native_rl import pose_worker
    from src.pose_edit import geometry

    from .study_pose import _target_poses

    from .correspondence import mapping_pairs, dual_rl_prompt
    if cfg.rl.two_image_prompt:
        original = prompt
        prompt = dual_rl_prompt(original, cfg.rl.dual_prompt_version)
        if original != prompt:
            provenance = {**(provenance or {}), "two_image_prompt": {
                "source_sha256": sha256_bytes(original.encode()),
                "effective_sha256": sha256_bytes(prompt.encode())}}
    pairs = mapping_pairs(person_mapping, 2)
    source_spec = native_pad((source.image.height, source.image.width))
    spec = plan_target_canvas(source_spec.original_hw, (target.image.height, target.image.width), max_tokens=max_tokens)
    output.mkdir(parents=True, exist_ok=False)
    source_image, target_image = source_spec.image(source.image), spec.image(target.image)
    source_people, source_raw = detect_people(worker, source_image)
    target_people, target_raw = detect_people(worker, target_image)
    # Identity is read from the two source actors and poses from two target actors.
    for people, canvas_hw in ((source_people, source_spec.canvas_hw), (target_people, spec.canvas_hw)):
        poses = _target_poses(people, canvas_hw)
        if len(poses) != 2 or any(int(pose.valid.sum()) < 4 for pose in poses):
            raise ValueError("A dual interaction sample needs exactly two qualifying people on both canvases")

    assets = {
        "source": _write_image(output, "source.png", source_image, upload_class),
        "pose": _write_image(output, "pose.png", render_pose_guide(target_people, spec.canvas_hw[::-1]), POSE_UPLOAD_CLASS),
        "target": _write_image(output, "target.png", target_image, upload_class),
    }
    group = {
        "group_id": group_id, "scene": "dual", "prompt": prompt, "source_id": group_id,
        "source": assets["source"], "pose": assets["pose"], "target": assets["target"],
        "target_people": target_people, "source_people": source_people,
        "raw_detections": {"source": source_raw, "target": target_raw},
        "candidates": [],
    }
    if pairs:
        group["person_mapping"] = pairs
    if immutable_constraints is not None or action_evidence is not None:
        from .prompt_exploration.templates import action_inputs
        if immutable_constraints is not None:
            group["immutable_constraints"] = immutable_constraints
        if action_evidence is not None:
            group["action_evidence"] = action_evidence
        action_inputs(group)
    manifest = {
        "schema": "semantic_judge_stage1_v1", "profile": PROFILE, "base_manifest_sha256": base_sha,
        "pose_backend": sdpose.POSE_BACKEND, "hw": list(spec.canvas_hw), "seed": cfg.seed,
        "canvas": {
            "schema": _CANVAS_SCHEMA, "source": source_spec.metadata(), "target": spec.metadata(),
            "output_hw": list(spec.resized_hw), "max_tokens": max_tokens,
            "output_policy": "source_native" if max_tokens is None else "token_budget",
            "target_scale": spec.resized_hw[1] / target.image.width,
            "source_tokens": source_spec.token_count, "target_tokens": spec.token_count,
            "target_fingerprint": spec.fingerprint(),
        },
        "provenance": provenance or {}, "groups": [group],
    }
    if segmenter is not None:
        masks, evidence = {}, {}
        for role, image, people in (("source", source_image, source_people), ("target", target_image, target_people)):
            mask, evidence[role] = segmenter.segment(image, people)
            if mask is not None:
                masks[role] = _write_image(output, f"foreground_{role}.png", _mask_image(mask), upload_class)
        group["foreground"] = {**masks, "evidence": evidence}
        background = {"schema": _BACKGROUND_SCHEMA, "method": "segmented_source_a_support", "status": None,
                      "dilation_kernel_px": 33, "min_valid_support_fraction": 0.10, "source_index": 0}
        if len(masks) == 2:
            # Map Source A onto the target content, not onto the padded canvas size.
            mapped, reason = background_protocol.prepare_source_background(
                source_image, source_spec, spec, _read_mask(output / "foreground_source.png"),
                _read_mask(output / "foreground_target.png"),
            )
            background["status"] = reason if mapped is None else "aligned"
            if mapped is not None:
                np.save(output / "background_support.npy", mapped.support, allow_pickle=False)
                background.update(
                    mapping=mapped.mapping, support_pixels=int(mapped.support.sum()),
                    valid_pixels=int(spec.valid_mask().sum().item()),
                    support={"path": "background_support.npy",
                             "sha256": sha256_bytes((output / "background_support.npy").read_bytes())},
                    mapped_source=_write_image(output, "background_source.png", Image.fromarray(mapped.pixels), upload_class),
                )
        manifest["background"] = background
    manifest["evaluator"] = {
        "estimator": "SDPose-Wholebody", "detector": "YOLO11x", "slot_layout": "geometry", "slot_count": 134,
        "score_threshold": sdpose.DEFAULT_SCORE_THRESHOLD, "person_order": "target_left_to_right",
        "worker_environment": worker.identity,
        "code_sha256": {module.__name__: sha256_bytes(Path(module.__file__).read_bytes())
                        for module in (sdpose, geometry, pose_worker)},
    }
    manifest["manifest_sha256"] = sha256_json(manifest)
    _write_json(output / "manifest.json", manifest)
    return manifest


def load_foreground(catalog_dir: Path, manifest: dict) -> dict[str, np.ndarray] | None:
    """Read the segmented Source A and target foregrounds locked by a real-pair catalog."""
    return group_foreground(catalog_dir, {**manifest["groups"][0], "hw": manifest["hw"]})


def group_foreground(root: Path, group: dict):
    """Never borrow another group's mask or ignore damaged catalog evidence."""
    foreground = group.get("foreground", {})
    if not foreground:
        return None
    if not {"source", "target"} <= foreground.keys():
        # An attempted but unqualified segmentation cannot authorize a background reward.
        return {"source": None, "target": None}
    result = {}
    for role in ("source", "target"):
        asset = foreground[role]
        if not (root / asset["path"]).resolve().is_relative_to(root.resolve()):
            raise ValueError("Invalid foreground mask path")
        mask = _read_mask(_verified(root, asset))
        expected = tuple(group["hw"])
        if role == "source":
            with Image.open(_verified(root, group["source"])) as image:
                expected = image.size[::-1]
        if mask.shape != expected or not mask.any():
            raise ValueError("Invalid foreground mask dimensions or empty support")
        result[role] = mask
    return result


def load_source_canvas(manifest: dict) -> CanvasSpec | None:
    """Recover Source A's valid rectangle before using a catalog PNG as a reference."""
    record = (manifest.get("canvas") or {}).get("source")
    if record is None:
        return None
    spec = CanvasSpec.from_record(record)
    if spec != native_pad(spec.original_hw):
        raise ValueError("Catalog source must use the bound native padding")
    return spec


def load_target_canvas(manifest: dict) -> CanvasSpec | None:
    """Rebuild the exact content placement, including legacy budgeted manifests."""
    canvas = manifest.get("canvas") or {}
    if not canvas.get("target"):
        return None
    spec = CanvasSpec.from_record(canvas["target"])
    bound = canvas.get("target_fingerprint")
    if tuple(spec.canvas_hw) != tuple(manifest["hw"]) or (bound is not None and spec.fingerprint() != bound):
        raise ValueError("Catalog target canvas differs from its bound geometry")
    if "output_hw" in canvas and tuple(canvas["output_hw"]) != spec.resized_hw:
        raise ValueError("Catalog output size differs from the target content")
    if canvas.get("output_policy") == "source_native":
        source = load_source_canvas(manifest)
        if source is None or spec != plan_target_canvas(source.original_hw, spec.original_hw):
            raise ValueError("Native catalog does not preserve Source A's original size")
    return spec


def load_background(catalog_dir: Path, manifest: dict) -> SourceBackground | None:
    """Rebuild the Source A background metric bound by a real-pair catalog."""
    record = manifest.get("background") or {}
    if record.get("status") != "aligned":
        return None
    with Image.open(_verified(catalog_dir, record["mapped_source"])) as stream:
        pixels = np.asarray(stream.convert("RGB"))
    support = np.load(_verified(catalog_dir, record["support"]), allow_pickle=False)
    return SourceBackground(pixels, support, record["mapping"])


def prepare_rollout_inputs(source: Path, pose: Path, output: Path, *,
                           height: int | None = None, width: int | None = None) -> tuple[dict, CanvasSpec]:
    """Pad plain inputs without resampling and recover valid content for a bound real pair."""
    source, pose = source.resolve(strict=True), pose.resolve(strict=True)
    with Image.open(source) as im:
        source_spec = native_pad(im.size[::-1])
    locked = None
    manifest = source.with_name("manifest.json")
    if source.name == "source.png" and pose == source.with_name("pose.png") and manifest.is_file():
        doc = json.loads(manifest.read_bytes())
        if doc.get("profile") == PROFILE:
            if doc.pop("manifest_sha256") != sha256_json(doc):
                raise ValueError("Real-pair manifest SHA256 differs")
            group, = doc["groups"]
            for role, path in (("source", source), ("pose", pose)):
                if group[role]["path"] != path.name or _verified(source.parent, group[role]) != path:
                    raise ValueError("Real-pair inputs differ from catalog")
            source_spec, locked = load_source_canvas(doc), load_target_canvas(doc)
            if source_spec is None or locked is None:
                raise ValueError("Real-pair canvas missing")
    if (height is None) != (width is None):
        raise ValueError("Provide both --height and --width or omit both for native resolution")
    target = locked or source_spec
    if height is not None:
        if locked and (height, width) != locked.resized_hw:
            raise ValueError("Requested size differs from the locked content; rebuild the catalog")
        target = locked or native_pad((height, width))

    refs = {}
    for role, path, spec in (("source", source, source_spec), ("pose", pose, target)):
        with Image.open(path) as im:
            if im.size == spec.canvas_hw[::-1]:
                refs[role] = path
            elif not locked and im.size == spec.original_hw[::-1]:
                refs[role] = output / "inputs" / f"{role}.png"
                refs[role].parent.mkdir(exist_ok=True, parents=True)
                with refs[role].open("xb") as f:
                    spec.image(im.convert("RGB")).save(f, format="PNG")
            else:
                raise ValueError(f"{role} must match the content or padded canvas; rebuild the pose guide")
    return refs, target


def write_round_catalog(round_dir: Path, catalog_path: Path, cfg: SemanticRLConfig, candidates: list[dict]) -> dict:
    """Extend the condition catalog with this round's rollouts; assets are referenced in place."""
    catalog = json.loads(catalog_path.read_bytes())
    locked = catalog.pop("manifest_sha256")
    if locked != sha256_json(catalog):
        raise ValueError("Condition catalog SHA256 differs")
    relative = catalog_path.resolve(strict=True).parent.relative_to(round_dir.resolve())
    group = json.loads(json.dumps(catalog["groups"][0]))
    for role in ("source", "pose", "target"):
        group[role]["path"] = (relative / group[role]["path"]).as_posix()
    for role in ("source", "target"):
        if role in group.get("foreground", {}):
            group["foreground"][role]["path"] = (relative / group["foreground"][role]["path"]).as_posix()
    group["candidates"] = candidates
    manifest = {**catalog, "groups": [group], "condition_catalog_sha256": locked, "candidates_per_group": len(candidates)}
    manifest["manifest_sha256"] = sha256_json(manifest)
    _write_json(round_dir / "manifest.json", manifest)
    return manifest
