"""Generate the Judge Stage 1 corpus from vanilla Qwen and SDPose detections."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from itertools import count
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops

from .config import SemanticRLConfig, assert_no_secrets, sha256_bytes, sha256_json


SCENE_PEOPLE = {"single": 1, "dual": 2}
SOURCE_STEPS = 20
CANDIDATE_STEPS = (6, 8, 20)
ATTEMPTS_PER_SOURCE = 4
CONTACT_ATTEMPTS_PER_SOURCE = 12
UPPER_BODY_SLOTS = np.r_[2:8, 92:134]
SOURCE_CONTEXT = (
    "Sharp waist-up studio reference photograph, neutral background, clear adult faces and hands, "
    "all of the head, wrists and fingertips in the frame, natural anatomy, no additional people. "
)
SOURCE_POSES = {
    "single": (
        "One fictional adult in a teal sweater with both open palms held in front of the chest.",
        "One fictional adult in a rust sweater with the right palm raised beside the shoulder and left palm near the waist.",
        "One fictional adult in a gray blouse with arms bent outward and open palms spread to either side.",
        "One fictional adult in a lilac pullover with the left hand raised and right hand extended to one side.",
        "One fictional adult in a blue shirt with both bent forearms extended forward and palms facing upward.",
        "One fictional adult in a jade shirt with one arm bent above the shoulder and the other pointing outward.",
    ),
    "dual": (
        "Two fictional adults side by side with space between them. The adult on the left in teal waves, "
        "the adult on the right in rust holds both open palms at chest height.",
        "Two fictional adults side by side with space between them. The adult on the left in navy extends an arm "
        "outward, the adult on the right in lilac raises an open hand beside the shoulder.",
        "Two fictional adults side by side with space between them. The adult on the left in green holds two palms "
        "up in front, the adult on the right in gray holds open hands apart near the waist.",
        "Two fictional adults side by side with space between them. The adult on the left in burgundy raises one "
        "palm to shoulder height, the adult on the right in blue extends both hands forward with fingers apart.",
    ),
}
CONTACT_SOURCE_POSES = (
    "Two fictional adults stand close together, wearing teal on the left and rust on the right. "
    "The inner hands are held up at chest height in the center, open palms facing each other with a tiny gap. "
    "Show both faces and the palms and wrists clearly from a slight three-quarter angle.",
    "Two fictional adults in navy and lilac exchange a gentle handshake at chest level between them. "
    "Both faces are sharp and visible, and both interacting hands and their wrists are in clear view. "
    "The other hands are relaxed lower in the frame, away from the handshake.",
    "Two fictional adults in green and gray touch their open palms in a gentle high five in the center of the frame. "
    "Show both faces and the two hands in side profile, separated from the faces, with both wrists clearly visible.",
    "Two fictional adults face slightly toward each other, wearing burgundy and blue. "
    "At chest level between them, one holds an open palm up and the other lightly touches that palm with their fingertips. "
    "Both faces, interacting hands, fingers and wrists are visible.",
)
EDIT_PROMPTS = {
    "single": "Adjust the person in image 1 to match the upper-body and hand pose in image 2. "
              "Preserve the original face, hair, clothes and background.",
    "dual": "Adjust both people in image 1 to match the upper-body and hand poses in image 2. "
            "Match them from left to right, preserving each person's face, hair, clothes and the original background.",
}


@dataclass(frozen=True)
class _Source:
    source_id: str
    image: dict
    guide: dict
    people: list[dict]
    generation: dict
    features: list[tuple[np.ndarray, np.ndarray]]


def _write_json(path: Path, record: dict) -> None:
    assert_no_secrets(record, context=path.name)
    payload = json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload)


def _write_image(root: Path, relative: str, image: Image.Image, upload_class: str) -> dict:
    encoded = BytesIO()
    image.save(encoded, format="PNG")
    data = encoded.getvalue()
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)
    return {"path": relative, "sha256": sha256_bytes(data), "upload_class": upload_class}


def _read_image(root: Path, asset: dict) -> Image.Image:
    data = (root / asset["path"]).read_bytes()
    if sha256_bytes(data) != asset["sha256"]:
        raise ValueError("Synthetic corpus asset SHA256 changed")
    with Image.open(BytesIO(data)) as image:
        return image.convert("RGB")


def _sample(pipe, *, prompt: str, seed: int, steps: int, device: str, size: int,
            schedules: dict, images: list[Image.Image] | None = None) -> tuple[Image.Image, str]:
    import torch

    sigmas = [index / steps for index in range(steps, 0, -1)]
    result = pipe(
        prompt=prompt, image=images, width=size, height=size, output_resolution=size,
        num_inference_steps=steps, sigmas=sigmas, true_cfg_scale=1.0, use_kv_cache=True,
        generator=torch.Generator(device=device).manual_seed(seed),
    )
    image = result.images[0].convert("RGB")
    if image.size != (size, size) or pipe.num_timesteps != steps:
        raise RuntimeError("Qwen returned an unexpected canvas or denoising step count")

    schedule_id = f"{'t2i' if images is None else 'i2i'}-{steps}"
    schedule = {"requested_sigmas": sigmas, "sigmas": pipe.scheduler.sigmas.detach().cpu().tolist(),
                "timesteps": pipe.scheduler.timesteps.detach().cpu().tolist()}
    if schedules.setdefault(schedule_id, schedule) != schedule:
        raise RuntimeError("Qwen sampling schedule changed within the corpus")
    return image, schedule_id


def _source_landmarks(people: list[dict], size: int, cfg: SemanticRLConfig):
    from src.evaluation.sdpose import valid_joints

    landmarks = []
    for person in people:
        points = np.asarray(person["points"], dtype=float)
        scores = np.asarray(person["scores"], dtype=float)
        if points.shape != (134, 2) or scores.shape != (134,):
            raise RuntimeError("Unexpected SDPose geometry slot layout")
        visible = valid_joints(points, scores, size, size)
        if not visible[[2, 5]].all() or visible[24:92].sum() < cfg.region.min_face_joints:
            return None, "shoulders_or_face_ineligible"
        hands = [points[start:stop][visible[start:stop]] for start, stop in ((92, 113), (113, 134))]
        if not any(len(hand) >= max(2, cfg.region.min_hand_joints)
                   and np.linalg.norm(np.ptp(hand, axis=0)) >= cfg.region.min_hand_diagonal_px for hand in hands):
            return None, "hands_ineligible"
        landmarks.append((points, visible))
    return landmarks, None


def _pose_features(landmarks):
    return [((points[UPPER_BODY_SLOTS] - points[[2, 5]].mean(axis=0))
             / max(float(np.linalg.norm(points[2] - points[5])), 1.0), visible[UPPER_BODY_SLOTS])
            for points, visible in landmarks]


def _pose_distance(first: _Source, second: _Source) -> float:
    distances = []
    for (a, a_visible), (b, b_visible) in zip(first.features, second.features):
        common = a_visible & b_visible
        distances.extend(np.linalg.norm(a[common] - b[common], axis=1).tolist())
    return float(np.mean(distances))


def _pose_cycle(sources: list[_Source]) -> list[_Source]:
    order = [sources[0]]
    remaining = sources[1:]
    while remaining:
        index = max(range(len(remaining)), key=lambda i: _pose_distance(order[-1], remaining[i]))
        order.append(remaining.pop(index))
    return order


def _render_guide(landmarks, size: int) -> Image.Image:
    from src.pose_edit.geometry import render_poseguide

    guide = Image.new("RGB", (size, size))
    for points, visible in landmarks:
        person = render_poseguide(np.where(visible[:, None], points, np.nan), guide.size)
        guide = ImageChops.lighter(guide, person)
    return guide


def _scene_sources(scene: str, required: int, *, root: Path, pipe, worker, device: str, size: int,
                   cfg: SemanticRLConfig, seeds, schedules: dict, journal, profile: str,
                   attempt_limit: int) -> list[_Source]:
    if scene not in SCENE_PEOPLE:
        raise ValueError(f"Unknown synthetic scene {scene!r}")
    requires_interaction = profile == "dual-contact"
    scene_id = profile if requires_interaction else scene
    if requires_interaction:
        from .study_pose import build_anchors

    sources = []
    poses = CONTACT_SOURCE_POSES if requires_interaction else SOURCE_POSES[scene]
    for attempt in range(attempt_limit):
        source_id = f"{scene_id}-source-{attempt + 1:03d}"
        seed = next(seeds)
        prompt = SOURCE_CONTEXT + poses[attempt % len(poses)]
        image, schedule = _sample(pipe, prompt=prompt, seed=seed, steps=SOURCE_STEPS,
                                  device=device, size=size, schedules=schedules)
        asset = _write_image(root, f"sources/{source_id}.png", image, "synthetic_qwen_t2i")
        detection = worker.detect(image)
        people = sorted(detection["people"], key=lambda row: row["box_xyxy"][0] + row["box_xyxy"][2])
        generation = {"prompt": prompt, "seed": seed, "steps": SOURCE_STEPS, "schedule": schedule}
        if len(people) == SCENE_PEOPLE[scene]:
            landmarks, reason = _source_landmarks(people, size, cfg)
        else:
            landmarks, reason = None, "person_count_mismatch"
        if landmarks is not None and requires_interaction:
            anchors = build_anchors(people, hw=(size, size), cfg=cfg.region)
            if not any(anchor.body_part == "interaction" for anchor in anchors):
                landmarks, reason = None, "interaction_ineligible"
        row = {"scene": scene, "source_id": source_id, "source": asset, "generation": generation,
               "status": "accepted" if landmarks is not None else "rejected", "reason": reason,
               "raw_detections": detection["raw_detections"], "person_count": len(people)}
        if landmarks is not None:
            guide = _write_image(root, f"sources/{source_id}-pose.png", _render_guide(landmarks, size),
                                 "pose_skeleton_render")
            sources.append(_Source(source_id, asset, guide, people, generation, _pose_features(landmarks)))
            row["pose"] = guide
        assert_no_secrets(row, context="synthetic source attempt")
        journal.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        journal.flush()
        print(f"{scene_id} source attempt {attempt + 1}/{attempt_limit}: {row['status']} ({len(sources)}/{required})",
              flush=True)
        if len(sources) == required:
            return _pose_cycle(sources)
    raise RuntimeError(f"{scene_id} scene accepted {len(sources)} of {required} sources after {attempt_limit} attempts")


def _candidate_group(scene: str, index: int, source: _Source, driver: _Source, *, root: Path, pipe,
                     worker, device: str, size: int, count_per_group: int, seeds, schedules: dict,
                     profile: str) -> dict:
    scene_id = profile if profile == "dual-contact" else scene
    group_id = f"{scene_id}-{index + 1:03d}"
    group_path = f"groups/{group_id}"
    prompt = EDIT_PROMPTS[scene]
    if profile == "dual-contact":
        prompt += " Preserve the spacing or contact where their hands meet in the guide."
    inputs = [_read_image(root, source.image), _read_image(root, driver.guide)]
    candidates = []
    for candidate_index in range(count_per_group):
        candidate_id = f"{group_id}-candidate-{candidate_index + 1:03d}"
        seed = next(seeds)
        steps = CANDIDATE_STEPS[candidate_index % len(CANDIDATE_STEPS)]
        image, schedule = _sample(pipe, prompt=prompt, seed=seed, steps=steps, device=device, size=size,
                                  schedules=schedules, images=inputs)
        asset = _write_image(root, f"{group_path}/{candidate_id}.png", image, "synthetic_qwen_t2i")
        detection = worker.detect(image)
        candidates.append({"candidate_id": candidate_id, "seed": seed, "steps": steps, "schedule": schedule,
                           "image": asset, "people": detection["people"], "raw_detections": detection["raw_detections"]})
    group = {
        "group_id": group_id, "scene": scene, "prompt": prompt,
        "source_id": source.source_id, "source": source.image, "source_generation": source.generation,
        "driver_source_id": driver.source_id, "driver_source_sha256": driver.image["sha256"],
        "driver_source_generation": driver.generation, "pose": driver.guide, "target_people": driver.people,
        "pose_distance": _pose_distance(source, driver), "candidates": candidates,
    }
    _write_json(root / group_path / "group.json", group)
    print(f"Completed {group_id} with {len(candidates)} edited candidates", flush=True)
    return group


def make_dataset(cfg: SemanticRLConfig, *, output: Path, device: str, sdpose_python: Path,
                 sources_per_scene: int = 12, candidates_per_group: int = 6, seed: int | None = None,
                 profile: str = "mixed") -> dict:
    """Write a hash-bound, local-only Judge corpus in a fresh output directory."""
    from src.evaluation import sdpose
    from src.pose_control.qwen21_full.native_rl import pose_worker
    from src.pose_edit import geometry

    from .runtime import load_pipeline

    if profile not in ("mixed", "dual-contact"):
        raise ValueError("Unsupported synthetic dataset profile")
    contact = profile == "dual-contact"
    scenes = ("dual",) if contact else tuple(SCENE_PEOPLE)
    size = cfg.rl.resolution
    seed = cfg.seed if seed is None else seed
    if type(sources_per_scene) is not int or sources_per_scene < 2:
        raise ValueError("Each synthetic scene needs at least two distinct Sources")
    if type(candidates_per_group) is not int or candidates_per_group < 1:
        raise ValueError("Each synthetic group needs at least one candidate")
    if type(size) is not int or size < 32 or size % 32:
        raise ValueError("Qwen synthetic canvases must be square and 32-pixel aligned")
    attempt_limit = sources_per_scene * (CONTACT_ATTEMPTS_PER_SOURCE if contact else ATTEMPTS_PER_SOURCE)
    max_draws = len(scenes) * (attempt_limit + sources_per_scene * candidates_per_group)
    if type(seed) is not int or not 0 <= seed <= 2**63 - max_draws:
        raise ValueError("The synthetic corpus requires a nonnegative seed with room for every generation")
    sdpose_python = sdpose_python.expanduser()
    if not sdpose_python.is_file():
        raise FileNotFoundError("The supplied SDPose Python interpreter does not exist")

    output.mkdir(parents=True, exist_ok=False)
    pipe, base_sha, policy_version, _ = load_pipeline(cfg, device, train_lora=False)
    schedules: dict = {}
    seeds = count(seed)
    sources_by_scene = {}
    groups = []
    with pose_worker.SDPoseWorker(sdpose_python, device=device) as worker:
        evaluator = {
            "estimator": "SDPose-Wholebody", "detector": "YOLO11x", "slot_layout": "geometry", "slot_count": 134,
            "score_threshold": sdpose.DEFAULT_SCORE_THRESHOLD, "person_order": "target_left_to_right",
            "worker_environment": worker.identity,
            "code_sha256": {module.__name__: sha256_bytes(Path(module.__file__).read_bytes())
                            for module in (sdpose, geometry, pose_worker)},
        }
        if contact:
            from . import study_pose

            evaluator["code_sha256"][study_pose.__name__] = sha256_bytes(Path(study_pose.__file__).read_bytes())
        with (output / "source_attempts.jsonl").open("x", encoding="utf-8") as journal:
            for scene in scenes:
                sources_by_scene[scene] = _scene_sources(
                    scene, sources_per_scene, root=output, pipe=pipe, worker=worker, device=device,
                    size=size, cfg=cfg, seeds=seeds, schedules=schedules, journal=journal, profile=profile,
                    attempt_limit=attempt_limit,
                )
        _write_json(output / "sampling.json", {
            "base_manifest_sha256": base_sha, "policy_version": policy_version,
            "precision": cfg.rl.precision, "seed": seed, "hw": [size, size], "evaluator": evaluator,
        })
        for scene, sources in sources_by_scene.items():
            for index, source in enumerate(sources):
                driver = sources[(index + 1) % len(sources)]
                groups.append(_candidate_group(
                    scene, index, source, driver, root=output, pipe=pipe, worker=worker, device=device,
                    size=size, count_per_group=candidates_per_group, seeds=seeds, schedules=schedules, profile=profile,
                ))

    manifest = {
        "schema": "semantic_judge_stage1_v1", "base_manifest_sha256": base_sha,
        "pose_backend": sdpose.POSE_BACKEND, "hw": [size, size], "seed": seed, "evaluator": evaluator,
        "sources_per_scene": sources_per_scene, "candidates_per_group": candidates_per_group,
        "source_attempt_limit_per_scene": attempt_limit,
        "source_attempts": {"path": "source_attempts.jsonl",
                            "sha256": sha256_bytes((output / "source_attempts.jsonl").read_bytes())},
        "source_eligibility": {"min_face_joints": cfg.region.min_face_joints,
                               "min_hand_joints": cfg.region.min_hand_joints,
                               "min_hand_diagonal_px": cfg.region.min_hand_diagonal_px},
        "sampler": {"policy_version": policy_version, "precision": cfg.rl.precision, "train_lora": False,
                    "scheduler": type(pipe.scheduler).__name__, "scheduler_config": dict(pipe.scheduler.config),
                    "true_cfg_scale": 1.0, "use_kv_cache": bool(pipe.transformer.config.causal_condition),
                    "schedules": schedules},
        "groups": groups,
    }
    if contact:
        manifest["profile"] = profile
        manifest["source_eligibility"]["interaction_proximity_ratio"] = cfg.region.interaction_proximity_ratio
    manifest["manifest_sha256"] = sha256_json(manifest)
    _write_json(output / "manifest.json", manifest)
    return manifest
