import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from src.pose_control.qwen21_semantic_rl.config import load_config, sha256_bytes, sha256_json


class FixturePipeline:
    def __init__(self):
        self.transformer = SimpleNamespace(config=SimpleNamespace(causal_condition=True))
        self.scheduler = SimpleNamespace(config={"shift": 1.0})
        self.calls = []
        self.prompts = []

    def __call__(self, **kwargs):
        images = kwargs.get("image")
        steps = kwargs["num_inference_steps"]
        assert len(kwargs["sigmas"]) == steps and kwargs["use_kv_cache"] is True
        self.scheduler.sigmas = torch.tensor([*kwargs["sigmas"], 0])
        self.scheduler.timesteps = self.scheduler.sigmas[:-1] * 1000
        self.num_timesteps = steps
        seed = kwargs["generator"].initial_seed()
        scene = "dual" if "two fictional adults" in kwargs["prompt"].lower() else "single"
        self.calls.append((seed, steps, images))
        self.prompts.append(kwargs["prompt"])
        flag = 120 if images else (2 if scene == "dual" else 1)
        image = Image.new("RGB", (kwargs["width"], kwargs["height"]), (flag, seed % 256, 200))
        return SimpleNamespace(images=[image])


def _person(offset_x, phase):
    points = np.zeros((134, 2))
    scores = np.zeros(134)
    points[[2, 5]] = [[offset_x + 42, 155], [offset_x + 100, 152]]
    points[[3, 4, 6, 7]] = [[offset_x + 36, 200 + phase], [offset_x + 28, 210 + phase],
                              [offset_x + 120, 201 - phase], [offset_x + 131, 207 - phase]]
    points[24:28] = [[offset_x + 61, 79], [offset_x + 81, 83], [offset_x + 71, 100], [offset_x + 77, 112]]
    points[92:101] = [[offset_x + 35 + 4 * i, 240 + i + phase] for i in range(9)]
    points[90] = [510, 510]
    scores[90] = 0.29
    scores[2:8] = scores[24:28] = scores[92:101] = 0.81
    return {"box_xyxy": [offset_x, 40, offset_x + 175, 500],
            "points": points.tolist(), "scores": scores.tolist()}


class FixtureWorker:
    def __init__(self, python, *, device):
        self.identity = {"device": device}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def detect(self, image):
        flag, seed, _ = image.getpixel((0, 0))
        people = [] if flag == 120 else [_person(35 + 235 * index, seed % 7) for index in range(flag)]
        return {"people": people, "raw_detections": len(people)}


@pytest.fixture
def generation_runtime(monkeypatch):
    from src.pose_control.qwen21_full.native_rl import pose_worker
    from src.pose_control.qwen21_semantic_rl import runtime

    pipe = FixturePipeline()
    loads = []

    def load(cfg, device, *, train_lora):
        loads.append((device, train_lora))
        return pipe, cfg.base_manifest_sha256, "pinned-policy", None

    monkeypatch.setattr(runtime, "load_pipeline", load)
    monkeypatch.setattr(pose_worker, "SDPoseWorker", FixtureWorker)
    return pipe, loads


def test_dataset_binds_assets_pose_driver_and_balanced_candidates(tmp_path, generation_runtime):
    from src.pose_control.qwen21_semantic_rl.synthetic_data import make_dataset

    cfg = load_config()
    cfg.seed = 117
    pipe, loads = generation_runtime
    output = tmp_path / "corpus"
    manifest = make_dataset(cfg, output=output, device="cpu", sdpose_python=Path(sys.executable),
                            sources_per_scene=2, candidates_per_group=6)

    assert loads == [("cpu", False)]
    assert manifest == json.loads((output / "manifest.json").read_bytes())
    assert manifest["schema"] == "semantic_judge_stage1_v1"
    assert "profile" not in manifest
    assert manifest["manifest_sha256"] == sha256_json({k: v for k, v in manifest.items() if k != "manifest_sha256"})
    assert manifest["base_manifest_sha256"] == cfg.base_manifest_sha256
    assert manifest["hw"] == [512, 512] and manifest["pose_backend"] == "sdpose" and manifest["seed"] == 117
    assert [g["scene"] for g in manifest["groups"]] == ["single", "single", "dual", "dual"]
    assert len({c["candidate_id"] for g in manifest["groups"] for c in g["candidates"]}) == 24
    assert len({seed for seed, _, _ in pipe.calls}) == len(pipe.calls) == 28
    assert pipe.calls[0][0] == cfg.seed

    edit_inputs = {seed: images for seed, _, images in pipe.calls if images is not None}
    for idx, group in enumerate(manifest["groups"]):
        sibling = manifest["groups"][idx ^ 1]
        assert group["driver_source_id"] == sibling["source_id"]
        assert group["source"]["upload_class"] == "synthetic_qwen_t2i"
        assert group["pose"]["upload_class"] == "pose_skeleton_render"
        assert len(group["target_people"]) == (1 if group["scene"] == "single" else 2)
        assert sorted(c["steps"] for c in group["candidates"]) == [6, 6, 8, 8, 20, 20]

        for asset in (group["source"], group["pose"], *(c["image"] for c in group["candidates"])):
            assert not Path(asset["path"]).is_absolute()
            assert sha256_bytes((output / asset["path"]).read_bytes()) == asset["sha256"]
        with Image.open(output / group["source"]["path"]) as source, Image.open(output / group["pose"]["path"]) as pose:
            assert pose.getpixel((510, 510)) == (0, 0, 0)
            assert pose.getpixel((35 + 61, 79)) != (0, 0, 0)
            if group["scene"] == "dual":
                assert pose.getpixel((35 + 235 + 61, 79)) != (0, 0, 0)
            for candidate in group["candidates"]:
                assert candidate["people"] == []
                origin, guide = edit_inputs[candidate["seed"]]
                assert origin.tobytes() == source.tobytes() and guide.tobytes() == pose.tobytes()

    with pytest.raises(FileExistsError):
        make_dataset(cfg, output=output, device="cpu", sdpose_python=Path(sys.executable), sources_per_scene=2)
    assert len(pipe.calls) == 28


def test_ineligible_source_attempts_are_bounded_and_saved(tmp_path, generation_runtime, monkeypatch):
    from src.pose_control.qwen21_semantic_rl.synthetic_data import make_dataset

    pipe, _ = generation_runtime
    monkeypatch.setattr(FixtureWorker, "detect", lambda self, image: {"people": [], "raw_detections": 0})
    output = tmp_path / "failed-corpus"

    with pytest.raises(RuntimeError, match="single.*accepted 0 of 2"):
        make_dataset(load_config(), output=output, device="cpu", sdpose_python=Path(sys.executable),
                     sources_per_scene=2, candidates_per_group=1, seed=70)

    attempts = [json.loads(line) for line in (output / "source_attempts.jsonl").read_text().splitlines()]
    assert 2 < len(attempts) <= 12
    assert len(pipe.calls) == len(attempts)
    assert all(row["status"] == "rejected" for row in attempts)
    assert all((output / row["source"]["path"]).is_file() for row in attempts)
    assert not (output / "manifest.json").exists()


def test_contact_profile_requires_real_interaction_anchors(tmp_path, generation_runtime, monkeypatch):
    from src.pose_control.qwen21_semantic_rl.study_pose import build_anchors
    from src.pose_control.qwen21_semantic_rl.synthetic_data import make_dataset

    detect_original = FixtureWorker.detect
    source_detections = 0

    def detect_contact(worker, image):
        nonlocal source_detections
        result = detect_original(worker, image)
        people = result["people"]
        if len(people) != 2:
            return result
        source_detections += 1
        if source_detections > 1:
            for person, wrist_x in zip(people, (230, 280), strict=True):
                wrist = np.array([wrist_x, 248 + source_detections])
                hand = np.asarray(person["points"][92:101])
                person["points"][92:101] = (hand - hand[0] + wrist).tolist()
                person["points"][7] = wrist.tolist()
        return result

    monkeypatch.setattr(FixtureWorker, "detect", detect_contact)
    pipe, _ = generation_runtime
    cfg = load_config()
    output = tmp_path / "contact-corpus"
    manifest = make_dataset(cfg, output=output, device="cpu", sdpose_python=Path(sys.executable),
                            sources_per_scene=2, candidates_per_group=3, profile="dual-contact")

    assert manifest["profile"] == "dual-contact"
    assert manifest["manifest_sha256"] == sha256_json({k: v for k, v in manifest.items() if k != "manifest_sha256"})
    assert len(manifest["groups"]) == 2
    for group in manifest["groups"]:
        assert group["scene"] == "dual" and group["group_id"].startswith("dual-contact-")
        assert any(spec.body_part == "interaction" for spec in
                   build_anchors(group["target_people"], hw=(512, 512), cfg=cfg.region))
        assert [c["steps"] for c in group["candidates"]] == [6, 8, 20]
        assert all(c["candidate_id"].startswith("dual-contact-") for c in group["candidates"])

    attempts = [json.loads(line) for line in (output / "source_attempts.jsonl").read_text().splitlines()]
    assert [row["status"] for row in attempts] == ["rejected", "accepted", "accepted"]
    assert attempts[0]["reason"] == "interaction_ineligible"
    assert all((output / row["source"]["path"]).is_file() for row in attempts)
    assert len(pipe.calls) == 9
    assert len(set(pipe.prompts[:3])) == 3


def test_contact_profile_rejects_far_hands_until_bounded_attempts_run_out(tmp_path, generation_runtime):
    from src.pose_control.qwen21_semantic_rl.synthetic_data import make_dataset

    pipe, _ = generation_runtime
    output = tmp_path / "ineligible-contact-corpus"
    with pytest.raises(RuntimeError, match="dual-contact.*accepted 0 of 2"):
        make_dataset(load_config(), output=output, device="cpu", sdpose_python=Path(sys.executable),
                     sources_per_scene=2, candidates_per_group=3, profile="dual-contact")

    attempts = [json.loads(line) for line in (output / "source_attempts.jsonl").read_text().splitlines()]
    assert 2 < len(attempts) == len(pipe.calls) <= 24
    assert all(row["reason"] == "interaction_ineligible" for row in attempts)
    assert all(images is None for _, _, images in pipe.calls)
    assert not (output / "manifest.json").exists()
