from importlib.util import find_spec
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from src.pose_control.qwen21_full.native_rl.rewards import RewardTarget
from src.pose_control.qwen21_semantic_rl.config import SemanticRLConfig, sha256_bytes, sha256_json
from src.pose_control.qwen21_semantic_rl.lora import lora_parameters_digest


_HW = (64, 64)
_PROMPT = "Move the fictional person to the target pose."


def _person():
    points = [[0.0, 0.0] for _ in range(134)]
    scores = [0.0] * 134
    for slot, xy in {0: [31, 10], 2: [45, 22], 5: [18, 22], 8: [42, 37], 11: [22, 37]}.items():
        points[slot], scores[slot] = xy, 0.91
    return {"points": points, "scores": scores, "box_xyxy": [12, 7, 53, 56]}


def _catalog(tmp_path, cfg, *, driver_geometry=False):
    def asset(label, color, upload_class):
        path = tmp_path / f"{label}.png"
        Image.new("RGB", _HW[::-1], color).save(path)
        return {"path": path.name, "sha256": sha256_bytes(path.read_bytes()), "upload_class": upload_class}

    groups = []
    for name, color in (("train-001", (140, 7, 9)), ("holdout-001", (45, 4, 3))):
        groups.append({
            "group_id": name,
            "scene": "single",
            "prompt": _PROMPT,
            "source": asset(f"{name}-source", color, "synthetic_qwen_t2i"),
            "pose": asset(f"{name}-pose", (50, 250, 40), "pose_skeleton_render"),
            "target_people": [_person()],
            "critique": "Untrusted feedback field must never become a prompt.",
            "candidates": [{
                "candidate_id": f"{name}-candidate", "seed": 7, "steps": 6,
                "people": [_person()],
                "image": asset(f"{name}-candidate", (90, 80, 60), "synthetic_qwen_t2i"),
            }],
        })
    if driver_geometry:
        for group, driver in zip(groups, reversed(groups), strict=True):
            group["driver_source_sha256"] = driver["source"]["sha256"]
    raw = {"schema": "semantic_judge_stage1_v1", "base_manifest_sha256": cfg.base_manifest_sha256,
           "pose_backend": "sdpose", "hw": _HW, "seed": 15, "groups": groups}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({**raw, "manifest_sha256": sha256_json(raw)}), encoding="utf-8")
    return path


@pytest.fixture
def _evaluation_runtime(monkeypatch):
    from src.pose_control.qwen21_semantic_rl import evaluation

    events = SimpleNamespace(loads=[], swaps=[], colors={}, generations=[], scored=[], worker_calls=[], noise_changes=False)

    def _adapter():
        return torch.nn.ModuleDict({"semantic_rl": torch.nn.Linear(1, 1, bias=False)})

    class Worker:
        def __init__(self, executable, *, device):
            self.device = device

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def detect(self, image):
            events.worker_calls.append(image.getpixel((0, 0)))
            return {"people": [_person()], "raw_detections": 1}

    def load(cfg, device, *, train_lora):
        events.loads.append((cfg.lora.init_from, cfg.lora.init_sha256, train_lora))
        # A real injection names its adapter tensors, which the arm digest then fingerprints.
        transformer = torch.nn.Module()
        transformer.color = (108, 108, 108) if len(events.loads) == 1 else (220, 220, 220)
        report = None
        if train_lora:
            transformer.block = torch.nn.Module()
            transformer.block.lora_A, transformer.block.lora_B = _adapter(), _adapter()
            report = {"init_sha256": cfg.lora.init_sha256, "lora_digest": lora_parameters_digest(transformer)}
        return SimpleNamespace(transformer=transformer), cfg.base_manifest_sha256, f"policy-{len(events.loads)}", report

    def swap(transformer, path, *, sha256, adapter_name):
        from src.pose_control.qwen21_semantic_rl.lora import lora_parameters_digest

        events.swaps.append((Path(path).name, sha256, adapter_name))
        with torch.no_grad():
            for adapter in (transformer.block.lora_A, transformer.block.lora_B):
                adapter["semantic_rl"].weight.add_(1.0)
        transformer.color = events.colors.get(Path(path).name, (160, 160, 160))
        digest = lora_parameters_digest(transformer)
        return {"path": str(path), "sha256": sha256, "lora_digest": digest, "tensor_count": 2}

    def generate(pipe, **kwargs):
        events.generations.append(kwargs)
        image = Image.new("RGB", kwargs["hw"][::-1], pipe.transformer.color)
        refs = [{"role": role, "path": str(kwargs[role].resolve()), "sha256": sha256_bytes(kwargs[role].read_bytes())}
                for role in ("source", "pose")]
        condition = {"prompt": kwargs["prompt"], "references": refs, "target_hw": list(kwargs["hw"]),
                     "base_manifest_sha256": kwargs["base_sha256"]}
        condition["condition_sha256"] = sha256_json(condition)
        steps, seed = kwargs["steps"], kwargs["seed"]
        noise_sha = sha256_json({"seed": seed, "mismatch": events.noise_changes and len(events.loads) > 1})
        sigmas = [i / steps for i in range(steps, 0, -1)]
        return image, {"mode": kwargs["mode"], "seed": seed, "steps": steps, "sampler": "official_kv_euler",
                       "policy_version": kwargs["policy_version"], "base_manifest_sha256": kwargs["base_sha256"],
                       "condition_sha256": condition["condition_sha256"], "condition": condition,
                       "reference_roles": ["source", "pose"], "initial_noise_sha256": noise_sha,
                       "rgb_sha256": sha256_bytes(image.tobytes()), "error_mask": None,
                       "schedule": {"requested_sigmas": sigmas, "sigmas": [*sigmas, 0],
                                    "timesteps": [value * 1000 for value in sigmas], "true_cfg_scale": 1.0,
                                    "use_kv_cache": True}}

    def score(image, people, target, bank, *, judge_data):
        events.scored.append((people, target, judge_data))
        pose = 0.85 if image.getpixel((0, 0))[0] > 150 else 0.6
        background = (target.background.score(image)["background_reward"] if target.background else None)
        return {"pose": pose, "identity": 0.77, "background": background, "person_count": None, "overall": None}, {
            "id_eligible": 1, "id_missing": 0, "detections": 1, "matched_people": 1,
            "background_status": target.background_status,
        }

    monkeypatch.setattr(evaluation, "SDPoseWorker", Worker)
    monkeypatch.setattr(evaluation, "load_pipeline", load)
    monkeypatch.setattr(evaluation, "load_lora_weights", swap)
    monkeypatch.setattr(evaluation, "generate_correction", generate)
    monkeypatch.setattr(evaluation, "load_reward_bank", lambda root, worker: (
        SimpleNamespace(pose=worker), {"pose_backend": "sdpose", "estimator": "fixture"}
    ))
    monkeypatch.setattr(evaluation, "build_reward_target",
                        lambda source, people, bank, *, hw, foreground=None, target_canvas=None, source_canvas=None,
                               person_mapping=None: RewardTarget(
                            (), (), hw, background_status="foreground_support_missing"
                        ))
    monkeypatch.setattr(evaluation, "score_global_rewards", score)
    return events


def _pinned(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(f"fixture LoRA {name}".encode())
    return path, sha256_bytes(path.read_bytes())


def _args(tmp_path, manifest):
    return dict(manifests=[manifest], group_ids=["holdout-001"], output=tmp_path / "run",
                sdpose_python=Path("fixture-python"), device="cpu", seed=501, steps=3)


def test_native_e11_is_explicitly_deferred():
    assert find_spec("src.pose_control.qwen21_semantic_rl.evaluation") is not None
    from src.pose_control.qwen21_semantic_rl.evaluation import NativeCompositionEvaluator

    assert hasattr(NativeCompositionEvaluator, "__call__")


def test_eval_holds_output_role_seed_and_schedule_constant_across_policies(tmp_path, _evaluation_runtime):
    from src.pose_control.qwen21_semantic_rl.evaluation import run_eval

    cfg = SemanticRLConfig(models_root=str(tmp_path / "models"))
    student, student_sha = _pinned(tmp_path, "student.safetensors")
    baseline, baseline_sha = _pinned(tmp_path, "baseline.safetensors")
    cfg.lora.init_from, cfg.lora.init_sha256 = str(student), student_sha
    manifest = _catalog(tmp_path, cfg)
    kwargs = _args(tmp_path, manifest)
    report = run_eval(cfg, **kwargs, baseline_weights=baseline, baseline_sha=baseline_sha)
    assert {row[1] for row in _evaluation_runtime.loads} == {student_sha, baseline_sha}
    requests = _evaluation_runtime.generations
    assert len(requests) == 2
    assert all(request["prompt"] == _PROMPT and request["mode"] == "prompt_only" for request in requests)
    assert all(request["seed"] == 501 and request["steps"] == 3 for request in requests)
    assert all(request["failed"] is None and request.get("interaction") is None for request in requests)
    assert all(request["source"].name == "holdout-001-source.png" for request in requests)
    assert all(judge_data is None for _, _, judge_data in _evaluation_runtime.scored)
    assert report["judge_applied"] is False
    assert report["native_composition"]["status"] == "deferred"
    assert report["policies"]["student"]["lora"]["sha256"] == student_sha
    assert report["policies"]["baseline"]["lora"]["sha256"] == baseline_sha
    assert len(report["groups"]) == 1 and report["groups"][0]["group_id"] == "holdout-001"
    for name, color in (("baseline", 108), ("student", 220)):
        row = report["groups"][0]["arms"][name]
        path = kwargs["output"] / row["image"]["path"]
        assert row["image"]["sha256"] == sha256_bytes(path.read_bytes())
        with Image.open(path) as result:
            assert result.mode == "RGB" and result.getpixel((0, 0))[0] == color
    assert "preview.png" in (kwargs["output"] / "eval.md").read_text(encoding="utf-8")
    assert (kwargs["output"] / "groups" / "holdout-001" / "metrics.json").is_file()
    with pytest.raises(FileExistsError):
        run_eval(cfg, **kwargs, baseline_weights=baseline, baseline_sha=baseline_sha)


def test_eval_base_mode_is_frozen_and_does_not_initialize_a_random_lora(tmp_path, _evaluation_runtime):
    from src.pose_control.qwen21_semantic_rl.evaluation import run_eval

    cfg = SemanticRLConfig(models_root=str(tmp_path / "models"))
    report = run_eval(cfg, **_args(tmp_path, _catalog(tmp_path, cfg)))
    assert _evaluation_runtime.loads == [(None, None, False)]
    assert report["policies"]["student"]["lora"] is None
    assert report["groups"][0]["background"]["status"] == "foreground_support_missing"


def test_eval_rejects_unpinned_weights_or_unknown_holdout_before_model_loading(tmp_path, _evaluation_runtime):
    from src.pose_control.qwen21_semantic_rl.evaluation import run_eval

    cfg = SemanticRLConfig(models_root=str(tmp_path / "models"))
    manifest = _catalog(tmp_path, cfg)
    baseline, digest = _pinned(tmp_path, "baseline.safetensors")
    with pytest.raises(ValueError, match="baseline"):
        run_eval(cfg, **_args(tmp_path, manifest), baseline_weights=baseline)
    cfg.lora.init_from, cfg.lora.init_sha256 = str(baseline), "0" * 64
    with pytest.raises(ValueError, match="SHA256"):
        run_eval(cfg, **_args(tmp_path, manifest))
    cfg.lora.init_sha256 = digest
    with pytest.raises(ValueError, match="group"):
        run_eval(cfg, **dict(_args(tmp_path, manifest), group_ids=["not-in-catalog"]))
    assert not _evaluation_runtime.loads and not (tmp_path / "run").exists()


def test_eval_records_verified_training_parent_chain(tmp_path, _evaluation_runtime):
    from src.pose_control.qwen21_semantic_rl.evaluation import run_eval

    cfg = SemanticRLConfig(models_root=str(tmp_path / "models"))
    directory = tmp_path / "student-checkpoint"
    directory.mkdir()
    weights, digest = _pinned(directory, "pytorch_lora_weights.safetensors")
    cfg.lora.init_from, cfg.lora.init_sha256 = str(weights), digest
    parent = {"commit_sha256": "7" * 64, "step": 2}
    commit = {
        "schema": "semantic_rl_checkpoint_v1", "base_manifest_sha256": cfg.base_manifest_sha256,
        "files": {weights.name: digest, "training.pt": "1" * 64}, "step": 3,
        "run_signature": "2" * 64, "policy_version": "3" * 64, "parent": parent,
    }
    commit["commit_sha256"] = sha256_json(commit)
    (directory / ".commit.json").write_text(json.dumps(commit), encoding="utf-8")

    report = run_eval(cfg, **_args(tmp_path, _catalog(tmp_path, cfg)))

    recorded = report["policies"]["student"]["lora"]["checkpoint"]
    assert recorded["commit_sha256"] == commit["commit_sha256"]
    assert recorded["parent"] == parent and recorded["step"] == 3


def test_eval_rejects_nonidentical_initial_noise_across_arms(tmp_path, _evaluation_runtime):
    from src.pose_control.qwen21_semantic_rl.evaluation import run_eval

    cfg = SemanticRLConfig(models_root=str(tmp_path / "models"))
    manifest = _catalog(tmp_path, cfg)
    baseline, baseline_sha = _pinned(tmp_path, "baseline.safetensors")
    _evaluation_runtime.noise_changes = True
    with pytest.raises(ValueError, match="noise"):
        run_eval(cfg, **_args(tmp_path, manifest), baseline_weights=baseline, baseline_sha=baseline_sha)
    assert not (tmp_path / "run" / "eval.json").exists()


@pytest.mark.parametrize("use_installed_path", [False, True])
def test_segmented_eval_uses_driver_for_geometry_only(tmp_path, _evaluation_runtime, monkeypatch, use_installed_path):
    from src.pose_control.qwen21_semantic_rl import evaluation

    cfg = SemanticRLConfig(models_root=str(tmp_path / "models"))
    manifest = _catalog(tmp_path, cfg, driver_geometry=True)
    model = Path(cfg.models_root) / evaluation.SEGMENT_MODEL_RELATIVE
    if use_installed_path:
        model = tmp_path / "installed" / "yolo11x-seg.pt"
        monkeypatch.setattr(evaluation, "INSTALLED_SEGMENT_MODEL", model, raising=False)
    model.parent.mkdir(parents=True)
    model.write_bytes(b"fake frozen segmenter")
    paths = []

    class Segmenter:
        def __init__(self, path, expected_sha256, *, device):
            assert path == model and expected_sha256 == evaluation.SEGMENT_MODEL_SHA256

        def segment(self, image, people):
            paths.append(image.getpixel((0, 0)))
            mask = np.zeros(_HW, dtype=bool)
            mask[26:33, 26:33] = True
            return mask, {"status": "ok"}

    monkeypatch.setattr(evaluation, "PersonForegroundSegmenter", Segmenter)
    report = evaluation.run_eval(cfg, **_args(tmp_path, manifest))
    assert paths == [(45, 4, 3), (140, 7, 9)]
    assert _evaluation_runtime.generations[0]["source"].name == "holdout-001-source.png"
    target = _evaluation_runtime.scored[0][1]
    assert tuple(target.background.pixels[0, 0]) == (45, 4, 3)
    assert report["groups"][0]["background"]["status"] == "aligned"
    assert report["groups"][0]["background"]["method"] == "segmented_source_a_support"


def test_eval_arms_share_one_pipeline_and_pair_each_arm_against_the_first(tmp_path, _evaluation_runtime):
    from src.pose_control.qwen21_semantic_rl.evaluation import run_eval_arms

    cfg = SemanticRLConfig(models_root=str(tmp_path / "models"))
    manifest = _catalog(tmp_path, cfg)
    initial, initial_sha = _pinned(tmp_path, "initial.safetensors")
    trained, trained_sha = _pinned(tmp_path, "rl.safetensors")
    _evaluation_runtime.colors = {"initial.safetensors": (108, 108, 108), "rl.safetensors": (220, 220, 220)}

    report = run_eval_arms(cfg, **_args(tmp_path, manifest), arms=[
        ("initial", initial, initial_sha), ("rl", trained, trained_sha),
    ])

    # The first LoRA arm opens the pipeline; the second only swaps its adapter tensors.
    assert len(_evaluation_runtime.loads) == 1
    assert _evaluation_runtime.swaps == [("rl.safetensors", trained_sha, cfg.lora.adapter_name)]
    assert [request["seed"] for request in _evaluation_runtime.generations] == [501, 501]
    assert report["reference_arm"] == "initial"
    assert list(report["policies"]) == ["initial", "rl"] == list(report["groups"][0]["arms"])
    assert report["policies"]["initial"]["loading"]["mode"] == "pipeline_load"
    assert report["policies"]["rl"]["loading"]["mode"] == "in_place"
    assert report["policies"]["rl"]["policy_version"] != report["policies"]["initial"]["policy_version"]
    assert report["policies"]["rl"]["lora"]["sha256"] == trained_sha
    assert report["summary"]["initial"]["pose_oks"]["mean"] == pytest.approx(0.6)
    assert report["summary"]["rl_minus_initial"]["pose_oks"]["mean"] == pytest.approx(0.25)
    assert report["summary"]["rl_minus_initial"]["pose_oks"]["measured_groups"] == 1
    group = report["groups"][0]
    assert group["arms"]["initial"]["fairness"] == group["arms"]["rl"]["fairness"]
    with Image.open(tmp_path / "run" / group["preview"]["path"]) as preview:
        assert preview.width > 3 * 250
    assert not (tmp_path / "run" / "eval.md").exists()
    with pytest.raises(FileExistsError):
        run_eval_arms(cfg, **_args(tmp_path, manifest), arms=[("initial", initial, initial_sha)])


def test_eval_arms_opens_a_base_arm_once_and_pairs_every_lora_arm_against_the_first(tmp_path, _evaluation_runtime):
    from src.pose_control.qwen21_semantic_rl.evaluation import run_eval_arms

    cfg = SemanticRLConfig(models_root=str(tmp_path / "models"))
    manifest = _catalog(tmp_path, cfg)
    trained, trained_sha = _pinned(tmp_path, "rl.safetensors")
    with pytest.raises(ValueError, match="base arm"):
        run_eval_arms(cfg, **_args(tmp_path, manifest), arms=[
            ("base", None, None), ("rl", trained, trained_sha), ("again", None, None),
        ])
    assert not _evaluation_runtime.loads and not _evaluation_runtime.swaps

    # The frozen base is rendered with its own pipeline wherever it is listed.
    report = run_eval_arms(cfg, **_args(tmp_path, manifest), arms=[("rl", trained, trained_sha), ("base", None, None)])
    assert [load[2] for load in _evaluation_runtime.loads] == [False, True]
    assert list(report["policies"]) == ["rl", "base"] == list(report["groups"][0]["arms"])
    assert report["policies"]["base"]["lora"] is None
    assert report["policies"]["rl"]["loading"]["mode"] == "pipeline_load"
    assert not _evaluation_runtime.swaps
    assert report["reference_arm"] == "rl"
    assert report["summary"]["base_minus_rl"]["pose_oks"]["mean"] == pytest.approx(-0.25)
    assert "rl_minus_rl" not in report["summary"]
