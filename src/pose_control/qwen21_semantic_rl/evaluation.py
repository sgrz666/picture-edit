"""Feedback-free Qwen evaluation with fixed conditions and independent local metrics."""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import statistics
from typing import Protocol

from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch

from src.data.canvas_contract import CanvasSpec
from src.pose_control.qwen21_full.frozen_bfs_lora import _file_sha256
from src.pose_control.qwen21_full.native_rl.pose_worker import SDPoseWorker
from src.pose_control.qwen21_full.native_rl.rewards import RewardTarget
from src.pose_control.rl_schedule import DENOISING_STEPS

from .catalog import load_source_canvas, load_target_canvas, group_foreground
from .correspondence import correspondence, task_prompt
from .checkpoint import COMMIT_FILENAME, SCHEMA as CHECKPOINT_SCHEMA, _is_sha256
from .config import SemanticRLConfig, claim_directory, sha256_bytes, sha256_json
from .correction import generate_correction
from .judge.auth import ImageAsset
from .judge_study import _asset, POSE_UPLOAD_CLASS, content_class
from .lora import load_lora_weights, lora_parameters_digest, select_trainable_and_frozen
from .output_image import save_generated
from .rewards import build_reward_target, load_reward_bank, score_global_rewards
from .runtime import load_pipeline
from .segmented_review import _catalog_geometry, _segment_background
from .source_foreground import PersonForegroundSegmenter
from .spatial_rl import _read_image, _selected_groups, _write_json
from .study_pose import build_anchors, match_candidate
from .local_signals import anatomy_coverage, anatomy_targets, endpoint_score
from .synthetic_data import _write_image


SEGMENT_MODEL_RELATIVE = Path("home-models/ultralytics/yolo11x-seg.pt")
SEGMENT_MODEL_SHA256 = "4e53a5f5fd3ee2ae3361c62169c6bb3ed4ae251dd0e57606e230955aa52d919c"
INSTALLED_SEGMENT_MODEL = Path("/data/shangguanrz/models") / SEGMENT_MODEL_RELATIVE
_METRICS = {
    "pose_oks": "Body17 OKS",
    "identity_cosine": "glintr100 余弦",
    "background": "Source A 背景",
    "hand_plausibility": "手部合理性",
    "hands_placement": "Hands42 整图位置",
    "hands_gesture": "Hands42 相对腕点手势",
    "worst_endpoint": "最差可见腕踝位置",
    "target_hand_structure": "目标端可测手部结构",
    "person_count": "双人人数正确率",
}
_ARM_NAMES = {"baseline": "基线", "student": "Student"}


class NativeCompositionEvaluator(Protocol):
    """Deferred E11 entry point for a separately verified frozen Native runtime."""

    def __call__(
        self, *, source: Path, pose: Path, prompt: str, hw: tuple[int, int], seed: int, steps: int,
        device: str, base_sha256: str, lora_weights: Path, lora_sha256: str,
        native_checkpoint: Path, native_sha256: str,
    ) -> tuple[Image.Image, dict]: ...


@dataclass(frozen=True)
class _Case:
    group_id: str
    scene: str
    hw: tuple[int, int]
    prompt: str
    manifest_sha256: str
    source: ImageAsset
    pose: ImageAsset
    target_people: list[dict]
    target_canvas: CanvasSpec | None = None
    source_canvas: CanvasSpec | None = None
    person_mapping: list | None = None
    foreground: dict | None = None


def _pinned_lora(
    path: str | Path | None, expected_sha: str | None, *, arm: str, base_sha: str,
) -> dict | None:
    if path is None and expected_sha is None:
        return None
    if path is None or not _is_sha256(expected_sha):
        raise ValueError(f"Evaluation {arm} needs both a LoRA path and its pinned SHA256")
    resolved = Path(path).resolve(strict=True)
    digest = _file_sha256(resolved)
    if digest != expected_sha:
        raise ValueError(f"Evaluation {arm} LoRA SHA256 differs")
    provenance = {"path": str(resolved), "sha256": digest}
    marker = resolved.parent / COMMIT_FILENAME
    if marker.is_file():
        commit = json.loads(marker.read_bytes())
        if isinstance(commit, dict) and commit.get("schema") == CHECKPOINT_SCHEMA:
            expected = sha256_json({key: value for key, value in commit.items() if key != "commit_sha256"})
            if (commit.get("commit_sha256") != expected or commit.get("base_manifest_sha256") != base_sha
                    or commit.get("files", {}).get(resolved.name) != digest):
                raise ValueError(f"Evaluation {arm} checkpoint commit does not bind the pinned LoRA and base")
            provenance["checkpoint"] = {
                **{key: commit.get(key) for key in (
                    "commit_sha256", "policy_version", "step", "run_signature", "lora_digest", "initialization", "parent",
                )},
                "path": str(marker),
            }
    return provenance


def _cases(cfg: SemanticRLConfig, manifests: list[Path], group_ids: list[str]) -> list[_Case]:
    return [
        _Case(
            group["group_id"], group["scene"], tuple(group["hw"]), task_prompt(group), catalog_sha,
            _asset(root, group["source"], "source", content_class(group)),
            _asset(root, group["pose"], "pose", POSE_UPLOAD_CLASS), group["target_people"],
            load_target_canvas(group), load_source_canvas(group), correspondence(group), group_foreground(root, group),
        )
        for group, root, catalog_sha in _selected_groups(manifests, group_ids, cfg)
    ]


def _segmentation_plan(cfg: SemanticRLConfig, manifests: list[Path], cases: list[_Case], device: str):
    path = Path(cfg.models_root) / SEGMENT_MODEL_RELATIVE
    if not path.is_file():
        path = INSTALLED_SEGMENT_MODEL
    if not path.is_file():
        return None, {}, "segmentation_checkpoint_unavailable"
    declared = set()
    for manifest in manifests:
        catalog = json.loads(manifest.read_bytes())
        declared.update((catalog["manifest_sha256"], group["group_id"]) for group in catalog["groups"]
                        if group.get("driver_source_sha256"))
    qualified = [case for case in cases if (case.manifest_sha256, case.group_id) in declared]
    if not qualified:
        return None, {}, "target_driver_unavailable"
    bindings = _catalog_geometry(cfg, [(manifest, None, None) for manifest in manifests], qualified)
    return PersonForegroundSegmenter(path, SEGMENT_MODEL_SHA256, device=device), bindings, "target_driver_unavailable"


def _evaluation_targets(cases: list[_Case], bank, segmenter, bindings: dict, fallback: str):
    targets, evidence = {}, {}
    for case in cases:
        source = _read_image(case.source)
        target = build_reward_target(source, case.target_people, bank, hw=case.hw,
                                     target_canvas=case.target_canvas, source_canvas=case.source_canvas,
                                     person_mapping=case.person_mapping, foreground=case.foreground)
        binding = bindings.get(case.group_id)
        if binding is None or case.foreground is not None:
            background = target.background
            record = {
                "method": "segmented_source_a_support" if case.foreground is not None else "conservative_person_boxes",
                "reason": None if case.foreground is not None else fallback, "status": target.background_status,
                "background_support_sha256": sha256_bytes(background.support.tobytes()) if background else None,
                "support_pixels": int(background.support.sum()) if background else None,
            }
        else:
            background, record = _segment_background(case, binding["source_people"], binding["driver"], segmenter)
            status = record["background_status"]
            record = {
                **record, "method": "segmented_source_a_support", "status": status,
                "source_geometry_group_id": binding["source_geometry_group_id"],
                "driver_group_id": binding["driver_group_id"],
            }
            target = replace(target, background=background, background_status=status)
        targets[case.group_id] = target
        evidence[case.group_id] = record
    return targets, evidence


def _verified_trace(
    trace: dict, image: Image.Image, case: _Case, *, seed: int, steps: int, policy: str, base_sha: str,
) -> dict:
    condition = trace["condition"]
    refs = [(ref["role"], Path(ref["path"]), ref["sha256"]) for ref in condition["references"]]
    expected = [("source", case.source.path, case.source.sha256), ("pose", case.pose.path, case.pose.sha256)]
    schedule = trace["schedule"]
    if (trace.get("mode") != "prompt_only" or trace.get("reference_roles") != ["source", "pose"]
            or trace.get("error_mask") is not None or refs != expected or condition["prompt"] != case.prompt
            or condition["target_hw"] != list(case.hw) or trace["seed"] != seed or trace["steps"] != steps
            or trace["policy_version"] != policy or trace["base_manifest_sha256"] != base_sha
            or condition["base_manifest_sha256"] != base_sha
            or trace["condition_sha256"] != condition["condition_sha256"]
            or not _is_sha256(trace["condition_sha256"]) or not _is_sha256(trace["initial_noise_sha256"])
            or schedule["requested_sigmas"] != [i / steps for i in range(steps, 0, -1)]
            or len(schedule["timesteps"]) != steps or len(schedule["sigmas"]) != steps + 1
            or image.mode != "RGB" or image.size != case.hw[::-1]
            or sha256_bytes(image.tobytes()) != trace["rgb_sha256"]):
        raise ValueError("Evaluation sampler trace does not bind the original feedback-free condition")
    return {
        "condition_sha256": trace["condition_sha256"], "initial_noise_sha256": trace["initial_noise_sha256"],
        "sampler": trace["sampler"], "schedule": schedule,
    }


def _measure(image: Image.Image, case: _Case, target: RewardTarget, bank, cfg: SemanticRLConfig) -> tuple[dict, dict]:
    eligible = anatomy_targets(target.poses, cfg.region)
    detection = bank.pose.detect(image)
    anchors = build_anchors(case.target_people, hw=case.hw, cfg=cfg.region)
    references = match_candidate(case.target_people, detection["people"], anchors, hw=case.hw, cfg=cfg.region)
    scores, details = score_global_rewards(image, detection["people"], target, bank, judge_data=None)
    if scores["overall"] is not None:
        raise RuntimeError("Feedback-free evaluation metrics unexpectedly include a Judge score")
    hands = [references[spec.region_id] for spec in anchors
             if spec.expected_visible and spec.body_part in ("left_hand", "right_hand")]
    observed = [row["hand_plausibility"] for row in hands if row["hand_plausibility"] is not None]
    identity = scores["identity"]
    worst, endpoints = endpoint_score(target.poses, detection["people"], case.hw)
    structure = anatomy_coverage(eligible, references)
    measurable = [row["score"] for row in structure.values() if row["score"] is not None]
    return {
        "target_hand_structure": statistics.fmean(measurable) if eligible and len(measurable) == len(eligible) else None,
        "target_hand_structure_details": structure,
        "worst_endpoint": worst, "endpoint_scores": endpoints,
        "hands_placement": details.get("hands_placement"),
        "hands_gesture": details.get("hands_gesture"),
        "hands_geometry_coverage": {"placement": details.get("eligible_hands", 0),
                                    "gesture": details.get("eligible_gestures", 0)},
        "pose_oks": scores["pose"],
        "pose_pck_002": details.get("pck_002"),
        "pose_joint_recall": details.get("joint_recall"),
        "matched_people": details["matched_people"],
        "person_count": scores.get("person_count"),
        "pose_detections": details["detections"], "raw_detections": detection.get("raw_detections"),
        "identity_cosine": 2 * identity - 1 if identity is not None and details["id_missing"] == 0 else None,
        "identity_eligible": details["id_eligible"], "identity_missing": details["id_missing"],
        "background": scores["background"], "background_reference": "source_a", "background_source_index": 0,
        "background_status": target.background_status,
        "background_l1": details.get("background_l1"), "background_mse": details.get("background_mse"),
        "hand_plausibility": statistics.fmean(observed) if hands and len(hands) == len(observed) else None,
        "hand_plausibility_coverage": {
            "eligible": len(hands), "scored": len(observed),
            "candidate_misses": sum(not row["detectable"] for row in hands),
        },
    }, references


def _open_arm(cfg, lora, *, device, pipe=None):
    """Return ``(pipe, base_sha, policy, loading)`` carrying one arm's weights.

    ``pipe`` reuses a live LoRA pipeline by swapping the adapter tensors in place.
    """
    pinned = lora is not None
    arm_cfg = replace(cfg, train_lora=pinned, lora=replace(
        cfg.lora, init_from=lora["path"] if pinned else None, init_sha256=lora["sha256"] if pinned else None,
    ))
    if pipe is None:
        pipe, base_sha, policy, report = load_pipeline(arm_cfg, device, train_lora=pinned)
        loading = {"mode": "pipeline_load", "report": report}
    else:
        select_trainable_and_frozen(pipe.transformer)
        report = load_lora_weights(
            pipe.transformer, lora["path"], sha256=lora["sha256"], adapter_name=cfg.lora.adapter_name,
        )
        base_sha, loading = cfg.base_manifest_sha256, {"mode": "in_place", "report": report}
    digest = lora_parameters_digest(pipe.transformer) if pinned else None
    locked = (lora.get("checkpoint") or {}).get("lora_digest") if pinned else None
    if (base_sha != cfg.base_manifest_sha256 or (pinned and digest != report["lora_digest"])
            or (locked is not None and locked != digest) or (not pinned and report is not None)):
        raise ValueError("Loaded evaluation policy does not match the LoRA pin")
    if loading["mode"] == "in_place":
        dtype = torch.bfloat16 if cfg.rl.precision == "bf16" else torch.float32
        policy = sha256_json({"base_manifest_sha256": base_sha, "dtype": str(dtype), "lora": digest})
    pipe.transformer.eval().requires_grad_(False)
    return pipe, base_sha, policy, loading


@torch.no_grad()
def _score_arm(cfg, arm, lora, cases, targets, bank, by_group, *, pipe, base_sha, policy, loading, output, seed, steps) -> dict:
    """Render one opened policy on every case and score it with the shared evaluators."""
    for case in cases:
        image, trace = generate_correction(
            pipe, source=case.source.path, pose=case.pose.path, failed=None, interaction=None,
            prompt=case.prompt, mode="prompt_only", seed=seed, steps=steps, hw=case.hw,
            base_sha256=base_sha, policy_version=policy,
        )
        fairness = _verified_trace(trace, image, case, seed=seed, steps=steps, policy=policy, base_sha=base_sha)
        group_arms = by_group[case.group_id]["arms"]
        # Every arm of a condition shares the first arm's condition, initial noise and schedule.
        peer = next(iter(group_arms.values()), None)
        if peer is not None and peer["fairness"] != fairness:
            raise ValueError(f"Arm {arm} differs from an earlier arm in condition, noise or schedule for {case.group_id}")
        metrics, references = _measure(image, case, targets[case.group_id], bank, cfg)
        saved = save_generated(output / "groups" / case.group_id / f"{arm}.png", image, case.target_canvas,
                               root=output, upload_class=case.source.upload_class)
        group_arms[arm] = {
            **saved, "metrics": metrics, "reference_regions": references, "fairness": fairness, "sampler": trace,
        }
        print(f"Evaluated {case.group_id} with {arm}", flush=True)
    return {
        "lora": lora, "base_manifest_sha256": base_sha, "policy_version": policy,
        "precision": cfg.rl.precision, "initialization": loading["report"], "loading": loading,
    }


def _run_arm(cfg, arm, lora, cases, targets, bank, by_group, *, output, device, seed, steps) -> dict:
    pipe, base_sha, policy, loading = _open_arm(cfg, lora, device=device)
    try:
        return _score_arm(
            cfg, arm, lora, cases, targets, bank, by_group, pipe=pipe, base_sha=base_sha, policy=policy,
            loading=loading, output=output, seed=seed, steps=steps,
        )
    finally:
        del pipe
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()


def run_eval_arms(
    cfg: SemanticRLConfig, *, manifests: list[Path], group_ids: list[str], arms: list[tuple[str, Path | None, str | None]],
    output: Path, device: str, sdpose_python: Path, seed: int, steps: int = DENOISING_STEPS, foreground: dict | None = None,
    target_canvas: CanvasSpec | None = None,
    source_canvas: CanvasSpec | None = None,
) -> dict:
    """Render several LoRA states on locked conditions with one seed, schedule and evaluator set.

    ``arms`` is an ordered list of ``(name, weights or None, SHA256 or None)``; ``None`` is the frozen
    base. LoRA arms share one pipeline and swap their adapter tensors in place. ``foreground``
    supplies segmented Source A support from a real-pair catalog. The first arm is the reference
    of every paired difference, and every later arm must match its noise and schedule.
    """

    names = [arm[0] for arm in arms]
    if (cfg.enable_native_adapter or not arms or len(set(names)) != len(names)
            or any(not name or (path is None) != (sha is None)
                   or (path is not None and not _is_sha256(sha)) for name, path, sha in arms)):
        raise ValueError("Evaluation arms need distinct names with pinned SHA256s")
    if type(seed) is not int or not 0 <= seed < 2**64 or type(steps) is not int or steps < 1:
        raise ValueError("Evaluation needs an unsigned seed and a positive step count")
    output = Path(output).resolve()
    manifests = [Path(path).resolve(strict=True) for path in manifests]
    pinned = {
        name: _pinned_lora(path, sha, arm=name, base_sha=cfg.base_manifest_sha256)
        for name, path, sha in arms
    }
    if sum(lora is None for lora in pinned.values()) > 1:
        raise ValueError("At most one frozen base arm can be evaluated")
    catalog_files = [{"path": str(path), "sha256": _file_sha256(path)} for path in manifests]
    cases = _cases(cfg, manifests, group_ids)
    if target_canvas is not None:
        if any(case.target_canvas not in (None, target_canvas) for case in cases):
            raise ValueError("Explicit target canvas differs from catalog")
        cases = [replace(case, target_canvas=target_canvas) for case in cases]
    if any(_file_sha256(Path(entry["path"])) != entry["sha256"] for entry in catalog_files):
        raise ValueError("A holdout catalog changed during evaluation preflight")
    claim_directory(output)
    _write_json(output / "config.json", cfg.to_dict())
    group_results = {
        case.group_id: {
            "group_id": case.group_id, "scene": case.scene, "hw": list(case.hw),
            "manifest_sha256": case.manifest_sha256, "original_prompt": case.prompt,
            "source": {"path": str(case.source.path), "sha256": case.source.sha256},
            "pose": {"path": str(case.pose.path), "sha256": case.pose.sha256}, "arms": {},
        }
        for case in cases
    }
    with SDPoseWorker(sdpose_python, device=device) as worker:
        bank, evaluator = load_reward_bank(cfg.models_root, worker)
        if foreground is not None and len(cases) != 1:
            raise ValueError("A foreground override must belong to exactly one evaluation group")
        targets, backgrounds = {}, {}
        for case in cases:
            masks = case.foreground if case.foreground is not None else foreground
            targets[case.group_id] = build_reward_target(
                _read_image(case.source), case.target_people, bank, hw=case.hw, foreground=masks,
                person_mapping=case.person_mapping,
                target_canvas=case.target_canvas, source_canvas=case.source_canvas or source_canvas,
            )
            target = targets[case.group_id]
            support = target.background.support if target.background is not None else None
            backgrounds[case.group_id] = {
                "method": "segmented_source_a_support" if masks is not None else "conservative_person_boxes",
                "status": target.background_status, "support_pixels": None if support is None else int(support.sum()),
            }
        reference, policies, pipe = names[0], {}, None

        def render(arm, lora, live):
            opened, base_sha, policy, loading = _open_arm(cfg, lora, device=device, pipe=live)
            policies[arm] = _score_arm(
                cfg, arm, lora, cases, targets, bank, group_results, pipe=opened, base_sha=base_sha, policy=policy,
                loading=loading, output=output, seed=seed, steps=steps,
            )
            return opened

        try:
            # The base arm owns a pipeline of its own; the LoRA arms then share one and swap in place.
            for arm, lora in pinned.items():
                if lora is None:
                    # Its result is kept in ``policies``; the owned pipeline is released right away.
                    render(arm, lora, None)
                    if torch.device(device).type == "cuda":
                        torch.cuda.empty_cache()
            for arm, lora in pinned.items():
                if lora is not None:
                    pipe = render(arm, lora, pipe)
        finally:
            del pipe
            if torch.device(device).type == "cuda":
                torch.cuda.empty_cache()
    for case in cases:
        group = group_results[case.group_id]
        # Arms are reported in the order they were requested, whichever pipeline rendered them first.
        group["arms"] = {name: group["arms"][name] for name in names}
        group.update(background=backgrounds[case.group_id], preview=_preview_arms(case, group, output))
        _write_json(output / "groups" / case.group_id / "metrics.json", group)
    groups = list(group_results.values())
    report = {
        "schema": "semantic_rl_eval_arms_v1", "evaluation_mode": "feedback_free", "reference_roles": ["source", "pose"],
        "judge_applied": False, "seed": seed, "steps": steps, "config_sha256": cfg.signature(),
        "base_manifest_sha256": cfg.base_manifest_sha256, "manifests": catalog_files, "reference_arm": reference,
        "policies": {name: policies[name] for name in names}, "evaluator": evaluator, "groups": groups,
        "summary": _arms_summary(groups, names, reference),
    }
    _write_json(output / "eval.json", report)
    return report


def _preview_arms(case: _Case, group: dict, output: Path) -> dict:
    """Place Source A, the pose guide and every arm of one condition on a single strip."""
    images = [("Source A", _read_image(case.source)), ("Target pose", _read_image(case.pose))]
    for arm, row in group["arms"].items():
        path = output / row["image"]["path"]
        image = _read_image(ImageAsset(arm, path, row["image"]["upload_class"], row["image"]["sha256"]))
        images.append((arm, image))
    width = 250
    height = min(320, max(100, round(width * case.hw[0] / case.hw[1])))
    gap = 10
    preview = Image.new("RGB", (len(images) * (width + gap) + gap, height + 43), "#eef1f4")
    draw = ImageDraw.Draw(preview)
    font = ImageFont.load_default(size=17)
    for i, (label, image) in enumerate(images):
        x = gap + i * (width + gap)
        card = ImageOps.contain(image, (width, height), Image.Resampling.LANCZOS)
        draw.text((x, 9), label, font=font, fill="#25313d")
        preview.paste(card, (x + (width - card.width) // 2, 34 + (height - card.height) // 2))
    return _write_image(output, f"groups/{case.group_id}/preview.png", preview, case.source.upload_class)


def _arms_summary(groups: list[dict], arms: list[str], reference: str) -> dict:
    """Mean of each metric per arm and paired differences against the reference arm."""

    def measure(values):
        numbers = [value for value in values if value is not None]
        return {"mean": statistics.fmean(numbers) if numbers else None, "measured_groups": len(numbers)}

    summary = {
        arm: {name: measure(group["arms"][arm]["metrics"][name] for group in groups) for name in _METRICS}
        for arm in arms
    }
    for arm in arms:
        if arm != reference:
            summary[f"{arm}_minus_{reference}"] = {
                name: measure(
                    arm_row["metrics"][name] - base_row["metrics"][name]
                    for group in groups
                    for arm_row, base_row in [(group["arms"][arm], group["arms"][reference])]
                    if arm_row["metrics"][name] is not None and base_row["metrics"][name] is not None
                )
                for name in _METRICS
            }
    return summary


def _preview(case: _Case, group: dict, output: Path) -> dict:
    images = [("Source A", _read_image(case.source)), ("Target pose", _read_image(case.pose))]
    for arm, row in group["arms"].items():
        path = output / row["image"]["path"]
        image = _read_image(ImageAsset(arm, path, row["image"]["upload_class"], row["image"]["sha256"]))
        images.append(("Baseline" if arm == "baseline" else "Student", image))
    width = 250
    height = min(320, max(100, round(width * case.hw[0] / case.hw[1])))
    gap = 10
    preview = Image.new("RGB", (len(images) * (width + gap) + gap, height + 43), "#eef1f4")
    draw = ImageDraw.Draw(preview)
    font = ImageFont.load_default(size=17)
    for i, (label, image) in enumerate(images):
        x = gap + i * (width + gap)
        card = ImageOps.contain(image, (width, height), Image.Resampling.LANCZOS)
        draw.text((x, 9), label, font=font, fill="#25313d")
        preview.paste(card, (x + (width - card.width) // 2, 34 + (height - card.height) // 2))
    return _write_image(output, f"groups/{case.group_id}/preview.png", preview, case.source.upload_class)


def _summary(groups: list[dict], arms: list[str]) -> dict:
    def measure(values):
        numbers = [value for value in values if value is not None]
        return {"mean": statistics.fmean(numbers) if numbers else None, "measured_groups": len(numbers)}

    summary = {
        arm: {name: measure(group["arms"][arm]["metrics"][name] for group in groups) for name in _METRICS}
        for arm in arms
    }
    if "baseline" in arms:
        paired = {}
        for name in _METRICS:
            pairs = [(group["arms"]["baseline"]["metrics"][name], group["arms"]["student"]["metrics"][name])
                     for group in groups]
            paired[name] = measure(student - baseline for baseline, student in pairs
                                   if student is not None and baseline is not None)
        summary["student_minus_baseline"] = paired
    return summary


def _markdown(report: dict) -> str:
    def fmt(value):
        return f"{value:.4f}" if value is not None else "不可测"

    lines = [
        "# 无反馈留出评测", "",
        f"共 {len(report['groups'])} 个锁定条件。每组使用 seed {report['seed']} 和 {report['steps']} 步。",
        "生成输入为原始指令、Source A 和目标姿态图。评分使用本地 SDPose、glintr100 和合格的 Source A 背景区域。",
        "", "## 权重与汇总", "",
        f"Qwen 基座 manifest SHA256 {report['base_manifest_sha256']}。", "",
    ]
    for arm, record in report["policies"].items():
        weights = record["lora"]
        label = f"LoRA SHA256 {weights['sha256']}" if weights else "Qwen 原始基座"
        lines.append(f"- {_ARM_NAMES[arm]}使用{label}，策略版本 {record['policy_version']}。")
    lines.extend(("", "| 策略 | " + " | ".join(_METRICS.values()) + " |", "|---|" + "---:|" * len(_METRICS)))
    for arm, values in report["summary"].items():
        label = _ARM_NAMES.get(arm, "配对差值（Student − 基线）")
        numbers = [f"{fmt(row['mean'])}（{row['measured_groups']} 组）" for row in values.values()]
        lines.append(f"| {label} | " + " | ".join(numbers) + " |")
    for group in report["groups"]:
        lines.extend((
            "", f"## {group['group_id']}", "", f"![{group['group_id']} 对照图]({group['preview']['path']})", "",
            "| 策略 | " + " | ".join(_METRICS.values()) + " |", "|---|" + "---:|" * len(_METRICS),
        ))
        for arm, row in group["arms"].items():
            lines.append(f"| {_ARM_NAMES[arm]} | " + " | ".join(fmt(row["metrics"][name]) for name in _METRICS) + " |")
        lines.extend(("", f"背景支持状态 {group['background']['status']}。"))
    lines.extend(("", "E11 Native Adapter 协同评测待实机验证。", ""))
    return "\n".join(lines)


def run_eval(
    cfg: SemanticRLConfig, *, manifests: list[Path], group_ids: list[str], output: Path, device: str,
    sdpose_python: Path, seed: int, steps: int = DENOISING_STEPS, baseline_weights: Path | None = None,
    baseline_sha: str | None = None,
) -> dict:
    """Render a fresh synthetic holdout cohort with matching noise and offline evaluators."""
    if cfg.enable_native_adapter:
        raise ValueError("E11 Native composition requires a separately verified NativeCompositionEvaluator")
    if type(seed) is not int or not 0 <= seed < 2**64 or type(steps) is not int or steps < 1:
        raise ValueError("Evaluation needs an unsigned seed and a positive step count")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    pinned = {}
    baseline = _pinned_lora(baseline_weights, baseline_sha, arm="baseline", base_sha=cfg.base_manifest_sha256)
    if baseline is not None:
        pinned["baseline"] = baseline
    pinned["student"] = _pinned_lora(
        cfg.lora.init_from, cfg.lora.init_sha256, arm="student", base_sha=cfg.base_manifest_sha256,
    )
    manifests = [Path(path).resolve(strict=True) for path in manifests]
    catalog_files = [{"path": str(path), "sha256": _file_sha256(path)} for path in manifests]
    cases = _cases(cfg, manifests, group_ids)
    segmenter, bindings, fallback = _segmentation_plan(cfg, manifests, cases, device)
    if any(_file_sha256(Path(entry["path"])) != entry["sha256"] for entry in catalog_files):
        raise ValueError("A holdout catalog changed during evaluation preflight")
    claim_directory(output)
    _write_json(output / "config.json", cfg.to_dict())
    group_results = {
        case.group_id: {
            "group_id": case.group_id, "scene": case.scene, "hw": list(case.hw),
            "manifest_sha256": case.manifest_sha256, "original_prompt": case.prompt,
            "source": {"path": str(case.source.path), "sha256": case.source.sha256},
            "pose": {"path": str(case.pose.path), "sha256": case.pose.sha256}, "arms": {},
        }
        for case in cases
    }
    with SDPoseWorker(sdpose_python, device=device) as worker:
        bank, evaluator = load_reward_bank(cfg.models_root, worker)
        targets, backgrounds = _evaluation_targets(cases, bank, segmenter, bindings, fallback)
        methods = {record["method"] for record in backgrounds.values()}
        evaluator = {**evaluator, "background_foreground": next(iter(methods)) if len(methods) == 1 else "per_group"}
        del segmenter
        policies = {
            arm: _run_arm(cfg, arm, lora, cases, targets, bank, group_results, output=output,
                          device=device, seed=seed, steps=steps)
            for arm, lora in pinned.items()
        }
    for case in cases:
        group = group_results[case.group_id]
        group.update(background=backgrounds[case.group_id], preview=_preview(case, group, output))
        _write_json(output / "groups" / case.group_id / "metrics.json", group)
    groups = list(group_results.values())
    report = {
        "schema": "semantic_rl_eval_v1", "evaluation_mode": "feedback_free", "reference_roles": ["source", "pose"],
        "judge_applied": False, "seed": seed, "steps": steps, "config_sha256": cfg.signature(),
        "base_manifest_sha256": cfg.base_manifest_sha256, "manifests": catalog_files,
        "policies": policies, "evaluator": evaluator, "groups": groups, "summary": _summary(groups, list(policies)),
        "native_composition": {"status": "deferred", "interface": NativeCompositionEvaluator.__name__},
    }
    with (output / "eval.md").open("x", encoding="utf-8") as stream:
        stream.write(_markdown(report))
    _write_json(output / "eval.json", report)
    return report
