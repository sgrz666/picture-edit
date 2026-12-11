"""Feedback-free Qwen evaluation with fixed conditions and independent local metrics."""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import statistics
from typing import Protocol

from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch

from src.pose_control.qwen21_full.frozen_bfs_lora import _file_sha256
from src.pose_control.qwen21_full.native_rl.pose_worker import SDPoseWorker
from src.pose_control.qwen21_full.native_rl.rewards import RewardTarget

from .checkpoint import COMMIT_FILENAME, SCHEMA as CHECKPOINT_SCHEMA, _is_sha256
from .config import SemanticRLConfig, sha256_bytes, sha256_json
from .correction import generate_correction
from .judge.auth import ImageAsset
from .judge_study import _asset
from .rewards import build_reward_target, load_reward_bank, score_global_rewards
from .runtime import load_pipeline
from .segmented_review import _catalog_geometry, _segment_background
from .source_foreground import PersonForegroundSegmenter
from .spatial_rl import _read_image, _selected_groups, _write_json
from .study_pose import build_anchors, match_candidate
from .synthetic_data import _write_image


SEGMENT_MODEL_RELATIVE = Path("home-models/ultralytics/yolo11x-seg.pt")
SEGMENT_MODEL_SHA256 = "4e53a5f5fd3ee2ae3361c62169c6bb3ed4ae251dd0e57606e230955aa52d919c"
INSTALLED_SEGMENT_MODEL = Path("/data/shangguanrz/models") / SEGMENT_MODEL_RELATIVE
_METRICS = {
    "pose_oks": "Body17 OKS",
    "identity_cosine": "glintr100 余弦",
    "background": "Source A 背景",
    "hand_plausibility": "手部合理性",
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
            group["group_id"], group["scene"], tuple(group["hw"]), group["prompt"], catalog_sha,
            _asset(root, group["source"], "source", "synthetic_qwen_t2i"),
            _asset(root, group["pose"], "pose", "pose_skeleton_render"), group["target_people"],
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
        target = build_reward_target(source, case.target_people, bank, hw=case.hw)
        binding = bindings.get(case.group_id)
        if binding is None:
            background = target.background
            record = {
                "method": "conservative_person_boxes", "reason": fallback, "status": target.background_status,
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
    return {
        "pose_oks": scores["pose"],
        "pose_pck_002": details.get("pck_002"),
        "pose_joint_recall": details.get("joint_recall"),
        "matched_people": details["matched_people"],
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


@torch.no_grad()
def _run_arm(cfg, arm, lora, cases, targets, bank, by_group, *, output, device, seed, steps) -> dict:
    pinned = lora is not None
    arm_cfg = replace(cfg, train_lora=pinned, lora=replace(
        cfg.lora, init_from=lora["path"] if pinned else None, init_sha256=lora["sha256"] if pinned else None,
    ))
    pipe, base_sha, policy, initialization = load_pipeline(arm_cfg, device, train_lora=pinned)
    try:
        if (base_sha != cfg.base_manifest_sha256 or not policy
                or (pinned and (initialization or {}).get("init_sha256") != lora["sha256"])
                or (not pinned and initialization is not None)):
            raise ValueError(f"Loaded evaluation policy does not match the {arm} pin")
        pipe.transformer.eval().requires_grad_(False)
        for case in cases:
            image, trace = generate_correction(
                pipe, source=case.source.path, pose=case.pose.path, failed=None, interaction=None,
                prompt=case.prompt, mode="prompt_only", seed=seed, steps=steps, hw=case.hw,
                base_sha256=base_sha, policy_version=policy,
            )
            fairness = _verified_trace(trace, image, case, seed=seed, steps=steps, policy=policy, base_sha=base_sha)
            group_arms = by_group[case.group_id]["arms"]
            baseline = group_arms.get("baseline")
            if baseline is not None and baseline["fairness"] != fairness:
                raise ValueError(f"Baseline and Student condition, noise or schedule differs for {case.group_id}")
            metrics, references = _measure(image, case, targets[case.group_id], bank, cfg)
            asset = _write_image(output, f"groups/{case.group_id}/{arm}.png", image, "synthetic_qwen_t2i")
            group_arms[arm] = {
                "image": asset, "metrics": metrics, "reference_regions": references, "fairness": fairness, "sampler": trace,
            }
            print(f"Evaluated {case.group_id} with {arm}", flush=True)
        return {
            "lora": lora, "base_manifest_sha256": base_sha, "policy_version": policy,
            "precision": cfg.rl.precision, "initialization": initialization,
        }
    finally:
        del pipe
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()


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
    return _write_image(output, f"groups/{case.group_id}/preview.png", preview, "synthetic_qwen_t2i")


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
    sdpose_python: Path, seed: int, steps: int = 20, baseline_weights: Path | None = None,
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
    output.mkdir(parents=True, exist_ok=False)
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
