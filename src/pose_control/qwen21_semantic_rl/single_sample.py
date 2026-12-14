"""Repeat the single-condition Semantic Feedback RL closed loop and bind every artifact.

One round: roll out the current policy, judge with repeats, credit regions, take one spatial
update, bridge the receipts to the Teacher inputs, correct the worst stable defect with five
arms, train feedback-free SFT on approved corrections, distill only under stable Teacher
evidence, and render every arm on a fixed evaluation seed that rollouts never use.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import gc
import json
import math
from pathlib import Path
import statistics

from PIL import Image
import torch

from src.pose_control.qwen21_full.frozen_bfs_lora import _file_sha256, _is_lora_parameter
from src.pose_control.qwen21_full.native_rl.pose_worker import SDPoseWorker
from src.pose_control.qwen21_full.native_rl.runner import FrozenReference

from .advantage import global_advantages
from .correspondence import task_prompt
from .catalog import load_foreground, load_source_canvas, load_target_canvas, write_round_catalog
from .checkpoint import LORA_FILENAME, load_checkpoint, save_checkpoint
from .config import SemanticRLConfig, claim_directory, sha256_bytes, sha256_json
from .correction import MASK_GUIDED_ARM, generate_correction
from .correction_runner import RepairCase, enumerate_repair_cases, run_corrections
from .distill import run_distill
from .judge.client import JudgeClient
from .judge_study import POSE_UPLOAD_CLASS, _asset, content_class, load_study_manifest
from .lora import lora_parameters_digest, select_trainable_and_frozen, verify_freeze_integrity
from .output_image import rollout_canvas_asset, save_generated
from .rewards import load_reward_bank
from .runtime import load_pipeline
from .sft import run_correction_sft
from .spatial_rl import (
    SpatialBatch, _frozen_digest, _make_group, _policy_version, _write_json, iter_spatial_transition_losses,
    has_policy_signal, prepare_replay, update_spatial_policy,
)


ROLLOUT_SCHEMA = "semantic_rl_single_sample_rollout_v1"
BRIDGE_SCHEMA = "semantic_rl_single_sample_bridge_v1"
CORRECTION_ARMS = ("A0", "A1", "A4", "A5", MASK_GUIDED_ARM)
CORRECTION_COMPARATORS = ("A0", "A1")
_STAGE_NAMES = ("catalog", "manifest.json", "judgments.jsonl", "rubrics.jsonl")


def load_condition(catalog: Path, cfg: SemanticRLConfig) -> tuple[dict, dict, Path]:
    """Read one locked condition; return its manifest, the group on its target canvas and the root."""
    path = Path(catalog)
    if path.is_dir():
        path = path / "manifest.json"
    manifest = load_study_manifest(path, cfg, require_candidates=False)
    if len(manifest["groups"]) != 1:
        raise ValueError("A single-sample loop needs exactly one condition group")
    return manifest, {**manifest["groups"][0], "hw": manifest["hw"]}, path.resolve().parent


def _lora_file(path: str | Path, expected_sha: str | None = None) -> tuple[Path, str]:
    """Resolve a checkpoint directory or weights file and verify its SHA256."""
    location = Path(path).resolve(strict=True)
    if location.is_dir():
        location = location / LORA_FILENAME
    digest = _file_sha256(location)
    if expected_sha is not None and digest != expected_sha:
        raise ValueError(f"LoRA SHA256 differs: {location}")
    return location, digest


def _publish(path: Path, payload: bytes) -> None:
    """Create a file once; an identical existing file is accepted and a different one refused."""
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite a different artifact: {path}")
        return
    with path.open("xb") as stream:
        stream.write(payload)


def _json_line(row: dict) -> bytes:
    return (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


@torch.no_grad()
def render_fixed(
    pipe, root: Path, group: dict, hw: tuple[int, int], *, seed: int, steps: int, base_sha: str, policy: str,
) -> tuple[Image.Image, dict]:
    """Render the feedback-free condition with one fixed seed and check its sampler trace."""
    source = _asset(root, group["source"], "source", content_class(group))
    pose = _asset(root, group["pose"], "pose guide", POSE_UPLOAD_CLASS)
    image, trace = generate_correction(
        pipe, source=source.path, pose=pose.path, failed=None, prompt=task_prompt(group), mode="prompt_only",
        seed=seed, steps=steps, hw=hw, base_sha256=base_sha, policy_version=policy,
    )
    condition, schedule = trace["condition"], trace["schedule"]
    references = [(row["role"], Path(row["path"]), row["sha256"]) for row in condition["references"]]
    if (trace.get("mode") != "prompt_only" or trace.get("reference_roles") != ["source", "pose"]
            or references != [("source", source.path, source.sha256), ("pose", pose.path, pose.sha256)]
            or condition["prompt"] != task_prompt(group) or condition["target_hw"] != list(hw)
            or trace["seed"] != seed or trace["steps"] != steps or trace["policy_version"] != policy
            or trace["base_manifest_sha256"] != base_sha or condition["base_manifest_sha256"] != base_sha
            or schedule["requested_sigmas"] != [i / steps for i in range(steps, 0, -1)]
            or len(schedule["timesteps"]) != steps or len(schedule["sigmas"]) != steps + 1
            or sha256_bytes(image.convert("RGB").tobytes()) != trace["rgb_sha256"]):
        raise ValueError("Fixed-seed render does not bind the locked feedback-free condition")
    return image.convert("RGB"), trace


def _save_fixed(path: Path, image: Image.Image, trace: dict, policy: str, *, target_canvas=None) -> dict:
    if sha256_bytes(image.convert("RGB").tobytes()) != trace["rgb_sha256"]:
        raise ValueError("Saved fixed-seed image differs from its sampler trace")
    saved = save_generated(path, image, target_canvas)
    _write_json(path.with_name(path.stem + ".trace.json"), trace)
    return {
        **saved, "trace": path.stem + ".trace.json", "policy_version": policy,
        "condition_sha256": trace["condition_sha256"], "initial_noise_sha256": trace["initial_noise_sha256"],
        "sampler": trace["sampler"], "seed": trace["seed"], "steps": trace["steps"],
    }


def _snapshot(transformer) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in transformer.named_parameters()
            if _is_lora_parameter(name)}


def _weight_change(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]) -> dict:
    """L2 and element change of one LoRA update, split by attention and image MLP tensors."""
    squares = {"attention": 0.0, "img_mlp": 0.0, "other": 0.0}
    total, weight, changed, elements, largest, untouched = 0.0, 0.0, 0, 0, 0.0, 0
    for name, old in before.items():
        delta = after[name].float() - old.float()
        square = float(delta.square().sum())
        total += square
        weight += float(old.float().square().sum())
        count = int((delta != 0).sum())
        changed, elements = changed + count, elements + delta.numel()
        largest = max(largest, float(delta.abs().max()))
        untouched += count == 0
        key = "attention" if ".attn." in name else "img_mlp" if ".img_mlp." in name else "other"
        squares[key] += square
    return {
        "tensors": len(before), "unchanged_tensors": untouched, "elements": elements, "changed_elements": changed,
        "changed_fraction": changed / elements if elements else None, "max_abs_delta": largest,
        "l2_delta": math.sqrt(total), "weight_l2": math.sqrt(weight),
        "relative_l2_delta": math.sqrt(total) / math.sqrt(weight) if weight else None,
        "l2_delta_by_module": {key: math.sqrt(value) for key, value in squares.items()},
    }


def _region_gradient_norms(transformer, batch: SpatialBatch, cfg: SemanticRLConfig, active, region_ids, policy,
                           update_index=0) -> dict:
    """Diagnostic only: LoRA gradient norm each region produces on its own clipped surrogate.

    Global and reference terms are switched off, so every norm belongs to one region. The caller
    starts the real update with zeroed gradients.
    """
    probe = replace(cfg, rl=replace(cfg.rl, lambda_global=0.0, beta_kl=0.0))
    transitions = sum(len(rollout.replay) for rollout in batch.rollouts)
    norms = {}
    for index, region_id in enumerate(region_ids):
        isolated = torch.zeros_like(batch.masks)
        isolated[:, index] = batch.masks[:, index]
        if not bool(isolated.any()):
            norms[region_id] = None
            continue
        for terms in iter_spatial_transition_losses(
            transformer, [SpatialBatch(batch.condition, batch.rollouts, isolated, batch.advantages,
                                       torch.zeros_like(batch.global_advantage), batch.references,
                                       region_ids=batch.region_ids, severe_regions=batch.severe_regions,
                                       severe_tokens=batch.severe_tokens)],
            cfg=probe, rollout_policy=policy, update_index=update_index, first_epoch=True,
        ):
            (terms.region / transitions).backward()
        norms[region_id] = float(torch.nn.utils.clip_grad_norm_(active, math.inf))
        for parameter in active:
            parameter.grad = None
    return norms


def _region_report(region_ids, diagnostics, stats, advantage) -> list[dict]:
    rows = []
    for index, region_id in enumerate(region_ids):
        losses = [row["region_losses"][index] for row in diagnostics]
        raw = [row["raw_region_losses"][index] for row in diagnostics if row["region_present"][index]]
        ratios = [row["region_ratios"][index] for row in diagnostics if row["region_present"][index]]
        kls = [row["reference_kl"] for row in diagnostics if row["region_present"][index]]
        rows.append({
            "region_id": region_id, "active": stats["active_regions"][index],
            "valid_candidates": stats["valid_counts"][index], "score_mean": stats["mean"][index],
            "score_std": stats["std"][index], "advantages": advantage[:, index].tolist(),
            "transitions": len(raw), "mean_loss": statistics.fmean(losses) if losses else None,
            "mean_raw_ppo_when_present": statistics.fmean(raw) if raw else None,
            "mean_ratio": statistics.fmean(ratios) if ratios else None,
            "min_ratio": min(ratios) if ratios else None, "max_ratio": max(ratios) if ratios else None,
            # One reference KL is measured per replayed transition, not per region.
            "mean_transition_reference_kl": statistics.fmean(kls) if kls else None,
        })
    return rows


def _check_seeds(cfg: SemanticRLConfig, rounds: int, cases: int = 1) -> dict:
    seed = cfg.eval_seed
    rollouts = range(cfg.seed, cfg.seed + rounds * cfg.rl.group_size)
    corrections = range(cfg.seed + 10000, cfg.seed + 10000 + cases)
    if (type(rounds) is not int or rounds < 1 or seed is None or type(seed) is not int or not 0 <= seed < 2**64
            or seed in rollouts or seed in corrections or cfg.seed + rounds * cfg.rl.group_size > 2**64):
        raise ValueError("The fixed evaluation seed must be unsigned and outside every rollout and correction seed")
    return {
        "rollout_seeds": [rollouts.start, rollouts.stop - 1],
        "correction_seeds": [corrections.start, corrections.stop - 1], "eval_seed": seed,
    }


def run_rollout(
    cfg: SemanticRLConfig, *, catalog: Path, output: Path, device: str, sdpose_python: Path, round_index: int,
    init_weights: Path | None = None, init_sha: str | None = None, update_index: int = 0,
) -> dict:
    """Sample one judged rollout group from the round's policy and take a single spatial update."""
    cfg.require_single_prompt()
    if type(round_index) is not int or round_index < 1:
        raise ValueError("Round index must be a positive integer")
    if not cfg.enable_spatial_rl or not cfg.train_lora or cfg.rl.replay_epochs < 1:
        raise ValueError("Spatial RL requires LoRA training and at least one replay epoch")
    if (init_weights is None) != (init_sha is None):
        raise ValueError("Specify both the initial LoRA path and its SHA256")
    from .calibration import validate_body_calibration
    validate_body_calibration(cfg, [catalog / "manifest.json" if catalog.is_dir() else catalog])
    cfg.require_fixed_loop()
    _check_seeds(cfg, round_index)
    manifest, group, root = load_condition(catalog, cfg)
    hw = tuple(group["hw"])
    initialization = {"kind": "seeded_lora", "seed": cfg.seed}
    if init_weights is not None:
        weights, digest = _lora_file(init_weights, init_sha)
        initialization = {"kind": "lora_weights", "path": str(weights), "sha256": digest}
        cfg = replace(cfg, lora=replace(cfg.lora, init_from=str(weights), init_sha256=digest))
    seed = cfg.seed + (round_index - 1) * cfg.rl.group_size
    prefix = f"r{round_index:02d}-"
    cuda = torch.device(device).type == "cuda"
    if cuda:
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    output = claim_directory(output)
    _write_json(output / "config.json", cfg.to_dict())
    pipe, base_sha, _, loading = load_pipeline(cfg, device)
    transformer = pipe.transformer
    if cfg.rl.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()
    active, frozen = select_trainable_and_frozen(transformer)
    verify_freeze_integrity(transformer, expected_lora_count=len(active))
    optimizer = torch.optim.AdamW(active, lr=cfg.rl.lr, weight_decay=cfg.rl.weight_decay)
    reference = FrozenReference(active, storage_device="cpu") if cfg.enable_reference_kl else None
    rollout_policy = _policy_version(transformer, base_sha, 0)
    initial_digest = lora_parameters_digest(transformer)
    print("Verifying frozen Qwen tensors before the rollout", flush=True)
    frozen_before = _frozen_digest(pipe)
    client = JudgeClient(cfg.judge)
    usage_before = client.ledger.summary() if client.ledger is not None else None

    # The round's starting policy is also its fixed-seed reference and its step-zero checkpoint.
    start_marker = save_checkpoint(
        output / "checkpoint-000000", transformer, optimizer, cfg=cfg, step=0, base_sha256=base_sha,
        policy_version=rollout_policy, reference=reference,
        extra={"round_index": round_index, "parent": initialization, "stage": "round_start"},
    )
    before_image, before_trace = render_fixed(
        pipe, root, group, hw, seed=cfg.eval_seed, steps=cfg.rl.eval_steps, base_sha=base_sha, policy=rollout_policy,
    )
    target_canvas = load_target_canvas(manifest)
    fixed_before = _save_fixed(output / "fixed" / "before.png", before_image, before_trace, rollout_policy,
                               target_canvas=target_canvas)

    with SDPoseWorker(sdpose_python, device=device) as worker:
        bank, evaluator = load_reward_bank(cfg.models_root, worker)
        foreground = load_foreground(root, manifest)
        sink, directory = {}, output / "rollouts"
        batch, rewards = _make_group(
            pipe, cfg, group, root, directory, client=client, bank=bank, base_sha=base_sha, policy=rollout_policy,
            number=round_index - 1, seed=seed, candidate_prefix=prefix, foreground=foreground, sink=sink,
            target_canvas=target_canvas, source_canvas=load_source_canvas(manifest),
        )

    credit = json.loads((directory / "credit.json").read_text(encoding="utf-8"))
    region_ids = tuple(sink["credits"][0].region_ids)
    stats = sink["statistics"]
    mode = "sum" if sum(weight > 0 for weight in cfg.rl.global_weights.values()) == 1 else "gdpo-guarded"
    global_values, trace = global_advantages([rewards], cfg.rl.global_weights,
            mode="masked-gdpo" if cfg.rl.masked_min_valid is not None else mode,
            min_valid=cfg.rl.masked_min_valid)
    batch.global_advantage = global_values[0]
    _write_json(output / "global_advantages.json", trace)
    diagnostics, update, reason = [], None, sink["judge_block"]
    if not reason and not has_policy_signal([batch], cfg.rl, update_index):
        reason = "no_policy_signal"
    if reason is None:
        print("Replaying the rollout batch before any update", flush=True)
        parity = prepare_replay(transformer, [batch], rollout_policy, cfg=cfg, reference=reference)
        before = _snapshot(transformer)
        region_gradients = _region_gradient_norms(transformer, batch, cfg, active, region_ids, rollout_policy, update_index)
        epoch_logs = []
        optimizer.zero_grad(set_to_none=True)
        for epoch in range(cfg.rl.replay_epochs):
            log = update_spatial_policy(
                transformer, optimizer, [batch], cfg=cfg, active=active, rollout_policy=rollout_policy,
                update_index=update_index + epoch, first_epoch=epoch == 0, diagnostics=diagnostics,
            )
            epoch_logs.append(log)
        final_digest = lora_parameters_digest(transformer)
        if final_digest == initial_digest:
            raise RuntimeError("The spatial update did not change the LoRA")
        steps = len(epoch_logs)
        rl_policy = _policy_version(transformer, base_sha, steps)
        checkpoint = output / f"checkpoint-{steps:06d}"
        marker = save_checkpoint(
            checkpoint, transformer, optimizer, cfg=cfg, step=steps, base_sha256=base_sha, policy_version=rl_policy,
            reference=reference,
            extra={"round_index": round_index, "parent": {"path": str(output / "checkpoint-000000"),
                                                          "commit_sha256": start_marker["commit_sha256"]},
                   "rollout_policy_version": rollout_policy, "replay_epochs": cfg.rl.replay_epochs,
                   "catalog_sha256": manifest["manifest_sha256"], "stage": "spatial_rl"},
        )
        marker = load_checkpoint(checkpoint, transformer, None, cfg=cfg, base_sha256=base_sha)
        if lora_parameters_digest(transformer) != final_digest:
            raise RuntimeError("Checkpoint reload did not reproduce the updated LoRA")
        update = {
            **log, "epoch": steps, "optimizer_start": update_index, "epochs": epoch_logs, "rollout_policy_version": rollout_policy, "policy_version": rl_policy,
            "first_replay_parity": parity, "region_gradient_norms": region_gradients,
            "weight_change": _weight_change(before, _snapshot(transformer)),
            "checkpoint": {
                "path": str(checkpoint), "weights": str(checkpoint / LORA_FILENAME),
                "weights_sha256": marker["files"][LORA_FILENAME], "commit_sha256": marker["commit_sha256"],
                "lora_digest": marker["lora_digest"], "reloaded": True,
            },
        }
    unchanged = _frozen_digest(pipe) == frozen_before and all(value.grad is None for value in frozen)
    if not unchanged:
        raise RuntimeError("A frozen model tensor changed during spatial RL")
    verify_freeze_integrity(transformer, expected_lora_count=len(active))
    fixed_after = None
    if update is not None:
        after_image, after_trace = render_fixed(
            pipe, root, group, hw, seed=cfg.eval_seed, steps=cfg.rl.eval_steps, base_sha=base_sha, policy=rl_policy,
        )
        fixed_after = _save_fixed(output / "fixed" / "after_rl.png", after_image, after_trace, rl_policy,
                                  target_canvas=target_canvas)
    final_digest = lora_parameters_digest(transformer)

    for row in diagnostics:
        row["candidate_id"] = f"{prefix}{row['candidate']:04d}"
    _write_json(output / "replay_diagnostics.json", {"transitions": diagnostics})
    errors = {}
    for row in credit["candidates"]:
        for result in [row["critique"], *row["critique_repeats"]]:
            if result["status"] != "ok":
                errors[result["error"] or "unknown"] = errors.get(result["error"] or "unknown", 0) + 1
    report = {
        "schema": ROLLOUT_SCHEMA, "round_index": round_index, "group_id": group["group_id"], "scene": group["scene"],
        "prompt": task_prompt(group), "hw": list(hw), "catalog": str((root / "manifest.json").resolve()),
        "catalog_sha256": manifest["manifest_sha256"], "base_manifest_sha256": base_sha, "config_signature": cfg.signature(),
        "initialization": initialization, "lora_loading": loading,
        "round_start_checkpoint": {
            "path": str(output / "checkpoint-000000"), "weights": str(output / "checkpoint-000000" / LORA_FILENAME),
            "weights_sha256": start_marker["files"][LORA_FILENAME], "commit_sha256": start_marker["commit_sha256"],
            "lora_digest": start_marker["lora_digest"],
        },
        "rollout_policy_version": rollout_policy, "rl_policy_version": None if update is None else update["policy_version"],
        "rollout_seeds": list(range(seed, seed + cfg.rl.group_size)), "denoise_steps": cfg.rl.steps,
        "sde_steps": credit["sde_steps"], "eval_seed": cfg.eval_seed, "eval_steps": cfg.rl.eval_steps,
        "fixed_before": fixed_before, "fixed_after_rl": fixed_after,
        "rollouts": {"directory": "rollouts", "credit": "rollouts/credit.json", "advantage": "rollouts/advantage.png",
                     "candidates": [row["candidate_id"] for row in credit["candidates"]]},
        "judge": {"model": client.backend.model, "revision": client.backend.revision,
                  "valid_critiques": sum(row["critique"]["status"] == "ok" for row in credit["candidates"]),
                  "repeated_candidates": sum(bool(row["critique_repeats"]) for row in credit["candidates"]),
                  "errors": errors},
        "region_ids": list(region_ids), "region_statistics": stats,
        "active_regions": [region for region, on in zip(region_ids, stats["active_regions"], strict=True) if on],
        "regions": _region_report(region_ids, diagnostics, stats, sink["advantage"]),
        "global_advantages": {"mode": trace["mode"], "values": global_values[0].tolist(),
                              "group": trace["groups"][0], "rewards": rewards},
        "update": update, "no_update_reason": reason,
        "initial_lora_digest": initial_digest, "final_lora_digest": final_digest,
        "frozen_sha256": frozen_before, "frozen_unchanged": unchanged,
        "evaluator": evaluator, "judge_budget_before": usage_before,
        "judge_budget_after": client.ledger.summary() if client.ledger is not None else None,
        "peak_allocated_cuda_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
        "peak_reserved_cuda_bytes": torch.cuda.max_memory_reserved(device) if cuda else None,
    }
    _write_json(output / "rollout.json", report)
    return report


def _rubric_sha(rubric) -> str | None:
    """SHA256 of a locked rubric, or None when the saved rubric was not valid."""
    if not isinstance(rubric, dict) or not isinstance(rubric.get("sha256"), str):
        return None
    payload = {key: value for key, value in rubric.items() if key != "sha256"}
    return rubric["sha256"] if sha256_json(payload) == rubric["sha256"] else None


def _catalog_assets(node):
    if isinstance(node, dict):
        if isinstance(node.get("path"), str) and isinstance(node.get("sha256"), str):
            yield node
        else:
            for value in node.values():
                yield from _catalog_assets(value)
    elif isinstance(node, list):
        for value in node:
            yield from _catalog_assets(value)


def _copy_catalog(source: Path, target: Path) -> None:
    """Place the locked condition catalog inside a round directory without altering any byte."""
    manifest_payload = (source / "manifest.json").read_bytes()
    manifest = json.loads(manifest_payload)
    locked = manifest.pop("manifest_sha256")
    if locked != sha256_json(manifest):
        raise ValueError("Condition catalog SHA256 differs")
    files = {"manifest.json": (manifest_payload, sha256_bytes(manifest_payload))}
    files.update((asset["path"], ((source / asset["path"]).read_bytes(), asset["sha256"]))
                 for asset in _catalog_assets(manifest))
    for name, (data, digest) in files.items():
        if sha256_bytes(data) != digest:
            raise ValueError(f"Condition catalog asset SHA256 differs: {name}")
        destination = target / name
        if destination.exists():
            if destination.read_bytes() != data:
                raise FileExistsError(f"Round catalog differs from the locked condition: {name}")
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as stream:
            stream.write(data)


def write_bridge(cfg: SemanticRLConfig, *, round_dir: Path, rollout_dir: Path, round_index: int) -> dict:
    """Bind this round's credit receipts to its Teacher manifest, judgments and rubric rows."""
    cfg.require_single_prompt()
    if type(round_index) is not int or round_index < 1:
        raise ValueError("Round index must be a positive integer")
    manifest, group, _ = load_condition(round_dir / "catalog", cfg)
    directory = rollout_dir / "rollouts"
    meta = json.loads((directory / "credit.json").read_text(encoding="utf-8"))
    report = json.loads((rollout_dir / "rollout.json").read_text(encoding="utf-8"))
    if (meta["schema"] != "semantic_rl_credit_v1" or meta["group_id"] != group["group_id"]
            or meta["hw"] != list(group["hw"]) or meta["config_signature"] != cfg.signature()
            or report["schema"] != ROLLOUT_SCHEMA or report["round_index"] != round_index
            or report["catalog_sha256"] != manifest["manifest_sha256"]
            or report["rollout_policy_version"] != meta["policy_version"]):
        raise ValueError("Saved credit does not describe this condition, policy and configuration")
    rubric = json.loads((directory / "rubric.json").read_text(encoding="utf-8"))
    rubric_sha = _rubric_sha(rubric)
    relative = directory.resolve().relative_to(round_dir.resolve())
    candidates, judgments, checks = [], [], {}
    for index, row in enumerate(meta["candidates"]):
        candidate_id = f"r{round_index:02d}-{index:04d}"
        info = json.loads((directory / f"{index:04d}" / "rollout.json").read_text(encoding="utf-8"))
        asset = rollout_canvas_asset(info)
        image = relative / f"{index:04d}" / asset["path"]
        image_sha = sha256_bytes((round_dir / image).read_bytes())
        results = [row["critique"], *row["critique_repeats"]]
        checks[candidate_id] = {
            "candidate_id": row["candidate_id"] == candidate_id,
            "export_sha256": sha256_bytes((round_dir / image.parent / "image.png").read_bytes()) == info["image"]["sha256"],
            "image_sha256": image_sha == asset["sha256"],
            "policy_version": info["policy_version"] == meta["policy_version"],
            "condition_sha256": info["condition"]["condition_sha256"] == meta["condition_sha256"],
            "rubric_sha256": all(result["rubric_sha"] == rubric_sha for result in results),
            "candidate_seed": info["seed"] == report["rollout_seeds"][index],
        }
        if not all(checks[candidate_id].values()):
            raise ValueError(f"Rollout {candidate_id} does not match the saved credit, policy or rubric")
        candidates.append({
            "candidate_id": candidate_id, "steps": meta["steps"], "seed": info["seed"],
            "policy_version": info["policy_version"],
            "image": {"path": image.as_posix(), "sha256": image_sha, "upload_class": meta["upload_class"]},
            "people": row["pose_detections"]["people"],
        })
        for repeat, result in enumerate(results):
            judgments.append({
                "group_id": group["group_id"], "candidate_id": candidate_id, "scene": group["scene"],
                "steps": meta["steps"], "repeat_index": repeat, "reference_regions": row["reference_regions"],
                "result": result,
            })
    manifest_path = round_dir / "manifest.json"
    if manifest_path.exists():
        round_manifest = load_study_manifest(manifest_path, cfg)
        listed = [(c["candidate_id"], c["image"]["sha256"]) for c in round_manifest["groups"][0]["candidates"]]
        if (round_manifest["condition_catalog_sha256"] != manifest["manifest_sha256"]
                or listed != [(c["candidate_id"], c["image"]["sha256"]) for c in candidates]):
            raise FileExistsError("The round manifest lists other candidates than this rollout group")
    else:
        round_manifest = write_round_catalog(round_dir, round_dir / "catalog" / "manifest.json", cfg, candidates)
    judgments_payload = b"".join(_json_line(row) for row in judgments)
    rubrics_payload = _json_line({
        "group_id": group["group_id"], "status": "ok" if rubric_sha else str(rubric.get("status", "invalid")),
        "result": rubric,
    })
    _publish(round_dir / "judgments.jsonl", judgments_payload)
    _publish(round_dir / "rubrics.jsonl", rubrics_payload)
    bridge = {
        "schema": BRIDGE_SCHEMA, "round_index": round_index, "sample_id": manifest.get("provenance", {}).get("sample_id"),
        "group_id": group["group_id"], "condition_catalog_sha256": manifest["manifest_sha256"],
        "round_manifest": {"path": manifest_path.name, "sha256": round_manifest["manifest_sha256"]},
        "rollout": {"directory": rollout_dir.name, "policy_version": meta["policy_version"],
                    "condition_sha256": meta["condition_sha256"], "steps": meta["steps"],
                    "credit_sha256": sha256_bytes((directory / "credit.json").read_bytes())},
        "rubric_sha256": rubric_sha, "checks": checks,
        "candidates": [row["candidate_id"] for row in candidates],
        "judgments": {"path": "judgments.jsonl", "sha256": sha256_bytes(judgments_payload), "rows": len(judgments),
                      "valid": sum(row["result"]["status"] == "ok" for row in judgments),
                      "repeats_per_candidate": [len(row["critique_repeats"]) + 1 for row in meta["candidates"]]},
        "rubrics": {"path": "rubrics.jsonl", "sha256": sha256_bytes(rubrics_payload)},
    }
    _publish(rollout_dir / "bridge.json", (json.dumps(bridge, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    return bridge


def _lora_delta(before: Path, after: Path) -> dict:
    """Element and L2 change between two saved LoRA weight files."""
    from safetensors.torch import load as load_safetensors

    old = load_safetensors(Path(before).read_bytes())
    new = load_safetensors(Path(after).read_bytes())
    if old.keys() != new.keys():
        raise ValueError("LoRA files describe different adapters")
    return _weight_change(old, new)


def _region_scores(receipts: list[dict], region_id: str) -> list[float]:
    values = []
    for row in receipts:
        region = next((item for item in row["result"]["data"]["regions"] if item["region_id"] == region_id), None)
        if region is not None and region["evaluable"] and region["score"] is not None:
            values.append(float(region["score"] if region.get("score_value") is None else region["score_value"]))
    return values


def choose_repair_case(
    found: list[tuple[RepairCase, list[dict]]], stability: dict,
) -> tuple[RepairCase, list[dict]]:
    """Pick Y0: the candidate whose defect repeats most persistently, then the most severe one."""
    if not found:
        raise ValueError("No rollout candidate carries a repeated, confidently localized defect")
    ranking = []
    for case, receipts in found:
        state = (stability.get(case.case_id) or {}).get("regions", {}).get(case.region["region_id"]) or {}
        scores = _region_scores(receipts, case.region["region_id"])
        ranking.append({
            "candidate_id": case.case_id, "region_id": case.region["region_id"], "body_part": case.region["body_part"],
            "error_type": case.region["error_type"], "judge_score": case.region["score"],
            "repeat_scores": scores, "median_score": statistics.median(scores) if scores else None,
            "persistent": bool(state.get("persistent")), "same_error_type": bool(state.get("same_error_type")),
            "overall": case.before.get("overall"), "diagnosis": case.region["diagnosis"], "selected": False,
        })
    order = sorted(range(len(ranking)), key=lambda i: (
        not ranking[i]["persistent"], not ranking[i]["same_error_type"],
        9.0 if ranking[i]["median_score"] is None else ranking[i]["median_score"],
        9 if ranking[i]["overall"] is None else ranking[i]["overall"], ranking[i]["candidate_id"],
    ))
    # Report the candidates best first; the first entry is Y0.
    ranking = [ranking[index] for index in order]
    ranking[0]["selected"] = True
    return found[order[0]][0], ranking


def _approved_arms(rows, expected_count):
    approved = [r["arm"] for r in rows if r["training_eligible"] is True]
    if len(approved) != expected_count:
        raise ValueError("Eligible corrections differ from the committed dataset size")
    return sorted(set(approved))


def run_round_correction(
    cfg: SemanticRLConfig, *, round_dir: Path, rollout_dir: Path, output: Path, device: str, sdpose_python: Path,
    teacher_weights: Path, teacher_sha: str, steps: int,
) -> dict:
    """Correct this round's Y0 with the comparison arms and gate every correction."""
    inputs = tuple(round_dir / name for name in ("manifest.json", "judgments.jsonl", "rubrics.jsonl"))
    teacher, digest = _lora_file(teacher_weights, teacher_sha)
    credit = json.loads((rollout_dir / "rollouts" / "credit.json").read_text(encoding="utf-8"))
    catalog = json.loads((round_dir / "catalog" / "manifest.json").read_text(encoding="utf-8"))
    stability = {row["candidate_id"]: row["defect_stability"] for row in credit["candidates"]}
    found = enumerate_repair_cases(cfg, [inputs], exclude_groups=set())
    if not found:
        result = {
            "status": "no_repair_case", "candidates": len(credit["candidates"]), "defect_stability": stability,
            "reason": "No rollout has an actionable body, hand, face or interaction defect that at least two confident "
                      "Judge calls score at 2 or below with a median of 2 or below and a correction prompt.",
        }
        _write_json(output / "run.json", result)
        return result
    case, ranking = choose_repair_case(found, stability)
    result = run_corrections(
        cfg, inputs=[inputs], output=output, device=device, sdpose_python=sdpose_python, teacher_weights=teacher,
        teacher_sha=digest, count=1, steps=steps, arms=CORRECTION_ARMS, cases=[case],
        comparators=CORRECTION_COMPARATORS, foreground=load_foreground(round_dir / "catalog", catalog),
        target_canvas=load_target_canvas(catalog), source_canvas=load_source_canvas(catalog),
    )
    rows = [json.loads(line) for line in (output / "ablation.jsonl").read_text(encoding="utf-8").splitlines() if line]
    data = result["approved_dataset"]
    return {
        "status": "completed", "y0": case.case_id, "target_region_id": case.region["region_id"],
        "body_part": case.region["body_part"], "ranking": ranking, "defect_stability": stability,
        "y0_critique": case.before,
        "teacher": {"weights": str(teacher), "sha256": digest, "policy_version": result["teacher_policy_version"]},
        "arms": list(CORRECTION_ARMS), "steps_per_arm": steps, "arm_summary": result["arms"], "records": rows,
        "approved_dataset": {"path": str((output / "corrections.jsonl").resolve()), "sha256": data["sha256"], "rows": data["rows"]},
        "approved_arms": _approved_arms(rows, data["rows"]),
        "teacher_evidence": result["teacher_evidence"],
        "judge_budget_before": result["judge_budget_before"], "judge_budget_after": result["judge_budget_after"],
    }


def run_round_sft(
    cfg: SemanticRLConfig, *, dataset: Path, parent_weights: Path, parent_sha: str, output: Path, device: str, steps: int,
) -> dict:
    """Train feedback-free Correction SFT from the round's RL policy on approved corrections."""
    parent, digest = _lora_file(parent_weights, parent_sha)
    cfg = replace(cfg, lora=replace(cfg.lora, init_from=str(parent), init_sha256=digest))
    report = run_correction_sft(cfg, dataset=Path(dataset), output=output, device=device, steps=steps)
    return {
        "status": "completed", "parent": report["parent"], "dataset": report["dataset"], "mode": report["mode"],
        "weighting": report["weighting"], "policy_version": report["policy_version"], "checkpoint": report["checkpoint"],
        "initial_lora_digest": report["initial_lora_digest"], "final_lora_digest": report["final_lora_digest"],
        "weight_change": _lora_delta(parent, Path(report["checkpoint"]["weights"])),
        "optimizer_updates": report["optimizer_updates"], "frozen_unchanged": report["frozen_unchanged"],
    }


def run_round_distill(
    cfg: SemanticRLConfig, *, dataset: Path, evidence: Path, teacher_weights: Path, teacher_sha: str,
    student_weights: Path, student_sha: str, output: Path, device: str, steps: int, stable: bool,
) -> dict:
    """Distill only by explicit opt-in and a stable, bound Teacher."""
    if not _distillation_enabled(cfg, stable):
        raise ValueError("Distillation disabled or Teacher evidence unstable")
    student, student_digest = _lora_file(student_weights, student_sha)
    teacher, teacher_digest = _lora_file(teacher_weights, teacher_sha)
    cfg = replace(cfg, lora=replace(cfg.lora, init_from=str(student), init_sha256=student_digest))
    report = run_distill(
        cfg, dataset=Path(dataset), evidence=Path(evidence), teacher_weights=teacher, teacher_sha=teacher_digest,
        output=output, device=device, steps=steps, mechanism_smoke=False,
    )
    return {
        "status": "completed", "valid": True, "mechanism_smoke": False, "reason": None,
        "student_parent": report["parent"], "teacher": report["teacher"], "teacher_evidence": report["teacher_evidence"],
        "mode": report["mode"], "policy_version": report["policy_version"], "checkpoint": report["checkpoint"],
        "initial_lora_digest": report["initial_lora_digest"], "final_lora_digest": report["final_lora_digest"],
        "teacher_unchanged": report["teacher_unchanged"],
        "weight_change": _lora_delta(student, Path(report["checkpoint"]["weights"])),
        "optimizer_updates": report["optimizer_updates"], "frozen_unchanged": report["frozen_unchanged"],
    }


def run_round_eval(
    cfg: SemanticRLConfig, *, catalog: Path, arms: list[tuple[str, Path, str]], output: Path, device: str,
    sdpose_python: Path, seed: int, steps: int,
) -> dict:
    """Render this round's policies on the locked condition with the fixed evaluation seed."""
    from .evaluation import run_eval_arms

    manifest, group, root = load_condition(catalog, cfg)
    return run_eval_arms(
        cfg, manifests=[root / "manifest.json"], group_ids=[group["group_id"]], arms=arms, output=output, device=device,
        sdpose_python=sdpose_python, seed=seed, steps=steps, foreground=load_foreground(root, manifest),
        target_canvas=load_target_canvas(manifest), source_canvas=load_source_canvas(manifest),
    )


def _stage(round_dir: Path, name: str, run) -> dict:
    """Run one stage once; a finished stage is read back instead of being overwritten."""
    marker = round_dir / f"{name}.stage.json"
    if marker.is_file():
        return json.loads(marker.read_text(encoding="utf-8"))
    # Reserve a fresh attempt directory, so a stage that fails before writing still keeps its number.
    directory = round_dir / f"{name}.attempt-{len(list(round_dir.glob(f'{name}.attempt-*'))) + 1:02d}"
    directory.mkdir(parents=True)
    result = run(directory)
    _write_json(marker, {"schema": "semantic_rl_single_sample_stage_v1", "stage": name, "attempt": directory.name,
                         "result": result})
    return json.loads(marker.read_text(encoding="utf-8"))


def _reference(record: dict) -> tuple[Path, str]:
    return Path(record["weights"]), record["weights_sha256"]


def _distillation_enabled(cfg, stable):
    return (stable is True and cfg.enable_velocity_distillation is True
            and (cfg.distill.mode == "offline" or cfg.enable_on_policy_distillation is True))


def _holdout_hash(catalog, holdout, cfg):
    """Guard against a relabelled training pair; independent identities still need manual confirmation."""
    if holdout is None:
        return None
    training, a, _ = load_condition(catalog, cfg)
    validation, b, _ = load_condition(holdout, cfg)
    def assets(group):
        return {group[k]["sha256"] for k in ("source", "pose", "target") if k in group}
    left, right = training.get("provenance") or {}, validation.get("provenance") or {}
    if (a["group_id"] == b["group_id"] or assets(a) & assets(b)
            or any(left.get(k) and left[k] == right.get(k) for k in ("video_id", "note_id", "pair_id"))):
        raise ValueError("Holdout overlaps the training condition")
    return validation["manifest_sha256"]


def run_loop(
    cfg: SemanticRLConfig, *, catalog: Path, output: Path, rounds: int, device: str, sdpose_python: Path,
    init_weights: Path | None = None, init_sha: str | None = None, correction_steps: int = 20, sft_steps: int = 5,
    distill_steps: int = 3, holdout_catalog: Path | None = None,
) -> dict:
    """Repeat the closed loop; each round starts from the last policy the gates let through."""
    cfg.require_single_prompt()
    cfg.require_fixed_loop()
    seeds = _check_seeds(cfg, rounds)
    holdout_sha = _holdout_hash(catalog, holdout_catalog, cfg)
    if cfg.enable_correction_sft and cfg.enable_semantic_correction and cfg.sft.mode != "feedback_free":
        raise ValueError("Use correction-sft separately for a feedback-conditioned Corrector")
    if (init_weights is None) != (init_sha is None) or min(correction_steps, sft_steps, distill_steps) < 1:
        raise ValueError("Pin the initial LoRA by path and SHA256 and use positive step counts")
    output.mkdir(parents=True, exist_ok=True)
    start = None if init_weights is None else _lora_file(init_weights, init_sha)
    rounds_log, initial_ref = [], None
    optimizer_index = 0
    for index in range(1, rounds + 1):
        round_dir = output / f"round-{index:02d}"
        round_dir.mkdir(exist_ok=True)
        _copy_catalog(Path(catalog), round_dir / "catalog")
        current = deepcopy(cfg)
        if start is not None:
            current.lora.init_from, current.lora.init_sha256 = str(start[0]), start[1]
        _publish(round_dir / "bindings.json", _json_line({
            "config": current.signature(), "optimizer_index": optimizer_index, "holdout": holdout_sha,
            "catalog": sha256_bytes((round_dir / "catalog/manifest.json").read_bytes()),
            "steps": [correction_steps, sft_steps, distill_steps],
        }))
        rollout = _stage(round_dir, "rollout", lambda directory: run_rollout(
            deepcopy(current), catalog=round_dir / "catalog", output=directory, device=device, sdpose_python=sdpose_python,
            round_index=index, update_index=optimizer_index, init_weights=None if start is None else start[0],
            init_sha=None if start is None else start[1],
        ))
        made, rollout_dir = rollout["result"], round_dir / rollout["attempt"]
        if not made["judge"]["valid_critiques"] or made.get("no_update_reason") == "judge_group_incomplete":
            # Without a usable Judge there is no reward, no defect and no Teacher; stop instead of repeating.
            failure = {"schema": "semantic_rl_single_sample_failure_v1", "round_index": index,
                       "stage": "rollout", "reason": made.get("no_update_reason") or "judge_unusable",
                       "errors": made["judge"]["errors"],
                       "rollout": rollout["attempt"]}
            _write_json(round_dir / f"failure-{rollout['attempt']}.json", failure)
            rounds_log.append(failure)
            print(f"Round {index} stopped: Judge failed the group check {made['judge']['errors']}", flush=True)
            break
        bridge_marker = round_dir / "bridge.stage.json"
        if made.get("config_signature", current.signature()) != current.signature():
            raise ValueError("Cached rollout configuration or parent differs")
        if cfg.enable_semantic_correction and not bridge_marker.is_file():
            bridge = write_bridge(deepcopy(current), round_dir=round_dir, rollout_dir=rollout_dir, round_index=index)
            _write_json(bridge_marker, {"schema": "semantic_rl_single_sample_stage_v1", "stage": "bridge",
                                        "attempt": rollout["attempt"], "result": bridge})
        # Round 1 starts from the initial LoRA; a pinned one is its own reference, a seeded one is checkpoint 0.
        initial_ref = initial_ref or ({"weights": str(start[0]), "weights_sha256": start[1]} if start
                                      else made["round_start_checkpoint"])
        update = made["update"]
        # Without an active region there is no RL policy, so the round-start policy stays the Teacher.
        teacher = made["round_start_checkpoint"] if update is None else update["checkpoint"]
        if update is not None:
            optimizer_index += update.get("epoch", cfg.rl.replay_epochs)
        fixed = {"status": "disabled"}
        if cfg.enable_semantic_correction:
            correction = _stage(round_dir, "correction", lambda directory: run_round_correction(
                deepcopy(current), round_dir=round_dir, rollout_dir=rollout_dir, output=directory, device=device,
                sdpose_python=sdpose_python, teacher_weights=teacher["weights"], teacher_sha=teacher["weights_sha256"],
                steps=correction_steps,
            ))
            fixed = correction["result"]
        data = fixed.get("approved_dataset") or {}
        sft = distill = None
        following, source = _reference(teacher), "rl" if update is not None else "round_start"
        if data.get("rows") and cfg.enable_correction_sft:
            dataset = Path(data["path"])
            if not dataset.is_absolute() and dataset.name == "corrections.jsonl":
                dataset = round_dir / correction["attempt"] / dataset.name
            if _file_sha256(dataset) != data["sha256"]:
                raise ValueError("Correction SFT dataset changed")
            sft = _stage(round_dir, "sft", lambda directory: run_round_sft(
                deepcopy(current), dataset=dataset, parent_weights=teacher["weights"],
                parent_sha=teacher["weights_sha256"], output=directory, device=device, steps=sft_steps,
            ))
            sft_checkpoint = sft["result"]["checkpoint"]
            following, source = _reference(sft_checkpoint), "rl_sft"
            stable = (fixed.get("teacher_evidence") or {}).get("stable")
            if _distillation_enabled(cfg, stable):
                distill = _stage(round_dir, "distill", lambda directory: run_round_distill(
                    deepcopy(current), dataset=dataset, evidence=round_dir / correction["attempt"] / "teacher_evidence.json",
                    teacher_weights=teacher["weights"], teacher_sha=teacher["weights_sha256"],
                    student_weights=sft_checkpoint["weights"], student_sha=sft_checkpoint["weights_sha256"],
                    output=directory, device=device, steps=distill_steps, stable=stable,
                ))
                if distill["result"]["valid"] is not True or distill["result"].get("mechanism_smoke"):
                    raise ValueError("Cannot promote an unverified or smoke-only distillation")
                following, source = _reference(distill["result"]["checkpoint"]), "rl_sft_distill"
        elif not data.get("rows"):
            source += "_no_approved_correction"
        gc.collect()
        torch.cuda.empty_cache()
        arms = [("initial", *_reference(initial_ref))]
        if index > 1:
            arms.append(("round_start", *_reference(made["round_start_checkpoint"])))
        if update is not None:
            arms.append(("rl", *_reference(update["checkpoint"])))
        if sft is not None:
            arms.append(("rl_sft", *_reference(sft["result"]["checkpoint"])))
        if distill is not None:
            arms.append(("rl_sft_distill", *_reference(distill["result"]["checkpoint"])))
        _stage(round_dir, "eval", lambda directory: run_round_eval(
            deepcopy(cfg), catalog=round_dir / "catalog", arms=arms, output=directory, device=device,
            sdpose_python=sdpose_python, seed=cfg.eval_seed, steps=cfg.rl.eval_steps,
        ))
        if holdout_catalog is not None:
            if _holdout_hash(catalog, holdout_catalog, cfg) != holdout_sha:
                raise ValueError("Holdout changed during the loop")
            _stage(round_dir, "holdout", lambda directory: run_round_eval(
                deepcopy(cfg), catalog=holdout_catalog, arms=arms, output=directory, device=device,
                sdpose_python=sdpose_python, seed=cfg.eval_seed, steps=cfg.rl.eval_steps,
            ))
        record = {
            "holdout_catalog_sha256": holdout_sha,
            "round_index": index, "directory": round_dir.name, "rollout_policy_version": made["rollout_policy_version"],
            "active_regions": made["active_regions"], "no_update_reason": made["no_update_reason"],
            "y0": fixed.get("y0"), "target_region_id": fixed.get("target_region_id"),
            "correction_status": fixed["status"], "approved_rows": data.get("rows", 0),
            "teacher_evidence_stable": (fixed.get("teacher_evidence") or {}).get("stable"),
            "sft": sft is not None, "distill": None if distill is None else distill["result"]["valid"],
            "evaluation_scope": "same_condition_new_seed", "eval_arms": [arm[0] for arm in arms],
            "next_policy": {"source": source, "path": str(following[0]), "sha256": following[1]},
        }
        _publish(round_dir / "summary.json", (json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))
        rounds_log.append(record)
        print(f"Round {index} complete: next policy from {source}", flush=True)
        start = following
    result = {
        "schema": "semantic_rl_single_sample_loop_v1", "config_signature": cfg.signature(), "rounds": rounds_log,
        "stopped": bool(rounds_log) and rounds_log[-1].get("schema") == "semantic_rl_single_sample_failure_v1",
        "seeds": seeds, "catalog_sha256": load_condition(round_dir / "catalog", cfg)[0]["manifest_sha256"],
    }
    _publish(output / "loop.json", (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    return result
