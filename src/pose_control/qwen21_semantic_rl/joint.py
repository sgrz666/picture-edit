"""Joint training on independently measured RL, SFT, distillation and KL gradients."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from itertools import combinations
import math
from pathlib import Path
import random

import torch

from src.pose_control.qwen21_full.frozen_bfs_lora import _file_sha256, _tensor_digest
from src.pose_control.qwen21_full.native_rl.pose_worker import SDPoseWorker
from src.pose_control.qwen21_full.native_rl.runner import FrozenReference

from .advantage import global_advantages
from .checkpoint import LORA_FILENAME, _lora_inventory, load_checkpoint, save_checkpoint
from .conditioning import encode_condition
from .correspondence import task_prompt
from .config import JointConfigSpec, SemanticRLConfig
from .correction_data import _commit_path, load_correction_data
from .distill import (_lock_evidence, _require_enabled, distill_training_loss, load_frozen_teacher,
                      prepare_distill_example, prepare_distill_point)
from .gradient_audit import GradientAudit
from .judge.backends import MockJudge
from .judge.client import JudgeClient
from .judge_study import _asset, _fixture_response, content_class
from .lora import lora_parameters_digest, select_trainable_and_frozen, verify_freeze_integrity
from .rewards import load_reward_bank
from .runtime import load_pipeline
from .sampler import choose_sde_steps, sample_candidate
from .sft import prepare_sft_example, sft_training_loss
from .spatial_rl import (SpatialBatch, _frozen_digest, _make_group, _policy_version, _selected_groups, _write_json,
                         has_policy_signal, iter_spatial_transition_losses, prepare_replay)


_TERMS = ("rl", "sft", "distill", "kl")
_AUXILIARY = ("sft", "distill")
_MIN_COSINE_NORM = 1e-12


@dataclass
class _ObjectiveGradient:
    gradients: list[torch.Tensor | None]
    loss: float = 0.0


def _weights(cfg: JointConfigSpec) -> dict[str, float]:
    return dict(rl=cfg.lambda_rl, sft=cfg.lambda_sft, distill=cfg.lambda_distill, kl=cfg.beta_kl)


def _accumulate_gradients(loss, parameters, objective, *, scale=1.0, retain_graph=False) -> None:
    if loss.ndim != 0 or not torch.isfinite(loss.detach()):
        raise RuntimeError("Joint objective must be a finite scalar")
    objective.loss += float(loss.detach()) * scale
    if not loss.requires_grad:
        return
    gradients = torch.autograd.grad(loss * scale, parameters, retain_graph=retain_graph, allow_unused=True)
    for index, gradient in enumerate(gradients):
        if gradient is not None:
            dtype = torch.float64 if gradient.dtype == torch.float64 else torch.float32
            current = objective.gradients[index]
            if current is None:
                objective.gradients[index] = gradient.detach().to(dtype=dtype, copy=True)
            else:
                current.add_(gradient.detach())


def _dot(left, right) -> float:
    terms = [torch.dot(a.reshape(-1), b.reshape(-1)) for a, b in zip(left, right, strict=True)
             if a is not None and b is not None]
    return float(torch.stack(terms).sum()) if terms else 0.0


def _norm(gradients) -> float:
    squared = _dot(gradients, gradients)
    if not math.isfinite(squared):
        raise RuntimeError("Joint objective produced a non-finite gradient")
    return math.sqrt(squared)


def _combine(objectives, weights: dict[str, float], count: int) -> list[torch.Tensor | None]:
    combined = [None] * count
    for name, weight in weights.items():
        if name not in objectives or not weight:
            continue
        for index, gradient in enumerate(objectives[name].gradients):
            if gradient is not None:
                if combined[index] is None:
                    combined[index] = gradient * weight
                else:
                    combined[index].add_(gradient, alpha=weight)
    return combined


def _apply_joint_gradients(optimizer, parameters, objectives, *, cfg: JointConfigSpec, phase: str, max_grad: float) -> dict:
    configured = _weights(cfg)
    norms = {name: _norm(objective.gradients) for name, objective in objectives.items()}
    cosines = {}
    for left, right in combinations(_TERMS, 2):
        cosine = None
        if min(norms.get(left, 0.0), norms.get(right, 0.0)) > _MIN_COSINE_NORM:
            cosine = _dot(objectives[left].gradients, objectives[right].gradients) / (norms[left] * norms[right])
            cosine = max(-1.0, min(1.0, cosine))
        cosines[f"{left}_{right}"] = cosine

    effective = {name: weight if name in objectives and (phase == "summed" or name in (phase, "kl")) else 0.0
                 for name, weight in configured.items()}
    auxiliary_scale, ratio = 1.0, None
    rl_norm = effective["rl"] * norms.get("rl", 0.0)
    if phase == "summed" and rl_norm > _MIN_COSINE_NORM and any(effective[name] for name in _AUXILIARY):
        auxiliary = _combine(objectives, {name: effective[name] for name in _AUXILIARY}, len(parameters))
        ratio = _norm(auxiliary) / rl_norm
        del auxiliary
        if cfg.max_aux_grad_ratio is not None and ratio > cfg.max_aux_grad_ratio:
            auxiliary_scale = cfg.max_aux_grad_ratio / ratio
            for name in _AUXILIARY:
                effective[name] *= auxiliary_scale

    optimizer.zero_grad(set_to_none=True)
    gradients = _combine(objectives, effective, len(parameters))
    for parameter, gradient in zip(parameters, gradients, strict=True):
        parameter.grad = None if gradient is None else gradient.to(dtype=parameter.dtype)
    del gradients
    gradient_norm = float(torch.nn.utils.clip_grad_norm_(parameters, max_grad, error_if_nonfinite=True))
    if gradient_norm <= 0:
        raise RuntimeError(f"Joint {phase} update produced no LoRA gradient")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return {
        "terms": {name: {"computed": name in objectives, "active": effective[name] > 0,
                          "configured_weight": configured[name], "effective_weight": effective[name],
                          "gradient_norm": norms.get(name), "loss": objectives[name].loss if name in objectives else None}
                  for name in _TERMS},
        "pairwise_cosines": cosines, "gradient_norm": gradient_norm,
        "weighted_loss": sum(effective[name] * objective.loss for name, objective in objectives.items()),
        "auxiliary_to_rl_ratio": ratio, "auxiliary_scale": auxiliary_scale,
    }


def _plan(cfg: SemanticRLConfig, mechanism_smoke: bool) -> tuple[tuple[str, ...], tuple[str, ...], bool]:
    joint = cfg.joint
    weights = _weights(joint)
    if joint.schedule not in ("alternating", "summed") or (joint.schedule == "alternating" and (
        not joint.cycle or any(name not in _TERMS[:-1] for name in joint.cycle)
    )):
        raise ValueError("Expected an alternating RL/SFT/distill cycle or a summed schedule")
    if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in weights.values()):
        raise ValueError("Joint objective weights must be finite and nonnegative")
    cap = joint.max_aux_grad_ratio
    if cap is not None and (type(cap) not in (int, float) or not math.isfinite(cap) or cap <= 0):
        raise ValueError("The auxiliary gradient ratio cap must be positive and finite")
    enabled = {"rl": cfg.enable_spatial_rl, "sft": cfg.enable_correction_sft,
               "distill": cfg.enable_velocity_distillation or mechanism_smoke}
    cycle = tuple(name for name in joint.cycle if weights[name] and enabled[name]) if joint.schedule == "alternating" else ()
    terms = tuple(dict.fromkeys(cycle)) if joint.schedule == "alternating" else tuple(
        name for name in _TERMS[:-1] if weights[name] and enabled[name]
    )
    if not terms:
        raise ValueError("Joint training requires at least one enabled positive objective")
    use_kl = bool(cfg.enable_reference_kl and weights["kl"])
    return terms, cycle, use_kl


def _prepare_corpus(dataset, evidence, teacher_weights, teacher_sha, cfg, *, use_distill, mechanism_smoke):
    if dataset is None:
        raise ValueError("Joint SFT or distillation requires a committed correction dataset")
    dataset = dataset.resolve(strict=True)
    commit = _commit_path(dataset)
    dataset_sha, commit_sha = _file_sha256(dataset), _file_sha256(commit)
    rows = load_correction_data(dataset)
    corpus = {"path": str(dataset), "sha256": dataset_sha, "commit_file_sha256": commit_sha, "rows": len(rows)}
    teacher_record, evidence_record = None, None
    if use_distill:
        _require_enabled(cfg, mechanism_smoke)
        if evidence is None or teacher_weights is None or not teacher_sha:
            raise ValueError("Joint distillation requires SHA-pinned Teacher weights and bound evidence")
        teacher_weights = teacher_weights.resolve(strict=True)
        evidence = evidence.resolve(strict=True)
        if _file_sha256(teacher_weights) != teacher_sha:
            raise ValueError("Joint Teacher weights SHA256 differs")
        evidence_sha = _file_sha256(evidence)
        binding_report = evidence.with_name("run.json")
        binding_sha = _file_sha256(binding_report) if binding_report.is_file() else None
        lock = _lock_evidence(evidence, dataset_sha, teacher_sha, rows, mechanism_smoke=mechanism_smoke)
        if (_file_sha256(evidence) != evidence_sha
                or (binding_sha is not None and _file_sha256(binding_report) != binding_sha)):
            raise ValueError("Joint Teacher evidence changed during validation")
        teacher_record = {"path": str(teacher_weights), "sha256": teacher_sha,
                          "policy_version": lock["teacher_policy_version"], "update_mode": "frozen"}
        evidence_record = {"path": str(evidence), "sha256": evidence_sha, "stable": lock["stable"],
                           "binding_report_sha256": binding_sha if lock.get("dataset_sha256") is None else None}
    if _file_sha256(dataset) != dataset_sha or _file_sha256(commit) != commit_sha:
        raise ValueError("Joint correction dataset changed during validation")
    return rows, corpus, teacher_record, evidence_record


def _reference_batch(pipe, cfg, group, root, *, base_sha, policy, number, seed) -> SpatialBatch:
    """Sample fixed-support KL transitions without acquiring Judge or reward evidence."""
    source = _asset(root, group["source"], "source", content_class(group))
    pose = _asset(root, group["pose"], "pose guide", "pose_skeleton_render")
    condition = encode_condition(pipe, task_prompt(group), {"source": source.path, "pose": pose.path},
                                 target_hw=tuple(group["hw"]), base_sha256=base_sha)
    if tuple(record[2] for record in condition.references) != (source.sha256, pose.sha256):
        raise ValueError("Reference rollout condition differs from the locked study assets")
    selected_steps = choose_sde_steps(cfg.rl.sde_steps, cfg.rl.sde_mode, number)
    if not selected_steps:
        raise ValueError("Joint KL needs a stochastic step")
    count = cfg.rl.group_size
    rollouts = [sample_candidate(pipe, condition, seed=seed + i, steps=cfg.rl.steps, policy_version=policy,
                                sde_steps=selected_steps, noise_level=cfg.rl.noise_level) for i in range(count)]
    return SpatialBatch(condition, rollouts, torch.empty(count, 0, rollouts[0].final_latent.shape[1]),
                        torch.empty(count, 0), torch.zeros(count))


def _collect_batches(pipe, cfg, selected, *, output, client, bank, base_sha, policy, update_index, mechanism_smoke):
    pipe.transformer.eval()
    batches, rewards, provenance = [], [], []
    batch_dir = output / f"batch-{update_index:04d}"
    batch_dir.mkdir(exist_ok=False)
    for offset, (group, root, catalog_sha) in enumerate(selected):
        number = update_index * len(selected) + offset
        seed = (cfg.seed + number * cfg.rl.group_size) % (2**64 - cfg.rl.group_size + 1)
        directory = batch_dir / group["group_id"]
        kwargs = dict(base_sha=base_sha, policy=policy, number=number, seed=seed)
        if client is None:
            batch = _reference_batch(pipe, cfg, group, root, **kwargs)
        else:
            batch, values = _make_group(pipe, cfg, group, root, directory, client=client, bank=bank, **kwargs)
            rewards.append(values)
        batches.append(batch)
        provenance.append({"group_id": group["group_id"], "catalog_sha256": catalog_sha,
                           "condition_sha256": batch.condition.condition_sha256, "policy_version": policy,
                           "directory": str(directory.relative_to(output)) if client is not None else None,
                           "rollout_seeds": [rollout.seed for rollout in batch.rollouts],
                           "sde_steps": batch.rollouts[0].schedule["sde_steps"],
                           "regional_credit": bool(batch.masks.any())})
    if client is not None:
        mode = "sum" if sum(weight > 0 for weight in cfg.rl.global_weights.values()) == 1 else "gdpo-guarded"
        values, trace = global_advantages(rewards, cfg.rl.global_weights,
            mode="masked-gdpo" if cfg.rl.masked_min_valid is not None else mode,
            min_valid=cfg.rl.masked_min_valid)
        for batch, value in zip(batches, values, strict=True):
            batch.global_advantage = value
        _write_json(batch_dir / "global_advantages.json", trace)
        if not mechanism_smoke and not has_policy_signal(batches, cfg.rl, update_index):
            raise RuntimeError("No active global or regional policy signal; no optimizer step")
    _write_json(batch_dir / "rollouts.json", {"groups": provenance})
    return batches, provenance


def _measure_policy(transformer, parameters, batches, objectives, *, cfg, reference, policy, update_index) -> dict:
    transitions = sum(len(rollout.replay) for batch in batches for rollout in batch.rollouts)
    if not transitions:
        raise ValueError("Joint policy and reference objectives need stochastic replay transitions")
    parity = prepare_replay(transformer, batches, policy, cfg=cfg, reference=reference)
    ratio_error, region_loss, global_loss = 0.0, 0.0, 0.0
    scale = 1 / transitions
    audit = GradientAudit(parameters) if cfg.rl.gradient_diagnostics and "rl" in objectives else None
    for losses in iter_spatial_transition_losses(
        transformer, batches, cfg=cfg, rollout_policy=policy, update_index=update_index, first_epoch=True,
    ):
        ratio_error = max(ratio_error, losses.first_replay_deviation)
        if audit is not None:
            audit.transition(losses, batches[losses.batch_index], cfg.rl, transitions)
        if "rl" in objectives:
            rl = cfg.rl.lambda_region * losses.region + cfg.rl.lambda_global * losses.global_loss
            _accumulate_gradients(rl, parameters, objectives["rl"], scale=scale, retain_graph="kl" in objectives)
            region_loss += float(losses.region.detach()) * scale
            global_loss += float(losses.global_loss.detach()) * scale
        if "kl" in objectives:
            _accumulate_gradients(losses.kl, parameters, objectives["kl"], scale=scale)
    return {"gradient_audit": audit.report() if audit else None, "first_replay_parity": parity, "differentiable_first_replay_deviation": ratio_error,
            "rl_transitions": transitions, "region_loss": region_loss if "rl" in objectives else None,
            "global_loss": global_loss if "rl" in objectives else None}


def _measure_auxiliary(pipe, parameters, row, objectives, *, cfg, teacher, base_sha, update_index) -> dict:
    transformer = pipe.transformer
    transformer.train()
    distill = prepare_distill_example(pipe, row, base_sha256=base_sha) if "distill" in objectives else None
    provenance = {"sft": None, "distill": None}
    if "sft" in objectives:
        example = (distill.student if distill is not None and cfg.sft.mode == "feedback_free"
                   else prepare_sft_example(pipe, row, base_sha256=base_sha, mode=cfg.sft.mode))
        device = example.target_latent.device
        generator = torch.cuda.default_generators[device.index] if device.type == "cuda" else torch.default_generator
        loss = sft_training_loss(transformer, example, cfg=cfg.sft, generator=generator)
        _accumulate_gradients(loss, parameters, objectives["sft"])
        del loss
        provenance["sft"] = {"case_id": row["case_id"], "arm": row["arm"], "mode": cfg.sft.mode,
                             "weighting": cfg.sft.weighting, "condition_sha256": example.condition.condition_sha256,
                             "mask_sha256": example.mask_sha256}
    if distill is not None:
        device = distill.student.target_latent.device
        generator = torch.cuda.default_generators[device.index] if device.type == "cuda" else torch.default_generator
        point = prepare_distill_point(pipe, distill, mode=cfg.distill.mode, generator=generator,
                                      rollout_steps=cfg.rl.steps, step=update_index)
        loss = distill_training_loss(transformer, distill, point, cfg=cfg.distill, reference=teacher)
        _accumulate_gradients(loss, parameters, objectives["distill"])
        provenance["distill"] = {"case_id": row["case_id"], "arm": row["arm"], "mode": cfg.distill.mode,
                                 "student_condition_sha256": distill.student.condition.condition_sha256,
                                 "teacher_condition_sha256": distill.teacher.condition_sha256,
                                 "mask_sha256": distill.student.mask_sha256, "state": point.record}
    return provenance


def _reference_digest(names, reference) -> str | None:
    if reference is None:
        return None
    return _tensor_digest(zip(names, reference.weights, strict=True))


def run_joint(
    cfg: SemanticRLConfig,
    *,
    manifests: list[Path],
    group_ids: list[str],
    dataset: Path | None,
    evidence: Path | None,
    teacher_weights: Path | None,
    teacher_sha: str | None,
    output: Path,
    device: str,
    sdpose_python: Path | None,
    updates: int,
    mechanism_smoke: bool = False,
) -> dict:
    """Run new on-policy cohorts with sequential gradient measurements at each Student state."""
    terms, cycle, use_kl = _plan(cfg, mechanism_smoke)
    use_rl = "rl" in terms
    use_distill = "distill" in terms
    cfg.require_single_prompt()
    cfg.require_fixed_loop()
    if not cfg.train_lora or type(updates) is not int or updates < 1:
        raise ValueError("Joint training requires LoRA and a positive update count")
    if (type(cfg.seed) is not int or not 0 <= cfg.seed < 2**64
            or any(not math.isfinite(x) or x <= 0 for x in (cfg.rl.lr, cfg.rl.max_grad))
            or not math.isfinite(cfg.rl.weight_decay) or cfg.rl.weight_decay < 0):
        raise ValueError("Invalid joint optimizer parameters or seed")
    if (use_rl or use_kl or use_distill) and (type(cfg.rl.steps) is not int or cfg.rl.steps < 2):
        raise ValueError("Joint rollout and distillation require at least two denoising steps")
    if (use_rl or use_kl) and (type(cfg.rl.group_size) is not int or cfg.rl.group_size < 2):
        raise ValueError("Joint replay needs at least two candidates per group")
    if use_rl and sdpose_python is None:
        raise ValueError("Joint RL requires the SDPose evaluator environment")
    if not cfg.lora.init_from or not cfg.lora.init_sha256:
        raise ValueError("Joint training requires a SHA-pinned Student initialization")
    parent_path = Path(cfg.lora.init_from).resolve(strict=True)
    if _file_sha256(parent_path) != cfg.lora.init_sha256:
        raise ValueError("Joint Student initialization SHA256 differs")
    parent = {"path": str(parent_path), "sha256": cfg.lora.init_sha256}
    selected = _selected_groups(manifests, group_ids, cfg) if use_rl or use_kl else []
    if use_rl:
        from .calibration import validate_body_calibration
        validate_body_calibration(cfg, manifests)
        if cfg.region.credit_protocol != "legacy" and len(selected) != cfg.rl.groups_per_update:
            raise ValueError("Supply exactly groups_per_update distinct groups per cohort")
    rows, corpus, teacher_record, evidence_record = (
        _prepare_corpus(dataset, evidence, teacher_weights, teacher_sha, cfg, use_distill=use_distill,
                        mechanism_smoke=mechanism_smoke)
        if "sft" in terms or use_distill else ([], None, None, None)
    )
    mock_judge = use_rl and cfg.judge.backend == "mock"
    if mock_judge and not mechanism_smoke:
        raise ValueError("Mock Judge scores are restricted to a joint mechanism smoke")

    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "config.json", cfg.to_dict())
    cuda = torch.device(device).type == "cuda"
    if cuda:
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    pipe, base_sha, initial_policy, initialization = load_pipeline(cfg, device, train_lora=True)
    transformer = pipe.transformer
    parameters, frozen = select_trainable_and_frozen(transformer)
    live, _ = _lora_inventory(transformer, cfg.lora.adapter_name)
    if cfg.rl.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()
    optimizer = torch.optim.AdamW(parameters, lr=cfg.rl.lr, weight_decay=cfg.rl.weight_decay)
    reference = FrozenReference(live.values(), storage_device="cpu") if use_kl else None
    teacher = (load_frozen_teacher(transformer, Path(teacher_record["path"]), teacher_sha=teacher_record["sha256"],
                                   adapter_name=cfg.lora.adapter_name) if teacher_record is not None else None)
    reference_sha = _reference_digest(live, reference)
    teacher_digest = _reference_digest(live, teacher)
    initial_digest = lora_parameters_digest(transformer)
    print("Verifying frozen Qwen tensors before joint training", flush=True)
    frozen_hash = _frozen_digest(pipe)
    torch.manual_seed(cfg.seed)
    order = list(range(len(rows)))
    random.Random(cfg.seed).shuffle(order)

    client, bank, evaluator = None, None, None
    usage_before, history = None, []
    with ExitStack() as resources:
        if use_rl:
            backend = MockJudge(_fixture_response, revision="joint-fixture-v1") if mock_judge else None
            client = JudgeClient(cfg.judge, backend)
            usage_before = client.ledger.summary() if client.ledger is not None else None
            worker = resources.enter_context(SDPoseWorker(sdpose_python, device=device))
            bank, evaluator = load_reward_bank(cfg.models_root, worker)
        for index in range(updates):
            policy = _policy_version(transformer, base_sha, index)
            phase = cycle[index % len(cycle)] if cfg.joint.schedule == "alternating" else "summed"
            objectives = {name: _ObjectiveGradient([None] * len(parameters)) for name in (*terms, *(("kl",) if use_kl else ()))}
            modal = {"rl": None, "sft": None, "distill": None}
            parity = {"first_replay_parity": None, "differentiable_first_replay_deviation": None,
                      "rl_transitions": 0, "region_loss": None, "global_loss": None}
            if selected:
                batches, provenance = _collect_batches(
                    pipe, cfg, selected, output=output, client=client, bank=bank, base_sha=base_sha, policy=policy,
                    update_index=index, mechanism_smoke=mechanism_smoke,
                )
                parity = _measure_policy(transformer, parameters, batches, objectives, cfg=cfg, reference=reference,
                                         policy=policy, update_index=index)
                if not cfg.rl.post_update_samples:
                    del batches
                modal["rl"] = {"groups": provenance, "objective": cfg.rl.region_objective if use_rl else None,
                               "judge_mock": mock_judge, "judge_backend": cfg.judge.backend if use_rl else None,
                               "regional_credit": any(group["regional_credit"] for group in provenance),
                               "lambda_region": cfg.rl.lambda_region, "lambda_global": cfg.rl.lambda_global}
            if rows:
                modal.update(_measure_auxiliary(pipe, parameters, rows[order[index % len(order)]], objectives,
                                                cfg=cfg, teacher=teacher, base_sha=base_sha, update_index=index))
            trace = _apply_joint_gradients(optimizer, parameters, objectives, cfg=cfg.joint, phase=phase, max_grad=cfg.rl.max_grad)
            del objectives
            if selected and cfg.rl.post_update_samples:
                from .spatial_rl import post_update_audit
                trace["post_update"] = post_update_audit(transformer, batches, policy, cfg)
                del batches
            trace.update(**parity, step=index + 1, phase=phase, policy_version_before=policy,
                         policy_version_after=_policy_version(transformer, base_sha, index + 1), modal_terms=modal,
                         distill_state=modal["distill"]["state"] if modal["distill"] is not None else None)
            _write_json(output / f"update-{index + 1:06d}.json", trace)
            history.append(trace)
            print(f"Joint {phase} step {index + 1}/{updates}, gradient {trace['gradient_norm']:.6g}", flush=True)

    final_digest = lora_parameters_digest(transformer)
    if final_digest == initial_digest or not all(torch.isfinite(parameter).all() for parameter in parameters):
        raise RuntimeError("Joint training did not produce finite changed Student LoRA weights")
    verify_freeze_integrity(transformer, expected_lora_count=len(parameters))
    if _frozen_digest(pipe) != frozen_hash or any(parameter.grad is not None for parameter in frozen):
        raise RuntimeError("A frozen Qwen tensor changed during joint training")
    checkpoint = output / f"checkpoint-{updates:06d}"
    policy = history[-1]["policy_version_after"]
    marker = save_checkpoint(checkpoint, transformer, optimizer, cfg=cfg, step=updates, base_sha256=base_sha,
                             policy_version=policy, reference=reference,
                             extra={"parent": parent, "dataset": corpus, "teacher": teacher_record,
                                    "teacher_evidence": evidence_record, "mechanism_smoke": mechanism_smoke,
                                    "schedule": cfg.joint.schedule, "example_order": order})
    transformer.eval()
    restored = load_checkpoint(checkpoint, transformer, None, cfg=cfg, base_sha256=base_sha, reference=reference)
    if (restored["commit_sha256"] != marker["commit_sha256"] or lora_parameters_digest(transformer) != final_digest
            or restored["reference_digest"] != reference_sha or _reference_digest(live, reference) != reference_sha
            or _reference_digest(live, teacher) != teacher_digest):
        raise RuntimeError("Joint checkpoint replay did not reproduce the Student and frozen references")

    report = {
        "schema": "semantic_rl_joint_run_v1", "base_manifest_sha256": base_sha, "config_signature": cfg.signature(),
        "parent": parent, "dataset": corpus, "teacher": teacher_record, "teacher_evidence": evidence_record,
        "schedule": cfg.joint.schedule, "cycle": list(cycle), "enabled_objectives": [*terms, *(["kl"] if use_kl else [])],
        "mechanism_smoke": mechanism_smoke, "judge_mock": mock_judge, "evaluator": evaluator,
        "group_size": cfg.rl.group_size if selected else None, "denoise_steps": cfg.rl.steps if selected or use_distill else None,
        "initial_student_policy_version": initial_policy, "student_initialization": initialization, "policy_version": policy,
        "initial_lora_digest": initial_digest, "final_lora_digest": final_digest,
        "frozen_sha256": frozen_hash, "frozen_unchanged": True, "kl_reference_digest": reference_sha,
        "teacher_lora_digest": teacher_digest, "teacher_unchanged": True if teacher is not None else None,
        "optimizer_updates": history, "checkpoint": {"path": checkpoint.name, "commit_sha256": marker["commit_sha256"],
                                                      "weights_sha256": marker["files"][LORA_FILENAME], "reloaded": True},
        "judge_budget_before": usage_before,
        "judge_budget_after": client.ledger.summary() if client is not None and client.ledger is not None else None,
        "peak_allocated_cuda_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
        "peak_reserved_cuda_bytes": torch.cuda.max_memory_reserved(device) if cuda else None,
    }
    _write_json(output / "run.json", report)
    return report
