"""Independent Teacher study and Student training stages for experimental SSCD."""
from __future__ import annotations

from dataclasses import asdict
import math
from pathlib import Path
import random
import time

import torch

from src.pose_control.qwen21_full.frozen_bfs_lora import _file_sha256
from src.pose_control.qwen21_full.native_rl.pose_worker import SDPoseWorker

from .checkpoint import _read_commit, load_checkpoint, save_checkpoint
from .config import claim_directory, sha256_json
from .correction_buffer import CorrectionBuffer
from .correction_group import CorrectionGroup
from .distill import _require_enabled
from .distill_v2 import DistillV2, Teachers, aligned_loss
from .judge.group_reward import GroupRewardJudge
from .lora import lora_parameters_digest, select_trainable_and_frozen, verify_freeze_integrity
from .rewards import load_reward_bank
from .runtime import load_pipeline
from .spatial_rl import _frozen_digest, _policy_version, _selected_groups, _write_json
from .teacher_evaluation import paired_summary, require_evidence


def _protocol(cfg, options, teachers, evaluator):
    return {"method": options.method, "regional": options.regional, "comparison": "same_workspace_y0_v1",
            "teacher_checkpoint_sha256": teachers.sha256,
            "teacher_policy_version": teachers.version, "student_sha256": cfg.lora.init_sha256,
            "base_sha256": cfg.base_manifest_sha256, "adapter": sha256_json(asdict(cfg.lora)),
            "evaluator": sha256_json(evaluator), "judge": sha256_json(asdict(cfg.judge)),
            "gate": asdict(cfg.correction), "region": sha256_json(asdict(cfg.region)),
            "group_size": cfg.rl.group_size, "steps": cfg.rl.steps, "candidates": options.candidates,
            "precision": cfg.rl.precision, "sampler": options.sampler, "noise_level": cfg.rl.noise_level,
            "sde_steps": cfg.rl.sde_steps if options.sampler == "sde" else [],
            "gamma": options.gamma, "timing": asdict(options.timing)}


def _restore(path, model, optimizer, cfg, teachers, bindings):
    marker, _ = _read_commit(path, cfg, cfg.base_manifest_sha256)
    saved = dict(marker["extra"])
    cursor = saved.pop("sampling_cursor")
    if saved != bindings or marker["reference_digest"] != bindings["reference_digest"]:
        raise ValueError("V2 checkpoint changed the Teacher, reference, study, data or objective")
    restored = load_checkpoint(path, model, optimizer, cfg=cfg, base_sha256=cfg.base_manifest_sha256,
                               reference=teachers.reference)
    step = restored["step"]
    if (restored != marker or _policy_version(model, cfg.base_manifest_sha256, step) != restored["policy_version"]):
        raise ValueError("V2 checkpoint does not reproduce the Student policy")
    teachers.verify(model)
    return step, cursor


def _update(pipe, optimizer, active, entries, teachers, cfg, options, step, rng, output):
    device = active[0].device
    if device.type == "cuda":
        stream = torch.cuda.current_stream(device)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(stream)
    optimizer.zero_grad(set_to_none=True)
    records = []
    for i, entry in enumerate(entries):
        loss, record = aligned_loss(pipe, entry, teachers, options=options, step=step, rng=rng,
                                    error_alpha=cfg.distill.error_alpha,
                                    heatmap=output / f"velocity-{step + 1:06d}-{i:03d}.png")
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite V2 loss")
        # Finish backward before another frozen LoRA swap touches the live parameter versions.
        (loss / len(entries)).backward()
        records.append(record)
    norm = float(torch.nn.utils.clip_grad_norm_(active, cfg.distill.max_grad, error_if_nonfinite=True))
    if norm <= 0:
        raise RuntimeError("V2 update has no Student LoRA gradient")
    optimizer.step()
    gpu_ms = None
    if device.type == "cuda":
        end.record(stream)
        end.synchronize()
        gpu_ms = start.elapsed_time(end)
    optimizer.zero_grad(set_to_none=True)
    if not all(torch.isfinite(p).all() for p in active):
        raise RuntimeError("Non-finite Student LoRA")
    return {"step": step + 1, "gradient_norm": norm, "examples": records, "kd_cuda_ms": gpu_ms,
            "repair_loss": sum(r["repair_loss"] for r in records) / len(records),
            "keep_loss": sum(r["keep_loss"] for r in records) / len(records)}


def sample_update(collect, selected, policy, options, cursor, groups, rng):
    pool = CorrectionBuffer(options.ratios)
    first = cursor["groups"]
    for retry in range(options.resamples + 1):
        for _ in range(groups if retry == 0 else 1):
            index = cursor["groups"]
            batch, _ = collect(index, selected[index % len(selected)], policy)
            cursor["groups"] += 1
            pool.entries.extend(batch.entries)
        entries = pool.sample(policy, rng, options.batch_size)
        if any(e.status == "verified" for e in entries):
            break
    else:
        entries = []
        cursor["skipped"] += 1
    cursor["attempts"] += 1
    return entries, {"first_group": first, "groups": cursor["groups"] - first, "retries": retry,
                     "skipped": not entries, "attempt": cursor["attempts"], "policy_version": policy}


def run_v2(cfg, options: DistillV2, *, manifests, group_ids, output: Path, teacher_dir: Path, teacher_sha: str,
           device: str, sdpose_python: Path, evaluate: bool, updates=1, evidence=None, review=None, resume=None):
    cfg.validate()
    cfg.require_single_prompt()
    if (not cfg.train_lora or not cfg.enable_semantic_correction or cfg.correction.max_rounds != 1
            or cfg.judge.evaluation_mode != "group_workspace" or cfg.distill.teacher_update_mode != "frozen"
            or cfg.rl.steps < 2 or cfg.region.visibility_policy != "review"):
        raise ValueError("V2 requires one-round correction, reviewed Gemini groups and a frozen Teacher")
    if not cfg.lora.init_from or _file_sha256(Path(cfg.lora.init_from)) != cfg.lora.init_sha256:
        raise ValueError("V2 requires a SHA-pinned Student LoRA")
    if not evaluate:
        _require_enabled(cfg, False)
        if (cfg.distill.mode != "on_policy" or not evidence or not review or updates < 1
                or not 0 < cfg.distill.lr < math.inf or not 0 < cfg.distill.max_grad < math.inf
                or not 0 <= cfg.distill.error_alpha < math.inf):
            raise ValueError("V2 training requires on_policy KD, valid optimizer settings and reviewed evidence")
    selected = _selected_groups(manifests, group_ids, cfg)
    keys = {sha256_json([g["source"]["sha256"], g["pose"]["sha256"]]) for g, _, _ in selected}
    catalogs = [[g["group_id"], sha] for g, _, sha in selected]

    claim_directory(output)
    _write_json(output / "config.json", cfg.to_dict())
    _write_json(output / "distill_v2.json", asdict(options))
    pipe, base, _, _ = load_pipeline(cfg, device, train_lora=True)
    model = pipe.transformer
    active, frozen = select_trainable_and_frozen(model)
    teachers = Teachers.load(model, cfg, teacher_dir, teacher_sha)
    teachers.verify(model)
    if evaluate and keys & teachers.training_conditions:
        raise ValueError("Teacher evaluation must use conditions held out from Corrector training")
    base_digest = _frozen_digest(pipe)
    initial = lora_parameters_digest(model)
    torch.manual_seed(cfg.seed)
    with SDPoseWorker(sdpose_python, device=device) as worker:
        bank, evaluator = load_reward_bank(cfg.models_root, worker)
        protocol = _protocol(cfg, options, teachers, evaluator)
        _write_json(output / "evaluator.json", evaluator)
        if not evaluate:
            proof = require_evidence(evidence, review, protocol=protocol, training_conditions=keys | teachers.training_conditions)
        judge = GroupRewardJudge(cfg.judge)

        def collect(index, item, version):
            group, root, _ = item
            stage = CorrectionGroup(pipe, cfg, group, root, bank=bank, judge=judge, policy=version,
                                    directory=output / f"group-{index:06d}")
            seed = cfg.seed + index * cfg.rl.group_size * (1 + options.candidates)
            return stage.collect(teachers, options, seed=seed, evaluate=evaluate)

        if evaluate:
            policy = _policy_version(model, base, 0)
            cases = []
            for index, item in enumerate(selected):
                _, rows = collect(index, item, policy)
                cases.extend(rows)
            report = {"schema": "teacher_evaluation_v2", "protocol": protocol, "cases": cases,
                      "catalogs": catalogs, "heldout_conditions": sorted(keys),
                      "rollouts": len(selected) * cfg.rl.group_size, "actionable": len(cases),
                      "summary": paired_summary(cases)}
            if lora_parameters_digest(model) != initial:
                raise RuntimeError("Teacher evaluation modified the Student")
        else:
            bindings = {"schema": "student_sscd_v2", "protocol": protocol, "study": proof,
                        "reference_digest": initial, "options_sha256": sha256_json(asdict(options)),
                        "catalogs": catalogs,
                        "parent": {"path": str(cfg.lora.init_from), "sha256": cfg.lora.init_sha256}}
            optimizer = torch.optim.AdamW(active, lr=cfg.distill.lr, weight_decay=0.)
            start, cursor = (_restore(resume, model, optimizer, cfg, teachers, bindings) if resume else
                             (0, {"groups": 0, "skipped": 0, "attempts": 0}))
            if updates <= start:
                raise ValueError("Specify a total update count greater than the restored step")
            if cfg.rl.gradient_checkpointing:
                model.enable_gradient_checkpointing()
            model.train()
            groups = min(cfg.rl.groups_per_update, len(selected))
            step = start
            checkpoint = None

            def save_current():
                path = output / f"checkpoint-{step:06d}"
                save_checkpoint(path, model, optimizer, cfg=cfg, step=step,
                                base_sha256=base, policy_version=_policy_version(model, base, step),
                                reference=teachers.reference, extra={**bindings, "sampling_cursor": cursor})
                return path

            while step < updates and cursor["skipped"] <= options.max_skips:
                started = time.perf_counter()
                policy = _policy_version(model, base, step)
                rng = random.Random(cfg.seed + cursor["attempts"])
                entries, attempt = sample_update(collect, selected, policy, options, cursor, groups, rng)
                _write_json(output / f"attempt-{cursor['attempts']:06d}.json", attempt)
                if not entries:
                    continue
                record = _update(pipe, optimizer, active, entries, teachers, cfg, options, step, rng, output)
                step += 1
                record.update(sampling=attempt, wall_seconds=time.perf_counter() - started)
                _write_json(output / f"update-{step:06d}.json", record)
                if step == updates or (cfg.rl.save_every > 0 and step % cfg.rl.save_every == 0):
                    checkpoint = save_current()
            final = lora_parameters_digest(model)
            if step > start:
                if not checkpoint or checkpoint.name != f"checkpoint-{step:06d}":
                    checkpoint = save_current()
                _restore(checkpoint, model, None, cfg, teachers, bindings)
                if final == initial or final != lora_parameters_digest(model):
                    raise RuntimeError("Student LoRA did not change or reload exactly")
            report = {**bindings, "updates": step, "requested_updates": updates, "sampling_cursor": cursor,
                      "status": "complete" if step == updates else "insufficient_corrections",
                      "checkpoint": checkpoint.name if checkpoint else None, "lora_digest": final}
    teachers.verify(model)
    verify_freeze_integrity(model, expected_lora_count=len(active))
    if _frozen_digest(pipe) != base_digest or any(p.grad is not None for p in frozen):
        raise RuntimeError("Frozen Qwen parameters changed during V2")
    _write_json(output / ("teacher_evidence.json" if evaluate else "run.json"), report)
    return report
