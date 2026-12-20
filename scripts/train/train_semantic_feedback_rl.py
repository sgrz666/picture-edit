#!/usr/bin/env python3
"""Unified CLI entry point for Semantic Feedback-guided Flow RL."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pose_control.qwen21_semantic_rl.config import assert_no_secrets, load_config
from src.pose_control.rl_schedule import DENOISING_STEPS

SDPOSE_PYTHON = Path("/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python")


def _cmd_check_env(args: argparse.Namespace) -> int:
    import diffusers
    import peft
    import torch

    from src.pose_control.qwen21_semantic_rl.lora import (
        inject_lora,
        inspect_linear_modules,
    )
    from src.pose_control.qwen21_semantic_rl.runtime import verify_base_manifest

    cfg = load_config(args.config)
    gpus = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            gpus.append(
                {
                    "index": i,
                    "name": torch.cuda.get_device_name(i),
                    "free_gib": round(free / 2**30, 2),
                    "total_gib": round(total / 2**30, 2),
                }
            )
    report: dict[str, Any] = {
        "torch": torch.__version__,
        "diffusers": diffusers.__version__,
        "peft": peft.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpus": gpus,
        "config_signature": cfg.signature(),
        "base_manifest": verify_base_manifest(Path(cfg.model_path), Path(cfg.base_sha256_file), cfg.base_manifest_sha256),
    }

    if report["base_manifest"]["verified"] and not args.skip_model:
        os.environ["HF_HUB_OFFLINE"] = "1"
        from diffusers import QwenImage21Pipeline

        dtype = torch.bfloat16 if cfg.rl.precision == "bf16" else torch.float32
        pipe = QwenImage21Pipeline.from_pretrained(cfg.model_path, torch_dtype=dtype, local_files_only=True)
        report["transformer_class"] = type(pipe.transformer).__name__
        report["scheduler_class"] = type(pipe.scheduler).__name__
        report["vae_scale_factor"] = getattr(pipe, "vae_scale_factor", None)
        report["linear_inventory"] = inspect_linear_modules(pipe.transformer)
        report["lora_injection"] = inject_lora(
            pipe,
            rank=cfg.lora.rank,
            alpha=cfg.lora.alpha,
            dropout=cfg.lora.dropout,
            target_suffixes=cfg.lora.target_modules,
            include_text_stream=cfg.lora.include_text_stream,
            adapter_name=cfg.lora.adapter_name,
            init_from=cfg.lora.init_from,
            init_sha256=cfg.lora.init_sha256,
        )
        # Verify row-major _pack_latents on real pipeline
        th, tw, c = 32, 32, 64
        probe = torch.zeros((1, 1, c, th, tw), dtype=torch.float32)
        for r in range(th):
            for col in range(tw):
                probe[0, 0, 0, r, col] = float(r * tw + col)
        packed = pipe._pack_latents(probe, 1, c, th, tw)
        report["pack_latents_row_major_ok"] = bool(
            packed.shape == (1, th * tw, c)
            and torch.equal(packed[0, :, 0], torch.arange(th * tw, dtype=torch.float32))
        )

    assert_no_secrets(report, context="check-env")
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["base_manifest"]["verified"] else 1


def _cmd_rollout(args: argparse.Namespace) -> int:
    import torch
    from src.pose_control.qwen21_semantic_rl.catalog import prepare_rollout_inputs
    from src.pose_control.qwen21_semantic_rl.conditioning import encode_condition
    from src.pose_control.qwen21_semantic_rl.flow_sde import token_replay_parity_error
    from src.pose_control.qwen21_semantic_rl.runtime import load_pipeline
    from src.pose_control.qwen21_semantic_rl.sampler import (
        choose_sde_steps, decode_latent, official_ode_parity, replay_transition, sample_candidate, save_rollout,
    )

    cfg = load_config(args.config)
    steps = args.steps or (cfg.rl.eval_steps if args.ode else cfg.rl.steps)
    group_size = cfg.rl.group_size if args.group_size is None else args.group_size
    seed = cfg.seed if args.seed is None else args.seed
    if group_size < 1 or steps < 1 or not 0 <= seed <= 2**63 - group_size:
        raise ValueError("Use a positive group size and step count and a valid seed")
    sde_steps = () if args.ode else choose_sde_steps(cfg.rl.sde_steps, cfg.rl.sde_mode, args.group_index)
    if not args.ode and not sde_steps:
        raise ValueError("SDE rollout requires a stochastic step; use --ode for an all-Euler rollout")
    output = args.output or Path(cfg.output_root) / "runs" / datetime.now(timezone.utc).strftime("rollout-%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True, exist_ok=False)
    refs, target_canvas = prepare_rollout_inputs(args.source, args.pose, output, height=args.height, width=args.width)
    hw = target_canvas.canvas_hw
    if args.interaction is not None:
        refs["interaction"] = args.interaction
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)

    print(f"Loading Qwen-Image-2.1 {cfg.base_manifest_sha256} on {device}", flush=True)
    pipe, base_sha, policy, lora = load_pipeline(cfg, args.device)
    if args.expected_policy_version is not None and args.expected_policy_version != policy:
        raise ValueError("Queued rollout policy differs from the loaded weights")
    condition = encode_condition(pipe, args.prompt, refs, target_hw=hw, base_sha256=base_sha)
    print(f"Bound condition {condition.condition_sha256} with policy {policy}", flush=True)

    if args.official_parity:
        parity = official_ode_parity(pipe, condition, seed=seed, policy_version=policy)
        (output / "official_ode_parity.json").write_text(json.dumps(parity, indent=2) + "\n", encoding="utf-8")
        print(f"Official six-step ODE parity: {parity['latent_relative_l2_error']:.6g} relative L2", flush=True)
        if not parity["passed"]:
            raise RuntimeError("The official Pipeline parity gate failed")

    records, max_ratio_error = [], 0.0
    for i in range(group_size):
        rollout = sample_candidate(
            pipe, condition, seed=seed + i, steps=steps, policy_version=policy, sde_steps=sde_steps,
            noise_level=cfg.rl.noise_level, save_all_step_latents=cfg.rl.save_all_step_latents or args.save_all_steps,
        )
        with torch.no_grad():
            for row in rollout.replay:
                logp, _, _ = replay_transition(pipe.transformer, condition, row, policy, noise_level=rollout.noise_level)
                error = token_replay_parity_error(logp, row.old_log_prob_tokens.to(logp.device))
                if not math.isfinite(error) or error > cfg.rl.replay_tolerance:
                    raise RuntimeError(f"First replay parity failed for seed {rollout.seed}, step {row.step_index}: {error}")
                max_ratio_error = max(max_ratio_error, error)
        index = f"{i:04d}"
        image = decode_latent(pipe, rollout.final_latent, hw)
        saved = save_rollout(output / index, image, rollout, condition, target_canvas=target_canvas)
        records.append({
            "record": f"{index}/rollout.json", "seed": rollout.seed, "image_sha256": saved["image"]["sha256"],
        })
        print(f"Saved rollout {index}, seed {rollout.seed}, {len(rollout.replay)} stochastic step(s)", flush=True)

    report = {
        "schema": "semantic_rl_group_v1",
        "output_hw": list(target_canvas.resized_hw),
        "target_canvas": target_canvas.metadata(),
        "run_signature": cfg.signature(),
        "base_manifest_sha256": base_sha,
        "model_path": cfg.model_path,
        "policy_version": policy,
        "lora": lora,
        "condition": condition.record(),
        "group_index": args.group_index,
        "group_size": group_size,
        "sde_steps": list(sde_steps),
        "max_first_replay_abs_ratio_minus_one": max_ratio_error if sde_steps else None,
        "peak_allocated_cuda_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "peak_reserved_cuda_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
        "rollouts": records,
    }
    assert_no_secrets(report, context="rollout group")
    (output / "run.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {group_size} rollouts to {output} (first replay max deviation {report['max_first_replay_abs_ratio_minus_one']})")
    return 0


def _cmd_score_rollout(args):
    from src.pose_control.qwen21_semantic_rl.score_rollout import score
    cfg = load_config(args.config)
    return score(cfg,manifest=args.manifest,group_id=args.group_id,rollout=args.rollout,output=args.output,
                 device=args.device,sdpose_python=args.sdpose_python)


def _cmd_calibrate_group(args):
    from src.pose_control.qwen21_semantic_rl.calibration import (
        calibrate_group,
        calibrate_group_with_gemini,
        export_group_calibration_template,
    )
    from src.pose_control.qwen21_semantic_rl.config import sha256_bytes

    if args.export_template is not None:
        summary = export_group_calibration_template(args.group_dir, args.export_template)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    if args.output is None or (args.ratings is None and not args.adjudicator_group_dir):
        raise ValueError("Provide --export-template, or --output with either --ratings or --adjudicator-group-dir")
    cfg = load_config(args.config)
    limits = None
    if args.min_per_class is not None:
        limits = dict(
            min_per_class=args.min_per_class,
            precision=args.min_precision,
            recall=args.min_recall,
            mean_iou=args.min_iou,
        )
    if args.adjudicator_group_dir:
        report = calibrate_group_with_gemini(
            args.group_dir,
            args.adjudicator_group_dir,
            limits=limits,
            cfg=cfg,
            manifest_sha256s=args.manifest_sha256 or (),
        )
    else:
        report = calibrate_group(
            args.group_dir,
            args.ratings,
            limits=limits,
            cfg=cfg,
            manifest_sha256s=args.manifest_sha256 or (),
        )
    payload = (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(payload)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "calibration_sha256": sha256_bytes(payload),
                "approved": report["approved"],
                "anatomy": report["anatomy"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_make_synthetic_data(args: argparse.Namespace) -> int:
    from src.pose_control.qwen21_semantic_rl.synthetic_data import make_dataset

    cfg = load_config(args.config)
    result = make_dataset(
        cfg, output=args.output, device=args.device, sdpose_python=args.sdpose_python,
        sources_per_scene=args.sources_per_scene, candidates_per_group=args.candidates_per_group,
        seed=args.seed, profile=args.profile,
    )
    print(f"Locked {len(result['groups'])} synthetic groups in {args.output / 'manifest.json'}")
    return 0


def _cmd_judge_test(args: argparse.Namespace) -> int:
    from src.pose_control.qwen21_semantic_rl.judge_study import run_study

    cfg = load_config(args.config)
    if args.concurrency is not None:
        cfg.judge.concurrency = args.concurrency
    if args.hand_attributes:
        cfg.judge.hand_attributes = True
        cfg.validate()
    result = run_study(
        cfg, manifest_path=args.manifest, output=args.output, repeats=args.repeats,
        mock=args.mock,
    )
    return 0 if result["gate"]["passed"] is True and not result["failure"] else 1


def _cmd_advantage(args: argparse.Namespace) -> int:
    from src.pose_control.qwen21_semantic_rl.spatial_rl import render_saved_advantage

    cfg = load_config(args.config)
    report = render_saved_advantage(args.group, args.output, cfg)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


def _cmd_visibility(args: argparse.Namespace) -> int:
    from src.pose_control.qwen21_semantic_rl.regions import review_visibility
    from src.pose_control.qwen21_semantic_rl.config import assert_no_secrets

    report = review_visibility(args.group, args.labels)
    assert_no_secrets(report, context="visibility review")
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(report["counts"]))
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    from src.pose_control.qwen21_semantic_rl.calibration import calibrate
    from src.pose_control.qwen21_semantic_rl.config import sha256_bytes

    limits = json.loads(args.limits.read_bytes()) if args.limits else None
    report = calibrate(args.study, args.ratings, limits)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
    print(json.dumps({"approved": report["approved"], "sha256": sha256_bytes(args.output.read_bytes())}))
    return 0


def _cmd_collect_corrector(args: argparse.Namespace) -> int:
    from src.pose_control.qwen21_semantic_rl.correction_data import collect_corrector_data

    print(json.dumps(collect_corrector_data(args.dataset, args.output)))
    return 0


def _spatial_options(cfg, args):
    if args.prompt_bank:
        cfg.prompt_exploration.enabled = True
        cfg.prompt_exploration.prompt_bank_path = str(args.prompt_bank.resolve(strict=True))
    if args.prompt_mode:
        if not cfg.prompt_exploration.enabled:
            raise ValueError("--prompt-mode requires a bound Prompt Bank")
        cfg.prompt_exploration.mode = args.prompt_mode
    if args.profile:
        if not cfg.lora.init_from or not cfg.lora.init_sha256:
            raise ValueError("A comparison profile requires the same pinned parent LoRA")
        cfg.region.credit_protocol = "localized_body" if args.profile == "spatialflow-body" else "separated"
        cfg.rl.localize_rewards = args.profile != "global-gdpo"
        cfg.rl.region_objective = ("spatialflow_paper" if args.profile.startswith("spatialflow")
                                   or args.profile == "global-gdpo" else "region_proxy")
        cfg.rl.lambda_region = 0.0 if args.profile == "global" else 1.0
        cfg.rl.lambda_global = 1.0 if args.profile == "global" else 0.5
        cfg.rl.spatialflow_warmup_steps = 0
        cfg.rl.replay_epochs = 1
    if args.reward_profile:
        cfg.rl.global_weights = dict(pose=.20, identity=.40, preserve_clothing=.20, background=.15, person_count=.05)
        if args.reward_profile == "balanced":
            cfg.rl.category_weights = dict(hand=.40, face=.20, interaction=.25, anatomy=.15)
            cfg.rl.spatialflow_beta = 0.
        else:
            cfg.rl.category_weights = None
    if args.pose_oks_target is not None:
        cfg.rl.pose_oks_target = args.pose_oks_target
    if args.area_beta is not None:
        cfg.rl.spatialflow_beta = args.area_beta
    if args.hand_attributes:
        cfg.judge.hand_attributes = True
    if args.reviewed_updates:
        if (args.profile == "global" or args.severe_mix == "clip" or
                args.post_update_samples not in (None, cfg.rl.group_size)):
            raise ValueError("Reviewed updates require full-cohort audits and negative-only SpatialFlow credit")
        cfg.rl.masked_min_valid = cfg.region.min_valid
        cfg.rl.severe_mix = "preserve_negative"
        cfg.rl.post_update_samples = cfg.rl.group_size
        cfg.rl.require_visibility_review = True
    if args.severe_mix:
        cfg.rl.severe_mix=args.severe_mix
    if args.masked_min_valid is not None:
        if args.profile == "global":
            raise ValueError("Use global-gdpo for the masked GDPO comparison")
        cfg.rl.masked_min_valid=args.masked_min_valid
    if args.shuffle_pool:
        cfg.rl.shuffle_pool=True
    if args.max_skipped_batches is not None:
        cfg.rl.max_skipped_batches=args.max_skipped_batches
    if args.require_visibility_review:
        cfg.rl.require_visibility_review=True
    if args.trust_limits:
        cfg.rl.trust_limits=json.loads(args.trust_limits.read_bytes())
        if not isinstance(cfg.rl.trust_limits,dict):
            raise ValueError("Expected explicit trust limits")
        cfg.rl.post_update_samples=cfg.rl.group_size
    if args.sde_window:
        cfg.rl.sde_window = args.sde_window
    if args.post_update_samples is not None:
        cfg.rl.post_update_samples = args.post_update_samples
    if args.warmup_steps is not None:
        cfg.rl.spatialflow_warmup_steps = args.warmup_steps
    if args.groups_per_update is not None:
        cfg.rl.groups_per_update = args.groups_per_update
    if args.gradient_diagnostics:
        cfg.rl.gradient_diagnostics = True
    if getattr(args, "evaluation_mode", None):
        cfg.judge.evaluation_mode = args.evaluation_mode
    if getattr(args, "score_mode", None):
        cfg.judge.group_reward.score_mode = args.score_mode
    if getattr(args, "rank_advantage_weight", None) is not None:
        cfg.judge.group_reward.rank_advantage_weight = args.rank_advantage_weight
    if getattr(args, "order_mode", None):
        cfg.judge.group_reward.order_mode = args.order_mode
    if getattr(args, "judge_model", None):
        cfg.judge.model = args.judge_model
        cfg.judge.model_revision = f"{args.judge_model}@agy-1.5.30"
    if getattr(args, "judge_effort", None):
        cfg.judge.reasoning_effort = args.judge_effort
    cfg.validate()


def _cmd_spatial_rl(args: argparse.Namespace) -> int:
    from src.pose_control.qwen21_semantic_rl.spatial_rl import run_spatial_rl

    cfg = load_config(args.config)
    if args.steps is not None:
        cfg.rl.steps = args.steps
    if args.group_size is not None:
        cfg.rl.group_size = cfg.rollout_group_size = args.group_size
    if args.concurrency is not None:
        cfg.judge.concurrency = args.concurrency
    _set_lora_initialization(cfg, args.init_lora, args.init_sha)
    _spatial_options(cfg, args)
    result = run_spatial_rl(
        cfg, manifests=args.manifest, group_ids=args.group_id, output=args.output, device=args.device,
        sdpose_python=args.sdpose_python, updates=args.updates, resume=args.resume,
    )
    print(f"Saved {len(result['optimizer_updates'])} verified updates to {args.output}", flush=True)
    return 0


def _cmd_correction(args: argparse.Namespace) -> int:
    from src.pose_control.qwen21_semantic_rl.correction_runner import run_corrections

    cfg = load_config(args.config)
    if args.concurrency is not None:
        cfg.judge.concurrency = args.concurrency
    result = run_corrections(
        cfg, inputs=[tuple(paths) for paths in args.input], output=args.output, device=args.device,
        sdpose_python=args.sdpose_python, teacher_weights=args.teacher_lora, teacher_sha=args.teacher_sha,
        count=args.cases, steps=args.steps, exclude_groups=set(args.exclude_group),
        single_mode=args.mode, case_id=args.case_id,
    )
    print(f"Saved {len(result['case_ids'])} Teacher cases and {result['approved_dataset']['rows']} "
          f"quality-gated samples to {args.output}")
    return 0


def _correction_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", required=True, nargs=3, action="append", type=Path,
                        metavar=("CATALOG", "JUDGMENTS", "RUBRICS"))
    parser.add_argument("--teacher-lora", required=True, type=Path)
    parser.add_argument("--teacher-sha", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sdpose-python", type=Path, default=SDPOSE_PYTHON)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--exclude-group", action="append", default=[])


def _cmd_segmented_review(args: argparse.Namespace) -> int:
    from src.pose_control.qwen21_semantic_rl.segmented_review import run_segmented_review

    result = run_segmented_review(
        load_config(args.original / "config.json"), inputs=[tuple(paths) for paths in args.input],
        original=args.original, output=args.output, segment_model=args.segment_model, segment_sha=args.segment_sha,
        sdpose_python=args.sdpose_python, device=args.device, exclude_groups=set(args.exclude_group),
    )
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    return 0


def _set_lora_initialization(cfg, path: Path | None, sha: str | None) -> None:
    if (path is None) != (sha is None):
        raise ValueError("Specify both --init-lora and --init-sha")
    if path is not None:
        cfg.lora.init_from = str(path.resolve(strict=True))
        cfg.lora.init_sha256 = sha


def _cmd_correction_sft(args: argparse.Namespace) -> int:
    from src.pose_control.qwen21_semantic_rl.sft import run_correction_sft

    cfg = load_config(args.config)
    _set_lora_initialization(cfg, args.init_lora, args.init_sha)
    if args.mode is not None:
        cfg.sft.mode = args.mode
    if args.weighting is not None:
        cfg.sft.weighting = args.weighting
    cfg.validate()
    run_correction_sft(
        cfg, dataset=args.dataset, output=args.output, device=args.device,
        steps=args.steps, inference_steps=args.inference_steps,
    )
    print(f"Saved Correction SFT checkpoint and reload inference to {args.output}", flush=True)
    return 0


def _cmd_distill(args: argparse.Namespace) -> int:
    from src.pose_control.qwen21_semantic_rl.distill import run_distill

    cfg = load_config(args.config)
    _set_lora_initialization(cfg, args.init_lora, args.init_sha)
    if args.mode is not None:
        cfg.distill.mode = args.mode
    if args.rollout_steps is not None:
        cfg.rl.steps = args.rollout_steps
    cfg.validate()
    run_distill(
        cfg, dataset=args.dataset, evidence=args.teacher_evidence, teacher_weights=args.teacher_lora,
        teacher_sha=args.teacher_sha, output=args.output, device=args.device, steps=args.steps,
        mechanism_smoke=args.mechanism_smoke,
    )
    print(f"Saved verified velocity distillation run to {args.output}", flush=True)
    return 0


def _cmd_hand_corrector(args):
    from src.pose_control.qwen21_semantic_rl.corrector import run_hand_corrector

    cfg = load_config(args.config)
    _set_lora_initialization(cfg, args.init_lora, args.init_sha)
    receipt = run_hand_corrector(cfg, dataset=args.dataset, output=args.output, device=args.device,
                                 steps=args.steps, inference_steps=args.inference_steps)
    print(json.dumps(receipt["checkpoint"]))
    return 0


def _cmd_distill_v2(args):
    from src.pose_control.qwen21_semantic_rl.distill_v2 import DistillV2
    from src.pose_control.qwen21_semantic_rl.distill_v2_runner import run_v2
    from src.pose_control.qwen21_semantic_rl.timestep_policy import TimestepPolicy

    cfg = load_config(args.config)
    _set_lora_initialization(cfg, args.init_lora, args.init_sha)
    cfg.judge.evaluation_mode = "group_workspace"
    cfg.enable_dynamic_rubric = False
    cfg.distill.mode = "on_policy"
    timing = TimestepPolicy(args.sigma_window, dict(args.error_window))
    options = DistillV2(method=args.method, timing=timing, sampler=args.sampler, gamma=args.gamma,
                        candidates=args.candidates, batch_size=args.batch_size, ratios=tuple(args.ratios),
                        keep_weight=args.keep_weight, repair_weight=args.repair_weight,
                        regional=not args.full_field, resamples=args.resamples, max_skips=args.max_skips)
    report = run_v2(cfg, options, manifests=args.manifest, group_ids=args.group_id, output=args.output,
                    teacher_dir=args.teacher_dir, teacher_sha=args.teacher_sha, device=args.device,
                    sdpose_python=args.sdpose_python, evaluate=args.evaluate, updates=args.updates,
                    evidence=args.teacher_evidence, review=args.review, resume=args.resume)
    print(json.dumps(report["summary"] if args.evaluate else {
        key: report[key] for key in ("status", "updates", "sampling_cursor", "checkpoint")}))
    if not args.evaluate and report["status"] != "complete":
        return 2
    return 0


def _cmd_joint(args: argparse.Namespace) -> int:
    from src.pose_control.qwen21_semantic_rl.joint import run_joint

    cfg = load_config(args.config)
    _set_lora_initialization(cfg, args.init_lora, args.init_sha)
    if args.schedule is not None:
        cfg.joint.schedule = args.schedule
    if args.rollout_steps is not None:
        cfg.rl.steps = args.rollout_steps
    if args.group_size is not None:
        cfg.rl.group_size = cfg.rollout_group_size = args.group_size
    if args.concurrency is not None:
        cfg.judge.concurrency = args.concurrency
    if args.mock_judge:
        cfg.judge_backend = "mock"
    cfg.validate()
    run_joint(
        cfg, manifests=args.manifest, group_ids=args.group_id, dataset=args.dataset,
        evidence=args.teacher_evidence, teacher_weights=args.teacher_lora, teacher_sha=args.teacher_sha,
        output=args.output, device=args.device, sdpose_python=args.sdpose_python, updates=args.updates,
        mechanism_smoke=args.mechanism_smoke,
    )
    print(f"Saved joint training and per-loss gradient diagnostics to {args.output}", flush=True)
    return 0


def _cmd_build_real_catalog(args: argparse.Namespace) -> int:
    from src.pose_control.qwen21_full.native_rl.pose_worker import SDPoseWorker
    from src.pose_control.qwen21_semantic_rl.catalog import build_catalog, load_frame
    from src.pose_control.qwen21_semantic_rl.runtime import verify_base_manifest
    from src.pose_control.qwen21_semantic_rl.source_foreground import PersonForegroundSegmenter

    cfg = load_config(args.config)
    verified = verify_base_manifest(Path(cfg.model_path), Path(cfg.base_sha256_file), cfg.base_manifest_sha256)
    if not verified["verified"]:
        raise SystemExit(f"Qwen base verification failed: {verified}")
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    segmenter = None
    if not args.no_segment:
        segmenter = PersonForegroundSegmenter(args.segment_model, args.segment_sha, device=args.device)
    with SDPoseWorker(args.sdpose_python, device=args.device) as worker:
        manifest = build_catalog(
            args.output, cfg=cfg, base_sha=cfg.base_manifest_sha256, group_id=selection["sample_id"],
            prompt=selection["prompt"], upload_class=selection["upload_class"],
            source=load_frame(selection["source"]["path"], selection["source"]["sha256"], selection["source"]["frame_id"]),
            target=load_frame(selection["target"]["path"], selection["target"]["sha256"], selection["target"]["frame_id"]),
            worker=worker, segmenter=segmenter, max_tokens=args.max_tokens, provenance=selection.get("provenance"),
            immutable_constraints=selection.get("immutable_constraints"), action_evidence=selection.get("action_evidence"),
            person_mapping=selection.get("person_mapping"),
        )
    print(json.dumps({
        "manifest_sha256": manifest["manifest_sha256"], "canvas": manifest["canvas"],
        "background": (manifest.get("background") or {}).get("status"),
        "target_people": len(manifest["groups"][0]["target_people"]),
    }, ensure_ascii=False), flush=True)
    return 0


def _cmd_single_sample(args: argparse.Namespace) -> int:
    from src.pose_control.qwen21_semantic_rl.single_sample import run_loop

    cfg = load_config(args.config)
    _set_lora_initialization(cfg, args.init_lora, args.init_sha)
    cfg.validate()
    result = run_loop(
        cfg, catalog=args.catalog, output=args.output, rounds=args.rounds, device=args.device,
        sdpose_python=args.sdpose_python, init_weights=Path(cfg.lora.init_from) if cfg.lora.init_from else None,
        init_sha=cfg.lora.init_sha256, correction_steps=args.correction_steps, sft_steps=args.sft_steps,
        distill_steps=args.distill_steps, holdout_catalog=args.holdout_catalog,
    )
    print(f"Saved {len(result['rounds'])} closed-loop rounds to {args.output}; stopped={result['stopped']}", flush=True)
    return 1 if result["stopped"] else 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from src.pose_control.qwen21_semantic_rl.evaluation import run_eval

    cfg = load_config(args.config)
    _set_lora_initialization(cfg, args.init_lora, args.init_sha)
    run_eval(
        cfg, manifests=args.manifest, group_ids=args.group_id, output=args.output, device=args.device,
        sdpose_python=args.sdpose_python, seed=cfg.seed if args.seed is None else args.seed,
        steps=args.steps, baseline_weights=args.baseline_lora, baseline_sha=args.baseline_sha,
    )
    print(f"Saved held-out evaluation to {args.output}", flush=True)
    return 0


def _add_catalog_arguments(parser: argparse.ArgumentParser, *, required: bool = True) -> None:
    parser.add_argument("--manifest", required=required, action="append", type=Path, default=[])
    parser.add_argument("--group-id", required=required, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sdpose-python", type=Path, default=SDPOSE_PYTHON)
    parser.add_argument("--init-lora", type=Path)
    parser.add_argument("--init-sha")


_QUEUED_COMMANDS = {
    "judge": "judge-test",
    "teacher": "correction-ablation",
    "dataset": "make-synthetic-data",
    "rollout": "rollout",
}


def _queued_args(payload: dict, kind: str) -> list[str]:
    if not isinstance(payload, dict) or payload.keys() - {"config", "args"}:
        raise ValueError("Queue payload expects an args list and optional config path")
    argv = payload.get("args")
    if not isinstance(argv, list) or any(not isinstance(value, str) for value in argv):
        raise ValueError("Queued command arguments must be strings")
    config = payload.get("config")
    if config is not None and (not isinstance(config, str) or not Path(config).is_absolute()):
        raise ValueError("Queued config must name an absolute file path")
    return (["--config", config] if config else []) + [_QUEUED_COMMANDS[kind], *argv]


def _cmd_queue_submit(args: argparse.Namespace) -> int:
    from src.pose_control.qwen21_semantic_rl.queue import FileJobQueue

    payload = json.loads(args.payload.read_text(encoding="utf-8"))
    _queued_args(payload, args.kind)
    identifier = FileJobQueue(args.queue).enqueue(args.kind, payload, policy_version=args.policy_version)
    print(identifier)
    return 0


def _cmd_queue_run(args: argparse.Namespace) -> int:
    from src.pose_control.qwen21_semantic_rl.queue import FileJobQueue

    queue = FileJobQueue(args.queue)
    job = queue.claim(args.kind, args.worker, current_policy_version=args.policy_version, lease_seconds=args.lease_seconds)
    if job is None:
        print("No eligible queued job")
        return 0
    identifier, lease = job["job_id"], job["lease_token"]
    try:
        argv = _queued_args(job["payload"], job["kind"])
        if job["kind"] == "rollout" and job["policy_version"] is not None:
            argv += ["--expected-policy-version", job["policy_version"]]
        status = main(argv)
    except SystemExit as exc:
        status = int(exc.code) if type(exc.code) is int else 1
    except Exception as exc:
        queue.fail(identifier, lease, f"handler_{type(exc).__name__}")
        raise
    if status:
        queue.fail(identifier, lease, f"handler_exit_{status}")
    else:
        queue.complete(identifier, lease, {"exit_code": 0})
    return status


def _cmd_queue_retry(args: argparse.Namespace) -> int:
    from src.pose_control.qwen21_semantic_rl.queue import FileJobQueue

    FileJobQueue(args.queue).retry(args.job_id)
    print(args.job_id)
    return 0


def _cmd_queue_status(args: argparse.Namespace) -> int:
    from src.pose_control.qwen21_semantic_rl.queue import FileJobQueue

    record = FileJobQueue(args.queue).get(args.job_id)
    if record is None:
        raise ValueError("Unknown queued job")
    print(json.dumps(record, ensure_ascii=False, allow_nan=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Semantic Feedback-guided Flow RL CLI")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "semantic_feedback_rl.yaml",
        help="Path to semantic_feedback_rl.yaml",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    from src.pose_control.qwen21_semantic_rl.prompt_exploration.cli import register
    register(sub)

    p_env = sub.add_parser("check-env", help="Verify environment, Qwen2.1 linear modules, LoRA, and token packing")
    p_env.add_argument("--skip-model", action="store_true")
    p_env.add_argument("--output", type=Path, default=None)
    p_env.set_defaults(func=_cmd_check_env)

    p_rollout = sub.add_parser("rollout", help="Generate an ordered Qwen rollout group and verify token replay")
    p_rollout.add_argument("--source", type=Path, required=True)
    p_rollout.add_argument("--pose", type=Path, required=True)
    p_rollout.add_argument("--prompt", required=True)
    p_rollout.add_argument("--interaction", type=Path)
    p_rollout.add_argument("--output", type=Path)
    p_rollout.add_argument("--device", default="cuda:0")
    p_rollout.add_argument("--height", type=int, help="Explicit output content height, defaults to source height")
    p_rollout.add_argument("--width", type=int, help="Explicit output content width, defaults to source width")
    p_rollout.add_argument("--steps", type=int)
    p_rollout.add_argument("--seed", type=int)
    p_rollout.add_argument("--group-size", type=int)
    p_rollout.add_argument("--group-index", type=int, default=0)
    p_rollout.add_argument("--ode", action="store_true")
    p_rollout.add_argument("--official-parity", action="store_true")
    p_rollout.add_argument("--save-all-steps", action="store_true")
    p_rollout.add_argument("--expected-policy-version", help=argparse.SUPPRESS)
    p_rollout.set_defaults(func=_cmd_rollout)

    frozen = sub.add_parser("score-rollout", help="Score a verified saved group without optimization")
    for name in ("manifest", "rollout", "output"):
        frozen.add_argument("--"+name, type=Path, required=True)
    frozen.add_argument("--group-id", required=True)
    frozen.add_argument("--device", default="cuda:0")
    frozen.add_argument("--sdpose-python", type=Path, default=SDPOSE_PYTHON)
    frozen.set_defaults(func=_cmd_score_rollout)

    p_cal_grp = sub.add_parser(
        "calibrate-group",
        help="Export blind human-rating CSV or generate signed semantic_group_human_calibration_v1 report",
    )
    p_cal_grp.add_argument("--group-dir", type=Path, action="append", required=True)
    p_cal_grp.add_argument("--adjudicator-group-dir", type=Path, action="append", default=[])
    p_cal_grp.add_argument("--export-template", type=Path, default=None)
    p_cal_grp.add_argument("--ratings", type=Path, default=None)
    p_cal_grp.add_argument("--output", type=Path, default=None)
    p_cal_grp.add_argument("--manifest-sha256", action="append", default=[])
    p_cal_grp.add_argument("--min-per-class", type=int, default=None)
    p_cal_grp.add_argument("--min-precision", type=float, default=0.8)
    p_cal_grp.add_argument("--min-recall", type=float, default=0.8)
    p_cal_grp.add_argument("--min-iou", type=float, default=0.5)
    p_cal_grp.set_defaults(func=_cmd_calibrate_group)

    p_synth = sub.add_parser("make-synthetic-data", help="Build the Stage 1 synthetic Qwen and SDPose catalog")
    p_synth.add_argument("--output", required=True, type=Path)
    p_synth.add_argument("--device", default="cuda:0")
    p_synth.add_argument("--sdpose-python", type=Path, default=SDPOSE_PYTHON)
    p_synth.add_argument("--sources-per-scene", type=int, default=12)
    p_synth.add_argument("--candidates-per-group", type=int, default=6)
    p_synth.add_argument("--profile", choices=("mixed", "dual-contact"), default="mixed")
    p_synth.add_argument("--seed", type=int)
    p_synth.set_defaults(func=_cmd_make_synthetic_data)

    p_judge = sub.add_parser("judge-test", help="Measure repeatability and localization on the locked synthetic catalog")
    p_judge.add_argument("--manifest", required=True, type=Path)
    p_judge.add_argument("--output", required=True, type=Path)
    p_judge.add_argument("--repeats", type=int, default=3)
    p_judge.add_argument("--concurrency", type=int)
    p_judge.add_argument("--mock", action="store_true")
    p_judge.add_argument("--hand-attributes", action="store_true")
    p_judge.set_defaults(func=_cmd_judge_test)

    p_review = sub.add_parser("review-visibility", help="Verify independent detector-miss annotations offline")
    p_review.add_argument("--group", required=True, type=Path)
    p_review.add_argument("--labels", required=True, type=Path)
    p_review.add_argument("--output", required=True, type=Path)
    p_review.set_defaults(func=_cmd_visibility)

    p_cal = sub.add_parser("calibrate-judge", help="Compare blinded human CSV to a frozen judge study offline")
    p_cal.add_argument("--study", type=Path, required=True)
    p_cal.add_argument("--ratings", type=Path, required=True)
    p_cal.add_argument("--limits", type=Path, help="Predeclared JSON criteria for localized body evidence")
    p_cal.add_argument("--output", type=Path, required=True)
    p_cal.set_defaults(func=_cmd_calibrate)

    p_collect = sub.add_parser("collect-corrector", help="Merge verified Teacher pairs without training")
    p_collect.add_argument("--dataset", type=Path, action="append", required=True)
    p_collect.add_argument("--output", type=Path, required=True)
    p_collect.set_defaults(func=_cmd_collect_corrector)

    p_advantage = sub.add_parser("advantage", help="Recompute a saved spatial advantage heatmap")
    p_advantage.add_argument("--group", required=True, type=Path)
    p_advantage.add_argument("--output", required=True, type=Path)
    p_advantage.set_defaults(func=_cmd_advantage)

    p_spatial = sub.add_parser("spatial-rl", help="Update Qwen LoRA from a fresh cohort of semantic rollouts")
    p_spatial.add_argument("--manifest", required=True, action="append", type=Path)
    p_spatial.add_argument("--group-id", required=True, action="append")
    p_spatial.add_argument("--output", required=True, type=Path)
    p_spatial.add_argument("--device", default="cuda:0")
    p_spatial.add_argument("--sdpose-python", type=Path, default=SDPOSE_PYTHON)
    p_spatial.add_argument("--steps", type=int)
    p_spatial.add_argument("--group-size", type=int)
    p_spatial.add_argument("--updates", type=int, default=2)
    p_spatial.add_argument("--concurrency", type=int)
    p_spatial.add_argument("--resume", type=Path)
    p_spatial.add_argument("--init-lora", type=Path)
    p_spatial.add_argument("--init-sha")
    p_spatial.add_argument("--profile", choices=("global", "global-gdpo", "region-proxy", "spatialflow", "spatialflow-body"))
    p_spatial.add_argument("--reward-profile", choices=("preservation", "balanced"))
    p_spatial.add_argument("--pose-oks-target", type=float)
    p_spatial.add_argument("--area-beta", type=float)
    p_spatial.add_argument("--hand-attributes", action="store_true")
    p_spatial.add_argument("--reviewed-updates", action="store_true")
    p_spatial.add_argument("--sde-window", choices=("early", "middle", "late", "spread"))
    p_spatial.add_argument("--post-update-samples", type=int, help="Old-policy candidates to recheck per group")
    p_spatial.add_argument("--severe-mix", choices=("clip","preserve_negative"))
    p_spatial.add_argument("--masked-min-valid", type=int)
    p_spatial.add_argument("--trust-limits", type=Path)
    p_spatial.add_argument("--shuffle-pool", action="store_true")
    p_spatial.add_argument("--max-skipped-batches", type=int)
    p_spatial.add_argument("--require-visibility-review", action="store_true")
    p_spatial.add_argument("--groups-per-update", type=int)
    p_spatial.add_argument("--warmup-steps", type=int)
    p_spatial.add_argument("--gradient-diagnostics", action="store_true")
    p_spatial.add_argument("--prompt-bank", type=Path)
    p_spatial.add_argument("--prompt-mode", choices=("original_only", "single_rewrite", "mixed_2_2_2_2", "mixed_2_6"))
    p_spatial.add_argument("--evaluation-mode", choices=("per_candidate", "group_workspace"))
    p_spatial.add_argument("--score-mode", choices=("integer", "expected", "rank", "expected_rank"))
    p_spatial.add_argument("--rank-advantage-weight", type=float)
    p_spatial.add_argument("--order-mode", choices=("original", "reversed", "random"))
    p_spatial.add_argument("--judge-model")
    p_spatial.add_argument("--judge-effort", choices=("low", "medium", "high", "xhigh", "max"))
    p_spatial.set_defaults(func=_cmd_spatial_rl)

    p_correct = sub.add_parser("correct", help="Run one Teacher correction and verify its quality gate")
    _correction_arguments(p_correct)
    p_correct.add_argument("--mode", choices=("prompt_only", "image_conditioned", "mask_guided"),
                           default="image_conditioned")
    p_correct.add_argument("--case-id")
    p_correct.set_defaults(func=_cmd_correction, cases=1)

    p_ablation = sub.add_parser("correction-ablation", help="Run budget-matched A0–A6 Teacher corrections")
    _correction_arguments(p_ablation)
    p_ablation.add_argument("--cases", type=int, default=16)
    p_ablation.set_defaults(func=_cmd_correction, mode=None, case_id=None)

    p_seg = sub.add_parser("segmented-review", help="Recheck the saved ablation with model-qualified Source A support")
    p_seg.add_argument("--input", required=True, nargs=3, action="append", type=Path,
                       metavar=("CATALOG", "JUDGMENTS", "RUBRICS"))
    p_seg.add_argument("--original", required=True, type=Path)
    p_seg.add_argument("--output", required=True, type=Path)
    p_seg.add_argument("--device", default="cuda:0")
    p_seg.add_argument("--sdpose-python", type=Path, default=SDPOSE_PYTHON)
    p_seg.add_argument("--exclude-group", action="append", default=[])
    p_seg.add_argument("--segment-model", type=Path, default=Path(
        "/data/shangguanrz/models/home-models/ultralytics/yolo11x-seg.pt",
    ))
    p_seg.add_argument("--segment-sha", default="4e53a5f5fd3ee2ae3361c62169c6bb3ed4ae251dd0e57606e230955aa52d919c")
    p_seg.set_defaults(func=_cmd_segmented_review)

    p_sft = sub.add_parser("correction-sft", help="Train Qwen LoRA on committed quality-gated correction pairs")
    p_sft.add_argument("--dataset", type=Path, required=True)
    p_sft.add_argument("--output", type=Path, required=True)
    p_sft.add_argument("--device", default="cuda:0")
    p_sft.add_argument("--init-lora", type=Path)
    p_sft.add_argument("--init-sha")
    p_sft.add_argument("--mode", choices=("feedback_conditioned", "feedback_free"))
    p_sft.add_argument("--weighting", choices=("uniform", "pixel_weight", "region_balanced_v1", "error_adaptive"))
    p_sft.add_argument("--steps", type=int, default=5)
    p_sft.add_argument("--inference-steps", type=int, default=6)
    p_sft.set_defaults(func=_cmd_correction_sft)

    p_distill = sub.add_parser("distill", help="Distill a frozen semantic Teacher on the Student's latent states")
    p_distill.add_argument("--dataset", type=Path, required=True)
    p_distill.add_argument("--teacher-evidence", type=Path, required=True)
    p_distill.add_argument("--teacher-lora", type=Path, required=True)
    p_distill.add_argument("--teacher-sha", required=True)
    p_distill.add_argument("--output", type=Path, required=True)
    p_distill.add_argument("--device", default="cuda:0")
    p_distill.add_argument("--init-lora", type=Path)
    p_distill.add_argument("--init-sha")
    p_distill.add_argument("--mode", choices=("offline", "on_policy"))
    p_distill.add_argument("--steps", type=int, default=3)
    p_distill.add_argument("--rollout-steps", type=int)
    p_distill.add_argument("--mechanism-smoke", action="store_true")
    p_distill.set_defaults(func=_cmd_distill)

    hand = sub.add_parser("hand-corrector", help="Train a separate feedback-conditioned Hand Corrector LoRA")
    hand.add_argument("--dataset", type=Path, required=True)
    hand.add_argument("--output", type=Path, required=True)
    hand.add_argument("--device", default="cuda:0")
    hand.add_argument("--init-lora", type=Path)
    hand.add_argument("--init-sha")
    hand.add_argument("--steps", type=int, required=True)
    hand.add_argument("--inference-steps", type=int, default=6)
    hand.set_defaults(func=_cmd_hand_corrector)

    for name, help_text in (("teacher-eval-v2", "Compare paired Hand Corrector and intervention images"),
                            ("distill-v2", "Train on fresh reviewed trajectories with a frozen Hand Corrector")):
        stage = sub.add_parser(name, help=help_text)
        _add_catalog_arguments(stage)
        stage.add_argument("--teacher-dir", type=Path, required=True, help="Output of hand-corrector")
        stage.add_argument("--teacher-sha", required=True)
        stage.add_argument("--method", choices=("feedback_aligned", "transition", "residual"), default="feedback_aligned")
        stage.add_argument("--sampler", choices=("ode", "sde"), default="ode")
        stage.add_argument("--sigma-window", choices=("all", "early", "middle", "late"), default="all")
        stage.add_argument("--error-window", nargs=2, action="append", default=[], metavar=("ERROR", "WINDOW"))
        stage.add_argument("--gamma", type=float, default=.5)
        stage.add_argument("--candidates", type=int, default=2)
        stage.add_argument("--full-field", action="store_true", help="Original velocity or transition ablation")
        stage.set_defaults(func=_cmd_distill_v2, evaluate=name == "teacher-eval-v2")
        if name == "distill-v2":
            stage.add_argument("--teacher-evidence", type=Path, required=True)
            stage.add_argument("--review", type=Path, required=True)
            stage.add_argument("--resume", type=Path)
            stage.add_argument("--updates", type=int, required=True)
            stage.add_argument("--batch-size", type=int, default=4)
            stage.add_argument("--ratios", type=float, nargs=3, default=(.5, .3, .2), metavar=("HARD", "ORDINARY", "CLEAN"))
            stage.add_argument("--keep-weight", type=float, default=1.)
            stage.add_argument("--repair-weight", type=float, default=1.)
            stage.add_argument("--resamples", type=int, default=2)
            stage.add_argument("--max-skips", type=int, default=3)
        else:
            stage.set_defaults(teacher_evidence=None, review=None, resume=None, updates=0, batch_size=4,
                               ratios=(.5, .3, .2), keep_weight=1., repair_weight=1., resamples=2, max_skips=3)

    p_joint = sub.add_parser("joint", help="Train spatial RL, correction SFT and gated velocity loss together")
    _add_catalog_arguments(p_joint, required=False)
    p_joint.add_argument("--dataset", type=Path)
    p_joint.add_argument("--teacher-evidence", type=Path)
    p_joint.add_argument("--teacher-lora", type=Path)
    p_joint.add_argument("--teacher-sha")
    p_joint.add_argument("--updates", type=int, default=3)
    p_joint.add_argument("--rollout-steps", type=int)
    p_joint.add_argument("--group-size", type=int)
    p_joint.add_argument("--concurrency", type=int)
    p_joint.add_argument("--schedule", choices=("alternating", "summed"))
    p_joint.add_argument("--mock-judge", action="store_true")
    p_joint.add_argument("--mechanism-smoke", action="store_true")
    p_joint.set_defaults(func=_cmd_joint)

    p_eval = sub.add_parser("eval", help="Evaluate feedback-free Qwen generation on fixed holdouts")
    _add_catalog_arguments(p_eval)
    p_eval.add_argument("--baseline-lora", type=Path)
    p_eval.add_argument("--baseline-sha")
    p_eval.add_argument("--steps", type=int, default=DENOISING_STEPS)
    p_eval.add_argument("--seed", type=int)
    p_eval.set_defaults(func=_cmd_eval)

    p_real = sub.add_parser("build-real-catalog", help="Lock a real Source/Target pair as a Stage 1 catalog")
    p_real.add_argument("--selection", required=True, type=Path,
                        help="JSON with sample_id, prompt, upload_class, source and target {path, sha256, frame_id}")
    p_real.add_argument("--output", required=True, type=Path)
    p_real.add_argument("--device", default="cuda:0")
    p_real.add_argument("--sdpose-python", type=Path, required=True)
    p_real.add_argument("--max-tokens", type=int, default=None,
                        help="Opt in to a scaled target token budget. Default: keep Source A's original dimensions.")
    p_real.add_argument("--segment-model", type=Path, default=Path(
        "/data/shangguanrz/models/home-models/ultralytics/yolo11x-seg.pt",
    ))
    p_real.add_argument("--segment-sha", default="4e53a5f5fd3ee2ae3361c62169c6bb3ed4ae251dd0e57606e230955aa52d919c")
    p_real.add_argument("--no-segment", action="store_true")
    p_real.set_defaults(func=_cmd_build_real_catalog)

    p_loop = sub.add_parser("single-sample", help="Repeat the single-condition Semantic RL closed loop")
    p_loop.add_argument("--catalog", required=True, type=Path, help="Directory of the locked condition catalog")
    p_loop.add_argument("--output", required=True, type=Path)
    p_loop.add_argument("--rounds", type=int, default=3)
    p_loop.add_argument("--holdout-catalog", type=Path, help="Extra independent condition for paired ODE evaluation")
    p_loop.add_argument("--device", default="cuda:0")
    p_loop.add_argument("--sdpose-python", type=Path, required=True)
    p_loop.add_argument("--init-lora", type=Path)
    p_loop.add_argument("--init-sha")
    p_loop.add_argument("--correction-steps", type=int, default=20)
    p_loop.add_argument("--sft-steps", type=int, default=5)
    p_loop.add_argument("--distill-steps", type=int, default=3)
    p_loop.set_defaults(func=_cmd_single_sample)

    p_submit = sub.add_parser("queue-submit", help="Enqueue one allowed task")
    p_submit.add_argument("--queue", type=Path, required=True)
    p_submit.add_argument("--kind", choices=tuple(_QUEUED_COMMANDS), required=True)
    p_submit.add_argument("--payload", type=Path, required=True)
    p_submit.add_argument("--policy-version")
    p_submit.set_defaults(func=_cmd_queue_submit)

    p_qrun = sub.add_parser("queue-run", help="Claim and execute one current queued job")
    p_qrun.add_argument("--queue", type=Path, required=True)
    p_qrun.add_argument("--kind", choices=tuple(_QUEUED_COMMANDS), required=True)
    p_qrun.add_argument("--worker", required=True)
    p_qrun.add_argument("--policy-version")
    p_qrun.add_argument("--lease-seconds", type=int, default=7200)
    p_qrun.set_defaults(func=_cmd_queue_run)

    p_retry = sub.add_parser("queue-retry", help="Return one failed job to pending")
    p_retry.add_argument("--queue", type=Path, required=True)
    p_retry.add_argument("--job-id", required=True)
    p_retry.set_defaults(func=_cmd_queue_retry)

    p_qstatus = sub.add_parser("queue-status", help="Read the stored state of one queued job")
    p_qstatus.add_argument("--queue", type=Path, required=True)
    p_qstatus.add_argument("--job-id", required=True)
    p_qstatus.set_defaults(func=_cmd_queue_status)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
