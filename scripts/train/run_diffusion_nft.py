"""Version-controlled CLI for DiffusionNFT & Spatial NFT preflight, dry-run, replay, calibration, and isolated single-group acceptance.

Default action is read-only `preflight` (zero weight reads/writes, zero rollouts, zero external calls).
Formal training requires explicit `--allow-formal-training` (blocked in this rectification round except `--test-double`).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.canvas_contract import native_pad
from src.pose_control.qwen21_semantic_rl.config import load_config, sha256_bytes, sha256_json
from src.pose_control.qwen21_semantic_rl.conditioning import encode_condition, predict_velocity
from src.pose_control.qwen21_semantic_rl.edit_nft import EditNFT, EditRecipe, _move
from src.pose_control.qwen21_semantic_rl.lora import lora_parameters_digest
from src.pose_control.qwen21_semantic_rl.nft_ablation import (
    FORMAL_SCHEMA,
    SINGLE_GROUP_SCHEMA,
    BatchResumeLedger,
    build_phase1_ablation_matrix,
    build_single_group_acceptance_manifest,
    execute_atomic_batch,
    validate_ablation_matrix,
    validate_single_group_acceptance_manifest,
    verify_runtime_binding,
)
from src.pose_control.qwen21_semantic_rl.nft_calibration import (
    build_velocity_calibration,
    load_and_verify_calibration,
)
from src.pose_control.qwen21_semantic_rl.nft_scoring import (
    GLOBAL_SCORE_WEIGHTS_DEFAULT,
    GeminiNFTGroupScorer,
    GroupBillingLedger,
    TaskScoringContext,
    replay_historical_bank,
)
from src.pose_control.qwen21_semantic_rl.nft_validation_gate import (
    GateStateTracker,
    build_validation_gate_lock,
    evaluate_combined_gate,
)
from src.pose_control.qwen21_semantic_rl.runtime import load_pipeline
from src.pose_control.qwen21_semantic_rl.sampler import sample_candidate
from src.pose_control.qwen21_semantic_rl.spatial_nft import weighted_mean


DEFAULT_CONFIG_YAML = Path("configs/semantic_feedback_rl_face_hand.yaml")


def _file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _build_default_preflight_matrix(cfg_path: Path) -> dict[str, Any]:
    cfg = load_config(cfg_path)
    cli_version = (
        cfg.judge.model_revision.split("@", 1)[1]
        if "@" in (cfg.judge.model_revision or "")
        else "agy-1.5.30"
    )
    return build_phase1_ablation_matrix(
        base_manifest_sha256=cfg.base_manifest_sha256,
        parent_lora_sha256=cfg.lora.init_sha256 or ("0" * 64),
        parent_lora_path=str(cfg.lora.init_from or ""),
        parent_commit_sha256=cfg.face_hand.parent_commit_sha256,
        parent_stage=cfg.face_hand.parent_stage,
        dataset_sha256=sha256_json({"config_template": str(cfg_path), "split": "train"}),
        reward_protocol=f"{cfg.judge.group_reward.protocol}:{cfg.judge.group_reward.score_mode}:rank0",
        judge_model=cfg.judge.model,
        cli_version=cli_version,
        judge_protocol=cfg.judge.group_reward.protocol,
        score_mode=cfg.judge.group_reward.score_mode,
        rank_advantage_weight=cfg.judge.group_reward.rank_advantage_weight,
        seed=cfg.seed,
        eval_seed=cfg.eval_seed,
        lora_rank=cfg.lora.rank,
        lr=cfg.rl.lr,
        reference_weight=cfg.face_hand.preserve_weight,
        beta=cfg.face_hand.nft_beta,
        clip=cfg.face_hand.nft_clip,
    )


def _load_manifest_and_lock(args) -> tuple[dict[str, Any], dict[str, Any] | None]:
    if args.manifest is not None:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    else:
        manifest = _build_default_preflight_matrix(args.config)
    lock = json.loads(Path(args.lock).read_text(encoding="utf-8")) if getattr(args, "lock", None) else None
    return manifest, lock


def cmd_preflight(args) -> dict[str, Any]:
    """Read-only preflight: validates manifest/locks, zero weight IO, zero rollouts, zero external calls."""
    manifest, lock = _load_manifest_and_lock(args)
    if manifest.get("schema") == SINGLE_GROUP_SCHEMA:
        verdict = validate_single_group_acceptance_manifest(
            manifest,
            expected_lock=lock,
            expected_matrix_sha256=None if lock is None else lock.get("matrix_sha256"),
        )
        return {
            "mode": "preflight_readonly",
            "entry": "scripts/train/run_diffusion_nft.py",
            "schema": SINGLE_GROUP_SCHEMA,
            "verified": True,
            "verdict": verdict,
            "arm": manifest["arm"],
            "external_calls": 0,
            "real_rollouts": 0,
            "optimizer_updates": 0,
        }
    deltas = validate_ablation_matrix(
        manifest,
        expected_lock=lock,
        expected_matrix_sha256=None if lock is None else lock.get("matrix_sha256"),
        require_formal_budget=True,
    )
    return {
        "mode": "preflight_readonly",
        "entry": "scripts/train/run_diffusion_nft.py",
        "schema": manifest["schema"],
        "matrix_sha256": manifest["matrix_sha256"],
        "verified": True,
        "controlled_deltas": deltas,
        "effective_candidates_per_arm": manifest["effective_candidates_per_arm"],
        "total_effective_candidates": manifest["total_effective_candidates"],
        "base_manifest_sha256": manifest["base_manifest_sha256"],
        "parent_lora": manifest["parent_lora"],
        "datasets": manifest["datasets"],
        "scoring": manifest["scoring"],
        "calibration": manifest["calibration"],
        "arms": {
            aid: {
                "name": arm["name"],
                "algorithm": arm["algorithm"],
                "sampler": arm["sampler"],
                "calibration_kind": arm["calibration_kind"],
                "effective_candidates": arm["effective_candidates"],
                "candidate_time_pairs_per_update": arm["candidate_time_pairs_per_update"],
                "optimizer_steps_per_update": arm["optimizer_steps_per_update"],
            }
            for aid, arm in manifest["arms"].items()
        },
        "external_calls": 0,
        "real_rollouts": 0,
        "optimizer_updates": 0,
    }


def cmd_dry_run(args) -> dict[str, Any]:
    """Dry-run all six arms (or selected arm), verifying routing, params, and zero external/GPU IO."""
    manifest, lock = _load_manifest_and_lock(args)
    deltas = validate_ablation_matrix(
        manifest,
        expected_lock=lock,
        expected_matrix_sha256=None if lock is None else lock.get("matrix_sha256"),
        require_formal_budget=True,
    )
    target_arms = [args.arm] if args.arm else list(manifest["arms"].keys())
    reports = {}
    for aid in target_arms:
        if aid not in manifest["arms"]:
            raise ValueError(f"Unknown arm {aid!r}")
        arm = manifest["arms"][aid]
        if arm["algorithm"] == "spatial_grpo":
            routed_entry = "src.pose_control.qwen21_semantic_rl.face_hand_train:update (Spatial GRPO + SDE)"
            recipe_check = "sde_kl_independent"
            est_gpu_hours = round(arm["effective_candidates"] * 218.48 / 3600.0, 2)
        elif arm["algorithm"] == "edit_nft":
            parsed = EditRecipe(**arm["recipe"])
            routed_entry = f"src.pose_control.qwen21_semantic_rl.edit_nft:EditNFT ({parsed.objective})"
            recipe_check = asdict(parsed)
            est_gpu_hours = round(arm["effective_candidates"] * 218.48 / 3600.0, 2)
        else:
            raise RuntimeError(f"Blocked: unrouted algorithm {arm['algorithm']!r} on arm {aid}")
        groups_per_arm = arm["updates"] * arm["prompts"]
        reports[aid] = {
            "arm_id": aid,
            "name": arm["name"],
            "status": "READY_DRY_RUN",
            "routed_entry": routed_entry,
            "sampler": arm["sampler"],
            "calibration_kind": arm["calibration_kind"],
            "effective_candidates": arm["effective_candidates"],
            "candidate_time_pairs_per_update": arm["candidate_time_pairs_per_update"],
            "optimizer_steps_per_update": arm["optimizer_steps_per_update"],
            "estimated_judge_groups": groups_per_arm,
            "estimated_judge_tokens_base": groups_per_arm * 128_243,
            "estimated_judge_tokens_with_15pct_retry": int(groups_per_arm * 128_243 * 1.15),
            "estimated_gpu_hours_bs1": est_gpu_hours,
            "recipe": recipe_check,
            "input_locks": {
                "base_manifest_sha256": manifest["base_manifest_sha256"],
                "parent_lora": manifest["parent_lora"],
                "datasets": manifest["datasets"],
                "scoring": manifest["scoring"],
                "calibration": manifest["calibration"],
                "matrix_sha256": manifest["matrix_sha256"],
            },
            "external_calls": 0,
            "real_rollouts": 0,
            "optimizer_updates": 0,
        }
    return {
        "mode": "dry_run_six_arm",
        "entry": "scripts/train/run_diffusion_nft.py dry-run",
        "matrix_sha256": manifest["matrix_sha256"],
        "controlled_deltas": deltas,
        "arms_checked": len(reports),
        "all_arms_wired": len(reports) == len(target_arms),
        "external_calls": 0,
        "real_rollouts": 0,
        "optimizer_updates": 0,
        "arms": reports,
    }


def cmd_replay_bank(args) -> dict[str, Any]:
    """Read-only historical Rollout Bank replay verification (Task 1)."""
    return replay_historical_bank(
        args.bank,
        args.sha256,
        condition_manifest=args.condition_manifest,
        shuffle_seed=args.shuffle_seed,
    )


def _item_id(item: Any) -> str:
    return item if isinstance(item, str) else str(item["id"])


def _resolve_manifest_path(item: Any, pool_path: Path) -> Path:
    if isinstance(item, dict) and item.get("manifest"):
        return Path(item["manifest"])
    gid = _item_id(item)
    direct = pool_path.parent / "conditions" / gid / "manifest.json"
    if direct.is_file():
        return direct
    for alt in (
        Path("/data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/gpu1-u50-20261214T170410Z/conditions") / gid / "manifest.json",
        Path("/data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/gpu1-forty-helium-r15-20261219T1030Z/regression") / gid / "manifest.json",
        Path("/data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/regression") / gid / "manifest.json",
    ):
        if alt.is_file():
            return alt
    raise FileNotFoundError(f"Cannot locate condition manifest for group {gid!r}")


def cmd_calibrate_limits(args) -> dict[str, Any]:
    """Training-side per-position velocity MSE calibration on real 7B Qwen-Image-2.1 (Task 3).

    Strictly uses training-side pairs disjoint from validation, regression, and test splits,
    and writes a signed `velocity_calibration.json` covering all 40 positions (0..39).
    """
    cfg = load_config(args.config)
    pool_path = Path(args.pool)
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    val_ids = [_item_id(item) for item in pool.get("validation", [])] + [_item_id(item) for item in pool.get("regression", [])]
    test_ids = [_item_id(item) for item in pool.get("test", [])]
    exclude_ids = set(val_ids) | set(test_ids) | set(args.exclude_pair_id or [])
    train_items = [item for item in pool["train"] if _item_id(item) not in exclude_ids]
    selected = train_items[: args.train_pairs]
    if len(selected) < args.train_pairs:
        raise ValueError(f"Requested {args.train_pairs} calibration training pairs, only {len(selected)} available")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pipe, base_sha, _, _ = load_pipeline(cfg, "cuda", train_lora=True)
    if cfg.rl.gradient_checkpointing:
        pipe.transformer.enable_gradient_checkpointing()
    parent_digest = lora_parameters_digest(pipe.transformer)
    parent_file_sha = _file_sha256(Path(cfg.lora.init_from))
    params = [p for p in pipe.transformer.parameters() if p.requires_grad]
    parent_weights = [p.detach().cpu().clone() for p in params]

    encoded = []
    for item in selected:
        mpath = Path(item["manifest"])
        mdir = mpath.parent
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        grp = manifest["groups"][0]
        src_path = mdir / grp["source"]["path"]
        pose_path = mdir / grp["pose"]["path"]
        assert sha256_bytes(src_path.read_bytes()) == grp["source"]["sha256"]
        assert sha256_bytes(pose_path.read_bytes()) == grp["pose"]["sha256"]
        target_meta = manifest["canvas"]["target"]
        canvas = native_pad(tuple(target_meta["original_hw"]), center=tuple(target_meta["offset_xy"]) != (0, 0))
        cond = _move(
            encode_condition(pipe, grp["prompt"], {"source": src_path, "pose": pose_path},
                             target_hw=canvas.canvas_hw, base_sha256=base_sha),
            "cpu",
        )
        encoded.append((item["id"], cond, canvas))

    # Offload text_encoder and vae during DiT calibration steps.
    for attr in ("text_encoder", "vae"):
        mod = getattr(pipe, attr, None)
        if mod is not None:
            mod.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()

    recipe = EditRecipe.pilot(
        "joint", updates=1, prompts=1, candidates=args.candidates_per_pair, times=4,
        beta=1.0, clip=1.0, lr=1e-5, reference_weight=1e-4,
        global_share=0.35, stage_weighting="uniform", anomaly_guard=False,
    )
    measurements: dict[int, list[float]] = {p: [] for p in range(40)}
    from src.pose_control.qwen21_semantic_rl.nft_regions import JointScores, RegionScores
    from src.pose_control.qwen21_semantic_rl.sampler import prepare_schedule

    for pair_idx, (pair_id, cond_cpu, canvas) in enumerate(encoded):
        with torch.no_grad():
            for p, w in zip(params, parent_weights, strict=True):
                p.copy_(w.to(p.device))
        torch.cuda.empty_cache()
        trainer = EditNFT(
            pipe, recipe, base_sha256=base_sha,
            reward_protocol="calibration-train-only-v1",
            velocity_limits=[10.0] * 40,
        )
        captured_latents: list[torch.Tensor] = []

        def _cal_scorer(cond, cv, rows):
            seeds = tuple(r.seed for r in rows)
            for r in rows:
                captured_latents.append(r.final_latent.detach().cpu().clone())
            t = cv.token_count
            masks = torch.zeros(len(rows), 2, t, dtype=torch.float32)
            masks[:, 0, : t // 6] = 1.0
            masks[:, 1, t // 6 : t // 3] = 1.0
            adv = torch.tensor(
                [[0.75 if i % 2 == 0 else -0.75, -0.65 if i % 2 == 0 else 0.65] for i in range(len(rows))],
                dtype=torch.float32,
            )
            g = {s: float(0.8 - 0.15 * i) for i, s in enumerate(seeds)}
            return JointScores(global_scores=g, regions=RegionScores(seeds, ("p1:face", "p1:right_hand"), masks, adv))

        receipt = trainer.step([(cond_cpu, canvas)], _cal_scorer, seed=20261226 + pair_idx * 1000)
        assert receipt["accepted"], "Calibration probe step unexpectedly rejected"
        after_weights = [p.detach().cpu().clone() for p in params]

        device = next(pipe.transformer.parameters()).device
        cond_gpu = _move(cond_cpu, device)
        valid = canvas.token_valid_coverage().reshape(1, -1).to(device)
        th, tw = cond_gpu.target_token_hw
        scheduler, _ = prepare_schedule(pipe, th * tw, 40, device, None)
        with torch.no_grad():
            for cand_i, clean_cpu in enumerate(captured_latents):
                clean = clean_cpu.to(device, torch.float32)
                for pos in range(40):
                    ts = float(scheduler.timesteps[pos].item())
                    t = ts / 1000.0
                    gen = torch.Generator(device="cpu").manual_seed(20261226 + pair_idx * 10000 + cand_i * 100 + pos)
                    eps = torch.randn(clean.shape, generator=gen, dtype=torch.float32).to(device)
                    xt = ((1.0 - t) * clean + t * eps).to(cond_gpu.reference_latents.dtype)
                    for p, w in zip(params, parent_weights, strict=True):
                        p.copy_(w.to(device))
                    v_before = predict_velocity(pipe.transformer, cond_gpu, xt, ts).float()
                    for p, w in zip(params, after_weights, strict=True):
                        p.copy_(w.to(device))
                    v_after = predict_velocity(pipe.transformer, cond_gpu, xt, ts).float()
                    err = (v_after - v_before).square().mean(-1)
                    measurements[pos].append(float(weighted_mean(err, valid).item()))
        print(f"[CALIBRATE] Finished pair {pair_idx + 1}/{len(encoded)} ({pair_id}), samples/pos={len(measurements[0])}", flush=True)

    cal_doc = build_velocity_calibration(
        measurements,
        recipe=recipe,
        lora_rank=cfg.lora.rank,
        base_manifest_sha256=base_sha,
        parent_lora_file_sha256=parent_file_sha,
        parent_lora_digest=parent_digest,
        training_pair_ids=[pid for pid, _, _ in encoded],
        excluded_validation_ids=val_ids,
        excluded_test_ids=test_ids,
        p95_multiplier=args.p95_multiplier,
        max_multiplier=args.max_multiplier,
        notes=f"Real 7B Qwen-Image-2.1 train-only calibration across {len(encoded)} pairs x {args.candidates_per_pair} candidates",
    )
    # Self-verify immediately.
    load_and_verify_calibration(
        cal_doc, recipe=recipe, lora_rank=cfg.lora.rank,
        base_manifest_sha256=base_sha, parent_lora_digest=parent_digest,
        expected_sha256=cal_doc["calibration_sha256"], reject_placeholders=True,
    )
    out_path.write_text(json.dumps(cal_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "schema": cal_doc["schema"],
        "output": str(out_path),
        "calibration_sha256": cal_doc["calibration_sha256"],
        "training_pair_ids": cal_doc["training_pair_ids"],
        "samples_per_position": cal_doc["by_position"]["1"]["n"],
        "pos0_limit": cal_doc["by_position"]["0"]["limit"],
        "pos1_limit": cal_doc["by_position"]["1"]["limit"],
        "median_interior_limit": sorted(cal_doc["limits_by_index"][1:])[19],
    }


def _build_visual_review_board(
    *,
    output_dir: Path,
    source_path: Path,
    target_gt_path: Path,
    pose_path: Path,
    group_dir: Path,
    credit_json: dict[str, Any],
    candidate_bindings: list[dict[str, Any]],
    receipt: dict[str, Any],
) -> dict[str, str]:
    """Generate traceable 4-column visual comparison (Source A | Target GT B [display only] | Pose | Gen) + crops."""
    from PIL import Image, ImageDraw, ImageOps

    output_dir.mkdir(parents=True, exist_ok=True)
    src_img = Image.open(source_path).convert("RGB")
    gt_img = Image.open(target_gt_path).convert("RGB")
    pose_img = Image.open(pose_path).convert("RGB")

    tile_w, tile_h = 300, 400
    header_h, label_h, pad = 42, 34, 12
    cols = 4
    rows_n = len(candidate_bindings)
    canvas_w = cols * (tile_w + pad) + pad
    canvas_h = header_h + rows_n * (tile_h + label_h + pad) + pad
    board = Image.new("RGB", (canvas_w, canvas_h), "#f4f6f8")
    draw = ImageDraw.Draw(board)
    draw.text(
        (pad, 12),
        "Task 4 Arm D (1x8x4x1) | Col1: Source A | Col2: Target GT B (display only) | Col3: Target Skeleton (gen+eval) | Col4: Generated",
        fill="#111827",
    )

    def _fit(im):
        return ImageOps.contain(im, (tile_w, tile_h), Image.Resampling.LANCZOS)

    src_t, gt_t, pose_t = _fit(src_img), _fit(gt_img), _fit(pose_img)
    reg_ids = credit_json["region_ids"]
    adv_mat = credit_json["advantage"]
    for idx, bind in enumerate(candidate_bindings):
        y0 = header_h + idx * (tile_h + label_h + pad)
        gen_path = group_dir / bind["candidate_dir"] / "image.png"
        gen_img = _fit(Image.open(gen_path).convert("RGB"))
        adv_row = dict(zip(reg_ids, adv_mat[idx], strict=True))
        p1f = adv_row.get("p1:face", 0.0)
        p1rh = adv_row.get("p1:right_hand", 0.0)
        p2f = adv_row.get("p2:face", 0.0)
        p2rh = adv_row.get("p2:right_hand", 0.0)
        lbl = (
            f"idx={idx:04d} cid={bind['anonymous_cid']} seed={bind['seed']} sha={bind['image_canvas_sha256'][:10]} "
            f"p1:face={p1f:+.3f} p1:rh={p1rh:+.3f} p2:face={p2f:+.3f} p2:rh={p2rh:+.3f}"
        )
        draw.text((pad, y0 + 6), lbl, fill="#1f2937")
        for c_i, tile in enumerate((src_t, gt_t, pose_t, gen_img)):
            x0 = pad + c_i * (tile_w + pad) + (tile_w - tile.width) // 2
            yt = y0 + label_h + (tile_h - tile.height) // 2
            board.paste(tile, (x0, yt))

    full_board_path = output_dir / "task4_8candidates_4col_board.png"
    board.save(full_board_path)

    # Also copy face & hand ROI boards from judge_workspace for direct side-by-side local crop inspection.
    out_paths = {"full_board": str(full_board_path)}
    for name in ("face_roi_board.png", "hand_roi_board.png"):
        src_b = group_dir / "judge_workspace" / name
        if src_b.is_file():
            dst_b = output_dir / name
            dst_b.write_bytes(src_b.read_bytes())
            out_paths[name.removesuffix(".png")] = str(dst_b)
    return out_paths


def cmd_single_group_accept(args) -> dict[str, Any]:
    """Task 4: Isolated Arm D single-group acceptance (`1x8x4x1`) with real Gemini + SDPose + 7B."""
    if not args.allow_single_group_acceptance:
        raise RuntimeError("Refusing live single-group acceptance without --allow-single-group-acceptance")

    out_dir = Path(args.output)
    if out_dir.exists():
        raise FileExistsError(f"Output directory must be fresh (never overwrite existing artifacts): {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)

    cfg = load_config(args.config)
    pool_path = Path(args.pool)
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    val_items = pool["validation"]
    reg_items = pool["regression"]
    test_items = pool["test"]
    val_ids = [_item_id(x) for x in val_items]
    reg_ids = [_item_id(x) for x in reg_items]
    test_ids = [_item_id(x) for x in test_items]

    cal_raw = json.loads(Path(args.calibration).read_text(encoding="utf-8"))
    cal_train_ids = set(cal_raw.get("training_pair_ids") or [])

    # Select training pair NOT used in calibration/tuning, preferring dual-person with 4 measurable hands & faces.
    if args.pair_id:
        matches = [x for x in pool["train"] if x["id"] == args.pair_id]
        if not matches:
            raise ValueError(f"pair_id {args.pair_id!r} not found in pool['train']")
        selected_item = matches[0]
    else:
        candidates_pool = [
            x for x in pool["train"]
            if x["id"] not in cal_train_ids and x["id"] not in set(val_ids) | set(reg_ids) | set(test_ids)
        ]
        candidates_pool.sort(
            key=lambda x: (
                x.get("category") == "both",
                x.get("shot") == "near",
                int(x.get("measurable_hands", 0)),
                float(x.get("face_box_px", 0.0)),
            ),
            reverse=True,
        )
        if not candidates_pool:
            raise ValueError("No unused training pair available for Task 4 acceptance")
        selected_item = candidates_pool[0]

    pair_id = selected_item["id"]
    if pair_id in cal_train_ids or pair_id in set(val_ids) | set(reg_ids) | set(test_ids):
        raise ValueError(f"Selected pair {pair_id!r} overlaps calibration/validation/regression/test set")

    # Verify live agy executable version & SHA256 explicitly before loading 7B model.
    from src.pose_control.qwen21_semantic_rl.judge.group_reward.cli_runner import GroupCLIRunner, GroupRewardJudge
    from src.pose_control.qwen21_semantic_rl.judge.client import JudgeClient
    from src.pose_control.qwen21_semantic_rl.rewards import load_reward_bank
    from src.pose_control.qwen21_full.native_rl.pose_worker import SDPoseWorker

    if args.use_mihomo_proxy:
        proxy_dir = Path("/data/shangguanrz/.config/rl-judge-20261215")
        if (proxy_dir / "service.py").is_file():
            sys.path.insert(0, str(proxy_dir))
            import service as _proxy_service  # type: ignore
            _proxy_service.configure()

    agy_exe = Path(args.agy_bin).resolve(strict=True)
    agy_sha = _file_sha256(agy_exe)
    if args.agy_sha256 and agy_sha != args.agy_sha256:
        raise ValueError(f"agy binary SHA256 mismatch: expected {args.agy_sha256}, actual {agy_sha}")

    # Load real 7B Qwen-Image-2.1 + locked parent LoRA.
    t_load0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    pipe, base_sha, initial_policy, load_report = load_pipeline(cfg, "cuda", train_lora=True)
    if cfg.rl.gradient_checkpointing:
        pipe.transformer.enable_gradient_checkpointing()
    load_sec = round(time.perf_counter() - t_load0, 3)
    parent_digest = lora_parameters_digest(pipe.transformer)
    parent_file_sha = _file_sha256(Path(cfg.lora.init_from))

    recipe = EditRecipe.pilot(
        "joint", updates=1, prompts=1, candidates=8, times=4,
        beta=1.0, clip=1.0, lr=1e-5, reference_weight=1e-4,
        old_interval=1, old_schedule="linear", global_share=0.35,
        stage_weighting="uniform", anomaly_guard=False,
    )
    velocity_limits, cal_doc = load_and_verify_calibration(
        args.calibration,
        recipe=recipe,
        lora_rank=cfg.lora.rank,
        base_manifest_sha256=base_sha,
        parent_lora_digest=parent_digest,
        reject_placeholders=True,
    )

    mpath = Path(selected_item["manifest"])
    mdir = mpath.parent
    cond_manifest_sha = _file_sha256(mpath)
    manifest_doc = json.loads(mpath.read_text(encoding="utf-8"))
    group = dict(manifest_doc["groups"][0])
    group["hw"] = list(manifest_doc["hw"])
    group["canvas"] = manifest_doc["canvas"]
    target_meta = manifest_doc["canvas"]["target"]
    source_meta = manifest_doc["canvas"]["source"]
    target_canvas = native_pad(tuple(target_meta["original_hw"]), center=tuple(target_meta["offset_xy"]) != (0, 0))
    source_canvas = native_pad(tuple(source_meta["original_hw"]), center=tuple(source_meta["offset_xy"]) != (0, 0))
    src_path = mdir / group["source"]["path"]
    pose_path = mdir / group["pose"]["path"]
    gt_path = mdir / group["target"]["path"]
    assert sha256_bytes(src_path.read_bytes()) == group["source"]["sha256"]
    assert sha256_bytes(pose_path.read_bytes()) == group["pose"]["sha256"]

    condition = encode_condition(
        pipe, group["prompt"], {"source": src_path, "pose": pose_path},
        target_hw=target_canvas.canvas_hw, base_sha256=base_sha,
    )
    cond_cpu = _move(condition, "cpu")
    # Offload text_encoder to CPU (keep VAE available to decode the 8 fresh latents cleanly, then offload before backward).
    if getattr(pipe, "text_encoder", None) is not None:
        pipe.text_encoder.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()

    isolated_judge_cfg = replace(
        cfg.judge,
        cache_root=str(out_dir / "judge_cache"),
        model_revision=f"{cfg.judge.model}@{args.agy_version}",
    )
    isolated_cfg = replace(cfg, judge=isolated_judge_cfg)
    staging_root = Path(args.staging_root) if args.staging_root is not None else (out_dir / "judge_cache" / "staging")
    staging_root.mkdir(parents=True, exist_ok=True)
    runner = GroupCLIRunner(
        model=isolated_judge_cfg.model,
        reasoning_effort=isolated_judge_cfg.reasoning_effort,
        timeout_s=isolated_judge_cfg.timeout_s,
        executable=agy_exe,
        expected_cli_sha256=agy_sha,
        cli_version=args.agy_version,
        use_sandbox=isolated_judge_cfg.group_reward.use_sandbox,
        staging_root=staging_root,
    )
    group_judge = GroupRewardJudge(isolated_judge_cfg, runner=runner)
    client = JudgeClient(isolated_judge_cfg)
    billing = GroupBillingLedger(max_total_tokens=isolated_judge_cfg.budget.max_total_tokens, max_calls=10)

    with SDPoseWorker(Path(args.sdpose_python)) as worker:
        bank, evaluator_meta = load_reward_bank(cfg.models_root, worker)
        scorer = GeminiNFTGroupScorer(
            cfg=isolated_cfg,
            objective="joint",
            pipe=pipe,
            client=client,
            bank=bank,
            group_judge=group_judge,
            output_root=out_dir / "rollout_scoring",
            tasks_by_condition_sha={
                cond_cpu.condition_sha256: TaskScoringContext(
                    group=group, root=mdir, source_canvas=source_canvas, target_canvas=target_canvas,
                )
            },
            anomaly_guard_required=False,
            expected_required_images=20,
            billing=billing,
        )
        scorer_sig = scorer.scorer_signature()

        acceptance_manifest = build_single_group_acceptance_manifest(
            base_manifest_sha256=base_sha,
            parent_lora_sha256=parent_file_sha,
            parent_lora_path=str(cfg.lora.init_from),
            parent_lora_tensor_digest=parent_digest,
            parent_commit_sha256=cfg.face_hand.parent_commit_sha256,
            parent_stage=cfg.face_hand.parent_stage,
            train_pair_id=pair_id,
            condition_manifest_sha256=cond_manifest_sha,
            validation_sha256=sha256_json(val_ids),
            regression_sha256=sha256_json(reg_ids),
            test_sha256=sha256_json(test_ids),
            reward_protocol=scorer_sig["signature_sha256"],
            judge_model=isolated_judge_cfg.model,
            cli_version=args.agy_version,
            cli_sha256=agy_sha,
            global_formula_sha256=sha256_json(dict(isolated_cfg.rl.global_weights)),
            velocity_calibration_sha256=cal_doc["calibration_sha256"],
            seed=args.seed,
            eval_seed=cfg.eval_seed,
        )
        (out_dir / "acceptance_manifest.json").write_text(
            json.dumps(acceptance_manifest, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        runtime_binding = verify_runtime_binding(
            acceptance_manifest,
            arm_id="D",
            loaded_base_sha=base_sha,
            loaded_parent_file_sha=parent_file_sha,
            loaded_parent_tensor_digest=parent_digest,
            loaded_lora_rank=cfg.lora.rank,
            scoring_signature=scorer_sig,
            calibration_sha256=cal_doc["calibration_sha256"],
            old_policy_version=initial_policy,
        )

        trainer = EditNFT(
            pipe, recipe,
            base_sha256=base_sha,
            reward_protocol=scorer_sig["signature_sha256"],
            velocity_limits=velocity_limits,
        )
        t_step0 = time.perf_counter()
        step_receipt = trainer.step([(cond_cpu, target_canvas)], scorer, seed=args.seed, audit_gradients=True)
        step_sec = round(time.perf_counter() - t_step0, 3)
        peak_mem = {
            "max_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
            "max_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3),
        }
        after_digest = lora_parameters_digest(pipe.transformer)
        with torch.no_grad(), trainer.state.reference.use():
            ref_digest = lora_parameters_digest(pipe.transformer)

        ckpt_report = None
        if step_receipt["accepted"]:
            ckpt_dir = out_dir / "checkpoint_u01_isolated"
            ckpt_marker = trainer.save_checkpoint(
                ckpt_dir, cfg=isolated_cfg, policy_version=step_receipt["policy_version"],
                extra={"production_eligible": False, "acceptance_manifest_sha256": acceptance_manifest["matrix_sha256"]},
            )
            params = list(trainer.state.parameters)
            with torch.no_grad():
                for p in params:
                    p.add_(0.005)
            loaded = trainer.load_checkpoint(ckpt_dir, cfg=isolated_cfg)
            readback_digest = lora_parameters_digest(pipe.transformer)
            assert readback_digest == after_digest, "Checkpoint readback digest mismatch"
            ckpt_report = {
                "path": str(ckpt_dir),
                "lora_safetensors": str(ckpt_dir / "pytorch_lora_weights.safetensors"),
                "lora_file_sha256": ckpt_marker["files"]["pytorch_lora_weights.safetensors"],
                "lora_tensor_digest": readback_digest,
                "commit_sha256": ckpt_marker["commit_sha256"],
                "step": loaded["step"],
                "optimizer_kind": ckpt_marker["optimizer_kind"],
                "readback_bit_exact": True,
                "production_eligible": False,
            }

        score_receipt = scorer.receipts[0]
        group_dir = Path(score_receipt["group_dir"])
        credit_doc = json.loads((group_dir / "credit.json").read_text(encoding="utf-8"))
        visuals = _build_visual_review_board(
            output_dir=out_dir / "visual_review",
            source_path=src_path,
            target_gt_path=gt_path,
            pose_path=pose_path,
            group_dir=group_dir,
            credit_json=credit_doc,
            candidate_bindings=score_receipt["candidate_bindings"],
            receipt=step_receipt,
        )

    pre_eval_report = {
        "schema": "task4_single_group_acceptance_report_v1",
        "mode": "real_7b_real_gemini_isolated_u01",
        "production_eligible": False,
        "pair_id": pair_id,
        "load_sec": load_sec,
        "step_sec": step_sec,
        "peak_mem_gb": peak_mem,
        "runtime_binding": runtime_binding,
        "parent_digest_before": parent_digest,
        "reference_digest_after": ref_digest,
        "reference_unchanged": ref_digest == parent_digest,
        "lora_digest_after": after_digest,
        "lora_changed": after_digest != parent_digest,
        "step_receipt": step_receipt,
        "score_receipt": score_receipt,
        "billing_ledger": billing.summary(),
        "checkpoint": ckpt_report,
        "visual_review": visuals,
    }
    (out_dir / "task4_train_step_report.json").write_text(
        json.dumps(pre_eval_report, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(
        f"TASK4_TRAIN_STEP_DONE accepted={step_receipt['accepted']} step={step_receipt['step']} "
        f"loss={step_receipt['loss']:.6f} grad_norm={step_receipt['gradient_norm']:.6f} "
        f"step_sec={step_sec} peak_alloc_gb={peak_mem['max_allocated_gb']}",
        flush=True,
    )

    eval_summary = None
    gate_summary = None
    if step_receipt["accepted"] and args.run_eval and ckpt_report is not None:
        del trainer, pipe
        gc.collect()
        torch.cuda.empty_cache()

        from src.pose_control.qwen21_semantic_rl.evaluation import run_eval_arms
        gate_lock = build_validation_gate_lock(
            base_manifest_sha256=base_sha,
            sft_baseline_sha256=parent_file_sha,
            parent_lora_file_sha256=parent_file_sha,
            parent_lora_digest=parent_digest,
            validation_20_ids=val_ids,
            regression_4_ids=reg_ids,
            excluded_test_ids=test_ids,
            eval_seed=cfg.eval_seed,
            steps=40,
            evaluator_signature=evaluator_meta,
            check_schedule=(1,),
            max_consecutive_failures=2,
        )
        (out_dir / "validation_gate_lock.json").write_text(
            json.dumps(gate_lock, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        arms_eval = [
            ("parent", Path(cfg.lora.init_from), parent_file_sha),
            ("arm_d_u01", Path(ckpt_report["lora_safetensors"]), ckpt_report["lora_file_sha256"]),
        ]
        val_report = run_eval_arms(
            isolated_cfg,
            manifests=[_resolve_manifest_path(x, pool_path) for x in val_items],
            group_ids=val_ids,
            arms=arms_eval,
            output=out_dir / "eval_validation_20",
            device="cuda",
            sdpose_python=Path(args.sdpose_python),
            seed=cfg.eval_seed,
            steps=40,
        )
        reg_report = run_eval_arms(
            isolated_cfg,
            manifests=[_resolve_manifest_path(x, pool_path) for x in reg_items],
            group_ids=reg_ids,
            arms=arms_eval,
            output=out_dir / "eval_regression_4",
            device="cuda",
            sdpose_python=Path(args.sdpose_python),
            seed=cfg.eval_seed,
            steps=40,
        )
        val_report["evaluator_signature"] = evaluator_meta
        reg_report["evaluator_signature"] = evaluator_meta
        gate_result = evaluate_combined_gate(
            gate_lock, val_report=val_report, reg_report=reg_report, arm="arm_d_u01", reference="parent",
        )
        tracker = GateStateTracker(
            out_dir / "gate_state.json", lock_sha256=gate_lock["lock_sha256"], max_consecutive_failures=2,
        )
        gate_entry = tracker.record_gate(step=1, checkpoint=ckpt_report, gate_result=gate_result)
        eval_summary = {
            "validation_20_summary": val_report["summary"],
            "regression_4_summary": reg_report["summary"],
        }
        gate_summary = {"gate_result": gate_result, "tracker_entry": gate_entry}

    final_report = {
        "schema": "task4_single_group_acceptance_report_v1",
        "mode": "real_7b_real_gemini_isolated_u01",
        "production_eligible": False,
        "pair_id": pair_id,
        "load_sec": load_sec,
        "step_sec": step_sec,
        "peak_mem_gb": peak_mem,
        "runtime_binding": runtime_binding,
        "parent_digest_before": parent_digest,
        "reference_digest_after": ref_digest,
        "reference_unchanged": ref_digest == parent_digest,
        "lora_digest_after": after_digest,
        "lora_changed": after_digest != parent_digest,
        "step_receipt": step_receipt,
        "score_receipt": score_receipt,
        "billing_ledger": billing.summary(),
        "checkpoint": ckpt_report,
        "visual_review": visuals,
        "evaluation": eval_summary,
        "validation_gate": gate_summary,
    }
    (out_dir / "task4_acceptance_report.json").write_text(
        json.dumps(final_report, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    return final_report


def cmd_formal_run(args) -> dict[str, Any]:
    """Formal 6-arm orchestration entry (requires explicit flag; this round runs test-double only)."""
    if not args.allow_formal_training:
        raise RuntimeError(
            "Formal six-arm training is disabled by default and forbidden in this rectification round. "
            "Use `preflight` or `dry-run`, or pass `--test-double --allow-formal-training` for orchestrator tests."
        )
    if not args.test_double:
        raise RuntimeError("Live formal six-arm training is blocked pending supervisor approval after Task 4 review")

    manifest, lock = _load_manifest_and_lock(args)
    validate_ablation_matrix(manifest, expected_lock=lock, require_formal_budget=True)
    ledger = BatchResumeLedger(Path(args.ledger))
    prompt_ids = [f"prompt_{i:02d}" for i in range(8)]
    applied = []

    def _collect(pid: str):
        if args.fail_on_prompt and pid == args.fail_on_prompt:
            raise RuntimeError(f"simulated_failure:{pid}")
        return f"bank_{pid}", 128_000, {"pid": pid}

    def _apply(batch):
        applied.append(len(batch))
        return {"accepted": True, "groups": len(batch)}

    receipt = execute_atomic_batch(
        update_index=1, prompt_ids=prompt_ids, ledger=ledger,
        collect_and_score_fn=_collect, apply_update_fn=_apply,
    )
    return {"mode": "formal_orchestrator_test_double", "receipt": receipt, "applied_updates": len(applied)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command")

    def _add_common(p):
        p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_YAML)
        p.add_argument("--manifest", type=Path, default=None)
        p.add_argument("--lock", type=Path, default=None)

    p_pre = sub.add_parser("preflight", help="Read-only preflight check (default)")
    _add_common(p_pre)

    p_dry = sub.add_parser("dry-run", help="Zero-IO dry-run of all six ablation arms")
    _add_common(p_dry)
    p_dry.add_argument("--arm", choices=("A", "B", "C", "D", "E", "F"), default=None)

    p_rep = sub.add_parser("replay-bank", help="Read-only historical Rollout Bank replay verification")
    p_rep.add_argument("--bank", type=Path, required=True)
    p_rep.add_argument("--sha256", required=True)
    p_rep.add_argument("--condition-manifest", type=Path, default=None)
    p_rep.add_argument("--shuffle-seed", type=int, default=None)

    p_cal = sub.add_parser("calibrate-limits", help="Training-side 40-position velocity MSE calibration")
    p_cal.add_argument("--config", type=Path, required=True)
    p_cal.add_argument("--pool", type=Path, required=True)
    p_cal.add_argument("--output", type=Path, required=True)
    p_cal.add_argument("--train-pairs", type=int, default=2)
    p_cal.add_argument("--candidates-per-pair", type=int, default=2)
    p_cal.add_argument("--exclude-pair-id", action="append", default=[])
    p_cal.add_argument("--p95-multiplier", type=float, default=3.0)
    p_cal.add_argument("--max-multiplier", type=float, default=2.0)

    p_acc = sub.add_parser("single-group-accept", help="Task 4 isolated Arm D single-group acceptance (1x8x4x1)")
    p_acc.add_argument("--allow-single-group-acceptance", action="store_true")
    p_acc.add_argument("--config", type=Path, required=True)
    p_acc.add_argument("--pool", type=Path, required=True)
    p_acc.add_argument("--calibration", type=Path, required=True)
    p_acc.add_argument("--output", type=Path, required=True)
    p_acc.add_argument("--sdpose-python", type=Path, required=True)
    p_acc.add_argument("--agy-bin", type=Path, default=Path.home() / ".local/bin/agy")
    p_acc.add_argument("--agy-version", default="agy-1.5.30")
    p_acc.add_argument("--agy-sha256", default=None)
    p_acc.add_argument("--staging-root", type=Path, default=None)
    p_acc.add_argument("--use-mihomo-proxy", action="store_true")
    p_acc.add_argument("--pair-id", default=None)
    p_acc.add_argument("--seed", type=int, default=20261226)
    p_acc.add_argument("--run-eval", action="store_true")

    p_for = sub.add_parser("formal-run", help="Formal six-arm orchestrator (blocked unless test-double)")
    _add_common(p_for)
    p_for.add_argument("--allow-formal-training", action="store_true")
    p_for.add_argument("--test-double", action="store_true")
    p_for.add_argument("--ledger", type=Path, default=Path("orchestrator_ledger.json"))
    p_for.add_argument("--fail-on-prompt", default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cmd = args.command or "preflight"
    if cmd == "preflight":
        if not hasattr(args, "config"):
            args = parser.parse_args(["preflight"])
        result = cmd_preflight(args)
    elif cmd == "dry-run":
        result = cmd_dry_run(args)
    elif cmd == "replay-bank":
        result = cmd_replay_bank(args)
    elif cmd == "calibrate-limits":
        result = cmd_calibrate_limits(args)
    elif cmd == "single-group-accept":
        result = cmd_single_group_accept(args)
    elif cmd == "formal-run":
        result = cmd_formal_run(args)
    else:
        raise ValueError(f"Unknown command: {cmd}")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
