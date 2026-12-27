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
from pathlib import Path
import sys
import time
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.canvas_contract import native_pad
from src.pose_control.qwen21_semantic_rl.config import load_config, sha256_bytes, sha256_json
from src.pose_control.qwen21_semantic_rl.conditioning import encode_condition
from src.pose_control.qwen21_semantic_rl.edit_nft import EditNFT, EditRecipe, _move, rollout_version
from src.pose_control.qwen21_semantic_rl.lora import lora_parameters_digest
from src.pose_control.qwen21_semantic_rl.nft_ablation import (
    SINGLE_GROUP_SCHEMA,
    BatchResumeLedger,
    UnbilledGroupError,
    build_phase1_ablation_matrix,
    build_single_group_acceptance_manifest,
    canonical_matrix_digest,
    resolve_arm,
    run_arm_schedule,
    run_nft_batch,
    validate_ablation_matrix,
    validate_single_group_acceptance_manifest,
    verify_runtime_binding,
)
from src.pose_control.qwen21_semantic_rl.nft_calibration import (
    build_velocity_calibration,
    load_and_verify_calibration,
    measure_proposal,
    MIN_TRAIN_GROUPS,
)
from src.pose_control.qwen21_semantic_rl.nft_scoring import (
    GeminiNFTGroupScorer,
    GroupBillingLedger,
    TaskScoringContext,
    replay_historical_bank,
    scorer_signature,
    restore_scored_group,
    seal_scored_group,
)
from src.pose_control.qwen21_semantic_rl.nft_validation_gate import (
    GateStateTracker,
    build_validation_gate_lock,
    evaluate_combined_gate,
)
from src.pose_control.qwen21_semantic_rl.runtime import load_pipeline
from src.pose_control.qwen21_semantic_rl.sampler import sample_candidate
from src.pose_control.qwen21_semantic_rl.rollout_bank import verify as verify_bank, write as write_new


DEFAULT_CONFIG_YAML = Path("configs/semantic_feedback_rl_face_hand.yaml")
DEFAULT_LINEAGE = Path("configs/semantic_feedback_nft_lineage.json")
AGY_SHA256 = "54665b3dac7445b08a0c2807e6db12de03ff5872e3d3adb59f8a0a8b1ead9c78"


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
        if args.lock is None or args.manifest.samefile(args.lock):
            raise ValueError("A supplied manifest needs an independent lock file")
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    else:
        if args.lock is not None:
            raise ValueError("A lock requires an explicit manifest")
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
        require_formal_budget=lock is not None,
    )
    return {
        "mode": "preflight_readonly",
        "entry": "scripts/train/run_diffusion_nft.py",
        "schema": manifest["schema"],
        "matrix_sha256": manifest["matrix_sha256"],
        "verified": lock is not None,
        "status": "LOCK_VERIFIED" if lock else "TEMPLATE_ONLY",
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
        require_formal_budget=lock is not None,
    )
    target_arms = [args.arm] if args.arm else list(manifest["arms"].keys())
    reports = {}
    for aid in target_arms:
        if aid not in manifest["arms"]:
            raise ValueError(f"Unknown arm {aid!r}")
        arm = manifest["arms"][aid]
        entry, parsed = resolve_arm(arm)
        routed_entry = f"{entry.__module__}:{entry.__qualname__}"
        recipe_check = asdict(parsed) if parsed else "sde_kl_independent"
        est_gpu_hours = round(arm["effective_candidates"] * 218.48 / 3600.0, 2)
        groups_per_arm = arm["updates"] * arm["prompts"]
        reports[aid] = {
            "arm_id": aid,
            "name": arm["name"],
            "status": "LOCK_VERIFIED" if lock else "TEMPLATE_ONLY",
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
        "all_arms_wired": lock is not None and len(reports) == 6,
        "live_training_enabled": False,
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


def _load_training_condition(cfg, item, pipe, base_sha):
    from src.pose_control.qwen21_semantic_rl.judge_study import load_study_manifest

    path = Path(item["manifest"])
    manifest = load_study_manifest(path, cfg, require_candidates=False)
    if len(manifest["groups"]) != 1 or manifest["groups"][0]["group_id"] != item["id"]:
        raise ValueError("Training group ID differs from the condition manifest")
    group = dict(manifest["groups"][0], hw=manifest["hw"], canvas=manifest["canvas"])
    target = manifest["canvas"]["target"]
    canvas = native_pad(tuple(target["original_hw"]), center=tuple(target["offset_xy"]) != (0, 0))
    if list(canvas.canvas_hw) != manifest["hw"] or list(canvas.offset_xy) != target["offset_xy"]:
        raise ValueError("Training canvas differs from native padding")
    refs = {name: path.parent / group[name]["path"] for name in ("source", "pose")}
    cond = encode_condition(pipe, group["prompt"], refs, target_hw=canvas.canvas_hw, base_sha256=base_sha)
    return group, _move(cond, "cpu"), canvas


def cmd_calibrate_limits(args) -> dict[str, Any]:
    """Measure reversible proposals from independently pinned, training-only Gemini ODE banks."""
    cfg = load_config(args.config)
    pool = json.loads(args.pool.read_bytes())
    val_ids = [_item_id(item) for split in ("validation", "regression") for item in pool[split]]
    test_ids = [_item_id(item) for item in pool["test"]]
    excluded = set(val_ids + test_ids + list(args.exclude_pair_id or []))
    train = {x["id"]: x for x in pool["train"] if x["id"] not in excluded}
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite an existing calibration")
    bank_data = args.bank_list.read_bytes()
    if sha256_bytes(bank_data) != args.bank_list_sha256:
        raise ValueError("Calibration bank list SHA256 differs from pin")
    refs = json.loads(bank_data)
    ids, shas = [ref["group_id"] for ref in refs], [ref["sha256"] for ref in refs]
    if (len(ids) < MIN_TRAIN_GROUPS or len(ids) != len(set(ids)) or len(set(shas)) != len(ids)
            or not set(ids).issubset(train)):
        raise ValueError("Need at least four distinct training groups disjoint from all holdouts")
    # Formal NFT arms calibrate with eight prompts per proposal. Acceptance uses one.
    if args.arm:
        arm = _build_default_preflight_matrix(args.config)["arms"][args.arm]
        recipe = EditRecipe(**arm["recipe"])
    else:
        recipe = EditRecipe.pilot("joint", updates=1, prompts=1)
    if len(ids) % recipe.prompts:
        raise ValueError("Incomplete calibration batch for this recipe")
    signature = scorer_signature(cfg, "joint", args.agy_version, args.agy_sha256)
    lineage = _verify_lineage(cfg, args.lineage)
    parent = lineage["parent"]
    parent_digest = parent["checkpoint"]["lora_digest"]
    policy = rollout_version(cfg.base_manifest_sha256, parent_digest, 0)
    for ref in refs:
        record = verify_bank(Path(ref["path"]), ref["sha256"])
        binding = record["binding"]
        if (binding.get("purpose") != "calibration" or binding["group_id"] != ref["group_id"]
                or binding["scoring_sha256"] != signature["signature_sha256"] or binding["policy"] != policy):
            raise ValueError("Calibration bank purpose, group, scorer or Old policy mismatch")

    pipe, base_sha, _, _ = load_pipeline(cfg, "cuda", train_lora=True)
    if cfg.rl.gradient_checkpointing:
        pipe.transformer.enable_gradient_checkpointing()
    if lora_parameters_digest(pipe.transformer) != parent_digest:
        raise ValueError("Calibration parent tensor digest mismatch")
    conditions = [_load_training_condition(cfg, train[gid], pipe, base_sha)[1:] for gid in ids]
    if len({cond.condition_sha256 for cond, _ in conditions}) != len(ids):
        raise ValueError("Repeated calibration condition")
    for attr in ("text_encoder", "vae"):
        if getattr(pipe, attr, None) is not None:
            getattr(pipe, attr).to("cpu")
    gc.collect()
    torch.cuda.empty_cache()
    measurements = {p: [] for p in range(40)}
    for offset in range(0, len(refs), recipe.prompts):
        groups = []
        for idx in range(offset, offset + recipe.prompts):
            cond, canvas = conditions[idx]
            rows, scores = restore_scored_group(refs[idx], condition=cond, policy=policy,
                                                 signature=signature, recipe=recipe, purpose="calibration")
            groups.append((cond, canvas, rows, scores))
        values = measure_proposal(pipe, recipe, base_sha, signature["signature_sha256"], groups)
        for pos, samples in values.items():
            measurements[pos].extend(samples)

    provenance = dict(recipe=recipe, lora_rank=cfg.lora.rank, base_manifest_sha256=base_sha,
                      parent_lora_file_sha256=parent["sha256"], parent_lora_digest=parent_digest,
                      scoring_sha256=signature["signature_sha256"])
    cal_doc = build_velocity_calibration(
        measurements, **provenance, training_pair_ids=ids, bank_shas=shas,
        excluded_validation_ids=val_ids, excluded_test_ids=test_ids,
        p95_multiplier=args.p95_multiplier, max_multiplier=args.max_multiplier,
        notes="Gemini ODE groups, independent proposals rolled back to the frozen parent",
    )
    load_and_verify_calibration(cal_doc, **provenance, require_real=True, allowed_train_ids=train,
                                expected_sha256=cal_doc["calibration_sha256"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(cal_doc, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return {"schema": cal_doc["schema"], "output": str(args.output),
            "calibration_sha256": cal_doc["calibration_sha256"], "training_pair_ids": ids,
            "samples_per_position": cal_doc["by_position"]["1"]["n"],
            "external_calls": 0, "committed_updates": 0}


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


def _verify_lineage(cfg, lineage_path):
    """Check file and commit pins including both upstream initialization edges."""
    from src.pose_control.qwen21_semantic_rl.evaluation import _pinned_lora

    pins = json.loads(Path(lineage_path).read_bytes())
    pins["parent"] = dict(path=cfg.lora.init_from, sha256=cfg.lora.init_sha256,
                          commit_sha256=cfg.face_hand.parent_commit_sha256)
    checked = {}
    for name in ("sft", "joint", "parent"):
        pin = pins[name]
        info = _pinned_lora(pin["path"], pin["sha256"], arm=name, base_sha=cfg.base_manifest_sha256)
        if not info or info.get("checkpoint", {}).get("commit_sha256") != pin["commit_sha256"]:
            raise ValueError(f"Missing or mismatched {name} checkpoint commit")
        checked[name] = info
    for child, parent in (("parent", "joint"), ("joint", "sft")):
        # Historical paths can move. Only the exact file SHA establishes inheritance.
        if checked[child]["checkpoint"]["initialization"]["sha256"] != checked[parent]["sha256"]:
            raise ValueError(f"Broken {child} to {parent} initialization edge")
    return checked


def cmd_single_group_accept(args) -> dict[str, Any]:
    """Task 4: Isolated Arm D single-group acceptance (`1x8x4x1`) with real Gemini + SDPose + 7B."""
    if not args.prepare_only and not (args.allow_single_group_acceptance and args.lock):
        raise RuntimeError("Live requests need explicit single-group permission and an independent --lock")
    if args.calibration_sample:
        if args.calibration or args.run_eval or not args.pair_id:
            raise ValueError("Calibration collection requires --pair-id and excludes training and evaluation")
    elif not args.calibration or not args.run_eval:
        raise RuntimeError("Acceptance requires --calibration and --run-eval")
    lock = json.loads(args.lock.read_bytes()) if args.lock else None
    if lock is not None and not args.calibration_sample:
        validate_single_group_acceptance_manifest(lock)
    if not args.prepare_only and not lock:
        raise ValueError("Missing independent acceptance lock")

    out_dir = Path(args.output)
    if out_dir.exists():
        raise FileExistsError(f"Output directory must be fresh (never overwrite existing artifacts): {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)

    cfg = load_config(args.config)
    lineage = _verify_lineage(cfg, args.lineage)
    sft = lineage["sft"]
    pool_path = Path(args.pool)
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    val_items = pool["validation"]
    reg_items = pool["regression"]
    test_items = pool["test"]
    val_ids = [_item_id(x) for x in val_items]
    reg_ids = [_item_id(x) for x in reg_items]
    test_ids = [_item_id(x) for x in test_items]
    val_paths = [_resolve_manifest_path(x, pool_path) for x in val_items]
    reg_paths = [_resolve_manifest_path(x, pool_path) for x in reg_items]

    recipe = EditRecipe.pilot("joint", updates=1, prompts=1)
    cal_train_ids = set()
    if not args.calibration_sample:
        permitted = {row["id"] for row in pool["train"]} - set(val_ids + reg_ids + test_ids)
        signature = scorer_signature(cfg, "joint", args.agy_version, args.agy_sha256)
        velocity_limits, cal_doc = load_and_verify_calibration(
            args.calibration, recipe=recipe, lora_rank=cfg.lora.rank,
            base_manifest_sha256=cfg.base_manifest_sha256,
            parent_lora_digest=lineage["parent"]["checkpoint"]["lora_digest"],
            parent_lora_file_sha256=lineage["parent"]["sha256"],
            scoring_sha256=signature["signature_sha256"], require_real=True, allowed_train_ids=permitted,
            expected_sha256=lock["calibration"]["velocity_calibration_sha256"] if lock else None,
        )
        cal_train_ids = set(cal_doc["training_pair_ids"])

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
    if agy_sha != args.agy_sha256 or cfg.judge.model_revision != f"{cfg.judge.model}@{args.agy_version}":
        raise ValueError(f"agy binary SHA256 mismatch: expected {args.agy_sha256}, actual {agy_sha}")

    # Load real 7B Qwen-Image-2.1 + locked parent LoRA.
    t_load0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    pipe, base_sha, _, _ = load_pipeline(cfg, "cuda", train_lora=True)
    if cfg.rl.gradient_checkpointing:
        pipe.transformer.enable_gradient_checkpointing()
    load_sec = round(time.perf_counter() - t_load0, 3)
    parent_digest = lora_parameters_digest(pipe.transformer)
    parent_file_sha = _file_sha256(Path(cfg.lora.init_from))
    if (parent_file_sha != lineage["parent"]["sha256"]
            or parent_digest != lineage["parent"]["checkpoint"]["lora_digest"]):
        raise ValueError("Loaded parent differs from locked lineage")

    mpath = Path(selected_item["manifest"])
    mdir = mpath.parent
    cond_manifest_sha = _file_sha256(mpath)
    group, cond_cpu, target_canvas = _load_training_condition(cfg, selected_item, pipe, base_sha)
    source_meta = group["canvas"]["source"]
    source_canvas = native_pad(tuple(source_meta["original_hw"]), center=tuple(source_meta["offset_xy"]) != (0, 0))
    src_path = mdir / group["source"]["path"]
    pose_path = mdir / group["pose"]["path"]
    gt_path = mdir / group["target"]["path"]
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

    with SDPoseWorker(Path(args.sdpose_python), device="cuda") as worker:
        bank, evaluator_meta = load_reward_bank(cfg.models_root, worker)
        gate_lock = build_validation_gate_lock(
            base_manifest_sha256=base_sha,
            sft_baseline_sha256=sft["sha256"],
            parent_lora_file_sha256=parent_file_sha,
            parent_lora_digest=parent_digest,
            validation_20_ids=val_ids,
            regression_4_ids=reg_ids,
            validation_manifest_shas=[_file_sha256(p) for p in val_paths],
            regression_manifest_shas=[_file_sha256(p) for p in reg_paths],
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
        if args.calibration_sample:
            policy = rollout_version(base_sha, parent_digest, 0)
            plan = dict(schema="gemini_calibration_collection_v1", purpose="calibration",
                        production_eligible=False, group_id=pair_id, policy=policy, condition=cond_cpu.condition_sha256,
                        manifest_sha256=cond_manifest_sha, scorer=scorer_sig, validation_lock=gate_lock["lock_sha256"],
                        seed=args.seed, steps=40, candidates=8, optimizer_updates=0)
            if lock is not None and lock != plan:
                raise ValueError("Calibration group differs from approved collection lock")
            write_new(out_dir / "collection_plan.json", plan)
            if args.prepare_only:
                return dict(mode="calibration_prepare_only", external_calls=0, plan=plan)
            condition = _move(cond_cpu, "cuda")
            rows = tuple(sample_candidate(pipe, condition, seed=args.seed+i, steps=40, policy_version=policy,
                                          sde_steps=()) for i in range(8))
            with torch.no_grad():
                scorer(condition, target_canvas, rows)
            ref = seal_scored_group(scorer.receipts[0], purpose="calibration")
            write_new(out_dir / "bank_ref.json", ref)
            return dict(mode="calibration_score_only", bank=ref, billing=billing.summary(), optimizer_updates=0)
        if scorer_sig != signature:
            raise ValueError("Scoring runtime differs from the velocity calibration signature")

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
        acceptance_manifest["validation_gate_sha256"] = gate_lock["lock_sha256"]
        acceptance_manifest["lineage_sha256"] = _file_sha256(args.lineage)
        acceptance_manifest["matrix_sha256"] = canonical_matrix_digest(acceptance_manifest)
        validate_single_group_acceptance_manifest(acceptance_manifest, expected_lock=lock)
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
            old_policy_version=rollout_version(base_sha, parent_digest, 0),
        )

        if args.prepare_only:
            return dict(mode="single_group_prepare_only", external_calls=0, real_rollouts=0, optimizer_updates=0,
                        manifest=str(out_dir / "acceptance_manifest.json"), binding=runtime_binding)
        trainer = EditNFT(
            pipe, recipe,
            base_sha256=base_sha,
            reward_protocol=scorer_sig["signature_sha256"],
            velocity_limits=velocity_limits,
        )
        t_step0 = time.perf_counter()
        def collect(pid, cond, canvas, rows):
            scorer(cond, canvas, rows)
            receipt = scorer.receipts[-1]
            if receipt["group_id"] != pid:
                raise ValueError("Scored an unexpected prompt")
            return seal_scored_group(receipt, purpose="acceptance"), receipt["billing"]["total_tokens"]

        step_receipt = run_nft_batch(
            trainer, {pair_id: (cond_cpu, target_canvas)}, seed=args.seed, signature=scorer_sig,
            ledger=BatchResumeLedger(out_dir / "acceptance.sqlite", scope=acceptance_manifest["matrix_sha256"]),
            collect=collect, purpose="acceptance", audit_gradients=True,
        )
        if step_receipt["rollout_policy_version"] != runtime_binding["old_policy_version"]:
            raise ValueError("Unexpected sampling policy")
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
                ckpt_dir, cfg=isolated_cfg, policy_version=step_receipt["current_policy_version"],
                extra={"production_eligible": False, "acceptance_manifest_sha256": acceptance_manifest["matrix_sha256"]},
            )
            params = list(trainer.state.parameters)
            with torch.no_grad():
                for p in params:
                    p.add_(0.005)
            loaded = trainer.load_checkpoint(ckpt_dir, cfg=isolated_cfg)
            readback_digest = lora_parameters_digest(pipe.transformer)
            if readback_digest != after_digest or ref_digest != parent_digest:
                raise RuntimeError("Checkpoint readback or frozen reference digest mismatch")
            ckpt_report = {
                "path": str(ckpt_dir),
                "lora_safetensors": str(ckpt_dir / "pytorch_lora_weights.safetensors"),
                "lora_file_sha256": ckpt_marker["files"]["pytorch_lora_weights.safetensors"],
                "lora_tensor_digest": readback_digest,
                "commit_sha256": ckpt_marker["commit_sha256"],
                "step": loaded["step"],
                "current_policy_version": loaded["policy_version"],
                "rollout_policy_version": loaded["extra"]["rollout_policy_version"],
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
        del trainer, pipe, params, p, scorer, bank
        gc.collect()
        torch.cuda.empty_cache()

        from src.pose_control.qwen21_semantic_rl.evaluation import run_eval_arms
        arms_eval = [
            ("parent", Path(cfg.lora.init_from), parent_file_sha),
            ("sft", Path(sft["path"]), sft["sha256"]),
            ("arm_d_u01", Path(ckpt_report["lora_safetensors"]), ckpt_report["lora_file_sha256"]),
        ]
        val_report = run_eval_arms(
            isolated_cfg,
            manifests=val_paths,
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
            manifests=reg_paths,
            group_ids=reg_ids,
            arms=arms_eval,
            output=out_dir / "eval_regression_4",
            device="cuda",
            sdpose_python=Path(args.sdpose_python),
            seed=cfg.eval_seed,
            steps=40,
        )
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
    validate_ablation_matrix(manifest, expected_lock=lock, require_formal_budget=lock is not None)
    # Replace only the expensive services. Use the full schedule, guards and disk recovery.
    reports = {}
    path = args.ledger
    for aid, arm in manifest["arms"].items():
        scope = f"test-double:{manifest['matrix_sha256']}:{aid}"
        ledger = BatchResumeLedger(path if aid == "A" else path.with_name(f"{path.name}.{aid}"), scope=scope)

        def collect(pid, step, policy, *, route=arm):
            if pid == args.fail_on_prompt:
                raise UnbilledGroupError(f"simulated_failure:{pid}")
            ref = {"prompt": pid, "update": step, "old": policy, "sampler": route["sampler"],
                   "arm": route["arm_id"], "candidates": route["candidates"]}
            return sha256_json(ref), 128_000, ref

        def apply(entry, recipe, batch, step, *, route=arm):
            if (len(batch) != route["prompts"] or any(
                    row["arm"] != route["arm_id"] or row["update"] != step
                    or row["candidates"] != route["candidates"] or row["sampler"] != route["sampler"]
                    for row in batch)):
                raise ValueError("Mismatched prompt batch")
            return {"accepted": True, "step": step, "route": entry.__qualname__,
                    "objective": recipe.objective if recipe else "spatial_grpo"}

        reports[aid] = run_arm_schedule(
            arm, ledger, prompt_order=[[f"prompt_{i:02d}" for i in range(arm["prompts"])]
                                        for _ in range(arm["updates"])],
            policy_for_step=lambda step: sha256_json([scope, step]),
            collect=collect, apply=apply, validate=lambda step: {"step": step, "stopped": False},
        )
    return {"mode": "formal_orchestrator_test_double", "arms": reports,
            "external_calls": 0, "real_rollouts": 0, "optimizer_updates": 0,
            **{key: sum(r[key] for r in reports.values())
               for key in ("applied_updates", "reused_groups", "collected_groups")}}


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
    p_rep.add_argument("--bank", "--bank-dir", type=Path, required=True)
    p_rep.add_argument("--sha256", "--expected-bank-sha", required=True)
    p_rep.add_argument("--condition-manifest", type=Path, default=None)
    p_rep.add_argument("--shuffle-seed", type=int, default=None)

    p_cal = sub.add_parser("calibrate-limits", help="Training-side 40-position velocity MSE calibration")
    p_cal.add_argument("--config", type=Path, required=True)
    p_cal.add_argument("--pool", type=Path, required=True)
    p_cal.add_argument("--output", type=Path, required=True)
    p_cal.add_argument("--bank-list", type=Path, required=True, help="Ordered JSON array of approved bank_ref entries")
    p_cal.add_argument("--bank-list-sha256", required=True)
    p_cal.add_argument("--arm", choices=list("BCDEF"), help="Formal 8-prompt recipe. Omit for isolated D")
    p_cal.add_argument("--lineage", type=Path, default=DEFAULT_LINEAGE)
    p_cal.add_argument("--agy-version", default="agy-1.5.30")
    p_cal.add_argument("--agy-sha256", default=AGY_SHA256)
    p_cal.add_argument("--exclude-pair-id", action="append", default=[])
    p_cal.add_argument("--p95-multiplier", type=float, default=3.0)
    p_cal.add_argument("--max-multiplier", type=float, default=2.0)

    p_acc = sub.add_parser("single-group-accept", help="Task 4 isolated Arm D single-group acceptance (1x8x4x1)")
    p_acc.add_argument("--allow-single-group-acceptance", action="store_true")
    p_acc.add_argument("--prepare-only", action="store_true", help="Prepare input pins, no sampling or scoring")
    p_acc.add_argument("--lock", type=Path, help="Reviewed acceptance_manifest.json from an independent preparation")
    p_acc.add_argument("--lineage", type=Path, default=DEFAULT_LINEAGE)
    p_acc.add_argument("--calibration-sample", action="store_true", help="Score one training group only, no optimizer")
    p_acc.add_argument("--config", type=Path, required=True)
    p_acc.add_argument("--pool", type=Path, required=True)
    p_acc.add_argument("--calibration", type=Path)
    p_acc.add_argument("--output", type=Path, required=True)
    p_acc.add_argument("--sdpose-python", type=Path, required=True)
    p_acc.add_argument("--agy-bin", type=Path, default=Path.home() / ".local/bin/agy")
    p_acc.add_argument("--agy-version", default="agy-1.5.30")
    p_acc.add_argument("--agy-sha256", default=AGY_SHA256)
    p_acc.add_argument("--staging-root", type=Path, default=None)
    p_acc.add_argument("--use-mihomo-proxy", action="store_true")
    p_acc.add_argument("--pair-id", default=None)
    p_acc.add_argument("--seed", type=int, default=20261226)
    p_acc.add_argument("--run-eval", action="store_true")

    p_for = sub.add_parser("formal-run", help="Formal six-arm orchestrator (blocked unless test-double)")
    _add_common(p_for)
    p_for.add_argument("--allow-formal-training", action="store_true")
    p_for.add_argument("--test-double", action="store_true")
    p_for.add_argument("--ledger", type=Path, required=True, help="Dedicated test ledger path, one file per arm")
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
