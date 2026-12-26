"""Formal Phase-1 DiffusionNFT / Spatial NFT six-arm ablation matrix, locks, and orchestrator.

Fixes and enforces:
1. Canonical digest recomputation on load/resume (excluding `matrix_sha256`) plus verification
   against an independently locked manifest (prevents tamper-and-rehash).
2. Explicit per-arm algorithm, sampler, and switch checks by arm_id (A..F), not only adjacent diffs.
3. Three-way consistency across outer arm spec, inner EditRecipe, and loaded runtime bindings
   (distinguishing parent file SHA, tensor digest, commit marker, rollout Old version, and Current).
4. Separate single-group acceptance manifest (`1x8x4x1`, Arm D only) that cannot overwrite formal 640/arm.
5. Atomic multi-prompt batch orchestration (abort whole batch if any prompt fails; no double-billing on resume).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

from .config import assert_no_secrets, sha256_json
from .edit_nft import EditRecipe


PHASE1_RECOMMENDED = {
    "prompts": 8,
    "candidates": 8,
    "steps": 40,
    "eval_steps": 40,
    "times": 4,
    "time_sampling": "stratified",
    "beta": 1.0,
    "clip": 1.0,
    "lr": 1e-5,
    "lora_rank": 32,
    "old_interval": 1,
    "old_schedule": "linear",
    "reference_weight": 1e-4,
    "updates": 10,
    "resolution_policy": "native_pad_32",
}

ALLOWED_SWEEPS = {
    "prompts": (1, 4, 8, 16, 80),
    "candidates": (8, 16, 24, 48),
    "times": (1, 4, 10, 39),
    "time_sampling": ("stratified", "uniform"),
    "beta": (0.1, 0.5, 1.0),
    "clip": (1.0, 3.0, 5.0),
    "lr": (5e-6, 1e-5, 3e-5),
    "lora_rank": (32, 64),
    "old_interval": (1, 2),
    "old_schedule": ("linear", "verl"),
    "reference_weight": (0.0, 1e-5, 1e-4, 1e-3),
    "updates": (10, 50, 100, 200),
}

FORMAL_SCHEMA = "diffusion_nft_phase1_ablation_v2"
SINGLE_GROUP_SCHEMA = "diffusion_nft_single_group_acceptance_v1"
LEGACY_SCHEMA = "diffusion_nft_phase1_ablation_v1"


@dataclass(frozen=True)
class AblationArmSpec:
    arm_id: str
    name: str
    goal: str
    algorithm: str  # "spatial_grpo" or "edit_nft"
    sampler: str  # "sde" for A, "ode" for B..F
    sde_steps: tuple[int, ...]
    lora_rank: int
    resolution_policy: str
    updates: int
    prompts: int
    candidates: int
    steps: int
    eval_steps: int
    lr: float
    reference_weight: float
    calibration_kind: str  # "kl_by_step" for A, "velocity_mse_by_position" for B..F
    recipe: EditRecipe | None

    @property
    def effective_candidates(self) -> int:
        return self.updates * self.prompts * self.candidates

    @property
    def candidate_time_pairs_per_update(self) -> int:
        times = self.recipe.times if self.recipe is not None else 1
        return self.prompts * self.candidates * times

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "name": self.name,
            "goal": self.goal,
            "algorithm": self.algorithm,
            "sampler": self.sampler,
            "sde_steps": list(self.sde_steps),
            "lora_rank": self.lora_rank,
            "resolution_policy": self.resolution_policy,
            "updates": self.updates,
            "prompts": self.prompts,
            "candidates": self.candidates,
            "steps": self.steps,
            "eval_steps": self.eval_steps,
            "lr": self.lr,
            "reference_weight": self.reference_weight,
            "calibration_kind": self.calibration_kind,
            "effective_candidates": self.effective_candidates,
            "candidate_time_pairs_per_update": self.candidate_time_pairs_per_update,
            "optimizer_steps_per_update": 1,
            "recipe": asdict(self.recipe) if self.recipe is not None else None,
        }


def _check_sha256(value: Any, label: str) -> None:
    if not isinstance(value, str) or len(value) != 64 or set(value) - set("0123456789abcdef"):
        raise ValueError(f"{label} must be a 64-character lowercase hex SHA256")


def canonical_matrix_digest(matrix: Mapping[str, Any]) -> str:
    """Compute canonical SHA256 excluding `matrix_sha256` itself."""
    return sha256_json({k: v for k, v in matrix.items() if k != "matrix_sha256"})


def build_phase1_ablation_matrix(
    *,
    base_manifest_sha256: str,
    parent_lora_sha256: str,
    dataset_sha256: str,
    reward_protocol: str,
    parent_lora_path: str = "",
    parent_lora_tensor_digest: str | None = None,
    parent_commit_sha256: str | None = None,
    parent_stage: str = "semantic_rl_step16",
    validation_sha256: str | None = None,
    regression_sha256: str | None = None,
    test_sha256: str | None = None,
    sample_order_sha256: str | None = None,
    judge_model: str = "gemini-helium-high",
    cli_version: str = "agy-1.6.2",
    cli_sha256: str | None = None,
    judge_protocol: str = "group-face-hand-v1",
    score_mode: str = "expected",
    rank_advantage_weight: float = 0.0,
    global_formula_sha256: str | None = None,
    velocity_calibration_sha256: str | None = None,
    kl_calibration_sha256: str | None = None,
    seed: int = 20261226,
    eval_seed: int = 20261214,
    global_share: float = 0.35,
    lora_rank: int = 32,
    updates: int = 10,
    prompts: int = 8,
    candidates: int = 8,
    times: int = 4,
    beta: float = 1.0,
    clip: float = 1.0,
    lr: float = 1e-5,
    old_interval: int = 1,
    old_schedule: str = "linear",
    reference_weight: float = 1e-4,
) -> dict[str, Any]:
    """Build the locked six-arm (A–F) Phase-1 ablation manifest with full provenance locks."""
    _check_sha256(base_manifest_sha256, "base_manifest_sha256")
    _check_sha256(parent_lora_sha256, "parent_lora_sha256")
    _check_sha256(dataset_sha256, "dataset_sha256")
    for opt_val, opt_name in (
        (parent_lora_tensor_digest, "parent_lora_tensor_digest"),
        (parent_commit_sha256, "parent_commit_sha256"),
        (validation_sha256, "validation_sha256"),
        (regression_sha256, "regression_sha256"),
        (test_sha256, "test_sha256"),
        (sample_order_sha256, "sample_order_sha256"),
        (cli_sha256, "cli_sha256"),
        (global_formula_sha256, "global_formula_sha256"),
        (velocity_calibration_sha256, "velocity_calibration_sha256"),
        (kl_calibration_sha256, "kl_calibration_sha256"),
    ):
        if opt_val is not None:
            _check_sha256(opt_val, opt_name)
    if not isinstance(reward_protocol, str) or not reward_protocol.strip():
        raise ValueError("reward_protocol must be nonempty")
    if lora_rank not in (32, 64):
        raise ValueError("lora_rank must be 32 or 64")
    if not math.isfinite(global_share) or not 0 < global_share < 1:
        raise ValueError("global_share must be in (0, 1)")
    if type(seed) is not int or type(eval_seed) is not int:
        raise ValueError("seed and eval_seed must be integers")

    common_nft = dict(
        updates=updates,
        prompts=prompts,
        candidates=candidates,
        times=times,
        beta=beta,
        clip=clip,
        lr=lr,
        old_interval=old_interval,
        old_schedule=old_schedule,
        reference_weight=reference_weight,
        time_sampling="stratified",
    )
    arms = (
        AblationArmSpec(
            arm_id="A",
            name="A_空间GRPO基线",
            goal="历史算法基线",
            algorithm="spatial_grpo",
            sampler="sde",
            sde_steps=(5, 9, 14),
            lora_rank=lora_rank,
            resolution_policy="native_pad_32",
            updates=updates,
            prompts=prompts,
            candidates=candidates,
            steps=40,
            eval_steps=40,
            lr=lr,
            reference_weight=reference_weight,
            calibration_kind="kl_by_step",
            recipe=None,
        ),
        AblationArmSpec(
            arm_id="B",
            name="B_整图DiffusionNFT",
            goal="标准 NFT 效果",
            algorithm="edit_nft",
            sampler="ode",
            sde_steps=(),
            lora_rank=lora_rank,
            resolution_policy="native_pad_32",
            updates=updates,
            prompts=prompts,
            candidates=candidates,
            steps=40,
            eval_steps=40,
            lr=lr,
            reference_weight=reference_weight,
            calibration_kind="velocity_mse_by_position",
            recipe=EditRecipe.pilot("global", **common_nft),
        ),
        AblationArmSpec(
            arm_id="C",
            name="C_空间SpatialNFT",
            goal="空间奖励贡献",
            algorithm="edit_nft",
            sampler="ode",
            sde_steps=(),
            lora_rank=lora_rank,
            resolution_policy="native_pad_32",
            updates=updates,
            prompts=prompts,
            candidates=candidates,
            steps=40,
            eval_steps=40,
            lr=lr,
            reference_weight=reference_weight,
            calibration_kind="velocity_mse_by_position",
            recipe=EditRecipe.pilot("spatial", **common_nft),
        ),
        AblationArmSpec(
            arm_id="D",
            name="D_全局加空间联合NFT",
            goal="全局与局部联合优化",
            algorithm="edit_nft",
            sampler="ode",
            sde_steps=(),
            lora_rank=lora_rank,
            resolution_policy="native_pad_32",
            updates=updates,
            prompts=prompts,
            candidates=candidates,
            steps=40,
            eval_steps=40,
            lr=lr,
            reference_weight=reference_weight,
            calibration_kind="velocity_mse_by_position",
            recipe=EditRecipe.pilot("joint", global_share=global_share, **common_nft),
        ),
        AblationArmSpec(
            arm_id="E",
            name="E_联合NFT加异常保护",
            goal="严重畸形抑制能力",
            algorithm="edit_nft",
            sampler="ode",
            sde_steps=(),
            lora_rank=lora_rank,
            resolution_policy="native_pad_32",
            updates=updates,
            prompts=prompts,
            candidates=candidates,
            steps=40,
            eval_steps=40,
            lr=lr,
            reference_weight=reference_weight,
            calibration_kind="velocity_mse_by_position",
            recipe=EditRecipe.pilot("joint", global_share=global_share, anomaly_guard=True, **common_nft),
        ),
        AblationArmSpec(
            arm_id="F",
            name="F_联合NFT加分阶段奖励",
            goal="时间信用分配效果",
            algorithm="edit_nft",
            sampler="ode",
            sde_steps=(),
            lora_rank=lora_rank,
            resolution_policy="native_pad_32",
            updates=updates,
            prompts=prompts,
            candidates=candidates,
            steps=40,
            eval_steps=40,
            lr=lr,
            reference_weight=reference_weight,
            calibration_kind="velocity_mse_by_position",
            recipe=EditRecipe.pilot("joint", global_share=global_share, stage_weighting="phase_credit", **common_nft),
        ),
    )
    matrix: dict[str, Any] = {
        "schema": FORMAL_SCHEMA,
        "run_mode": "formal_six_arm",
        "base_manifest_sha256": base_manifest_sha256,
        "parent_lora_sha256": parent_lora_sha256,
        "parent_lora": {
            "path": parent_lora_path,
            "file_sha256": parent_lora_sha256,
            "tensor_digest": parent_lora_tensor_digest,
            "commit_sha256": parent_commit_sha256,
            "stage": parent_stage,
        },
        "dataset_sha256": dataset_sha256,
        "datasets": {
            "train_sha256": dataset_sha256,
            "validation_sha256": validation_sha256,
            "regression_sha256": regression_sha256,
            "test_sha256": test_sha256,
            "sample_order_sha256": sample_order_sha256,
        },
        "reward_protocol": reward_protocol,
        "scoring": {
            "judge_model": judge_model,
            "cli_version": cli_version,
            "cli_sha256": cli_sha256,
            "protocol": judge_protocol,
            "score_mode": score_mode,
            "rank_advantage_weight": rank_advantage_weight,
            "global_formula_sha256": global_formula_sha256,
            "reward_protocol": reward_protocol,
        },
        "calibration": {
            "velocity_calibration_sha256": velocity_calibration_sha256,
            "kl_calibration_sha256": kl_calibration_sha256,
        },
        "seed": seed,
        "eval_seed": eval_seed,
        "sampler_comparison": "full_method_A_sde_kl_vs_NFT_ode_velocity_no_trajectory_reuse",
        "effective_candidates_per_arm": updates * prompts * candidates,
        "total_effective_candidates": 6 * updates * prompts * candidates,
        "arms": {arm.arm_id: arm.to_dict() for arm in arms},
    }
    matrix["matrix_sha256"] = canonical_matrix_digest(matrix)
    validate_ablation_matrix(matrix)
    return matrix


def build_single_group_acceptance_manifest(
    *,
    base_manifest_sha256: str,
    parent_lora_sha256: str,
    parent_lora_path: str,
    parent_lora_tensor_digest: str,
    parent_commit_sha256: str,
    parent_stage: str,
    train_pair_id: str,
    condition_manifest_sha256: str,
    validation_sha256: str,
    regression_sha256: str,
    test_sha256: str,
    reward_protocol: str,
    judge_model: str = "gemini-helium-high",
    cli_version: str = "agy-1.6.2",
    cli_sha256: str,
    global_formula_sha256: str,
    velocity_calibration_sha256: str,
    seed: int = 20261226,
    eval_seed: int = 20261214,
) -> dict[str, Any]:
    """Separately signed manifest for Task 4 single-group Arm D acceptance (`1x8x4x1`)."""
    for val, name in (
        (base_manifest_sha256, "base_manifest_sha256"),
        (parent_lora_sha256, "parent_lora_sha256"),
        (parent_lora_tensor_digest, "parent_lora_tensor_digest"),
        (parent_commit_sha256, "parent_commit_sha256"),
        (condition_manifest_sha256, "condition_manifest_sha256"),
        (validation_sha256, "validation_sha256"),
        (regression_sha256, "regression_sha256"),
        (test_sha256, "test_sha256"),
        (cli_sha256, "cli_sha256"),
        (global_formula_sha256, "global_formula_sha256"),
        (velocity_calibration_sha256, "velocity_calibration_sha256"),
    ):
        _check_sha256(val, name)
    recipe = EditRecipe.pilot(
        "joint", updates=1, prompts=1, candidates=8, times=4,
        beta=1.0, clip=1.0, lr=1e-5, reference_weight=1e-4,
        old_interval=1, old_schedule="linear", global_share=0.35,
        stage_weighting="uniform", anomaly_guard=False,
    )
    arm_d = AblationArmSpec(
        arm_id="D",
        name="D_全局加空间联合NFT_单组验收",
        goal="单组真实 Gemini 评分与一次隔离更新验收",
        algorithm="edit_nft",
        sampler="ode",
        sde_steps=(),
        lora_rank=32,
        resolution_policy="native_pad_32",
        updates=1,
        prompts=1,
        candidates=8,
        steps=40,
        eval_steps=40,
        lr=1e-5,
        reference_weight=1e-4,
        calibration_kind="velocity_mse_by_position",
        recipe=recipe,
    )
    manifest: dict[str, Any] = {
        "schema": SINGLE_GROUP_SCHEMA,
        "run_mode": "single_group_acceptance",
        "production_eligible": False,
        "base_manifest_sha256": base_manifest_sha256,
        "parent_lora": {
            "path": parent_lora_path,
            "file_sha256": parent_lora_sha256,
            "tensor_digest": parent_lora_tensor_digest,
            "commit_sha256": parent_commit_sha256,
            "stage": parent_stage,
        },
        "train_pair_id": train_pair_id,
        "condition_manifest_sha256": condition_manifest_sha256,
        "datasets": {
            "validation_sha256": validation_sha256,
            "regression_sha256": regression_sha256,
            "test_sha256": test_sha256,
        },
        "scoring": {
            "judge_model": judge_model,
            "cli_version": cli_version,
            "cli_sha256": cli_sha256,
            "protocol": "group-face-hand-v1",
            "score_mode": "expected",
            "rank_advantage_weight": 0.0,
            "global_formula_sha256": global_formula_sha256,
            "reward_protocol": reward_protocol,
        },
        "calibration": {
            "velocity_calibration_sha256": velocity_calibration_sha256,
        },
        "seed": seed,
        "eval_seed": eval_seed,
        "arm": arm_d.to_dict(),
    }
    manifest["matrix_sha256"] = canonical_matrix_digest(manifest)
    validate_single_group_acceptance_manifest(manifest)
    return manifest


def validate_single_group_acceptance_manifest(
    manifest: Mapping[str, Any],
    *,
    expected_lock: Mapping[str, Any] | None = None,
    expected_matrix_sha256: str | None = None,
) -> dict[str, Any]:
    if manifest.get("schema") != SINGLE_GROUP_SCHEMA or manifest.get("run_mode") != "single_group_acceptance":
        raise ValueError("Expected single-group acceptance manifest schema")
    if manifest.get("production_eligible") is not False:
        raise ValueError("Single-group acceptance weights cannot be marked production_eligible")
    stored = manifest.get("matrix_sha256")
    computed = canonical_matrix_digest(manifest)
    if stored != computed:
        raise ValueError(f"Single-group manifest SHA256 mismatch: stored={stored}, computed={computed}")
    if expected_matrix_sha256 is not None and computed != expected_matrix_sha256:
        raise ValueError("Single-group manifest SHA256 differs from independently locked digest")
    if expected_lock is not None:
        _verify_against_lock(manifest, expected_lock, is_single_group=True)

    arm = manifest.get("arm")
    if not isinstance(arm, Mapping) or arm.get("arm_id") != "D" or arm.get("algorithm") != "edit_nft":
        raise ValueError("Single-group acceptance is restricted to Arm D (edit_nft)")
    recipe = arm.get("recipe")
    if not isinstance(recipe, Mapping):
        raise ValueError("Single-group acceptance Arm D requires an EditRecipe")
    _verify_outer_inner_consistency(arm, recipe)
    parsed = EditRecipe(**recipe)
    if (parsed.updates, parsed.prompts, parsed.candidates, parsed.steps, parsed.times) != (1, 1, 8, 40, 4):
        raise ValueError("Single-group acceptance must be locked to 1x8x4x1 (40 steps)")
    if (parsed.objective != "joint" or parsed.time_sampling != "stratified"
            or parsed.anomaly_guard is not False or parsed.stage_weighting != "uniform"
            or not math.isclose(parsed.global_share, 0.35, rel_tol=0, abs_tol=1e-9)
            or parsed.beta != 1.0 or parsed.clip != 1.0 or parsed.lr != 1e-5
            or arm.get("lora_rank") != 32):
        raise ValueError("Single-group acceptance Arm D parameters violated locked acceptance contract")
    return {"schema": SINGLE_GROUP_SCHEMA, "matrix_sha256": computed, "arm": "D"}


def _recipe_diff(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    keys = sorted(set(a) | set(b))
    return {k: (a.get(k), b.get(k)) for k in keys if a.get(k) != b.get(k)}


def _verify_outer_inner_consistency(arm: Mapping[str, Any], recipe: Mapping[str, Any]) -> None:
    for field in ("updates", "prompts", "candidates", "steps", "lr", "reference_weight"):
        if arm.get(field) != recipe.get(field):
            raise ValueError(
                f"Arm {arm.get('arm_id')} outer/inner mismatch on {field!r}: "
                f"outer={arm.get(field)!r} != recipe={recipe.get(field)!r}"
            )
    if arm.get("steps") != 40 or arm.get("eval_steps", 40) != 40:
        raise ValueError(f"Arm {arm.get('arm_id')} must use 40 denoising & evaluation steps")
    if arm.get("resolution_policy") != "native_pad_32":
        raise ValueError(f"Arm {arm.get('arm_id')} must use native_pad_32 resolution policy")
    expected_eff = arm["updates"] * arm["prompts"] * arm["candidates"]
    if arm.get("effective_candidates") != expected_eff:
        raise ValueError(
            f"Arm {arm.get('arm_id')} effective_candidates={arm.get('effective_candidates')} != {expected_eff}"
        )
    expected_pairs = arm["prompts"] * arm["candidates"] * recipe["times"]
    if "candidate_time_pairs_per_update" in arm and arm["candidate_time_pairs_per_update"] != expected_pairs:
        raise ValueError(
            f"Arm {arm.get('arm_id')} candidate_time_pairs_per_update={arm['candidate_time_pairs_per_update']} != {expected_pairs}"
        )
    if arm.get("optimizer_steps_per_update", 1) != 1:
        raise ValueError(f"Arm {arm.get('arm_id')} must commit exactly one optimizer update per batch")


def _verify_against_lock(
    manifest: Mapping[str, Any],
    lock: Mapping[str, Any],
    *,
    is_single_group: bool = False,
) -> None:
    """Compare loaded manifest against an independently stored lock (defeats tamper+rehash)."""
    lock_keys = (
        ("base_manifest_sha256", "parent_lora", "datasets", "scoring", "calibration", "seed", "eval_seed", "matrix_sha256")
        if is_single_group else
        ("base_manifest_sha256", "parent_lora_sha256", "parent_lora", "dataset_sha256",
         "datasets", "reward_protocol", "scoring", "calibration", "seed", "eval_seed", "matrix_sha256")
    )
    for key in lock_keys:
        if key in lock and manifest.get(key) != lock[key]:
            raise ValueError(f"Manifest field {key!r} differs from independent lock")


def validate_ablation_matrix(
    matrix: Mapping[str, Any],
    *,
    expected_lock: Mapping[str, Any] | None = None,
    expected_matrix_sha256: str | None = None,
    require_formal_budget: bool = False,
) -> dict[str, list[str]]:
    """Verify canonical digest, independent lock, per-arm identity/switches, 3-way consistency, and single-variable deltas."""
    schema = matrix.get("schema")
    if schema not in (FORMAL_SCHEMA, LEGACY_SCHEMA):
        raise ValueError(f"Unsupported ablation matrix schema: {schema!r}")
    if matrix.get("run_mode", "formal_six_arm") != "formal_six_arm":
        raise ValueError("Six-arm validator rejects non-formal manifests (use validate_single_group_acceptance_manifest)")

    _check_sha256(matrix.get("base_manifest_sha256"), "base_manifest_sha256")
    _check_sha256(matrix.get("parent_lora_sha256"), "parent_lora_sha256")
    _check_sha256(matrix.get("dataset_sha256"), "dataset_sha256")
    if isinstance(matrix.get("parent_lora"), Mapping):
        if matrix["parent_lora"].get("file_sha256") != matrix["parent_lora_sha256"]:
            raise ValueError("parent_lora.file_sha256 differs from parent_lora_sha256")
    if isinstance(matrix.get("datasets"), Mapping):
        if matrix["datasets"].get("train_sha256") != matrix["dataset_sha256"]:
            raise ValueError("datasets.train_sha256 differs from dataset_sha256")

    if "matrix_sha256" in matrix:
        computed = canonical_matrix_digest(matrix)
        if matrix["matrix_sha256"] != computed:
            raise ValueError(f"Ablation matrix SHA256 mismatch: stored={matrix['matrix_sha256']}, computed={computed}")
        if expected_matrix_sha256 is not None and computed != expected_matrix_sha256:
            raise ValueError("Ablation matrix SHA256 differs from independently locked digest")
    elif expected_matrix_sha256 is not None:
        raise ValueError("Missing matrix_sha256 on manifest when expected_matrix_sha256 is required")

    if expected_lock is not None:
        _verify_against_lock(matrix, expected_lock, is_single_group=False)

    arms = matrix.get("arms")
    if not isinstance(arms, Mapping) or tuple(arms.keys()) != ("A", "B", "C", "D", "E", "F"):
        raise ValueError("Ablation matrix must contain arms A, B, C, D, E, F in order")

    budgets = {arm["effective_candidates"] for arm in arms.values()}
    if len(budgets) != 1:
        raise ValueError(f"All arms must share one effective candidate budget, got {budgets}")
    budget = next(iter(budgets))
    if matrix.get("effective_candidates_per_arm") != budget or matrix.get("total_effective_candidates") != 6 * budget:
        raise ValueError("Top-level effective candidate totals disagree with per-arm budgets")
    if require_formal_budget and budget != 640:
        raise ValueError(f"Formal Phase-1 budget must be 640 candidates/arm (3,840 total), got {budget}")

    shared_keys = ("lora_rank", "resolution_policy", "updates", "prompts", "candidates", "steps", "lr", "reference_weight")
    ref_arm = arms["A"]
    for aid, arm in arms.items():
        if arm.get("arm_id") != aid:
            raise ValueError(f"Arm key {aid!r} disagrees with arm_id {arm.get('arm_id')!r}")
        for k in shared_keys:
            if arm.get(k) != ref_arm.get(k):
                raise ValueError(f"Arm {aid} differs from A on locked field {k}: {arm.get(k)} != {ref_arm.get(k)}")

    # Explicit per-arm algorithm, sampler, and switch checks by arm_id (never rely only on diff keys!).
    arm_a = arms["A"]
    if arm_a.get("algorithm") != "spatial_grpo" or arm_a.get("recipe") is not None:
        raise ValueError("Arm A must be spatial_grpo with recipe=None")
    if schema == FORMAL_SCHEMA:
        if arm_a.get("sampler") != "sde" or not arm_a.get("sde_steps") or arm_a.get("calibration_kind") != "kl_by_step":
            raise ValueError("Arm A must use SDE sampler with independent KL calibration")

    expected_nft_specs = {
        "B": ("global", False, "uniform", False),
        "C": ("spatial", False, "uniform", False),
        "D": ("joint", False, "uniform", True),
        "E": ("joint", True, "uniform", True),
        "F": ("joint", False, "phase_credit", True),
    }
    for aid, (exp_obj, exp_guard, exp_stage, need_share) in expected_nft_specs.items():
        arm = arms[aid]
        if arm.get("algorithm") != "edit_nft":
            raise ValueError(f"Arm {aid} must use algorithm='edit_nft', got {arm.get('algorithm')!r}")
        if schema == FORMAL_SCHEMA:
            if arm.get("sampler") != "ode" or arm.get("sde_steps") or arm.get("calibration_kind") != "velocity_mse_by_position":
                raise ValueError(f"Arm {aid} must use pure ODE sampler with velocity MSE calibration")
        recipe = arm.get("recipe")
        if not isinstance(recipe, Mapping):
            raise ValueError(f"Arm {aid} requires a valid EditRecipe mapping")
        if type(recipe.get("anomaly_guard")) is not bool:
            raise ValueError(f"Arm {aid} recipe.anomaly_guard must be strict bool, got {recipe.get('anomaly_guard')!r}")
        _verify_outer_inner_consistency(arm, recipe)
        parsed = EditRecipe(**recipe)
        if parsed.objective != exp_obj:
            raise ValueError(f"Arm {aid} must have objective={exp_obj!r}, got {parsed.objective!r}")
        if parsed.anomaly_guard is not exp_guard:
            raise ValueError(f"Arm {aid} must have anomaly_guard={exp_guard!r}, got {parsed.anomaly_guard!r}")
        if exp_stage == "phase_credit":
            if parsed.stage_weighting == "uniform":
                raise ValueError(f"Arm {aid} must enable non-uniform stage_weighting")
        elif parsed.stage_weighting != exp_stage:
            raise ValueError(f"Arm {aid} must have stage_weighting={exp_stage!r}, got {parsed.stage_weighting!r}")
        if need_share and not 0.0 < parsed.global_share < 1.0:
            raise ValueError(f"Arm {aid} requires 0 < global_share < 1")
        if not need_share and parsed.global_share != 0.0:
            raise ValueError(f"Arm {aid} requires global_share == 0.0")

    expected_deltas = {
        "B_vs_C": {"objective"},
        "C_vs_D": {"objective", "global_share"},
        "D_vs_E": {"anomaly_guard"},
        "D_vs_F": {"stage_weighting"},
    }
    observed: dict[str, list[str]] = {}
    for pair, allowed in expected_deltas.items():
        left, right = pair.split("_vs_")
        diff = _recipe_diff(arms[left]["recipe"], arms[right]["recipe"])
        if set(diff) != allowed:
            raise ValueError(f"Controlled pair {pair} must change only {sorted(allowed)}, got {sorted(diff)}")
        observed[pair] = sorted(diff)
    return observed


def verify_runtime_binding(
    manifest: Mapping[str, Any],
    *,
    arm_id: str,
    loaded_base_sha: str,
    loaded_parent_file_sha: str,
    loaded_parent_tensor_digest: str,
    loaded_lora_rank: int,
    scoring_signature: Mapping[str, Any],
    calibration_sha256: str,
    old_policy_version: str,
    current_lora_digest: str | None = None,
) -> dict[str, Any]:
    """Enforce outer manifest ↔ inner recipe ↔ actual loaded runtime binding (incl. resume)."""
    if loaded_base_sha != manifest["base_manifest_sha256"]:
        raise ValueError("Loaded base manifest SHA256 differs from locked manifest")
    parent_info = manifest.get("parent_lora") or {}
    expected_file_sha = parent_info.get("file_sha256", manifest.get("parent_lora_sha256"))
    if loaded_parent_file_sha != expected_file_sha:
        raise ValueError("Loaded parent LoRA file SHA256 differs from locked manifest")
    expected_tensor = parent_info.get("tensor_digest")
    if expected_tensor is not None and loaded_parent_tensor_digest != expected_tensor:
        raise ValueError("Loaded parent LoRA tensor digest differs from locked manifest")

    arm = manifest["arm"] if manifest.get("schema") == SINGLE_GROUP_SCHEMA else manifest["arms"][arm_id]
    if loaded_lora_rank != arm["lora_rank"]:
        raise ValueError(f"Loaded LoRA rank {loaded_lora_rank} differs from locked arm rank {arm['lora_rank']}")

    locked_scoring = manifest.get("scoring") or {}
    for key in ("judge_model", "cli_version", "cli_sha256", "protocol", "score_mode", "rank_advantage_weight"):
        locked_val = locked_scoring.get(key)
        actual_key = "model" if key == "judge_model" else key
        actual_val = scoring_signature.get(actual_key, scoring_signature.get(key))
        if locked_val is not None and actual_val != locked_val:
            raise ValueError(f"Runtime scoring {key!r} differs from locked manifest: {actual_val!r} != {locked_val!r}")

    locked_cal = manifest.get("calibration") or {}
    cal_field = "kl_calibration_sha256" if arm.get("calibration_kind") == "kl_by_step" else "velocity_calibration_sha256"
    expected_cal = locked_cal.get(cal_field)
    if expected_cal is not None and calibration_sha256 != expected_cal:
        raise ValueError(f"Runtime {cal_field} differs from locked manifest")
    if not old_policy_version or not isinstance(old_policy_version, str):
        raise ValueError("Nonempty old_policy_version required for rollout binding")

    return {
        "arm_id": arm_id,
        "base_manifest_sha256": loaded_base_sha,
        "parent_lora_file_sha256": loaded_parent_file_sha,
        "parent_lora_tensor_digest": loaded_parent_tensor_digest,
        "parent_commit_sha256": parent_info.get("commit_sha256"),
        "old_policy_version": old_policy_version,
        "current_lora_digest": current_lora_digest or loaded_parent_tensor_digest,
        "calibration_sha256": calibration_sha256,
        "scoring_signature_sha256": scoring_signature.get("signature_sha256"),
    }


class BatchResumeLedger:
    """Persistent atomic ledger preventing duplicate billing or bank re-consumption on resume."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.state = self._load() if self.path.is_file() else {
            "schema": "nft_orchestrator_ledger_v1",
            "completed_updates": 0,
            "consumed_banks": {},  # bank_key -> update_index
            "billed_groups": {},   # group_key -> tokens
            "aborted_batches": [],
        }

    def _load(self) -> dict[str, Any]:
        data = json.loads(self.path.read_text(encoding="utf-8"))
        stored = data.pop("ledger_sha256", None)
        if stored != sha256_json(data):
            raise ValueError("Orchestrator ledger SHA256 mismatch")
        return data

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {**self.state, "ledger_sha256": sha256_json(self.state)}
        assert_no_secrets(payload, context="nft_orchestrator_ledger")
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def has_billed(self, group_key: str) -> bool:
        return group_key in self.state["billed_groups"]

    def is_bank_consumed(self, bank_key: str) -> bool:
        return bank_key in self.state["consumed_banks"]

    def record_billed(self, group_key: str, tokens: int) -> None:
        if group_key in self.state["billed_groups"]:
            raise RuntimeError(f"Duplicate billing blocked for group {group_key!r}")
        self.state["billed_groups"][group_key] = int(tokens)
        self.save()

    def record_update_commit(self, update_index: int, bank_keys: Sequence[str]) -> None:
        for bk in bank_keys:
            if bk in self.state["consumed_banks"]:
                raise RuntimeError(f"Duplicate bank consumption blocked for {bk!r}")
        for bk in bank_keys:
            self.state["consumed_banks"][bk] = int(update_index)
        self.state["completed_updates"] = int(update_index)
        self.save()

    def record_abort(self, update_index: int, reason: str, partial_groups: int) -> None:
        self.state["aborted_batches"].append({
            "update_index": int(update_index),
            "reason": str(reason),
            "partial_groups_completed": int(partial_groups),
        })
        self.save()


def execute_atomic_batch(
    *,
    update_index: int,
    prompt_ids: Sequence[str],
    ledger: BatchResumeLedger,
    collect_and_score_fn: Callable[[str], tuple[str, int, Any]],
    apply_update_fn: Callable[[list[Any]], dict[str, Any]],
    cached_results: Mapping[str, tuple[str, Any]] | None = None,
) -> dict[str, Any]:
    """Collect all prompt groups atomically before applying ONE optimizer step.

    If the last (or any) prompt group fails, aborts immediately without calling
    `apply_update_fn` on the earlier groups. On resume, reuses already-billed cached
    groups without re-billing and blocks re-consuming banks already committed to an update.
    """
    collected: list[Any] = []
    bank_keys: list[str] = []
    cache = dict(cached_results or {})
    for idx, pid in enumerate(prompt_ids):
        group_key = f"U{update_index:02d}:{pid}"
        try:
            if ledger.has_billed(group_key):
                if group_key not in cache:
                    raise RuntimeError(f"Group {group_key} was previously billed but cached bank payload is missing")
                bank_key, payload = cache[group_key]
            else:
                bank_key, tokens, payload = collect_and_score_fn(pid)
                ledger.record_billed(group_key, tokens)
            if ledger.is_bank_consumed(bank_key):
                raise RuntimeError(f"Bank {bank_key!r} was already consumed by a previous update")
            bank_keys.append(bank_key)
            collected.append(payload)
        except Exception as exc:
            ledger.record_abort(update_index, str(exc), idx)
            raise
    if len(collected) != len(prompt_ids):
        raise RuntimeError("Incomplete prompt batch")
    receipt = apply_update_fn(collected)
    if receipt.get("accepted"):
        ledger.record_update_commit(update_index, bank_keys)
    return receipt
