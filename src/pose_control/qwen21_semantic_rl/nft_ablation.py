"""Formal Phase-1 DiffusionNFT / Spatial NFT six-arm ablation matrix and single-variable validator.

Locks parent LoRA SHA256, base manifest SHA256, dataset SHA256, reward protocol,
and per-arm effective candidate budget (8 prompts x 8 candidates x 10 updates = 640,
3,840 across all six arms) so every controlled pair isolates exactly one variable.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

from .config import sha256_json
from .edit_nft import EditRecipe


PHASE1_RECOMMENDED = {
    "prompts": 8,
    "candidates": 8,
    "steps": 40,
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


@dataclass(frozen=True)
class AblationArmSpec:
    arm_id: str
    name: str
    goal: str
    algorithm: str  # "spatial_grpo" or "edit_nft"
    lora_rank: int
    resolution_policy: str
    updates: int
    prompts: int
    candidates: int
    steps: int
    lr: float
    reference_weight: float
    recipe: EditRecipe | None

    @property
    def effective_candidates(self) -> int:
        return self.updates * self.prompts * self.candidates

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "name": self.name,
            "goal": self.goal,
            "algorithm": self.algorithm,
            "lora_rank": self.lora_rank,
            "resolution_policy": self.resolution_policy,
            "updates": self.updates,
            "prompts": self.prompts,
            "candidates": self.candidates,
            "steps": self.steps,
            "lr": self.lr,
            "reference_weight": self.reference_weight,
            "effective_candidates": self.effective_candidates,
            "recipe": asdict(self.recipe) if self.recipe is not None else None,
        }


def _check_sha256(value: str, label: str) -> None:
    if not isinstance(value, str) or len(value) != 64 or set(value) - set("0123456789abcdef"):
        raise ValueError(f"{label} must be a 64-character lowercase hex SHA256")


def build_phase1_ablation_matrix(
    *,
    base_manifest_sha256: str,
    parent_lora_sha256: str,
    dataset_sha256: str,
    reward_protocol: str,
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
    """Build the locked six-arm (A–F) Phase-1 ablation manifest."""
    _check_sha256(base_manifest_sha256, "base_manifest_sha256")
    _check_sha256(parent_lora_sha256, "parent_lora_sha256")
    _check_sha256(dataset_sha256, "dataset_sha256")
    if not isinstance(reward_protocol, str) or not reward_protocol.strip():
        raise ValueError("reward_protocol must be nonempty")
    if lora_rank not in (32, 64):
        raise ValueError("lora_rank must be 32 or 64")
    if not math.isfinite(global_share) or not 0 < global_share < 1:
        raise ValueError("global_share must be in (0, 1)")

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
            lora_rank=lora_rank,
            resolution_policy="native_pad_32",
            updates=updates,
            prompts=prompts,
            candidates=candidates,
            steps=40,
            lr=lr,
            reference_weight=reference_weight,
            recipe=None,
        ),
        AblationArmSpec(
            arm_id="B",
            name="B_整图DiffusionNFT",
            goal="标准 NFT 效果",
            algorithm="edit_nft",
            lora_rank=lora_rank,
            resolution_policy="native_pad_32",
            updates=updates,
            prompts=prompts,
            candidates=candidates,
            steps=40,
            lr=lr,
            reference_weight=reference_weight,
            recipe=EditRecipe.pilot("global", **common_nft),
        ),
        AblationArmSpec(
            arm_id="C",
            name="C_空间SpatialNFT",
            goal="空间奖励贡献",
            algorithm="edit_nft",
            lora_rank=lora_rank,
            resolution_policy="native_pad_32",
            updates=updates,
            prompts=prompts,
            candidates=candidates,
            steps=40,
            lr=lr,
            reference_weight=reference_weight,
            recipe=EditRecipe.pilot("spatial", **common_nft),
        ),
        AblationArmSpec(
            arm_id="D",
            name="D_全局加空间联合NFT",
            goal="全局与局部联合优化",
            algorithm="edit_nft",
            lora_rank=lora_rank,
            resolution_policy="native_pad_32",
            updates=updates,
            prompts=prompts,
            candidates=candidates,
            steps=40,
            lr=lr,
            reference_weight=reference_weight,
            recipe=EditRecipe.pilot("joint", global_share=global_share, **common_nft),
        ),
        AblationArmSpec(
            arm_id="E",
            name="E_联合NFT加异常保护",
            goal="严重畸形抑制能力",
            algorithm="edit_nft",
            lora_rank=lora_rank,
            resolution_policy="native_pad_32",
            updates=updates,
            prompts=prompts,
            candidates=candidates,
            steps=40,
            lr=lr,
            reference_weight=reference_weight,
            recipe=EditRecipe.pilot("joint", global_share=global_share, anomaly_guard=True, **common_nft),
        ),
        AblationArmSpec(
            arm_id="F",
            name="F_联合NFT加分阶段奖励",
            goal="时间信用分配效果",
            algorithm="edit_nft",
            lora_rank=lora_rank,
            resolution_policy="native_pad_32",
            updates=updates,
            prompts=prompts,
            candidates=candidates,
            steps=40,
            lr=lr,
            reference_weight=reference_weight,
            recipe=EditRecipe.pilot("joint", global_share=global_share, stage_weighting="phase_credit", **common_nft),
        ),
    )
    matrix = {
        "schema": "diffusion_nft_phase1_ablation_v1",
        "base_manifest_sha256": base_manifest_sha256,
        "parent_lora_sha256": parent_lora_sha256,
        "dataset_sha256": dataset_sha256,
        "reward_protocol": reward_protocol,
        "effective_candidates_per_arm": updates * prompts * candidates,
        "total_effective_candidates": 6 * updates * prompts * candidates,
        "arms": {arm.arm_id: arm.to_dict() for arm in arms},
    }
    validate_ablation_matrix(matrix)
    matrix["matrix_sha256"] = sha256_json(matrix)
    return matrix


def _recipe_diff(a: dict[str, Any], b: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    keys = sorted(set(a) | set(b))
    return {k: (a.get(k), b.get(k)) for k in keys if a.get(k) != b.get(k)}


def validate_ablation_matrix(matrix: dict[str, Any]) -> dict[str, list[str]]:
    """Enforce identical parent/data/budget and single-variable deltas across A–F."""
    arms = matrix.get("arms")
    if not isinstance(arms, dict) or tuple(arms.keys()) != ("A", "B", "C", "D", "E", "F"):
        raise ValueError("Ablation matrix must contain arms A, B, C, D, E, F in order")
    budgets = {arm["effective_candidates"] for arm in arms.values()}
    if len(budgets) != 1:
        raise ValueError(f"All arms must share one effective candidate budget, got {budgets}")
    shared_keys = ("lora_rank", "resolution_policy", "updates", "prompts", "candidates", "steps", "lr", "reference_weight")
    ref_arm = arms["A"]
    for aid, arm in arms.items():
        for k in shared_keys:
            if arm[k] != ref_arm[k]:
                raise ValueError(f"Arm {aid} differs from A on locked field {k}: {arm[k]} != {ref_arm[k]}")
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
