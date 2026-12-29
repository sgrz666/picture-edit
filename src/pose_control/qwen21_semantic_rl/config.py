"""Configuration loading, validation, secret-free serialization, and run signatures."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

import yaml

from src.pose_control.rl_schedule import DENOISING_STEPS, EARLY_SDE, window_indices


_KEY_PATTERN = re.compile(r"(?<![A-Za-z0-9_-])sk-[A-Za-z0-9_-]{8,}")


def _contains_secret(obj: Any) -> bool:
    if isinstance(obj, str):
        return _KEY_PATTERN.search(obj) is not None
    if isinstance(obj, dict):
        return any(_contains_secret(k) or _contains_secret(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return any(_contains_secret(v) for v in obj)
    return False


def assert_no_secrets(obj: Any, *, context: str = "payload") -> None:
    if _contains_secret(obj):
        raise ValueError(f"Refusing to serialize potential API key in {context}")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj: Any) -> str:
    assert_no_secrets(obj, context="sha256_json")
    encoded = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(encoded)


def claim_directory(path: str | Path) -> Path:
    """Create a run directory, or accept an empty one that a stage runner reserved in advance."""
    path = Path(path)
    if path.exists():
        if not path.is_dir() or any(path.iterdir()):
            raise FileExistsError(f"Refusing to write into a used directory: {path}")
        return path
    path.mkdir(parents=True)
    return path


@dataclass
class LoRAConfigSpec:
    rank: int = 32
    alpha: int = 32
    dropout: float = 0.0
    target_modules: list[str] = field(
        default_factory=lambda: [
            "attn.to_q",
            "attn.to_k",
            "attn.to_v",
            "attn.to_out.0",
            "img_mlp.proj",
            "img_mlp.gate_layer",
            "img_mlp.out",
        ]
    )
    include_text_stream: bool = False
    init_from: str | None = None
    init_sha256: str | None = None
    adapter_name: str = "semantic_rl"


@dataclass
class RLConfigSpec:
    lr: float = 1e-5
    weight_decay: float = 0.0
    group_size: int = 8
    groups_per_update: int = 2
    steps: int = DENOISING_STEPS
    eval_steps: int = DENOISING_STEPS
    sde_steps: list[int] = field(default_factory=lambda: list(EARLY_SDE))
    sde_mode: str = "cycle"  # cycle | multi
    noise_level: float = 0.7
    clip: float = 1e-3
    beta_kl: float = 1e-3
    replay_epochs: int = 2
    max_grad: float = 1.0
    precision: str = "bf16"
    resolution: int = 512
    gradient_checkpointing: bool = True
    save_every: int = 5
    replay_tolerance: float = 1e-4
    region_objective: str = "region_proxy"  # region_proxy | spatialflow_paper
    lambda_region: float = 1.0
    lambda_global: float = 0.5
    global_weights: dict[str, float] = field(default_factory=lambda: {
        "pose": 0.36, "identity": 0.32, "background": 0.12, "overall": 0.15, "person_count": 0.05,
    })
    spatialflow_beta: float = 0.7
    spatialflow_tau: float = 1e-2
    spatialflow_alpha_max: float = 0.5
    spatialflow_warmup_steps: int = 500
    save_all_step_latents: bool = False
    gradient_diagnostics: bool = False
    localize_rewards: bool = True
    post_update_samples: int = 0  # per group
    sde_window: str | None = None
    severe_mix: str = "clip"
    masked_min_valid: int | None = None
    trust_limits: dict | None = None
    require_hand_signal: bool = False
    severe_candidate_gate: bool = False
    count_penalty_floor: float | None = None
    preserve_local_direction: bool = False
    face_identity_fallback: bool = False
    hand_gesture_fallback: bool = False
    neutralize_overlap: bool = False
    two_image_prompt: bool = False
    dual_prompt_version: str | None = None
    endpoint_weight: float = 0.
    shuffle_pool: bool = False
    max_skipped_batches: int = 0
    require_visibility_review: bool = False
    category_weights: dict[str, float] | None = None
    pose_oks_target: float | None = None


@dataclass
class JudgeBudgetSpec:
    max_total_tokens: int = 30_000_000
    max_cost_cny: float = 150.0


@dataclass
class GroupRewardConfigSpec:
    face_hand: bool = False
    protocol: str = "group-semantic-reward-v1"
    workspace_isolation: bool = True
    fresh_session: bool = True
    randomize_candidate_ids: bool = True
    order_mode: str = "random"  # original | reversed | random
    require_all_images: bool = True
    allow_roi_recheck: bool = False
    max_roi_reads: int | None = None
    repair_scores: bool = False
    validate_tool_events: bool = True
    require_evidence: bool = True
    require_bbox: bool = True
    allow_null_bbox: bool = True
    require_score_distribution: bool = True
    probability_unit: str = "percent"
    require_overall_ranking: bool = True
    require_regional_rankings: bool = True
    allow_ties: bool = True
    score_mode: str = "expected"  # integer | expected | rank | expected_rank
    rank_advantage_weight: float = 0.0
    strict_anatomy_gate: bool = True
    enable_overall_rank_reward: bool = False
    use_sandbox: bool = True


@dataclass
class JudgeConfigSpec:
    backend: str = "gemini_cli"
    model: str = "gemini-helium-high"
    model_revision: str | None = None
    base_url: str = ""
    local_model_path: str | None = None
    hand_attributes: bool = False
    evaluation_mode: str = "per_candidate"  # per_candidate | group_workspace
    group_size: int | None = None
    group_reward: GroupRewardConfigSpec = field(default_factory=GroupRewardConfigSpec)
    input_mode: int = 3  # 1: gen only, 2: gen+crops, 3: src+pose+gen+crops, 4: +interaction_ref
    concurrency: int = 1
    rpm: int = 60
    timeout_s: float = 900.0
    connect_timeout_s: float | None = None
    max_retries: int = 5
    schema_retries: int = 2
    temperature: float = 0.0
    max_tokens: int = 3072
    logprobs: bool = False
    top_logprobs: int = 5
    reasoning_effort: str = "high"
    use_json_schema: bool = True
    input_cny_per_million: float | None = None
    cached_input_cny_per_million: float | None = None
    output_cny_per_million: float | None = None
    crop_margin: float = 0.25
    cache_root: str = "/data/shangguanrz/pic-edit-experiments/semantic-feedback-flow-rl/judge-cache"
    allowed_upload_classes: list[str] | None = None
    # Paid HTTP receipts go under receipt_root; repeats re-score candidates with a clearly low region score.
    receipt_root: str | None = None
    repeat_count: int = 1
    repeat_max_score: int = 2
    repeat_max_candidates: int = 4
    budget: JudgeBudgetSpec = field(default_factory=JudgeBudgetSpec)
    on_invalid_policy: str = "skip_region"  # skip_region | skip_group | retry_error


@dataclass
class RegionConfigSpec:
    min_valid: int = 4
    std_floor: float = 0.05
    min_confidence: float = 0.5
    dilate: float = 0.15
    soft_sigma_px: float = 8.0
    min_hand_joints: int = 8
    min_hand_diagonal_px: float = 24.0
    min_face_joints: int = 3
    interaction_proximity_ratio: float = 0.08
    bbox_iou_threshold: float = 0.10
    bbox_prior_expand: float = 1.5
    credit_protocol: str = "legacy"  # legacy | separated | localized_body
    visibility_policy: str = "review"  # review | historical_zero
    calibration_path: str | None = None
    calibration_sha256: str | None = None
    calibration_authority: str = "human"  # human | gemini_adjudicator
    count_dispute_policy: str = "legacy"  # legacy | duplicate_box_review_v1 | duplicate_box_review_v2
    reservation_policy: str = "legacy"  # legacy | pre_eligibility_union_v1


@dataclass
class CorrectionConfigSpec:
    mode: str = "image_conditioned"  # prompt_only | image_conditioned | mask_guided
    max_rounds: int = 1
    min_target_score_gain: float = 0.75
    max_overall_drop: float = 0.25
    min_confidence: float = 0.6
    max_pose_oks_drop: float = 0.03
    max_id_cos_drop: float = 0.03
    max_bg_drop: float = 0.03


@dataclass
class SFTConfigSpec:
    mode: str = "feedback_free"  # feedback_conditioned | feedback_free
    weighting: str = "region_balanced_v1"  # uniform | pixel_weight | region_balanced_v1 | error_adaptive
    lr: float = 1e-5
    weight_decay: float = 0.0
    max_grad: float = 1.0
    region_weights: dict[str, float] = field(
        default_factory=lambda: {
            "global": 0.10,
            "hands": 0.35,
            "face": 0.20,
            "body": 0.25,
            "background": 0.10,
        }
    )


@dataclass
class DistillConfigSpec:
    mode: str = "offline"  # offline | on_policy
    error_alpha: float = 2.0
    require_teacher_evidence: bool = True
    teacher_update_mode: str = "frozen"  # frozen | ema | periodic
    ema_decay: float = 0.999
    periodic_update_steps: int = 50
    lr: float = 1e-5
    max_grad: float = 1.0


@dataclass
class JointConfigSpec:
    schedule: str = "alternating"  # alternating | summed
    cycle: list[str] = field(default_factory=lambda: ["rl", "sft", "distill"])
    lambda_rl: float = 1.0
    lambda_distill: float = 0.5
    lambda_sft: float = 0.25
    beta_kl: float = 1e-3
    max_aux_grad_ratio: float | None = 2.0


@dataclass
class PromptExploration:
    enabled: bool = False
    mode: str = "mixed_2_2_2_2"
    evidence_mode: str = "deployment-compatible"
    prompt_bank_path: str | None = None


@dataclass
class FaceHandConfigSpec:
    arm: str = "D"  # A | B | C | D | E
    algorithm: str = "spatial_nft"  # spatial_grpo (A) | spatial_nft (B-E)
    nft_beta: float = 1.0
    nft_clip: float = 1.0
    preserve_weight: float = 1e-4
    cosine_raw_std_floor: float = 0.05
    allow_interaction_only: bool = False
    limits: dict[str, Any] | None = None
    max_attempts: int = 30
    max_consecutive_low_signal: int = 5
    parent_commit_sha256: str | None = None
    parent_stage: str = "semantic_rl_step16"


@dataclass
class SemanticRLConfig:
    model_path: str = "/data/shangguanrz/pic-edit-models/Qwen-Image-2.1"
    base_sha256_file: str = "/data/shangguanrz/LoRA/experiments/qwen21-hand-prior-lora/output/dual-20261128T053122Z/train-l1/base.sha256"
    base_manifest_sha256: str = "12075ae6ef2eed213190c27893db7816893dcc409ba2094a6bd6b8a90db51139"
    models_root: str = "/data/shangguanrz/pic-edit-models/repo-models"
    output_root: str = "/data/shangguanrz/pic-edit-experiments/semantic-feedback-flow-rl"
    train_lora: bool = True
    enable_native_adapter: bool = False
    judge_backend: str = "gemini_cli"
    enable_dynamic_rubric: bool = True
    enable_spatial_rl: bool = True
    enable_semantic_correction: bool = True
    enable_correction_sft: bool = True
    enable_velocity_distillation: bool = False
    enable_on_policy_distillation: bool = False
    enable_temporal_credit: bool = False
    rollout_group_size: int = 8
    max_correction_rounds: int = 1
    enable_reference_kl: bool = True
    seed: int = 42
    # Fixed seed of feedback-free evaluation renders; rollouts and corrections never use it.
    eval_seed: int | None = None
    lora: LoRAConfigSpec = field(default_factory=LoRAConfigSpec)
    rl: RLConfigSpec = field(default_factory=RLConfigSpec)
    judge: JudgeConfigSpec = field(default_factory=JudgeConfigSpec)
    region: RegionConfigSpec = field(default_factory=RegionConfigSpec)
    correction: CorrectionConfigSpec = field(default_factory=CorrectionConfigSpec)
    sft: SFTConfigSpec = field(default_factory=SFTConfigSpec)
    distill: DistillConfigSpec = field(default_factory=DistillConfigSpec)
    joint: JointConfigSpec = field(default_factory=JointConfigSpec)
    prompt_exploration: PromptExploration = field(default_factory=PromptExploration)
    face_hand: FaceHandConfigSpec = field(default_factory=FaceHandConfigSpec)

    def require_single_prompt(self):
        if self.prompt_exploration.enabled:
            raise ValueError("Prompt exploration supports spatial-rl only")

    def require_fixed_loop(self):
        if self.judge.evaluation_mode == "group_workspace":
            raise ValueError("Use spatial-rl or score-rollout for group scoring, not an unguarded auxiliary update")
        if (self.rl.trust_limits is not None or self.rl.shuffle_pool or self.rl.max_skipped_batches
                or self.rl.require_visibility_review):
            raise ValueError("Trust limits, visibility gate and cohort sampling require spatial-rl")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if not self.judge.group_reward.face_hand:
            payload["judge"]["group_reward"].pop("face_hand")
            payload.pop("face_hand", None)
        if not self.prompt_exploration.enabled:
            payload.pop("prompt_exploration")
        # Retain historical signatures when loading frozen configs without these fields.
        for key in ("severe_mix", "masked_min_valid", "trust_limits", "require_hand_signal", "shuffle_pool",
                    "max_skipped_batches", "require_visibility_review", "severe_candidate_gate",
                    "count_penalty_floor", "preserve_local_direction", "face_identity_fallback", "endpoint_weight",
                    "hand_gesture_fallback", "neutralize_overlap", "two_image_prompt", "dual_prompt_version"):
            if getattr(self.rl, key) == getattr(RLConfigSpec, key):
                payload["rl"].pop(key)
        if not self.judge.hand_attributes:
            payload["judge"].pop("hand_attributes")
        if self.judge.evaluation_mode == "per_candidate":
            payload["judge"].pop("evaluation_mode")
            payload["judge"].pop("group_size")
            payload["judge"].pop("group_reward")
        else:
            if self.judge.group_reward.max_roi_reads is None:
                payload["judge"]["group_reward"].pop("max_roi_reads")
            if not self.judge.group_reward.repair_scores:
                payload["judge"]["group_reward"].pop("repair_scores")
        for key in ("category_weights", "pose_oks_target"):
            if getattr(self.rl, key) is None:
                payload["rl"].pop(key)
        if not self.rl.gradient_diagnostics:
            payload["rl"].pop("gradient_diagnostics")
        for key, default in (("localize_rewards", True), ("post_update_samples", 0), ("sde_window", None)):
            if getattr(self.rl, key) == default:
                payload["rl"].pop(key)
        if self.region.credit_protocol == "legacy" or self.region.visibility_policy == "historical_zero":
            payload["region"].pop("visibility_policy")
        if self.region.credit_protocol == "legacy":
            payload["region"].pop("credit_protocol")
        for key in ("calibration_path", "calibration_sha256"):
            if payload["region"][key] is None:
                payload["region"].pop(key)
        if payload["region"]["calibration_authority"] == "human":
            payload["region"].pop("calibration_authority")
        if payload["region"].get("count_dispute_policy") == "legacy":
            payload["region"].pop("count_dispute_policy", None)
        if payload["region"].get("reservation_policy") == "legacy":
            payload["region"].pop("reservation_policy", None)
        assert_no_secrets(payload, context="SemanticRLConfig")
        return payload

    def signature(self) -> str:
        return sha256_json(self.to_dict())

    def validate(self) -> None:
        if self.rl.group_size != self.rollout_group_size:
            if self.judge.group_reward.face_hand:
                raise ValueError("rollout_group_size and rl.group_size must both be 8 in face-hand mode")
            self.rl.group_size = self.rollout_group_size
        fh = self.judge.group_reward.face_hand
        if type(fh) is not bool or (fh and (
                self.judge.evaluation_mode != "group_workspace" or self.rl.group_size != 8
                or self.rollout_group_size != 8
                or self.rl.steps != 40 or self.rl.eval_steps != 40 or self.rl.lambda_global != 0
                or self.rl.count_penalty_floor is not None or not self.rl.severe_candidate_gate
                or self.rl.face_identity_fallback or self.rl.hand_gesture_fallback
                or self.judge.group_reward.score_mode != "expected" or self.judge.group_reward.rank_advantage_weight
                or self.judge.group_reward.protocol != "group-face-hand-v1"
                or self.region.visibility_policy != "review" or self.rl.require_hand_signal
                or not self.rl.two_image_prompt or self.prompt_exploration.enabled
                or self.enable_native_adapter or self.enable_semantic_correction
                or self.enable_correction_sft or self.enable_velocity_distillation
                or self.enable_on_policy_distillation)):
            raise ValueError("Face-hand training needs eight reviewed candidates, 40 steps and isolated local rewards")
        if fh:
            fhc = self.face_hand
            if fhc.arm not in ("A", "B", "C", "D", "E"):
                raise ValueError(f"Unsupported face-hand arm: {fhc.arm!r}")
            expected_algo = "spatial_grpo" if fhc.arm == "A" else "spatial_nft"
            if fhc.algorithm != expected_algo:
                raise ValueError(f"Arm {fhc.arm} requires algorithm {expected_algo}, got {fhc.algorithm!r}")
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                       for v in (fhc.nft_beta, fhc.nft_clip, fhc.preserve_weight, fhc.cosine_raw_std_floor)):
                raise ValueError("Face-hand hyperparameters must be finite numbers")
            if fhc.nft_beta <= 0 or fhc.nft_clip <= 0 or fhc.preserve_weight < 0 or fhc.cosine_raw_std_floor <= 0:
                raise ValueError("Invalid face-hand NFT or variance floor hyperparameters")
            if fhc.arm == "E" and fhc.preserve_weight != 0:
                raise ValueError("Arm E must set preserve_weight=0.0")
            if fhc.arm in ("B", "C", "D") and fhc.preserve_weight <= 0:
                raise ValueError(f"Arm {fhc.arm} requires positive preserve_weight")
            if type(fhc.allow_interaction_only) is not bool:
                raise ValueError("face_hand.allow_interaction_only must be boolean")
            if type(fhc.max_attempts) is not int or fhc.max_attempts < 1:
                raise ValueError("face_hand.max_attempts must be positive")
            if type(fhc.max_consecutive_low_signal) is not int or fhc.max_consecutive_low_signal < 1:
                raise ValueError("face_hand.max_consecutive_low_signal must be positive")
            if fhc.limits is not None:
                if not isinstance(fhc.limits, dict):
                    raise ValueError("face_hand.limits must be a dict")
                if fhc.arm == "A":
                    kl_map = fhc.limits.get("kl_by_step")
                    if (not isinstance(kl_map, dict) or set(kl_map) != set(map(str, self.rl.sde_steps))
                            or any(type(v) not in (int, float) or not 0 < v < math.inf for v in kl_map.values())):
                        raise ValueError("Arm A limits require positive finite kl_by_step for each SDE step")
                else:
                    vmse = fhc.limits.get("velocity_mse")
                    if type(vmse) not in (int, float) or not 0 < vmse < math.inf:
                        raise ValueError("NFT arms require positive finite limits.velocity_mse")
                    by_step = fhc.limits.get("velocity_mse_by_step")
                    if by_step is not None and (
                        not isinstance(by_step, dict) or not by_step
                        or any(type(v) not in (int, float) or not 0 < v < math.inf for v in by_step.values())
                    ):
                        raise ValueError("NFT limits.velocity_mse_by_step must map steps to positive finite numbers")
        if self.correction.max_rounds != self.max_correction_rounds:
            self.correction.max_rounds = self.max_correction_rounds
        if self.judge.backend != self.judge_backend:
            self.judge.backend = self.judge_backend
        pe = self.prompt_exploration
        if type(pe.enabled) is not bool or pe.evidence_mode not in ("deployment-compatible", "oracle-reference"):
            raise ValueError("Invalid prompt exploration settings")
        if pe.enabled:
            from .prompt_exploration.bank import MODES
            if not pe.prompt_bank_path or pe.mode not in MODES or self.rl.group_size != 8 or self.rl.replay_epochs != 1:
                raise ValueError("Prompt exploration requires a bank, supported mode, eight candidates and one replay")
            if self.region.credit_protocol == "legacy" or self.enable_native_adapter:
                raise ValueError("Prompt exploration requires separated rewards without Native Adapter")
            self.enable_correction_sft = self.enable_semantic_correction = False
            self.enable_velocity_distillation = self.enable_on_policy_distillation = False
        if self.region.visibility_policy not in ("review", "historical_zero"):
            raise ValueError("Unknown visibility policy")
        if type(self.rl.localize_rewards) is not bool or type(self.rl.post_update_samples) is not int or not 0 <= self.rl.post_update_samples <= self.rl.group_size:
            raise ValueError("Invalid reward localization or post-update sample count")
        if type(self.judge.hand_attributes) is not bool or (self.judge.hand_attributes and
                (self.region.credit_protocol == "legacy" or self.judge.logprobs)):
            raise ValueError("Hand attributes require separated discrete scoring")
        if self.rl.pose_oks_target is not None and (type(self.rl.pose_oks_target) not in (int, float)
                                                  or not 0 < self.rl.pose_oks_target <= 1):
            raise ValueError("Invalid pose OKS target")
        if type(self.rl.spatialflow_beta) not in (int, float) or not 0 <= self.rl.spatialflow_beta <= 1:
            raise ValueError("Invalid area exponent")
        weights = self.rl.category_weights
        if weights is not None:
            if (not isinstance(weights, dict) or set(weights) != {"hand", "face", "interaction", "anatomy"}
                    or any(type(w) not in (int, float) or not 0 < w <= 1 for w in weights.values())
                    or abs(sum(weights.values()) - 1.) > 1e-8):
                raise ValueError("Expected four positive category weights summing to one")
            if (self.region.credit_protocol == "legacy" or self.region.visibility_policy != "review"
                    or self.rl.lambda_region <= 0):
                raise ValueError("Category weights need reviewed regional credit")
            if self.region.credit_protocol == "localized_body" and not self.rl.localize_rewards:
                raise ValueError("Anatomy cost requires localized credit")
        if self.rl.severe_mix not in ("clip", "preserve_negative"):
            raise ValueError("Unknown severe credit mixing rule")
        if self.rl.severe_mix == "preserve_negative" and (self.region.credit_protocol == "legacy"
                or self.region.visibility_policy != "review" or self.rl.region_objective != "spatialflow_paper"):
            raise ValueError("Negative-only mixing requires reviewed SpatialFlow regions")
        minimum = self.rl.masked_min_valid
        if minimum is not None and (type(minimum) is not int or not 2 <= minimum <= self.rl.group_size):
            raise ValueError("Masked GDPO requires an explicit minimum between 2 and group size")
        if (type(self.rl.max_skipped_batches) is not int or self.rl.max_skipped_batches < 0
                or type(self.rl.shuffle_pool) is not bool or type(self.rl.require_visibility_review) is not bool):
            raise ValueError("Invalid cohort sampling settings")
        if self.rl.require_visibility_review and (self.region.credit_protocol == "legacy"
                                                 or self.region.visibility_policy != "review"):
            raise ValueError("Visibility review requires reviewed regional scores")
        if type(self.rl.severe_candidate_gate) is not bool or (self.rl.severe_candidate_gate and (
                self.judge.evaluation_mode != "group_workspace" or self.rl.groups_per_update != 1
                or self.rl.replay_epochs != 1 or self.region.credit_protocol != "separated")):
            raise ValueError("Severe candidate gate requires one separated judge group and one replay epoch")
        floor = self.rl.count_penalty_floor
        if (type(self.rl.endpoint_weight) not in (int, float) or not 0 <= self.rl.endpoint_weight <= 1
                or (self.rl.endpoint_weight and not self.rl.severe_candidate_gate)):
            raise ValueError("endpoint_weight must be in [0, 1] and requires the candidate gate when active")
        if type(self.rl.face_identity_fallback) is not bool or (self.rl.face_identity_fallback and (
                not self.rl.severe_candidate_gate or self.judge.group_reward.score_mode != "expected"
                or self.region.visibility_policy != "review")):
            raise ValueError("Face identity fallback requires gated reviewed expected scores")
        if type(self.rl.two_image_prompt) is not bool:
            raise ValueError("two_image_prompt must be boolean")
        if self.rl.dual_prompt_version is not None and (
                self.rl.dual_prompt_version != "replace_pose_v1" or not self.rl.two_image_prompt):
            raise ValueError("replace_pose_v1 requires two_image_prompt")
        if type(self.rl.neutralize_overlap) is not bool or (self.rl.neutralize_overlap and (
                not self.rl.preserve_local_direction or self.rl.category_weights is not None)):
            raise ValueError("Overlap protection needs localized SpatialFlow without category weights")
        if type(self.rl.hand_gesture_fallback) is not bool or (self.rl.hand_gesture_fallback and (
                not self.rl.neutralize_overlap or self.judge.group_reward.score_mode != "expected"
                or self.region.visibility_policy != "review")):
            raise ValueError("Hand fallback needs overlap protection and reviewed expected scores")
        if type(self.rl.preserve_local_direction) is not bool or (self.rl.preserve_local_direction and (
                not self.rl.severe_candidate_gate or not self.rl.localize_rewards
                or self.rl.region_objective != "spatialflow_paper" or self.rl.lambda_region <= 0)):
            raise ValueError("Local direction protection requires gated, localized SpatialFlow training")
        if floor is not None and (type(floor) not in (float, int) or not 0 < floor <= 1
                                  or not self.rl.severe_candidate_gate or not self.rl.lambda_global > 0):
            raise ValueError("count_penalty_floor requires (0, 1], severe_candidate_gate and global loss")
        if type(self.rl.require_hand_signal) is not bool or (
            self.rl.require_hand_signal and (self.judge.evaluation_mode != "group_workspace"
                                             or self.rl.groups_per_update != 1 or self.rl.lambda_region <= 0)
        ):
            raise ValueError("Hand signal filtering requires one spatial group per update")
        if self.rl.sde_window is not None:
            if self.rl.sde_mode != "cycle" or self.rl.replay_epochs != 1:
                raise ValueError("SDE intervention requires cycle mode and one replay")
            self.rl.sde_steps = list(window_indices(self.rl.sde_window, self.rl.steps))
        if self.rl.trust_limits is not None:
            from .policy_audit import validate_limits
            validate_limits(self.rl)
        if self.region.credit_protocol not in ("legacy", "separated", "localized_body"):
            raise ValueError("Unknown region.credit_protocol")
        if self.region.count_dispute_policy not in ("legacy", "duplicate_box_review_v1", "duplicate_box_review_v2"):
            raise ValueError(f"Unknown region.count_dispute_policy: {self.region.count_dispute_policy!r}")
        if self.region.reservation_policy not in ("legacy", "pre_eligibility_union_v1"):
            raise ValueError(f"Unknown region.reservation_policy: {self.region.reservation_policy!r}")
        if self.region.count_dispute_policy != "legacy" or self.region.reservation_policy != "legacy":
            if (not self.judge.group_reward.face_hand
                    or self.judge.evaluation_mode != "group_workspace"
                    or self.judge.group_reward.protocol != "group-face-hand-v1"
                    or self.region.credit_protocol != "separated"
                    or self.region.visibility_policy != "review"
                    or not self.rl.severe_candidate_gate
                    or self.face_hand.algorithm != "spatial_nft"):
                raise ValueError(
                    "count_dispute_policy and reservation_policy are only supported under the new face-hand NFT protocol"
                )
        if self.region.calibration_authority not in ("human", "gemini_adjudicator"):
            raise ValueError("Unknown region.calibration_authority")
        if self.region.calibration_authority == "gemini_adjudicator" and self.judge.evaluation_mode != "group_workspace":
            raise ValueError("gemini_adjudicator calibration requires group_workspace mode")
        if self.region.credit_protocol != "legacy":
            forbidden = {"overall", "judge_body", "anatomy", "judge_background", "preserve_background"}
            if self.judge.evaluation_mode != "group_workspace":
                forbidden.add("judge_overall")
            if any(self.rl.global_weights.get(k, 0) for k in forbidden):
                raise ValueError("Separated rewards exclude gated overall, whole-body and VLM background costs")
        if type(self.rl.groups_per_update) is not int or self.rl.groups_per_update < 1:
            raise ValueError("groups_per_update must be a positive integer")
        if type(self.rl.gradient_diagnostics) is not bool:
            raise ValueError("gradient_diagnostics must be boolean")
        if type(self.rl.spatialflow_warmup_steps) is not int or self.rl.spatialflow_warmup_steps < 0:
            raise ValueError("Invalid SpatialFlow warmup")
        if not 0 <= self.rl.spatialflow_alpha_max <= 1:
            raise ValueError("Invalid SpatialFlow alpha")
        if self.rl.group_size < 2:
            raise ValueError("rollout_group_size must be >= 2")
        if self.rl.precision not in ("bf16", "fp32"):
            raise ValueError(f"Unsupported precision: {self.rl.precision}")
        if self.rl.region_objective not in ("region_proxy", "spatialflow_paper"):
            raise ValueError(f"Unsupported region_objective: {self.rl.region_objective}")
        if self.judge.on_invalid_policy not in ("skip_region", "skip_group", "retry_error"):
            raise ValueError("Unknown judge.on_invalid_policy")
        if self.judge.input_mode not in (1, 2, 3, 4):
            raise ValueError("judge.input_mode must be in {1, 2, 3, 4}")
        if self.judge.evaluation_mode not in ("per_candidate", "group_workspace"):
            raise ValueError(f"Unsupported judge.evaluation_mode: {self.judge.evaluation_mode}")
        if self.judge.evaluation_mode == "group_workspace":
            if self.judge.group_size is None:
                self.judge.group_size = self.rl.group_size
            elif self.judge.group_size != self.rl.group_size:
                raise ValueError("judge.group_size must match rl.group_size in group_workspace mode")
            gr = self.judge.group_reward
            if self.judge.hand_attributes or self.enable_dynamic_rubric:
                raise ValueError("Group review uses a static rubric and self-reported score distributions")
            if (self.judge.backend != "gemini_cli" or not self.judge.model.endswith("-"+self.judge.reasoning_effort)
                    or self.judge.model_revision != f"{self.judge.model}@agy-1.5.30"):
                raise ValueError("Pin matching group model, CLI revision and effort")
            if any(value is not True for value in (gr.require_all_images, gr.workspace_isolation, gr.fresh_session,
                    gr.validate_tool_events,gr.use_sandbox,gr.strict_anatomy_gate,gr.require_score_distribution)):
                raise ValueError("Group evaluation requires isolated and fully audited inputs")
            if type(gr.repair_scores) is not bool or type(gr.allow_roi_recheck) is not bool:
                raise ValueError("Invalid group repair or ROI settings")
            if gr.max_roi_reads is not None and (type(gr.max_roi_reads) is not int or gr.max_roi_reads<0
                    or (gr.max_roi_reads>0 and not gr.allow_roi_recheck)):
                raise ValueError("Invalid ROI read budget")
            if gr.score_mode not in ("integer", "expected", "rank", "expected_rank"):
                raise ValueError(f"Unsupported group_reward.score_mode: {gr.score_mode}")
            if gr.order_mode not in ("original", "reversed", "random"):
                raise ValueError(f"Unsupported group_reward.order_mode: {gr.order_mode}")
            if gr.probability_unit != "percent":
                raise ValueError("group_reward.probability_unit must be 'percent'")
            if type(gr.rank_advantage_weight) not in (int, float) or not 0.0 <= float(gr.rank_advantage_weight) <= 1.0:
                raise ValueError("group_reward.rank_advantage_weight must lie in [0, 1]")
            if self.judge.logprobs:
                raise ValueError("group_workspace mode uses self-reported probability distributions, not token logprobs")
        if self.correction.mode not in ("prompt_only", "image_conditioned", "mask_guided"):
            raise ValueError(f"Unsupported correction.mode: {self.correction.mode}")
        if self.sft.mode not in ("feedback_conditioned", "feedback_free"):
            raise ValueError(f"Unsupported sft.mode: {self.sft.mode}")
        if self.distill.mode not in ("offline", "on_policy"):
            raise ValueError(f"Unsupported distill.mode: {self.distill.mode}")
        if self.enable_temporal_credit:
            raise ValueError("enable_temporal_credit is P3 deferred and must remain false in Stage 1-5")
        assert_no_secrets(self.to_dict(), context="SemanticRLConfig.validate")


def _merge_dataclass(cls, raw: dict[str, Any] | None):
    if raw is None:
        return cls()
    kwargs = {}
    for name, fdef in cls.__dataclass_fields__.items():
        if name not in raw:
            continue
        val = raw[name]
        if name == "budget" and isinstance(val, dict):
            kwargs[name] = JudgeBudgetSpec(**val)
        elif name == "group_reward" and isinstance(val, dict):
            kwargs[name] = GroupRewardConfigSpec(**val)
        else:
            kwargs[name] = val
    return cls(**kwargs)


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> SemanticRLConfig:
    raw: dict[str, Any] = {}
    if path is not None:
        config_path = Path(path)
        contents = config_path.read_text(encoding="utf-8")
        raw = (json.loads(contents) if config_path.suffix.lower() == ".json" else yaml.safe_load(contents)) or {}
        # Pre-review run snapshots did not contain visibility_policy. Preserve their signatures.
        if config_path.name == "config.json" and "region" in raw and "rl" in raw and "lora" in raw:
            raw["region"].setdefault("visibility_policy", "historical_zero")
    if overrides:
        for k, v in overrides.items():
            if isinstance(v, dict) and isinstance(raw.get(k), dict):
                raw[k] = {**raw[k], **v}
            else:
                raw[k] = v

    assert_no_secrets(raw, context="load_config")
    for key in ("enable_velocity_distillation", "enable_on_policy_distillation",
                "enable_correction_sft", "enable_semantic_correction"):
        if key in raw and type(raw[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    cfg = SemanticRLConfig(
        model_path=raw.get("model_path", SemanticRLConfig.model_path),
        base_sha256_file=raw.get("base_sha256_file", SemanticRLConfig.base_sha256_file),
        base_manifest_sha256=raw.get("base_manifest_sha256", SemanticRLConfig.base_manifest_sha256),
        models_root=raw.get("models_root", SemanticRLConfig.models_root),
        output_root=raw.get("output_root", SemanticRLConfig.output_root),
        train_lora=bool(raw.get("train_lora", True)),
        enable_native_adapter=bool(raw.get("enable_native_adapter", False)),
        judge_backend=raw.get("judge_backend", (raw.get("judge") or {}).get("backend", "gemini_cli")),
        enable_dynamic_rubric=bool(raw.get("enable_dynamic_rubric", True)),
        enable_spatial_rl=bool(raw.get("enable_spatial_rl", True)),
        enable_semantic_correction=bool(raw.get("enable_semantic_correction", True)),
        enable_correction_sft=bool(raw.get("enable_correction_sft", True)),
        enable_velocity_distillation=bool(raw.get("enable_velocity_distillation", False)),
        enable_on_policy_distillation=bool(raw.get("enable_on_policy_distillation", False)),
        enable_temporal_credit=bool(raw.get("enable_temporal_credit", False)),
        rollout_group_size=int(raw.get("rollout_group_size", 8)),
        max_correction_rounds=int(raw.get("max_correction_rounds", 1)),
        enable_reference_kl=bool(raw.get("enable_reference_kl", True)),
        seed=int(raw.get("seed", 42)),
        eval_seed=None if raw.get("eval_seed") is None else int(raw["eval_seed"]),
        lora=_merge_dataclass(LoRAConfigSpec, raw.get("lora")),
        rl=_merge_dataclass(RLConfigSpec, raw.get("rl")),
        judge=_merge_dataclass(JudgeConfigSpec, raw.get("judge")),
        region=_merge_dataclass(RegionConfigSpec, raw.get("region")),
        correction=_merge_dataclass(CorrectionConfigSpec, raw.get("correction")),
        sft=_merge_dataclass(SFTConfigSpec, raw.get("sft")),
        distill=_merge_dataclass(DistillConfigSpec, raw.get("distill")),
        joint=_merge_dataclass(JointConfigSpec, raw.get("joint")),
        prompt_exploration=PromptExploration(**raw.get("prompt_exploration", {})),
        face_hand=_merge_dataclass(FaceHandConfigSpec, raw.get("face_hand")),
    )
    cfg.validate()
    return cfg
