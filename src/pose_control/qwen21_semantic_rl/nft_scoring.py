"""Gemini GroupRewardJudge + frozen specialist scoring bridge for DiffusionNFT and Spatial NFT.

Separates candidate generation (owned by EditNFT._collect) from scoring already-generated
candidates (reusing spatial_rl.score_generated_group). One validated group response
derives Global (raw scalar per seed), Spatial (RegionScores), and Joint (JointScores) inputs
without resampling, reading stale images, or mutating latents.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any

from PIL import Image
import torch

from src.data.canvas_contract import CanvasSpec

from .anatomy_gate import DUPLICATE_BOX_REVIEW_V2_POLICY, count_guard, diagnosis
from .conditioning import Condition
from .config import RegionConfigSpec, SemanticRLConfig, assert_no_secrets, sha256_bytes, sha256_json
from .correspondence import correspondence, task_prompt
from .face_hand_credit import compile_credit
from .judge.auth import ImageAsset
from .judge.group_reward.manifest import FACE_HAND_PROTOCOL
from .judge.group_reward.rank_compiler import compile_group_rankings
from .judge.group_reward.response_validator import validate_group_response
from .judge.group_reward.reward_adapter import adapt_group_to_critiques, resolve_candidate_mapping
from .judge.group_reward.score_compiler import compile_expected_scores
from .judge.prompts import PROMPT_VERSION, separated_version
from .judge.rubric import generate_rubric
from .judge.schema import RegionSpec
from .judge_study import POSE_UPLOAD_CLASS, _asset, content_class
from .nft_regions import JointScores, RegionScores
from .output_image import rollout_canvas_asset
from .regions import build_spatial_credit, severe_protection_tokens
from .rewards import build_reward_target, severe_regions
from .rollout_bank import digest as file_sha256, read as read_json
from .rollout_bank import restore_batch, seal, write
from .sampler import Rollout, decode_latent, save_rollout
from .spatial_rl import _read_image, score_generated_group
from .study_pose import _target_poses, build_anchors, match_candidate


GLOBAL_SCORE_WEIGHTS_DEFAULT: dict[str, float] = {
    "judge_overall": 0.50,
    "identity": 0.20,
    "pose": 0.12,
    "preserve_clothing": 0.10,
    "background": 0.05,
    "person_count": 0.03,
}
REQUIRED_GLOBAL_KEYS = ("judge_overall", "pose", "preserve_clothing", "person_count")
CONDITIONAL_GLOBAL_KEYS = ("identity", "background")


def _latent_fingerprints(rows: Sequence[Rollout]) -> list[tuple[int, str]]:
    out = []
    for row in rows:
        raw = row.final_latent.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        out.append((row.final_latent._version, hashlib.sha256(raw).hexdigest()))
    return out


def compute_global_scores(
    global_rewards: Sequence[Mapping[str, Any]],
    seeds: Sequence[int],
    *,
    weights: Mapping[str, float] | None = None,
    target_identity_eligible: bool = True,
    target_background_aligned: bool = True,
) -> tuple[dict[int, float], dict[str, Any]]:
    """Compute explicit, deterministic raw global scores by candidate seed.

    Missingness policy:
    - Required metrics (`judge_overall`, `pose`, `preserve_clothing`, `person_count`) must be
      finite in [0, 1] for every candidate; any missing/nonfinite value aborts the batch.
    - Conditional metrics (`identity`, `background`) are excluded only when marked not applicable
      at the target level (`target_identity_eligible=False` or `target_background_aligned=False`),
      with remaining active weights renormalized to sum to 1.0. Evaluator failures are never
      silently coerced to zero.
    """
    if len(global_rewards) != len(seeds) or len(seeds) < 2:
        raise ValueError("Global scoring requires aligned reward rows for at least two candidates")
    if len(set(seeds)) != len(seeds) or any(type(s) is not int for s in seeds):
        raise ValueError("Global scoring requires unique integer candidate seeds")

    base_weights = dict(GLOBAL_SCORE_WEIGHTS_DEFAULT if weights is None else weights)
    if not base_weights or any(not math.isfinite(w) or w < 0 for w in base_weights.values()):
        raise ValueError("Invalid global reward weights")

    excluded: dict[str, str] = {}
    active_raw: dict[str, float] = {}
    for key, w in base_weights.items():
        if w == 0.0:
            continue
        if key == "identity" and not target_identity_eligible:
            excluded[key] = "not_applicable:source_identity_unavailable"
            continue
        if key == "background" and not target_background_aligned:
            excluded[key] = "not_applicable:source_a_background_unaligned"
            continue
        active_raw[key] = float(w)

    total_w = sum(active_raw.values())
    if total_w <= 0.0:
        raise ValueError("No active global reward weights remain after applicability filtering")
    active_weights = {k: v / total_w for k, v in active_raw.items()}

    scores_by_seed: dict[int, float] = {}
    per_candidate: list[dict[str, Any]] = []
    for idx, (row, seed) in enumerate(zip(global_rewards, seeds, strict=True)):
        components: dict[str, float] = {}
        total = 0.0
        for key, weight in active_weights.items():
            val = row.get(key)
            if val is None or isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"Missing or nonfinite required global reward {key!r} for candidate {idx} (seed={seed})")
            fval = float(val)
            if not 0.0 <= fval <= 1.0:
                raise ValueError(f"Out-of-range global reward {key!r}={fval} for candidate {idx}")
            components[key] = fval
            total += weight * fval
        scores_by_seed[seed] = total
        per_candidate.append({"candidate_index": idx, "seed": seed, "raw_global_score": total, "components": components})

    receipt = {
        "schema": "nft_global_score_formula_v1",
        "configured_weights": base_weights,
        "active_weights": active_weights,
        "excluded_not_applicable": excluded,
        "required_keys": list(REQUIRED_GLOBAL_KEYS),
        "conditional_keys": list(CONDITIONAL_GLOBAL_KEYS),
        "target_identity_eligible": bool(target_identity_eligible),
        "target_background_aligned": bool(target_background_aligned),
        "per_candidate": per_candidate,
    }
    receipt["formula_sha256"] = sha256_json({
        "schema": receipt["schema"],
        "configured_weights": base_weights,
        "active_weights": active_weights,
        "excluded_not_applicable": excluded,
    })
    return scores_by_seed, receipt


def extract_severe_candidates(
    anatomy: Mapping[str, Any] | None,
    ordered_cids: Sequence[str] | None,
    seeds: Sequence[int],
    *,
    require_review: bool = False,
) -> dict[int, tuple[str, ...]]:
    """Map validated anatomy-gate candidate failures to candidate seeds.

    When `require_review=True` (Arm E), distinguishes "reviewed and clean" (`failures == {}`)
    from "missing review result" (`anatomy is None`), raising ValueError on the latter.
    """
    if anatomy is None:
        if require_review:
            raise ValueError("Anomaly guard requires a completed anatomy review; missing review result")
        return {}
    if (not isinstance(anatomy, Mapping) or "failures" not in anatomy
            or not isinstance(anatomy["failures"], Mapping)
            or ordered_cids is None or len(ordered_cids) != len(seeds)):
        raise ValueError("Malformed anatomy review payload or candidate mapping")
    expected_ids = anatomy.get("ordered_ids")
    if expected_ids is not None and list(expected_ids) != list(ordered_cids):
        raise ValueError("Anatomy review ordered_ids differs from candidate mapping order")

    severe_by_seed: dict[int, tuple[str, ...]] = {}
    failures = anatomy["failures"]
    for cid, seed in zip(ordered_cids, seeds, strict=True):
        reasons = failures.get(cid)
        if reasons:
            severe_by_seed[seed] = tuple(str(r) for r in reasons)
    return severe_by_seed


def extract_pending_count_candidates(
    anatomy: Mapping[str, Any] | None,
    ordered_cids: Sequence[str] | None,
    seeds: Sequence[int],
    *,
    count_dispute_policy: str = "legacy",
) -> dict[int, tuple[str, ...]]:
    """Map unresolved person-count dispute candidates (`pending_review`) to candidate seeds under v2.

    Returns `{}` under legacy/v1 policies so historical behavior remains unchanged.
    Fails closed when `count_dispute_policy == "duplicate_box_review_v2"` is requested but
    validated v2 count_guard evidence is missing or mismatched.
    """
    if count_dispute_policy != DUPLICATE_BOX_REVIEW_V2_POLICY:
        return {}
    if anatomy is None or not isinstance(anatomy, Mapping):
        raise ValueError("duplicate_box_review_v2 requires completed anatomy count_guard evidence")
    if ordered_cids is None or len(ordered_cids) != len(seeds):
        raise ValueError("Malformed ordered_cids when extracting pending count candidates")
    expected_ids = anatomy.get("ordered_ids")
    if expected_ids is not None and list(expected_ids) != list(ordered_cids):
        raise ValueError("Anatomy ordered_ids differs from candidate mapping order")
    cg = anatomy.get("count_guard")
    if not isinstance(cg, Mapping) or cg.get("policy") != DUPLICATE_BOX_REVIEW_V2_POLICY:
        raise ValueError("Missing or mismatched duplicate_box_review_v2 count_guard record")
    pending_cids = set(cg.get("pending_review") or ())
    cand_records = cg.get("candidates")
    if not isinstance(cand_records, Mapping):
        raise ValueError("Missing per-candidate count_guard records under duplicate_box_review_v2")
    pending_by_seed: dict[int, tuple[str, ...]] = {}
    for cid, seed in zip(ordered_cids, seeds, strict=True):
        if cid in pending_cids:
            rec = cand_records.get(cid)
            if not isinstance(rec, Mapping) or rec.get("disposition") != "pending_review":
                raise ValueError(f"Inconsistent pending_review record for {cid}")
            dispute_reason = str(rec.get("dispute_reason") or "unknown")
            detail = str((rec.get("review_evidence") or {}).get("decision_detail") or "").strip()
            reason_tag = f"count_pending_review:{dispute_reason}"
            reasons = (reason_tag, detail) if detail else (reason_tag,)
            pending_by_seed[seed] = reasons
    return pending_by_seed


def derive_nft_scores(
    *,
    objective: str,
    seeds: tuple[int, ...],
    region_ids: tuple[str, ...],
    masks: torch.Tensor,
    advantages: torch.Tensor,
    protected: torch.Tensor | None,
    global_rewards: Sequence[Mapping[str, Any]],
    anatomy: Mapping[str, Any] | None,
    ordered_cids: Sequence[str] | None,
    global_weights: Mapping[str, float] | None = None,
    ungated_masks: torch.Tensor | None = None,
    reserved_masks: torch.Tensor | None = None,
    count_dispute_policy: str = "legacy",
    reservation_policy: str = "legacy",
    target_identity_eligible: bool = True,
    target_background_aligned: bool = True,
    anomaly_guard_required: bool = False,
) -> tuple[dict[int, float] | RegionScores | JointScores, dict[str, Any]]:
    """Derive Global, Spatial, or Joint NFT inputs from ONE validated group scoring result."""
    if objective not in ("global", "spatial", "joint"):
        raise ValueError(f"Unknown NFT objective: {objective!r}")
    if objective in ("spatial", "joint") and reservation_policy != "legacy" and reserved_masks is None:
        raise ValueError(f"reservation_policy={reservation_policy!r} requires explicit reserved_masks")

    severe_map = extract_severe_candidates(
        anatomy, ordered_cids, seeds, require_review=anomaly_guard_required,
    )
    pending_count_map = extract_pending_count_candidates(
        anatomy, ordered_cids, seeds, count_dispute_policy=count_dispute_policy,
    )
    global_scores = None
    global_formula = None
    if objective in ("global", "joint"):
        global_scores, global_formula = compute_global_scores(
            global_rewards,
            seeds,
            weights=global_weights,
            target_identity_eligible=target_identity_eligible,
            target_background_aligned=target_background_aligned,
        )

    region_scores = None
    if objective in ("spatial", "joint"):
        region_scores = RegionScores(
            seeds=tuple(seeds),
            region_ids=tuple(region_ids),
            masks=masks.detach().cpu().clone(),
            ungated_masks=None if ungated_masks is None else ungated_masks.detach().cpu().clone(),
            reserved_masks=None if reserved_masks is None else reserved_masks.detach().cpu().clone(),
            advantages=advantages.detach().cpu().clone(),
            protected=None if protected is None else protected.detach().cpu().clone(),
            severe_candidates=severe_map if severe_map else None,
            pending_count_candidates=pending_count_map if pending_count_map else None,
        )

    cg = (anatomy or {}).get("count_guard") if isinstance(anatomy, Mapping) else None
    count_review_summary = None
    if isinstance(cg, Mapping) and cg.get("policy") and cg.get("policy") != "legacy":
        count_review_summary = {
            "policy": cg["policy"],
            "cleared_duplicate_boxes": list(cg.get("cleared_duplicate_boxes", ())),
            "pending_review": list(cg.get("pending_review", ())),
            "confirmed": list(cg.get("confirmed", ())),
            "retained_count_errors": list(cg.get("retained_count_errors", ())),
        }

    meta = {
        "objective": objective,
        "anomaly_guard_required": anomaly_guard_required,
        "anatomy_reviewed": anatomy is not None,
        "count_dispute_policy": count_dispute_policy,
        "reservation_policy": reservation_policy,
        "count_review_summary": count_review_summary,
        "pending_count_candidates": {str(k): list(v) for k, v in pending_count_map.items()},
        "severe_candidates": {str(k): list(v) for k, v in severe_map.items()},
        "global_formula": global_formula,
    }
    if objective == "global":
        assert global_scores is not None
        return global_scores, meta
    if objective == "spatial":
        assert region_scores is not None
        return region_scores, meta
    assert global_scores is not None and region_scores is not None
    return JointScores(
        global_scores=global_scores,
        regions=region_scores,
        severe_candidates=severe_map if severe_map else None,
        pending_count_candidates=pending_count_map if pending_count_map else None,
    ), meta


@dataclass
class GroupBillingLedger:
    """Sanitized billing ledger separating visual calls, numeric repairs, retries, and failures."""

    max_total_tokens: int = 30_000_000
    max_calls: int = 120
    visual_calls: int = 0
    repair_calls: int = 0
    retries: int = 0
    failed_calls: int = 0
    cache_hits: int = 0
    visual_tokens: int = 0
    repair_tokens: int = 0
    total_tokens: int = 0
    entries: list[dict[str, Any]] = field(default_factory=list)

    def check_budget(self) -> None:
        if self.total_tokens >= self.max_total_tokens:
            raise RuntimeError(f"Scoring token budget exhausted: {self.total_tokens} >= {self.max_total_tokens}")
        if (self.visual_calls + self.repair_calls) >= self.max_calls:
            raise RuntimeError(f"Scoring call budget exhausted: {self.visual_calls + self.repair_calls} >= {self.max_calls}")

    def record_group_eval(self, *, group_id: str, policy_version: str, metrics: Mapping[str, Any] | None,
                          status: str, error: str | None = None) -> dict[str, Any]:
        entry = {
            "group_id": group_id,
            "policy_version": policy_version,
            "status": status,
            "error": error,
            "cache_hit": bool((metrics or {}).get("cache_hit", False)),
            "visual_calls": 0,
            "repair_calls": 0,
            "retries": 0,
            "visual_tokens": 0,
            "repair_tokens": 0,
            "total_tokens": 0,
        }
        if status != "ok":
            self.failed_calls += 1
        if metrics:
            sessions = metrics.get("sessions") or []
            if entry["cache_hit"]:
                self.cache_hits += 1
            for sess in sessions:
                kind = sess.get("kind", "visual")
                toks = int((sess.get("usage") or {}).get("total_tokens", 0) or 0)
                if kind == "numeric_patch":
                    entry["repair_calls"] += 1
                    entry["repair_tokens"] += toks
                else:
                    entry["visual_calls"] += 1
                    entry["visual_tokens"] += toks
            if not sessions and not entry["cache_hit"]:
                toks = int((metrics.get("total_usage") or metrics.get("usage") or {}).get("total_tokens", 0) or 0)
                entry["visual_calls"] = 1 if status == "ok" else 0
                entry["visual_tokens"] = toks
            attempts = int(metrics.get("attempts", 1) or 1)
            entry["retries"] = max(0, attempts - 1)
            entry["total_tokens"] = entry["visual_tokens"] + entry["repair_tokens"]
            self.visual_calls += entry["visual_calls"]
            self.repair_calls += entry["repair_calls"]
            self.retries += entry["retries"]
            self.visual_tokens += entry["visual_tokens"]
            self.repair_tokens += entry["repair_tokens"]
            self.total_tokens += entry["total_tokens"]
        assert_no_secrets(entry, context="nft_billing_entry")
        self.entries.append(entry)
        return entry

    def summary(self) -> dict[str, Any]:
        payload = {
            "schema": "nft_group_billing_ledger_v1",
            "max_total_tokens": self.max_total_tokens,
            "max_calls": self.max_calls,
            "visual_calls": self.visual_calls,
            "repair_calls": self.repair_calls,
            "retries": self.retries,
            "failed_calls": self.failed_calls,
            "cache_hits": self.cache_hits,
            "visual_tokens": self.visual_tokens,
            "repair_tokens": self.repair_tokens,
            "total_tokens": self.total_tokens,
            "entries": list(self.entries),
        }
        assert_no_secrets(payload, context="nft_billing_summary")
        return payload


@dataclass(frozen=True)
class TaskScoringContext:
    """Locked per-prompt catalog assets and SDPose/Source-A metadata for NFT group scoring."""

    group: Mapping[str, Any]
    root: Path
    source_canvas: CanvasSpec | None = None
    target_canvas: CanvasSpec | None = None
    foreground: dict | None = None


class GeminiNFTGroupScorer:
    """EditNFT `score(condition, canvas, rows)` adapter backed by Gemini GroupRewardJudge.

    Only decodes the fresh Old-policy `rows` passed by EditNFT._collect. Never samples new
    candidates, never substitutes cached images, never mutates latents, and aborts the entire
    batch if any image read, mapping binding, Gemini reply, or specialist evaluator fails.
    """

    def __init__(
        self,
        *,
        cfg: SemanticRLConfig,
        objective: str,
        pipe,
        client,
        bank,
        group_judge,
        output_root: Path,
        tasks_by_condition_sha: Mapping[str, TaskScoringContext],
        anomaly_guard_required: bool = False,
        expected_required_images: int = 20,
        billing: GroupBillingLedger | None = None,
        decode_fn: Callable[[Any, torch.Tensor, tuple[int, int]], Image.Image] | None = None,
    ):
        if objective not in ("global", "spatial", "joint"):
            raise ValueError(f"Unsupported NFT objective: {objective!r}")
        if cfg.judge.evaluation_mode != "group_workspace":
            raise ValueError("GeminiNFTGroupScorer requires judge.evaluation_mode='group_workspace'")
        self.cfg = cfg
        self.objective = objective
        self.pipe = pipe
        self.client = client
        self.bank = bank
        self.group_judge = group_judge
        self.output_root = Path(output_root)
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.tasks_by_condition_sha = dict(tasks_by_condition_sha)
        self.anomaly_guard_required = bool(anomaly_guard_required)
        self.expected_required_images = int(expected_required_images)
        self.billing = billing if billing is not None else GroupBillingLedger(
            max_total_tokens=cfg.judge.budget.max_total_tokens,
        )
        self.decode_fn = decode_fn or decode_latent
        self.receipts: list[dict[str, Any]] = []
        self._call_index = 0

    def scorer_signature(self) -> dict[str, Any]:
        cli_ver, cli_sha = ("custom", "0" * 64)
        if hasattr(self.group_judge, "_cli_identity"):
            cli_ver, cli_sha = self.group_judge._cli_identity()
        return scorer_signature(self.cfg, self.objective, cli_ver, cli_sha, self.expected_required_images)

    def __call__(self, condition: Condition, canvas: CanvasSpec, rows: tuple[Rollout, ...]):
        self.billing.check_budget()
        if condition.condition_sha256 not in self.tasks_by_condition_sha:
            raise ValueError(f"Unregistered condition_sha256 in GeminiNFTGroupScorer: {condition.condition_sha256}")
        ctx = self.tasks_by_condition_sha[condition.condition_sha256]
        group = ctx.group
        expected_n = self.cfg.rl.group_size
        if len(rows) != expected_n:
            raise ValueError(f"Expected {expected_n} rollout candidates, got {len(rows)}")

        seeds = tuple(r.seed for r in rows)
        if len(set(seeds)) != len(seeds) or any(type(s) is not int for s in seeds):
            raise ValueError("Duplicate or non-integer rollout candidate seeds")
        policies = {r.policy_version for r in rows}
        if len(policies) != 1 or not next(iter(policies)):
            raise ValueError("Rollout candidates must share one nonempty Old policy_version")
        policy = next(iter(policies))
        for idx, row in enumerate(rows):
            if row.condition_sha256 != condition.condition_sha256:
                raise ValueError(f"Candidate {idx} condition_sha256 mismatch")
            if row.replay or row.step_latents or row.schedule.get("sde_steps"):
                raise ValueError(f"NFT scorer requires clean ODE rollouts without SDE replay (candidate {idx})")

        fingerprints_before = _latent_fingerprints(rows)
        hw = tuple(canvas.canvas_hw)
        if tuple(group["hw"]) != hw:
            raise ValueError(f"Catalog hw {tuple(group['hw'])} differs from bound canvas hw {hw}")

        source_canvas = ctx.source_canvas
        target_canvas = ctx.target_canvas or canvas
        source = _asset(ctx.root, group["source"], "source", content_class(group))
        pose = _asset(ctx.root, group["pose"], "pose guide", POSE_UPLOAD_CLASS)
        pairs = correspondence(group)
        foreground = ctx.foreground
        if foreground is None and group.get("foreground"):
            from .catalog import group_foreground
            foreground = group_foreground(ctx.root, group)

        anchors = build_anchors(group["target_people"], hw=hw, cfg=self.cfg.region)
        target = build_reward_target(
            _read_image(source), group["target_people"], self.bank, hw=hw,
            foreground=foreground, target_canvas=target_canvas,
            source_canvas=source_canvas, person_mapping=pairs,
        )
        support = None if target.background is None else target.background.support
        separated = self.cfg.region.credit_protocol != "legacy"
        rubric = generate_rubric(
            self.client, source, pose, task_prompt(group), anchors,
            dynamic=False,
            prompt_version=separated_version(self.cfg.judge) if separated else PROMPT_VERSION,
        )

        self._call_index += 1
        group_dir = self.output_root / f"group_{self._call_index:04d}_{group['group_id']}"
        group_dir.mkdir(parents=True, exist_ok=False)

        images, assets, detections = [], [], []
        candidate_bindings = []
        for idx, row in enumerate(rows):
            image = self.decode_fn(self.pipe, row.final_latent, hw).convert("RGB")
            cand_dir = group_dir / f"{idx:04d}"
            record = save_rollout(cand_dir, image, row, condition, target_canvas=target_canvas)
            asset_rec = rollout_canvas_asset(record)
            asset = ImageAsset("generated", cand_dir / asset_rec["path"], source.upload_class, asset_rec["sha256"])
            try:
                det = self.bank.pose.detect(image)
            except Exception as exc:
                self.billing.record_group_eval(
                    group_id=group["group_id"], policy_version=policy, metrics=None,
                    status="specialist_error", error=f"sdpose_detect_failed:{exc}",
                )
                raise RuntimeError(f"Specialist SDPose evaluator failed on candidate {idx}: {exc}") from exc
            if not isinstance(det, Mapping) or "people" not in det:
                raise RuntimeError(f"Malformed SDPose output on candidate {idx}")
            images.append(image)
            assets.append(asset)
            detections.append(det)
            candidate_bindings.append({
                "candidate_index": idx,
                "candidate_dir": f"{idx:04d}",
                "seed": row.seed,
                "condition_sha256": row.condition_sha256,
                "policy_version": row.policy_version,
                "initial_noise_sha256": row.initial_noise_sha256,
                "trajectory_sha256": record["trajectory"]["sha256"],
                "image_canvas_sha256": asset.sha256,
                "image_output_sha256": record["image"]["sha256"],
            })

        provenance = {
            "schema": "semantic_rl_nft_credit_v1",
            "condition_sha256": condition.condition_sha256,
            "scorer_signature": self.scorer_signature(),
            "person_mapping": pairs,
            "region_order": "target_left_to_right",
            "foreground_method": "segmented_source_a_support" if foreground is not None else "conservative_person_boxes",
        }
        sink: dict[str, Any] = {}
        try:
            batch, global_rewards = score_generated_group(
                self.cfg, group, ctx.root, group_dir,
                condition=condition, source=source, pose=pose, anchors=anchors,
                target=target, support=support, rubric=rubric, pairs=pairs, hw=hw,
                policy=policy, sde_steps=(), seed=seeds[0], provenance=provenance,
                images=images, assets=assets, detections=detections, rollouts=list(rows),
                client=self.client, bank=self.bank, sink=sink,
                source_canvas=source_canvas, group_judge=self.group_judge,
            )
        except Exception as exc:
            ge = sink.get("group_eval")
            self.billing.record_group_eval(
                group_id=group["group_id"], policy_version=policy,
                metrics=None if ge is None else ge.metrics,
                status="error", error=str(exc),
            )
            raise

        group_eval = sink.get("group_eval")
        group_ws = sink.get("group_workspace")
        ordered_cids = sink.get("ordered_cids")
        if group_eval is None or group_eval.status != "ok" or group_ws is None or ordered_cids is None:
            self.billing.record_group_eval(
                group_id=group["group_id"], policy_version=policy,
                metrics=None if group_eval is None else group_eval.metrics,
                status="invalid", error=None if group_eval is None else group_eval.error,
            )
            raise RuntimeError(f"Group judge failed: {None if group_eval is None else group_eval.error}")

        metrics = group_eval.metrics or {}
        read_count = int(metrics.get("required_files_read_count", 0))
        expected_count = int(metrics.get("required_files_expected_count", self.expected_required_images))
        if read_count != self.expected_required_images or expected_count != self.expected_required_images:
            self.billing.record_group_eval(
                group_id=group["group_id"], policy_version=policy, metrics=metrics,
                status="incomplete_reads",
                error=f"required_files_read_count={read_count}, expected={self.expected_required_images}",
            )
            raise ValueError(
                f"Gemini group judge did not read all {self.expected_required_images} required images "
                f"(read={read_count}, expected={expected_count})"
            )

        # Verify strict bijection + asset SHA256 + seed binding after de-anonymization.
        verified_cids = resolve_candidate_mapping(
            group_ws.candidate_mapping,
            expected_count=len(rows),
            expected_asset_shas=[a.sha256 for a in assets],
        )
        if verified_cids != ordered_cids:
            raise ValueError("De-anonymized candidate order mismatch")
        for idx, cid in enumerate(verified_cids):
            entry = group_ws.candidate_mapping[cid]
            if entry.get("seed") != seeds[idx]:
                raise ValueError(f"Candidate seed mismatch for {cid}: {entry.get('seed')} != {seeds[idx]}")
            candidate_bindings[idx]["anonymous_cid"] = cid
            candidate_bindings[idx]["masks_pt_sha256"] = file_sha256(group_dir / f"{idx:04d}" / "masks.pt")

        if _latent_fingerprints(rows) != fingerprints_before:
            raise ValueError("Scoring mutated candidate rollout latents")

        billing_entry = self.billing.record_group_eval(
            group_id=group["group_id"], policy_version=policy, metrics=metrics, status="ok",
        )
        target_id_eligible = any(identity is not None for identity in target.identities)
        target_bg_aligned = target.background is not None
        reserved_masks = sink.get("reserved_masks")
        derived, derived_meta = derive_nft_scores(
            objective=self.objective,
            seeds=seeds,
            region_ids=batch.region_ids,
            masks=batch.masks,
            ungated_masks=torch.stack([credit.masks for credit in sink["credits"]]),
            reserved_masks=reserved_masks,
            count_dispute_policy=self.cfg.region.count_dispute_policy,
            reservation_policy=self.cfg.region.reservation_policy,
            advantages=batch.advantages,
            protected=batch.severe_tokens,
            global_rewards=global_rewards,
            anatomy=batch.anatomy,
            ordered_cids=verified_cids,
            global_weights=self.cfg.rl.global_weights,
            target_identity_eligible=target_id_eligible,
            target_background_aligned=target_bg_aligned,
            anomaly_guard_required=self.anomaly_guard_required,
        )
        receipt = {
            "group_id": group["group_id"],
            "group_dir": str(group_dir),
            "condition_sha256": condition.condition_sha256,
            "policy_version": policy,
            "scorer_signature": self.scorer_signature(),
            "count_dispute_policy": self.cfg.region.count_dispute_policy,
            "reservation_policy": self.cfg.region.reservation_policy,
            "required_files_read_count": read_count,
            "target_identity_eligible": target_id_eligible,
            "target_background_aligned": target_bg_aligned,
            "candidate_bindings": candidate_bindings,
            "ordered_anonymous_ids": verified_cids,
            "billing": billing_entry,
            "derived_meta": derived_meta,
            "credit_json_sha256": file_sha256(group_dir / "credit.json"),
            "credit_pt_sha256": file_sha256(group_dir / "credit.pt"),
        }
        self.receipts.append(receipt)
        return derived


def scorer_signature(cfg, objective, cli_version, cli_sha, expected_images=20):
    count_policy = cfg.region.count_dispute_policy
    res_policy = cfg.region.reservation_policy
    region_cfg_dict = asdict(cfg.region)
    if count_policy == "legacy":
        region_cfg_dict.pop("count_dispute_policy", None)
    if res_policy == "legacy":
        region_cfg_dict.pop("reservation_policy", None)
    use_v4 = count_policy == DUPLICATE_BOX_REVIEW_V2_POLICY
    use_v3 = (not use_v4) and (count_policy != "legacy" or res_policy != "legacy")
    sig = {
        "schema": (
            "gemini_nft_scorer_v4"
            if use_v4
            else ("gemini_nft_scorer_v3" if use_v3 else "gemini_nft_scorer_v2")
        ),
        "reservation": (
            "pre_eligibility_candidate_geometry_union_v1"
            if res_policy != "legacy"
            else "pre_gate_roi_union_v1"
        ),
        "objective": objective, "model": cfg.judge.model, "model_revision": cfg.judge.model_revision,
        "reasoning_effort": cfg.judge.reasoning_effort, "cli_version": cli_version, "cli_sha256": cli_sha,
        "protocol": cfg.judge.group_reward.protocol, "score_mode": cfg.judge.group_reward.score_mode,
        "rank_advantage_weight": cfg.judge.group_reward.rank_advantage_weight,
        "face_hand": cfg.judge.group_reward.face_hand, "expected_required_images": expected_images,
        "global_weights": dict(cfg.rl.global_weights), "region_config": region_cfg_dict,
        "group_reward": asdict(cfg.judge.group_reward),
    }
    if use_v3 or use_v4:
        sig["count_dispute_policy"] = count_policy
        sig["reservation_policy"] = res_policy
    if use_v4:
        sig["pending_count_global_gate"] = "truncate_positive_v1"
        sig["matched_pair_separation_check"] = "body17_distinct_pair_v1"
    return dict(sig, signature_sha256=sha256_json(sig))


def seal_scored_group(receipt, *, purpose):
    """Commit every candidate, raw ROI, trajectory and judge artifact before caching a reference."""
    if purpose not in ("training", "calibration", "acceptance") or receipt["billing"]["status"] != "ok":
        raise ValueError("Only successful training or calibration groups can be committed")
    root = Path(receipt["group_dir"]).resolve(strict=True)
    signature = receipt["scorer_signature"]
    metrics = read_json(root / "judge_results/metrics.json")
    if (metrics.get("model") != signature["model"] or metrics.get("protocol_version") != signature["protocol"]
            or metrics.get("cli_version") != signature["cli_version"] or metrics.get("cli_sha256") != signature["cli_sha256"]
            or signature["protocol"] != FACE_HAND_PROTOCOL or len(receipt["candidate_bindings"]) != 8):
        raise ValueError("Gemini receipt differs from locked scoring protocol")
    count_policy = signature.get("count_dispute_policy", "legacy")
    res_policy = signature.get("reservation_policy", "legacy")
    doc = read_json(root / "credit.json")
    if count_policy != "legacy":
        cg = (doc.get("anatomy") or {}).get("count_guard") or {}
        if doc.get("count_dispute_policy") != count_policy or cg.get("policy") != count_policy:
            raise ValueError("Count dispute policy evidence missing or mismatched before sealing")
    if res_policy != "legacy":
        pt = torch.load(root / "credit.pt", map_location="cpu", weights_only=True)
        if doc.get("reservation_policy") != res_policy or "reserved_masks" not in pt:
            raise ValueError("Independent reservation masks missing before sealing")
    binding = dict(purpose=purpose, group_id=receipt["group_id"], seed=receipt["candidate_bindings"][0]["seed"],
                   policy=receipt["policy_version"], condition=receipt["condition_sha256"], sde=[],
                   protocol=signature["protocol"], scoring_sha256=signature["signature_sha256"])
    write(root / "nft_receipt.json", receipt)
    record = seal(root, binding, status="eligible")
    return dict(group_id=binding["group_id"], path=str(root), sha256=record["sha256"])


def restore_scored_group(ref, *, condition, policy, signature, recipe, purpose):
    """Rebuild both reward channels from the original scored ODE group. No resampling."""
    root = Path(ref["path"])
    record = read_json(root / "bank.commit.json")
    binding = record["binding"]
    if (binding.get("purpose") != purpose or binding["group_id"] != ref["group_id"]
            or binding["policy"] != policy or binding["condition"] != condition.condition_sha256
            or binding["sde"] or binding["scoring_sha256"] != signature["signature_sha256"]):
        raise ValueError("Stored NFT group is for another purpose, policy, condition or scorer")
    batch = restore_batch(root, ref["sha256"], condition, binding)
    receipt = read_json(root / "nft_receipt.json")
    doc = read_json(root / "credit.json")
    if (receipt["scorer_signature"] != signature or doc["scorer_signature"] != signature
            or doc["group_id"] != ref["group_id"] or receipt["required_files_read_count"] != 20
            or doc["credit_sha256"] != record["files"]["credit.pt"]):
        raise ValueError("Invalid scored group provenance")
    count_policy = signature.get("count_dispute_policy", "legacy")
    res_policy = signature.get("reservation_policy", "legacy")
    if count_policy != "legacy":
        if (receipt.get("count_dispute_policy") != count_policy
                or doc.get("count_dispute_policy") != count_policy
                or ((doc.get("anatomy") or {}).get("count_guard") or {}).get("policy") != count_policy):
            raise ValueError("Count dispute policy mismatch when restoring scored group")
    if res_policy != "legacy":
        if receipt.get("reservation_policy") != res_policy or doc.get("reservation_policy") != res_policy:
            raise ValueError("Reservation policy mismatch when restoring scored group")

    mapping_doc = read_json(root / "private/candidate_mapping.json")
    seeds = tuple(r.seed for r in batch.rollouts)
    canvas_shas = []
    for i in range(len(seeds)):
        r_doc = read_json(root / f"{i:04d}/rollout.json")
        asset_rec = rollout_canvas_asset(r_doc)
        canvas_rel = f"{i:04d}/{asset_rec['path']}"
        if canvas_rel not in record["files"] or record["files"][canvas_rel] != asset_rec["sha256"]:
            raise ValueError(f"Candidate {i:04d} canvas image SHA256 mismatch")
        canvas_shas.append(record["files"][canvas_rel])
    verified_cids = resolve_candidate_mapping(
        mapping_doc["mapping"],
        expected_count=len(seeds),
        expected_asset_shas=canvas_shas,
    )
    if (verified_cids != receipt["ordered_anonymous_ids"]
            or (doc.get("anatomy") and doc["anatomy"].get("ordered_ids") != verified_cids)):
        raise ValueError("Candidate anonymous mapping order mismatch in bank")

    cg_candidates = ((doc.get("anatomy") or {}).get("count_guard") or {}).get("candidates")
    raw, reserved_list = [], []
    for i, b in enumerate(receipt["candidate_bindings"]):
        folder = f"{i:04d}"
        cid = verified_cids[i]
        map_entry = mapping_doc["mapping"][cid]
        if (b["seed"] != seeds[i] or b["candidate_dir"] != folder
                or b.get("anonymous_cid") not in (None, cid)
                or map_entry.get("candidate_dir") != folder
                or int(map_entry.get("seed", seeds[i])) != seeds[i]
                or b.get("image_canvas_sha256") not in (None, canvas_shas[i])
                or record["files"][f"{folder}/trajectory.pt"] != b["trajectory_sha256"]
                or record["files"][f"{folder}/image.png"] != b["image_output_sha256"]):
            raise ValueError("Mismatched candidate, trajectory or image in bank")
        if b.get("masks_pt_sha256") is not None and record["files"][f"{folder}/masks.pt"] != b["masks_pt_sha256"]:
            raise ValueError("Candidate masks.pt SHA256 mismatch in bank")
        if count_policy != "legacy":
            if not isinstance(cg_candidates, Mapping) or cid not in cg_candidates:
                raise ValueError(f"Missing count dispute review evidence for {cid}")
            ev_row = cg_candidates[cid]
            if ev_row.get("image_sha256") != canvas_shas[i] or ev_row.get("candidate_index") != i:
                raise ValueError(f"Count dispute review binding mismatch for {cid}")
        item = torch.load(root / folder / "masks.pt", map_location="cpu", weights_only=True)
        if tuple(item["region_ids"]) != batch.region_ids:
            raise ValueError("Inconsistent ROI order")
        raw.append(item["token_masks"])
        if res_policy != "legacy":
            if item.get("reservation_policy") != res_policy or "reserved_masks" not in item:
                raise ValueError(f"Missing verified reserved_masks in {folder}/masks.pt")
            reserved_list.append(item["reserved_masks"])

    reserved_masks = None
    if res_policy != "legacy":
        credit_pt = torch.load(root / "credit.pt", map_location="cpu", weights_only=True)
        if "reserved_masks" not in credit_pt:
            raise ValueError("Missing reserved_masks in credit.pt")
        reserved_masks = torch.stack(reserved_list)
        if not torch.equal(reserved_masks, credit_pt["reserved_masks"]):
            raise ValueError("Tampered or inconsistent reserved_masks between credit.pt and candidate masks.pt")

    scores, derived_meta = derive_nft_scores(
        objective=recipe.objective, seeds=seeds, region_ids=batch.region_ids, masks=batch.masks,
        ungated_masks=torch.stack(raw), reserved_masks=reserved_masks,
        count_dispute_policy=count_policy, reservation_policy=res_policy,
        advantages=batch.advantages, protected=batch.severe_tokens,
        global_rewards=[c["global_rewards"] for c in doc["candidates"]], anatomy=batch.anatomy,
        ordered_cids=verified_cids, global_weights=signature["global_weights"],
        target_identity_eligible=receipt["target_identity_eligible"],
        target_background_aligned=receipt["target_background_aligned"], anomaly_guard_required=recipe.anomaly_guard,
    )
    if count_policy == DUPLICATE_BOX_REVIEW_V2_POLICY:
        recorded_pending = (receipt.get("derived_meta") or {}).get("pending_count_candidates")
        if recorded_pending != derived_meta["pending_count_candidates"]:
            raise ValueError("Restored pending_count_candidates differs from sealed receipt")
    return tuple(batch.rollouts), scores


def _anchors_from_rubric(rubric: Mapping[str, Any]) -> list[RegionSpec]:
    return [
        RegionSpec(
            region_id=row["region_id"],
            person_id=row["person_id"],
            body_part=row["body_part"],
            expected_visible=bool(row["expected_visible"]),
            bbox=None if row.get("bbox") is None else tuple(row["bbox"]),
        )
        for row in rubric["regions"]
    ]


def _auto_find_condition_manifest(bank_dir: Path, group_id: str) -> Path | None:
    """Locate sibling phase1-data conditions/<group_id>/manifest.json if present."""
    for parent in bank_dir.parents:
        direct = parent / "conditions" / group_id / "manifest.json"
        if direct.is_file():
            return direct
        if parent.is_dir():
            for child in sorted(parent.glob("phase1-data-*")):
                cand = child / "conditions" / group_id / "manifest.json"
                if cand.is_file():
                    return cand
    return None


def replay_historical_bank(
    bank_dir: str | Path,
    expected_sha256: str,
    *,
    condition_manifest: str | Path | None = None,
    shuffle_seed: int | None = None,
    region_cfg: RegionConfigSpec | None = None,
    global_weights: Mapping[str, float] | None = None,
    cosine_raw_floor: float = 0.05,
    diagnose_new_policies: bool = False,
) -> dict[str, Any]:
    """Read-only verification replay of a committed historical Rollout Bank.

    Strictly verifies bank.commit.json SHA256 and every consumed file SHA256, then
    recomputes critiques, spatial credits, anatomy gate, and face-hand advantages FROM
    SCRATCH using the validated Gemini raw response + candidate mapping + frozen specialist
    detections (NEVER reading precomputed advantages or face_hand_scores as inputs).
    """
    root = Path(bank_dir).resolve(strict=True)
    commit = read_json(root / "bank.commit.json")
    stored_sha = commit.pop("sha256", None)
    if stored_sha != expected_sha256 or sha256_json(commit) != expected_sha256:
        raise ValueError(f"Historical bank commit SHA256 mismatch: expected {expected_sha256}, got {stored_sha}")
    if commit.get("schema") != "face_hand_bank_v1":
        raise ValueError(f"Unexpected bank schema: {commit.get('schema')}")

    files = commit["files"]

    def _checked_json(rel: str) -> Any:
        path = root / rel
        if rel not in files:
            raise ValueError(f"File {rel!r} missing from bank.commit.json inventory")
        if file_sha256(path) != files[rel]:
            raise ValueError(f"SHA256 mismatch for {rel!r}")
        return read_json(path)

    def _checked_file_sha(rel: str) -> str:
        path = root / rel
        if rel not in files:
            raise ValueError(f"File {rel!r} missing from bank.commit.json inventory")
        actual = file_sha256(path)
        if actual != files[rel]:
            raise ValueError(f"SHA256 mismatch for {rel!r}")
        return actual

    ws_manifest = _checked_json("judge_workspace/manifest.json")
    mapping_doc = _checked_json("private/candidate_mapping.json")
    policy_binding = _checked_json("private/policy_binding.json")
    rubric = _checked_json("rubric.json")
    metrics = _checked_json("judge_results/metrics.json")
    raw_response = _checked_json("judge_results/response_validated.json")
    credit_reference = _checked_json("credit.json")  # Only for frozen specialist detections & final comparison.

    if metrics.get("status") != "ok":
        raise ValueError(f"Historical judge metrics status not ok: {metrics.get('status')}")
    req_read = int(metrics.get("required_files_read_count", 0))
    req_exp = int(metrics.get("required_files_expected_count", 0))
    if req_read != 20 or req_exp != 20:
        raise ValueError(f"Expected 20/20 required files read, got {req_read}/{req_exp}")

    n = len(mapping_doc["mapping"])
    if n != 8:
        raise ValueError(f"Expected 8 candidates in historical bank, got {n}")

    seeds, asset_shas, rollout_records = [], [], []
    for idx in range(n):
        rec = _checked_json(f"{idx:04d}/rollout.json")
        asset_rec = rollout_canvas_asset(rec)
        canvas_sha = _checked_file_sha(f"{idx:04d}/{asset_rec['path']}")
        if asset_rec["sha256"] != canvas_sha:
            raise ValueError(f"Candidate {idx:04d} rollout.json canvas SHA differs from {asset_rec['path']}")
        seeds.append(int(rec["seed"]))
        asset_shas.append(canvas_sha)
        rollout_records.append(rec)

    ordered_cids = resolve_candidate_mapping(
        mapping_doc["mapping"],
        expected_count=n,
        expected_asset_shas=asset_shas,
    )
    for idx, cid in enumerate(ordered_cids):
        entry = mapping_doc["mapping"][cid]
        if int(entry["seed"]) != seeds[idx] or entry["candidate_dir"] != f"{idx:04d}":
            raise ValueError(f"Mapping seed/dir mismatch for {cid} -> {idx:04d}")

    # Optionally shuffle candidate order in response_validated to prove order-invariant restoration!
    response_in = deepcopy(raw_response)
    if shuffle_seed is not None:
        rng = random.Random(shuffle_seed)
        rng.shuffle(response_in["candidates"])

    protocol = ws_manifest["protocol_version"]
    validate_group_response(
        response_in,
        ws_manifest,
        require_evidence=True,
        require_bbox=True,
        allow_null_bbox=True,
        require_score_distribution=True,
        require_overall_ranking=True,
        require_regional_rankings=True,
        allow_ties=True,
        strict_anatomy_gate=True,
    )
    compiled_scores = compile_expected_scores(
        response_in, score_mode="expected", strict_anatomy_gate=True, protocol_version=protocol,
    )
    compiled_rankings = compile_group_rankings(response_in, ws_manifest["read_order"])
    anchors = _anchors_from_rubric(rubric)
    preserve_constraints = rubric.get("criteria", {}).get("preserve_constraints", [])
    critiques, adapted_cids = adapt_group_to_critiques(
        compiled_scores,
        compiled_rankings,
        candidate_mapping=mapping_doc["mapping"],
        anchors=anchors,
        rubric_sha256=policy_binding["rubric_sha256"],
        cache_key=metrics["cache_key"],
        cache_hit=True,
        latency_s=0.0,
        attempts=1,
        usage=None,
        expected_asset_shas=asset_shas,
        preserve_constraints=preserve_constraints,
    )
    assert adapted_cids == ordered_cids

    # Resolve target_people from locked condition manifest so pose_metrics is truly recomputed from SDPose detections.
    hw = tuple(credit_reference["hw"])
    group_id = credit_reference["group_id"]
    cond_manifest_path = Path(condition_manifest) if condition_manifest is not None else _auto_find_condition_manifest(root, group_id)
    if cond_manifest_path is None or not cond_manifest_path.is_file():
        raise ValueError(f"Condition manifest required to recompute SDPose target_poses for {group_id}")
    cond_manifest = read_json(cond_manifest_path)
    target_people = cond_manifest["groups"][0]["target_people"]
    target_poses = tuple(_target_poses(target_people, hw))

    rcfg = region_cfg or RegionConfigSpec(
        credit_protocol="separated",
        visibility_policy="review",
        min_valid=4,
        std_floor=0.05,
        min_confidence=0.5,
        dilate=0.15,
        soft_sigma_px=8.0,
    )

    def _evaluate_for_cfg(active_cfg: RegionConfigSpec):
        loc_credits, loc_details, loc_global_rewards = [], [], []
        detections_list = []
        for idx, critique in enumerate(critiques):
            cand_ref = credit_reference["candidates"][idx]
            detection = cand_ref["pose_detections"]
            detections_list.append(detection)
            references = match_candidate(target_people, detection["people"], anchors, hw=hw, cfg=active_cfg)
            structured = critique.data
            credit = build_spatial_credit(anchors, references, structured, hw=hw, cfg=active_cfg, background_support=None)
            loc_credits.append(credit)
            loc_global_rewards.append(cand_ref["global_rewards"])
            # Build detail strictly from recomputed critique + frozen specialist detection/global_details
            # (NEVER passing precomputed face_hand_scores or precomputed advantage!).
            loc_details.append({
                "candidate": f"{idx:04d}",
                "critique": critique.record(),
                "pose_detections": detection,
                "reference_regions": references,
                "global_rewards": cand_ref["global_rewards"],
                "global_details": cand_ref["global_details"],
                "region_eligibility": credit.reasons,
                **({"reservation_states": dict(credit.reservation_states or {})}
                   if active_cfg.reservation_policy != "legacy" else {}),
            })

        loc_region_ids = tuple(loc_credits[0].region_ids)
        loc_scores = torch.stack([c.scores for c in loc_credits])
        loc_masks = torch.stack([c.masks for c in loc_credits])
        loc_reserved = (
            torch.stack([c.reserved_masks for c in loc_credits])
            if active_cfg.reservation_policy != "legacy"
            else None
        )
        loc_blocked = torch.tensor([severe_regions(c.data, loc_region_ids) for c in critiques], dtype=torch.bool)
        loc_severe = loc_blocked & loc_scores.isfinite() & (loc_masks.sum(-1) > 0)
        loc_extra_prot = torch.stack([
            severe_protection_tokens(anchors, loc_details[i]["reference_regions"], c.data, hw=hw, cfg=active_cfg)
            for i, c in enumerate(critiques)
        ])
        loc_protected = (loc_severe[:, :, None] & (loc_masks > 0)).any(1) | loc_extra_prot

        loc_anatomy = diagnosis(response_in, ordered_cids, n)
        if ws_manifest["person_count"] == 2:
            if active_cfg.count_dispute_policy == "legacy":
                loc_anatomy = count_guard(loc_anatomy, loc_global_rewards, 0.0)
            else:
                loc_anatomy = count_guard(
                    loc_anatomy,
                    loc_global_rewards,
                    0.0,
                    policy=active_cfg.count_dispute_policy,
                    target_people=target_people,
                    detections=detections_list,
                    hw=hw,
                    image_shas=asset_shas,
                )
        loc_failed = torch.tensor([cid in loc_anatomy["failures"] for cid in ordered_cids], dtype=torch.bool)
        loc_adv, loc_attrs, _ = compile_credit(
            loc_region_ids, loc_scores, loc_details, target_poses, hw, active_cfg, loc_severe, loc_failed,
            cosine_raw_floor=cosine_raw_floor,
            anatomy=loc_anatomy if active_cfg.count_dispute_policy != "legacy" else None,
        )
        loc_active = torch.tensor([loc_attrs.get(k, {}).get("active", False) for k in loc_region_ids], dtype=torch.bool)
        loc_masks_active = loc_masks * loc_active.view(1, -1, 1)
        return (
            loc_region_ids, loc_scores, loc_masks, loc_masks_active, loc_reserved,
            loc_protected, loc_anatomy, loc_adv, loc_details, loc_global_rewards,
        )

    (
        region_ids, scores_tensor, masks_tensor, masks_active, reserved_tensor,
        protected, anatomy, recomputed_adv, recomputed_details, global_rewards,
    ) = _evaluate_for_cfg(rcfg)

    # Compare recomputed advantages against credit.json["advantage"]
    ref_region_ids = tuple(credit_reference["region_ids"])
    if ref_region_ids != region_ids:
        raise ValueError(f"Region ID order mismatch: {region_ids} != {ref_region_ids}")
    ref_adv = torch.tensor(credit_reference["advantage"], dtype=torch.float32)
    abs_diff = (recomputed_adv - ref_adv).abs()
    max_abs_diff = float(abs_diff.max().item())

    # Derive all 3 NFT inputs from this single replayed response
    seed_tuple = tuple(seeds)
    target_id_eligible = any(
        d["global_details"].get("id_eligible", 0) > 0 for d in recomputed_details
    )
    target_bg_aligned = all(
        d["global_details"].get("background_status") == "aligned" for d in recomputed_details
    )
    derived_global, global_meta = derive_nft_scores(
        objective="global", seeds=seed_tuple, region_ids=region_ids, masks=masks_active,
        advantages=recomputed_adv, protected=protected, global_rewards=global_rewards,
        anatomy=anatomy, ordered_cids=ordered_cids, global_weights=global_weights,
        count_dispute_policy=rcfg.count_dispute_policy, reservation_policy=rcfg.reservation_policy,
        target_identity_eligible=target_id_eligible, target_background_aligned=target_bg_aligned,
    )
    derived_spatial, _ = derive_nft_scores(
        objective="spatial", seeds=seed_tuple, region_ids=region_ids, masks=masks_active,
        ungated_masks=masks_tensor, reserved_masks=reserved_tensor,
        count_dispute_policy=rcfg.count_dispute_policy, reservation_policy=rcfg.reservation_policy,
        advantages=recomputed_adv, protected=protected, global_rewards=global_rewards,
        anatomy=anatomy, ordered_cids=ordered_cids, global_weights=global_weights,
        target_identity_eligible=target_id_eligible, target_background_aligned=target_bg_aligned,
    )
    derived_joint, _ = derive_nft_scores(
        objective="joint", seeds=seed_tuple, region_ids=region_ids, masks=masks_active,
        ungated_masks=masks_tensor, reserved_masks=reserved_tensor,
        count_dispute_policy=rcfg.count_dispute_policy, reservation_policy=rcfg.reservation_policy,
        advantages=recomputed_adv, protected=protected, global_rewards=global_rewards,
        anatomy=anatomy, ordered_cids=ordered_cids, global_weights=global_weights,
        target_identity_eligible=target_id_eligible, target_background_aligned=target_bg_aligned,
    )

    new_policy_diagnostics = None
    if diagnose_new_policies:
        from dataclasses import replace as _dc_replace
        new_policy_diagnostics = {}
        variants = (
            ("legacy", "legacy", "legacy"),
            ("count_only", "duplicate_box_review_v1", "legacy"),
            ("count_v2_only", DUPLICATE_BOX_REVIEW_V2_POLICY, "legacy"),
            ("reservation_only", "legacy", "pre_eligibility_union_v1"),
            ("both_repairs", "duplicate_box_review_v1", "pre_eligibility_union_v1"),
            ("both_repairs_v2", DUPLICATE_BOX_REVIEW_V2_POLICY, "pre_eligibility_union_v1"),
        )
        for label, c_pol, r_pol in variants:
            v_cfg = _dc_replace(rcfg, count_dispute_policy=c_pol, reservation_policy=r_pol)
            (
                v_rids, _, v_masks, v_masks_act, v_res,
                v_prot, v_anat, v_adv, v_details, _,
            ) = _evaluate_for_cfg(v_cfg)
            cg_v = v_anat.get("count_guard") or {}
            local_cols = [j for j, name in enumerate(v_rids) if name.endswith((":face", "_hand", ":interaction"))]
            base_res = (v_masks[:, local_cols] > 0).any(1) | v_prot
            final_res = base_res | ((v_res[:, local_cols] > 0).any(1) if v_res is not None else False)
            new_policy_diagnostics[label] = {
                "count_dispute_policy": c_pol,
                "reservation_policy": r_pol,
                "cleared_duplicate_boxes": list(cg_v.get("cleared_duplicate_boxes", ())),
                "pending_review": list(cg_v.get("pending_review", ())),
                "confirmed_count_errors": list(cg_v.get("confirmed", ())),
                "active_positive_hand_slots": int(sum(
                    1 for i in range(n) for j, name in enumerate(v_rids)
                    if name.endswith("_hand") and float(v_adv[i, j]) > 1e-6 and bool(v_masks_act[i, j].any())
                )),
                "reserved_token_counts": [int(final_res[i].sum().item()) for i in range(n)],
                "extra_reserved_token_counts": [int((final_res[i] & ~base_res[i]).sum().item()) for i in range(n)],
                "advantages": v_adv.tolist(),
            }

    per_candidate_table = []
    for idx, cid in enumerate(ordered_cids):
        adv_map = {rid: float(recomputed_adv[idx, j].item()) for j, rid in enumerate(region_ids)}
        ref_map = {rid: float(ref_adv[idx, j].item()) for j, rid in enumerate(region_ids)}
        per_candidate_table.append({
            "anonymous_cid": cid,
            "candidate_dir": f"{idx:04d}",
            "true_index": idx,
            "seed": seeds[idx],
            "image_canvas_sha256": asset_shas[idx],
            "raw_global_score": float(derived_global[seeds[idx]]),
            "recomputed_advantages": adv_map,
            "reference_advantages": ref_map,
            "max_abs_diff": float(abs_diff[idx].max().item()),
        })

    return {
        "schema": "historical_bank_replay_verification_v1",
        "mode": "readonly_historical_replay_no_online_update",
        "bank_dir": str(root),
        "bank_sha256": expected_sha256,
        "group_id": group_id,
        "policy_version": commit["binding"]["policy"],
        "count_dispute_policy": rcfg.count_dispute_policy,
        "reservation_policy": rcfg.reservation_policy,
        "shuffle_seed": shuffle_seed,
        "required_files_read": f"{req_read}/{req_exp}",
        "candidates_matched": len(ordered_cids),
        "region_ids": list(region_ids),
        "max_abs_advantage_diff": max_abs_diff,
        "within_1e4_tolerance": max_abs_diff <= 1e-4,
        "within_1e6_tolerance": max_abs_diff <= 1e-6,
        "global_formula": global_meta["global_formula"],
        "derived_shapes": {
            "global_seeds": len(derived_global),
            "spatial_masks": list(derived_spatial.masks.shape),
            "joint_global_seeds": len(derived_joint.global_scores),
            "joint_masks": list(derived_joint.regions.masks.shape),
            "joint_reserved_masks": None if derived_joint.regions.reserved_masks is None else list(derived_joint.regions.reserved_masks.shape),
        },
        "candidates": per_candidate_table,
        **({"new_policy_diagnostics": new_policy_diagnostics} if new_policy_diagnostics is not None else {}),
    }
