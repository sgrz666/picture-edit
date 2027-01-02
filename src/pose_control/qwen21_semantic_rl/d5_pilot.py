"""Isolated Arm D five-step pilot (`1x8x4x5`) contracts, pre-request budgets, resume recovery, and hand-signal auditing.

Keeps single-group acceptance (`updates=1`) and formal six-arm guards untouched.
Provides:
  - Locked D5 pilot manifest (`EditRecipe.pilot("joint", updates=5, prompts=1)`, fixed root seed 2027010100,
    5-pair training order digest, 40 candidate seeds, zero visual retry + pre-request repair budget gating).
  - Persistent SQLite pre-request budget (`PersistentRequestBudget`) enforcing hard visual/repair/token caps
    BEFORE issuing requests, charging failed attempts, surviving restarts, and logging every attempt.
  - Four fault-recovery states (scored-bank ready, weights written before ledger commit, ledger committed with
    incomplete checkpoint, evaluation interrupted) plus ambiguous pending-request hard stop.
  - Per-hand learning signal breakdown separating topology activation from texture-only activation, and hard stop
    with full现场 preservation when effective hand gradient is absent.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import time
from typing import Any

import torch

from .checkpoint import COMMIT_FILENAME
from .config import assert_no_secrets, sha256_json
from .edit_nft import EditNFT, EditRecipe, rollout_version
from .lora import lora_parameters_digest
from .nft_ablation import (
    AblationArmSpec,
    BatchResumeLedger,
    UnbilledGroupError,
    _check_sha256,
    _verify_against_lock,
    _verify_outer_inner_consistency,
    canonical_matrix_digest,
    run_nft_batch,
)
from .nft_calibration import (
    MIN_TRAIN_GROUPS,
    build_velocity_calibration,
    load_and_verify_calibration,
    measure_proposal,
)
from .nft_scoring import restore_scored_group
from .nft_validation_gate import GateStateTracker, evaluate_combined_gate
from .rollout_bank import verify as verify_bank


D5_PILOT_SCHEMA = "diffusion_nft_d5_pilot_v1"
D5_PILOT_ROOT_SEED = 2027010100
D5_PILOT_UPDATES = 5
D5_PILOT_CANDIDATES = 8
D5_PILOT_CHECK_SCHEDULE = (1, 5)
D5_PILOT_SUPPLEMENT_SEEDS = (2027010201, 2027010202)
D5_PILOT_EXPECTED_ORDER_SHA = "25870dff806bfdb5857a68b9a88eececd851776be14d189339509ec86c283f4b"
D5_PILOT_EXPECTED_SCORER_SHA = "2efd581d1f587b5281490182639799f2eb37bab57a23fa07a720ed6a0784f6fe"
D5_PILOT_DEFAULT_TRAIN_IDS = (
    "author4_pair_808_6426fda6",
    "pair_046_6a9ba735",
    "author5_pair_188_6831a9f5",
    "author6_pair_226_6871ee96",
    "author5_pair_115_65f57d79",
)
HAND_SLOTS = ("p1:left_hand", "p1:right_hand", "p2:left_hand", "p2:right_hand")
INTERACTION_SLOT = "p1_p2:interaction"


class BudgetExhaustedError(RuntimeError):
    """Raised BEFORE issuing an external visual or numeric-repair request when quota is exhausted."""


class RepairBudgetExhaustedError(BudgetExhaustedError):
    """Raised BEFORE issuing a numeric repair request when repair quota is zero or exhausted."""


class AmbiguousRecoveryError(RuntimeError):
    """Raised when disk state cannot be verified unambiguously during resume recovery."""


class IncompleteCheckpointError(RuntimeError):
    """Raised when ledger reports a committed update whose checkpoint is missing or corrupted."""


class NoEffectiveHandGradientError(RuntimeError):
    """Raised when a D5 step produces zero effective hand gradient; stops without resampling."""


class BaselineDriftError(RuntimeError):
    """Raised when Step 1 and Step 5 baseline (SFT or Step16) evaluation images drift in SHA256."""


def d5_pilot_recipe() -> EditRecipe:
    """Locked Arm D five-step pilot recipe (`EditRecipe.pilot('joint', updates=5, prompts=1)`)."""
    return EditRecipe.pilot(
        "joint",
        updates=D5_PILOT_UPDATES,
        prompts=1,
        candidates=D5_PILOT_CANDIDATES,
        times=4,
        beta=1.0,
        clip=1.0,
        lr=1e-5,
        reference_weight=1e-4,
        old_interval=1,
        old_schedule="linear",
        global_share=0.35,
        stage_weighting="uniform",
        anomaly_guard=False,
    )


def d5_pilot_candidate_seeds(root_seed: int = D5_PILOT_ROOT_SEED, *, updates: int = D5_PILOT_UPDATES,
                             candidates: int = D5_PILOT_CANDIDATES) -> list[list[int]]:
    """Return per-step candidate seeds matching EditNFT._collect / run_nft_batch single-offset convention."""
    if type(root_seed) is not int or root_seed < 0:
        raise ValueError("root_seed must be a non-negative integer")
    return [
        [root_seed + step_idx * candidates + j for j in range(candidates)]
        for step_idx in range(updates)
    ]


def training_order_digest(
    train_pairs: Sequence[tuple[str, str]],
    *,
    root_seed: int = D5_PILOT_ROOT_SEED,
    candidates: int = D5_PILOT_CANDIDATES,
) -> str:
    """Canonical SHA256 of [[pair_id, manifest_sha256, first_seed], ...] across the 5-step sequence."""
    rows = [
        [str(pid), str(msha), int(root_seed + idx * candidates)]
        for idx, (pid, msha) in enumerate(train_pairs)
    ]
    return sha256_json(rows)


def build_d5_pilot_manifest(
    *,
    base_manifest_sha256: str,
    parent_lora_sha256: str,
    parent_lora_path: str,
    parent_lora_tensor_digest: str,
    parent_commit_sha256: str,
    parent_stage: str,
    sft_baseline_sha256: str,
    train_pairs: Sequence[tuple[str, str]],
    validation_sha256: str,
    regression_sha256: str,
    test_sha256: str,
    reward_protocol: str,
    judge_model: str = "gemini-helium-high",
    cli_version: str = "agy-1.5.30",
    cli_sha256: str,
    global_formula_sha256: str,
    config_signature: str,
    validation_gate_sha256: str,
    lineage_sha256: str,
    velocity_calibration_sha256: str | None = None,
    calibration_status: str = "pending_stage_d_recalibration",
    root_seed: int = D5_PILOT_ROOT_SEED,
    eval_seed: int = 20261214,
    schema_retries: int = 0,
    repair_scores: bool = True,
    max_visual_requests: int = 5,
    max_repair_requests: int = 0,
    max_total_tokens: int = 30_000_000,
    include_supplement_eval: bool = True,
    supplement_8_digest_sha256: str | None = None,
) -> dict[str, Any]:
    """Build and validate a separately signed manifest for isolated Arm D 5-step pilot (`1x8x4x5`)."""
    for val, name in (
        (base_manifest_sha256, "base_manifest_sha256"),
        (parent_lora_sha256, "parent_lora_sha256"),
        (parent_lora_tensor_digest, "parent_lora_tensor_digest"),
        (parent_commit_sha256, "parent_commit_sha256"),
        (sft_baseline_sha256, "sft_baseline_sha256"),
        (validation_sha256, "validation_sha256"),
        (regression_sha256, "regression_sha256"),
        (test_sha256, "test_sha256"),
        (cli_sha256, "cli_sha256"),
        (global_formula_sha256, "global_formula_sha256"),
        (config_signature, "config_signature"),
        (validation_gate_sha256, "validation_gate_sha256"),
        (lineage_sha256, "lineage_sha256"),
    ):
        _check_sha256(val, name)
    if velocity_calibration_sha256 is not None:
        _check_sha256(velocity_calibration_sha256, "velocity_calibration_sha256")
    if supplement_8_digest_sha256 is not None:
        _check_sha256(supplement_8_digest_sha256, "supplement_8_digest_sha256")
    if len(train_pairs) != D5_PILOT_UPDATES:
        raise ValueError(f"D5 pilot requires exactly {D5_PILOT_UPDATES} training pairs")
    pids = [p[0] for p in train_pairs]
    if len(set(pids)) != D5_PILOT_UPDATES:
        raise ValueError("D5 pilot training pair IDs must be distinct")
    for pid, msha in train_pairs:
        if not isinstance(pid, str) or not pid.strip():
            raise ValueError("Invalid training pair_id")
        _check_sha256(msha, f"train_pair:{pid}:manifest_sha256")
    if schema_retries != 0:
        raise ValueError("D5 pilot requires zero visual retries (judge.schema_retries=0)")
    if repair_scores is not True:
        raise ValueError("D5 pilot keeps repair_scores=True to preserve scorer signature; gate via max_repair_requests")
    if max_visual_requests < 1 or max_visual_requests > 5:
        raise ValueError("D5 pilot visual request cap must be in 1..5")
    if type(max_repair_requests) is not int or max_repair_requests < 0:
        raise ValueError("max_repair_requests must be a non-negative integer")

    recipe = d5_pilot_recipe()
    arm_d = AblationArmSpec(
        arm_id="D",
        name="D_全局加空间联合NFT_五步小试",
        goal="同父权重连续五步更新与第1/5步门禁及双seed补充评测",
        algorithm="edit_nft",
        sampler="ode",
        sde_steps=(),
        lora_rank=32,
        resolution_policy="native_pad_32",
        updates=D5_PILOT_UPDATES,
        prompts=1,
        candidates=D5_PILOT_CANDIDATES,
        steps=40,
        eval_steps=40,
        lr=1e-5,
        reference_weight=1e-4,
        calibration_kind="velocity_mse_by_position",
        recipe=recipe,
    )
    per_step_seeds = d5_pilot_candidate_seeds(root_seed)
    all_40_seeds = [s for row in per_step_seeds for s in row]
    schedule_entries = [
        {
            "step": idx + 1,
            "pair_id": pid,
            "manifest_sha256": msha,
            "first_seed": per_step_seeds[idx][0],
            "candidate_seeds": per_step_seeds[idx],
        }
        for idx, (pid, msha) in enumerate(train_pairs)
    ]
    order_sha = training_order_digest(train_pairs, root_seed=root_seed)
    supp_images = 32 if include_supplement_eval else 0

    manifest: dict[str, Any] = {
        "schema": D5_PILOT_SCHEMA,
        "run_mode": "d5_pilot",
        "production_eligible": False,
        "base_manifest_sha256": base_manifest_sha256,
        "parent_lora": {
            "path": parent_lora_path,
            "file_sha256": parent_lora_sha256,
            "tensor_digest": parent_lora_tensor_digest,
            "commit_sha256": parent_commit_sha256,
            "stage": parent_stage,
        },
        "sft_baseline_sha256": sft_baseline_sha256,
        "lineage_sha256": lineage_sha256,
        "config_signature": config_signature,
        "validation_gate_sha256": validation_gate_sha256,
        "check_schedule": list(D5_PILOT_CHECK_SCHEDULE),
        "root_seed": int(root_seed),
        "seed": int(root_seed),
        "seed_offset_policy": "single_offset_in_sampler_only",
        "all_candidate_seeds": all_40_seeds,
        "training_order": schedule_entries,
        "training_order_sha256": order_sha,
        "datasets": {
            "validation_sha256": validation_sha256,
            "regression_sha256": regression_sha256,
            "test_sha256": test_sha256,
            "supplement_8_digest_sha256": supplement_8_digest_sha256,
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
            "schema_retries": 0,
            "repair_scores": True,
        },
        "calibration": {
            "status": calibration_status if velocity_calibration_sha256 is None else "calibrated",
            "velocity_calibration_sha256": velocity_calibration_sha256,
            "applicable_updates": D5_PILOT_UPDATES,
        },
        "budget": {
            "updates": D5_PILOT_UPDATES,
            "training_candidates": 40,
            "backward_calls": 160,
            "velocity_audits": 40,
            "gate_eval_images": 144,
            "supplement_eval_images": supp_images,
            "total_new_images_cap": 40 + 144 + supp_images,
            "max_visual_requests": int(max_visual_requests),
            "max_repair_requests": int(max_repair_requests),
            "max_total_tokens": int(max_total_tokens),
            "count_failed_requests": True,
            "forbid_auto_retry": True,
        },
        "eval_seed": int(eval_seed),
        "supplement_eval_seeds": list(D5_PILOT_SUPPLEMENT_SEEDS),
        "arm": arm_d.to_dict(),
    }
    manifest["matrix_sha256"] = canonical_matrix_digest(manifest)
    validate_d5_pilot_manifest(manifest)
    return manifest


def validate_d5_pilot_manifest(
    manifest: Mapping[str, Any],
    *,
    expected_lock: Mapping[str, Any] | None = None,
    expected_matrix_sha256: str | None = None,
    require_calibrated: bool = False,
) -> dict[str, Any]:
    if manifest.get("schema") != D5_PILOT_SCHEMA or manifest.get("run_mode") != "d5_pilot":
        raise ValueError("Expected D5 pilot manifest schema")
    if manifest.get("production_eligible") is not False:
        raise ValueError("D5 pilot weights cannot be marked production_eligible")
    stored = manifest.get("matrix_sha256")
    computed = canonical_matrix_digest(manifest)
    if stored != computed:
        raise ValueError(f"D5 pilot manifest SHA256 mismatch: stored={stored}, computed={computed}")
    if expected_matrix_sha256 is not None and computed != expected_matrix_sha256:
        raise ValueError("D5 pilot manifest SHA256 differs from locked digest")
    if expected_lock is not None:
        _verify_against_lock(manifest, expected_lock, is_single_group=True)
        for key in ("training_order_sha256", "check_schedule", "budget", "validation_gate_sha256"):
            if key in expected_lock and manifest.get(key) != expected_lock[key]:
                raise ValueError(f"D5 manifest field {key!r} differs from independent lock")

    arm = manifest.get("arm")
    if not isinstance(arm, Mapping) or arm.get("arm_id") != "D" or arm.get("algorithm") != "edit_nft":
        raise ValueError("D5 pilot is restricted to Arm D (edit_nft)")
    recipe = arm.get("recipe")
    if not isinstance(recipe, Mapping):
        raise ValueError("D5 pilot Arm D requires an EditRecipe")
    _verify_outer_inner_consistency(arm, recipe)
    parsed = EditRecipe(**recipe)
    expected_recipe = d5_pilot_recipe()
    if parsed != expected_recipe or arm.get("lora_rank") != 32:
        raise ValueError("D5 pilot Arm D recipe violated locked 1x8x4x5 contract")

    scoring = manifest.get("scoring") or {}
    if scoring.get("schema_retries") != 0 or scoring.get("repair_scores") is not True:
        raise ValueError("D5 pilot scoring must lock schema_retries=0 and repair_scores=True")
    if manifest.get("check_schedule") != list(D5_PILOT_CHECK_SCHEDULE):
        raise ValueError("D5 pilot check_schedule must be [1, 5]")

    root_seed = manifest.get("root_seed")
    expected_per_step = d5_pilot_candidate_seeds(root_seed)
    expected_flat = [s for row in expected_per_step for s in row]
    if manifest.get("all_candidate_seeds") != expected_flat or len(expected_flat) != 40:
        raise ValueError("D5 pilot candidate seeds violate single-offset root_seed layout")
    order = manifest.get("training_order") or []
    if len(order) != D5_PILOT_UPDATES:
        raise ValueError("D5 pilot must pin exactly 5 ordered training pairs")
    pairs = []
    for idx, entry in enumerate(order):
        if (entry.get("step") != idx + 1 or entry.get("first_seed") != expected_per_step[idx][0]
                or entry.get("candidate_seeds") != expected_per_step[idx]):
            raise ValueError(f"D5 pilot training_order seed/step mismatch at index {idx}")
        pairs.append((entry["pair_id"], entry["manifest_sha256"]))
    if training_order_digest(pairs, root_seed=root_seed) != manifest.get("training_order_sha256"):
        raise ValueError("D5 pilot training_order_sha256 mismatch")

    cal = manifest.get("calibration") or {}
    if require_calibrated:
        _check_sha256(cal.get("velocity_calibration_sha256"), "calibration.velocity_calibration_sha256")
        if cal.get("status") != "calibrated":
            raise ValueError("Live D5 pilot requires verified 5-step velocity calibration")

    return {
        "schema": D5_PILOT_SCHEMA,
        "matrix_sha256": computed,
        "training_order_sha256": manifest["training_order_sha256"],
        "arm": "D",
    }


class PersistentRequestBudget:
    """SQLite-persisted pre-request quota gate.

    Authorizes BEFORE any external call, records every attempt (including failures) atomically,
    retains cumulative usage across process restarts, and enforces separate hard caps for visual
    requests and numeric-repair requests.
    """

    SCHEMA = "nft_persistent_request_budget_v1"

    def __init__(
        self,
        path: Path,
        *,
        scope: str,
        max_visual_calls: int = 5,
        max_repair_calls: int = 0,
        max_total_tokens: int = 30_000_000,
    ):
        self.path = Path(path)
        self.scope = str(scope)
        self._revision: str | None = None
        if self.path.is_file():
            self.state = self._load()
            if (self.state.get("schema") != self.SCHEMA or self.state.get("scope") != self.scope
                    or self.state.get("max_visual_calls") != int(max_visual_calls)
                    or self.state.get("max_repair_calls") != int(max_repair_calls)
                    or self.state.get("max_total_tokens") != int(max_total_tokens)):
                raise ValueError("Persistent request budget scope or caps changed across restart")
        else:
            self.state = {
                "schema": self.SCHEMA,
                "scope": self.scope,
                "max_visual_calls": int(max_visual_calls),
                "max_repair_calls": int(max_repair_calls),
                "max_total_tokens": int(max_total_tokens),
                "visual_attempts": 0,
                "repair_attempts": 0,
                "failed_attempts": 0,
                "succeeded_attempts": 0,
                "total_tokens": 0,
                "attempts": [],
            }
            self.save()

    def _load(self) -> dict[str, Any]:
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT payload, digest FROM budget WHERE id = 1").fetchone()
        if not row:
            raise ValueError("Missing persisted budget row")
        data = json.loads(row[0])
        self._revision = row[1]
        if self._revision != sha256_json(data):
            raise ValueError("Persistent request budget SHA256 mismatch")
        return data

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        assert_no_secrets(self.state, context="nft_persistent_request_budget")
        payload = json.dumps(self.state, ensure_ascii=False, allow_nan=False)
        digest = sha256_json(self.state)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS budget (id INTEGER PRIMARY KEY, payload TEXT, digest TEXT)")
            if self._revision is None:
                cur = db.execute("INSERT OR IGNORE INTO budget VALUES (1, ?, ?)", (payload, digest))
            else:
                cur = db.execute(
                    "UPDATE budget SET payload=?, digest=? WHERE id=1 AND digest=?",
                    (payload, digest, self._revision),
                )
            if cur.rowcount != 1:
                raise RuntimeError("Request budget changed concurrently in another process")
        self._revision = digest

    def authorize_request(
        self,
        *,
        kind: str,
        group_id: str,
        attempt: int = 1,
        repair_attempt: int | None = None,
    ) -> str:
        """Check remaining quota BEFORE calling external service and persist the attempt immediately."""
        if kind not in ("visual", "numeric_patch"):
            raise ValueError(f"Unsupported request kind: {kind!r}")
        if self.state["total_tokens"] >= self.state["max_total_tokens"]:
            raise BudgetExhaustedError(
                f"Pre-request token budget exhausted: {self.state['total_tokens']} >= {self.state['max_total_tokens']}"
            )
        if kind == "numeric_patch":
            if self.state["repair_attempts"] >= self.state["max_repair_calls"]:
                raise RepairBudgetExhaustedError(
                    f"Pre-request numeric repair quota exhausted: "
                    f"{self.state['repair_attempts']} >= {self.state['max_repair_calls']}"
                )
            self.state["repair_attempts"] += 1
        else:
            if self.state["visual_attempts"] >= self.state["max_visual_calls"]:
                raise BudgetExhaustedError(
                    f"Pre-request visual quota exhausted: "
                    f"{self.state['visual_attempts']} >= {self.state['max_visual_calls']}"
                )
            self.state["visual_attempts"] += 1

        req_id = f"req_{len(self.state['attempts']) + 1:04d}"
        self.state["attempts"].append({
            "request_id": req_id,
            "kind": kind,
            "group_id": str(group_id),
            "attempt": int(attempt),
            "repair_attempt": repair_attempt,
            "status": "dispatched",
            "tokens": 0,
            "error": None,
            "ts_utc": round(time.time(), 3),
        })
        self.save()
        return req_id

    def record_result(self, request_id: str, *, status: str, tokens: int = 0, error: str | None = None) -> None:
        if status not in ("succeeded", "failed"):
            raise ValueError(f"Invalid request result status: {status!r}")
        tok = int(tokens or 0)
        if tok < 0:
            raise ValueError("Negative token count")
        for rec in reversed(self.state["attempts"]):
            if rec["request_id"] == request_id:
                if rec["status"] != "dispatched":
                    raise RuntimeError(f"Request {request_id} already finalized as {rec['status']}")
                rec["status"] = status
                rec["tokens"] = tok
                rec["error"] = error
                self.state["total_tokens"] += tok
                if status == "succeeded":
                    self.state["succeeded_attempts"] += 1
                else:
                    self.state["failed_attempts"] += 1
                self.save()
                return
        raise KeyError(f"Unknown request_id: {request_id}")

    def summary(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "scope": self.scope,
            "max_visual_calls": self.state["max_visual_calls"],
            "max_repair_calls": self.state["max_repair_calls"],
            "max_total_tokens": self.state["max_total_tokens"],
            "visual_attempts": self.state["visual_attempts"],
            "repair_attempts": self.state["repair_attempts"],
            "remaining_visual_calls": self.state["max_visual_calls"] - self.state["visual_attempts"],
            "remaining_repair_calls": self.state["max_repair_calls"] - self.state["repair_attempts"],
            "succeeded_attempts": self.state["succeeded_attempts"],
            "failed_attempts": self.state["failed_attempts"],
            "in_flight_attempts": sum(1 for a in self.state["attempts"] if a["status"] == "dispatched"),
            "total_tokens": self.state["total_tokens"],
            "attempts": list(self.state["attempts"]),
        }


def calibrate_d5_from_banks(
    *,
    pipe,
    conditions: Sequence[tuple[Any, Any]],
    bank_refs: Sequence[Mapping[str, Any]],
    base_sha256: str,
    parent_lora_file_sha256: str,
    parent_lora_digest: str,
    lora_rank: int,
    signature: Mapping[str, Any],
    allowed_train_ids: Sequence[str],
    excluded_validation_ids: Sequence[str] = (),
    excluded_test_ids: Sequence[str] = (),
    p95_multiplier: float = 3.0,
    max_multiplier: float = 2.0,
    notes: str = "D5 pilot (updates=5, prompts=1) recalibration on verified calibration banks with rollback",
) -> dict[str, Any]:
    """Measure reversible proposals under `EditRecipe.pilot('joint', updates=5, prompts=1)` on verified calibration banks."""
    recipe = d5_pilot_recipe()
    ids = [str(ref["group_id"]) for ref in bank_refs]
    shas = [str(ref["sha256"]) for ref in bank_refs]
    if (len(ids) < MIN_TRAIN_GROUPS or len(ids) != len(set(ids)) or len(set(shas)) != len(ids)
            or len(conditions) != len(bank_refs) or not set(ids).issubset(set(allowed_train_ids))):
        raise ValueError("Calibration requires >=4 distinct training-only calibration banks")
    policy = rollout_version(base_sha256, parent_lora_digest, 0)
    for ref in bank_refs:
        record = verify_bank(Path(ref["path"]), ref["sha256"])
        binding = record["binding"]
        if (binding.get("purpose") != "calibration" or binding["group_id"] != ref["group_id"]
                or binding["scoring_sha256"] != signature["signature_sha256"] or binding["policy"] != policy):
            raise ValueError("Calibration bank purpose, group, scorer or Old policy mismatch")
    if lora_parameters_digest(pipe.transformer) != parent_lora_digest:
        raise ValueError("Calibration parent tensor digest mismatch")
    if len({c.condition_sha256 for c, _ in conditions}) != len(ids):
        raise ValueError("Repeated calibration condition")

    measurements: dict[int, list[float]] = {p: [] for p in range(recipe.steps)}
    for idx, ref in enumerate(bank_refs):
        cond, canvas = conditions[idx]
        rows, scores = restore_scored_group(
            ref, condition=cond, policy=policy, signature=signature, recipe=recipe, purpose="calibration",
        )
        values = measure_proposal(pipe, recipe, base_sha256, signature["signature_sha256"], [(cond, canvas, rows, scores)])
        for pos, samples in values.items():
            measurements[pos].extend(samples)

    provenance = dict(
        recipe=recipe,
        lora_rank=lora_rank,
        base_manifest_sha256=base_sha256,
        parent_lora_file_sha256=parent_lora_file_sha256,
        parent_lora_digest=parent_lora_digest,
        scoring_sha256=signature["signature_sha256"],
    )
    cal_doc = build_velocity_calibration(
        measurements,
        **provenance,
        training_pair_ids=ids,
        bank_shas=shas,
        excluded_validation_ids=excluded_validation_ids,
        excluded_test_ids=excluded_test_ids,
        p95_multiplier=p95_multiplier,
        max_multiplier=max_multiplier,
        notes=notes,
    )
    load_and_verify_calibration(
        cal_doc, **provenance, require_real=True, allowed_train_ids=allowed_train_ids,
        expected_sha256=cal_doc["calibration_sha256"],
    )
    return {
        "calibration": cal_doc,
        "raw_measurements_by_position": {str(k): list(v) for k, v in sorted(measurements.items())},
        "total_measurements": sum(len(v) for v in measurements.values()),
        "external_calls": 0,
        "committed_updates": 0,
    }


def summarize_step_learning_signals(
    *,
    step: int,
    pair_id: str,
    step_receipt: Mapping[str, Any],
    credit_audit: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build per-hand learning signal audit distinguishing topology vs texture-only activation and checking hand gradient."""
    regional_list = step_receipt.get("regional") or []
    reg = regional_list[0] if regional_list else {}
    region_ids = list(reg.get("region_ids") or ())
    weights_matrix = reg.get("weights") or []
    adv_matrix = reg.get("advantages") or []
    diag = reg.get("diagnostics") or {}
    cov = diag.get("coverage") or {}
    grads = step_receipt.get("gradients") or {}
    grad_norms = grads.get("norms") or {}
    audit_map = credit_audit or {}

    slot_idx = {name: i for i, name in enumerate(region_ids)}
    per_hand: dict[str, dict[str, Any]] = {}
    any_topology_active = False
    any_texture_only = False
    effective_hand_slots: list[str] = []
    hand_grad_norms: list[float] = []

    for slot in HAND_SLOTS:
        ca = audit_map.get(slot) or {}
        per_ch = ca.get("per_channel") or {}
        raw_scores = ca.get("raw_scores") or []
        assessable_n = sum(x is not None for x in raw_scores) if raw_scores else (
            int((diag.get("by_region") or {}).get(slot, {}).get("active", 0))
        )
        active_subchannels = [
            ch for ch, info in per_ch.items()
            if isinstance(info, Mapping) and info.get("active") is True
        ]
        topo_active = bool((per_ch.get("topology") or {}).get("active", False))
        texture_active = bool((per_ch.get("texture") or {}).get("active", False))
        texture_only = bool(texture_active and active_subchannels == ["texture"])

        if slot in slot_idx:
            col = slot_idx[slot]
            w_vals = [float(row[col]) for row in weights_matrix]
            a_vals = [float(row[col]) for row in adv_matrix]
        else:
            w_vals, a_vals = [], []
        active_w_count = sum(w > 0.0 for w in w_vals)
        weight_sum = float(sum(w_vals))
        pos_adv = sum(w > 0.0 and a > 1e-6 for w, a in zip(w_vals, a_vals))
        neg_adv = sum(w > 0.0 and a < -1e-6 for w, a in zip(w_vals, a_vals))
        zero_adv = sum(w == 0.0 or abs(a) <= 1e-6 for w, a in zip(w_vals, a_vals))

        g_norm = float(grad_norms.get(slot, 0.0)) if slot in grad_norms else 0.0
        has_grad = math.isfinite(g_norm) and g_norm > 0.0 and active_w_count > 0
        if topo_active:
            any_topology_active = True
        if texture_only:
            any_texture_only = True
        if has_grad:
            effective_hand_slots.append(slot)
            hand_grad_norms.append(g_norm)

        if topo_active:
            regime = "topology_active"
        elif texture_only:
            regime = "texture_only_active"
        elif active_subchannels:
            regime = "non_topology_hand_active"
        elif active_w_count > 0:
            regime = "active_without_channel_breakdown"
        else:
            regime = "inactive"

        per_hand[slot] = {
            "present_in_group": slot in slot_idx or slot in audit_map,
            "assessable_count": assessable_n,
            "topology_active": topo_active,
            "texture_only_active": texture_only,
            "active_subchannels": active_subchannels,
            "signal_regime": regime,
            "local_advantages": a_vals,
            "active_advantage_signs": {"positive": pos_adv, "negative": neg_adv, "zero_or_inactive": zero_adv},
            "actual_weights": w_vals,
            "active_weight_count": active_w_count,
            "actual_weight_sum": round(weight_sum, 6),
            "local_grad_norm": g_norm,
            "has_effective_gradient": has_grad,
        }

    # Interaction (contact) slot summary
    inter_ca = audit_map.get(INTERACTION_SLOT) or {}
    inter_present = INTERACTION_SLOT in slot_idx
    if inter_present:
        icol = slot_idx[INTERACTION_SLOT]
        iw = [float(row[icol]) for row in weights_matrix]
        ia = [float(row[icol]) for row in adv_matrix]
    else:
        iw, ia = [], []
    contact_summary = {
        "present_in_group": inter_present,
        "contact_active": bool((inter_ca.get("per_channel") or {}).get("contact", {}).get("active", False)) or any(w > 0 for w in iw),
        "actual_weights": iw,
        "local_advantages": ia,
        "local_grad_norm": float(grad_norms.get(INTERACTION_SLOT, 0.0)),
    }

    global_summary = {
        "global_grad_norm": float(grad_norms.get("global", 0.0)),
        "reference_grad_norm": float(grad_norms.get("reference", 0.0)),
        "outside_coverage": cov.get("outside_coverage"),
        "reserved_coverage": cov.get("reserved_coverage"),
    }
    conflict_summary = {
        "conflict_token_rate": cov.get("conflict_token_rate"),
        "protected_token_rate": cov.get("protected_token_rate"),
        "cancellation_ratio": diag.get("cancellation_ratio"),
        "same_person_face_hand_opposed": diag.get("same_person_face_hand_opposed"),
    }

    total_hand_grad = float(sum(hand_grad_norms))
    has_effective_hand_grad = bool(effective_hand_slots) and math.isfinite(total_hand_grad) and total_hand_grad > 0.0

    return {
        "step": int(step),
        "pair_id": str(pair_id),
        "per_hand": per_hand,
        "any_topology_active": any_topology_active,
        "any_texture_only_active": any_texture_only,
        "texture_only_slots": [s for s, info in per_hand.items() if info["texture_only_active"]],
        "topology_active_slots": [s for s, info in per_hand.items() if info["topology_active"]],
        "effective_hand_slots": effective_hand_slots,
        "total_hand_grad_norm": total_hand_grad,
        "has_effective_hand_gradient": has_effective_hand_grad,
        "conflict_neutralization": conflict_summary,
        "contact": contact_summary,
        "global": global_summary,
    }


def _file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_checkpoint_integrity(
    ckpt_dir: Path,
    *,
    expected_step: int,
    expected_scope: str,
    expected_parent_digest: str,
    expected_bank_sha: str | None = None,
) -> dict[str, Any]:
    """Strictly verify all files and binding metadata inside an EditNFT checkpoint directory."""
    commit_path = Path(ckpt_dir) / COMMIT_FILENAME
    if not commit_path.is_file():
        raise IncompleteCheckpointError(f"Missing checkpoint commit record: {commit_path}")
    try:
        record = json.loads(commit_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise IncompleteCheckpointError(f"Unreadable checkpoint commit record: {commit_path}") from exc

    stored_commit = record.get("commit_sha256")
    body = {k: v for k, v in record.items() if k != "commit_sha256"}
    if not stored_commit or sha256_json(body) != stored_commit:
        raise IncompleteCheckpointError(f"Corrupted checkpoint commit SHA256: {commit_path}")

    files = record.get("files")
    if not isinstance(files, Mapping) or not files:
        raise IncompleteCheckpointError(f"Checkpoint commit missing file inventory: {commit_path}")
    for rel, expected_sha in files.items():
        fpath = Path(ckpt_dir) / rel
        if not fpath.is_file():
            raise IncompleteCheckpointError(f"Missing checkpoint file {rel} in {ckpt_dir}")
        if _file_sha256(fpath) != expected_sha:
            raise IncompleteCheckpointError(f"Corrupted checkpoint file {rel} in {ckpt_dir}")

    if record.get("step") != int(expected_step):
        raise IncompleteCheckpointError(
            f"Checkpoint step mismatch in {ckpt_dir}: {record.get('step')} != {expected_step}"
        )
    if record.get("parent") != expected_parent_digest:
        raise IncompleteCheckpointError(f"Checkpoint parent digest mismatch in {ckpt_dir}")
    extra = record.get("extra") or {}
    if extra.get("run_scope") != expected_scope:
        raise IncompleteCheckpointError(f"Checkpoint run_scope mismatch in {ckpt_dir}")
    if expected_bank_sha is not None and extra.get("bank_sha256") != expected_bank_sha:
        raise IncompleteCheckpointError(f"Checkpoint bank_sha256 mismatch in {ckpt_dir}")
    return record


def verify_baseline_eval_consistency(
    step1_reports: Mapping[str, Mapping[str, Any]],
    step5_reports: Mapping[str, Mapping[str, Any]],
    *,
    baseline_arms: Sequence[str] = ("parent", "sft"),
) -> dict[str, Any]:
    """Ensure SFT and Step16 baseline images have identical SHA256s across Step 1 and Step 5 gates."""
    checked = 0
    for suite in ("validation_20", "regression_4"):
        g1 = {g["group_id"]: g for g in step1_reports[suite].get("groups", [])}
        g5 = {g["group_id"]: g for g in step5_reports[suite].get("groups", [])}
        if set(g1) != set(g5):
            raise BaselineDriftError(f"Suite {suite} group set drifted between Step 1 and Step 5")
        for gid in sorted(g1):
            for arm in baseline_arms:
                s1 = ((g1[gid].get("arms") or {}).get(arm) or {}).get("image", {}).get("sha256")
                s5 = ((g5[gid].get("arms") or {}).get(arm) or {}).get("image", {}).get("sha256")
                if not s1 or not s5 or s1 != s5:
                    raise BaselineDriftError(
                        f"Baseline image drift detected in {suite}/{gid}/{arm}: step1={s1} != step5={s5}"
                    )
                checked += 1
    return {"baseline_arms": list(baseline_arms), "images_verified_identical": checked}


def _save_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert_no_secrets(payload, context="d5_pilot_artifact")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_d5_pilot_loop(
    *,
    trainer: EditNFT,
    cfg: Any,
    output_dir: Path,
    manifest: Mapping[str, Any],
    gate_lock: Mapping[str, Any],
    tasks_by_pair: Mapping[str, tuple[Any, Any]],
    signature: Mapping[str, Any],
    collect_fn: Callable[[str, Any, Any, tuple], tuple[dict[str, Any], int]],
    eval_gate_fn: Callable[[int, dict[str, Any]], tuple[Mapping[str, Any], Mapping[str, Any]]],
    credit_audit_loader: Callable[[Mapping[str, Any]], Mapping[str, Any] | None] | None = None,
    budget: PersistentRequestBudget | None = None,
    stop_after_step: int | None = None,
    inject_fault: str | None = None,
) -> dict[str, Any]:
    """Run or resume the 5-step Arm D pilot with full fault recovery, gate stops, and hand-signal checks.

    Fault recovery coverage:
      1. `scored_not_updated`: bank already billed & sealed in ledger -> reuse bank (0 new requests), apply update.
      2. `weights_written_ledger_uncommitted`: `ledger.applying == True` -> verify step checkpoint strictly; if intact
         & bound to scope/bank/parent, load checkpoint and commit ledger without re-updating; else raise AmbiguousRecoveryError.
      3. `ledger_committed_incomplete_checkpoint`: `completed_updates >= step` -> verify step checkpoint; if missing or
         corrupted, raise IncompleteCheckpointError and preserve state untouched.
      4. `eval_interrupted`: `step in (1, 5)` and checkpoint verified, but `ledger.validations` lacks `str(step)` ->
         re-run ONLY validation gate without re-training or external visual calls.
      5. `pending_request`: unknown billing state -> raise AmbiguousRecoveryError immediately.

    `inject_fault` (for offline unit tests only):
      - "after_score_step2": raises simulated crash after step 2 bank is billed (before apply).
      - "after_checkpoint_before_ledger_commit_step2": writes valid step 2 checkpoint then crashes before ledger commit.
      - "after_ledger_commit_corrupt_checkpoint_step2": commits step 2 ledger then corrupts step 2 checkpoint.
      - "before_eval_step1": crashes right after step 1 commit before Step 1 gate runs.
    """
    validate_d5_pilot_manifest(manifest, require_calibrated=False)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scope = str(manifest["matrix_sha256"])
    root_seed = int(manifest["root_seed"])
    check_schedule = tuple(int(s) for s in manifest["check_schedule"])
    if check_schedule != D5_PILOT_CHECK_SCHEDULE:
        raise ValueError("D5 pilot requires check_schedule=(1, 5)")

    ledger = BatchResumeLedger(output_dir / "d5_pilot.sqlite", scope=scope)
    if budget is None:
        budget = PersistentRequestBudget(
            output_dir / "request_budget.sqlite",
            scope=scope,
            max_visual_calls=int(manifest["budget"]["max_visual_requests"]),
            max_repair_calls=int(manifest["budget"]["max_repair_requests"]),
            max_total_tokens=int(manifest["budget"]["max_total_tokens"]),
        )
    tracker = GateStateTracker(
        output_dir / "gate_state.json",
        lock_sha256=gate_lock["lock_sha256"],
        max_consecutive_failures=1,
    )
    parent_digest = str(manifest["parent_lora"]["tensor_digest"])
    ckpts_root = output_dir / "checkpoints"
    signals_root = output_dir / "learning_signals"
    evals_root = output_dir / "validations"

    def ckpt_dir_for(step: int) -> Path:
        return ckpts_root / f"step_{step:02d}"

    # --- Pre-loop state audit & recovery ---
    if ledger.state["pending_request"] is not None:
        raise AmbiguousRecoveryError(
            f"Unknown external billing status for {ledger.state['pending_request']}; manual reconciliation required"
        )

    completed = int(ledger.state["completed_updates"])
    recovered_events: list[dict[str, Any]] = []

    # Case 3 check: every already-committed step must have an intact, verified checkpoint!
    for prev_step in range(1, completed + 1):
        prev_entry = manifest["training_order"][prev_step - 1]
        prev_gk = f"U{prev_step:02d}:{prev_entry['pair_id']}"
        prev_bank = (ledger.state["banks"].get(prev_gk) or {}).get("key")
        verify_checkpoint_integrity(
            ckpt_dir_for(prev_step),
            expected_step=prev_step,
            expected_scope=scope,
            expected_parent_digest=parent_digest,
            expected_bank_sha=prev_bank,
        )

    # Case 2 check: weights written (`applying == True`) but ledger not committed yet!
    if ledger.state["applying"]:
        in_progress_step = completed + 1
        if in_progress_step > D5_PILOT_UPDATES:
            raise AmbiguousRecoveryError("Ledger marked applying past final update")
        entry = manifest["training_order"][in_progress_step - 1]
        gk = f"U{in_progress_step:02d}:{entry['pair_id']}"
        saved_bank = ledger.state["banks"].get(gk)
        if not saved_bank or not saved_bank.get("key"):
            raise AmbiguousRecoveryError(f"Applying flag set for {gk} but bank record is missing")
        bank_sha = saved_bank["key"]
        cdir = ckpt_dir_for(in_progress_step)
        try:
            verify_checkpoint_integrity(
                cdir,
                expected_step=in_progress_step,
                expected_scope=scope,
                expected_parent_digest=parent_digest,
                expected_bank_sha=bank_sha,
            )
        except IncompleteCheckpointError as exc:
            raise AmbiguousRecoveryError(
                f"Interrupted optimizer commit at step {in_progress_step} with unverifiable checkpoint: {exc}"
            ) from exc
        # Checkpoint is complete & verified -> load it and finish ledger commit without re-updating!
        trainer.load_checkpoint(cdir, cfg=cfg)
        ledger.record_update_commit(in_progress_step, [bank_sha])
        completed = in_progress_step
        recovered_events.append({
            "kind": "reconciled_written_checkpoint_to_ledger",
            "step": in_progress_step,
            "bank_sha256": bank_sha,
        })
    elif completed > 0:
        # Normal resume from the latest verified committed checkpoint
        trainer.load_checkpoint(ckpt_dir_for(completed), cfg=cfg)
        recovered_events.append({"kind": "resumed_from_checkpoint", "step": completed})

    # Reconcile gate_state vs ledger.validations consistency
    tracker_steps = [int(h["step"]) for h in tracker.state["history"]]
    ledger_val_steps = sorted(int(k) for k in ledger.state["validations"].keys())
    if tracker_steps != ledger_val_steps:
        # If tracker already recorded a gate entry matching the verified checkpoint but ledger missed saving it,
        # reconcile only when exact match; otherwise ambiguous -> stop.
        if (len(tracker_steps) == len(ledger_val_steps) + 1
                and tracker_steps[:-1] == ledger_val_steps
                and tracker_steps[-1] <= completed):
            last_h = tracker.state["history"][-1]
            ledger.state["validations"][str(last_h["step"])] = {
                "step": last_h["step"],
                "passed": last_h["passed"],
                "stopped": last_h["stopped"],
                "failures": last_h["failures"],
                "checkpoint_sha256": last_h["checkpoint"]["lora_file_sha256"],
            }
            ledger.save()
            recovered_events.append({"kind": "reconciled_gate_state_to_ledger", "step": last_h["step"]})
        else:
            raise AmbiguousRecoveryError(
                f"Divergent gate_state history {tracker_steps} vs ledger validations {ledger_val_steps}"
            )

    step_reports: list[dict[str, Any]] = []
    validation_reports: dict[int, dict[str, Any]] = {}
    stopped_by_gate = bool(tracker.state["stopped"])

    # Load any previously saved step validation suites for Step 1 vs Step 5 baseline drift verification
    saved_eval_suites: dict[int, dict[str, Any]] = {}
    for s_done in ledger_val_steps:
        ev_file = evals_root / f"step_{s_done:02d}_eval_reports.json"
        if ev_file.is_file():
            saved_eval_suites[s_done] = json.loads(ev_file.read_text(encoding="utf-8"))

    for entry in manifest["training_order"]:
        step = int(entry["step"])
        pair_id = str(entry["pair_id"])
        gk = f"U{step:02d}:{pair_id}"
        cdir = ckpt_dir_for(step)

        if stopped_by_gate:
            break

        # --- Training step if not yet committed ---
        if ledger.state["completed_updates"] < step:
            if pair_id not in tasks_by_pair:
                raise KeyError(f"Missing condition/canvas for training pair {pair_id!r}")
            cond_cpu, canvas = tasks_by_pair[pair_id]
            was_prebilled = ledger.has_billed(gk)

            # Collect & score via run_nft_batch or fault-aware atomic sequence
            # Note: to support "weights written before ledger commit" atomically, we execute
            # run_nft_batch's exact single-offset policy + bank restoration, saving checkpoint inside apply!
            ckpt_meta_holder: dict[str, Any] = {}
            step_signal_holder: dict[str, Any] = {}

            def _guarded_collect(pid, device_cond, cv, rows):
                req_id = budget.authorize_request(kind="visual", group_id=pid, attempt=step)
                try:
                    ref, tokens = collect_fn(pid, device_cond, cv, rows)
                except Exception as exc:
                    budget.record_result(req_id, status="failed", tokens=0, error=f"{type(exc).__name__}: {exc}")
                    raise
                budget.record_result(req_id, status="succeeded", tokens=int(tokens or 0))
                if inject_fault == f"after_score_step{step}":
                    # Persist billed bank in ledger first (simulating crash right after scoring returns!)
                    ledger.record_billed(gk, int(tokens or 0), ref["sha256"], ref)
                    raise RuntimeError(f"INJECTED_FAULT:after_score_step{step}")
                return ref, int(tokens or 0)

            # Wrap trainer.step so checkpoint is written BEFORE ledger.record_update_commit!
            orig_step = trainer.step

            def _step_and_checkpoint(tasks_arg, score_arg, *, seed, audit_gradients=False, stored=None):
                receipt = orig_step(tasks_arg, score_arg, seed=seed, audit_gradients=True, stored=stored)
                if not receipt.get("accepted"):
                    return receipt
                bank_ref = (ledger.state["banks"].get(gk) or {}).get("payload")
                bank_sha = (ledger.state["banks"].get(gk) or {}).get("key")
                credit_audit = credit_audit_loader(bank_ref) if (credit_audit_loader and bank_ref) else None
                sig_report = summarize_step_learning_signals(
                    step=step, pair_id=pair_id, step_receipt=receipt, credit_audit=credit_audit,
                )
                step_signal_holder["report"] = sig_report
                _save_json_atomic(signals_root / f"step_{step:02d}_signals.json", sig_report)

                if not sig_report["has_effective_hand_gradient"]:
                    halt_doc = {
                        "schema": "d5_pilot_no_hand_gradient_halt_v1",
                        "step": step,
                        "pair_id": pair_id,
                        "bank_sha256": bank_sha,
                        "signal_report": sig_report,
                        "step_receipt_summary": {
                            "loss": receipt.get("loss"),
                            "gradient_norm": receipt.get("gradient_norm"),
                            "accepted": receipt.get("accepted"),
                        },
                    }
                    _save_json_atomic(output_dir / f"halted_no_hand_gradient_step_{step:02d}.json", halt_doc)
                    # Roll back ledger applying flag clearly while preserving halted evidence
                    ledger.state["applying"] = False
                    ledger.record_abort(step, "no_effective_hand_gradient", 1)
                    raise NoEffectiveHandGradientError(
                        f"Step {step} ({pair_id}) produced zero effective hand gradient; halted without resampling"
                    )

                marker = trainer.save_checkpoint(
                    cdir,
                    cfg=cfg,
                    policy_version=receipt["current_policy_version"],
                    extra={
                        "production_eligible": False,
                        "run_scope": scope,
                        "bank_sha256": bank_sha,
                        "pair_id": pair_id,
                        "d5_manifest_sha256": scope,
                    },
                )
                ckpt_meta_holder["checkpoint"] = {
                    "step": step,
                    "path": str(cdir),
                    "lora_safetensors": str(cdir / "pytorch_lora_weights.safetensors"),
                    "lora_file_sha256": marker["files"]["pytorch_lora_weights.safetensors"],
                    "lora_tensor_digest": marker["lora_digest"],
                    "commit_sha256": marker["commit_sha256"],
                    "current_policy_version": receipt["current_policy_version"],
                    "rollout_policy_version": receipt["rollout_policy_version"],
                    "production_eligible": False,
                }
                if inject_fault == f"after_checkpoint_before_ledger_commit_step{step}":
                    raise RuntimeError(f"INJECTED_FAULT:after_checkpoint_before_ledger_commit_step{step}")
                return receipt

            trainer.step = _step_and_checkpoint
            try:
                receipt = run_nft_batch(
                    trainer,
                    {pair_id: (cond_cpu, canvas)},
                    seed=root_seed,
                    signature=signature,
                    ledger=ledger,
                    collect=_guarded_collect,
                    purpose="training",
                    audit_gradients=True,
                )
            finally:
                trainer.step = orig_step

            if not receipt.get("accepted"):
                raise RuntimeError(f"D5 pilot update {step} was rejected by velocity audit")
            if was_prebilled:
                recovered_events.append({"kind": "reused_prebilled_bank", "step": step, "pair_id": pair_id})
            if inject_fault == f"after_ledger_commit_corrupt_checkpoint_step{step}":
                # Simulate incomplete/corrupted checkpoint after ledger commit
                (cdir / "pytorch_lora_weights.safetensors").unlink()
                raise RuntimeError(f"INJECTED_FAULT:after_ledger_commit_corrupt_checkpoint_step{step}")

            step_reports.append({
                "step": step,
                "pair_id": pair_id,
                "reused_bank": bool(receipt.get("reused_groups", 0)),
                "candidate_seeds": entry["candidate_seeds"],
                "loss": receipt["loss"],
                "gradient_norm": receipt["gradient_norm"],
                "current_policy_version": receipt["current_policy_version"],
                "rollout_policy_version": receipt["rollout_policy_version"],
                "checkpoint": ckpt_meta_holder["checkpoint"],
                "learning_signals": step_signal_holder["report"],
            })

        # --- Scheduled validation gate at steps (1, 5) ---
        if step in check_schedule and str(step) not in ledger.state["validations"]:
            if inject_fault == f"before_eval_step{step}":
                raise RuntimeError(f"INJECTED_FAULT:before_eval_step{step}")
            prev_gk = f"U{step:02d}:{pair_id}"
            prev_bank = (ledger.state["banks"].get(prev_gk) or {}).get("key")
            ckpt_rec = verify_checkpoint_integrity(
                cdir,
                expected_step=step,
                expected_scope=scope,
                expected_parent_digest=parent_digest,
                expected_bank_sha=prev_bank,
            )
            ckpt_meta = {
                "step": step,
                "path": str(cdir),
                "lora_safetensors": str(cdir / "pytorch_lora_weights.safetensors"),
                "lora_file_sha256": ckpt_rec["files"]["pytorch_lora_weights.safetensors"],
                "lora_tensor_digest": ckpt_rec["lora_digest"],
                "commit_sha256": ckpt_rec["commit_sha256"],
                "production_eligible": False,
            }
            val_report, reg_report = eval_gate_fn(step, ckpt_meta)
            arm_name = f"arm_d_u{step:02d}"
            gate_result = evaluate_combined_gate(
                gate_lock, val_report=val_report, reg_report=reg_report, arm=arm_name, reference="parent",
            )
            saved_eval_suites[step] = {"validation_20": val_report, "regression_4": reg_report}
            _save_json_atomic(evals_root / f"step_{step:02d}_eval_reports.json", saved_eval_suites[step])

            baseline_check = None
            if step == 5 and 1 in saved_eval_suites:
                baseline_check = verify_baseline_eval_consistency(saved_eval_suites[1], saved_eval_suites[5])

            gate_entry = tracker.record_gate(step=step, checkpoint=ckpt_meta, gate_result=gate_result)
            val_record = {
                "step": step,
                "passed": bool(gate_result["passed"]),
                "stopped": bool(gate_entry["stopped"]),
                "failures": list(gate_result["failures"]),
                "checkpoint_sha256": ckpt_meta["lora_file_sha256"],
                "baseline_consistency": baseline_check,
            }
            ledger.state["validations"][str(step)] = val_record
            ledger.save()
            validation_reports[step] = {
                "gate_result": gate_result,
                "tracker_entry": gate_entry,
                "baseline_consistency": baseline_check,
            }
            if not gate_result["passed"] or gate_entry["stopped"]:
                stopped_by_gate = True
                break

        if stop_after_step is not None and step >= stop_after_step:
            break

    summary = {
        "schema": "d5_pilot_run_summary_v1",
        "scope": scope,
        "completed_updates": int(ledger.state["completed_updates"]),
        "stopped_by_gate": stopped_by_gate,
        "approved_checkpoint": tracker.state["approved_checkpoint"],
        "last_checkpoint": tracker.state["last_checkpoint"],
        "recovered_events": recovered_events,
        "step_reports": step_reports,
        "validations": ledger.state["validations"],
        "budget": budget.summary(),
        "production_eligible": False,
    }
    _save_json_atomic(output_dir / "d5_pilot_summary.json", summary)
    return summary


def write_synthetic_verified_bank(
    root: Path,
    *,
    pid: str,
    cond: Any,
    canvas: Any,
    rows: tuple,
    purpose: str,
    policy: str,
    sig: Mapping[str, Any],
    cfg: Any,
    hand_active: bool = True,
    texture_only_slot: str | None = "p1:left_hand",
) -> dict[str, Any]:
    """Create a fully verifiable synthetic Rollout Bank compliant with `seal` and `restore_scored_group` (offline CPU only)."""
    from PIL import Image
    from .output_image import rollout_canvas_asset
    from .rollout_bank import seal as seal_bank
    from .sampler import save_rollout

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    g_size = len(rows)
    n_tok = canvas.token_count
    region_ids = ("p1:face", "p1:left_hand", "p1:right_hand", "p2:left_hand", "p2:right_hand")
    count_policy = sig.get("count_dispute_policy", cfg.region.count_dispute_policy)
    res_policy = sig.get("reservation_policy", cfg.region.reservation_policy)

    masks = torch.zeros(g_size, len(region_ids), n_tok, dtype=torch.float32)
    for ri in range(len(region_ids)):
        masks[:, ri, ri * 2 : ri * 2 + 2] = 1.0
    advs = torch.zeros(g_size, len(region_ids), dtype=torch.float32)
    for j in range(g_size):
        advs[j, 0] = 0.5 if j % 2 == 0 else -0.5
        if hand_active:
            for hi in range(1, len(region_ids)):
                advs[j, hi] = 0.6 if j % 2 == 0 else -0.6
    reserved = masks.clone()
    severe_regions = torch.zeros(g_size, len(region_ids), dtype=torch.bool)
    severe_tokens = torch.zeros(g_size, n_tok, dtype=torch.bool)

    ordered_cids = [f"C{j + 1:02d}" for j in range(g_size)]
    mapping: dict[str, Any] = {}
    bindings: list[dict[str, Any]] = []
    cg_candidates: dict[str, Any] = {}
    candidates_meta: list[dict[str, Any]] = []

    for idx, r in enumerate(rows):
        cid = ordered_cids[idx]
        cdir = root / f"{idx:04d}"
        img = Image.new("RGB", canvas.canvas_hw[::-1], ((idx * 29 + 17) % 250, 90, 140))
        rec = save_rollout(cdir, img, r, cond, target_canvas=canvas)
        canvas_asset = rollout_canvas_asset(rec)
        canvas_sha = canvas_asset["sha256"]
        masks_path = cdir / "masks.pt"
        torch.save({
            "region_ids": list(region_ids),
            "token_masks": masks[idx],
            "reserved_masks": reserved[idx],
            "reservation_policy": res_policy,
        }, masks_path)
        mapping[cid] = {
            "candidate_id": cid,
            "true_index": idx,
            "candidate_dir": f"{idx:04d}",
            "seed": int(r.seed),
            "asset_sha256": canvas_sha,
        }
        bindings.append({
            "candidate_index": idx,
            "candidate_dir": f"{idx:04d}",
            "seed": int(r.seed),
            "anonymous_cid": cid,
            "trajectory_sha256": rec["trajectory"]["sha256"],
            "image_canvas_sha256": canvas_sha,
            "image_output_sha256": rec["image"]["sha256"],
            "masks_pt_sha256": _file_sha256(masks_path),
        })
        cg_candidates[cid] = {
            "candidate_index": idx,
            "image_sha256": canvas_sha,
            "disposition": "pass",
            "other_failure_reasons": [],
        }
        candidates_meta.append({
            "candidate_index": idx,
            "seed": int(r.seed),
            "global_rewards": {
                "judge_overall": 0.72 + 0.04 * (idx % 2),
                "identity": 0.75,
                "pose": 0.88,
                "preserve_clothing": 0.85,
                "background": 0.70,
                "person_count": 1.0,
            },
        })

    credit_pt = root / "credit.pt"
    torch.save({
        "masks": masks,
        "reserved_masks": reserved,
        "advantages": advs,
        "severe_regions": severe_regions,
        "severe_tokens": severe_tokens,
    }, credit_pt)
    torch.save(advs, root / "advantage.pt")

    (root / "private").mkdir(parents=True, exist_ok=True)
    (root / "private" / "candidate_mapping.json").write_text(
        json.dumps({"mapping": mapping}, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    (root / "judge_results").mkdir(parents=True, exist_ok=True)
    (root / "judge_results" / "metrics.json").write_text(
        json.dumps({
            "status": "ok",
            "model": sig["model"],
            "protocol_version": sig["protocol"],
            "cli_version": sig["cli_version"],
            "cli_sha256": sig["cli_sha256"],
            "required_files_read_count": 20,
            "required_files_expected_count": 20,
        }), encoding="utf-8",
    )
    (root / "judge_results" / "response_validated.json").write_text(json.dumps({"synthetic": True}), encoding="utf-8")
    (root / "judge_workspace").mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), (30, 30, 30)).save(root / "judge_workspace" / "face_roi_board.png")
    Image.new("RGB", (16, 16), (60, 60, 60)).save(root / "judge_workspace" / "hand_roi_board.png")

    per_hand_audit = {}
    for slot in region_ids[1:]:
        is_tex_only = (slot == texture_only_slot) and hand_active
        is_topo = (slot in ("p1:right_hand", "p2:left_hand")) and hand_active
        per_hand_audit[slot] = {
            "active": hand_active,
            "raw_scores": [0.75 if j % 2 == 0 else 0.25 for j in range(g_size)],
            "per_channel": {
                "topology": {"active": is_topo, "valid_count": g_size, "weight": 0.3},
                "wrist": {"active": False, "valid_count": g_size, "weight": 0.2},
                "shape": {"active": False, "valid_count": g_size, "weight": 0.2},
                "texture": {"active": is_tex_only, "valid_count": g_size, "weight": 0.1},
                "gesture": {"active": False, "valid_count": g_size, "weight": 0.2},
            },
        }
    credit_doc = {
        "group_id": pid,
        "condition_sha256": cond.condition_sha256,
        "policy_version": policy,
        "steps": 40,
        "hw": list(canvas.canvas_hw),
        "scorer_signature": dict(sig),
        "credit_sha256": _file_sha256(credit_pt),
        "count_dispute_policy": count_policy,
        "reservation_policy": res_policy,
        "group_reward": {"protocol": sig["protocol"]},
        "region_ids": list(region_ids),
        "advantage": advs.tolist(),
        "candidates": candidates_meta,
        "anatomy": {
            "ordered_ids": ordered_cids,
            "failures": {},
            "candidates": {cid: {"failed": False, "severe_regions": []} for cid in ordered_cids},
            "count_guard": {"policy": count_policy, "candidates": cg_candidates},
        },
        "audit": per_hand_audit,
    }
    (root / "credit.json").write_text(json.dumps(credit_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    nft_receipt = {
        "group_id": pid,
        "group_dir": str(root),
        "condition_sha256": cond.condition_sha256,
        "policy_version": policy,
        "scorer_signature": dict(sig),
        "count_dispute_policy": count_policy,
        "reservation_policy": res_policy,
        "required_files_read_count": 20,
        "target_identity_eligible": True,
        "target_background_aligned": True,
        "ordered_anonymous_ids": ordered_cids,
        "candidate_bindings": bindings,
        "derived_meta": {"pending_count_candidates": {}},
        "billing": {"status": "ok", "total_tokens": 1234},
    }
    (root / "nft_receipt.json").write_text(json.dumps(nft_receipt, ensure_ascii=False, indent=2), encoding="utf-8")

    binding = dict(
        purpose=purpose,
        group_id=pid,
        seed=int(rows[0].seed),
        policy=policy,
        condition=cond.condition_sha256,
        sde=[],
        protocol=sig["protocol"],
        scoring_sha256=sig["signature_sha256"],
    )
    sealed = seal_bank(root, binding, status="eligible")
    return {"group_id": pid, "path": str(root), "sha256": sealed["sha256"]}
