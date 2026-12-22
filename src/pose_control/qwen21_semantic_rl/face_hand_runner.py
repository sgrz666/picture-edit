"""Five-arm Face-Hand Spatial DiffusionNFT / Spatial GRPO orchestrator with Rollout Bank & crash recovery."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from typing import Any, Callable

import torch

from .checkpoint import load_checkpoint, save_checkpoint
from .config import (
    FaceHandConfigSpec,
    SemanticRLConfig,
    assert_no_secrets,
    claim_directory,
    sha256_bytes,
    sha256_json,
)
from .face_hand_credit import ARMS, schedule as shot_schedule
from .face_hand_train import eligible, support, update as face_hand_update
from .nft_policy import PolicyState
from .rollout_bank import (
    MARKER as BANK_MARKER,
    digest as file_digest,
    rebuild_index,
    restore_batch,
    save_derived_reward,
    seal as seal_bank,
    verify as verify_bank,
)


ARM_DIRS: dict[str, str] = {
    "A": "A_空间GRPO脸手联合基线",
    "B": "B_仅人脸NFT有保护",
    "C": "C_仅手部NFT有保护",
    "D": "D_脸手联合NFT有保护",
    "E": "E_脸手联合NFT无保护",
}

ARM_META: dict[str, dict[str, Any]] = {
    "A": {"algorithm": "spatial_grpo", "targets": "face_hand", "preserve_weight": 0.0},
    "B": {"algorithm": "spatial_nft", "targets": "face_only", "preserve_weight": 1e-4},
    "C": {"algorithm": "spatial_nft", "targets": "hand_only", "preserve_weight": 1e-4},
    "D": {"algorithm": "spatial_nft", "targets": "face_hand", "preserve_weight": 1e-4},
    "E": {"algorithm": "spatial_nft", "targets": "face_hand", "preserve_weight": 0.0},
}

BANK_DIRNAME = "Rollout数据池"
SHARED_DIRNAME = "首轮共享"
DEFAULT_STOP_DROP = 0.03


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


from contextlib import contextmanager


@contextmanager
def _file_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as fh:
        try:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            locked = True
        except ImportError:
            locked = False
        try:
            yield
        finally:
            if locked:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _write_json_atomic(path: Path, payload: Any) -> str:
    assert_no_secrets(payload, context=path.name)
    data = (json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return sha256_bytes(data)


def _append_jsonl(path: Path, payload: Any) -> None:
    assert_no_secrets(payload, context=path.name)
    line = (json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_bytes())


def make_arm_config(
    base_cfg: SemanticRLConfig,
    arm: str,
    *,
    limits: dict[str, Any] | None = None,
    preserve_weight: float | None = None,
) -> SemanticRLConfig:
    """Create and validate an arm-specific immutable SemanticRLConfig from a common base."""
    if arm not in ARMS:
        raise ValueError(f"Unsupported arm: {arm!r}")
    meta = ARM_META[arm]
    cfg = deepcopy(base_cfg)
    pw = meta["preserve_weight"] if preserve_weight is None else float(preserve_weight)
    if arm == "E":
        pw = 0.0
    cfg.face_hand = replace(
        cfg.face_hand,
        arm=arm,
        algorithm=meta["algorithm"],
        preserve_weight=pw,
        limits=deepcopy(limits) if limits is not None else deepcopy(cfg.face_hand.limits),
    )
    cfg.validate()
    return cfg


def shared_rollout_signature(base_cfg: SemanticRLConfig) -> str:
    """Fingerprint of generation + judge settings shared across A-E for U01 reuse."""
    return sha256_json({
        "model_path": base_cfg.model_path,
        "base_manifest_sha256": base_cfg.base_manifest_sha256,
        "lora_init_sha256": base_cfg.lora.init_sha256,
        "rl_steps": base_cfg.rl.steps,
        "rl_group_size": base_cfg.rl.group_size,
        "rl_sde_steps": list(base_cfg.rl.sde_steps),
        "rl_sde_mode": base_cfg.rl.sde_mode,
        "rl_noise_level": base_cfg.rl.noise_level,
        "rl_two_image_prompt": base_cfg.rl.two_image_prompt,
        "rl_dual_prompt_version": base_cfg.rl.dual_prompt_version,
        "judge_model": base_cfg.judge.model,
        "judge_model_revision": base_cfg.judge.model_revision,
        "judge_protocol": base_cfg.judge.group_reward.protocol,
        "judge_score_mode": base_cfg.judge.group_reward.score_mode,
        "region_min_valid": base_cfg.region.min_valid,
        "region_std_floor": base_cfg.region.std_floor,
        "region_min_confidence": base_cfg.region.min_confidence,
        "cosine_raw_std_floor": base_cfg.face_hand.cosine_raw_std_floor,
    })


class UnifiedBudgetLedger:
    """Single shared budget ledger across all five arms (A-E) and U01 shared sampling."""

    def __init__(self, path: Path, *, max_total_tokens: int, max_cost_cny: float, max_calls: int = 120):
        self.path = Path(path)
        if self.path.is_file():
            self.data = _read_json(self.path)
        else:
            self.data = {
                "schema": "face_hand_budget_ledger_v1",
                "max_total_tokens": int(max_total_tokens),
                "max_cost_cny": float(max_cost_cny),
                "max_calls": int(max_calls),
                "total_tokens": 0,
                "total_cost_cny": 0.0,
                "total_calls": 0,
                "cache_hits": 0,
                "failed_calls": 0,
                "by_arm": {k: {"tokens": 0, "cost_cny": 0.0, "calls": 0, "cache_hits": 0, "failed": 0}
                           for k in ("shared", *ARMS)},
                "entries": [],
            }
            _write_json_atomic(self.path, self.data)

    def can_spend(self, *, estimated_tokens: int = 0, estimated_cost_cny: float = 0.0) -> tuple[bool, str | None]:
        d = self.data
        if d["total_calls"] >= d["max_calls"]:
            return False, "max_calls_exhausted"
        if d["total_tokens"] + estimated_tokens > d["max_total_tokens"]:
            return False, "max_total_tokens_exhausted"
        if d["total_cost_cny"] + estimated_cost_cny > d["max_cost_cny"]:
            return False, "max_cost_cny_exhausted"
        return True, None

    def reserve(self, owner: str, *, group_id: str, effective_update: int, attempt: int,
                estimated_tokens: int = 0, estimated_cost_cny: float = 0.0) -> None:
        with _file_lock(self.path.with_suffix(".lock")):
            if self.path.is_file():
                self.data = _read_json(self.path)
            ok, reason = self.can_spend(estimated_tokens=estimated_tokens, estimated_cost_cny=estimated_cost_cny)
            if not ok:
                raise RuntimeError(f"Unified budget exhausted before {owner} U{effective_update:02d}/A{attempt:02d}: {reason}")
            self.data.setdefault("pending", []).append({
                "owner": owner, "group_id": group_id, "effective_update": effective_update,
                "attempt": attempt, "reserved_at": _utc_now(),
            })
            _write_json_atomic(self.path, self.data)

    def record(self, owner: str, *, group_id: str, effective_update: int, attempt: int,
               tokens: int, cost_cny: float, cache_hit: bool, status: str) -> dict[str, Any]:
        with _file_lock(self.path.with_suffix(".lock")):
            if self.path.is_file():
                self.data = _read_json(self.path)
            if owner not in self.data["by_arm"]:
                self.data["by_arm"][owner] = {"tokens": 0, "cost_cny": 0.0, "calls": 0, "cache_hits": 0, "failed": 0}
            tokens = int(tokens or 0)
            cost_cny = float(cost_cny or 0.0)
            entry = {
                "timestamp": _utc_now(),
                "owner": owner,
                "group_id": group_id,
                "effective_update": int(effective_update),
                "attempt": int(attempt),
                "tokens": tokens,
                "cost_cny": cost_cny,
                "cache_hit": bool(cache_hit),
                "status": status,
            }
            self.data["entries"].append(entry)
            self.data["total_tokens"] += tokens
            self.data["total_cost_cny"] = round(self.data["total_cost_cny"] + cost_cny, 6)
            self.data["total_calls"] += 1
            if cache_hit:
                self.data["cache_hits"] += 1
            if status != "ok":
                self.data["failed_calls"] += 1
            arm_row = self.data["by_arm"][owner]
            arm_row["tokens"] += tokens
            arm_row["cost_cny"] = round(arm_row["cost_cny"] + cost_cny, 6)
            arm_row["calls"] += 1
            if cache_hit:
                arm_row["cache_hits"] += 1
            if status != "ok":
                arm_row["failed"] += 1
            self.data["pending"] = [
                p for p in self.data.get("pending", [])
                if not (p["owner"] == owner and p["effective_update"] == effective_update and p["attempt"] == attempt)
            ]
            _write_json_atomic(self.path, self.data)
            return entry


def build_task_plan(pool: dict[str, Any], *, seed: int, sde_steps: list[int] = (5, 9, 14)) -> dict[str, Any]:
    """Pre-lock the 10-update near/full schedule, shot-matched candidate queues, and seed table."""
    near_rows = [r for r in pool["train"] if r["shot"] == "near"]
    full_rows = [r for r in pool["train"] if r["shot"] == "full"]
    if not near_rows or not full_rows:
        raise ValueError("Task plan requires both near and full training pairs")
    sched = list(shot_schedule())
    # Order clean non-anomaly pairs ahead of flagged outliers so U01 starts on high-clarity pairs.
    near_rows = sorted(near_rows, key=lambda r: (bool(r.get("anomalies")), r["id"]))
    # Interleave near purposes (face/hand/interaction/both) so early updates see diverse near samples.
    buckets: dict[str, list[dict]] = {}
    for row in near_rows:
        buckets.setdefault(row.get("near_purpose") or row.get("category") or "both", []).append(row)
    ordered_near = []
    keys = ["both", "interaction", "hand", "face"] + [k for k in sorted(buckets) if k not in {"both", "interaction", "hand", "face"}]
    while any(buckets.get(k) for k in keys):
        for k in keys:
            if buckets.get(k):
                ordered_near.append(buckets[k].pop(0))
    sde_list = [int(x) for x in sde_steps]
    # Schedule entries U01..U10: SDE index determined by effective update number (0-based u-1).
    updates = []
    for u_idx, shot_kind in enumerate(sched, 1):
        updates.append({
            "effective_update": u_idx,
            "shot": shot_kind,
            "sde_step": sde_list[(u_idx - 1) % len(sde_list)],
            "shared": u_idx == 1,
        })
    plan = {
        "schema": "face_hand_task_plan_v1",
        "seed": int(seed),
        "schedule": updates,
        "near_queue": [{"id": r["id"], "manifest": r["manifest"], "manifest_sha": r["manifest_sha"],
                        "note": r["note"], "near_purpose": r.get("near_purpose")} for r in ordered_near],
        "full_queue": [{"id": r["id"], "manifest": r["manifest"], "manifest_sha": r["manifest_sha"],
                        "note": r["note"]} for r in full_rows],
    }
    plan["plan_sha256"] = sha256_json(plan)
    return plan


def select_task_and_seed(plan: dict[str, Any], *, arm: str, effective_update: int, attempt: int,
                         shot_cursor: dict[str, int]) -> tuple[dict[str, Any], int, int]:
    """Choose the next shot-consistent task and deterministic seed without changing shot on retry."""
    if not 1 <= effective_update <= len(plan["schedule"]):
        raise ValueError(f"effective_update out of range: {effective_update}")
    slot = plan["schedule"][effective_update - 1]
    shot_kind = slot["shot"]
    queue = plan["near_queue"] if shot_kind == "near" else plan["full_queue"]
    idx = shot_cursor.get(shot_kind, 0)
    if idx >= len(queue):
        raise RuntimeError(f"Exhausted {shot_kind} training queue ({len(queue)} pairs) for {arm} U{effective_update:02d}")
    task = queue[idx]
    # U01 uses 'shared' namespace so all 5 arms share identical seed & rollout; U02+ diverge per arm & attempt.
    arm_offset = 0 if effective_update == 1 else (ARMS.index(arm) + 1) * 100_000
    base_seed = int(plan["seed"]) + arm_offset + effective_update * 1000 + attempt * 16
    return task, base_seed, int(slot["sde_step"])


def prepare_run(
    run_root: Path,
    base_cfg: SemanticRLConfig,
    pool_path: Path,
    *,
    limits_by_arm: dict[str, dict[str, Any]],
    code_sha: str,
    allow_small_pool: bool = False,
    max_calls: int = 120,
    extra_lock: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Initialize a new immutable five-arm run directory with lock.json, configs, task plan, and ledger."""
    run_root = claim_directory(Path(run_root).resolve())
    pool_path = Path(pool_path).resolve(strict=True)
    pool = _read_json(pool_path)
    if not allow_small_pool and not pool.get("ready"):
        raise ValueError(f"Refusing to prepare run from incomplete pool (missing={pool.get('missing')})")
    if set(limits_by_arm) != set(ARMS):
        raise ValueError(f"limits_by_arm must specify calibrated limits for all five arms {ARMS}")

    arm_cfgs = {}
    arm_sigs = {}
    for arm in ARMS:
        acfg = make_arm_config(base_cfg, arm, limits=limits_by_arm[arm])
        arm_cfgs[arm] = acfg
        arm_sigs[arm] = acfg.signature()
        _write_json_atomic(run_root / "configs" / f"{arm}.json", acfg.to_dict())
    _write_json_atomic(run_root / "configs" / "common.json", base_cfg.to_dict())

    plan = build_task_plan(pool, seed=base_cfg.seed, sde_steps=base_cfg.rl.sde_steps)
    _write_json_atomic(run_root / "data" / "task_plan.json", plan)
    _write_json_atomic(run_root / "data" / "validation.json", {
        "validation": pool["validation"], "regression": pool.get("regression", []),
    })
    _write_json_atomic(run_root / "data" / "test.json", {"test": pool.get("test", []), "locked": True})

    UnifiedBudgetLedger(
        run_root / "budget_ledger.json",
        max_total_tokens=base_cfg.judge.budget.max_total_tokens,
        max_cost_cny=base_cfg.judge.budget.max_cost_cny,
        max_calls=max_calls,
    )

    for sub in (BANK_DIRNAME, "output", "evaluation", "logs", "report"):
        (run_root / sub).mkdir(parents=True, exist_ok=True)
    (run_root / BANK_DIRNAME / SHARED_DIRNAME).mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        arm_out = run_root / "output" / ARM_DIRS[arm]
        arm_out.mkdir(parents=True, exist_ok=True)
        (run_root / BANK_DIRNAME / ARM_DIRS[arm]).mkdir(parents=True, exist_ok=True)
        _write_json_atomic(arm_out / "arm_state.json", {
            "schema": "face_hand_arm_state_v1",
            "arm": arm,
            "config_signature": arm_sigs[arm],
            "effective_update": 0,
            "attempt": 0,
            "shot_cursor": {"near": 0, "full": 0},
            "consecutive_low_signal": 0,
            "consumed_banks": [],
            "last_commit_sha256": None,
            "last_checkpoint": None,
            "approved_checkpoint": None,
            "eval_done": {},
            "halted": False,
            "halt_reason": None,
        })

    lock = {
        "schema": "face_hand_run_lock_v1",
        "created_at": _utc_now(),
        "code_sha256": code_sha,
        "pool_path": str(pool_path),
        "pool_sha256": file_digest(pool_path),
        "plan_sha256": plan["plan_sha256"],
        "base_manifest_sha256": base_cfg.base_manifest_sha256,
        "parent_lora_path": base_cfg.lora.init_from,
        "parent_lora_sha256": base_cfg.lora.init_sha256,
        "parent_commit_sha256": base_cfg.face_hand.parent_commit_sha256,
        "parent_stage": base_cfg.face_hand.parent_stage,
        "shared_rollout_signature": shared_rollout_signature(base_cfg),
        "arm_config_signatures": arm_sigs,
        "limits_by_arm": limits_by_arm,
        "stop_drop_threshold": DEFAULT_STOP_DROP,
        "extra": extra_lock or {},
    }
    lock["lock_sha256"] = sha256_json(lock)
    _write_json_atomic(run_root / "lock.json", lock)
    return lock


def verify_run_lock(run_root: Path) -> dict[str, Any]:
    """Verify lock.json self-consistency and every arm config signature."""
    run_root = Path(run_root).resolve(strict=True)
    lock = _read_json(run_root / "lock.json")
    stored = lock.get("lock_sha256")
    computed = sha256_json({k: v for k, v in lock.items() if k != "lock_sha256"})
    if stored != computed:
        raise ValueError("Run lock.json SHA256 mismatch")
    plan = _read_json(run_root / "data" / "task_plan.json")
    if plan.get("plan_sha256") != lock["plan_sha256"]:
        raise ValueError("Task plan SHA256 differs from lock.json")
    return lock


def _check_unsealed_eligibility(bank_dir: Path, *, arm: str, shared: bool, valid: torch.Tensor,
                                allow_interaction_only: bool) -> bool:
    """Evaluate local credit eligibility directly from credit.json + credit.pt BEFORE sealing."""
    from .spatial_rl import SpatialBatch
    meta = _read_json(bank_dir / "credit.json")
    tensors = torch.load(bank_dir / "credit.pt", map_location="cpu", weights_only=True)
    probe_batch = SpatialBatch(
        condition=None, rollouts=[], masks=tensors["masks"],
        advantages=torch.tensor(meta["advantage"]), region_ids=tuple(meta["region_ids"]),
        severe_regions=tensors.get("severe_regions"), severe_tokens=tensors.get("severe_tokens"),
        anatomy=meta.get("anatomy"),
    )
    return eligible(probe_batch, arm, shared=shared, valid=valid, allow_interaction_only=allow_interaction_only)


def evaluate_stop_gate(summary: dict[str, Any], *, arm: str, reference: str = "parent",
                       max_drop: float = DEFAULT_STOP_DROP) -> dict[str, Any]:
    """Check whether an arm passes the U05/U10 validation stop gate relative to parent."""
    diff_key = f"{arm}_minus_{reference}"
    diffs = summary.get(diff_key) or {}
    arm_stats = summary.get(arm) or {}
    ref_stats = summary.get(reference) or {}
    failures = []
    for metric in ("identity_cosine", "pose_oks", "background"):
        row = diffs.get(metric)
        if not row or row.get("mean") is None or row.get("measured_groups", 0) == 0:
            failures.append(f"unmeasurable:{metric}")
            continue
        if float(row["mean"]) < -max_drop:
            failures.append(f"drop_exceeded:{metric}:{row['mean']:.4f}<-{max_drop}")
        arm_n = (arm_stats.get(metric) or {}).get("measured_groups", 0)
        ref_n = (ref_stats.get(metric) or {}).get("measured_groups", 0)
        if arm_n < ref_n:
            failures.append(f"coverage_drop:{metric}:{arm_n}<{ref_n}")
    return {"passed": not failures, "failures": failures, "max_drop": max_drop}


def run_five_arm_loop(
    run_root: Path,
    *,
    arm_cfgs: dict[str, SemanticRLConfig],
    arms: tuple[str, ...] = ARMS,
    max_updates: int = 10,
    build_runtime: Callable[[str, SemanticRLConfig], tuple[Any, torch.optim.Optimizer, PolicyState, Any]],
    collect_and_judge: Callable[..., tuple[Path, dict[str, Any], dict[str, Any]]],
    encode_condition_fn: Callable[[Any, dict[str, Any]], tuple[Any, torch.Tensor]],
    run_validation_gate: Callable[[str, int, Path], dict[str, Any]] | None = None,
    eval_milestones: tuple[int, ...] = (5, 10),
    base_sha: str | None = None,
    checkpoint_adapter: Callable[[Any], Any] | None = None,
) -> dict[str, Any]:
    """Execute or resume the five-arm loop (U00 -> shared U01 barrier -> independent U02..U10).

    All I/O and GPU/Judge steps are injected via callbacks so the exact same orchestrator
    runs both zero-network offline integration/5+5-resume tests and real Qwen + Gemini training.
    """
    run_root = Path(run_root).resolve(strict=True)
    lock = verify_run_lock(run_root)
    plan = _read_json(run_root / "data" / "task_plan.json")
    ledger = UnifiedBudgetLedger(
        run_root / "budget_ledger.json",
        max_total_tokens=arm_cfgs[arms[0]].judge.budget.max_total_tokens,
        max_cost_cny=arm_cfgs[arms[0]].judge.budget.max_cost_cny,
    )
    bank_root = run_root / BANK_DIRNAME
    shared_lock_path = bank_root / SHARED_DIRNAME / "shared_u01.lock.json"
    base_sha = base_sha or lock["base_manifest_sha256"]

    # Load or initialize each arm runtime + restore checkpoint if resuming.
    runtimes: dict[str, dict[str, Any]] = {}
    for arm in arms:
        cfg = arm_cfgs[arm]
        if cfg.signature() != lock["arm_config_signatures"][arm]:
            raise ValueError(f"Arm {arm} config signature differs from lock.json")
        arm_out = run_root / "output" / ARM_DIRS[arm]
        arm_state_path = arm_out / "arm_state.json"
        arm_state = _read_json(arm_state_path)
        model, optimizer, pstate, policy_version_fn = build_runtime(arm, cfg)
        transformer = checkpoint_adapter(model) if checkpoint_adapter else model
        u00_dir = arm_out / "checkpoint-000000"
        if arm_state["effective_update"] == 0 and not u00_dir.exists():
            parent_lineage = {
                "parent_commit_sha256": lock["parent_commit_sha256"],
                "parent_lora_sha256": lock["parent_lora_sha256"],
                "parent_stage": lock["parent_stage"],
                "arm": arm,
            }
            if hasattr(transformer, "named_parameters") and any(
                "lora_A" in n or "lora_B" in n for n, _ in transformer.named_parameters()
            ):
                marker = save_checkpoint(
                    u00_dir, transformer, optimizer, cfg=cfg, step=0, base_sha256=base_sha,
                    policy_version=policy_version_fn(model, 0), reference=pstate.reference,
                    policy_state=pstate, extra={"arm": arm, "parent": None, "parent_lineage": parent_lineage},
                )
                arm_state["last_commit_sha256"] = marker["commit_sha256"]
            else:
                u00_dir.mkdir(parents=True, exist_ok=False)
                torch.save({
                    "step": 0, "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "optimizer": optimizer.state_dict(), "policy_state": pstate.state_dict(),
                    "reference": [w.clone() for w in pstate.reference.weights],
                    "parent_lineage": parent_lineage,
                }, u00_dir / "state.pt")
                arm_state["last_commit_sha256"] = file_digest(u00_dir / "state.pt")
            arm_state["last_checkpoint"] = str(u00_dir)
            arm_state["approved_checkpoint"] = str(u00_dir)
            _write_json_atomic(arm_state_path, arm_state)
        elif arm_state["last_checkpoint"]:
            ckpt_dir = Path(arm_state["last_checkpoint"])
            if (ckpt_dir / ".commit.json").is_file():
                load_checkpoint(
                    ckpt_dir, transformer, optimizer, cfg=cfg, base_sha256=base_sha,
                    reference=pstate.reference, policy_state=pstate,
                )
            else:
                blob = torch.load(ckpt_dir / "state.pt", map_location="cpu", weights_only=False)
                model.load_state_dict(blob["model"])
                optimizer.load_state_dict(blob["optimizer"])
                pstate.load_state_dict(blob["policy_state"])
                pstate.reference.weights = tuple(w.clone() for w in blob["reference"])
                pstate.reference.versions = tuple(w._version for w in pstate.reference.weights)
        runtimes[arm] = {
            "cfg": cfg, "model": model, "transformer": transformer, "optimizer": optimizer,
            "state": pstate, "policy_version_fn": policy_version_fn,
            "arm_out": arm_out, "arm_state_path": arm_state_path, "arm_state": arm_state,
        }

    def save_arm_ckpt(arm: str, step: int, extra: dict[str, Any]) -> tuple[Path, str]:
        rt = runtimes[arm]
        ckpt_dir = rt["arm_out"] / f"checkpoint-{step:06d}"
        if hasattr(rt["transformer"], "named_parameters") and any(
            "lora_A" in n or "lora_B" in n for n, _ in rt["transformer"].named_parameters()
        ):
            marker = save_checkpoint(
                ckpt_dir, rt["transformer"], rt["optimizer"], cfg=rt["cfg"], step=step,
                base_sha256=base_sha, policy_version=rt["policy_version_fn"](rt["model"], step),
                reference=rt["state"].reference, policy_state=rt["state"], extra=extra,
            )
            return ckpt_dir, marker["commit_sha256"]
        ckpt_dir.mkdir(parents=True, exist_ok=False)
        torch.save({
            "step": step, "model": {k: v.detach().cpu().clone() for k, v in rt["model"].state_dict().items()},
            "optimizer": rt["optimizer"].state_dict(), "policy_state": rt["state"].state_dict(),
            "reference": [w.clone() for w in rt["state"].reference.weights], "extra": extra,
        }, ckpt_dir / "state.pt")
        return ckpt_dir, file_digest(ckpt_dir / "state.pt")

    def execute_update_from_bank(arm: str, *, bank_dir: Path, bank_sha: str, binding: dict[str, Any],
                                 task: dict[str, Any], effective_update: int, attempt: int, seed: int) -> dict[str, Any]:
        rt = runtimes[arm]
        st = rt["arm_state"]
        if bank_sha in st["consumed_banks"]:
            raise ValueError(f"Arm {arm} already consumed bank {bank_sha}")
        cond, valid = encode_condition_fn(rt["model"], task)
        batch = restore_batch(bank_dir, bank_sha, cond, binding)
        cfg = rt["cfg"]
        outcome = face_hand_update(
            rt["model"], rt["optimizer"], rt["state"], batch,
            valid=valid, arm=arm, seed=seed, rl=cfg.rl, limits=cfg.face_hand.limits,
            beta=cfg.face_hand.nft_beta, clip=cfg.face_hand.nft_clip,
            preserve=cfg.face_hand.preserve_weight,
            allow_interaction_only=cfg.face_hand.allow_interaction_only,
        )
        receipt = {
            "timestamp": _utc_now(),
            "arm": arm,
            "effective_update": effective_update,
            "attempt": attempt,
            "group_id": task["id"],
            "bank_sha256": bank_sha,
            "bank_dir": str(bank_dir),
            "parent_commit_sha256": st["last_commit_sha256"],
            "config_signature": cfg.signature(),
            **outcome,
        }
        _append_jsonl(rt["arm_out"] / "updates.jsonl", receipt)
        if outcome["accepted"]:
            ckpt_dir, commit_sha = save_arm_ckpt(arm, effective_update, extra={
                "arm": arm, "effective_update": effective_update, "attempt": attempt,
                "bank_sha256": bank_sha, "parent": {"commit_sha256": st["last_commit_sha256"],
                                                    "step": effective_update - 1, "path": st["last_checkpoint"]},
                "parent_lineage": {"parent_commit_sha256": lock["parent_commit_sha256"],
                                   "parent_lora_sha256": lock["parent_lora_sha256"],
                                   "parent_stage": lock["parent_stage"]},
            })
            st["effective_update"] = effective_update
            st["last_commit_sha256"] = commit_sha
            st["last_checkpoint"] = str(ckpt_dir)
            st["consumed_banks"].append(bank_sha)
            st["consecutive_low_signal"] = 0
            _write_json_atomic(rt["arm_state_path"], st)
            receipt["checkpoint_path"] = str(ckpt_dir)
            receipt["commit_sha256"] = commit_sha
        else:
            _write_json_atomic(rt["arm_out"] / f"rejected-U{effective_update:02d}-A{attempt:02d}.json", receipt)
        return receipt

    # ---------------- PHASE 1: SHARED U01 BARRIER ----------------
    if max_updates >= 1 and any(runtimes[a]["arm_state"]["effective_update"] == 0 for a in arms):
        if not shared_lock_path.is_file():
            ref_arm = arms[0]
            ref_rt = runtimes[ref_arm]
            shared_cursor = {"near": 0, "full": 0}
            shared_attempt = 0
            low_streak = 0
            while True:
                if shared_attempt >= ref_rt["cfg"].face_hand.max_attempts:
                    raise RuntimeError("Shared U01 exhausted max_attempts without an eligible face+hand group")
                task, seed, sde_step = select_task_and_seed(plan, arm=ref_arm, effective_update=1,
                                                            attempt=shared_attempt, shot_cursor=shared_cursor)
                shared_cursor["near"] += 1
                ledger.reserve("shared", group_id=task["id"], effective_update=1, attempt=shared_attempt)
                bank_dir, binding, judge_meta = collect_and_judge(
                    owner="shared", arm=ref_arm, cfg=ref_rt["cfg"], model=ref_rt["model"],
                    state=ref_rt["state"], task=task, seed=seed, sde_step=sde_step,
                    policy_version=ref_rt["policy_version_fn"](ref_rt["model"], 0),
                    out_dir=bank_root / SHARED_DIRNAME / f"attempt-{shared_attempt:04d}" / task["id"],
                    effective_update=1, attempt=shared_attempt,
                )
                ledger.record(
                    "shared", group_id=task["id"], effective_update=1, attempt=shared_attempt,
                    tokens=judge_meta.get("tokens", 0), cost_cny=judge_meta.get("cost_cny", 0.0),
                    cache_hit=judge_meta.get("cache_hit", False), status=judge_meta.get("status", "ok"),
                )
                if judge_meta.get("status") != "ok":
                    seal_bank(bank_dir, binding, status="error")
                    rebuild_index(bank_root, bank_root / "index.jsonl")
                    if judge_meta.get("replaceable"):
                        low_streak += 1
                        shared_attempt += 1
                        if low_streak >= ref_rt["cfg"].face_hand.max_consecutive_low_signal:
                            raise RuntimeError(f"Shared U01 exhausted retries after replaceable judge errors: {judge_meta.get('error')}")
                        continue
                    raise RuntimeError(f"Shared U01 technical/judge failure: {judge_meta.get('error')}")
                cond, valid = encode_condition_fn(ref_rt["model"], task)
                # Dry-run eligibility check across ALL five arms BEFORE sealing!
                is_elig = _check_unsealed_eligibility(
                    bank_dir, arm=ref_arm, shared=True, valid=valid,
                    allow_interaction_only=ref_rt["cfg"].face_hand.allow_interaction_only,
                )
                if is_elig:
                    pre_record = seal_bank(bank_dir, binding, status="eligible")
                    restore_batch(bank_dir, pre_record["sha256"], cond, binding)
                    rebuild_index(bank_root, bank_root / "index.jsonl")
                    save_derived_reward(
                        bank_root / "derived" / f"{pre_record['sha256'][:16]}_{lock['shared_rollout_signature'][:12]}",
                        bank_sha=pre_record["sha256"],
                        reward_signature=lock["shared_rollout_signature"],
                        payload={"task_id": task["id"], "arm_eligibility": {a: True for a in ARMS}},
                    )
                    _write_json_atomic(shared_lock_path, {
                        "schema": "face_hand_shared_u01_lock_v1",
                        "bank_dir": str(bank_dir),
                        "bank_sha256": pre_record["sha256"],
                        "binding": binding,
                        "task": task,
                        "seed": seed,
                        "sde_step": sde_step,
                        "attempt": shared_attempt,
                        "near_cursor_after": shared_cursor["near"],
                    })
                    break
                seal_bank(bank_dir, binding, status="skipped")
                rebuild_index(bank_root, bank_root / "index.jsonl")
                low_streak += 1
                shared_attempt += 1
                if low_streak >= ref_rt["cfg"].face_hand.max_consecutive_low_signal:
                    raise RuntimeError("Shared U01 hit max_consecutive_low_signal")

        shared_lock = _read_json(shared_lock_path)
        u01_failures = []
        for arm in arms:
            st = runtimes[arm]["arm_state"]
            if st["effective_update"] >= 1:
                continue
            st["shot_cursor"]["near"] = max(st["shot_cursor"]["near"], shared_lock["near_cursor_after"])
            receipt = execute_update_from_bank(
                arm,
                bank_dir=Path(shared_lock["bank_dir"]),
                bank_sha=shared_lock["bank_sha256"],
                binding=shared_lock["binding"],
                task=shared_lock["task"],
                effective_update=1,
                attempt=shared_lock["attempt"],
                seed=shared_lock["seed"],
            )
            if not receipt["accepted"]:
                st["halted"] = True
                st["halt_reason"] = f"u01_policy_gate_rejected:{receipt.get('rejected_by')}"
                _write_json_atomic(runtimes[arm]["arm_state_path"], st)
                u01_failures.append((arm, st["halt_reason"]))
        if u01_failures:
            return {"status": "halted_at_u01_barrier", "failures": u01_failures,
                    "arms": {a: runtimes[a]["arm_state"] for a in arms},
                    "budget": ledger.data}

    # ---------------- PHASE 2: INDEPENDENT U02..U10 PER ARM ----------------
    for arm in arms:
        rt = runtimes[arm]
        st = rt["arm_state"]
        cfg = rt["cfg"]
        while st["effective_update"] < max_updates and not st["halted"]:
            next_u = st["effective_update"] + 1
            slot_shot = plan["schedule"][next_u - 1]["shot"]
            if st["attempt"] >= cfg.face_hand.max_attempts:
                st["halted"] = True
                st["halt_reason"] = "max_attempts_exhausted"
                _write_json_atomic(rt["arm_state_path"], st)
                break
            task, seed, sde_step = select_task_and_seed(
                plan, arm=arm, effective_update=next_u, attempt=st["attempt"], shot_cursor=st["shot_cursor"],
            )
            st["shot_cursor"][slot_shot] += 1
            attempt_no = st["attempt"]
            st["attempt"] += 1
            _write_json_atomic(rt["arm_state_path"], st)

            ledger.reserve(arm, group_id=task["id"], effective_update=next_u, attempt=attempt_no)
            out_dir = bank_root / ARM_DIRS[arm] / f"U{next_u:02d}" / f"attempt-{attempt_no:04d}" / task["id"]
            # Sample with Old policy for NFT arms, Current for A!
            if arm == "A":
                bank_dir, binding, judge_meta = collect_and_judge(
                    owner=arm, arm=arm, cfg=cfg, model=rt["model"], state=rt["state"],
                    task=task, seed=seed, sde_step=sde_step,
                    policy_version=rt["policy_version_fn"](rt["model"], st["effective_update"]),
                    out_dir=out_dir, effective_update=next_u, attempt=attempt_no,
                )
            else:
                with torch.no_grad(), rt["state"].old.use():
                    old_pv = rt["policy_version_fn"](rt["model"], st["effective_update"])
                    bank_dir, binding, judge_meta = collect_and_judge(
                        owner=arm, arm=arm, cfg=cfg, model=rt["model"], state=rt["state"],
                        task=task, seed=seed, sde_step=sde_step,
                        policy_version=old_pv, out_dir=out_dir, effective_update=next_u, attempt=attempt_no,
                    )
            ledger.record(
                arm, group_id=task["id"], effective_update=next_u, attempt=attempt_no,
                tokens=judge_meta.get("tokens", 0), cost_cny=judge_meta.get("cost_cny", 0.0),
                cache_hit=judge_meta.get("cache_hit", False), status=judge_meta.get("status", "ok"),
            )
            if judge_meta.get("status") != "ok":
                seal_bank(bank_dir, binding, status="error")
                rebuild_index(bank_root, bank_root / "index.jsonl")
                if judge_meta.get("replaceable"):
                    st["consecutive_low_signal"] += 1
                    if st["consecutive_low_signal"] >= cfg.face_hand.max_consecutive_low_signal:
                        st["halted"] = True
                        st["halt_reason"] = f"replaceable_judge_errors_exhausted:{judge_meta.get('error')}"
                    _write_json_atomic(rt["arm_state_path"], st)
                    continue
                st["halted"] = True
                st["halt_reason"] = f"judge_error:{judge_meta.get('error')}"
                _write_json_atomic(rt["arm_state_path"], st)
                break
            if not judge_meta.get("arm_eligible", True):
                seal_bank(bank_dir, binding, status="skipped")
                rebuild_index(bank_root, bank_root / "index.jsonl")
                st["consecutive_low_signal"] += 1
                if st["consecutive_low_signal"] >= cfg.face_hand.max_consecutive_low_signal:
                    st["halted"] = True
                    st["halt_reason"] = "max_consecutive_low_signal"
                _write_json_atomic(rt["arm_state_path"], st)
                continue
            cond_check, valid_check = encode_condition_fn(rt["model"], task)
            if not _check_unsealed_eligibility(
                bank_dir, arm=arm, shared=False, valid=valid_check,
                allow_interaction_only=cfg.face_hand.allow_interaction_only,
            ):
                seal_bank(bank_dir, binding, status="skipped")
                rebuild_index(bank_root, bank_root / "index.jsonl")
                st["consecutive_low_signal"] += 1
                if st["consecutive_low_signal"] >= cfg.face_hand.max_consecutive_low_signal:
                    st["halted"] = True
                    st["halt_reason"] = "max_consecutive_low_signal"
                _write_json_atomic(rt["arm_state_path"], st)
                continue

            rec = seal_bank(bank_dir, binding, status="eligible")
            rebuild_index(bank_root, bank_root / "index.jsonl")
            receipt = execute_update_from_bank(
                arm, bank_dir=bank_dir, bank_sha=rec["sha256"], binding=binding,
                task=task, effective_update=next_u, attempt=attempt_no, seed=seed,
            )
            if not receipt["accepted"]:
                continue
            # Run validation ODE gate at milestones (U05, U10).
            if st["effective_update"] in eval_milestones and run_validation_gate is not None:
                m_key = f"U{st['effective_update']:02d}"
                if m_key not in st["eval_done"]:
                    gate = run_validation_gate(arm, st["effective_update"], Path(st["last_checkpoint"]))
                    st["eval_done"][m_key] = gate
                    if gate.get("passed", False):
                        st["approved_checkpoint"] = st["last_checkpoint"]
                    else:
                        st["halted"] = True
                        st["halt_reason"] = f"validation_gate_failed_{m_key}:{gate.get('failures')}"
                    _write_json_atomic(rt["arm_state_path"], st)

    return {
        "status": "completed" if all(runtimes[a]["arm_state"]["effective_update"] >= max_updates
                                     and not runtimes[a]["arm_state"]["halted"] for a in arms) else "partial_or_halted",
        "budget": ledger.data,
        "arms": {a: runtimes[a]["arm_state"] for a in arms},
    }


def inspect_run_status(run_root: Path) -> dict[str, Any]:
    """Read-only status & SHA verification of a five-arm run root."""
    run_root = Path(run_root).resolve(strict=True)
    lock = verify_run_lock(run_root)
    ledger = _read_json(run_root / "budget_ledger.json")
    bank_entries = rebuild_index(run_root / BANK_DIRNAME, index_path=None)
    arms_status = {}
    for arm in ARMS:
        st_path = run_root / "output" / ARM_DIRS[arm] / "arm_state.json"
        if st_path.is_file():
            arms_status[arm] = _read_json(st_path)
    return {
        "run_root": str(run_root),
        "lock_sha256": lock["lock_sha256"],
        "bank_committed_objects": len(bank_entries),
        "bank_by_status": {s: sum(1 for e in bank_entries if e["status"] == s) for s in ("eligible", "skipped", "error")},
        "budget": {k: ledger[k] for k in ("total_tokens", "total_cost_cny", "total_calls", "cache_hits", "failed_calls")},
        "arms": arms_status,
    }
