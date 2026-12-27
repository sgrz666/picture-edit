"""Locked independent validation, historical regression, and persistent stop-gate tracker.

Reuses `evaluation.py` metrics (`identity_cosine`, `pose_oks`, `background`, `hands_placement`,
`hands_gesture`, `person_count`) with pre-locked thresholds, directions, minimum measurable counts,
applicable coverage checks, separate reporting for 20-pair near-shot validation vs 4-pair regression,
and persistent failure counting + approved vs last checkpoint separation across restarts.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
import statistics
from pathlib import Path
from typing import Any

from .config import assert_no_secrets, sha256_json


GATE_LOCK_SCHEMA = "nft_validation_gate_lock_v2"
GATE_STATE_SCHEMA = "nft_validation_gate_state_v1"

DEFAULT_METRIC_RULES_VAL20: dict[str, dict[str, Any]] = {
    "identity_cosine": {"direction": "higher_is_better", "max_drop": 0.03, "min_measured": 16, "min_coverage_ratio": 0.80},
    "pose_oks": {"direction": "higher_is_better", "max_drop": 0.03, "min_measured": 18, "min_coverage_ratio": 0.90},
    "background": {"direction": "higher_is_better", "max_drop": 0.03, "min_measured": 16, "min_coverage_ratio": 0.80},
    "hands_placement": {"direction": "higher_is_better", "max_drop": 0.03, "min_measured": 18, "min_coverage_ratio": 0.90},
    "hands_gesture": {"direction": "higher_is_better", "max_drop": 0.03, "min_measured": 18, "min_coverage_ratio": 0.90},
    "person_count": {"direction": "higher_is_better", "max_drop": 0.05, "min_measured": 20, "min_coverage_ratio": 0.95},
}

DEFAULT_METRIC_RULES_REG4: dict[str, dict[str, Any]] = {
    "identity_cosine": {"direction": "higher_is_better", "max_drop": 0.04, "min_measured": 3, "min_coverage_ratio": 0.75},
    "pose_oks": {"direction": "higher_is_better", "max_drop": 0.04, "min_measured": 4, "min_coverage_ratio": 1.00},
    "background": {"direction": "higher_is_better", "max_drop": 0.04, "min_measured": 3, "min_coverage_ratio": 0.75},
    "hands_placement": {"direction": "higher_is_better", "max_drop": 0.04, "min_measured": 4, "min_coverage_ratio": 1.00},
    "hands_gesture": {"direction": "higher_is_better", "max_drop": 0.04, "min_measured": 4, "min_coverage_ratio": 1.00},
    "person_count": {"direction": "higher_is_better", "max_drop": 0.05, "min_measured": 4, "min_coverage_ratio": 1.00},
}


def build_validation_gate_lock(
    *,
    base_manifest_sha256: str,
    sft_baseline_sha256: str,
    parent_lora_file_sha256: str,
    parent_lora_digest: str,
    validation_20_ids: Sequence[str],
    regression_4_ids: Sequence[str],
    validation_manifest_shas: Sequence[str],
    regression_manifest_shas: Sequence[str],
    excluded_test_ids: Sequence[str],
    eval_seed: int = 20261214,
    steps: int = 40,
    evaluator_signature: Mapping[str, Any],
    check_schedule: Sequence[int] = (1, 5, 10),
    max_consecutive_failures: int = 2,
    val_rules: Mapping[str, Mapping[str, Any]] | None = None,
    reg_rules: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Create a SHA256-locked validation/regression stop-gate specification."""
    val_list = list(validation_20_ids)
    reg_list = list(regression_4_ids)
    test_set = set(excluded_test_ids)
    if sft_baseline_sha256 == parent_lora_file_sha256:
        raise ValueError("SFT baseline must be distinct from the RL parent")
    if (len(val_list) != 20 or len(reg_list) != 4 or len(set(val_list + reg_list)) != 24
            or len(validation_manifest_shas) != 20 or len(regression_manifest_shas) != 4):
        raise ValueError("Pin 20 validation and four distinct regression pairs and their manifests")
    if not evaluator_signature or evaluator_signature.get("pose_backend") != "sdpose":
        raise ValueError("Pin the independent SDPose evaluator")
    for value in (base_manifest_sha256, sft_baseline_sha256, parent_lora_file_sha256, parent_lora_digest,
                  *validation_manifest_shas, *regression_manifest_shas):
        if not isinstance(value, str) or len(value) != 64 or set(value) - set("0123456789abcdef"):
            raise ValueError("Invalid validation SHA256")
    if (set(val_list) & test_set) or (set(reg_list) & test_set):
        raise ValueError("Independent test IDs cannot overlap with validation or regression sets")
    if steps != 40:
        raise ValueError("Validation/regression ODE evaluation must use 40 steps")
    if type(max_consecutive_failures) is not int or max_consecutive_failures < 1:
        raise ValueError("max_consecutive_failures must be a positive integer")

    payload: dict[str, Any] = {
        "schema": GATE_LOCK_SCHEMA,
        "base_manifest_sha256": base_manifest_sha256,
        "sft_baseline_sha256": sft_baseline_sha256,
        "parent_lora_file_sha256": parent_lora_file_sha256,
        "parent_lora_digest": parent_lora_digest,
        "eval_seed": int(eval_seed),
        "steps": int(steps),
        "sampler": "ode",
        "evaluator_signature": dict(evaluator_signature),
        "check_schedule": [int(s) for s in check_schedule],
        "max_consecutive_failures": max_consecutive_failures,
        "validation_20": {
            "group_ids": val_list,
            "manifest_shas": list(validation_manifest_shas),
            "count": len(val_list),
            "rules": {k: dict(v) for k, v in (val_rules or DEFAULT_METRIC_RULES_VAL20).items()},
        },
        "regression_4": {
            "group_ids": reg_list,
            "manifest_shas": list(regression_manifest_shas),
            "count": len(reg_list),
            "rules": {k: dict(v) for k, v in (reg_rules or DEFAULT_METRIC_RULES_REG4).items()},
        },
        "excluded_test_ids_sha256": sha256_json(sorted(test_set)),
        "excluded_test_count": len(test_set),
    }
    payload["lock_sha256"] = sha256_json(payload)
    return payload


def verify_validation_gate_lock(lock: Mapping[str, Any], *, expected_lock_sha256: str | None = None) -> str:
    if lock.get("schema") != GATE_LOCK_SCHEMA:
        raise ValueError("Unexpected validation gate lock schema")
    stored = lock.get("lock_sha256")
    computed = sha256_json({k: v for k, v in lock.items() if k != "lock_sha256"})
    if stored != computed:
        raise ValueError("Validation gate lock SHA256 mismatch")
    if expected_lock_sha256 is not None and computed != expected_lock_sha256:
        raise ValueError("Validation gate lock SHA256 differs from expected pin")
    return computed


def evaluate_suite_gate(
    lock: Mapping[str, Any],
    *,
    eval_report: Mapping[str, Any],
    suite: str,
    arm: str,
    reference: str = "parent",
) -> dict[str, Any]:
    """Evaluate one locked suite (`validation_20` or `regression_4`) against parent baseline."""
    lock_sha = verify_validation_gate_lock(lock)
    if suite not in ("validation_20", "regression_4"):
        raise ValueError(f"Unknown evaluation suite: {suite!r}")
    suite_lock = lock[suite]

    # Hard runtime/fairness checks — evaluator failures or seed mismatches abort immediately.
    if eval_report.get("evaluator_error"):
        raise RuntimeError(f"Evaluator failure during {suite}: {eval_report['evaluator_error']}")
    if eval_report.get("seed") != lock["eval_seed"]:
        raise ValueError(f"Eval seed mismatch for {suite}: {eval_report.get('seed')} != {lock['eval_seed']}")
    if eval_report.get("steps") != lock["steps"]:
        raise ValueError(f"Eval steps mismatch for {suite}: {eval_report.get('steps')} != {lock['steps']}")
    if eval_report.get("base_manifest_sha256") != lock["base_manifest_sha256"]:
        raise ValueError("Eval report base_manifest_sha256 mismatch")
    # run_eval_arms writes the worker's measured identity in 'evaluator'.
    if eval_report.get("evaluator") != lock["evaluator_signature"]:
        raise ValueError("Actual evaluator differs from locked evaluators")
    if [f.get("sha256") for f in eval_report.get("manifests", [])] != suite_lock["manifest_shas"]:
        raise ValueError("Evaluation condition manifests changed")
    policies = eval_report.get("policies", {})
    if reference not in ("parent", "sft") or arm in ("parent", "sft"):
        raise ValueError("Expected an independent candidate, parent and SFT")
    for name, expected in (("parent", lock["parent_lora_file_sha256"]), ("sft", lock["sft_baseline_sha256"])):
        if (policies.get(name, {}).get("lora") or {}).get("sha256") != expected:
            raise ValueError(f"Evaluation {name} SHA differs from the lock")
    candidate_sha = (policies.get(arm, {}).get("lora") or {}).get("sha256")
    if not candidate_sha or candidate_sha in (lock["sft_baseline_sha256"], lock["parent_lora_file_sha256"]):
        raise ValueError("Missing or misbound evaluation checkpoint")

    reported_groups = [g["group_id"] for g in eval_report.get("groups", [])]
    if reported_groups != suite_lock["group_ids"]:
        raise ValueError(f"Eval groups for {suite} differ from locked group list")

    for group in eval_report["groups"]:
        arms = group.get("arms", {})
        trace = arms.get("parent", {}).get("fairness") or {}
        schedule = trace.get("schedule") or {}
        if (not trace.get("initial_noise_sha256") or not trace.get("condition_sha256")
                or len(schedule.get("timesteps", [])) != 40 or schedule.get("sde_steps") != []
                or any(arms.get(name, {}).get("fairness") != trace for name in ("sft", arm))):
            raise ValueError("Different condition, initial noise or ODE schedule across evaluation arms")

    total_groups = suite_lock["count"]
    failures: list[str] = []
    metric_checks: dict[str, dict[str, Any]] = {}
    for metric, rule in suite_lock["rules"].items():
        # Recompute both comparisons on paired samples rather than relying on rounded means.
        pairs = [(g["arms"][arm]["metrics"][metric], g["arms"][reference]["metrics"][metric])
                 for g in eval_report["groups"]]
        candidate = [x for x, _ in pairs if x is not None]
        baseline = [y for _, y in pairs if y is not None]
        diff = [x - y for x, y in pairs if x is not None and y is not None]
        a_n, r_n, d_n = len(candidate), len(baseline), len(diff)
        a_mean = statistics.fmean(candidate) if candidate else None
        r_mean = statistics.fmean(baseline) if baseline else None
        d_mean = statistics.fmean(diff) if diff else None
        coverage = float(a_n / total_groups) if total_groups else 0.0
        ref_coverage = float(r_n / total_groups) if total_groups else 0.0

        reasons: list[str] = []
        if a_mean is None or r_mean is None or d_mean is None or not all(
            isinstance(x, (int, float)) and math.isfinite(x) for x in (a_mean, r_mean, d_mean)
        ):
            reasons.append(f"unmeasurable:{metric}")
        else:
            if a_n < int(rule["min_measured"]) or d_n < int(rule["min_measured"]):
                reasons.append(f"below_min_measured:{metric}:{a_n}<{rule['min_measured']}")
            if coverage < float(rule["min_coverage_ratio"]):
                reasons.append(f"below_min_coverage:{metric}:{coverage:.3f}<{rule['min_coverage_ratio']}")
            if a_n < r_n:
                reasons.append(f"coverage_drop:{metric}:{a_n}<{r_n}")
            max_drop = float(rule["max_drop"])
            if rule["direction"] == "higher_is_better":
                if float(d_mean) < -max_drop:
                    reasons.append(f"drop_exceeded:{metric}:{d_mean:.4f}<-{max_drop}")
            else:
                if float(d_mean) > max_drop:
                    reasons.append(f"increase_exceeded:{metric}:{d_mean:.4f}>{max_drop}")

        failures.extend(reasons)
        metric_checks[metric] = {
            "arm_mean": a_mean,
            "ref_mean": r_mean,
            "delta_mean": d_mean,
            "arm_measured": a_n,
            "ref_measured": r_n,
            "coverage_ratio": coverage,
            "ref_coverage_ratio": ref_coverage,
            "rule": rule,
            "passed": not reasons,
            "reasons": reasons,
        }

    return {
        "suite": suite,
        "arm": arm,
        "reference": reference,
        "candidate_sha256": candidate_sha,
        "lock_sha256": lock_sha,
        "total_groups": total_groups,
        "passed": not failures,
        "failures": failures,
        "metric_checks": metric_checks,
    }


def evaluate_combined_gate(
    lock: Mapping[str, Any],
    *,
    val_report: Mapping[str, Any],
    reg_report: Mapping[str, Any],
    arm: str,
    reference: str = "parent",
) -> dict[str, Any]:
    """Evaluate 20-pair validation and 4-pair historical regression separately, then combine verdict."""
    if reference != "parent":
        raise ValueError("Parent and SFT comparisons are both mandatory")
    results = {}
    failures = []
    for name, report in (("validation_20", val_report), ("regression_4", reg_report)):
        for ref in ("parent", "sft"):
            result = evaluate_suite_gate(lock, eval_report=report, suite=name, arm=arm, reference=ref)
            results[name if ref == "parent" else name + "_vs_sft"] = result
            failures.extend(f"{name}:{ref}:{reason}" for reason in result["failures"])
    candidates = {r["candidate_sha256"] for r in results.values()}
    if len(candidates) != 1:
        raise ValueError("Evaluation suites used different checkpoints")
    return {
        **results, "passed": not failures, "failures": failures,
        "candidate_sha256": candidates.pop(), "lock_sha256": lock["lock_sha256"],
        "check_schedule": lock["check_schedule"],
    }


class GateStateTracker:
    """Persistent stop-gate state separating `approved_checkpoint` from `last_checkpoint`."""

    def __init__(self, path: Path, *, lock_sha256: str, max_consecutive_failures: int = 2):
        self.path = Path(path)
        self.lock_sha256 = lock_sha256
        if self.path.is_file():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            stored = data.pop("state_sha256", None)
            if stored != sha256_json(data):
                raise ValueError("Gate state file SHA256 mismatch")
            if data.get("lock_sha256") != lock_sha256:
                raise ValueError("Gate state lock_sha256 differs from active validation lock")
            self.state = data
        else:
            self.state = {
                "schema": GATE_STATE_SCHEMA,
                "lock_sha256": lock_sha256,
                "max_consecutive_failures": int(max_consecutive_failures),
                "consecutive_failures": 0,
                "stopped": False,
                "stop_reason": None,
                "approved_checkpoint": None,
                "last_checkpoint": None,
                "history": [],
            }
            self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {**self.state, "state_sha256": sha256_json(self.state)}
        assert_no_secrets(payload, context="nft_gate_state")
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def record_gate(
        self,
        *,
        step: int,
        checkpoint: Mapping[str, Any],
        gate_result: Mapping[str, Any],
    ) -> dict[str, Any]:
        if self.state["stopped"]:
            raise RuntimeError(f"Training already stopped by validation gate: {self.state['stop_reason']}")
        if (checkpoint.get("step") != step or not checkpoint.get("lora_file_sha256")
                or gate_result.get("candidate_sha256") != checkpoint["lora_file_sha256"]
                or gate_result.get("lock_sha256") != self.state["lock_sha256"]
                or gate_result.get("check_schedule", [])[len(self.state["history"]):][:1] != [step]):
            raise ValueError("Mismatched validation checkpoint, lock or schedule")
        ckpt_copy = dict(checkpoint)
        self.state["last_checkpoint"] = ckpt_copy
        passed = bool(gate_result["passed"])
        if passed:
            self.state["approved_checkpoint"] = ckpt_copy
            self.state["consecutive_failures"] = 0
        else:
            self.state["consecutive_failures"] += 1
            if self.state["consecutive_failures"] >= self.state["max_consecutive_failures"]:
                self.state["stopped"] = True
                self.state["stop_reason"] = (
                    f"consecutive_validation_degradation:{self.state['consecutive_failures']}"
                )
        entry = {
            "step": int(step),
            "passed": passed,
            "consecutive_failures": self.state["consecutive_failures"],
            "stopped": self.state["stopped"],
            "stop_reason": self.state["stop_reason"],
            "checkpoint": ckpt_copy,
            "approved_checkpoint": self.state["approved_checkpoint"],
            "failures": list(gate_result.get("failures", [])),
        }
        self.state["history"].append(entry)
        self.save()
        return entry
