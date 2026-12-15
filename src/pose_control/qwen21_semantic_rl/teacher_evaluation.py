"""Paired image evidence for the Hand Corrector and sigma-window interventions."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from .config import assert_no_secrets, sha256_bytes, sha256_json
from .gates import _complete_gate, _paired_arm, evaluate_correction_gate
from .judge.group_reward.reward_adapter import core_critique
from .timestep_policy import TimestepPolicy


CONTROLS = ("A0", "A1", "A5")
METRICS = ("left_hand", "right_hand", "interaction", "face")
MIN_CONDITIONS = 64


def effective_score(row):
    value = row.get("score_value")
    return row["score"] if value is None else value


def correction_gate(before, after, target, independent_before, independent_after, cfg):
    if before.rubric_sha256 != after.rubric_sha256:
        raise ValueError("Correction rubric changed")
    gate = evaluate_correction_gate(core_critique(before.critique), core_critique(after.critique),
                                    region_id=target, independent_before=independent_before,
                                    independent_after=independent_after, cfg=cfg)
    updated = {r["region_id"]: r for r in after.critique["regions"]}
    prior = {r["region_id"]: r for r in before.critique["regions"]}
    if gate["target"]["comparable"]:
        old_value, new_value = map(effective_score, (prior[target], updated[target]))
        delta = new_value - old_value
        gate["target"].update(discrete_delta=gate["target"]["delta"], effective_delta=delta,
                              before=old_value, after=new_value, delta=delta)
        if delta < cfg.min_target_score_gain:
            gate["reasons"].append("effective_gain_below_minimum")
    changes = {}
    for old in before.critique["regions"]:
        key = old["region_id"]
        if old["body_part"] not in METRICS or not old["evaluable"] or old["confidence"] < cfg.min_confidence:
            continue
        new = updated.get(key)
        comparable = new and new["evaluable"] and new["confidence"] >= cfg.min_confidence
        delta = effective_score(new) - effective_score(old) if comparable else None
        changes[key] = delta
        if key != target and (delta is None or delta < -cfg.max_overall_drop):
            gate["reasons"].append("non_target_lost" if delta is None else "non_target_degraded")
    if after.critique.get("person_count_correct") is False:
        gate["reasons"].append("person_count_changed")
    if after.critique.get("anatomy_diagnosis", {}).get("severe_anatomy_defect") and not gate["body_defects"]:
        gate["reasons"].append("severe_body_defect")
    if before.image.sha256 == after.image.sha256:
        gate["reasons"].append("unchanged_image")
    if gate["target"]["delta"] is not None and gate["target"]["delta"] <= 0:
        gate["reasons"].append("no_improvement")
    gate["region_deltas"] = changes
    gate["passed"] = not gate["reasons"]
    gate["degraded"] = ((gate["target"]["delta"] or 0) < 0 or any(
        "degraded" in r or "drop_exceeded" in r or r in ("new_severe_region_error", "severe_body_defect",
                                                           "non_target_lost", "person_count_changed")
        for r in gate["reasons"]))
    return gate


def _image_metrics(cases, arm):
    values = defaultdict(list)
    gates = [c["arms"][arm]["gate"] for c in cases]
    for gate in gates:
        for key, delta in gate["region_deltas"].items():
            if delta is not None:
                values[key.rsplit(":", 1)[-1]].append(delta)
        for key, row in gate["independent"].items():
            if row["delta"] is not None:
                values[key].append(row["delta"])
    return {"cases": len(gates), "repaired": sum(g["passed"] for g in gates),
            "degraded": sum(g["degraded"] for g in gates),
            "deltas": {key: {"observations": len(x), "median": median(x)} for key, x in values.items()}}


def paired_summary(cases):
    """Same complete-coverage, strict-majority, median and pass-rate rule as Stage 3."""
    comparisons = {}
    gains = []
    seen = set()
    for case in cases:
        if case["rollout_id"] in seen:
            raise ValueError("Repeated evaluation trajectory")
        seen.add(case["rollout_id"])
        arms = case["arms"]
        paired = [arms[name] for name in (*CONTROLS, "corrector")]
        if (any(r["paired_before"] != paired[0]["paired_before"] for r in paired)
                or any(r["paired_before"]["image_sha256"] != case["final_image_sha256"]
                       or r["paired_before"]["rubric_sha256"] != case["rubric_sha256"] for r in arms.values())):
            raise ValueError("Expected Y0 in each blinded comparison workspace")
        if (len({r["budget_sha256"] for r in paired}) != 1
                or any(r["feedback_binding"] != case["binding"] or name != r["arm"] for name, r in arms.items())):
            raise ValueError("Unpaired correction budget or feedback")
        intervention = arms["intervention"]
        if intervention["budget_sha256"] != case["student_budget_sha256"]:
            raise ValueError("Intervention must replay the paired Student seed and schedule")
        gate = intervention["gate"]
        if _complete_gate(gate):
            gains.append(gate["target"]["delta"])
    # All trajectories are audited. Only the first actionable seed per condition votes independently.
    independent = {}
    for case in sorted(cases, key=lambda c: c["rollout_seed"]):
        independent.setdefault(case["condition_key"], case)
    count = len(independent)
    for control in CONTROLS:
        comparisons[control] = _paired_arm([(c["arms"]["corrector"]["gate"], c["arms"][control]["gate"])
                                            for c in cases], len(cases))
    independent_comparisons = {
        arm: _paired_arm([(c["arms"]["corrector"]["gate"], c["arms"][arm]["gate"])
                          for c in independent.values()], count)
        for arm in CONTROLS
    }
    stable = count >= MIN_CONDITIONS and all(row["stable"] for row in
                                            [*comparisons.values(), *independent_comparisons.values()])
    metrics = {arm: _image_metrics(cases, arm) for arm in (*CONTROLS, "corrector", "intervention")}
    passed = metrics["intervention"]["repaired"]
    improved = len(gains) == len(cases) and passed * 2 > len(cases) and median(gains) > 0
    votes = [c["arms"]["intervention"]["gate"] for c in independent.values()]
    improved = (improved and count >= MIN_CONDITIONS and sum(g["passed"] for g in votes) * 2 > count
                and median(g["target"]["delta"] for g in votes) > 0)
    intervention_report = {"stable": improved, "complete": len(gains), "passed": passed,
                           "median_gain": median(gains) if gains else None}
    return {"stable": stable and improved, "corrector_stable": stable, "comparisons": comparisons,
            "independent_comparisons": independent_comparisons, "independent_conditions": count,
            "min_conditions": MIN_CONDITIONS,
            "intervention": intervention_report, "image_metrics": metrics}


def require_evidence(path: Path, review: Path, *, protocol: dict, training_conditions: set[str]):
    """Recompute the decision against a pinned image study and its human spot check."""
    raw = path.read_bytes()
    evidence = json.loads(raw)
    human = json.loads(review.read_bytes())
    assert_no_secrets((evidence, human), context="V2 Teacher evidence")
    if (evidence["schema"] != "teacher_evaluation_v2" or evidence["protocol"] != protocol
            or evidence.get("mock") or evidence.get("mechanism_smoke")):
        raise ValueError("Expected real paired evidence for this Teacher, Student and protocol")
    cases = evidence["cases"]
    heldout = set(evidence["heldout_conditions"])
    if not {c["condition_key"] for c in cases} <= heldout or evidence["actionable"] != len(cases):
        raise ValueError("Teacher study contains unbound cases")
    if heldout & training_conditions:
        raise ValueError("Teacher evaluation conditions overlap training")
    timing = TimestepPolicy(**protocol["timing"])
    for case in cases:
        trace = case["arms"]["intervention"]["sampler"]
        chosen = timing.indices(trace["schedule"], case["error_type"], stochastic_only=protocol["sampler"] == "sde")
        if (case["teacher_checkpoint_sha256"] != protocol["teacher_checkpoint_sha256"]
                or trace["policy_version"] != case["policy_version"] or trace["seed"] != case["rollout_seed"]
                or trace["condition_sha256"] != case["condition_sha256"]
                or trace["method"] != protocol["method"] or trace["gamma"] != protocol["gamma"]
                or trace["regional"] != protocol["regional"] or trace["intervention_indices"] != chosen
                or not trace["schedule"].get("intervention")
                or set(trace["velocity_residuals"]) != {str(i) for i in chosen}):
            raise ValueError("Intervention does not match the selected method, policy or sigma window")
    summary = paired_summary(cases)
    if not summary["stable"] or evidence["summary"] != summary:
        raise ValueError("Stable paired Teacher evidence required")
    ids = {case["rollout_id"] for case in cases if case["arms"]["corrector"]["gate"]["passed"]
           and case["arms"]["intervention"]["gate"]["passed"]}
    reviewed = human.get("approved_rollout_ids", [])
    digest = sha256_bytes(raw)
    if (human.get("evidence_sha256") != digest or human.get("approved") is not True
            or not reviewed or not set(reviewed) <= ids):
        raise ValueError("Missing human review of approved image pairs for this study")
    return {"evidence_sha256": digest, "human_review_sha256": sha256_json(human)}
