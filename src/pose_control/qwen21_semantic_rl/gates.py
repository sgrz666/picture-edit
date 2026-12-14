"""Auditable, fail-closed acceptance for semantic Teacher corrections."""

from __future__ import annotations

import math
from statistics import median

from .config import CorrectionConfigSpec
from .judge.schema import ANATOMY_ERRORS, validate_critique, hand_value
from .judge.strict import SEVERE


_PRESERVE = ("identity", "clothing", "background")
_REQUIRED_INDEPENDENT = ("pose_oks", "identity_cosine", "background")
_TEACHER_ARMS = ("A4", "A5")
_OBSERVED = ("passed", "degraded")
_SEVERE_ERRORS = frozenset({
    "missing_abnormal", "extra_finger", "missing_finger", "fused_fingers", "joint_deformation",
    "wrist_disconnect", "contact", "penetration", "spatial_occlusion", "face_structure", "pose",
})


def _finite_number(value, lower: float, upper: float) -> bool:
    return type(value) in (int, float) and lower <= value <= upper and math.isfinite(value)


def _below(value: float, minimum: float) -> bool:
    return value < minimum and not math.isclose(value, minimum, abs_tol=1e-12, rel_tol=0.0)


def _delta_record(before: float | None, after: float | None) -> dict:
    return {"before": before, "after": after, "delta": None if before is None or after is None else after - before}


def _validated_regions(payload: dict) -> dict:
    if not isinstance(payload, dict) or not isinstance(payload.get("regions"), list):
        raise ValueError("Expected a Judge critique object with scored regions")
    wire = []
    for row in payload["regions"]:
        if not isinstance(row, dict):
            raise ValueError("Expected a Judge region object")
        wire.append({key: value for key, value in row.items() if key not in ("score_value", "score_source")})
    validate_critique({**payload, "regions": wire}, hand_attributes=any("hand_attributes" in r for r in wire))

    for row in payload["regions"]:
        value, source = row.get("score_value"), row.get("score_source")
        if value is not None and (not row["evaluable"] or not _finite_number(value, 0.0, 4.0)):
            raise ValueError("Invalid effective Judge region score")
        if row.get("hand_attributes") is not None:
            if source != "hand_attributes" or value != hand_value(row):
                raise ValueError("Unbound hand attribute score")
            continue
        if (source not in (None, "discrete", "logprob_expected")
                or (source == "discrete" and value is not None and value != row["score"])
                or (source == "logprob_expected" and value is None)):
            raise ValueError("Inconsistent Judge region score source")
    return {row["region_id"]: row for row in payload["regions"]}


def _regional_score(row: dict | None) -> float | None:
    if row is None or not row["evaluable"]:
        return None
    return float(row["score"] if row.get("score_value") is None else row["score_value"])


def _target_report(before: dict | None, after: dict | None, cfg: CorrectionConfigSpec, reasons: list[str]) -> dict:
    count_before = len(reasons)
    report = {**_delta_record(_regional_score(before), _regional_score(after)),
              "min_gain": cfg.min_target_score_gain, "min_confidence": cfg.min_confidence}
    eligible = True
    for phase, row in (("before", before), ("after", after)):
        report[f"{phase}_raw_score"] = row["score"] if row is not None else None
        report[f"{phase}_confidence"] = row["confidence"] if row is not None else None
        report[f"{phase}_visibility"] = row["visibility"] if row is not None else None
        source = None
        if row is None or not row["evaluable"]:
            reasons.append(f"target_{phase}_ineligible")
            eligible = False
        else:
            source = (row.get("score_source") or "score_value") if row.get("score_value") is not None else "discrete"
            if _below(row["confidence"], cfg.min_confidence):
                reasons.append(f"target_{phase}_low_confidence")
                eligible = False
        report[f"{phase}_score_source"] = source
    if report["delta"] is not None and _below(report["delta"], cfg.min_target_score_gain):
        reasons.append("target_gain_below_minimum")
    report["comparable"] = eligible
    report["status"] = "passed" if len(reasons) == count_before else "failed"
    return report


def _new_severe_regions(before: dict, after: dict) -> list[dict]:
    findings = []
    for region_id, row in after.items():
        old = before.get(region_id)
        if (old and old["evaluable"] and old["score"] >= 3 and row["evaluable"]
                and row["score"] <= 1 and row["error_type"] in (_SEVERE_ERRORS | SEVERE)):
            findings.append({
                "region_id": region_id, "person_id": row["person_id"], "body_part": row["body_part"],
                "before_raw_score": old["score"], "after_raw_score": row["score"],
                "after_visibility": row["visibility"], "after_confidence": row["confidence"],
                "error_type": row["error_type"],
            })
    return findings


def _metric_value(record: dict, metric: str, lower: float) -> tuple[float | None, str]:
    value = record.get(metric)
    if value is None:
        return None, "unavailable"
    if not _finite_number(value, lower, 1.0):
        return None, "invalid"
    return float(value), "measured"


def _source_a_status(before: dict, after: dict) -> str | None:
    for record in (before, after):
        index = record.get("background_source_index", 0)
        if record.get("background_reference", "source_a") != "source_a" or type(index) is not int or index != 0:
            return "background_reference_mismatch"
    if before.get("background_support_sha256") != after.get("background_support_sha256"):
        return "background_support_mismatch"
    return None


def _compare_independent(before: dict, after: dict, cfg: CorrectionConfigSpec, reasons: list[str]) -> dict:
    reports = {}
    for metric, lower, max_drop in (
        ("pose_oks", 0.0, cfg.max_pose_oks_drop),
        ("identity_cosine", -1.0, cfg.max_id_cos_drop),
        ("background", 0.0, cfg.max_bg_drop),
    ):
        old, old_state = _metric_value(before, metric, lower)
        new, new_state = _metric_value(after, metric, lower)
        entry = {**_delta_record(old, new), "before_status": old_state, "after_status": new_state, "max_drop": max_drop}
        mismatch = _source_a_status(before, after) if metric == "background" else None
        if "invalid" in (old_state, new_state):
            entry["status"] = "invalid"
            reasons.append(f"{metric}_invalid")
        elif entry["delta"] is None:
            entry["status"] = "unavailable"
            reasons.append(f"{metric}_unavailable")
        elif mismatch:
            entry.update(delta=None, status="incomparable")
            reasons.append(mismatch)
        elif _below(entry["delta"], -max_drop):
            entry["status"] = "degraded"
            reasons.append(f"{metric}_drop_exceeded")
        else:
            entry["status"] = "passed"
        reports[metric] = entry

    metric = "hand_plausibility"
    old, old_state = _metric_value(before, metric, 0.0)
    new, new_state = _metric_value(after, metric, 0.0)
    old_diagnostic = before.get("hand_plausibility_status")
    new_diagnostic = after.get("hand_plausibility_status")
    entry = {**_delta_record(old, new), "before_status": old_state, "after_status": new_state, "max_drop": 0.0}
    if "invalid" in (old_state, new_state):
        entry["status"] = "invalid"
        reasons.append("hand_plausibility_invalid")
    elif old is None or old_diagnostic == "candidate_miss":
        entry.update(delta=None, status="not_applicable", evidence="baseline_unmeasurable")
    elif new is None or new_diagnostic == "candidate_miss":
        entry.update(delta=None, status="lost", evidence="correction_unmeasurable")
        reasons.append("hand_plausibility_lost")
    elif _below(entry["delta"], 0.0):
        entry["status"] = "degraded"
        reasons.append("hand_plausibility_degraded")
    else:
        entry["status"] = "passed"
    reports[metric] = entry
    return reports


def evaluate_correction_gate(
    before: dict,
    after: dict,
    *,
    region_id: str,
    independent_before: dict,
    independent_after: dict,
    cfg: CorrectionConfigSpec,
) -> dict:
    """Decide whether a paired Teacher correction has comparable evidence.

    The orchestrator binds both Judge results to the same rubric and both
    independent scores to fixed evaluator support. ``identity_cosine`` is
    raw cosine, ``background`` is measured on Source A support, and optional
    ``hand_plausibility_status='candidate_miss'`` identifies a detector miss.
    Each reported delta is correction minus baseline.
    """
    drops = (cfg.max_overall_drop, cfg.max_pose_oks_drop, cfg.max_id_cos_drop, cfg.max_bg_drop)
    if (not isinstance(region_id, str) or not region_id.strip() or not _finite_number(cfg.min_confidence, 0.0, 1.0)
            or any(not _finite_number(value, 0.0, math.inf) for value in (cfg.min_target_score_gain, *drops))):
        raise ValueError("Invalid target identifier or correction gate thresholds")

    reasons, critique_errors, regions = [], {}, {}
    for phase, payload in (("before", before), ("after", after)):
        try:
            regions[phase] = _validated_regions(payload)
        except ValueError as exc:
            reasons.append(f"{phase}_critique_invalid")
            critique_errors[phase] = str(exc)
    paired = len(regions) == 2
    region_bindings_match = paired
    if paired:
        old_bindings = {key: (row["person_id"], row["body_part"]) for key, row in regions["before"].items()}
        new_bindings = {key: (row["person_id"], row["body_part"]) for key, row in regions["after"].items()}
        if old_bindings != new_bindings:
            reasons.append("critique_region_binding_mismatch")
            region_bindings_match = False
        if any(region_id not in rows for rows in regions.values()):
            reasons.append("target_region_missing")

    # A structurally invalid critique cannot contribute even a descriptive gain.
    old_target = regions["before"].get(region_id) if paired else None
    new_target = regions["after"].get(region_id) if paired else None
    target = _target_report(old_target, new_target, cfg, reasons)
    if not region_bindings_match:
        target.update(delta=None, comparable=False, status="unavailable")

    overall = {**_delta_record(before["overall"] if paired else None, after["overall"] if paired else None),
               "max_drop": cfg.max_overall_drop, "status": "unavailable"}
    preservation = {}
    severe = _new_severe_regions(regions["before"], regions["after"]) if region_bindings_match else []
    defects = [key for key, row in regions.get("after", {}).items()
               if row["error_type"] in ANATOMY_ERRORS]
    if defects:
        reasons.append("severe_body_defect")
    if severe:
        reasons.append("new_severe_region_error")
    if paired:
        if _below(overall["delta"], -cfg.max_overall_drop):
            overall["status"] = "degraded"
            reasons.append("overall_drop_exceeded")
        else:
            overall["status"] = "passed"
        for name in _PRESERVE:
            entry = _delta_record(before["preservation"][name], after["preservation"][name])
            if entry["delta"] is None:
                entry["status"] = "unavailable"
                reasons.append(f"preservation_{name}_unavailable")
            elif entry["delta"] < 0:
                entry["status"] = "degraded"
                reasons.append(f"preservation_{name}_degraded")
            else:
                entry["status"] = "passed"
            preservation[name] = entry

    if not isinstance(independent_before, dict):
        reasons.append("independent_before_invalid")
        independent_before = {}
    if not isinstance(independent_after, dict):
        reasons.append("independent_after_invalid")
        independent_after = {}
    independent = _compare_independent(independent_before, independent_after, cfg, reasons)
    return {"passed": not reasons, "reasons": reasons, "region_id": region_id, "target": target, "overall": overall,
            "preservation": preservation, "independent": independent, "new_severe_regions": severe, "body_defects": defects,
            "critique_errors": critique_errors}


def _target_delta(gate: dict | None) -> float | None:
    target = gate.get("target") if isinstance(gate, dict) else None
    if not isinstance(target, dict) or target.get("comparable") is not True:
        return None
    delta = target.get("delta")
    return float(delta) if _finite_number(delta, -4.0, 4.0) else None


def _complete_gate(gate: dict | None) -> bool:
    if _target_delta(gate) is None or type(gate.get("passed")) is not bool:
        return False
    independent, preservation, overall = (gate.get(field) for field in ("independent", "preservation", "overall"))
    if not all(isinstance(value, dict) for value in (independent, preservation, overall)):
        return False
    for section, keys in ((independent, _REQUIRED_INDEPENDENT), (preservation, _PRESERVE)):
        for key in keys:
            entry = section.get(key)
            if not isinstance(entry, dict) or entry.get("status") not in _OBSERVED:
                return False
    hand = independent.get("hand_plausibility")
    return (overall.get("status") in _OBSERVED and isinstance(hand, dict)
            and hand.get("status") in (*_OBSERVED, "not_applicable", "lost"))


def _paired_differences(differences: list[float]) -> dict:
    wins = sum(_below(0.0, value) for value in differences)
    losses = sum(_below(value, 0.0) for value in differences)
    return {"paired_cases": len(differences), "wins": wins, "ties": len(differences) - wins - losses,
            "losses": losses, "median_difference": median(differences) if differences else None}


def _paired_arm(matched: list[tuple[dict | None, dict | None]], expected: int) -> dict:
    gains, complete = [], []
    for left, right in matched:
        teacher, control = _target_delta(left), _target_delta(right)
        if teacher is not None and control is not None:
            gains.append(teacher - control)
        if _complete_gate(left) and _complete_gate(right):
            complete.append((left, right))
    target = _paired_differences(gains)
    gate_count = len(complete)
    passes = sum(left["passed"] for left, _ in complete)
    control_passes = sum(right["passed"] for _, right in complete)
    independent = {}
    for metric in (*_REQUIRED_INDEPENDENT, "hand_plausibility"):
        differences = []
        for left, right in complete:
            left_entry, right_entry = (gate["independent"][metric] for gate in (left, right))
            a, b = left_entry.get("delta"), right_entry.get("delta")
            if (_finite_number(a, -2.0, 2.0) and _finite_number(b, -2.0, 2.0)
                    and left_entry["status"] in _OBSERVED and right_entry["status"] in _OBSERVED):
                differences.append(a - b)
        independent[metric] = _paired_differences(differences)

    full = gate_count == expected and expected > 0
    stable = (full and target["wins"] * 2 > expected and _below(0.0, target["median_difference"])
              and passes > control_passes)
    return {
        "stable": stable, "expected_cases": expected, "matched_cases": len(matched), "full_coverage": full,
        "target": target, "independent": independent,
        "gate": {"paired_cases": gate_count, "teacher_passes": passes, "control_passes": control_passes,
                 "teacher_pass_rate": passes / gate_count if gate_count else None,
                 "control_pass_rate": control_passes / gate_count if gate_count else None},
    }


def paired_teacher_evidence(records: list[dict], *, comparators: tuple[str, ...] = ("A0", "A1", "A6")) -> dict:
    """Summarize paired evidence from records with ``case_id``, ``arm`` and ``gate``.

    An arm is stable with complete paired evidence, a strict majority of
    target-gain wins, a positive median paired difference, and a higher paired
    gate pass rate against every control. This is the descriptive pilot rule.
    """
    if (not comparators or len(set(comparators)) != len(comparators)
            or any(not isinstance(arm, str) or not arm or arm in _TEACHER_ARMS for arm in comparators)):
        raise ValueError("Expected distinct control arms outside A4 and A5")
    by_case = {}
    for record in records:
        case_id, arm = record["case_id"], record["arm"]
        if not all(isinstance(value, str) and value for value in (case_id, arm)):
            raise ValueError("Paired Teacher rows require nonempty case and arm identifiers")
        case = by_case.setdefault(case_id, {})
        if arm in case:
            raise ValueError("Duplicate case and arm in paired Teacher evidence")
        case[arm] = record.get("gate")

    expected = len(by_case)
    arms = (*_TEACHER_ARMS, *comparators)
    incomplete = sorted(case_id for case_id, case in by_case.items() if not all(_complete_gate(case.get(arm)) for arm in arms))
    comparisons = {
        arm: {
            control: _paired_arm([(case[arm], case[control]) for case in by_case.values() if arm in case and control in case], expected)
            for control in comparators
        }
        for arm in _TEACHER_ARMS
    }
    stable = [arm for arm, pairs in comparisons.items() if not incomplete and all(row["stable"] for row in pairs.values())]
    return {
        "stable": bool(stable), "stable_arms": stable, "comparators": list(comparators),
        "expected_cases": expected, "complete_cases": expected - len(incomplete), "incomplete_case_ids": incomplete,
        "coverage_by_arm": {
            arm: {"recorded_cases": sum(arm in case for case in by_case.values()),
                  "complete_gate_cases": sum(_complete_gate(case.get(arm)) for case in by_case.values())}
            for arm in arms
        },
        "comparisons": comparisons,
    }
