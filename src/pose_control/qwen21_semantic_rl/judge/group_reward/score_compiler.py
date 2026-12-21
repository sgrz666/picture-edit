"""Expected Reward Compiler: compile validated 0-4 probability distributions into continuous rewards."""
from __future__ import annotations

from copy import deepcopy
import math
from typing import Any, Mapping

from .manifest import FACE_HAND_PROTOCOL, GROUP_PROTOCOL_VERSION
from .response_validator import is_severe_region_row, validate_score_distribution


SOURCE_TOKEN_LOGPROB = "token_logprob_expectation"
SOURCE_SELF_REPORTED = "self_reported_probability_expectation"
SOURCE_DISCRETE = "discrete_integer"

VALID_SCORE_MODES = ("integer", "expected", "rank", "expected_rank")


def expected_score_from_distribution(
    dist: Mapping[str, int] | None,
    *,
    score: int | None,
    evaluable: bool,
    severe_cap: int | None = None,
    context: str = "region",
) -> tuple[float | None, float | None]:
    """Compute exact (expected_score_0_4, normalized_reward_0_1) from 0..100 integer probabilities.

    Raises ValueError on any invalid distribution (no silent normalization or NaN fallback).
    """
    validate_score_distribution(
        dist,
        score,
        evaluable=evaluable,
        severe_cap=severe_cap,
        context=context,
    )
    if not evaluable:
        return None, None
    assert dist is not None
    expected = math.fsum(k * int(dist[str(k)]) for k in range(5)) / 100.0
    if not math.isfinite(expected) or not 0.0 <= expected <= 4.0:
        raise ValueError(f"{context}: non-finite or out-of-range expected score {expected}")
    normalized = expected / 4.0
    return expected, normalized


def compile_expected_scores(
    validated_response: Mapping[str, Any],
    *,
    score_mode: str = "expected",
    strict_anatomy_gate: bool = True,
    protocol_version: str = GROUP_PROTOCOL_VERSION,
) -> dict[str, Any]:
    """Compile a validated group response into continuous expected rewards without losing provenance.

    Note:
    - `score_value` is stored on the [0, 4] scale so downstream `regions.py::_normalized_score`
      performs the single `/ 4` normalization (never divided by 4 twice).
    - `normalized_reward` on [0, 1] is stored explicitly alongside `expected_score` for reporting
      and rank fusion.
    """
    if score_mode not in VALID_SCORE_MODES:
        raise ValueError(f"Unsupported score_mode: {score_mode!r}; expected one of {VALID_SCORE_MODES}")
    if validated_response.get("schema_version") == FACE_HAND_PROTOCOL:
        protocol_version = FACE_HAND_PROTOCOL
        strict_anatomy_gate = True

    use_expected = score_mode in ("expected", "expected_rank")
    compiled_candidates: list[dict[str, Any]] = []

    for cand in validated_response["candidates"]:
        cid = cand["candidate_id"]
        anat = cand["anatomy_diagnosis"]
        severe_overall_cap = 1 if (strict_anatomy_gate and anat["severe_anatomy_defect"]) else None
        overall_exp, overall_norm = expected_score_from_distribution(
            cand["overall_distribution"],
            score=cand["overall_score"],
            evaluable=True,
            severe_cap=severe_overall_cap,
            context=f"{cid}.overall",
        )
        overall_score_value = overall_exp if use_expected else float(cand["overall_score"])
        overall_source = SOURCE_SELF_REPORTED if use_expected else SOURCE_DISCRETE

        compiled_regions: list[dict[str, Any]] = []
        for row in cand["regions"]:
            rid = row["region_id"]
            ev = bool(row["evaluable"])
            severe = is_severe_region_row(row) if ev else False
            cap = 1 if (strict_anatomy_gate and severe) else None
            exp_val, norm_val = expected_score_from_distribution(
                row["score_distribution"],
                score=row["score"],
                evaluable=ev,
                severe_cap=cap,
                context=f"{cid}.{rid}",
            )
            if not ev:
                score_value = None
                active_norm = None
                source = SOURCE_SELF_REPORTED if use_expected else SOURCE_DISCRETE
            elif use_expected:
                score_value = exp_val
                active_norm = norm_val
                source = SOURCE_SELF_REPORTED
            else:
                score_value = float(row["score"])
                active_norm = float(row["score"]) / 4.0
                source = SOURCE_DISCRETE

            gate_records = {
                "severe_defect": severe,
                "severe_cap_applied": cap,
                "evaluable": ev,
                "visibility": row["visibility"],
            }
            compiled_regions.append({
                **deepcopy(row),
                "expected_score": exp_val,
                "expected_normalized_reward": norm_val,
                "score_value": score_value,
                "normalized_reward": active_norm,
                "score_source": source,
                "protocol_version": protocol_version,
                "gate_records": gate_records,
            })

        compiled_candidates.append({
            **deepcopy(cand),
            "overall_expected_score": overall_exp,
            "overall_normalized_reward": overall_norm,
            "overall_score_value": overall_score_value,
            "overall_score_source": overall_source,
            "regions": compiled_regions,
        })

    return {
        "schema": "group_expected_scores_v1",
        "protocol_version": protocol_version,
        "group_id": validated_response["group_id"],
        "score_mode": score_mode,
        "score_source": SOURCE_SELF_REPORTED if use_expected else SOURCE_DISCRETE,
        "strict_anatomy_gate": strict_anatomy_gate,
        "candidates": compiled_candidates,
    }
