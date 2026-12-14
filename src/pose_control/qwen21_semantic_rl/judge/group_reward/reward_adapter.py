"""Reward Adapter: de-anonymize group evaluation results into existing candidate Critique contracts."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..client import JudgeResult
from ..schema import RegionSpec, validate_critique
from .manifest import GROUP_PROTOCOL_VERSION


_VISIBILITY_TO_LEGACY = {
    "visible": "visible",
    "partially_visible": "partial",
    "occluded_normal": "occluded_normal",
    "missing_abnormal": "missing_abnormal",
    "insufficient_evidence": "low_resolution",
}


def resolve_candidate_mapping(
    candidate_mapping: Mapping[str, Mapping[str, Any]],
    *,
    expected_count: int,
    expected_asset_shas: Sequence[str] | None = None,
) -> list[str]:
    """Return ordered list `true_index -> anonymous_cid` after verifying bijection and asset SHA binding."""
    if len(candidate_mapping) != expected_count:
        raise ValueError(f"Expected {expected_count} mapped candidates, got {len(candidate_mapping)}")
    ordered: list[str | None] = [None] * expected_count
    seen_true: set[int] = set()
    for cid, entry in candidate_mapping.items():
        if entry.get("candidate_id") != cid:
            raise ValueError(f"Mismatched candidate_id inside mapping for {cid}")
        idx = entry.get("true_index")
        if type(idx) is not int or not 0 <= idx < expected_count or idx in seen_true:
            raise ValueError(f"Invalid or duplicate true_index {idx!r} for {cid}")
        seen_true.add(idx)
        if expected_asset_shas is not None and entry.get("asset_sha256") != expected_asset_shas[idx]:
            raise ValueError(f"Asset SHA256 mismatch when de-anonymizing {cid} -> index {idx}")
        ordered[idx] = cid
    assert all(c is not None for c in ordered)
    return [c for c in ordered if c is not None]


def _adapt_region_row(
    row: Mapping[str, Any],
    spec: RegionSpec,
    *,
    preserve_constraints: Sequence[str],
) -> dict[str, Any]:
    vis_group = row["visibility"]
    evaluable = bool(row["evaluable"])
    legacy_vis = _VISIBILITY_TO_LEGACY[vis_group]
    raw_error_type = row["error_type"]
    error_type = raw_error_type

    # Align visibility + error_type + bbox cleanly with existing `validate_critique` and `regions.py` contracts.
    if legacy_vis == "occluded_normal":
        error_type = "normal_occlusion"
        evaluable = False
    elif legacy_vis == "low_resolution" or (legacy_vis == "partial" and not evaluable):
        legacy_vis = "low_resolution"
        error_type = "unassessable"
        evaluable = False
    elif legacy_vis == "missing_abnormal":
        error_type = "missing_abnormal"
        evaluable = True
    else:
        # Map cross-region hand/interaction error aliases onto legacy schema.py part constraints
        # without losing original group_error_type or severe-defect semantics.
        if error_type == "normal_occlusion":
            error_type = "none"
        elif row["body_part"] in ("left_hand", "right_hand") and error_type == "merged_hands":
            error_type = "fused_fingers"
        elif row["body_part"] in ("left_hand", "right_hand") and error_type == "lost_contact":
            error_type = "contact"
        elif row["body_part"] == "interaction" and error_type == "hand_blob":
            error_type = "merged_hands"

    bbox = row["bbox"]
    if evaluable and legacy_vis != "missing_abnormal" and bbox is None and spec.bbox is None:
        legacy_vis, error_type, evaluable = "low_resolution", "unassessable", False
    if evaluable and legacy_vis != "missing_abnormal" and bbox is None and spec.bbox is not None:
        # Preserve null bbox provenance without breaking legacy validate_critique; regions.py still intersects with candidate prior.
        legacy_bbox = list(spec.bbox)
        bbox_imputed_from_anchor = True
    else:
        legacy_bbox = list(bbox) if bbox is not None else None
        bbox_imputed_from_anchor = False

    score = row["score"] if evaluable else None
    score_value = row["score_value"] if evaluable else None

    return {
        "region_id": row["region_id"],
        "person_id": row["person_id"],
        "body_part": row["body_part"],
        "score": score,
        "visibility": legacy_vis,
        "evaluable": evaluable,
        "confidence": float(row["confidence"]),
        "bbox": legacy_bbox,
        "error_type": error_type,
        "visual_evidence": row["evidence"],
        "diagnosis": f"[{row['severity']}] {row['evidence']}"[:1500],
        "correction_prompt": row.get("correction_hint", "")[:1500],
        "preserve_constraints": list(preserve_constraints)[:12],
        # Extended continuous expected-reward & group provenance fields (never clobbered by logprob_score.py).
        "score_value": score_value,
        "score_source": row["score_source"],
        "expected_score": row["expected_score"],
        "expected_normalized_reward": row["expected_normalized_reward"],
        "normalized_reward": row["normalized_reward"],
        "score_distribution": dict(row["score_distribution"]) if row["score_distribution"] is not None else None,
        "group_visibility": vis_group,
        "group_error_type": raw_error_type,
        "group_severity": row["severity"],
        "group_raw_bbox": list(bbox) if bbox is not None else None,
        "bbox_imputed_from_anchor": bbox_imputed_from_anchor,
        "protocol_version": row.get("protocol_version", GROUP_PROTOCOL_VERSION),
        "gate_records": dict(row.get("gate_records") or {}),
    }


def _background_placeholder_row(
    spec: RegionSpec,
    preservation: Mapping[str, Any],
    *,
    preserve_constraints: Sequence[str],
) -> dict[str, Any]:
    bg_score = preservation.get("background")
    evaluable = bg_score is not None
    return {
        "region_id": spec.region_id,
        "person_id": spec.person_id,
        "body_part": spec.body_part,
        "score": bg_score if evaluable else None,
        "visibility": "visible" if evaluable else "not_visible",
        "evaluable": evaluable,
        "confidence": 0.9 if evaluable else 0.0,
        "bbox": [0, 0, 1000, 1000] if evaluable else None,
        "error_type": "none" if evaluable else "unassessable",
        "visual_evidence": "Background evaluated via global Source A reward and group preservation score.",
        "diagnosis": "Global preservation background score.",
        "correction_prompt": "",
        "preserve_constraints": list(preserve_constraints)[:12],
        "score_value": float(bg_score) if evaluable else None,
        "score_source": "group_preservation_diagnostic",
        "expected_score": float(bg_score) if evaluable else None,
        "score_distribution": None,
        "protocol_version": GROUP_PROTOCOL_VERSION,
    }


def adapt_group_to_critiques(
    compiled_scores: Mapping[str, Any],
    compiled_rankings: Mapping[str, Any],
    *,
    candidate_mapping: Mapping[str, Mapping[str, Any]],
    anchors: Sequence[RegionSpec],
    rubric_sha256: str,
    cache_key: str,
    cache_hit: bool,
    latency_s: float,
    attempts: int,
    usage: Mapping[str, Any] | None,
    expected_asset_shas: Sequence[str] | None = None,
    preserve_constraints: Sequence[str] = (),
) -> tuple[list[JudgeResult], list[str]]:
    """De-anonymize compiled group scores into candidate-ordered `JudgeResult` objects.

    Returns `(critiques_by_true_index, ordered_anonymous_cids)`.
    """
    ordered_cids = resolve_candidate_mapping(
        candidate_mapping,
        expected_count=len(compiled_scores["candidates"]),
        expected_asset_shas=expected_asset_shas,
    )
    by_cid = {c["candidate_id"]: c for c in compiled_scores["candidates"]}
    overall_rank_dim = compiled_rankings["dimensions"].get("overall")

    results: list[JudgeResult] = []
    for true_idx, cid in enumerate(ordered_cids):
        cand = by_cid[cid]
        region_by_id = {r["region_id"]: r for r in cand["regions"]}
        adapted_regions: list[dict[str, Any]] = []
        for spec in anchors:
            if spec.body_part == "background":
                adapted_regions.append(
                    _background_placeholder_row(spec, cand["preservation"], preserve_constraints=preserve_constraints)
                )
            else:
                if spec.region_id not in region_by_id:
                    raise ValueError(f"Compiled group candidate {cid} missing required region {spec.region_id}")
                adapted_regions.append(
                    _adapt_region_row(region_by_id[spec.region_id], spec, preserve_constraints=preserve_constraints)
                )

        pres = cand["preservation"]
        critique_payload: dict[str, Any] = {
            "regions": adapted_regions,
            "overall": int(cand["overall_score"]),
            "overall_score_value": cand["overall_score_value"],
            "overall_expected_score": cand["overall_expected_score"],
            "overall_distribution": dict(cand["overall_distribution"]),
            "overall_score_source": cand["overall_score_source"],
            "overall_rank": (
                overall_rank_dim["average_ranks"].get(cid) if overall_rank_dim is not None else None
            ),
            "overall_rank_reward": (
                overall_rank_dim["rank_rewards"].get(cid) if overall_rank_dim is not None else None
            ),
            "preservation": {
                key: pres.get(key) for key in ("pose", "identity", "clothing", "background")
            },
            "person_count_correct": bool(pres.get("person_count_correct", True)),
            "anatomy_diagnosis": dict(cand["anatomy_diagnosis"]),
            "correction_suggestions": list(cand["correction_suggestions"]),
            "summary": cand["overall_evidence"],
            "group_candidate_id": cid,
            "group_id": compiled_scores["group_id"],
            "protocol_version": compiled_scores["protocol_version"],
            "score_mode": compiled_scores["score_mode"],
        }

        # Verify structural compatibility with legacy `validate_critique` on core fields.
        core_check = {
            "regions": [
                {k: r[k] for k in (
                    "region_id", "person_id", "body_part", "score", "visibility", "evaluable",
                    "confidence", "bbox", "error_type", "visual_evidence", "diagnosis",
                    "correction_prompt", "preserve_constraints",
                )}
                for r in adapted_regions
            ],
            "overall": critique_payload["overall"],
            "preservation": critique_payload["preservation"],
            "summary": critique_payload["summary"],
        }
        validate_critique(core_check, tuple(anchors), hand_attributes=False)

        results.append(JudgeResult(
            status="ok",
            data=critique_payload,
            error=None,
            rubric_sha=rubric_sha256,
            cache_key=cache_key,
            cache_hit=cache_hit,
            latency_s=latency_s,
            attempts=attempts,
            usage=dict(usage) if (usage and true_idx == 0) else None,
            cost_cny_upper_bound=None,
        ))
    return results, ordered_cids
