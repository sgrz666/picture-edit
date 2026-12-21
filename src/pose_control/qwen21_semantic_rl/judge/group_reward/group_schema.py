"""Dynamic JSON Schema for workspace-based group semantic reward evaluation."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..schema import ANATOMY_ERRORS, ERRORS, PARTS, _BOX, _OPTIONAL_SCORE, _SCORE, _TEXT, _TEXT_LIST, _object
from .manifest import FACE_HAND_PROTOCOL, GROUP_SCHEMA_VERSION


GROUP_VISIBILITY = (
    "visible",
    "partially_visible",
    "occluded_normal",
    "missing_abnormal",
    "insufficient_evidence",
)
GROUP_SEVERITY = ("none", "minor", "obvious", "severe", "critical")
GROUP_PRESERVATION = ("pose", "identity", "clothing", "background")
_HAND_ATTRIBUTES = ("topology", "wrist", "shape", "texture")
LOCAL_ATTRIBUTES = {
    "face": ("identity", "structure", "detail"),
    "left_hand": _HAND_ATTRIBUTES,
    "right_hand": _HAND_ATTRIBUTES,
    "interaction": ("contact",),
}

_PERCENT = {"type": "integer", "minimum": 0, "maximum": 100}
_DISTRIBUTION = _object({str(k): _PERCENT for k in range(5)})
_OPTIONAL_DISTRIBUTION = {"anyOf": [_DISTRIBUTION, {"type": "null"}]}


def build_group_schema(
    *,
    group_id: str,
    candidate_ids: Sequence[str],
    applicable_regions: Sequence[Mapping[str, Any]],
    ranking_dimensions: Sequence[str],
    schema_version: str = GROUP_SCHEMA_VERSION,
) -> dict[str, Any]:
    """Construct a strict JSON Schema dynamically tailored to the group's regions and candidates.

    Supports both single-person and dual-person tasks without hardcoding region counts.
    Gemini never emits `score_value`; expected scores are compiled locally.
    """
    cand_list = list(candidate_ids)
    if not cand_list or len(set(cand_list)) != len(cand_list):
        raise ValueError("candidate_ids must be non-empty and unique")
    region_ids = [str(r["region_id"]) for r in applicable_regions]
    person_ids = sorted({str(r["person_id"]) for r in applicable_regions})
    body_parts = sorted({str(r["body_part"]) for r in applicable_regions if r["body_part"] in PARTS})
    if not region_ids:
        raise ValueError("Group schema requires at least one applicable region")
    dims = list(ranking_dimensions)
    if not dims or len(set(dims)) != len(dims):
        raise ValueError("ranking_dimensions must be non-empty and unique")

    cid_schema = {"type": "string", "enum": cand_list}
    region_properties = {
        "region_id": {"type": "string", "enum": region_ids},
        "person_id": {"type": "string", "enum": person_ids},
        "body_part": {"type": "string", "enum": body_parts},
        "score": _OPTIONAL_SCORE,
        "score_distribution": _OPTIONAL_DISTRIBUTION,
        "evaluable": {"type": "boolean"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "visibility": {"type": "string", "enum": list(GROUP_VISIBILITY)},
        "error_type": {"type": "string", "enum": list(ERRORS)},
        "severity": {"type": "string", "enum": list(GROUP_SEVERITY)},
        "bbox": {"anyOf": [_BOX, {"type": "null"}]},
        "evidence": _TEXT,
        "correction_hint": _TEXT,
    }
    if schema_version == FACE_HAND_PROTOCOL:
        fh_errors = [e for e in ERRORS if e not in ANATOMY_ERRORS and e not in ("pose", "clothing", "background")]
        region_properties["error_type"] = {"type": "string", "enum": fh_errors}
        attribute = _object({"score": _SCORE, "confidence": region_properties["confidence"], "evidence": _TEXT})
        attribute_sets = dict.fromkeys(LOCAL_ATTRIBUTES[part] for part in body_parts)
        region_properties["attributes"] = {"anyOf": [
            _object({key: {"anyOf": [attribute, {"type": "null"}]} for key in keys})
            for keys in attribute_sets
        ]}
        region_properties["gesture_mismatch"] = {"anyOf": [{"type": "boolean"}, {"type": "null"}]}
    region_schema = _object(region_properties)

    anatomy_schema = _object({
        "severe_anatomy_defect": {"type": "boolean"},
        "defect_regions": {"type": "array", "items": {"type": "string", "enum": region_ids}},
        "summary": _TEXT,
    })

    preservation_props = {key: _OPTIONAL_SCORE for key in GROUP_PRESERVATION}
    preservation_props["person_count_correct"] = {"type": "boolean"}
    preservation_schema = _object(preservation_props)

    candidate_schema = _object({
        "candidate_id": cid_schema,
        "overall_score": _SCORE,
        "overall_distribution": _DISTRIBUTION,
        "overall_evidence": _TEXT,
        "regions": {
            "type": "array",
            "minItems": len(region_ids),
            "maxItems": len(region_ids),
            "items": region_schema,
        },
        "anatomy_diagnosis": anatomy_schema,
        "preservation": preservation_schema,
        "correction_suggestions": _TEXT_LIST,
    })

    ranking_schema = _object({
        "dimension": {"type": "string", "enum": dims},
        "rank_groups": {
            "type": "array",
            "items": {
                "type": "array",
                "minItems": 1,
                "items": cid_schema,
            },
        },
        "excluded": {
            "type": "array",
            "items": cid_schema,
        },
        "evidence": _TEXT,
    })

    summary_schema = _object({
        "common_defects": _TEXT_LIST,
        "quality_observations": _TEXT_LIST,
    })

    return _object({
        "schema_version": {"type": "string", "enum": [schema_version]},
        "group_id": {"type": "string", "enum": [group_id]},
        "candidates": {
            "type": "array",
            "minItems": len(cand_list),
            "maxItems": len(cand_list),
            "items": candidate_schema,
        },
        "rankings": {
            "type": "array",
            "minItems": len(dims),
            "maxItems": len(dims),
            "items": ranking_schema,
        },
        "group_summary": summary_schema,
    })
