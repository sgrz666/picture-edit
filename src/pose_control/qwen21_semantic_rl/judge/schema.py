"""Wire JSON Schema and local validation of semantic scoring conventions."""
from __future__ import annotations

from dataclasses import dataclass
import math


PARTS = ("left_hand", "right_hand", "face", "interaction", "body", "background")
DIMENSIONS = ("hand_anatomy", "hand_interaction", "face_quality", "spatial_relation",
              "pose_alignment", "identity_preservation", "background_preservation")
PRESERVATION = ("pose", "identity", "clothing", "background")
VISIBILITY = ("visible", "partial", "occluded_normal", "missing_abnormal", "not_visible", "low_resolution")
ERRORS = ("none", "unassessable", "normal_occlusion", "missing_abnormal", "extra_finger", "missing_finger",
          "fused_fingers", "joint_deformation", "wrist_disconnect", "contact", "penetration",
          "spatial_occlusion", "face_structure", "face_texture", "pose", "identity", "clothing",
          "background", "other")


ANATOMY_ERRORS = frozenset((
    "extra_leg", "extra_arm", "missing_leg", "missing_arm", "detached_limb", "duplicated_limb",
    "residual_limb", "fused_limbs", "detached_foot", "extra_foot", "torso_deformation", "duplicated_person",
))
LEGACY_ERRORS = ERRORS
ERRORS = (*LEGACY_ERRORS, *sorted(ANATOMY_ERRORS), "merged_hands", "hand_blob", "missing_hand", "extra_hand",
          "eye_deformation", "mouth_teeth", "double_features", "face_blur", "hand_blur", "lost_contact")


def _object(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


_TEXT = {"type": "string"}
_TEXT_LIST = {"type": "array", "items": _TEXT}
_SCORE = {"type": "integer", "minimum": 0, "maximum": 4}
_OPTIONAL_SCORE = {"anyOf": [_SCORE, {"type": "null"}]}
_BOX = {"type": "array", "minItems": 4, "maxItems": 4,
        "items": {"type": "integer", "minimum": 0, "maximum": 1000}}
RUBRIC_SCHEMA = _object({"criteria": _object({key: _TEXT for key in DIMENSIONS}),
                         "preserve_constraints": _TEXT_LIST})
_REGION_SCHEMA = _object({
    "region_id": _TEXT,
    "person_id": _TEXT,
    "body_part": {"enum": list(PARTS), "type": "string"},
    "score": _OPTIONAL_SCORE,
    "visibility": {"enum": list(VISIBILITY), "type": "string"},
    "evaluable": {"type": "boolean"},
    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    "bbox": {"anyOf": [_BOX, {"type": "null"}]},
    "error_type": {"enum": list(LEGACY_ERRORS), "type": "string"},
    "visual_evidence": _TEXT,
    "diagnosis": _TEXT,
    "correction_prompt": _TEXT,
    "preserve_constraints": _TEXT_LIST,
})
CRITIQUE_SCHEMA = _object({
    "regions": {"type": "array", "items": _REGION_SCHEMA, "minItems": 1, "maxItems": 16},
    "overall": _SCORE,
    "preservation": _object({key: _OPTIONAL_SCORE for key in PRESERVATION}),
    "summary": _TEXT,
})


HAND_WEIGHTS = {"topology": .30, "wrist": .25, "shape": .25, "pose_contact": .15, "texture": .05}
_ATTRIBUTE = _object({"score": _SCORE, "evidence": _TEXT})
_HAND_SCHEMA = _object({k: {"anyOf": [_ATTRIBUTE, {"type":"null"}]} for k in HAND_WEIGHTS})


def critique_schema(anatomy: bool, hand_attributes=False):
    if not anatomy:
        return CRITIQUE_SCHEMA
    from copy import deepcopy

    schema = deepcopy(CRITIQUE_SCHEMA)
    schema["properties"]["regions"]["items"]["properties"]["error_type"]["enum"] = list(ERRORS)
    if hand_attributes:
        region = schema["properties"]["regions"]["items"]
        region["properties"]["hand_attributes"] = {"anyOf": [_HAND_SCHEMA, {"type":"null"}]}
        region["required"].append("hand_attributes")
    return schema


@dataclass(frozen=True)
class RegionSpec:
    region_id: str
    person_id: str
    body_part: str
    expected_visible: bool
    bbox: tuple[int, int, int, int] | None = None

    def __post_init__(self):
        if not all(type(s) is str and s.strip() for s in (self.region_id, self.person_id)):
            raise ValueError("Region identifiers are required")
        if self.body_part not in PARTS or type(self.expected_visible) is not bool:
            raise ValueError("Invalid region part or expected visibility")
        if self.bbox is not None:
            validate_box(self.bbox)


def validate_box(value) -> None:
    if not isinstance(value, (list, tuple)) or len(value) != 4 or not all(
        type(c) is int and 0 <= c <= 1000 for c in value
    ):
        raise ValueError("BBox requires four integer full-canvas coordinates in [0,1000]")
    x1, y1, x2, y2 = value
    if x1 >= x2 or y1 >= y2:
        raise ValueError("BBox edges are out of order")


def _fields(data, schema):
    if not isinstance(data, dict) or data.keys() != schema["properties"].keys():
        raise ValueError("Missing or extra JSON object fields")


def _text(value, *, required=False, limit=1500):
    if not isinstance(value, str) or len(value) > limit or (required and not value.strip()):
        raise ValueError("Invalid text field")


def _text_list(value):
    if not isinstance(value, list) or len(value) > 12:
        raise ValueError("Invalid preserve_constraints")
    for item in value:
        _text(item, required=True)


def _score(value, *, nullable=False):
    if value is None and nullable:
        return
    if type(value) is not int or not 0 <= value <= 4:
        raise ValueError("Scores must be integers from 0 through 4")


def validate_rubric(data: dict) -> None:
    _fields(data, RUBRIC_SCHEMA)
    _fields(data["criteria"], RUBRIC_SCHEMA["properties"]["criteria"])
    for criterion in data["criteria"].values():
        _text(criterion, required=True)
    _text_list(data["preserve_constraints"])


def validate_attributes(row):
    attrs = row["hand_attributes"]
    if (row["body_part"] not in ("left_hand", "right_hand") or not row["evaluable"]
            or row["visibility"] not in ("visible", "partial") or row["error_type"] == "missing_hand"):
        if attrs is not None:
            raise ValueError("Attributes require a visible hand")
        return
    _fields(attrs, _HAND_SCHEMA)
    for item in attrs.values():
        if item is not None:
            _fields(item, _ATTRIBUTE)
            _score(item["score"])
            _text(item["evidence"], required=True, limit=300)


def hand_value(row):
    """Unknown attributes retain the integer assessment, without redistributing their weight."""
    from .strict import SEVERE
    base, attrs = row["score"], row["hand_attributes"]
    score = math.fsum(w * (attrs[k]["score"] if attrs[k] is not None else base)
                      for k, w in HAND_WEIGHTS.items())
    if base <= 1 or row["error_type"] in SEVERE:
        return min(score, float(base), 1.)
    return score


def validate_critique(data: dict, expected: tuple[RegionSpec, ...] = (), *, hand_attributes=False) -> None:
    _fields(data, CRITIQUE_SCHEMA)
    _score(data["overall"])
    _fields(data["preservation"], CRITIQUE_SCHEMA["properties"]["preservation"])
    for value in data["preservation"].values():
        _score(value, nullable=True)
    _text(data["summary"])
    seen = set()
    by_id = {spec.region_id: spec for spec in expected}
    if len(by_id) != len(expected):
        raise ValueError("Duplicate condition region IDs")
    if not isinstance(data["regions"], list) or not 1 <= len(data["regions"]) <= 16:
        raise ValueError("Expected a list of scored regions")
    for row in data["regions"]:
        if hand_attributes:
            if not isinstance(row, dict) or "hand_attributes" not in row:
                raise ValueError("Missing hand attributes")
            _fields({k:v for k,v in row.items() if k != "hand_attributes"}, _REGION_SCHEMA)
            validate_attributes(row)
        else:
            _fields(row, _REGION_SCHEMA)
        region_id, person_id = row["region_id"], row["person_id"]
        for value in (region_id, person_id):
            _text(value, required=True, limit=80)
        if region_id in seen or (by_id and region_id not in by_id):
            raise ValueError("Duplicate or unexpected scored region")
        seen.add(region_id)
        visibility, error, evaluable = row["visibility"], row["error_type"], row["evaluable"]
        if row["body_part"] not in PARTS or visibility not in VISIBILITY or error not in ERRORS:
            raise ValueError("Unrecognized region part, visibility or error")
        if error in ANATOMY_ERRORS and row["body_part"] != "body":
            raise ValueError("Anatomy errors require a body region")
        if (error in ("merged_hands", "lost_contact") and row["body_part"] != "interaction"
                or error in ("hand_blob", "missing_hand", "extra_hand", "hand_blur")
                and row["body_part"] not in ("left_hand", "right_hand")
                or error in ("eye_deformation", "mouth_teeth", "double_features", "face_blur")
                and row["body_part"] != "face"):
            raise ValueError("Defect class does not match the region")
        if spec := by_id.get(region_id):
            if (row["body_part"], person_id) != (spec.body_part, spec.person_id):
                raise ValueError("Region person and part must match the locked rubric")
            if visibility == "missing_abnormal" and not spec.expected_visible:
                raise ValueError("Missing_abnormal requires a target-side visible region")
        conf = row["confidence"]
        if type(conf) not in (int, float) or not 0 <= conf <= 1 or not math.isfinite(conf):
            raise ValueError("Invalid confidence")
        if type(evaluable) is not bool or evaluable != (visibility in ("visible", "partial", "missing_abnormal")):
            raise ValueError("Visibility does not match scoring eligibility")
        _score(row["score"], nullable=not evaluable)
        if not evaluable and row["score"] is not None:
            raise ValueError("Ineligible regions require a null score")
        if row["bbox"] is not None:
            validate_box(row["bbox"])
        if evaluable and visibility != "missing_abnormal" and row["bbox"] is None:
            raise ValueError("A visible scored region requires an approximate bbox")
        if (visibility == "missing_abnormal") != (error == "missing_abnormal"):
            raise ValueError("Missing_abnormal visibility and error must agree")
        if visibility == "missing_abnormal" and row["score"] not in (0, 1):
            raise ValueError("An abnormally missing region is a severe error")
        if (visibility == "occluded_normal") != (error == "normal_occlusion"):
            raise ValueError("Normal occlusion visibility and error must agree")
        if visibility in ("not_visible", "low_resolution") and error != "unassessable":
            raise ValueError("Unavailable regions must be marked unassessable")
        for key in ("visual_evidence", "diagnosis", "correction_prompt"):
            _text(row[key])
        _text_list(row["preserve_constraints"])
    if by_id and seen != by_id.keys():
        raise ValueError("Critique omitted a locked rubric region")
