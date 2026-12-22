"""Strict semantic, probability-distribution, severe-defect, and ranking validator for group responses."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

from ...config import assert_no_secrets
from ..schema import ANATOMY_ERRORS, ERRORS, PARTS, validate_box
from ..strict import SEVERE
from .group_schema import GROUP_PRESERVATION, GROUP_SEVERITY, GROUP_VISIBILITY, LOCAL_ATTRIBUTES
from .manifest import FACE_HAND_PROTOCOL, GROUP_SCHEMA_VERSION
from .roi_boards import BOARD_FILES


_DIST_KEYS = frozenset(("0", "1", "2", "3", "4"))
_VAGUE_EVIDENCE = frozenset((
    "效果不好", "效果不好。", "看起来比较奇怪", "看起来比较奇怪。",
    "一般", "不好", "很差", "bad", "good", "ok", "okay", "weird",
))


@dataclass(frozen=True)
class GroupValidationReport:
    valid: bool
    warnings: tuple[str, ...]
    ranking_conflicts: tuple[dict[str, Any], ...]


_UNCONDITIONAL_SEVERE = frozenset((
    *ANATOMY_ERRORS,
    "extra_finger", "missing_finger", "fused_fingers", "wrist_disconnect",
    "hand_blob", "missing_hand", "extra_hand", "double_features", "merged_hands",
))


def is_severe_region_row(row: Mapping[str, Any]) -> bool:
    """Return True if the region records a confirmed severe anatomical/hand/face/interaction defect."""
    err = row.get("error_type")
    vis = row.get("visibility")
    sev = row.get("severity")
    return bool(
        err in _UNCONDITIONAL_SEVERE
        or vis == "missing_abnormal"
        or sev in ("severe", "critical")
        or (err in SEVERE and sev not in ("none", "minor"))
    )


def validate_score_distribution(
    dist: Any,
    score: Any,
    *,
    evaluable: bool,
    severe_cap: int | None = None,
    context: str = "score_distribution",
) -> None:
    """Validate discrete score and 5-bin integer percentage distribution (sum == 100, no auto-norm)."""
    if not evaluable:
        if score is not None or dist is not None:
            raise ValueError(f"{context}: unevaluable entry must have score=null and score_distribution=null")
        return

    if type(score) is not int or not 0 <= score <= 4:
        raise ValueError(f"{context}: score must be an integer in 0..4, got {score!r}")
    if not isinstance(dist, Mapping) or set(dist.keys()) != _DIST_KEYS:
        raise ValueError(f"{context}: distribution must have exact keys '0'..'4'")

    total = 0
    vals: dict[int, int] = {}
    for k in range(5):
        raw = dist[str(k)]
        if type(raw) is not int or not 0 <= raw <= 100:
            raise ValueError(f"{context}: bin '{k}' must be an integer in 0..100, got {raw!r}")
        vals[k] = raw
        total += raw
    if total != 100:
        raise ValueError(f"{context}: distribution must sum to 100 (no silent normalization), got {total}")

    max_prob = max(vals.values())
    argmax_bins = {k for k, v in vals.items() if v == max_prob}
    if score not in argmax_bins:
        raise ValueError(f"{context}: discrete score {score} must be one of the argmax bins {sorted(argmax_bins)}")

    if severe_cap is not None:
        if score > severe_cap:
            raise ValueError(f"{context}: confirmed severe defect cannot exceed score {severe_cap}, got {score}")
        for k in range(severe_cap + 1, 5):
            if vals[k] != 0:
                raise ValueError(
                    f"{context}: confirmed severe defect must have 0 probability mass on score {k}, got {vals[k]}"
                )


def _validate_evidence_text(value: Any, *, required: bool, context: str, max_len: int = 1500) -> None:
    if not isinstance(value, str) or len(value) > max_len:
        raise ValueError(f"{context}: must be a string <= {max_len} chars")
    stripped = value.strip()
    if required and not stripped:
        raise ValueError(f"{context}: required concrete evidence is empty")
    if required and stripped.lower() in _VAGUE_EVIDENCE:
        raise ValueError(f"{context}: vague placeholder evidence is rejected: {stripped!r}")


def _validate_optional_score(val: Any, context: str) -> None:
    if val is None:
        return
    if type(val) is not int or not 0 <= val <= 4:
        raise ValueError(f"{context}: must be integer 0..4 or null, got {val!r}")


def _validate_local_attributes(row, *, source_faces, context):
    part, attrs, gesture = row["body_part"], row["attributes"], row["gesture_mismatch"]
    if not isinstance(attrs, Mapping) or attrs.keys() != set(LOCAL_ATTRIBUTES[part]):
        raise ValueError(f"{context}: wrong attributes for {part}")
    visible = row["evaluable"] and row["visibility"] in ("visible", "partially_visible")
    if gesture is not None and (type(gesture) is not bool or not visible or not part.endswith("_hand")):
        raise ValueError(f"{context}: gesture_mismatch requires a visible hand and a boolean")
    err = row["error_type"]
    if (err in ("pose", "clothing", "background")
            or err in ("contact", "penetration") and part == "face"
            or err in ("identity", "face_structure", "face_texture") and part != "face"
            or err in ("extra_finger", "missing_finger", "fused_fingers", "wrist_disconnect",
                       "joint_deformation") and not part.endswith("_hand")):
        raise ValueError(f"{context}: error_type does not describe a local defect of {part}")
    if not row["evaluable"] and (row["severity"] != "none" or err not in ("normal_occlusion", "unassessable")):
        raise ValueError(f"{context}: occlusion or insufficient evidence cannot establish a defect")
    if (row["visibility"] == "occluded_normal") != (err == "normal_occlusion"):
        raise ValueError(f"{context}: normal occlusion and visibility must agree")
    is_missing_err = err == "missing_abnormal" or (part.endswith("_hand") and err == "missing_hand")
    if (row["visibility"] == "missing_abnormal") != is_missing_err:
        raise ValueError(f"{context}: abnormal absence and visibility must agree")
    if visible and (err == "unassessable" or err == "none" and is_severe_region_row(row)):
        raise ValueError(f"{context}: inconsistent assessment of visible defect")
    if part == "interaction" and row["evaluable"] and attrs["contact"] is None:
        raise ValueError(f"{context}: an interaction score requires contact evidence")
    if part == "face" and row["region_id"] not in source_faces and attrs["identity"] is not None:
        raise ValueError(f"{context}: identity requires the matched source crop")
    if visible != any(item is not None for item in attrs.values()):
        raise ValueError(f"{context}: only visible, evaluable regions require scored attributes")
    for key, item in attrs.items():
        if item is None:
            continue
        label = f"{context}.attributes.{key}"
        if not isinstance(item, Mapping) or item.keys() != {"score", "evidence", "confidence"}:
            raise ValueError(f"{label}: incomplete attribute")
        if type(item["score"]) is not int or not 0 <= item["score"] <= 4:
            raise ValueError(f"{label}: expected an integer score in 0..4")
        conf = item["confidence"]
        if type(conf) not in (int, float) or not 0 <= conf <= 1:
            raise ValueError(f"{label}: expected finite confidence in [0,1]")
        _validate_evidence_text(item["evidence"], required=True, context=label)


def validate_group_response(
    data: Mapping[str, Any],
    manifest: Mapping[str, Any],
    *,
    require_evidence: bool = True,
    require_bbox: bool = True,
    allow_null_bbox: bool = True,
    require_score_distribution: bool = True,
    require_overall_ranking: bool = True,
    require_regional_rankings: bool = True,
    allow_ties: bool = True,
    strict_anatomy_gate: bool = True,
    reject_severe_ranking_inversion: bool = False,
) -> GroupValidationReport:
    """Validate complete group evaluation JSON against manifest, distributions, severe caps, and rankings."""
    assert_no_secrets(data, context="group_judge_response")
    if not isinstance(data, Mapping):
        raise ValueError("Group judge response must be a JSON object")
    expected_top = {"schema_version", "group_id", "candidates", "rankings", "group_summary"}
    if set(data.keys()) != expected_top:
        raise ValueError(f"Unexpected top-level keys: {sorted(data.keys())}")
    if data["schema_version"] != manifest.get("schema_version", GROUP_SCHEMA_VERSION):
        raise ValueError(f"Schema version mismatch: {data['schema_version']!r}")
    if data["group_id"] != manifest["group_id"]:
        raise ValueError(f"Group ID mismatch: expected {manifest['group_id']!r}, got {data['group_id']!r}")

    expected_cids = [c["candidate_id"] for c in manifest["candidates"]]
    expected_cid_set = set(expected_cids)
    expected_regions = {r["region_id"]: r for r in manifest["applicable_regions"]}
    expected_dims = list(manifest["ranking_dimensions"])
    face_hand = manifest.get("protocol_version") == FACE_HAND_PROTOCOL
    if face_hand:
        require_evidence = require_score_distribution = strict_anatomy_gate = True
        source_faces = {cell["region_id"] for cell in manifest["roi_boards"][BOARD_FILES[0]]
                        if cell["column"] == "SRC" and cell["crop_sha256"] is not None}

    summary = data["group_summary"]
    if not isinstance(summary, Mapping) or set(summary.keys()) != {"common_defects", "quality_observations"}:
        raise ValueError("Invalid group_summary object")
    for k in ("common_defects", "quality_observations"):
        vals = summary[k]
        if not isinstance(vals, list) or any(not isinstance(s, str) or not s.strip() for s in vals):
            raise ValueError(f"group_summary.{k} must be a list of non-empty strings")

    candidates = data["candidates"]
    if not isinstance(candidates, list) or len(candidates) != len(expected_cids):
        raise ValueError(f"Expected {len(expected_cids)} candidates, got {len(candidates) if isinstance(candidates, list) else type(candidates)}")

    warnings: list[str] = []
    seen_cids: set[str] = set()
    # Track per-dimension evaluability & scores for ranking consistency checks.
    cand_overall_score: dict[str, int] = {}
    cand_severe_anatomy: dict[str, bool] = {}
    cand_region_map: dict[str, dict[str, Mapping[str, Any]]] = {}

    for cand in candidates:
        if not isinstance(cand, Mapping):
            raise ValueError("Candidate entry must be an object")
        req_cand_keys = {
            "candidate_id", "overall_score", "overall_distribution", "overall_evidence",
            "regions", "anatomy_diagnosis", "preservation", "correction_suggestions",
        }
        if set(cand.keys()) != req_cand_keys:
            raise ValueError(f"Unexpected candidate keys: {sorted(cand.keys())}")
        cid = cand["candidate_id"]
        if cid not in expected_cid_set or cid in seen_cids:
            raise ValueError(f"Unknown or duplicate candidate_id: {cid!r}")
        seen_cids.add(cid)

        _validate_evidence_text(cand["overall_evidence"], required=require_evidence, context=f"{cid}.overall_evidence")
        if not isinstance(cand["correction_suggestions"], list) or any(
            not isinstance(s, str) or not s.strip() for s in cand["correction_suggestions"]
        ):
            raise ValueError(f"{cid}.correction_suggestions must be a list of non-empty strings")

        anat = cand["anatomy_diagnosis"]
        if not isinstance(anat, Mapping) or set(anat.keys()) != {"severe_anatomy_defect", "defect_regions", "summary"}:
            raise ValueError(f"{cid}.anatomy_diagnosis invalid")
        if type(anat["severe_anatomy_defect"]) is not bool:
            raise ValueError(f"{cid}.anatomy_diagnosis.severe_anatomy_defect must be boolean")
        if not isinstance(anat["defect_regions"], list) or any(r not in expected_regions for r in anat["defect_regions"]):
            raise ValueError(f"{cid}.anatomy_diagnosis.defect_regions contains unknown region")
        _validate_evidence_text(anat["summary"], required=require_evidence, context=f"{cid}.anatomy_diagnosis.summary")

        pres = cand["preservation"]
        if not isinstance(pres, Mapping) or set(pres.keys()) != set(GROUP_PRESERVATION) | {"person_count_correct"}:
            raise ValueError(f"{cid}.preservation keys invalid")
        if type(pres["person_count_correct"]) is not bool:
            raise ValueError(f"{cid}.preservation.person_count_correct must be boolean")
        for key in GROUP_PRESERVATION:
            _validate_optional_score(pres[key], f"{cid}.preservation.{key}")

        regions = cand["regions"]
        if not isinstance(regions, list) or len(regions) != len(expected_regions):
            raise ValueError(f"{cid}: expected {len(expected_regions)} regions, got {len(regions) if isinstance(regions, list) else type(regions)}")

        seen_rids: set[str] = set()
        cand_region_map[cid] = {}
        any_severe_region = False
        any_severe_body = False

        for row in regions:
            if not isinstance(row, Mapping):
                raise ValueError(f"{cid}: region entry must be object")
            req_reg_keys = {
                "region_id", "person_id", "body_part", "score", "score_distribution",
                "evaluable", "confidence", "visibility", "error_type", "severity",
                "bbox", "evidence", "correction_hint",
            }
            if face_hand:
                req_reg_keys.update(("attributes", "gesture_mismatch"))
            if set(row.keys()) != req_reg_keys:
                raise ValueError(f"{cid}: unexpected region keys: {sorted(row.keys())}")
            rid = row["region_id"]
            if rid not in expected_regions or rid in seen_rids:
                raise ValueError(f"{cid}: unknown or duplicate region_id {rid!r}")
            seen_rids.add(rid)
            spec = expected_regions[rid]
            if row["person_id"] != spec["person_id"] or row["body_part"] != spec["body_part"]:
                raise ValueError(f"{cid}.{rid}: person_id/body_part mismatch against manifest")
            if row["body_part"] not in PARTS:
                raise ValueError(f"{cid}.{rid}: unknown body_part {row['body_part']!r}")

            vis = row["visibility"]
            err = row["error_type"]
            sev = row["severity"]
            ev = row["evaluable"]
            conf = row["confidence"]
            if vis not in GROUP_VISIBILITY:
                raise ValueError(f"{cid}.{rid}: invalid visibility {vis!r}")
            if err not in ERRORS:
                raise ValueError(f"{cid}.{rid}: invalid error_type {err!r}")
            if sev not in GROUP_SEVERITY:
                raise ValueError(f"{cid}.{rid}: invalid severity {sev!r}")
            if type(ev) is not bool:
                raise ValueError(f"{cid}.{rid}: evaluable must be boolean")
            if type(conf) not in (int, float) or not math.isfinite(conf) or not 0.0 <= float(conf) <= 1.0:
                raise ValueError(f"{cid}.{rid}: confidence must be finite in [0, 1]")

            # Error-class vs body_part alignment (preserving dual-person hand/interaction overlap semantics).
            if err in ANATOMY_ERRORS and row["body_part"] != "body":
                raise ValueError(f"{cid}.{rid}: anatomy error {err!r} requires body region")
            if err in ("merged_hands", "lost_contact") and row["body_part"] not in ("interaction", "left_hand", "right_hand"):
                raise ValueError(f"{cid}.{rid}: {err!r} requires interaction or hand region")
            if err in ("missing_hand", "extra_hand", "hand_blur") and row["body_part"] not in ("left_hand", "right_hand"):
                raise ValueError(f"{cid}.{rid}: {err!r} requires hand region")
            if err == "hand_blob" and row["body_part"] not in ("left_hand", "right_hand", "interaction"):
                raise ValueError(f"{cid}.{rid}: {err!r} requires hand or interaction region")
            if err in ("eye_deformation", "mouth_teeth", "double_features", "face_blur") and row["body_part"] != "face":
                raise ValueError(f"{cid}.{rid}: {err!r} requires face region")

            # Visibility vs evaluability consistency.
            if vis == "occluded_normal":
                if ev:
                    raise ValueError(f"{cid}.{rid}: occluded_normal must have evaluable=false")
                if err not in ("normal_occlusion", "none", "unassessable"):
                    raise ValueError(f"{cid}.{rid}: occluded_normal cannot carry defect error_type {err!r}")
            elif vis == "insufficient_evidence":
                if ev:
                    raise ValueError(f"{cid}.{rid}: insufficient_evidence must have evaluable=false")
            elif vis == "missing_abnormal":
                if not ev:
                    raise ValueError(f"{cid}.{rid}: missing_abnormal must have evaluable=true")
                if not spec["expected_visible"]:
                    raise ValueError(f"{cid}.{rid}: missing_abnormal requires target-side expected_visible=true")
            elif vis == "visible":
                if not ev:
                    raise ValueError(f"{cid}.{rid}: visible region must have evaluable=true")
            # partially_visible may be evaluable=True or evaluable=False depending on evidence.
            if face_hand:
                _validate_local_attributes(row, source_faces=source_faces, context=f"{cid}.{rid}")

            severe = is_severe_region_row(row) if ev else False
            if severe:
                any_severe_region = True
                if row["body_part"] == "body":
                    any_severe_body = True

            if require_score_distribution:
                validate_score_distribution(
                    row["score_distribution"],
                    row["score"],
                    evaluable=ev,
                    severe_cap=(1 if (strict_anatomy_gate and severe) else None),
                    context=f"{cid}.{rid}",
                )
            else:
                if not ev and row["score"] is not None:
                    raise ValueError(f"{cid}.{rid}: unevaluable region must have score=null")
                if ev:
                    _validate_optional_score(row["score"], f"{cid}.{rid}.score")
                    if row["score"] is None:
                        raise ValueError(f"{cid}.{rid}: evaluable region requires integer score")
                    if strict_anatomy_gate and severe and row["score"] > 1:
                        raise ValueError(f"{cid}.{rid}: severe defect exceeds score 1")

            box = row["bbox"]
            if box is not None:
                validate_box(box)
            elif require_bbox and not allow_null_bbox and ev and vis != "missing_abnormal":
                raise ValueError(f"{cid}.{rid}: bbox cannot be null when allow_null_bbox=false")

            _validate_evidence_text(row["evidence"], required=require_evidence, context=f"{cid}.{rid}.evidence")
            _validate_evidence_text(row["correction_hint"], required=False, context=f"{cid}.{rid}.correction_hint")
            cand_region_map[cid][rid] = row

        # Overall score & distribution validation (strict severe cap if severe anatomy defect confirmed).
        severe_overall_cap = 1 if (strict_anatomy_gate and (anat["severe_anatomy_defect"] or any_severe_body)) else None
        validate_score_distribution(
            cand["overall_distribution"],
            cand["overall_score"],
            evaluable=True,
            severe_cap=severe_overall_cap,
            context=f"{cid}.overall",
        )
        cand_overall_score[cid] = cand["overall_score"]
        cand_severe_anatomy[cid] = bool(anat["severe_anatomy_defect"] or any_severe_body or any_severe_region)

    # Rankings validation.
    rankings = data["rankings"]
    if not isinstance(rankings, list):
        raise ValueError("rankings must be a list")
    seen_dims: set[str] = set()
    ranking_conflicts: list[dict[str, Any]] = []

    for r_entry in rankings:
        if not isinstance(r_entry, Mapping) or set(r_entry.keys()) != {"dimension", "rank_groups", "excluded", "evidence"}:
            raise ValueError("Invalid ranking entry structure")
        dim = r_entry["dimension"]
        if dim not in expected_dims or dim in seen_dims:
            raise ValueError(f"Unknown or duplicate ranking dimension: {dim!r}")
        seen_dims.add(dim)
        _validate_evidence_text(r_entry["evidence"], required=require_evidence, context=f"ranking.{dim}.evidence")

        rank_groups = r_entry["rank_groups"]
        excluded = r_entry["excluded"]
        if not isinstance(rank_groups, list) or not isinstance(excluded, list):
            raise ValueError(f"ranking.{dim}: rank_groups and excluded must be lists")

        ranked_flat: list[str] = []
        for grp in rank_groups:
            if not isinstance(grp, list) or not grp:
                raise ValueError(f"ranking.{dim}: each tie group must be a non-empty list")
            if not allow_ties and len(grp) > 1:
                raise ValueError(f"ranking.{dim}: ties are disallowed by configuration")
            ranked_flat.extend(grp)

        combined = ranked_flat + list(excluded)
        if len(combined) != len(expected_cids) or set(combined) != expected_cid_set:
            raise ValueError(f"ranking.{dim}: must partition all candidates exactly once")

        # Cross-check severe vs clean inversions (detect conflicts between ranking and absolute severity).
        if dim == "overall":
            if excluded:
                raise ValueError("ranking.overall cannot exclude candidates")
            _check_rank_conflicts(
                dim,
                rank_groups,
                scores={cid: cand_overall_score[cid] for cid in expected_cids},
                severe={cid: cand_severe_anatomy[cid] for cid in expected_cids},
                conflicts=ranking_conflicts,
            )
        elif dim in expected_regions or dim=="interaction":
            rid = next((key for key, spec in expected_regions.items() if spec["body_part"]=="interaction"),dim) if dim=="interaction" else dim
            dim_scores: dict[str, int] = {}
            dim_severe: dict[str, bool] = {}
            unevaluable_cids: set[str] = set()
            for cid in expected_cids:
                row = cand_region_map[cid][rid]
                if not row["evaluable"]:
                    unevaluable_cids.add(cid)
                else:
                    dim_scores[cid] = row["score"]
                    dim_severe[cid] = is_severe_region_row(row)
            if set(excluded) != unevaluable_cids:
                warnings.append(
                    f"ranking.{dim}: excluded={sorted(excluded)} differs from unevaluable={sorted(unevaluable_cids)}"
                )
                # Strict check: an unevaluable candidate MUST NOT appear inside rank_groups.
                leaked_uneval = set(ranked_flat) & unevaluable_cids
                if leaked_uneval:
                    raise ValueError(f"ranking.{dim}: unevaluable candidates cannot be ranked: {sorted(leaked_uneval)}")
            _check_rank_conflicts(
                dim,
                rank_groups,
                scores=dim_scores,
                severe=dim_severe,
                conflicts=ranking_conflicts,
            )

    if require_overall_ranking and "overall" not in seen_dims:
        raise ValueError("Missing required overall ranking")
    if require_regional_rankings and seen_dims != set(expected_dims):
        raise ValueError(f"Missing required ranking dimensions: {sorted(set(expected_dims) - seen_dims)}")

    if reject_severe_ranking_inversion and ranking_conflicts:
        raise ValueError(f"Ranking conflicts with absolute severe scores: {ranking_conflicts[0]}")

    return GroupValidationReport(
        valid=True,
        warnings=tuple(warnings),
        ranking_conflicts=tuple(ranking_conflicts),
    )


def _check_rank_conflicts(
    dim: str,
    rank_groups: list[list[str]],
    *,
    scores: Mapping[str, int],
    severe: Mapping[str, bool],
    conflicts: list[dict[str, Any]],
) -> None:
    """Detect major contradictions where a severe defect (<=1) is ranked strictly above a clean (>=3) candidate."""
    for idx_hi, grp_hi in enumerate(rank_groups):
        for grp_lo in rank_groups[idx_hi + 1:]:
            for hi in grp_hi:
                for lo in grp_lo:
                    s_hi = scores.get(hi)
                    s_lo = scores.get(lo)
                    if s_hi is None or s_lo is None:
                        continue
                    if (severe.get(hi) and not severe.get(lo) and s_hi <= 1 and s_lo >= 3) or (s_lo - s_hi >= 2):
                        conflicts.append({
                            "dimension": dim,
                            "higher_ranked": hi,
                            "higher_score": s_hi,
                            "higher_severe": bool(severe.get(hi)),
                            "lower_ranked": lo,
                            "lower_score": s_lo,
                            "lower_severe": bool(severe.get(lo)),
                        })
