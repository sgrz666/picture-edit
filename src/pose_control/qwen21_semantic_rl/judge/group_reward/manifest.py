"""Group workspace manifest construction, verification, and isolated cache keys."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from ...config import assert_no_secrets, sha256_json
from ...correspondence import mapping_pairs
from ..schema import RegionSpec
from .roi_boards import BOARD_FILES


GROUP_PROTOCOL_VERSION = "group-semantic-reward-v1"
GROUP_SCHEMA_VERSION = "group-semantic-reward-v1"
GROUP_CACHE_NAMESPACE = "group_semantic_reward_v1"
FACE_HAND_PROTOCOL = "group-face-hand-v1"

_ALLOWED_RANKING_PARTS = ("left_hand", "right_hand", "face", "interaction", "body")


def _safe_relpath(rel: str) -> str:
    if not isinstance(rel, str) or not rel.strip() or "\\" in rel or rel.startswith("/"):
        raise ValueError(f"Unsafe relative path in group manifest: {rel!r}")
    parts = Path(rel).parts
    if any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"Path traversal is forbidden in group manifest: {rel!r}")
    return "/".join(parts)


def ranking_dimensions_for_anchors(anchors: Sequence[RegionSpec]) -> tuple[str, ...]:
    """Derive deterministic ranking dimensions dynamically from applicable anchors."""
    dims = ["overall"]
    has_body = False
    for spec in anchors:
        if spec.body_part in ("left_hand", "right_hand", "face"):
            dims.append(spec.region_id)
        elif spec.body_part == "interaction":
            dims.append("interaction")
        elif spec.body_part == "body":
            has_body = True
    if has_body:
        dims.append("anatomy")
    # Preserve order while deduplicating.
    seen: set[str] = set()
    ordered = []
    for d in dims:
        if d not in seen:
            seen.add(d)
            ordered.append(d)
    return tuple(ordered)


def applicable_region_entries(anchors: Sequence[RegionSpec]) -> list[dict[str, Any]]:
    entries = []
    for spec in anchors:
        if spec.body_part == "background":
            continue
        entries.append({
            "region_id": spec.region_id,
            "person_id": spec.person_id,
            "body_part": spec.body_part,
            "expected_visible": spec.expected_visible,
            "target_bbox_1000": list(spec.bbox) if spec.bbox is not None else None,
        })
    return entries


def build_manifest(
    *,
    group_id: str,
    original_prompt: str,
    person_count: int,
    person_mapping: Sequence[Sequence[str]],
    anchors: Sequence[RegionSpec],
    references: Mapping[str, str],
    candidates: Sequence[Mapping[str, Any]],
    file_sha256: Mapping[str, str],
    rubric_version: str,
    prompt_version: str = GROUP_PROTOCOL_VERSION,
    schema_version: str = GROUP_SCHEMA_VERSION,
    protocol_version: str = GROUP_PROTOCOL_VERSION,
    roi_boards: Mapping[str, list[dict]] | None = None,
    metadata_files: Sequence[str] = ("task.md", "rubric.md", "judge_prompt.md", "manifest.json", "schema.json"),
) -> dict[str, Any]:
    """Build a blind, secret-free group workspace manifest."""
    if not isinstance(group_id, str) or not group_id.strip():
        raise ValueError("group_id must be a non-empty string")
    if person_count not in (1, 2):
        raise ValueError(f"Group workspace supports 1 or 2 people, got {person_count}")
    if not candidates:
        raise ValueError("Group manifest requires at least one candidate")

    ref_clean = {k: _safe_relpath(v) for k, v in references.items()}
    if set(ref_clean.keys()) != {"source", "target_pose"}:
        raise ValueError("References must contain exactly 'source' and 'target_pose'")

    required_images: list[str] = [ref_clean["source"], ref_clean["target_pose"]]
    optional_images: list[str] = []
    cand_entries: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    read_order: list[str] = []

    for cand in candidates:
        cid = str(cand["candidate_id"])
        if cid in seen_ids:
            raise ValueError(f"Duplicate anonymous candidate_id: {cid}")
        seen_ids.add(cid)
        read_order.append(cid)
        full_rel = _safe_relpath(cand["full"])
        detail_rel = _safe_relpath(cand["detail"])
        required_images.extend((full_rel, detail_rel))
        roi_map: dict[str, str | None] = {}
        for roi_name, roi_rel in sorted((cand.get("roi") or {}).items()):
            if roi_rel is None:
                roi_map[roi_name] = None
            else:
                clean = _safe_relpath(roi_rel)
                roi_map[roi_name] = clean
                optional_images.append(clean)
        cand_entries.append({
            "candidate_id": cid,
            "full": full_rel,
            "detail": detail_rel,
            "roi": roi_map,
            "roi_boxes_1000": dict(cand.get("roi_boxes_1000") or {}),
            "roi_availability": dict(cand.get("roi_availability") or {}),
        })

    if roi_boards is not None:
        required_images.extend(BOARD_FILES)
    meta_clean = [_safe_relpath(m) for m in metadata_files]
    sha_clean = {_safe_relpath(k): str(v) for k, v in file_sha256.items()}
    allowed_files = sorted(set(required_images) | set(optional_images) | set(meta_clean))
    task_digest = sha256_json({
        "original_prompt": original_prompt,
        "person_count": person_count,
        "person_mapping": [list(p) for p in person_mapping],
    })

    manifest = {
        "protocol_version": protocol_version,
        "schema_version": schema_version,
        "rubric_version": rubric_version,
        "prompt_version": prompt_version,
        "group_id": group_id,
        "task_digest": task_digest,
        "person_count": person_count,
        "person_mapping": [list(p) for p in person_mapping],
        "applicable_regions": applicable_region_entries(anchors),
        "ranking_dimensions": list(ranking_dimensions_for_anchors(anchors)),
        "references": ref_clean,
        "candidates": cand_entries,
        "read_order": read_order,
        "required_files": required_images,
        "optional_files": optional_images,
        "metadata_files": meta_clean,
        "allowed_files": allowed_files,
        "file_sha256": sha_clean,
    }
    if roi_boards is not None:
        manifest["roi_boards"] = dict(roi_boards)
    verify_manifest(manifest)
    return manifest


def verify_manifest(manifest: Mapping[str, Any]) -> None:
    """Validate structural integrity, path hygiene, and blind-evaluation invariants."""
    assert_no_secrets(manifest, context="group_manifest")
    required_keys = {
        "protocol_version", "schema_version", "rubric_version", "prompt_version",
        "group_id", "task_digest", "person_count", "person_mapping",
        "applicable_regions", "ranking_dimensions", "references", "candidates",
        "read_order", "required_files", "optional_files", "metadata_files",
        "allowed_files", "file_sha256",
    }
    missing = required_keys - set(manifest.keys())
    if missing:
        raise ValueError(f"Group manifest missing keys: {sorted(missing)}")

    # Ensure no private/training metadata leaked into manifest.
    forbidden = {"seed", "seeds", "candidate_mapping", "policy_version", "advantage", "prompt_bank", "target_gt"}
    leaked = forbidden & set(manifest.keys())
    if leaked:
        raise ValueError(f"Forbidden private fields in judge manifest: {sorted(leaked)}")

    req_files = [_safe_relpath(f) for f in manifest["required_files"]]
    opt_files = [_safe_relpath(f) for f in manifest["optional_files"]]
    meta_files = [_safe_relpath(f) for f in manifest["metadata_files"]]
    allowed = {_safe_relpath(f) for f in manifest["allowed_files"]}
    file_shas = manifest["file_sha256"]

    if allowed != (set(req_files) | set(opt_files) | set(meta_files)):
        raise ValueError("allowed_files must equal union of required, optional, and metadata files")
    for rel in (*req_files, *opt_files):
        if rel not in file_shas or not isinstance(file_shas[rel], str) or len(file_shas[rel]) != 64:
            raise ValueError(f"Missing or invalid SHA256 digest for image file: {rel}")

    candidates = manifest["candidates"]
    expected_req_count = 2 + 2 * len(candidates)
    if manifest["protocol_version"] == FACE_HAND_PROTOCOL:
        expected_req_count += 2
        ids = [f"C{i:02d}" for i in range(1, 9)]
        expected = ["references/source.png", "references/target_pose.png"]
        expected.extend(f"candidates/{cid}/{kind}.png" for cid in ids for kind in ("full", "detail"))
        if (manifest["schema_version"] != FACE_HAND_PROTOCOL or manifest["read_order"] != ids
                or [c["candidate_id"] for c in candidates] != ids or req_files != [*expected, *BOARD_FILES]
                or set(manifest.get("roi_boards", {})) != set(BOARD_FILES)):
            raise ValueError("Face-hand manifest requires all 8 candidates and both ROI boards")
        mapping = mapping_pairs(manifest["person_mapping"], manifest["person_count"])
        source_for = {dst: src for src, dst in mapping}
        regions = {(r["person_id"], r["body_part"]): r["region_id"] for r in manifest["applicable_regions"]}
        for name, rows in manifest["roi_boards"].items():
            face = name == BOARD_FILES[0]
            columns = ["SRC", *ids] if face else ids
            parts = ("face",) if face else ("left_hand", "right_hand")
            layout = [(f"p{i+1}", part, cid) for i in range(manifest["person_count"])
                      for part in parts for cid in columns]
            if len(rows) != len(layout):
                raise ValueError(f"Incorrect ROI board columns in manifest for {name}")
            for row, (pid, part, cid) in zip(rows, layout, strict=True):
                path = "references/source.png" if cid == "SRC" else f"candidates/{cid}/full.png"
                source_id = source_for.get(pid, pid) if cid == "SRC" else None
                digest = row["crop_sha256"]
                if (row["image_sha256"] != file_shas[path] or row["column"] != cid
                        or row["region_id"] != regions.get((pid, part), f"{pid}:{part}")
                        or row["source_person_id"] != source_id
                        or (digest is None) != (row["bbox_1000"] is None)
                        or (digest is None) != (row["crop_xyxy"] is None)
                        or digest is not None and (not isinstance(digest, str) or len(digest) != 64)):
                    raise ValueError(f"ROI board manifest does not match {path} for {pid}:{part}")
    elif "roi_boards" in manifest or manifest["schema_version"] == FACE_HAND_PROTOCOL:
        raise ValueError("ROI board manifest requires the face-hand protocol")
    if len(req_files) != expected_req_count:
        raise ValueError(f"Expected {expected_req_count} required image files, got {len(req_files)}")


def group_cache_key(
    *,
    model: str,
    reasoning_effort: str,
    cli_version: str,
    cli_sha256: str,
    manifest: Mapping[str, Any],
    policy_version: str,
    schema_sha256: str,
    rubric_sha256: str,
) -> str:
    """Compute an isolated content-addressed cache key for group workspace evaluation.

    Includes model, CLI version/digest, original task digest, rubric/prompt/schema versions,
    group image digests, anonymous IDs & read order, and policy version.
    Never shares keys with legacy per-candidate caches.
    """
    image_digests = {
        rel: manifest["file_sha256"][rel]
        for rel in sorted(set(manifest["required_files"]) | set(manifest["optional_files"]))
    }
    payload = {
        "namespace": GROUP_CACHE_NAMESPACE,
        "protocol_version": manifest["protocol_version"],
        "schema_version": manifest["schema_version"],
        "prompt_version": manifest["prompt_version"],
        "prompt_sha256": manifest["file_sha256"].get("judge_prompt.md"),
        "group_id": manifest["group_id"],
        "rubric_version": manifest["rubric_version"],
        "rubric_sha256": rubric_sha256,
        "schema_sha256": schema_sha256,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "cli_version": cli_version,
        "cli_sha256": cli_sha256,
        "task_digest": manifest["task_digest"],
        "person_count": manifest["person_count"],
        "person_mapping": manifest["person_mapping"],
        "applicable_regions": manifest["applicable_regions"],
        "ranking_dimensions": manifest["ranking_dimensions"],
        "read_order": manifest["read_order"],
        "image_digests": image_digests,
        "policy_version": policy_version,
    }
    if manifest["protocol_version"] == FACE_HAND_PROTOCOL:
        payload["roi_boards"] = manifest["roi_boards"]
    return sha256_json(payload)
