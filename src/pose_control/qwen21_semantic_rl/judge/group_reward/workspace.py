"""Isolated blind Group Workspace construction, freezing, and integrity verification."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import stat
from typing import Any, Mapping, Sequence

from ...config import assert_no_secrets, sha256_bytes, sha256_json
from ..auth import ImageAsset, prepare_images
from ..schema import RegionSpec
from .group_schema import build_group_schema
from .manifest import FACE_HAND_PROTOCOL, GROUP_PROTOCOL_VERSION, GROUP_SCHEMA_VERSION, build_manifest, verify_manifest
from .panels import build_detail_panel, extract_candidate_rois, verify_roi_pixel_match
from .prompts import GROUP_PROMPT_VERSION, build_judge_prompt_md, build_rubric_md, build_task_md
from .roi_boards import build_roi_boards


@dataclass(frozen=True)
class GroupWorkspace:
    group_dir: Path
    judge_workspace: Path
    judge_results: Path
    private_dir: Path
    group_id: str
    policy_version: str
    manifest: dict[str, Any]
    schema: dict[str, Any]
    candidate_mapping: dict[str, dict[str, Any]]
    policy_binding: dict[str, Any]
    file_digests: dict[str, str]
    rubric_sha256: str
    schema_sha256: str


def _write_text_strict(path: Path, text: str) -> str:
    assert_no_secrets(text, context=path.name)
    data = text.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)
    return sha256_bytes(data)


def _write_bytes_strict(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)
    return sha256_bytes(data)


def _write_json_strict(path: Path, payload: Any) -> str:
    assert_no_secrets(payload, context=path.name)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    return _write_text_strict(path, text)


def _anonymous_order(
    count: int,
    *,
    randomize: bool,
    order_mode: str,
    order_seed: int | str | None,
) -> list[int]:
    """Return a permutation `perm` where anonymous slot `C{slot+1:02d}` holds true candidate `perm[slot]`."""
    indices = list(range(count))
    if order_mode == "original" or not randomize:
        return indices
    if order_mode == "reversed":
        return list(reversed(indices))
    if order_mode == "random":
        rng = random.Random(order_seed)
        rng.shuffle(indices)
        return indices
    raise ValueError(f"Unsupported candidate order_mode: {order_mode!r}")


def _set_readonly_tree(root: Path) -> None:
    """Freeze workspace files to read-only (best effort on Windows, strict on POSIX)."""
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            p = Path(dirpath) / name
            try:
                mode = p.stat().st_mode
                os.chmod(p, mode & ~stat.S_IWUSR & ~stat.S_IWGRP & ~stat.S_IWOTH)
            except OSError:
                pass


def build_group_workspace(
    group_dir: str | Path,
    *,
    group_id: str,
    original_prompt: str,
    source: ImageAsset,
    pose: ImageAsset,
    candidate_assets: Sequence[ImageAsset],
    anchors: Sequence[RegionSpec],
    matched_references: Sequence[Mapping[str, Mapping]],
    hw: tuple[int, int],
    policy_version: str,
    person_count: int,
    person_mapping: Sequence[Sequence[str]] = (),
    rubric_criteria: Mapping[str, str] | None = None,
    preserve_constraints: Sequence[str] | None = None,
    rubric_version: str = GROUP_PROTOCOL_VERSION,
    allowed_upload_classes: Sequence[str] | None = None,
    external: bool = True,
    randomize_candidate_ids: bool = True,
    order_mode: str = "random",
    order_seed: int | str | None = None,
    candidate_metadata: Sequence[Mapping[str, Any]] | None = None,
    freeze_files: bool = True,
    allow_roi_recheck: bool = False,
    max_roi_reads: int | None = None,
    face_hand: bool = False,
    source_face_boxes: Mapping[str, Sequence[int] | None] | None = None,
) -> GroupWorkspace:
    """Construct an isolated, blind Group Workspace + private reverse-mapping directory.

    Strict blind-evaluation guarantees:
    - Target GT real images are NEVER accepted or placed in judge_workspace.
    - Seeds, true candidate indices, prompt bank variants, policy version, historical
      scores/ranks, advantages, and SDE trajectories are stored ONLY in `private/`.
    - Only `original_prompt` (not per-candidate rewritten prompts) enters `task.md`.
    - All full images and ROIs preserve exact native pixels (lossless, verified).
    """
    if len(candidate_assets) != len(matched_references):
        raise ValueError("candidate_assets and matched_references must have equal length")
    if not candidate_assets:
        raise ValueError("Group workspace requires at least one candidate")
    if candidate_metadata is not None and len(candidate_metadata) != len(candidate_assets):
        raise ValueError("candidate_metadata length must match candidate_assets")
    protocol = FACE_HAND_PROTOCOL if face_hand else GROUP_PROTOCOL_VERSION
    schema_version = FACE_HAND_PROTOCOL if face_hand else GROUP_SCHEMA_VERSION
    scoring_anchors = anchors
    if face_hand:
        if len(candidate_assets) != 8:
            raise ValueError("Face-hand evaluation requires 8 candidates")
        scoring_anchors = tuple(a for a in anchors if a.expected_visible and a.bbox is not None and
                                (a.body_part in ("face", "left_hand", "right_hand") or
                                 (person_count == 2 and a.body_part == "interaction")))
        if not scoring_anchors:
            raise ValueError("No eligible face-hand regions")
        if rubric_version == GROUP_PROTOCOL_VERSION:
            rubric_version = FACE_HAND_PROTOCOL

    group_dir = Path(group_dir).resolve()
    judge_workspace = group_dir / "judge_workspace"
    judge_results = group_dir / "judge_results"
    private_dir = group_dir / "private"
    for sub in (judge_workspace, judge_results, private_dir):
        if sub.exists() and any(sub.iterdir()):
            raise FileExistsError(f"Refusing to overwrite non-empty workspace directory: {sub}")
        sub.mkdir(parents=True, exist_ok=True)

    # Validate & verify reference images (strips embedded metadata, checks SHA256 & upload allowlist).
    prepared_refs = prepare_images(
        [source, pose],
        allowed_classes=allowed_upload_classes,
        external=external,
    )
    file_digests: dict[str, str] = {}
    src_rel = "references/source.png"
    pose_rel = "references/target_pose.png"
    file_digests[src_rel] = _write_bytes_strict(judge_workspace / src_rel, prepared_refs[0].png)
    file_digests[pose_rel] = _write_bytes_strict(judge_workspace / pose_rel, prepared_refs[1].png)

    # Determine anonymous C01..C0N permutation.
    seed_key = order_seed if order_seed is not None else sha256_json([group_id, policy_version, [a.sha256 for a in candidate_assets]])
    perm = _anonymous_order(
        len(candidate_assets),
        randomize=randomize_candidate_ids,
        order_mode=order_mode,
        order_seed=seed_key,
    )

    manifest_candidates: list[dict[str, Any]] = []
    candidate_mapping: dict[str, dict[str, Any]] = {}
    board_inputs = {}

    for slot, true_idx in enumerate(perm):
        cid = f"C{slot + 1:02d}"
        asset = candidate_assets[true_idx]
        ref_map = matched_references[true_idx]

        # Prepare full candidate image cleanly (verifies asset SHA256 + upload class + lossless RGB PNG).
        prepared_full = prepare_images([asset], allowed_classes=allowed_upload_classes, external=external)[0]
        full_rel = f"candidates/{cid}/full.png"
        full_sha = _write_bytes_strict(judge_workspace / full_rel, prepared_full.png)
        file_digests[full_rel] = full_sha
        if face_hand:
            board_inputs[cid] = (prepared_full.png, ref_map)

        # Extract native-pixel ROIs and verify pixel-exact correspondence to full image.
        rois = extract_candidate_rois(
            asset,
            anchors,
            ref_map,
            hw,
            allowed_classes=allowed_upload_classes,
            external=external,
        )
        for roi in rois:
            if not verify_roi_pixel_match(prepared_full.png, roi):
                raise ValueError(f"ROI pixel integrity verification failed for {cid}/{roi.name}")

        # Build lossless detail panel (verifies byte-exact tiles and zero overlap).
        panel = build_detail_panel(rois)
        detail_rel = f"candidates/{cid}/detail.png"
        detail_sha = _write_bytes_strict(judge_workspace / detail_rel, panel.panel_png)
        file_digests[detail_rel] = detail_sha

        roi_rel_map: dict[str, str | None] = {}
        roi_boxes: dict[str, list[int] | None] = {}
        roi_avail: dict[str, dict[str, Any]] = {}
        for roi in rois:
            roi_boxes[roi.name] = list(roi.box_1000) if roi.box_1000 is not None else None
            roi_avail[roi.name] = {"available": roi.available, "reason": roi.reason}
            if allow_roi_recheck and roi.available and roi.png_bytes is not None:
                roi_rel = f"candidates/{cid}/roi/{roi.name}.png"
                roi_sha = _write_bytes_strict(judge_workspace / roi_rel, roi.png_bytes)
                file_digests[roi_rel] = roi_sha
                roi_rel_map[roi.name] = roi_rel
            else:
                roi_rel_map[roi.name] = None

        manifest_candidates.append({
            "candidate_id": cid,
            "full": full_rel,
            "detail": detail_rel,
            "roi": roi_rel_map,
            "roi_boxes_1000": roi_boxes,
            "roi_availability": roi_avail,
        })
        meta_row = dict(candidate_metadata[true_idx]) if candidate_metadata is not None else {}
        if face_hand and meta_row.keys() & {"candidate_id", "true_index", "candidate_dir", "asset_sha256",
                                          "workspace_full_sha256", "workspace_detail_sha256"}:
            raise ValueError("Candidate metadata cannot override the anonymous mapping")
        candidate_mapping[cid] = {
            "candidate_id": cid,
            "true_index": true_idx,
            "candidate_dir": f"{true_idx:04d}",
            "asset_sha256": asset.sha256,
            "workspace_full_sha256": full_sha,
            "workspace_detail_sha256": detail_sha,
            **meta_row,
        }

    roi_boards = None
    if face_hand:
        roi_boards = {}
        for name, (png, cells) in build_roi_boards(
            source_png=prepared_refs[0].png, source_face_boxes=source_face_boxes or {},
            person_count=person_count, person_mapping=person_mapping, anchors=scoring_anchors,
            candidates=board_inputs, hw=hw,
        ).items():
            file_digests[name] = _write_bytes_strict(judge_workspace / name, png)
            roi_boards[name] = cells

    # Both manifests share the same blind inputs. The second includes the completed metadata digests.
    manifest_args = dict(
        group_id=group_id,
        original_prompt=original_prompt,
        person_count=person_count,
        person_mapping=person_mapping,
        anchors=scoring_anchors,
        references={"source": src_rel, "target_pose": pose_rel},
        candidates=manifest_candidates,
        rubric_version=rubric_version,
        prompt_version=FACE_HAND_PROTOCOL if face_hand else GROUP_PROMPT_VERSION,
        schema_version=schema_version,
        protocol_version=protocol,
        roi_boards=roi_boards,
    )
    prelim_manifest = build_manifest(**manifest_args, file_sha256=file_digests)

    task_md = build_task_md(
        group_id=group_id,
        original_prompt=original_prompt,
        person_count=person_count,
        person_mapping=person_mapping,
        applicable_regions=prelim_manifest["applicable_regions"],
    )
    rubric_md = build_rubric_md(
        rubric_version=rubric_version,
        criteria=rubric_criteria,
        preserve_constraints=preserve_constraints,
        applicable_regions=prelim_manifest["applicable_regions"],
        face_hand=face_hand,
    )
    schema = build_group_schema(
        group_id=group_id,
        candidate_ids=[c["candidate_id"] for c in prelim_manifest["candidates"]],
        applicable_regions=prelim_manifest["applicable_regions"],
        ranking_dimensions=prelim_manifest["ranking_dimensions"],
        schema_version=schema_version,
    )
    judge_prompt_md = build_judge_prompt_md(
        prelim_manifest,
        task_md=task_md,
        rubric_md=rubric_md,
        allow_roi_recheck=allow_roi_recheck, max_roi_reads=max_roi_reads,
    )

    file_digests["task.md"] = _write_text_strict(judge_workspace / "task.md", task_md)
    file_digests["rubric.md"] = _write_text_strict(judge_workspace / "rubric.md", rubric_md)
    file_digests["schema.json"] = _write_json_strict(judge_workspace / "schema.json", schema)
    file_digests["judge_prompt.md"] = _write_text_strict(judge_workspace / "judge_prompt.md", judge_prompt_md)

    final_manifest = build_manifest(**manifest_args, file_sha256=file_digests)
    file_digests["manifest.json"] = _write_json_strict(judge_workspace / "manifest.json", final_manifest)

    rubric_sha256 = file_digests["rubric.md"]
    schema_sha256 = sha256_json(schema)

    policy_binding = {
        "schema": "group_policy_binding_v1",
        "group_id": group_id,
        "policy_version": policy_version,
        "protocol_version": protocol,
        "schema_version": schema_version,
        "source_asset_sha256": source.sha256,
        "pose_asset_sha256": pose.sha256,
        "manifest_sha256": file_digests["manifest.json"],
        "schema_sha256": schema_sha256,
        "rubric_sha256": rubric_sha256,
        "order_mode": order_mode,
        "randomize_candidate_ids": randomize_candidate_ids,
        "read_order": final_manifest["read_order"],
        "file_digests": dict(file_digests),
    }
    _write_json_strict(private_dir / "candidate_mapping.json", {
        "schema": "group_candidate_mapping_v1",
        "group_id": group_id,
        "policy_version": policy_version,
        "mapping": candidate_mapping,
    })
    _write_json_strict(private_dir / "policy_binding.json", policy_binding)

    if freeze_files:
        _set_readonly_tree(judge_workspace)

    ws = GroupWorkspace(
        group_dir=group_dir,
        judge_workspace=judge_workspace,
        judge_results=judge_results,
        private_dir=private_dir,
        group_id=group_id,
        policy_version=policy_version,
        manifest=final_manifest,
        schema=schema,
        candidate_mapping=candidate_mapping,
        policy_binding=policy_binding,
        file_digests=dict(file_digests),
        rubric_sha256=rubric_sha256,
        schema_sha256=schema_sha256,
    )
    verify_workspace_integrity(ws)
    return ws


def verify_workspace_integrity(workspace: GroupWorkspace, *, root_override: Path | None = None) -> None:
    """Verify every frozen file in judge_workspace matches its recorded SHA256 digest."""
    root = (root_override or workspace.judge_workspace).resolve()
    verify_manifest(workspace.manifest)
    if workspace.policy_binding["protocol_version"] == FACE_HAND_PROTOCOL:
        if (json.loads((root / "manifest.json").read_bytes()) != workspace.manifest
                or workspace.file_digests != workspace.policy_binding["file_digests"]
                or sha256_json(workspace.schema) != workspace.schema_sha256):
            raise ValueError("Frozen face-hand manifest, digests or schema changed")
        binding = json.loads((workspace.private_dir / "candidate_mapping.json").read_bytes())
        if binding["mapping"] != workspace.candidate_mapping:
            raise ValueError("Frozen anonymous candidate mapping changed")
    actual_files: set[str] = set()
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            p = Path(dirpath) / name
            rel = p.relative_to(root).as_posix()
            actual_files.add(rel)
            if rel not in workspace.file_digests:
                raise ValueError(f"Unexpected file created inside judge_workspace: {rel}")
            if sha256_bytes(p.read_bytes()) != workspace.file_digests[rel]:
                raise ValueError(f"Frozen judge_workspace file was modified: {rel}")
    missing = set(workspace.file_digests.keys()) - actual_files
    if missing:
        raise ValueError(f"Frozen judge_workspace files missing: {sorted(missing)}")
