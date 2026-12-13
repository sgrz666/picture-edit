"""Immutable, SHA-verified examples accepted by the semantic correction gate."""
from __future__ import annotations

from io import BytesIO
import json
import os
from pathlib import Path
from pickle import UnpicklingError
import re

from PIL import Image
import torch

from src.pose_control.qwen21_full.native_v5.training.io import sync_directory, write_json

from .config import assert_no_secrets, sha256_bytes, sha256_json


SCHEMA = "semantic_correction_v1"
COMMIT_SCHEMA = "semantic_correction_data_commit_v1"
ARMS = frozenset(f"A{i}" for i in range(8))
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]*")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_IMAGE_ROLES = ("source", "pose", "failed", "corrected")
_REQUIRED_FIELDS = frozenset({
    "schema", "case_id", "arm", "original_prompt", "correction_prompt", "target_region_id", "target_hw",
    "rubric_sha256", "teacher_policy_version", "teacher_checkpoint_sha256", "sampler", "critique_before",
    "critique_after", "gate", "error_mask", *_IMAGE_ROLES,
})


def _commit_path(path: Path) -> Path:
    return path.with_name(path.name + ".commit.json")


def _identifier(value) -> bool:
    return isinstance(value, str) and _ID.fullmatch(value) is not None


def _sha256(value) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _line(value: dict) -> bytes:
    assert_no_secrets(value, context="semantic correction data")
    try:
        return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                + "\n").encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("Correction metadata must be finite UTF-8 JSON") from exc


def _asset_bytes(reference, role: str) -> bytes:
    if not isinstance(reference, dict) or not isinstance(reference.get("path"), str):
        raise ValueError(f"{role} requires an absolute path and a SHA256")
    path = Path(reference["path"])
    if not path.is_absolute() or not _sha256(reference.get("sha256")):
        raise ValueError(f"{role} requires an absolute path and a SHA256")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"{role} asset cannot be read") from exc
    if sha256_bytes(data) != reference["sha256"]:
        raise ValueError(f"{role} asset SHA256 differs")
    return data


def _aligned(size) -> bool:
    return all(type(side) is int and side >= 32 and side % 32 == 0 for side in size)


def _validate_image(row: dict, role: str, size: tuple[int, int]) -> None:
    raw = _asset_bytes(row[role], role)
    try:
        with Image.open(BytesIO(raw)) as image:
            image.load()
            if role == "source":
                if not _aligned(image.size):
                    raise ValueError("source dimensions must be positive and 32-pixel aligned")
            elif image.mode != "RGB" or image.size != size:
                raise ValueError(f"{role} must be RGB on the exact target canvas")
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"{role} image does not decode") from exc


def _mask_tensor(value, tokens: int, name: str, *, nonempty: bool = False) -> None:
    if (not isinstance(value, torch.Tensor) or value.shape != (tokens,) or value.layout != torch.strided
            or value.is_complex() or value.is_quantized or value.device.type != "cpu"):
        raise ValueError(f"{name} must be a real token mask with shape [{tokens}]")
    weights = value.to(torch.float64)
    if not torch.isfinite(weights).all() or (weights < 0).any() or (weights > 1).any():
        raise ValueError(f"{name} weights must be finite and in [0, 1]")
    if nonempty and not (weights > 0).any():
        raise ValueError(f"{name} mask requires positive token support")


def _validate_masks(reference, tokens: int) -> None:
    raw = _asset_bytes(reference, "error_mask")
    if Path(reference["path"]).suffix.lower() != ".pt":
        raise ValueError("error_mask must be a PyTorch .pt asset")
    try:
        payload = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError, EOFError, UnpicklingError) as exc:
        raise ValueError("error_mask cannot be loaded with weights_only=True") from exc
    if isinstance(payload, torch.Tensor):
        _mask_tensor(payload, tokens, "error_mask", nonempty=True)
        return
    if not isinstance(payload, dict) or "error_mask" not in payload or not payload.keys() <= {"error_mask", "region_masks"}:
        raise ValueError("error_mask must be a token tensor or a named tensor mapping")
    _mask_tensor(payload["error_mask"], tokens, "error_mask", nonempty=True)
    regions = payload.get("region_masks", {})
    if not isinstance(regions, dict) or any(not _identifier(key) for key in regions):
        raise ValueError("region_masks must be keyed by valid region IDs")
    for name, mask in regions.items():
        _mask_tensor(mask, tokens, f"region mask {name}")


def _row_lines(rows: list[dict]) -> list[bytes]:
    if not isinstance(rows, list):
        raise ValueError("Correction rows must be a list")
    lines, seen = [], set()
    for row in rows:
        if not isinstance(row, dict) or not _REQUIRED_FIELDS <= row.keys() or row["schema"] != SCHEMA:
            raise ValueError("Expected a complete semantic_correction_v1 row")
        if not _identifier(row["case_id"]) or not _identifier(row["target_region_id"]):
            raise ValueError("Invalid correction case_id or target_region_id")
        if not isinstance(row["arm"], str) or row["arm"] not in ARMS:
            raise ValueError("Correction arm must be A0 through A7")
        key = row["case_id"], row["arm"]
        if key in seen:
            raise ValueError("Duplicate correction case_id and arm")
        seen.add(key)
        if not isinstance(row["gate"], dict) or row["gate"].get("passed") is not True:
            raise ValueError("Correction gate must have passed")
        if not _sha256(row["rubric_sha256"]) or not _sha256(row["teacher_checkpoint_sha256"]):
            raise ValueError("Correction rubric and Teacher checkpoint require exact SHA256s")
        for key in ("original_prompt", "correction_prompt", "teacher_policy_version"):
            if not isinstance(row[key], str) or not row[key].strip():
                raise ValueError(f"Correction {key} must be a nonempty string")
        for key in ("sampler", "critique_before", "critique_after"):
            if not isinstance(row[key], dict):
                raise ValueError(f"Correction {key} must be an object")
        hw = row["target_hw"]
        if not isinstance(hw, list) or len(hw) != 2 or not _aligned(hw):
            raise ValueError("Correction target_hw must contain 32-pixel-aligned height and width")
        height, width = hw

        line = _line(row)
        for role in _IMAGE_ROLES:
            _validate_image(row, role, (width, height))
        _validate_masks(row["error_mask"], (height // 16) * (width // 16))
        lines.append(line)
    return lines


def write_correction_data(path: Path, rows: list[dict]) -> dict:
    """Write verified rows and publish the file digest in a fresh commit sidecar."""
    path = Path(path)
    commit_path = _commit_path(path)
    if commit_path.exists():
        raise FileExistsError(commit_path)
    payload = b"".join(_row_lines(rows))
    marker = {"schema": COMMIT_SCHEMA, "dataset_schema": SCHEMA, "path": path.name,
              "rows": len(rows), "sha256": sha256_bytes(payload)}
    marker["commit_sha256"] = sha256_json(marker)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    sync_directory(path.parent)
    write_json(commit_path, marker)
    return marker


def load_correction_data(path: Path) -> list[dict]:
    """Load a committed training dataset and reverify each artifact and gate."""
    path = Path(path)
    try:
        marker = json.loads(_commit_path(path).read_bytes())
        payload = path.read_bytes()
    except (OSError, ValueError) as exc:
        raise ValueError("Correction data requires readable JSONL and a completed commit") from exc
    if (not isinstance(marker, dict) or marker.get("schema") != COMMIT_SCHEMA
            or marker.get("dataset_schema") != SCHEMA or marker.get("path") != path.name):
        raise ValueError("Correction dataset commit schema or filename differs")
    if marker.get("commit_sha256") != sha256_json({k: v for k, v in marker.items() if k != "commit_sha256"}):
        raise ValueError("Correction dataset commit SHA256 differs")
    if marker.get("sha256") != sha256_bytes(payload):
        raise ValueError("Correction dataset JSONL SHA256 differs")
    lines = payload.splitlines()
    if type(marker.get("rows")) is not int or marker["rows"] != len(lines):
        raise ValueError("Correction dataset row count differs from its commit")
    if not lines:
        raise ValueError("Training cannot load an empty correction dataset")
    rows = [json.loads(line) for line in lines]
    _row_lines(rows)
    return rows


def collect_corrector_data(paths, output: Path) -> dict:
    """Combine committed repair pairs for a separate feedback-conditioned LoRA, never raw reviews."""
    from .correction import TEACHER_ARMS

    accepted, seen = [], set()
    for path in paths:
        path = Path(path)
        digest = sha256_bytes(path.read_bytes())
        rows = load_correction_data(path)
        if sha256_bytes(path.read_bytes()) != digest:
            raise ValueError("Correction file changed during collection")
        for row in rows:
            if row["arm"] not in TEACHER_ARMS or row["gate"].get("reasons"):
                raise ValueError("Only approved Teacher corrections may enter the Corrector corpus")
            pair = tuple(row[role]["sha256"] for role in _IMAGE_ROLES)
            if pair[2] == pair[3]:
                raise ValueError("Corrected and failed images are identical")
            if pair in seen:
                continue
            seen.add(pair)
            accepted.append({**row, "source_case_id": row["case_id"], "source_dataset_sha256": digest,
                             "case_id": sha256_json(pair)})
    if not accepted:
        raise ValueError("No accepted corrections")
    return write_correction_data(output, accepted)
