#!/usr/bin/env python3
"""Staging, geometry indexing, and read-only formal-dataset dry-run merge audit.

Subcommands:
  stage-single           Stage visually approved single-person SFT+RL pairs into a
                         fresh bilibili/xhs_rl_v1 dataset directory + geometry_manifest.json.
  index-single-geometry  Scan staged single-person geometry assets, validate resolution
                         against original_hw, emit pairs_index_geometry.jsonl,
                         geometry_missing_frames.jsonl, strict_metrics.jsonl (handling
                         l1_bg == 0.0 without falsy bug + reporting prepare_v911_exact),
                         and update pairs/summary.json.
  dryrun-merge-audit     100% READ-ONLY against /data/shangguanrz/datasets/. Snapshots
                         all 4 formal datasets, probes lock files non-blockingly, runs
                         exact SHA/frame_id/unordered-pair/reversed-pair/note/holdout
                         dedup and projected counts, runs staged integrity checks, and
                         writes formal_snapshot_<ts>.json + dryrun_merge_report.json.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import datetime as dt
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

from PIL import Image

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows local environment
    fcntl = None  # type: ignore[assignment]


SCHEMA_XHS_RL_V1 = "xhs_rl_v1"
DEFAULT_SOURCE_TAG = "xhs_new_20261231"
DEFAULT_DATASETS_ROOT = Path("/data/shangguanrz/datasets")
DEFAULT_LOCK_DIR = Path("/data/shangguanrz/四库入库核验_20261224_1217")
LOCK_NAMES = ("single.lock", "dual.lock", "geometry_write.lock")
LOCK_PROCESS_PATTERNS = (
    "run1525.py",
    "single1456.py",
    "03_refine.py",
    "publish_auto1456.py",
    "sync_xhs_review",
)

FORMAL_DATASETS = (
    "xiaohongshu(single-rl)",
    "xiaohongshu(single-sft)",
    "xiaohongshu(two)",
    "xiaohognshu(two-rl)",
)

SNAPSHOT_REL_FILES = (
    "frames/frames.jsonl",
    "pairs/pairs.jsonl",
    "pairs/sft.jsonl",
    "pairs/rl_only.jsonl",
    "pairs/pairs_index_geometry.jsonl",
    "pairs/summary.json",
)

# Strict single-person SFT thresholds (aligned with prepare_v911_single_xhs_10k.py)
STRICT_BG_SIM_MIN = 0.83
STRICT_L1_BG_MAX = 26.0
STRICT_PERSON_COL_MIN = 0.52
STRICT_FACE_SIM_MIN = 0.38

TRAILING_IDX_RE = re.compile(r"^(?:[ab]_)?(?:\d+_)?(.+?)_(\d+)(?:_p(\d+))?$")


# ---------------------------------------------------------------------------
# Low-level IO & Hashing Helpers
# ---------------------------------------------------------------------------

def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def now_compact_ts() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{lineno}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object at {path}:{lineno}")
            rows.append(obj)
    return rows


def count_nonempty_lines(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                count += 1
    return count


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: Any, indent: int = 2) -> None:
    atomic_write_text(
        path,
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=indent) + "\n",
    )


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [json.dumps(r, ensure_ascii=False, allow_nan=False) for r in rows]
    text = ("\n".join(lines) + "\n") if lines else ""
    atomic_write_text(path, text)


def _unordered_sha_key(sha_a: str, sha_b: str) -> tuple[str, str]:
    return (sha_a, sha_b) if sha_a <= sha_b else (sha_b, sha_a)


def _pick_first(*sources_and_keys: tuple[dict[str, Any], tuple[str, ...]], default: Any = None) -> Any:
    """Return first non-None value across (mapping, keys) without falsy-zero bugs."""
    for mapping, keys in sources_and_keys:
        if not isinstance(mapping, dict):
            continue
        for k in keys:
            if k in mapping and mapping[k] is not None:
                return mapping[k]
    return default


def _to_float_or_none(val: Any) -> float | None:
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _load_pairs_input(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Approved pairs file not found: {path}")
    if path.suffix.lower() == ".jsonl":
        return load_jsonl(path)
    raw = load_json(path)
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        for key in ("pairs", "items", "entries"):
            if isinstance(raw.get(key), list):
                return raw[key]
    raise ValueError(f"Unsupported approved pairs JSON format in {path}")


def _is_inside_frames_images(rgb_path_str: str, root: Path) -> bool:
    if not rgb_path_str:
        return False
    p = Path(rgb_path_str)
    if not p.is_absolute():
        p = root / p
    try:
        rel = p.resolve(strict=False).relative_to((root / "frames" / "images").resolve(strict=False))
    except ValueError:
        return False
    return len(rel.parts) >= 1 and "pending" not in rel.parts


def _is_video_pair(row: dict[str, Any]) -> bool:
    if row.get("media_type") == "video":
        return True
    tag = str(row.get("source_tag", ""))
    pid = str(row.get("pair_id", ""))
    return "video" in tag or pid.startswith("vpair_") or "_vpair_" in pid


# ---------------------------------------------------------------------------
# Subcommand 1: stage-single
# ---------------------------------------------------------------------------

def _extract_side_info(
    pair: dict[str, Any],
    side: str,
) -> tuple[str, Path, str | None, int | None, str]:
    """Extract (note_id, src_path, expected_sha, parsed_img_idx, panel_suffix) for 'a' or 'b'."""
    scr = pair.get("screen") if isinstance(pair.get("screen"), dict) else {}
    if side == "a":
        path_val = _pick_first(
            (pair, ("src_path_a", "source_rgb_path", "path_a", "a_path")),
            (scr, ("src_path_a", "source_rgb_path", "path_a")),
        )
        sha_val = _pick_first(
            (pair, ("sha_a", "source_sha256", "sha256_a", "rgb_sha256_a")),
            (scr, ("sha_a", "source_sha256")),
        )
        note_val = _pick_first(
            (pair, ("note_a", "dir_a", "note_id", "note")),
            (scr, ("note_a", "dir_a", "note_id", "note")),
        )
        idx_val = _pick_first(
            (pair, ("idx_a", "image_index_a", "a_idx")),
            (scr, ("idx_a", "image_index_a")),
        )
    else:
        path_val = _pick_first(
            (pair, ("src_path_b", "target_rgb_path", "path_b", "b_path")),
            (scr, ("src_path_b", "target_rgb_path", "path_b")),
        )
        sha_val = _pick_first(
            (pair, ("sha_b", "target_sha256", "sha256_b", "rgb_sha256_b")),
            (scr, ("sha_b", "target_sha256")),
        )
        note_val = _pick_first(
            (pair, ("note_b", "target_note_id", "dir_b", "note_id", "note")),
            (scr, ("note_b", "target_note_id", "dir_b", "note_id", "note")),
        )
        idx_val = _pick_first(
            (pair, ("idx_b", "image_index_b", "b_idx")),
            (scr, ("idx_b", "image_index_b")),
        )

    if not path_val:
        raise ValueError(f"Pair {pair.get('pair_id')} missing source path for side '{side}'")
    src_path = Path(str(path_val))

    stem = src_path.stem
    parsed_idx: int | None = None
    panel = ""
    if idx_val is not None:
        try:
            parsed_idx = int(idx_val)
        except (TypeError, ValueError):
            parsed_idx = None

    m = TRAILING_IDX_RE.match(stem)
    if m:
        if parsed_idx is None:
            parsed_idx = int(m.group(2))
        if m.group(3):
            panel = m.group(3)
        if not note_val:
            note_val = m.group(1)

    if not note_val:
        note_val = src_path.parent.name
    if not note_val:
        raise ValueError(f"Cannot determine note_id for pair {pair.get('pair_id')} side '{side}'")

    expected_sha = str(sha_val) if sha_val is not None else None
    return str(note_val), src_path, expected_sha, parsed_idx, panel


def _copy_or_hardlink_verified(
    src: Path,
    dst: Path,
    expected_sha: str,
    link_mode: str,
) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if link_mode == "hardlink":
        try:
            os.link(src, dst)
        except OSError as exc:
            if exc.errno == errno.EXDEV:
                shutil.copy2(src, dst)
            else:
                raise
    else:
        shutil.copy2(src, dst)
    dst_sha = sha256_file(dst)
    if dst_sha != expected_sha:
        raise RuntimeError(
            f"Destination SHA256 verification failed after {link_mode}: {dst} "
            f"(expected {expected_sha}, got {dst_sha})"
        )


def _pair_to_manifest_entry(row: dict[str, Any]) -> dict[str, Any]:
    scr = dict(row.get("screen") or {})
    src_rgb = str(row.get("source_rgb_path", ""))
    tgt_rgb = str(row.get("target_rgb_path", ""))
    note = str(row.get("note_id") or scr.get("note") or "")
    a_rel = f"frames/images/{note}/{Path(src_rgb).name}" if note else src_rgb
    b_rel = f"frames/images/{note}/{Path(tgt_rgb).name}" if note else tgt_rgb
    entry = dict(scr)
    entry.update(
        {
            "note": note,
            "pair_id": row["pair_id"],
            "source_tag": row.get("source_tag", ""),
            "source_frame_id": row.get("source_frame_id", ""),
            "target_frame_id": row.get("target_frame_id", ""),
            "source_rgb_path": src_rgb,
            "target_rgb_path": tgt_rgb,
            "is_sft": bool(row.get("is_sft", False)),
            "media_type": row.get("media_type") or ("video" if _is_video_pair(row) else "photo"),
            "dir": scr.get("dir") or row["pair_id"],
            "a_file": entry.get("a_file") or a_rel,
            "b_file": entry.get("b_file") or b_rel,
        }
    )
    return entry


def stage_single(
    approved_rl_path: Path,
    approved_sft_path: Path,
    out_root: Path,
    *,
    source_tag: str = DEFAULT_SOURCE_TAG,
    link_mode: str = "copy",
) -> dict[str, Any]:
    if link_mode not in ("copy", "hardlink"):
        raise ValueError(f"Unsupported link_mode: {link_mode}")

    # Refuse to overwrite non-empty --out-root
    if out_root.exists():
        if not out_root.is_dir():
            raise FileExistsError(f"--out-root exists and is not a directory: {out_root}")
        if any(out_root.iterdir()):
            raise FileExistsError(
                f"Refusing to overwrite non-empty --out-root: {out_root}. "
                f"Specify a fresh or empty staging directory."
            )

    rl_raw = _load_pairs_input(approved_rl_path)
    sft_raw = _load_pairs_input(approved_sft_path)

    # First verify every source file exists & compute/verify SHA256 before writing anything
    src_sha_cache: dict[str, str] = {}

    def verify_source(src_p: Path, expected_sha: str | None, pid: str, side: str) -> str:
        key = str(src_p)
        if key not in src_sha_cache:
            if not src_p.is_file():
                raise FileNotFoundError(f"Pair {pid} ({side}) missing source file: {src_p}")
            src_sha_cache[key] = sha256_file(src_p)
        actual = src_sha_cache[key]
        if expected_sha is not None and actual != expected_sha:
            raise ValueError(
                f"Pair {pid} ({side}) SHA256 mismatch for {src_p}: "
                f"expected {expected_sha}, got {actual}"
            )
        return actual

    # Merge SFT and RL pairs cleanly:
    # - Track which pairs were in RL manifest (`in_rl_mined`) and which are SFT (`is_sft`)
    # - Deduplicate by pair_id AND by unordered (sha_a, sha_b)
    merged_by_pid: dict[str, dict[str, Any]] = {}
    pid_by_unordered_sha: dict[tuple[str, str], str] = {}
    dedup_same_sha_diff_pid: list[dict[str, str]] = []

    def ingest_batch(raw_list: list[dict[str, Any]], batch_is_sft: bool, batch_in_rl: bool) -> None:
        for p in raw_list:
            pid = str(p.get("pair_id", "")).strip()
            if not pid:
                raise ValueError(f"Pair entry missing pair_id: {p}")
            note_a, path_a, exp_sha_a, idx_a, panel_a = _extract_side_info(p, "a")
            note_b, path_b, exp_sha_b, idx_b, panel_b = _extract_side_info(p, "b")
            sha_a = verify_source(path_a, exp_sha_a, pid, "a")
            sha_b = verify_source(path_b, exp_sha_b, pid, "b")
            if sha_a == sha_b:
                raise ValueError(f"Self-pair rejected (sha_a == sha_b): {pid}")

            ukey = _unordered_sha_key(sha_a, sha_b)
            if pid in merged_by_pid:
                prev = merged_by_pid[pid]
                if _unordered_sha_key(prev["sha_a"], prev["sha_b"]) != ukey:
                    raise ValueError(
                        f"Pair ID {pid} appears in both SFT and RL with conflicting frame SHAs"
                    )
                prev["is_sft"] = prev["is_sft"] or batch_is_sft
                prev["in_rl_mined"] = prev["in_rl_mined"] or batch_in_rl
                continue

            if ukey in pid_by_unordered_sha:
                existing_pid = pid_by_unordered_sha[ukey]
                prev = merged_by_pid[existing_pid]
                prev["is_sft"] = prev["is_sft"] or batch_is_sft
                prev["in_rl_mined"] = prev["in_rl_mined"] or batch_in_rl
                dedup_same_sha_diff_pid.append({"kept_pair_id": existing_pid, "dropped_pair_id": pid})
                continue

            pid_by_unordered_sha[ukey] = pid
            merged_by_pid[pid] = {
                "pair_id": pid,
                "raw": p,
                "is_sft": batch_is_sft,
                "in_rl_mined": batch_in_rl,
                "note_a": note_a,
                "note_b": note_b,
                "path_a": path_a,
                "path_b": path_b,
                "sha_a": sha_a,
                "sha_b": sha_b,
                "idx_a": idx_a,
                "idx_b": idx_b,
                "panel_a": panel_a,
                "panel_b": panel_b,
            }

    # Ingest SFT first so SFT pair_id wins if SFT/RL ever use different IDs for same SHA pair
    ingest_batch(sft_raw, batch_is_sft=True, batch_in_rl=False)
    ingest_batch(rl_raw, batch_is_sft=False, batch_in_rl=True)

    ordered_items = sorted(
        merged_by_pid.values(),
        key=lambda x: (x["note_a"], x["note_b"], x["pair_id"]),
    )

    # Deduplicate unique frames by (note_id, sha256) and assign deterministic frame_id
    frame_by_note_sha: dict[tuple[str, str], dict[str, Any]] = {}
    used_frame_ids: dict[str, tuple[str, str]] = {}  # frame_id -> (note_id, sha256)
    fallback_idx_counter: dict[str, int] = defaultdict(int)

    def register_frame(
        note_id: str,
        src_path: Path,
        rgb_sha: str,
        parsed_idx: int | None,
        panel: str,
        pair_id: str,
    ) -> dict[str, Any]:
        key = (note_id, rgb_sha)
        if key in frame_by_note_sha:
            frame_by_note_sha[key]["source_pair_ids"].add(pair_id)
            return frame_by_note_sha[key]

        if parsed_idx is not None:
            img_idx = parsed_idx
        else:
            img_idx = fallback_idx_counter[note_id]
            fallback_idx_counter[note_id] += 1

        base_fid = f"{note_id}_{img_idx}" + (f"_p{panel}" if panel else "")
        fid = base_fid
        if fid in used_frame_ids and used_frame_ids[fid] != key:
            fid = f"{base_fid}_{rgb_sha[:8]}"
            suffix_n = 1
            while fid in used_frame_ids and used_frame_ids[fid] != key:
                fid = f"{base_fid}_{rgb_sha[:8]}_{suffix_n}"
                suffix_n += 1

        used_frame_ids[fid] = key
        rec = {
            "clip_id": note_id,
            "frame_id": fid,
            "image_index": img_idx,
            "rgb_sha256": rgb_sha,
            "src_path": src_path,
            "source_pair_ids": {pair_id},
        }
        frame_by_note_sha[key] = rec
        return rec

    for item in ordered_items:
        item["frame_a"] = register_frame(
            item["note_a"], item["path_a"], item["sha_a"], item["idx_a"], item["panel_a"], item["pair_id"]
        )
        item["frame_b"] = register_frame(
            item["note_b"], item["path_b"], item["sha_b"], item["idx_b"], item["panel_b"], item["pair_id"]
        )

    # Materialize staged directory
    out_root.mkdir(parents=True, exist_ok=True)
    images_root = out_root / "frames" / "images"
    images_root.mkdir(parents=True, exist_ok=True)
    (out_root / "pairs").mkdir(parents=True, exist_ok=True)

    sorted_frames = sorted(frame_by_note_sha.values(), key=lambda f: (f["clip_id"], f["frame_id"]))
    frames_rows: list[dict[str, Any]] = []
    frames_rel_rows: list[dict[str, Any]] = []
    geometry_manifest: list[dict[str, Any]] = []
    frame_dst_info: dict[str, dict[str, Any]] = {}

    for fr in sorted_frames:
        note_id = fr["clip_id"]
        fid = fr["frame_id"]
        rel_rgb = f"frames/images/{note_id}/{fid}.jpg"
        dst_path = (out_root / rel_rgb).resolve()
        _copy_or_hardlink_verified(fr["src_path"], dst_path, fr["rgb_sha256"], link_mode=link_mode)

        with Image.open(dst_path) as im:
            hw = [int(im.height), int(im.width)]
        fbytes = dst_path.stat().st_size

        row = {
            "clip_id": note_id,
            "frame_id": fid,
            "image_index": fr["image_index"],
            "rgb_sha256": fr["rgb_sha256"],
            "original_hw": hw,
            "file_bytes": fbytes,
            "source_pair_ids": sorted(fr["source_pair_ids"]),
            "source_tag": source_tag,
            "rgb_path": str(dst_path),
        }
        rel_row = dict(row)
        rel_row["rgb_path"] = rel_rgb

        frames_rows.append(row)
        frames_rel_rows.append(rel_row)
        geometry_manifest.append(
            {
                "id": fid,
                "path": str(dst_path),
                "note_id": note_id,
                "height": hw[0],
                "width": hw[1],
            }
        )
        frame_dst_info[fid] = row

    # Build xhs_rl_v1 pair rows
    pairs_rows: list[dict[str, Any]] = []
    sft_rows: list[dict[str, Any]] = []
    rl_only_rows: list[dict[str, Any]] = []

    for item in ordered_items:
        p = item["raw"]
        raw_scr = p.get("screen") if isinstance(p.get("screen"), dict) else {}
        fa = frame_dst_info[item["frame_a"]["frame_id"]]
        fb = frame_dst_info[item["frame_b"]["frame_id"]]
        is_sft = bool(item["is_sft"])
        in_rl_mined = bool(item["in_rl_mined"])

        bg_sim = _to_float_or_none(_pick_first((raw_scr, ("bg_sim",)), (p, ("bg_sim",))))
        face_sim = _to_float_or_none(
            _pick_first((raw_scr, ("face_sim", "face_min")), (p, ("face_sim", "face_min")))
        )
        pose_diff = _to_float_or_none(
            _pick_first(
                (raw_scr, ("pose_diff", "pose_mean")),
                (p, ("pose_diff", "pose_mean", "distance")),
            )
        )
        mask_pose = _to_float_or_none(_pick_first((raw_scr, ("mask_pose",)), (p, ("mask_pose",))))
        center_dist = _to_float_or_none(_pick_first((raw_scr, ("center_dist",)), (p, ("center_dist",))))
        l1_bg = _to_float_or_none(_pick_first((raw_scr, ("l1_bg",)), (p, ("l1_bg",))))
        bg_color_sim = _to_float_or_none(_pick_first((raw_scr, ("bg_color_sim",)), (p, ("bg_color_sim",))))
        person_col_sim = _to_float_or_none(
            _pick_first((raw_scr, ("person_col_sim",)), (p, ("person_col_sim",)))
        )
        person_frac = _pick_first((raw_scr, ("person_frac",)), (p, ("person_frac",)))
        pfrac_ratio = _to_float_or_none(_pick_first((raw_scr, ("pfrac_ratio",)), (p, ("pfrac_ratio",))))
        ar_ratio = _to_float_or_none(_pick_first((raw_scr, ("ar_ratio",)), (p, ("ar_ratio",))))
        resolution = _pick_first(
            (raw_scr, ("resolution",)),
            (p, ("resolution",)),
            default=[fa["original_hw"], fb["original_hw"]],
        )
        sharpness_lap = _pick_first((raw_scr, ("sharpness_lap",)), (p, ("sharpness_lap",)))
        scr_source = _pick_first(
            (raw_scr, ("source",)),
            default=("sft" if is_sft else "rl_std"),
        )
        meets_rl_gates = _pick_first(
            (raw_scr, ("meets_rl_gates",)),
            (p, ("meets_rl_gates", "in_rl_strict")),
            default=True,
        )
        rl_gate_fail = _pick_first((raw_scr, ("rl_gate_fail",)), (p, ("rl_gate_fail",)), default=[])

        screen = {
            "bg_sim": bg_sim,
            "face_sim": face_sim,
            "pose_diff": pose_diff,
            "mask_pose": mask_pose,
            "center_dist": center_dist,
            "l1_bg": l1_bg,
            "bg_color_sim": bg_color_sim,
            "person_col_sim": person_col_sim,
            "person_frac": person_frac,
            "pfrac_ratio": pfrac_ratio,
            "ar_ratio": ar_ratio,
            "resolution": resolution,
            "sharpness_lap": sharpness_lap,
            "source": scr_source,
            "in_rl_mined": in_rl_mined,
            "meets_rl_gates": bool(meets_rl_gates) if meets_rl_gates is not None else None,
            "rl_gate_fail": list(rl_gate_fail) if isinstance(rl_gate_fail, (list, tuple)) else [],
            "visual_review": "passed_2round",
            "src_a": item["path_a"].name,
            "src_b": item["path_b"].name,
            "sha_a": item["sha_a"],
            "sha_b": item["sha_b"],
        }

        cross_shot = bool(
            _pick_first((p, ("cross_shot", "cross_note")), default=(item["note_a"] != item["note_b"]))
        )
        distance = _to_float_or_none(_pick_first((p, ("distance",)), default=pose_diff))

        pair_row = {
            "pair_id": item["pair_id"],
            "note_id": item["note_a"],
            "schema": SCHEMA_XHS_RL_V1,
            "source_tag": source_tag,
            "is_sft": is_sft,
            "media_type": str(p.get("media_type") or "photo"),
            "source_frame_id": fa["frame_id"],
            "target_frame_id": fb["frame_id"],
            "source_rgb_path": fa["rgb_path"],
            "target_rgb_path": fb["rgb_path"],
            "distance": distance,
            "cross_shot": cross_shot,
            "disk_status": "complete",
            "screen": screen,
        }
        pairs_rows.append(pair_row)
        if is_sft:
            sft_rows.append(pair_row)
        else:
            rl_only_rows.append(pair_row)

    atomic_write_jsonl(out_root / "frames" / "frames.jsonl", frames_rows)
    atomic_write_jsonl(out_root / "frames" / "frames_relative.jsonl", frames_rel_rows)
    atomic_write_json(out_root / "geometry_manifest.json", geometry_manifest)
    atomic_write_jsonl(out_root / "pairs" / "pairs.jsonl", pairs_rows)
    atomic_write_jsonl(out_root / "pairs" / "sft.jsonl", sft_rows)
    atomic_write_jsonl(out_root / "pairs" / "rl_only.jsonl", rl_only_rows)

    ts = now_iso()
    sources_dist = dict(Counter(r["source_tag"] for r in pairs_rows))
    video_pairs = sum(1 for r in pairs_rows if _is_video_pair(r))
    photo_pairs = len(pairs_rows) - video_pairs
    total_notes = len({r["note_id"] for r in pairs_rows})
    notes_with_frames = len({fr["clip_id"] for fr in frames_rows})
    unique_sha = len({fr["rgb_sha256"] for fr in frames_rows})

    manifest_obj = {
        "schema": SCHEMA_XHS_RL_V1,
        "source_tag": source_tag,
        "visual_review": "passed_2round",
        "total_pairs": len(pairs_rows),
        "selected_pairs": len(pairs_rows),
        "sft_pairs": len(sft_rows),
        "rl_only_pairs": len(rl_only_rows),
        "unique_frames": len(frames_rows),
        "unique_rgb_sha256": unique_sha,
        "total_notes": total_notes,
        "notes_with_frames": notes_with_frames,
        "photo_pairs": photo_pairs,
        "video_pairs": video_pairs,
        "sources": sources_dist,
        "frames_with_geometry": 0,
        "pairs_with_complete_geometry": 0,
        "built_at": ts,
        "updated_at": ts,
        "pairs": [_pair_to_manifest_entry(r) for r in pairs_rows],
    }
    atomic_write_json(out_root / "pairs" / "pairs_manifest.json", manifest_obj)

    summary_obj = {
        "schema": SCHEMA_XHS_RL_V1,
        "source_tag": source_tag,
        "visual_review": "passed_2round",
        "link_mode": link_mode,
        "total_pairs": len(pairs_rows),
        "selected_pairs": len(pairs_rows),
        "sft_pairs": len(sft_rows),
        "rl_only_pairs": len(rl_only_rows),
        "unique_frames": len(frames_rows),
        "unique_rgb_sha256": unique_sha,
        "total_notes": total_notes,
        "notes_with_frames": notes_with_frames,
        "frames_bytes_total": sum(fr["file_bytes"] for fr in frames_rows),
        "photo_pairs": photo_pairs,
        "video_pairs": video_pairs,
        "sources": sources_dist,
        "frames_with_geometry": 0,
        "pairs_with_complete_geometry": 0,
        "input_counts": {
            "approved_rl_raw": len(rl_raw),
            "approved_sft_raw": len(sft_raw),
            "dedup_same_sha_diff_pid": len(dedup_same_sha_diff_pid),
        },
        "input_manifests": {
            "approved_rl": {
                "path": str(approved_rl_path),
                "sha256": sha256_file(approved_rl_path),
            },
            "approved_sft": {
                "path": str(approved_sft_path),
                "sha256": sha256_file(approved_sft_path),
            },
        },
        "built_at": ts,
        "updated_at": ts,
    }
    atomic_write_json(out_root / "pairs" / "summary.json", summary_obj)
    return summary_obj


# ---------------------------------------------------------------------------
# Subcommand 2: index-single-geometry
# ---------------------------------------------------------------------------

def _check_image_hw(path: Path, expected_hw: tuple[int, int]) -> tuple[bool, str | None]:
    try:
        with Image.open(path) as im:
            actual_hw = (int(im.height), int(im.width))
    except Exception as exc:
        return False, f"unreadable:{exc}"
    if actual_hw != expected_hw:
        return False, f"hw={list(actual_hw)}!=expected={list(expected_hw)}"
    return True, None


def _evaluate_strict_sft_metrics(screen: dict[str, Any]) -> dict[str, Any]:
    bg_sim = _to_float_or_none(screen.get("bg_sim"))
    l1_bg = _to_float_or_none(screen.get("l1_bg"))
    person_col_sim = _to_float_or_none(screen.get("person_col_sim"))
    face_sim = _to_float_or_none(screen.get("face_sim"))

    fails: list[str] = []
    if bg_sim is None or bg_sim < STRICT_BG_SIM_MIN:
        fails.append("bg_sim")
    if l1_bg is None or l1_bg > STRICT_L1_BG_MAX:
        fails.append("l1_bg")
    if person_col_sim is None or person_col_sim < STRICT_PERSON_COL_MIN:
        fails.append("person_col_sim")
    if face_sim is None or face_sim < STRICT_FACE_SIM_MIN:
        fails.append("face_sim")

    passes_strict = len(fails) == 0

    # Exact reproduction of prepare_v911_single_xhs_10k.py L248-L253 (which uses `or 999.0` on l1_bg)
    passes_v911_exact = (
        (screen.get("bg_sim") or 0.0) >= STRICT_BG_SIM_MIN
        and (screen.get("l1_bg") or 999.0) <= STRICT_L1_BG_MAX
        and (screen.get("person_col_sim") or 0.0) >= STRICT_PERSON_COL_MIN
        and (screen.get("face_sim") or 0.0) >= STRICT_FACE_SIM_MIN
    )

    l1_bg_is_zero = l1_bg is not None and l1_bg == 0.0
    return {
        "bg_sim": bg_sim,
        "l1_bg": l1_bg,
        "person_col_sim": person_col_sim,
        "face_sim": face_sim,
        "l1_bg_is_zero": l1_bg_is_zero,
        "passes_strict_metrics": passes_strict,
        "passes_prepare_v911_exact_metrics": bool(passes_v911_exact),
        "strict_fail_reasons": fails,
    }


def index_single_geometry(
    staged_root: Path,
    *,
    method: str = "sdpose_opt",
) -> dict[str, Any]:
    frames_path = staged_root / "frames" / "frames.jsonl"
    pairs_path = staged_root / "pairs" / "pairs.jsonl"
    if not frames_path.is_file():
        raise FileNotFoundError(f"Missing frames.jsonl under {staged_root}")
    if not pairs_path.is_file():
        raise FileNotFoundError(f"Missing pairs.jsonl under {staged_root}")

    frames = load_jsonl(frames_path)
    pairs = load_jsonl(pairs_path)
    geom_root = staged_root / "geometry"

    valid_frame_assets: dict[str, dict[str, Any]] = {}
    raw_asset_exists: dict[str, dict[str, bool]] = {}
    missing_frames_rows: list[dict[str, Any]] = []

    for fr in frames:
        fid = str(fr["frame_id"])
        note = str(fr["clip_id"])
        orig_hw = fr.get("original_hw")
        if not isinstance(orig_hw, list) or len(orig_hw) != 2:
            raise ValueError(f"Frame {fid} has invalid original_hw: {orig_hw}")
        exp_h, exp_w = int(orig_hw[0]), int(orig_hw[1])
        expected_hw = (exp_h, exp_w)

        p_skel = geom_root / "skeleton" / "sdpose_2d" / note / f"{fid}_skeleton.png"
        p_kp = geom_root / "skeleton" / "sdpose_2d_kp" / note / f"{fid}_keypoints.json"
        p_smplx = geom_root / "smplx" / method / note / f"{fid}.pt"
        p_depth = geom_root / "depth" / method / note / f"{fid}_depth.png"
        p_normal = geom_root / "normal" / method / note / f"{fid}_normal.png"
        p_rec = geom_root / "records" / note / f"{fid}.json"

        raw_asset_exists[fid] = {
            "smplx": p_smplx.is_file() and p_smplx.stat().st_size > 0,
            "depth": p_depth.is_file() and p_depth.stat().st_size > 0,
            "normal": p_normal.is_file() and p_normal.stat().st_size > 0,
            "skeleton": p_skel.is_file() and p_skel.stat().st_size > 0,
            "keypoints_json": p_kp.is_file() and p_kp.stat().st_size > 0,
            "record_json": p_rec.is_file() and p_rec.stat().st_size > 0,
        }

        missing_assets: list[str] = []
        res_mismatches: list[str] = []
        other_errors: list[str] = []

        for asset_name, exists_ok in raw_asset_exists[fid].items():
            if not exists_ok:
                missing_assets.append(asset_name)

        # Verify image resolutions on skeleton, depth, normal PNGs
        for img_label, img_p in (
            ("skeleton", p_skel),
            ("depth", p_depth),
            ("normal", p_normal),
        ):
            if raw_asset_exists[fid][img_label]:
                ok, err = _check_image_hw(img_p, expected_hw)
                if not ok:
                    res_mismatches.append(f"{img_label}:{err}")

        # Verify keypoints JSON parses cleanly (+ optional hw check if present)
        if raw_asset_exists[fid]["keypoints_json"]:
            try:
                kp_obj = load_json(p_kp)
                if isinstance(kp_obj, dict):
                    if "height" in kp_obj and "width" in kp_obj:
                        if (int(kp_obj["height"]), int(kp_obj["width"])) != expected_hw:
                            res_mismatches.append(
                                f"keypoints_json:hw={[kp_obj['height'], kp_obj['width']]}!=expected={[exp_h, exp_w]}"
                            )
                    elif isinstance(kp_obj.get("image_hw"), list) and len(kp_obj["image_hw"]) == 2:
                        if tuple(int(v) for v in kp_obj["image_hw"]) != expected_hw:
                            res_mismatches.append(
                                f"keypoints_json:image_hw={kp_obj['image_hw']}!=expected={[exp_h, exp_w]}"
                            )
            except Exception as exc:
                other_errors.append(f"keypoints_json_invalid:{exc}")

        # Verify records/<note>/<fid>.json parses and matches original_hw
        if raw_asset_exists[fid]["record_json"]:
            try:
                rec_obj = load_json(p_rec)
                if not isinstance(rec_obj, dict):
                    other_errors.append("record_json_not_object")
                else:
                    rec_h = rec_obj.get("height")
                    rec_w = rec_obj.get("width")
                    if rec_h is None or rec_w is None:
                        other_errors.append("record_json_missing_wh")
                    elif (int(rec_h), int(rec_w)) != expected_hw:
                        res_mismatches.append(
                            f"record_json:hw={[int(rec_h), int(rec_w)]}!=expected={[exp_h, exp_w]}"
                        )
                    if "fg_pixels" in rec_obj and int(rec_obj["fg_pixels"]) <= 0:
                        other_errors.append("record_json_empty_fg")
            except Exception as exc:
                other_errors.append(f"record_json_invalid:{exc}")

        if missing_assets or res_mismatches or other_errors:
            missing_frames_rows.append(
                {
                    "frame_id": fid,
                    "clip_id": note,
                    "original_hw": [exp_h, exp_w],
                    "missing_assets": missing_assets,
                    "resolution_mismatches": res_mismatches,
                    "other_errors": other_errors,
                }
            )
        else:
            valid_frame_assets[fid] = {
                "frame_id": fid,
                "rgb": fr["rgb_path"],
                "width": exp_w,
                "height": exp_h,
                "smplx": str(p_smplx.resolve()),
                "depth": str(p_depth.resolve()),
                "normal": str(p_normal.resolve()),
                "skeleton": str(p_skel.resolve()),
                "keypoints_json": str(p_kp.resolve()),
                "record_json": str(p_rec.resolve()),
            }

    # Build pairs_index_geometry.jsonl & strict_metrics.jsonl
    geo_pair_rows: list[dict[str, Any]] = []
    strict_rows: list[dict[str, Any]] = []

    strict_metrics_pass = 0
    strict_sft_ready = 0
    v911_exact_metrics_pass = 0
    v911_exact_ready = 0
    l1_bg_zero_count = 0
    l1_bg_zero_excluded_by_v911 = 0

    for p in pairs:
        pid = str(p["pair_id"])
        sf = str(p["source_frame_id"])
        tf = str(p["target_frame_id"])
        has_complete_geom = sf in valid_frame_assets and tf in valid_frame_assets

        if has_complete_geom:
            geo_pair_rows.append(
                {
                    "pair_id": pid,
                    "note_id": p.get("note_id", ""),
                    "source_tag": p.get("source_tag", ""),
                    "is_sft": bool(p.get("is_sft", False)),
                    "source": valid_frame_assets[sf],
                    "target": valid_frame_assets[tf],
                }
            )

        s_ex = raw_asset_exists.get(sf, {})
        t_ex = raw_asset_exists.get(tf, {})
        has_v911_geom = (
            bool(s_ex.get("smplx"))
            and bool(t_ex.get("smplx"))
            and bool(s_ex.get("keypoints_json"))
            and bool(t_ex.get("keypoints_json"))
            and bool(s_ex.get("depth"))
            and bool(t_ex.get("skeleton"))
        )

        sc = p.get("screen") if isinstance(p.get("screen"), dict) else {}
        ev = _evaluate_strict_sft_metrics(sc)
        disk_ok = p.get("disk_status") == "complete"
        is_strict_ready = ev["passes_strict_metrics"] and has_complete_geom and disk_ok
        is_v911_ready = ev["passes_prepare_v911_exact_metrics"] and has_v911_geom and disk_ok

        if ev["passes_strict_metrics"]:
            strict_metrics_pass += 1
        if is_strict_ready:
            strict_sft_ready += 1
        if ev["passes_prepare_v911_exact_metrics"]:
            v911_exact_metrics_pass += 1
        if is_v911_ready:
            v911_exact_ready += 1
        if ev["l1_bg_is_zero"]:
            l1_bg_zero_count += 1
            if ev["passes_strict_metrics"] and not ev["passes_prepare_v911_exact_metrics"]:
                l1_bg_zero_excluded_by_v911 += 1

        strict_rows.append(
            {
                "pair_id": pid,
                "note_id": p.get("note_id", ""),
                "source_tag": p.get("source_tag", ""),
                "is_sft": bool(p.get("is_sft", False)),
                "disk_status": p.get("disk_status"),
                **ev,
                "has_complete_geometry": has_complete_geom,
                "has_v911_required_geometry": has_v911_geom,
                "strict_sft_ready": is_strict_ready,
                "prepare_v911_exact_ready": is_v911_ready,
            }
        )

    atomic_write_jsonl(staged_root / "pairs" / "pairs_index_geometry.jsonl", geo_pair_rows)
    atomic_write_jsonl(staged_root / "pairs" / "geometry_missing_frames.jsonl", missing_frames_rows)
    atomic_write_jsonl(staged_root / "pairs" / "strict_metrics.jsonl", strict_rows)

    ts = now_iso()
    strict_summary = {
        "thresholds": {
            "bg_sim_min": STRICT_BG_SIM_MIN,
            "l1_bg_max": STRICT_L1_BG_MAX,
            "person_col_sim_min": STRICT_PERSON_COL_MIN,
            "face_sim_min": STRICT_FACE_SIM_MIN,
        },
        "total_pairs_evaluated": len(pairs),
        "strict_metrics_pass": strict_metrics_pass,
        "strict_sft_ready": strict_sft_ready,
        "prepare_v911_exact_metrics_pass": v911_exact_metrics_pass,
        "prepare_v911_exact_ready": v911_exact_ready,
        "l1_bg_zero_count": l1_bg_zero_count,
        "l1_bg_zero_excluded_by_v911_falsy_bug": l1_bg_zero_excluded_by_v911,
    }

    summary_path = staged_root / "pairs" / "summary.json"
    summary_obj = load_json(summary_path) if summary_path.is_file() else {}
    summary_obj.update(
        {
            "total_pairs": len(pairs),
            "selected_pairs": len(pairs),
            "unique_frames": len(frames),
            "geometry_method": method,
            "frames_with_geometry": len(valid_frame_assets),
            "geometry_missing_frames": len(missing_frames_rows),
            "pairs_with_complete_geometry": len(geo_pair_rows),
            "strict_sft_summary": strict_summary,
            "geometry_indexed_at": ts,
            "updated_at": ts,
        }
    )
    atomic_write_json(summary_path, summary_obj)

    man_path = staged_root / "pairs" / "pairs_manifest.json"
    if man_path.is_file():
        man_obj = load_json(man_path)
        man_obj.update(
            {
                "frames_with_geometry": len(valid_frame_assets),
                "pairs_with_complete_geometry": len(geo_pair_rows),
                "updated_at": ts,
            }
        )
        atomic_write_json(man_path, man_obj)

    return {
        "staged_root": str(staged_root),
        "method": method,
        "total_frames": len(frames),
        "frames_with_geometry": len(valid_frame_assets),
        "geometry_missing_frames": len(missing_frames_rows),
        "total_pairs": len(pairs),
        "pairs_with_complete_geometry": len(geo_pair_rows),
        "strict_sft_summary": strict_summary,
    }


# ---------------------------------------------------------------------------
# Subcommand 3 Helpers: Read-Only Locks, Snapshots, Integrity & Dedup
# ---------------------------------------------------------------------------

def _inspect_active_processes(patterns: tuple[str, ...] = LOCK_PROCESS_PATTERNS) -> list[dict[str, str]]:
    if os.name == "nt":
        return []
    try:
        res = subprocess.run(
            ["ps", "-eo", "pid,ppid,args"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except Exception:
        return []
    if res.returncode != 0:
        return []
    hits: list[dict[str, str]] = []
    for line in res.stdout.splitlines()[1:]:
        line_s = line.strip()
        if not line_s:
            continue
        if any(pat in line_s for pat in patterns):
            parts = line_s.split(None, 2)
            hits.append(
                {
                    "pid": parts[0] if len(parts) > 0 else "",
                    "ppid": parts[1] if len(parts) > 1 else "",
                    "cmd": parts[2] if len(parts) > 2 else line_s,
                }
            )
    return hits


def probe_locks_readonly(
    lock_dir: Path,
    lock_names: tuple[str, ...] = LOCK_NAMES,
) -> dict[str, Any]:
    """Non-blocking, read-only flock probe (never creates files or retains locks)."""
    locks_info: dict[str, dict[str, Any]] = {}
    any_locked = False
    for name in lock_names:
        lock_path = lock_dir / name
        exists = lock_path.is_file()
        locked = False
        err_msg: str | None = None
        if exists and fcntl is not None:
            fh = None
            try:
                fh = open(lock_path, "rb")
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                    locked = False
                except OSError as exc:
                    if isinstance(exc, BlockingIOError) or exc.errno in (errno.EACCES, errno.EAGAIN):
                        locked = True
                    else:
                        err_msg = repr(exc)
            except OSError as exc:
                err_msg = repr(exc)
            finally:
                if fh is not None:
                    fh.close()
        if locked:
            any_locked = True
        locks_info[name] = {
            "path": str(lock_path),
            "exists": exists,
            "locked": locked,
            "error": err_msg,
        }
    return {
        "lock_dir": str(lock_dir),
        "lock_dir_exists": lock_dir.is_dir(),
        "flock_supported": fcntl is not None,
        "locks": locks_info,
        "any_locked": any_locked,
        "active_processes": _inspect_active_processes(),
    }


def snapshot_formal_datasets(datasets_root: Path) -> dict[str, Any]:
    """100% read-only snapshot of line counts & SHA256s across all 4 formal datasets."""
    datasets_snap: dict[str, Any] = {}
    for name in FORMAL_DATASETS:
        ds_root = datasets_root / name
        if not ds_root.is_dir():
            datasets_snap[name] = {
                "root": str(ds_root),
                "exists": False,
                "files": {},
            }
            continue
        files_snap: dict[str, Any] = {}
        for rel in SNAPSHOT_REL_FILES:
            p = ds_root / rel
            if not p.is_file():
                files_snap[rel] = {"exists": False, "lines": None, "sha256": None, "bytes": None}
                continue
            entry: dict[str, Any] = {
                "exists": True,
                "sha256": sha256_file(p),
                "bytes": p.stat().st_size,
            }
            if rel.endswith(".jsonl"):
                entry["lines"] = count_nonempty_lines(p)
            else:
                entry["lines"] = None
                try:
                    summ = load_json(p)
                    if isinstance(summ, dict):
                        entry["summary_counts"] = {
                            k: summ.get(k)
                            for k in (
                                "selected_pairs",
                                "total_pairs",
                                "unique_frames",
                                "sft_pairs",
                                "frames_with_geometry",
                                "pairs_with_complete_geometry",
                                "updated_at",
                            )
                            if k in summ
                        }
                except Exception as exc:
                    entry["parse_error"] = repr(exc)
            files_snap[rel] = entry
        datasets_snap[name] = {
            "root": str(ds_root),
            "exists": True,
            "files": files_snap,
        }
    return {
        "schema": "formal_datasets_snapshot_v1",
        "captured_at": now_iso(),
        "datasets_root": str(datasets_root),
        "datasets": datasets_snap,
    }


def _load_formal_index(ds_root: Path) -> dict[str, Any]:
    """Read-only in-memory index of frames, pairs, SHAs, and notes for a formal dataset."""
    if not ds_root.is_dir():
        return {"exists": False}

    frames_p = ds_root / "frames" / "frames.jsonl"
    pairs_p = ds_root / "pairs" / "pairs.jsonl"
    sft_p = ds_root / "pairs" / "sft.jsonl"
    rl_only_p = ds_root / "pairs" / "rl_only.jsonl"
    geo_p = ds_root / "pairs" / "pairs_index_geometry.jsonl"

    frames_rows = load_jsonl(frames_p) if frames_p.is_file() else []
    pairs_rows = load_jsonl(pairs_p) if pairs_p.is_file() else []
    sft_count = count_nonempty_lines(sft_p) if sft_p.is_file() else None
    rl_only_count = count_nonempty_lines(rl_only_p) if rl_only_p.is_file() else None
    geo_count = count_nonempty_lines(geo_p) if geo_p.is_file() else 0

    frame_sha_by_id: dict[str, str] = {}
    frame_clip_by_id: dict[str, str] = {}
    frame_ids_by_sha: dict[str, set[str]] = defaultdict(set)
    notes: set[str] = set()

    for fr in frames_rows:
        fid = str(fr.get("frame_id", ""))
        fsha = str(fr.get("rgb_sha256", ""))
        cid = str(fr.get("clip_id", ""))
        if fid and fsha:
            frame_sha_by_id[fid] = fsha
            frame_ids_by_sha[fsha].add(fid)
        if fid and cid:
            frame_clip_by_id[fid] = cid
        if cid:
            notes.add(cid)

    directed_pair_shas: set[tuple[str, str]] = set()
    unordered_pair_shas: set[tuple[str, str]] = set()
    pair_sha_by_id: dict[str, tuple[str, str] | None] = {}
    unresolved_pairs = 0

    for pr in pairs_rows:
        pid = str(pr.get("pair_id", ""))
        nid = str(pr.get("note_id", ""))
        if nid:
            notes.add(nid)
        sa = pr.get("source_sha256") or frame_sha_by_id.get(str(pr.get("source_frame_id", "")))
        sb = pr.get("target_sha256") or frame_sha_by_id.get(str(pr.get("target_frame_id", "")))
        if sa and sb:
            sa_s, sb_s = str(sa), str(sb)
            directed_pair_shas.add((sa_s, sb_s))
            unordered_pair_shas.add(_unordered_sha_key(sa_s, sb_s))
            if pid:
                pair_sha_by_id[pid] = _unordered_sha_key(sa_s, sb_s)
        else:
            unresolved_pairs += 1
            if pid:
                pair_sha_by_id[pid] = None

    return {
        "exists": True,
        "root": str(ds_root),
        "counts": {
            "frames": len(frames_rows),
            "pairs": len(pairs_rows),
            "sft": sft_count,
            "rl_only": rl_only_count,
            "pairs_index_geometry": geo_count,
        },
        "frame_sha_by_id": frame_sha_by_id,
        "frame_clip_by_id": frame_clip_by_id,
        "frame_ids_by_sha": frame_ids_by_sha,
        "directed_pair_shas": directed_pair_shas,
        "unordered_pair_shas": unordered_pair_shas,
        "pair_sha_by_id": pair_sha_by_id,
        "unresolved_pairs": unresolved_pairs,
        "notes": notes,
    }


def _load_holdout_notes(paths: list[Path] | None) -> dict[str, Any]:
    notes: set[str] = set()
    prefixes: set[str] = set()
    sources: list[dict[str, Any]] = []
    if not paths:
        return {"notes": notes, "prefixes": prefixes, "sources": sources}

    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Holdout notes file not found: {p}")
        before = len(notes)
        if p.suffix.lower() == ".json":
            raw = load_json(p)
            items = raw
            if isinstance(raw, dict):
                items = raw.get("holdout_notes") or raw.get("notes") or raw.get("ids") or []
            for x in items:
                s = str(x).strip()
                if s:
                    notes.add(s)
                    if len(s) >= 8:
                        prefixes.add(s[:8])
        elif p.suffix.lower() == ".jsonl":
            for row in load_jsonl(p):
                for k in ("note_id", "clip_id", "note"):
                    val = row.get(k)
                    if val:
                        s = str(val).strip()
                        notes.add(s)
                        if len(s) >= 8:
                            prefixes.add(s[:8])
                pid = row.get("pair_id")
                if pid and "_" in str(pid):
                    tail = str(pid).split("_")[-1]
                    if len(tail) == 8:
                        prefixes.add(tail)
        else:
            for line in p.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s and not s.startswith("#"):
                    notes.add(s)
                    if len(s) >= 8:
                        prefixes.add(s[:8])
        sources.append({"path": str(p), "sha256": sha256_file(p), "added_notes": len(notes) - before})

    return {"notes": notes, "prefixes": prefixes, "sources": sources}


def check_staged_dataset_integrity(
    root: Path,
    *,
    check_disk_rgb: bool = True,
) -> dict[str, Any]:
    """Validate staged dataset integrity (aligned with sync_xhs_review_20261224.check_dataset_integrity)."""
    errs: list[str] = []
    pairs_path = root / "pairs" / "pairs.jsonl"
    frames_path = root / "frames" / "frames.jsonl"
    if not pairs_path.is_file():
        return {"root": str(root), "pairs": 0, "frames": 0, "errors": [f"missing {pairs_path}"], "ok": False}
    if not frames_path.is_file():
        return {"root": str(root), "pairs": 0, "frames": 0, "errors": [f"missing {frames_path}"], "ok": False}

    pairs = load_jsonl(pairs_path)
    frames = load_jsonl(frames_path)
    pf_list = [r.get("pair_id") for r in pairs]
    ff_list = [r.get("frame_id") for r in frames]
    pf = set(pf_list)
    ff = set(ff_list)
    if len(pf) != len(pairs):
        errs.append(f"duplicate pair_ids in pairs.jsonl ({len(pairs) - len(pf)} duplicates)")
    if len(ff) != len(frames):
        errs.append(f"duplicate frame_ids in frames.jsonl ({len(frames) - len(ff)} duplicates)")

    missing_src_frames = 0
    missing_tgt_frames = 0
    bad_pair_paths = 0
    missing_pair_rgb = 0
    for r in pairs:
        if r.get("source_frame_id") not in ff:
            missing_src_frames += 1
        if r.get("target_frame_id") not in ff:
            missing_tgt_frames += 1
        for k in ("source_rgb_path", "target_rgb_path"):
            p_str = str(r.get(k, ""))
            if not _is_inside_frames_images(p_str, root):
                bad_pair_paths += 1
            elif check_disk_rgb and not Path(p_str).is_file():
                missing_pair_rgb += 1
    if missing_src_frames:
        errs.append(f"pairs referencing missing source_frame_id: {missing_src_frames}")
    if missing_tgt_frames:
        errs.append(f"pairs referencing missing target_frame_id: {missing_tgt_frames}")
    if bad_pair_paths:
        errs.append(f"pair rgb paths outside <root>/frames/images/: {bad_pair_paths}")
    if missing_pair_rgb:
        errs.append(f"pair rgb paths missing on disk: {missing_pair_rgb}")

    empty_sp = 0
    dangling_sp = 0
    bad_frame_paths = 0
    missing_frame_rgb = 0
    for fr in frames:
        sp = fr.get("source_pair_ids")
        if not isinstance(sp, list) or not sp:
            empty_sp += 1
        else:
            for pid in sp:
                if pid not in pf:
                    dangling_sp += 1
        fp_str = str(fr.get("rgb_path", ""))
        if not _is_inside_frames_images(fp_str, root):
            bad_frame_paths += 1
        elif check_disk_rgb and not Path(fp_str).is_file():
            missing_frame_rgb += 1
    if empty_sp:
        errs.append(f"frames with empty source_pair_ids: {empty_sp}")
    if dangling_sp:
        errs.append(f"frames referencing pair_ids not in pairs.jsonl: {dangling_sp}")
    if bad_frame_paths:
        errs.append(f"frame rgb paths outside <root>/frames/images/: {bad_frame_paths}")
    if missing_frame_rgb:
        errs.append(f"frame rgb paths missing on disk: {missing_frame_rgb}")

    rel_path = root / "frames" / "frames_relative.jsonl"
    if rel_path.is_file():
        rel_frames = load_jsonl(rel_path)
        if len(rel_frames) != len(frames):
            errs.append(f"frames_relative count {len(rel_frames)} != frames count {len(frames)}")
        rel_bad_path = 0
        rel_missing = 0
        rel_empty = 0
        rel_dangling = 0
        for fr in rel_frames:
            rp = str(fr.get("rgb_path", ""))
            if Path(rp).is_absolute() or not _is_inside_frames_images(rp, root):
                rel_bad_path += 1
            elif check_disk_rgb and not (root / rp).is_file():
                rel_missing += 1
            sp = fr.get("source_pair_ids")
            if not isinstance(sp, list) or not sp:
                rel_empty += 1
            else:
                for pid in sp:
                    if pid not in pf:
                        rel_dangling += 1
        if rel_bad_path:
            errs.append(f"frames_relative invalid relative paths: {rel_bad_path}")
        if rel_missing:
            errs.append(f"frames_relative missing rgb on disk: {rel_missing}")
        if rel_empty:
            errs.append(f"frames_relative with empty source_pair_ids: {rel_empty}")
        if rel_dangling:
            errs.append(f"frames_relative dangling pair refs: {rel_dangling}")

    sft_path = root / "pairs" / "sft.jsonl"
    rl_only_path = root / "pairs" / "rl_only.jsonl"
    sft_rl_overlap = 0
    if sft_path.is_file() and rl_only_path.is_file():
        sft_rows = load_jsonl(sft_path)
        rl_rows = load_jsonl(rl_only_path)
        if len(sft_rows) + len(rl_rows) != len(pairs):
            errs.append(f"sft ({len(sft_rows)}) + rl_only ({len(rl_rows)}) != pairs ({len(pairs)})")
        s_ids = {r["pair_id"] for r in sft_rows}
        r_ids = {r["pair_id"] for r in rl_rows}
        sft_rl_overlap = len(s_ids & r_ids)
        if sft_rl_overlap:
            errs.append(f"sft and rl_only overlap on {sft_rl_overlap} pair_ids")

        def _pk(row: dict[str, Any]) -> tuple[str, str, str, str]:
            return (
                str(row.get("source_tag", "")),
                str(row.get("pair_id", "")),
                str(row.get("source_frame_id", "")),
                str(row.get("target_frame_id", "")),
            )

        if Counter(_pk(r) for r in (sft_rows + rl_rows)) != Counter(_pk(r) for r in pairs):
            errs.append("sft + rl_only multiset != pairs.jsonl")
    elif sft_path.is_file() != rl_only_path.is_file():
        errs.append("only one of sft.jsonl / rl_only.jsonl exists")

    geo_path = root / "pairs" / "pairs_index_geometry.jsonl"
    geo_count = 0
    if geo_path.is_file():
        geo_rows = load_jsonl(geo_path)
        geo_count = len(geo_rows)
        bad_geo_pid = sum(1 for r in geo_rows if r.get("pair_id") not in pf)
        if bad_geo_pid:
            errs.append(f"pairs_index_geometry has {bad_geo_pid} pair_ids not in pairs.jsonl")
        if check_disk_rgb:
            missing_geo_files = 0
            geo_keys = (
                "rgb",
                "smplx",
                "depth",
                "normal",
                "skeleton",
                "keypoints_json",
                "record_json",
                "part_combined",
                "part_p0",
                "part_p1",
                "owner",
                "depth_combined",
                "depth_p0",
                "depth_p1",
                "normal_combined",
                "normal_p0",
                "normal_p1",
                "skeleton_combined",
                "skeleton_p0",
                "skeleton_p1",
            )
            for r in geo_rows:
                for side in ("source", "target"):
                    info = r.get(side)
                    if not isinstance(info, dict):
                        continue
                    for gk in geo_keys:
                        gp = info.get(gk)
                        if gp and not Path(str(gp)).is_file():
                            missing_geo_files += 1
            if missing_geo_files:
                errs.append(f"pairs_index_geometry references {missing_geo_files} missing files on disk")

    gmiss_path = root / "pairs" / "geometry_missing_frames.jsonl"
    if gmiss_path.is_file():
        gmiss_rows = load_jsonl(gmiss_path)
        bad_gmiss = sum(1 for r in gmiss_rows if r.get("frame_id") not in ff)
        if bad_gmiss:
            errs.append(f"geometry_missing_frames has {bad_gmiss} frame_ids not in frames.jsonl")

    manifest_path = root / "pairs" / "pairs_manifest.json"
    if manifest_path.is_file():
        man = load_json(manifest_path)
        if man.get("total_pairs") != len(pairs):
            errs.append(f"manifest total_pairs {man.get('total_pairs')} != len(pairs) {len(pairs)}")
        if "selected_pairs" in man and man.get("selected_pairs") != len(pairs):
            errs.append(f"manifest selected_pairs {man.get('selected_pairs')} != len(pairs) {len(pairs)}")
        if "unique_frames" in man and man.get("unique_frames") != len(frames):
            errs.append(f"manifest unique_frames {man.get('unique_frames')} != len(frames) {len(frames)}")
        mpairs = man.get("pairs")
        if isinstance(mpairs, list):
            if len(mpairs) != len(pairs) or {x.get("pair_id") for x in mpairs} != pf:
                errs.append("manifest pairs list does not match pairs.jsonl")

    summary_path = root / "pairs" / "summary.json"
    if summary_path.is_file():
        summ = load_json(summary_path)
        if summ.get("selected_pairs") != len(pairs):
            errs.append(f"summary selected_pairs {summ.get('selected_pairs')} != len(pairs) {len(pairs)}")
        if "total_pairs" in summ and summ.get("total_pairs") != len(pairs):
            errs.append(f"summary total_pairs {summ.get('total_pairs')} != len(pairs) {len(pairs)}")
        if summ.get("unique_frames") != len(frames):
            errs.append(f"summary unique_frames {summ.get('unique_frames')} != len(frames) {len(frames)}")

    return {
        "root": str(root),
        "pairs": len(pairs),
        "frames": len(frames),
        "pairs_index_geometry": geo_count,
        "sft_rl_only_overlap_count": sft_rl_overlap,
        "errors": errs,
        "ok": len(errs) == 0,
    }


def _audit_candidate_against_formal(
    *,
    label: str,
    target_dataset_name: str,
    formal_idx: dict[str, Any],
    all_formal_notes: dict[str, set[str]],
    holdout_info: dict[str, Any],
    cand_frames: list[dict[str, Any]],
    cand_pairs: list[dict[str, Any]],
    cand_geo_pids: set[str],
    project_sft_only: bool = False,
) -> dict[str, Any]:
    """Compute exact dedup, collisions, note/holdout overlap, and projected before/after counts."""
    if not formal_idx.get("exists"):
        return {
            "label": label,
            "target_dataset": target_dataset_name,
            "target_exists": False,
            "warning": f"Target formal dataset '{target_dataset_name}' does not exist under datasets-root",
        }

    # Filter pairs if projecting onto an SFT-only target dataset
    eval_pairs = [p for p in cand_pairs if p["is_sft"]] if project_sft_only else list(cand_pairs)
    active_fids = {p["source_frame_id"] for p in eval_pairs} | {p["target_frame_id"] for p in eval_pairs}
    eval_frames = [f for f in cand_frames if f["frame_id"] in active_fids] if project_sft_only else list(cand_frames)

    formal_sha_by_fid: dict[str, str] = formal_idx["frame_sha_by_id"]
    formal_clip_by_fid: dict[str, str] = formal_idx["frame_clip_by_id"]
    formal_fids_by_sha: dict[str, set[str]] = formal_idx["frame_ids_by_sha"]
    formal_directed: set[tuple[str, str]] = formal_idx["directed_pair_shas"]
    formal_unordered: set[tuple[str, str]] = formal_idx["unordered_pair_shas"]
    formal_pair_sha_by_id: dict[str, tuple[str, str] | None] = formal_idx["pair_sha_by_id"]

    # 1. Frame SHA256 overlap & frame_id collision detection
    frame_sha_overlaps: list[dict[str, Any]] = []
    frame_id_collisions: list[dict[str, Any]] = []
    net_new_frame_shas: set[str] = set()
    cand_sha_seen: set[str] = set()

    for fr in eval_frames:
        fid = str(fr["frame_id"])
        fsha = str(fr["rgb_sha256"])
        cid = str(fr.get("clip_id", ""))
        if fid in formal_sha_by_fid and formal_sha_by_fid[fid] != fsha:
            frame_id_collisions.append(
                {
                    "frame_id": fid,
                    "staged_sha256": fsha,
                    "formal_sha256": formal_sha_by_fid[fid],
                    "staged_clip_id": cid,
                    "formal_clip_id": formal_clip_by_fid.get(fid, ""),
                }
            )
        if fsha in formal_fids_by_sha:
            frame_sha_overlaps.append(
                {
                    "staged_frame_id": fid,
                    "rgb_sha256": fsha,
                    "formal_frame_ids": sorted(formal_fids_by_sha[fsha]),
                }
            )
        else:
            net_new_frame_shas.add(fsha)
        cand_sha_seen.add(fsha)

    # 2. Pair deduplication: exact directed, reversed (sha_b, sha_a), unordered, pair_id collisions
    exact_directed_dups: list[str] = []
    reversed_dups: list[str] = []
    unordered_dups: list[str] = []
    pair_id_collisions: list[dict[str, Any]] = []
    net_new_pairs: list[dict[str, Any]] = []
    seen_new_unordered: set[tuple[str, str]] = set()
    internal_unordered_dups: list[str] = []

    for pr in eval_pairs:
        pid = str(pr["pair_id"])
        sa, sb = str(pr["sha_a"]), str(pr["sha_b"])
        ukey = _unordered_sha_key(sa, sb)

        if pid in formal_pair_sha_by_id:
            if formal_pair_sha_by_id[pid] != ukey:
                pair_id_collisions.append(
                    {
                        "pair_id": pid,
                        "staged_unordered_sha": list(ukey),
                        "formal_unordered_sha": list(formal_pair_sha_by_id[pid]) if formal_pair_sha_by_id[pid] else None,
                    }
                )

        if (sa, sb) in formal_directed:
            exact_directed_dups.append(pid)
            unordered_dups.append(pid)
            continue
        if (sb, sa) in formal_directed:
            reversed_dups.append(pid)
            unordered_dups.append(pid)
            continue
        if ukey in formal_unordered:
            unordered_dups.append(pid)
            continue

        if ukey in seen_new_unordered:
            internal_unordered_dups.append(pid)
            continue
        seen_new_unordered.add(ukey)
        net_new_pairs.append(pr)

    # 3. Note-level overlap (existing datasets + holdout notes)
    cand_notes: set[str] = set()
    for fr in eval_frames:
        if fr.get("clip_id"):
            cand_notes.add(str(fr["clip_id"]))
    for pr in eval_pairs:
        for nk in ("note_id", "note_a", "note_b"):
            if pr.get(nk):
                cand_notes.add(str(pr[nk]))

    note_overlap_by_dataset = {
        ds_name: sorted(cand_notes & ds_notes)
        for ds_name, ds_notes in all_formal_notes.items()
    }
    target_note_overlap = note_overlap_by_dataset.get(target_dataset_name, [])

    holdout_notes_set: set[str] = holdout_info["notes"]
    holdout_prefixes_set: set[str] = holdout_info["prefixes"]
    holdout_exact_overlap = sorted(n for n in cand_notes if n in holdout_notes_set)
    holdout_prefix_overlap = sorted(
        n for n in cand_notes if n not in holdout_notes_set and len(n) >= 8 and n[:8] in holdout_prefixes_set
    )
    holdout_hit_set = set(holdout_exact_overlap) | set(holdout_prefix_overlap)
    holdout_affected_pairs = sorted(
        pr["pair_id"]
        for pr in eval_pairs
        if (
            str(pr.get("note_id", "")) in holdout_hit_set
            or str(pr.get("note_a", "")) in holdout_hit_set
            or str(pr.get("note_b", "")) in holdout_hit_set
        )
    )

    # 4. Exact before / net_new / after projected counts
    net_new_sft = sum(1 for pr in net_new_pairs if pr["is_sft"])
    net_new_rl_only = len(net_new_pairs) - net_new_sft
    net_new_geo = sum(1 for pr in net_new_pairs if pr["pair_id"] in cand_geo_pids)

    # Unique new frames actually needed by net_new_pairs
    needed_shas = {pr["sha_a"] for pr in net_new_pairs} | {pr["sha_b"] for pr in net_new_pairs}
    net_new_frames_for_new_pairs = len(needed_shas - set(formal_fids_by_sha.keys()))

    before = dict(formal_idx["counts"])
    net_new_counts = {
        "frames": net_new_frames_for_new_pairs,
        "frames_all_staged_new_sha": len(net_new_frame_shas),
        "pairs": len(net_new_pairs),
        "sft": net_new_sft,
        "rl_only": net_new_rl_only,
        "pairs_index_geometry": net_new_geo,
    }
    after_counts = {
        "frames": before["frames"] + net_new_counts["frames"],
        "pairs": before["pairs"] + net_new_counts["pairs"],
        "sft": (before["sft"] + net_new_counts["sft"]) if before["sft"] is not None else None,
        "rl_only": (before["rl_only"] + net_new_counts["rl_only"]) if before["rl_only"] is not None else None,
        "pairs_index_geometry": before["pairs_index_geometry"] + net_new_counts["pairs_index_geometry"],
    }

    blockers: list[str] = []
    if frame_id_collisions:
        blockers.append(f"{len(frame_id_collisions)} frame_id collision(s) with differing RGB SHA256")
    if pair_id_collisions:
        blockers.append(f"{len(pair_id_collisions)} pair_id collision(s) with differing frame SHAs")
    if holdout_affected_pairs:
        blockers.append(f"{len(holdout_affected_pairs)} pair(s) overlap holdout notes")

    return {
        "label": label,
        "target_dataset": target_dataset_name,
        "target_exists": True,
        "candidate_totals": {
            "frames": len(eval_frames),
            "unique_frame_shas": len(cand_sha_seen),
            "pairs": len(eval_pairs),
            "sft": sum(1 for pr in eval_pairs if pr["is_sft"]),
            "rl_only": sum(1 for pr in eval_pairs if not pr["is_sft"]),
            "pairs_with_geometry": sum(1 for pr in eval_pairs if pr["pair_id"] in cand_geo_pids),
            "notes": len(cand_notes),
        },
        "deduplication": {
            "frame_sha_overlap_count": len(frame_sha_overlaps),
            "frame_sha_overlaps_sample": frame_sha_overlaps[:20],
            "frame_id_collision_count": len(frame_id_collisions),
            "frame_id_collisions": frame_id_collisions,
            "pair_id_collision_count": len(pair_id_collisions),
            "pair_id_collisions": pair_id_collisions,
            "exact_directed_pair_overlap_count": len(exact_directed_dups),
            "reversed_pair_overlap_count": len(reversed_dups),
            "reversed_pair_ids": reversed_dups,
            "unordered_pair_overlap_count": len(unordered_dups),
            "unordered_pair_overlap_ids_sample": unordered_dups[:20],
            "internal_unordered_pair_dup_count": len(internal_unordered_dups),
        },
        "note_overlap": {
            "target_dataset_overlap_count": len(target_note_overlap),
            "target_dataset_overlap_notes_sample": target_note_overlap[:20],
            "all_formal_datasets_overlap_counts": {k: len(v) for k, v in note_overlap_by_dataset.items()},
            "holdout_exact_overlap_notes": holdout_exact_overlap,
            "holdout_prefix8_overlap_notes": holdout_prefix_overlap,
            "holdout_affected_pair_count": len(holdout_affected_pairs),
            "holdout_affected_pair_ids": holdout_affected_pairs,
        },
        "projected_counts": {
            "before": before,
            "net_new": net_new_counts,
            "after": after_counts,
        },
        "blockers": blockers,
        "merge_safe_on_dedup": len(blockers) == 0,
    }


def _load_staged_candidates(staged_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str]]:
    frames_rows = load_jsonl(staged_root / "frames" / "frames.jsonl")
    pairs_rows = load_jsonl(staged_root / "pairs" / "pairs.jsonl")
    geo_p = staged_root / "pairs" / "pairs_index_geometry.jsonl"
    geo_pids = {str(r["pair_id"]) for r in load_jsonl(geo_p)} if geo_p.is_file() else set()

    sft_p = staged_root / "pairs" / "sft.jsonl"
    sft_pids = {str(r["pair_id"]) for r in load_jsonl(sft_p)} if sft_p.is_file() else None

    sha_by_fid = {str(fr["frame_id"]): str(fr["rgb_sha256"]) for fr in frames_rows}
    clip_by_fid = {str(fr["frame_id"]): str(fr.get("clip_id", "")) for fr in frames_rows}

    norm_pairs: list[dict[str, Any]] = []
    for pr in pairs_rows:
        pid = str(pr["pair_id"])
        sf = str(pr["source_frame_id"])
        tf = str(pr["target_frame_id"])
        scr = pr.get("screen") if isinstance(pr.get("screen"), dict) else {}
        sa = sha_by_fid.get(sf) or str(scr.get("sha_a", ""))
        sb = sha_by_fid.get(tf) or str(scr.get("sha_b", ""))
        if not sa or not sb:
            raise ValueError(f"Staged pair {pid} missing frame SHA256 for {sf}/{tf}")
        is_sft = (pid in sft_pids) if sft_pids is not None else bool(pr.get("is_sft", False))
        norm_pairs.append(
            {
                "pair_id": pid,
                "note_id": str(pr.get("note_id", "")),
                "note_a": clip_by_fid.get(sf, str(pr.get("note_id", ""))),
                "note_b": clip_by_fid.get(tf, str(pr.get("note_id", ""))),
                "source_frame_id": sf,
                "target_frame_id": tf,
                "sha_a": sa,
                "sha_b": sb,
                "is_sft": is_sft,
            }
        )
    return frames_rows, norm_pairs, geo_pids


def _load_v12c_reviewed_candidates(
    v12c_reviewed_root: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    base = v12c_reviewed_root / "reviewed" if (v12c_reviewed_root / "reviewed").is_dir() else v12c_reviewed_root
    sft_p = base / "sft" / "pairs_manifest.json"
    rl_p = base / "rl" / "pairs_manifest.json"
    errs: list[str] = []
    if not sft_p.is_file():
        errs.append(f"missing {sft_p}")
    if not rl_p.is_file():
        errs.append(f"missing {rl_p}")
    if errs:
        return {"root": str(base), "ok": False, "errors": errs}, [], []

    sft_man = load_json(sft_p)
    rl_man = load_json(rl_p)
    sft_pairs = sft_man.get("pairs") or []
    rl_pairs = rl_man.get("pairs") or []

    if sft_man.get("visual_review") != "passed_2round":
        errs.append(f"sft manifest visual_review={sft_man.get('visual_review')!r} != 'passed_2round'")
    if rl_man.get("visual_review") != "passed_2round":
        errs.append(f"rl manifest visual_review={rl_man.get('visual_review')!r} != 'passed_2round'")
    if sft_man.get("total_pairs") != len(sft_pairs):
        errs.append(f"sft total_pairs {sft_man.get('total_pairs')} != len {len(sft_pairs)}")
    if rl_man.get("total_pairs") != len(rl_pairs):
        errs.append(f"rl total_pairs {rl_man.get('total_pairs')} != len {len(rl_pairs)}")

    sft_ids = {p["pair_id"] for p in sft_pairs}
    rl_ids = {p["pair_id"] for p in rl_pairs}
    if not sft_ids <= rl_ids:
        errs.append(f"v12c reviewed SFT is not subset of RL ({len(sft_ids - rl_ids)} extra)")

    frames_by_sha: dict[str, dict[str, Any]] = {}
    norm_pairs: list[dict[str, Any]] = []
    seen_ukeys: set[tuple[str, str]] = set()
    for p in rl_pairs:
        pid = str(p["pair_id"])
        sa, sb = str(p["sha_a"]), str(p["sha_b"])
        if sa == sb:
            errs.append(f"self-pair in v12c reviewed RL: {pid}")
        ukey = _unordered_sha_key(sa, sb)
        if ukey in seen_ukeys:
            errs.append(f"duplicate unordered SHA pair in v12c reviewed RL: {pid}")
        seen_ukeys.add(ukey)

        dir_a = str(p.get("dir_a", ""))
        dir_b = str(p.get("dir_b", ""))
        fid_a = Path(str(p.get("src_a") or p.get("src_path_a") or sa[:16])).stem
        fid_b = Path(str(p.get("src_b") or p.get("src_path_b") or sb[:16])).stem
        for fid, fsha, cid in ((fid_a, sa, dir_a), (fid_b, sb, dir_b)):
            if fsha not in frames_by_sha:
                frames_by_sha[fsha] = {
                    "frame_id": fid,
                    "clip_id": cid,
                    "rgb_sha256": fsha,
                }
        norm_pairs.append(
            {
                "pair_id": pid,
                "note_id": dir_a,
                "note_a": dir_a,
                "note_b": dir_b,
                "source_frame_id": frames_by_sha[sa]["frame_id"],
                "target_frame_id": frames_by_sha[sb]["frame_id"],
                "sha_a": sa,
                "sha_b": sb,
                "is_sft": pid in sft_ids,
            }
        )

    integrity = {
        "root": str(base),
        "sft_pairs": len(sft_pairs),
        "rl_pairs": len(rl_pairs),
        "unique_frames": len(frames_by_sha),
        "errors": errs,
        "ok": len(errs) == 0,
    }
    return integrity, list(frames_by_sha.values()), norm_pairs


def dryrun_merge_audit(
    *,
    datasets_root: Path,
    out_dir: Path,
    staged_single: Path | None = None,
    v12c_reviewed: Path | None = None,
    staged_dual: Path | None = None,
    lock_dir: Path = DEFAULT_LOCK_DIR,
    holdout_notes_paths: list[Path] | None = None,
) -> dict[str, Any]:
    if staged_single is None and v12c_reviewed is None and staged_dual is None:
        raise ValueError("Provide at least one of --staged-single, --v12c-reviewed, or --staged-dual")

    out_dir.mkdir(parents=True, exist_ok=True)
    ts_compact = now_compact_ts()

    # 1. Read-only snapshot of all 4 formal datasets
    snap_before = snapshot_formal_datasets(datasets_root)
    snapshot_path = out_dir / f"formal_snapshot_{ts_compact}.json"
    atomic_write_json(snapshot_path, snap_before)

    # 2. Non-blocking read-only lock status check
    lock_status = probe_locks_readonly(lock_dir)

    # 3. Load formal datasets into read-only memory indexes
    formal_indexes = {name: _load_formal_index(datasets_root / name) for name in FORMAL_DATASETS}
    all_formal_notes = {
        name: (idx["notes"] if idx.get("exists") else set())
        for name, idx in formal_indexes.items()
    }
    holdout_info = _load_holdout_notes(holdout_notes_paths)

    integrity_reports: dict[str, Any] = {}
    projections: dict[str, Any] = {}

    # 4. Audit staged single dataset
    if staged_single is not None:
        integ = check_staged_dataset_integrity(staged_single, check_disk_rgb=True)
        integrity_reports["staged_single"] = integ
        if (staged_single / "frames" / "frames.jsonl").is_file() and (staged_single / "pairs" / "pairs.jsonl").is_file():
            s_frames, s_pairs, s_geo_pids = _load_staged_candidates(staged_single)
            projections["staged_single_into_single_rl"] = _audit_candidate_against_formal(
                label="staged_single -> xiaohongshu(single-rl)",
                target_dataset_name="xiaohongshu(single-rl)",
                formal_idx=formal_indexes["xiaohongshu(single-rl)"],
                all_formal_notes=all_formal_notes,
                holdout_info=holdout_info,
                cand_frames=s_frames,
                cand_pairs=s_pairs,
                cand_geo_pids=s_geo_pids,
                project_sft_only=False,
            )
            projections["staged_single_sft_into_single_sft"] = _audit_candidate_against_formal(
                label="staged_single(sft) -> xiaohongshu(single-sft)",
                target_dataset_name="xiaohongshu(single-sft)",
                formal_idx=formal_indexes["xiaohongshu(single-sft)"],
                all_formal_notes=all_formal_notes,
                holdout_info=holdout_info,
                cand_frames=s_frames,
                cand_pairs=s_pairs,
                cand_geo_pids=s_geo_pids,
                project_sft_only=True,
            )

    # 5. Audit V12c reviewed manifests
    if v12c_reviewed is not None:
        v_integ, v_frames, v_pairs = _load_v12c_reviewed_candidates(v12c_reviewed)
        integrity_reports["v12c_reviewed"] = v_integ
        if v_pairs:
            projections["v12c_sft_into_two"] = _audit_candidate_against_formal(
                label="v12c_reviewed(sft) -> xiaohongshu(two)",
                target_dataset_name="xiaohongshu(two)",
                formal_idx=formal_indexes["xiaohongshu(two)"],
                all_formal_notes=all_formal_notes,
                holdout_info=holdout_info,
                cand_frames=v_frames,
                cand_pairs=v_pairs,
                cand_geo_pids=set(),
                project_sft_only=True,
            )
            projections["v12c_rl_into_two_rl"] = _audit_candidate_against_formal(
                label="v12c_reviewed(rl) -> xiaohognshu(two-rl)",
                target_dataset_name="xiaohognshu(two-rl)",
                formal_idx=formal_indexes["xiaohognshu(two-rl)"],
                all_formal_notes=all_formal_notes,
                holdout_info=holdout_info,
                cand_frames=v_frames,
                cand_pairs=v_pairs,
                cand_geo_pids=set(),
                project_sft_only=False,
            )

    # 6. Audit staged dual dataset
    if staged_dual is not None:
        d_integ = check_staged_dataset_integrity(staged_dual, check_disk_rgb=True)
        integrity_reports["staged_dual"] = d_integ
        if (staged_dual / "frames" / "frames.jsonl").is_file() and (staged_dual / "pairs" / "pairs.jsonl").is_file():
            d_frames, d_pairs, d_geo_pids = _load_staged_candidates(staged_dual)
            projections["staged_dual_sft_into_two"] = _audit_candidate_against_formal(
                label="staged_dual(sft) -> xiaohongshu(two)",
                target_dataset_name="xiaohongshu(two)",
                formal_idx=formal_indexes["xiaohongshu(two)"],
                all_formal_notes=all_formal_notes,
                holdout_info=holdout_info,
                cand_frames=d_frames,
                cand_pairs=d_pairs,
                cand_geo_pids=d_geo_pids,
                project_sft_only=True,
            )
            projections["staged_dual_into_two_rl"] = _audit_candidate_against_formal(
                label="staged_dual -> xiaohognshu(two-rl)",
                target_dataset_name="xiaohognshu(two-rl)",
                formal_idx=formal_indexes["xiaohognshu(two-rl)"],
                all_formal_notes=all_formal_notes,
                holdout_info=holdout_info,
                cand_frames=d_frames,
                cand_pairs=d_pairs,
                cand_geo_pids=d_geo_pids,
                project_sft_only=False,
            )

    # 7. Re-verify formal datasets did not change while auditing (read-only guarantee)
    snap_after = snapshot_formal_datasets(datasets_root)
    formal_unchanged = snap_before["datasets"] == snap_after["datasets"]

    all_integrity_ok = all(rep.get("ok", False) for rep in integrity_reports.values())
    all_dedup_safe = all(
        proj.get("merge_safe_on_dedup", True)
        for proj in projections.values()
        if proj.get("target_exists", False)
    )

    report = {
        "schema": "dryrun_merge_audit_report_v1",
        "mode": "read_only_dryrun",
        "audited_at": now_iso(),
        "datasets_root": str(datasets_root),
        "formal_snapshot_path": str(snapshot_path.resolve()),
        "formal_snapshot_sha256": sha256_file(snapshot_path),
        "formal_datasets_unchanged_during_audit": formal_unchanged,
        "lock_status": lock_status,
        "holdout_sources": holdout_info["sources"],
        "holdout_notes_count": len(holdout_info["notes"]),
        "staged_integrity": integrity_reports,
        "projections": projections,
        "overall": {
            "all_staged_integrity_ok": all_integrity_ok,
            "all_dedup_safe": all_dedup_safe,
            "locks_clear": not lock_status["any_locked"],
            "ready_for_authorized_merge": (
                formal_unchanged and all_integrity_ok and all_dedup_safe and not lock_status["any_locked"]
            ),
        },
    }
    report_path = out_dir / "dryrun_merge_report.json"
    atomic_write_json(report_path, report)
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p1 = sub.add_parser("stage-single", help="Stage approved single-person pairs into xhs_rl_v1 layout")
    p1.add_argument("--approved-rl", type=Path, required=True)
    p1.add_argument("--approved-sft", type=Path, required=True)
    p1.add_argument("--out-root", type=Path, required=True)
    p1.add_argument("--source-tag", type=str, default=DEFAULT_SOURCE_TAG)
    p1.add_argument("--link-mode", choices=("copy", "hardlink"), default="copy")

    p2 = sub.add_parser("index-single-geometry", help="Index staged single-person geometry & strict SFT metrics")
    p2.add_argument("--staged-root", type=Path, required=True)
    p2.add_argument("--method", type=str, default="sdpose_opt")

    p3 = sub.add_parser(
        "dryrun-merge-audit",
        help="Read-only snapshot, lock probe, dedup, integrity & projected counts audit",
    )
    p3.add_argument("--staged-single", type=Path, default=None)
    p3.add_argument("--v12c-reviewed", type=Path, default=None)
    p3.add_argument("--staged-dual", type=Path, default=None)
    p3.add_argument("--datasets-root", type=Path, default=DEFAULT_DATASETS_ROOT)
    p3.add_argument("--lock-dir", type=Path, default=DEFAULT_LOCK_DIR)
    p3.add_argument("--holdout-notes", type=Path, action="append", default=None)
    p3.add_argument("--out-dir", type=Path, required=True)

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.command == "stage-single":
        res = stage_single(
            args.approved_rl,
            args.approved_sft,
            args.out_root,
            source_tag=args.source_tag,
            link_mode=args.link_mode,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.command == "index-single-geometry":
        res = index_single_geometry(args.staged_root, method=args.method)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.command == "dryrun-merge-audit":
        res = dryrun_merge_audit(
            datasets_root=args.datasets_root,
            out_dir=args.out_dir,
            staged_single=args.staged_single,
            v12c_reviewed=args.v12c_reviewed,
            staged_dual=args.staged_dual,
            lock_dir=args.lock_dir,
            holdout_notes_paths=args.holdout_notes,
        )
        print(json.dumps(res["overall"], ensure_ascii=False, indent=2))
    else:
        raise ValueError(f"Unknown command: {args.command}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
