"""Read-only frozen input-inventory builder for Xiaohongshu batches (>= 2026-12-25).

Strictly follows each collector's authoritative ledger (`results.jsonl` or `events.jsonl`)
and NEVER blindly walks raw directories, preventing ingestion of retry fragments,
`partial/` leftovers, failed attempts, or `video_excluded` media.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageFile, ImageOps

Image.MAX_IMAGE_PIXELS = 250_000_000
ImageFile.LOAD_TRUNCATED_IMAGES = False

IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".heic", ".avif", ".bmp"})

DEFAULT_DATASETS_ROOT = "/data/shangguanrz/datasets"
FORMAL_DATASET_NAMES = (
    "xiaohongshu(single-rl)",
    "xiaohongshu(single-sft)",
    "xiaohongshu(two)",
    "xiaohognshu(two-rl)",
)

DEFAULT_BATCHES: tuple[dict[str, Any], ...] = (
    {
        "name": "20261225_single154",
        "kind": "xhs_downloader",
        "root": "/data/shangguanrz/xiaohongshu/免登录下载/单人/picv1/单人-20261225-首测154",
        "ledger": "meta/results.jsonl",
        "segment_dir": ".",
    },
    {
        "name": "20261225_single500_p1",
        "kind": "xhs_downloader",
        "root": "/data/shangguanrz/xiaohongshu/免登录下载/单人/单人-20261225-压测500",
        "ledger": "results.jsonl",
        "segment_dir": ".",
    },
    {
        "name": "20261226_opencli_410",
        "kind": "opencli_events",
        "root": "/data/shangguanrz/pic-edit-experiments/one/单人笔记OpenCLI慢速续采-20261226",
        "ledger": "output/events.jsonl",
    },
    {
        "name": "20261227_recheck_beach",
        "kind": "xhs_downloader",
        "root": "/data/shangguanrz/xiaohongshu/免登录下载/单人/海边单人全身写真-间隔120秒复测-20261227-0126",
        "ledger": "results.jsonl",
        "segment_dir": ".",
    },
    {
        "name": "20261227_recheck_roof",
        "kind": "xhs_downloader",
        "root": "/data/shangguanrz/xiaohongshu/免登录下载/单人/天台单人写真-间隔150秒复测-20261227-1414",
        "ledger": "results.jsonl",
        "segment_dir": ".",
    },
    {
        "name": "20261227_single500_p1",
        "kind": "xhs_downloader_multi",
        "root": "/data/shangguanrz/xiaohongshu/免登录下载/单人/单人写真免登录下载500条间隔60至70秒-20261227",
        "segments": [
            (".", "results.jsonl"),
            ("续采-026", "续采-026/results.jsonl"),
        ],
    },
    {
        "name": "20261229_opencli_438_snap",
        "kind": "opencli_events",
        "live_snapshot": True,
        "root": "/data/shangguanrz/pic-edit-experiments/one/单人写真OpenCLI续采438篇间隔60至70秒-20261229",
        "ledger": "output/events.jsonl",
    },
)


@dataclass
class CandidateFile:
    filename: str
    path: Path
    expected_bytes: int | None = None
    expected_sha256: str | None = None


@dataclass
class CandidateNote:
    batch: str
    kind: str
    note_id: str
    keyword: str
    seq: int | None
    expected_total_bytes: int | None
    files: list[CandidateFile]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _as_strict_int(val: Any) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    return None


def _is_safe_name(name: Any) -> bool:
    if not isinstance(name, str) or not name or name in (".", ".."):
        return False
    if "/" in name or "\\" in name or "\x00" in name:
        return False
    return True


def _is_safe_rel_subpath(subpath: Any) -> bool:
    if not isinstance(subpath, str) or not subpath or "\x00" in subpath:
        return False
    p = Path(subpath)
    if p.is_absolute() or ".." in p.parts:
        return False
    return True


def load_batch_config(config_path: Path | None) -> list[dict[str, Any]]:
    if config_path is None:
        return [dict(b) for b in DEFAULT_BATCHES]
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "batches" in raw:
        batches = raw["batches"]
    elif isinstance(raw, list):
        batches = raw
    else:
        raise ValueError(f"Config must be a JSON list or an object with 'batches': {config_path}")
    if not isinstance(batches, list) or not all(isinstance(x, dict) for x in batches):
        raise ValueError(f"Invalid batches list in config: {config_path}")
    return batches


def read_jsonl_ledger(path: Path, live_snapshot: bool = False) -> tuple[list[dict[str, Any]], bool, str]:
    """Read a JSONL ledger safely.

    If `live_snapshot=True`, an incomplete trailing line that fails UTF-8 decoding
    or JSON decoding is ignored cleanly (only on the final non-empty line).
    """
    if not path.is_file():
        raise FileNotFoundError(f"Ledger not found: {path}")
    snapshot_utc = _utc_now_iso()
    raw_bytes = path.read_bytes()
    raw_lines = [line for line in raw_bytes.splitlines() if line.strip()]
    rows: list[dict[str, Any]] = []
    truncated_trailing_line = False
    total = len(raw_lines)
    for idx, line_bytes in enumerate(raw_lines):
        is_last = idx == total - 1
        try:
            text = line_bytes.decode("utf-8")
            obj = json.loads(text)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            if live_snapshot and is_last:
                truncated_trailing_line = True
                break
            raise ValueError(
                f"Malformed JSONL at {path} line {idx + 1}: {type(exc).__name__}: {exc}"
            ) from exc
        if not isinstance(obj, dict):
            if live_snapshot and is_last:
                truncated_trailing_line = True
                break
            raise ValueError(f"Expected JSON object at {path} line {idx + 1}, got {type(obj).__name__}")
        rows.append(obj)
    return rows, truncated_trailing_line, snapshot_utc


def verify_image_file(path: Path) -> dict[str, Any]:
    """Compute SHA256 + byte size and verify decodability + EXIF-transposed dimensions."""
    Image.MAX_IMAGE_PIXELS = 250_000_000
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    try:
        hasher = hashlib.sha256()
        total_bytes = 0
        with path.open("rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                hasher.update(chunk)
                total_bytes += len(chunk)
        sha_hex = hasher.hexdigest()

        with Image.open(path) as im:
            im.verify()

        with Image.open(path) as im:
            im.load()
            transposed = ImageOps.exif_transpose(im)
            try:
                width, height = transposed.size
            finally:
                if transposed is not im:
                    transposed.close()

        if width <= 0 or height <= 0:
            return {"ok": False, "error": f"invalid_dimensions:{width}x{height}"}
        return {
            "ok": True,
            "sha": sha_hex,
            "bytes": total_bytes,
            "width": int(width),
            "height": int(height),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _normalize_xhs_segments(spec: dict[str, Any]) -> list[tuple[str, str]]:
    kind = spec["kind"]
    if kind == "xhs_downloader":
        seg_dir = str(spec.get("segment_dir", "."))
        ledger = str(spec.get("ledger", "results.jsonl"))
        return [(seg_dir, ledger)]
    if kind == "xhs_downloader_multi":
        raw_segments = spec.get("segments")
        if not isinstance(raw_segments, list) or not raw_segments:
            raise ValueError(f"Batch {spec.get('name')} requires non-empty 'segments'")
        out: list[tuple[str, str]] = []
        for entry in raw_segments:
            if isinstance(entry, (list, tuple)) and len(entry) == 2:
                out.append((str(entry[0]), str(entry[1])))
            elif isinstance(entry, dict) and "segment_dir" in entry and "ledger" in entry:
                out.append((str(entry["segment_dir"]), str(entry["ledger"])))
            else:
                raise ValueError(f"Invalid segment spec in batch {spec.get('name')}: {entry!r}")
        return out
    raise ValueError(f"Unsupported xhs segment kind: {kind}")


def _is_xhs_verified_row(row: dict[str, Any]) -> bool:
    if row.get("status") != "verified":
        return False
    if row.get("id_match") is not True:
        return False
    if row.get("complete_album") is not True:
        return False
    if row.get("failure"):
        return False
    corrupt_raw = row.get("images_corrupt")
    try:
        corrupt_val = int(corrupt_raw or 0)
    except (TypeError, ValueError):
        return False
    return corrupt_val == 0


def _collect_xhs_batch(spec: dict[str, Any]) -> tuple[dict[str, Any], list[CandidateNote]]:
    batch_name = str(spec["name"])
    kind = str(spec["kind"])
    root = Path(spec["root"])
    live_snapshot = bool(spec.get("live_snapshot", False))
    segments = _normalize_xhs_segments(spec)

    anomalies: list[dict[str, Any]] = []
    intra_dups: list[dict[str, Any]] = []
    total_rows = 0
    skipped_video = 0
    failed_or_other = 0
    max_seq: int | None = None
    truncated_any = False
    snapshot_utc = _utc_now_iso()

    # Preserve deterministic note order while letting a later verified row in the same
    # batch supersede an earlier verified row for the same note_id.
    accepted_rows: dict[str, tuple[Path, dict[str, Any]]] = {}

    for seg_dir, ledger_rel in segments:
        segment_root = root / seg_dir
        ledger_path = root / ledger_rel
        rows, truncated, snap_ts = read_jsonl_ledger(ledger_path, live_snapshot=live_snapshot)
        snapshot_utc = snap_ts
        truncated_any = truncated_any or truncated
        total_rows += len(rows)

        for row in rows:
            seq = _as_strict_int(row.get("seq"))
            if seq is not None:
                max_seq = seq if max_seq is None else max(max_seq, seq)

            if _is_xhs_verified_row(row):
                note_id = row.get("note_id")
                if not _is_safe_name(note_id):
                    anomalies.append(
                        {
                            "batch": batch_name,
                            "note_id": str(note_id),
                            "reason": "invalid_note_id",
                            "detail": f"Unsafe or missing note_id at seq={seq}",
                        }
                    )
                    continue
                if note_id in accepted_rows:
                    prev_row = accepted_rows[note_id][1]
                    intra_dups.append(
                        {
                            "note_id": note_id,
                            "superseded_seq": _as_strict_int(prev_row.get("seq")),
                            "kept_seq": seq,
                        }
                    )
                    del accepted_rows[note_id]
                accepted_rows[note_id] = (segment_root, row)
            elif row.get("status") == "video_skipped" and not row.get("failure"):
                skipped_video += 1
            else:
                failed_or_other += 1

    candidates: list[CandidateNote] = []
    for note_id, (segment_root, row) in accepted_rows.items():
        seq = _as_strict_int(row.get("seq"))
        folder_name = row.get("folder") or "images"
        if not _is_safe_rel_subpath(folder_name):
            anomalies.append(
                {
                    "batch": batch_name,
                    "note_id": note_id,
                    "reason": "invalid_folder",
                    "detail": f"Unsafe folder value {folder_name!r}",
                }
            )
            continue

        expected_cnt = _as_strict_int(row.get("images_expected"))
        verified_cnt = _as_strict_int(row.get("images_verified"))
        expected_bytes = _as_strict_int(row.get("total_bytes"))

        if (
            expected_cnt is None
            or verified_cnt is None
            or expected_cnt <= 0
            or verified_cnt != expected_cnt
        ):
            anomalies.append(
                {
                    "batch": batch_name,
                    "note_id": note_id,
                    "reason": "ledger_count_mismatch",
                    "detail": (
                        f"images_verified={row.get('images_verified')!r}, "
                        f"images_expected={row.get('images_expected')!r}"
                    ),
                }
            )
            continue

        if expected_bytes is None or expected_bytes <= 0:
            anomalies.append(
                {
                    "batch": batch_name,
                    "note_id": note_id,
                    "reason": "invalid_total_bytes",
                    "detail": f"total_bytes={row.get('total_bytes')!r}",
                }
            )
            continue

        note_dir = segment_root / folder_name / note_id
        if not note_dir.is_dir():
            anomalies.append(
                {
                    "batch": batch_name,
                    "note_id": note_id,
                    "reason": "missing_note_dir",
                    "detail": f"Directory not found: {note_dir}",
                }
            )
            continue

        img_files = sorted(
            (p for p in note_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
            key=lambda p: p.name,
        )
        if len(img_files) != verified_cnt:
            anomalies.append(
                {
                    "batch": batch_name,
                    "note_id": note_id,
                    "reason": "file_count_mismatch",
                    "detail": (
                        f"disk_files={len(img_files)}, images_verified={verified_cnt}, "
                        f"images_expected={expected_cnt}, dir={note_dir}"
                    ),
                }
            )
            continue

        disk_bytes = sum(p.stat().st_size for p in img_files)
        if disk_bytes != expected_bytes:
            anomalies.append(
                {
                    "batch": batch_name,
                    "note_id": note_id,
                    "reason": "total_bytes_mismatch",
                    "detail": f"disk_bytes={disk_bytes}, ledger_total_bytes={expected_bytes}, dir={note_dir}",
                }
            )
            continue

        candidates.append(
            CandidateNote(
                batch=batch_name,
                kind=kind,
                note_id=note_id,
                keyword=str(row.get("keyword") or ""),
                seq=seq,
                expected_total_bytes=expected_bytes,
                files=[CandidateFile(filename=p.name, path=p) for p in img_files],
            )
        )

    stats = {
        "batch": batch_name,
        "kind": kind,
        "root": str(root),
        "live_snapshot": live_snapshot,
        "snapshot_utc": snapshot_utc,
        "truncated_trailing_line": truncated_any,
        "total_rows": total_rows,
        "verified_notes": 0,
        "verified_notes_before_cross_dedup": 0,
        "skipped_video": skipped_video,
        "failed_or_other": failed_or_other,
        "verified_images": 0,
        "total_bytes": 0,
        "max_seq": max_seq,
        "intra_batch_duplicate_notes": intra_dups,
        "cross_batch_duplicate_notes": [],
        "anomalies": anomalies,
    }
    return stats, candidates


def _collect_opencli_batch(spec: dict[str, Any]) -> tuple[dict[str, Any], list[CandidateNote]]:
    batch_name = str(spec["name"])
    kind = str(spec["kind"])
    root = Path(spec["root"])
    ledger_rel = str(spec.get("ledger", "output/events.jsonl"))
    output_dir_rel = str(spec.get("output_dir", "output"))
    live_snapshot = bool(spec.get("live_snapshot", False))

    ledger_path = root / ledger_rel
    rows, truncated, snapshot_utc = read_jsonl_ledger(ledger_path, live_snapshot=live_snapshot)

    anomalies: list[dict[str, Any]] = []
    intra_dups: list[dict[str, Any]] = []
    phase_counts: Counter[str] = Counter()
    skipped_video = 0
    failed_or_other = 0
    max_seq: int | None = None
    current_keyword = ""

    accepted_rows: dict[str, tuple[dict[str, Any], str]] = {}

    for row in rows:
        phase = str(row.get("phase") or "")
        phase_counts[phase] += 1
        seq = _as_strict_int(row.get("seq"))
        if seq is not None:
            max_seq = seq if max_seq is None else max(max_seq, seq)

        if phase in ("started", "continued"):
            current_keyword = ""
        elif phase == "search" and isinstance(row.get("keyword"), str):
            current_keyword = row["keyword"]

        if phase == "accepted" and row.get("status") == "verified":
            nid = row.get("nid")
            if not _is_safe_name(nid):
                anomalies.append(
                    {
                        "batch": batch_name,
                        "note_id": str(nid),
                        "reason": "invalid_note_id",
                        "detail": f"Unsafe or missing nid at seq={seq}",
                    }
                )
                continue
            kw = str(row.get("keyword") or current_keyword or "")
            if nid in accepted_rows:
                prev_row = accepted_rows[nid][0]
                intra_dups.append(
                    {
                        "note_id": nid,
                        "superseded_seq": _as_strict_int(prev_row.get("seq")),
                        "kept_seq": seq,
                        "superseded_attempt": prev_row.get("attempt"),
                        "kept_attempt": row.get("attempt"),
                    }
                )
                del accepted_rows[nid]
            accepted_rows[nid] = (row, kw)
        elif phase == "accepted" and row.get("status") == "video_excluded":
            skipped_video += 1
        else:
            failed_or_other += 1

    output_root = root / output_dir_rel
    candidates: list[CandidateNote] = []

    for nid, (row, kw) in accepted_rows.items():
        seq = _as_strict_int(row.get("seq"))
        attempt = row.get("attempt")
        if not _is_safe_name(attempt):
            anomalies.append(
                {
                    "batch": batch_name,
                    "note_id": nid,
                    "reason": "invalid_attempt",
                    "detail": f"Unsafe or missing attempt={attempt!r} at seq={seq}",
                }
            )
            continue

        files_raw = row.get("files")
        if not isinstance(files_raw, list) or not files_raw:
            anomalies.append(
                {
                    "batch": batch_name,
                    "note_id": nid,
                    "reason": "empty_files_list",
                    "detail": f"Verified opencli row has empty/invalid files at seq={seq}",
                }
            )
            continue

        if "accepted_images" in row:
            acc_cnt = _as_strict_int(row.get("accepted_images"))
            if acc_cnt != len(files_raw):
                anomalies.append(
                    {
                        "batch": batch_name,
                        "note_id": nid,
                        "reason": "accepted_images_count_mismatch",
                        "detail": f"accepted_images={row.get('accepted_images')!r}, len(files)={len(files_raw)}",
                    }
                )
                continue

        note_dir = output_root / attempt / nid
        note_files: list[CandidateFile] = []
        seen_names: set[str] = set()
        note_bad = False

        for entry in files_raw:
            if not isinstance(entry, dict):
                anomalies.append(
                    {
                        "batch": batch_name,
                        "note_id": nid,
                        "reason": "invalid_file_entry",
                        "detail": f"Non-dict file entry in files list at seq={seq}",
                    }
                )
                note_bad = True
                break
            fname = entry.get("name")
            exp_bytes = _as_strict_int(entry.get("bytes"))
            exp_sha = entry.get("sha256")
            if (
                not _is_safe_name(fname)
                or fname in seen_names
                or exp_bytes is None
                or exp_bytes <= 0
                or not isinstance(exp_sha, str)
                or not exp_sha.strip()
            ):
                anomalies.append(
                    {
                        "batch": batch_name,
                        "note_id": nid,
                        "reason": "invalid_file_entry",
                        "detail": f"Malformed file entry {entry!r} at seq={seq}",
                    }
                )
                note_bad = True
                break
            seen_names.add(fname)
            fpath = note_dir / fname
            if not fpath.is_file():
                anomalies.append(
                    {
                        "batch": batch_name,
                        "note_id": nid,
                        "reason": "missing_image_file",
                        "detail": f"Missing file: {fpath}",
                    }
                )
                note_bad = True
                break
            actual_size = fpath.stat().st_size
            if actual_size != exp_bytes:
                anomalies.append(
                    {
                        "batch": batch_name,
                        "note_id": nid,
                        "reason": "file_size_mismatch",
                        "detail": f"file={fpath}, disk_bytes={actual_size}, ledger_bytes={exp_bytes}",
                    }
                )
                note_bad = True
                break
            note_files.append(
                CandidateFile(
                    filename=fname,
                    path=fpath,
                    expected_bytes=exp_bytes,
                    expected_sha256=exp_sha.lower(),
                )
            )

        if note_bad:
            continue

        note_files.sort(key=lambda cf: cf.filename)
        candidates.append(
            CandidateNote(
                batch=batch_name,
                kind=kind,
                note_id=nid,
                keyword=kw,
                seq=seq,
                expected_total_bytes=sum(cf.expected_bytes or 0 for cf in note_files),
                files=note_files,
            )
        )

    stats = {
        "batch": batch_name,
        "kind": kind,
        "root": str(root),
        "live_snapshot": live_snapshot,
        "snapshot_utc": snapshot_utc,
        "truncated_trailing_line": truncated,
        "total_rows": len(rows),
        "verified_notes": 0,
        "verified_notes_before_cross_dedup": 0,
        "skipped_video": skipped_video,
        "failed_or_other": failed_or_other,
        "verified_images": 0,
        "total_bytes": 0,
        "max_seq": max_seq,
        "phase_counts": dict(sorted(phase_counts.items())),
        "intra_batch_duplicate_notes": intra_dups,
        "cross_batch_duplicate_notes": [],
        "anomalies": anomalies,
    }
    return stats, candidates


def scan_formal_datasets(
    datasets_root: Path,
    dataset_names: tuple[str, ...] = FORMAL_DATASET_NAMES,
) -> dict[str, Any]:
    """Scan formal dataset `frames/frames.jsonl` for clip_id and rgb_sha256 sets."""
    clip_ids: set[str] = set()
    shas: set[str] = set()
    per_dataset: list[dict[str, Any]] = []

    for name in dataset_names:
        frames_path = datasets_root / name / "frames" / "frames.jsonl"
        if not frames_path.is_file():
            per_dataset.append(
                {
                    "dataset": name,
                    "frames_path": str(frames_path),
                    "exists": False,
                    "frames_rows": 0,
                    "unique_clips": 0,
                    "unique_shas": 0,
                    "clip_ids_set": set(),
                    "shas_set": set(),
                }
            )
            continue

        ds_clips: set[str] = set()
        ds_shas: set[str] = set()
        row_count = 0
        with frames_path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                text = line.strip()
                if not text:
                    continue
                try:
                    row = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Malformed JSON in formal dataset {frames_path} line {line_no}: {exc}"
                    ) from exc
                row_count += 1
                cid = row.get("clip_id")
                if isinstance(cid, str) and cid:
                    ds_clips.add(cid)
                    clip_ids.add(cid)
                rsha = row.get("rgb_sha256")
                if isinstance(rsha, str) and rsha:
                    rsha_l = rsha.lower()
                    ds_shas.add(rsha_l)
                    shas.add(rsha_l)

        per_dataset.append(
            {
                "dataset": name,
                "frames_path": str(frames_path),
                "exists": True,
                "frames_rows": row_count,
                "unique_clips": len(ds_clips),
                "unique_shas": len(ds_shas),
                "clip_ids_set": ds_clips,
                "shas_set": ds_shas,
            }
        )

    return {
        "datasets_root": str(datasets_root),
        "clip_ids": clip_ids,
        "shas": shas,
        "per_dataset": per_dataset,
    }


def compute_input_sha(images: list[dict[str, Any]]) -> str:
    """Canonical SHA256 of sorted `(rel, sha)` pairs."""
    pairs = sorted((img["rel"], img["sha"]) for img in images)
    payload = json.dumps(pairs, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_inventory(
    batches_cfg: list[dict[str, Any]],
    datasets_root: Path,
    workers: int = 8,
    dataset_names: tuple[str, ...] = FORMAL_DATASET_NAMES,
) -> dict[str, Any]:
    if workers < 1:
        raise ValueError(f"--workers must be >= 1, got {workers}")

    seen_batch_names: set[str] = set()
    batch_records: list[tuple[dict[str, Any], list[CandidateNote]]] = []

    for spec in batches_cfg:
        name = str(spec.get("name") or "")
        if not name or name in seen_batch_names:
            raise ValueError(f"Missing or duplicate batch name: {name!r}")
        seen_batch_names.add(name)
        kind = spec.get("kind")
        if kind in ("xhs_downloader", "xhs_downloader_multi"):
            stats, candidates = _collect_xhs_batch(spec)
        elif kind == "opencli_events":
            stats, candidates = _collect_opencli_batch(spec)
        else:
            raise ValueError(f"Unknown batch kind {kind!r} for batch {name!r}")
        batch_records.append((stats, candidates))

    # Initialize PIL codecs on main thread before spawning worker threads.
    Image.init()

    # Flatten candidate image paths for parallel SHA256 + PIL verification.
    all_paths: list[Path] = []
    note_slices: list[tuple[int, int, int, int]] = []  # (batch_idx, cand_idx, start, end)
    for b_idx, (_, candidates) in enumerate(batch_records):
        for c_idx, cand in enumerate(candidates):
            start = len(all_paths)
            for cf in cand.files:
                all_paths.append(cf.path)
            note_slices.append((b_idx, c_idx, start, len(all_paths)))

    if all_paths:
        if workers == 1:
            verified_results = [verify_image_file(p) for p in all_paths]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                verified_results = list(pool.map(verify_image_file, all_paths))
    else:
        verified_results = []

    # Re-assemble per-note results, enforce byte/SHA/PIL invariants, then cross-batch dedup.
    seen_notes: dict[str, str] = {}
    duplicate_notes: list[dict[str, str]] = []
    images_out: list[dict[str, Any]] = []

    for b_idx, c_idx, start, end in note_slices:
        stats, candidates = batch_records[b_idx]
        cand = candidates[c_idx]
        file_results = verified_results[start:end]

        note_error: dict[str, Any] | None = None
        for cf, res in zip(cand.files, file_results):
            if not res["ok"]:
                note_error = {
                    "batch": cand.batch,
                    "note_id": cand.note_id,
                    "reason": "image_decode_error",
                    "detail": f"file={cf.path}, error={res['error']}",
                }
                break
            if cf.expected_bytes is not None and res["bytes"] != cf.expected_bytes:
                note_error = {
                    "batch": cand.batch,
                    "note_id": cand.note_id,
                    "reason": "file_size_mismatch",
                    "detail": f"file={cf.path}, read_bytes={res['bytes']}, ledger_bytes={cf.expected_bytes}",
                }
                break
            if cf.expected_sha256 is not None and res["sha"].lower() != cf.expected_sha256:
                note_error = {
                    "batch": cand.batch,
                    "note_id": cand.note_id,
                    "reason": "file_sha256_mismatch",
                    "detail": (
                        f"file={cf.path}, actual_sha256={res['sha']}, "
                        f"ledger_sha256={cf.expected_sha256}"
                    ),
                }
                break

        if note_error is None and cand.expected_total_bytes is not None:
            actual_total = sum(res["bytes"] for res in file_results)
            if actual_total != cand.expected_total_bytes:
                note_error = {
                    "batch": cand.batch,
                    "note_id": cand.note_id,
                    "reason": "total_bytes_mismatch",
                    "detail": f"read_total_bytes={actual_total}, ledger_total_bytes={cand.expected_total_bytes}",
                }

        if note_error is not None:
            stats["anomalies"].append(note_error)
            continue

        stats["verified_notes_before_cross_dedup"] += 1

        if cand.note_id in seen_notes:
            stats["cross_batch_duplicate_notes"].append(cand.note_id)
            duplicate_notes.append(
                {
                    "note_id": cand.note_id,
                    "kept_batch": seen_notes[cand.note_id],
                    "skipped_batch": cand.batch,
                }
            )
            continue

        seen_notes[cand.note_id] = cand.batch
        stats["verified_notes"] += 1
        stats["verified_images"] += len(cand.files)
        stats["total_bytes"] += sum(res["bytes"] for res in file_results)

        for cf, res in zip(cand.files, file_results):
            images_out.append(
                {
                    "batch": cand.batch,
                    "note_id": cand.note_id,
                    "filename": cf.filename,
                    "rel": f"{cand.batch}/{cand.note_id}/{cf.filename}",
                    "abs_path": str(cf.path.resolve()),
                    "sha": res["sha"],
                    "width": res["width"],
                    "height": res["height"],
                    "bytes": res["bytes"],
                    "keyword": cand.keyword,
                    "in_formal_dataset": False,
                }
            )

    # Check overlap against formal datasets without dropping any image.
    formal = scan_formal_datasets(datasets_root, dataset_names=dataset_names)
    formal_clips: set[str] = formal["clip_ids"]
    formal_shas: set[str] = formal["shas"]

    overlap_note_ids: set[str] = set()
    overlap_shas: set[str] = set()
    images_in_formal = 0

    for img in images_out:
        note_hit = img["note_id"] in formal_clips
        sha_hit = img["sha"].lower() in formal_shas
        if note_hit:
            overlap_note_ids.add(img["note_id"])
        if sha_hit:
            overlap_shas.add(img["sha"])
        in_formal = note_hit or sha_hit
        img["in_formal_dataset"] = in_formal
        if in_formal:
            images_in_formal += 1

    all_note_ids = {img["note_id"] for img in images_out}
    all_shas = {img["sha"] for img in images_out}

    datasets_summary: list[dict[str, Any]] = []
    for ds in formal["per_dataset"]:
        ds_overlap_notes = sorted(all_note_ids & ds["clip_ids_set"])
        ds_overlap_shas = sorted(all_shas & ds["shas_set"])
        datasets_summary.append(
            {
                "dataset": ds["dataset"],
                "frames_path": ds["frames_path"],
                "exists": ds["exists"],
                "frames_rows": ds["frames_rows"],
                "unique_clips": ds["unique_clips"],
                "unique_shas": ds["unique_shas"],
                "overlap_notes": len(ds_overlap_notes),
                "overlap_shas": len(ds_overlap_shas),
            }
        )

    batches_out = [stats for stats, _ in batch_records]
    total_anomalies = sum(len(b["anomalies"]) for b in batches_out)

    # Sanity invariants
    rels = [img["rel"] for img in images_out]
    if len(set(rels)) != len(rels):
        raise RuntimeError("Internal error: duplicate canonical rel detected")
    if sum(b["verified_images"] for b in batches_out) != len(images_out):
        raise RuntimeError("Internal error: batch verified_images does not sum to total_images")
    if sum(b["verified_notes"] for b in batches_out) != len(all_note_ids):
        raise RuntimeError("Internal error: batch verified_notes does not sum to unique_notes")

    input_sha = compute_input_sha(images_out)

    manifest: dict[str, Any] = {
        "created_utc": _utc_now_iso(),
        "input_sha": input_sha,
        "batches": batches_out,
        "totals": {
            "unique_notes": len(all_note_ids),
            "total_images": len(images_out),
            "unique_image_shas": len(all_shas),
            "total_bytes": sum(img["bytes"] for img in images_out),
            "formal_overlap_notes": len(overlap_note_ids),
            "formal_overlap_shas": len(overlap_shas),
            "images_in_formal_dataset": images_in_formal,
            "cross_batch_duplicate_notes": len(duplicate_notes),
            "anomalies": total_anomalies,
        },
        "duplicate_notes": duplicate_notes,
        "formal_overlap": {
            "datasets_root": formal["datasets_root"],
            "datasets": datasets_summary,
            "overlap_note_ids": sorted(overlap_note_ids),
            "overlap_shas": sorted(overlap_shas),
        },
        "images": images_out,
    }
    return manifest


def save_manifest_exclusive(out_path: Path, manifest: dict[str, Any]) -> None:
    if out_path.exists():
        raise FileExistsError(f"Output manifest already exists (refusing to overwrite): {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with out_path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(payload)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a SHA256-verified frozen input manifest from Xiaohongshu collector ledgers."
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Destination path for manifest.json (refuses to overwrite existing file).",
    )
    parser.add_argument(
        "--datasets-root",
        default=DEFAULT_DATASETS_ROOT,
        type=Path,
        help=f"Root directory containing formal datasets (default: {DEFAULT_DATASETS_ROOT}).",
    )
    parser.add_argument(
        "--config",
        default=None,
        type=Path,
        help="Optional JSON file overriding the default 7-batch registry.",
    )
    parser.add_argument(
        "--workers",
        default=8,
        type=int,
        help="Number of ThreadPoolExecutor workers for SHA256 + PIL verification (default: 8).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"Output manifest already exists (refusing to overwrite): {args.out}")
    batches_cfg = load_batch_config(args.config)
    manifest = build_inventory(
        batches_cfg=batches_cfg,
        datasets_root=args.datasets_root,
        workers=args.workers,
    )
    save_manifest_exclusive(args.out, manifest)

    summary = {
        "out": str(args.out),
        "created_utc": manifest["created_utc"],
        "input_sha": manifest["input_sha"],
        "totals": manifest["totals"],
        "batches": [
            {
                "batch": b["batch"],
                "kind": b["kind"],
                "total_rows": b["total_rows"],
                "verified_notes": b["verified_notes"],
                "skipped_video": b["skipped_video"],
                "failed_or_other": b["failed_or_other"],
                "verified_images": b["verified_images"],
                "max_seq": b["max_seq"],
                "anomalies": len(b["anomalies"]),
                "cross_batch_duplicates": len(b["cross_batch_duplicate_notes"]),
                "truncated_trailing_line": b["truncated_trailing_line"],
            }
            for b in manifest["batches"]
        ],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
