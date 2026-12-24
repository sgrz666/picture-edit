#!/usr/bin/env python3
"""Source cleanup, pending reconciliation, and lock-aware 4-dataset sync (2026-12-24).

Implements Milestone 2 of the 2026-12-24 XHS visual review & sync pipeline:
1. Source cleanup (pic-v12, pic-v11, pic-v5, single-v1 verification) with
   MD5-verified copy-before-delete to `todelete/`.
2. `pending/single-v1` cleanup (24 bad removed, 141 good staged for `single-rl`).
3. `pending/历史配对待核_20261224` + remote queue reconciliation from the
   2,580-pair baseline and 2-round final verdicts (with SHA256+MD5 verified
   frame restoration if any prior-bad pair is overturned to `good`).
4. Lock-aware atomic sync of `xiaohongshu(two)`, `xiaohognshu(two-rl)`,
   `xiaohongshu(single-sft)`, and `xiaohongshu(single-rl)` using non-blocking
   `fcntl.flock(LOCK_EX | LOCK_NB)` probes + active lock acquisition,
   `.bak_20261224_sync` backups, `.tmp_sync` + `os.replace` writes, and full
   `pairs_manifest.json` / `summary.json` recomputation.
"""
from __future__ import annotations

import argparse
import collections
from contextlib import contextmanager
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows local test environment
    fcntl = None  # type: ignore[assignment]


SYNC_BAK_SUFFIX = ".bak_20261224_sync"
STAGE_TAG = "visual_review_20261224"
DEFAULT_LOCK_DIR = Path("/data/shangguanrz/四库入库核验_20261224_1217")
DEFAULT_DATASETS_ROOT = Path("/data/shangguanrz/datasets")
DEFAULT_XHS_ROOT = Path("/data/shangguanrz/xiaohongshu")
DEFAULT_PENDING_VERDICTS = Path("docs/xhs-pair-visual-review-20261224/pending_history_final_verdicts.jsonl")
DEFAULT_BACKLOG_VERDICTS = Path("docs/xhs-pair-visual-review-20261224/backlog_review_verdicts.jsonl")
DEFAULT_SV1_VERDICTS = Path("/data/shangguanrz/review_queue_single_v1_20261223/verdicts.jsonl")
DEFAULT_V11V12_VERDICTS = Path("/data/shangguanrz/xiaohongshu/review_queue_v11v12_20261222/verdicts.jsonl")
DEFAULT_REMOTE_HIST_QUEUE = Path("/data/shangguanrz/review_queue_pending_history_20261224")
DEFAULT_REPORT_OUT = Path("/data/shangguanrz/xhs_review_final_20261222/sync_20261224_report.json")

LOCK_PROCESS_PATTERNS = (
    "run1525.py",
    "single1456.py",
    "03_refine.py",
    "publish_auto1456.py",
)

PIC_V5_REVIEW_NOTE_ID = "6abd04f7000000001b01d557"
PIC_V5_REVIEW_PAIR_IDS = {
    "pair_1826_6abd04f7",
    "pair_2249_6abd04f7",
    "pair_2597_6abd04f7",
}
SINGLE_RL_LEAKED_SV1_BAD = {
    "sv1_pair_512_69f09ab5",
    "sv1_pair_760_6af2c12f",
}
SINGLE_SFT_CONSISTENCY_SV1_BAD = {
    "sv1_pair_512_69f09ab5",
}


# ---------------------------------------------------------------------------
# Low-level File, Hash, Backup & Atomic Write Primitives
# ---------------------------------------------------------------------------

def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp_sync")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp_sync")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: Any, indent: int = 1) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=indent))


def backup_once(path: Path, suffix: str = SYNC_BAK_SUFFIX) -> Path:
    if suffix.startswith("."):
        bak_name = path.name + suffix
    elif suffix.startswith("bak_"):
        bak_name = f"{path.name}.{suffix}"
    else:
        bak_name = f"{path.name}.bak_{suffix}"
    bak = path.with_name(bak_name)
    if not bak.exists() and path.exists():
        shutil.copy2(path, bak)
    return bak


def _relative_files(root: Path) -> list[str]:
    if not root.exists():
        return []
    return sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file()
    )


def safe_backup_and_delete_dir(src: Path, dst: Path, apply: bool) -> str:
    """Copy `src` directory to `dst`, verify file list + per-file MD5, then rmtree(src)."""
    if src.exists():
        if not apply:
            return "would_delete"
        src_files = _relative_files(src)
        dst.mkdir(parents=True, exist_ok=True)
        for rel in src_files:
            s_f = src / rel
            d_f = dst / rel
            d_f.parent.mkdir(parents=True, exist_ok=True)
            if not d_f.exists():
                shutil.copy2(s_f, d_f)
        dst_files = _relative_files(dst)
        if src_files != dst_files:
            return "backup_mismatch"
        for rel in src_files:
            if md5_file(src / rel) != md5_file(dst / rel):
                return "backup_mismatch"
        shutil.rmtree(src)
        return "copied_deleted"

    if dst.exists() and _relative_files(dst):
        return "already_deleted_backup_ok"
    return "src_missing"


def safe_restore_dir_from_backup(backup_dir: Path, dst: Path, apply: bool) -> str:
    """Restore a directory from `todelete/...` leaving backup intact, MD5-verified."""
    if dst.exists() and _relative_files(dst):
        return "already_present"
    if not backup_dir.exists() or not _relative_files(backup_dir):
        return "backup_missing"
    if not apply:
        return "would_restore"
    src_files = _relative_files(backup_dir)
    dst.mkdir(parents=True, exist_ok=True)
    for rel in src_files:
        s_f = backup_dir / rel
        d_f = dst / rel
        d_f.parent.mkdir(parents=True, exist_ok=True)
        if not d_f.exists():
            shutil.copy2(s_f, d_f)
    if _relative_files(dst) != src_files:
        return "restore_mismatch"
    for rel in src_files:
        if md5_file(backup_dir / rel) != md5_file(dst / rel):
            return "restore_mismatch"
    return "restored"


def safe_restore_file_from_backup(
    src_backup: Path,
    dst: Path,
    expected_sha256: str | None,
    apply: bool,
) -> str:
    """Copy a frame RGB back from `todelete/`, verifying MD5 AND expected SHA256."""
    if dst.exists():
        if expected_sha256 and sha256_file(dst) != expected_sha256:
            return "existing_sha256_mismatch"
        return "already_present"
    if not src_backup.exists():
        return "backup_missing"
    if not apply:
        if expected_sha256 and sha256_file(src_backup) != expected_sha256:
            return "backup_sha256_mismatch"
        return "would_restore"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp_restore")
    shutil.copy2(src_backup, tmp)
    if md5_file(src_backup) != md5_file(tmp):
        tmp.unlink(missing_ok=True)
        return "md5_mismatch"
    if expected_sha256 and sha256_file(tmp) != expected_sha256:
        tmp.unlink(missing_ok=True)
        return "sha256_mismatch"
    os.replace(tmp, dst)
    return "restored"


def safe_copy_rgb_to_dataset(
    src_rgb: Path,
    dst_rgb: Path,
    expected_sha256: str | None,
    apply: bool,
) -> str:
    """Copy RGB into `<dataset>/frames/images/...` if missing, verifying SHA256."""
    if dst_rgb.exists():
        if expected_sha256 and sha256_file(dst_rgb) != expected_sha256:
            return "existing_sha256_mismatch"
        return "already_present"
    if not src_rgb.exists():
        return "src_missing"
    want_sha = expected_sha256 or sha256_file(src_rgb)
    if not apply:
        if expected_sha256 and sha256_file(src_rgb) != expected_sha256:
            return "src_sha256_mismatch"
        return "would_copy"
    dst_rgb.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_rgb.with_name(dst_rgb.name + ".tmp_sync_img")
    shutil.copy2(src_rgb, tmp)
    if sha256_file(tmp) != want_sha:
        tmp.unlink(missing_ok=True)
        return "sha256_mismatch"
    os.replace(tmp, dst_rgb)
    return "copied"


# ---------------------------------------------------------------------------
# Pure Index Filtering, Normalization & Integrity Helpers
# ---------------------------------------------------------------------------

def normalize_sv1_pair_id(pid: str) -> str:
    return pid[4:] if pid.startswith("sv1_") else pid


def filter_frames(
    frames: list[dict[str, Any]],
    removed_ids: set[str],
    valid_pair_ids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[str], int]:
    """Drop removed or dangling pair_ids from `source_pair_ids`; drop frames with none left."""
    kept: list[dict[str, Any]] = []
    dropped: list[str] = []
    touched = 0
    for fr in frames:
        sp = fr.get("source_pair_ids")
        if isinstance(sp, list):
            if valid_pair_ids is not None:
                new_sp = [x for x in sp if x not in removed_ids and x in valid_pair_ids]
            else:
                new_sp = [x for x in sp if x not in removed_ids]
            if len(new_sp) != len(sp):
                touched += 1
            if not new_sp:
                dropped.append(str(fr["frame_id"]))
                continue
            fr = dict(fr)
            fr["source_pair_ids"] = new_sp
        kept.append(fr)
    return kept, dropped, touched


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


def check_dataset_integrity(
    root: Path,
    removed_pair_ids: set[str] | None = None,
    check_disk_rgb: bool = True,
) -> dict[str, Any]:
    """Validate dataset schema, frame/pair cross-references, paths, and counts."""
    errs: list[str] = []
    pairs_path = root / "pairs" / "pairs.jsonl"
    frames_path = root / "frames" / "frames.jsonl"
    if not pairs_path.exists():
        return {"root": str(root), "pairs": 0, "frames": 0, "errors": [f"missing {pairs_path}"], "ok": False}
    if not frames_path.exists():
        return {"root": str(root), "pairs": 0, "frames": 0, "errors": [f"missing {frames_path}"], "ok": False}

    pairs = load_jsonl(pairs_path)
    frames = load_jsonl(frames_path)
    pf = {r["pair_id"] for r in pairs}
    ff = {r["frame_id"] for r in frames}

    if removed_pair_ids:
        leaked = pf & removed_pair_ids
        if leaked:
            errs.append(f"removed pair_ids still in pairs.jsonl: {len(leaked)} ({sorted(leaked)[:5]})")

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
            elif check_disk_rgb and not Path(p_str).exists():
                missing_pair_rgb += 1
    if missing_src_frames:
        errs.append(f"pairs referencing missing source_frame_id: {missing_src_frames}")
    if missing_tgt_frames:
        errs.append(f"pairs referencing missing target_frame_id: {missing_tgt_frames}")
    if bad_pair_paths:
        errs.append(f"pair rgb paths outside <root>/frames/images/ (or in pending): {bad_pair_paths}")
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
        elif check_disk_rgb and not Path(fp_str).exists():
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
    if rel_path.exists():
        rel_frames = load_jsonl(rel_path)
        if len(rel_frames) != len(frames):
            errs.append(f"frames_relative count {len(rel_frames)} != frames count {len(frames)}")
        rel_dangling = 0
        rel_empty = 0
        rel_bad_path = 0
        rel_missing = 0
        for fr in rel_frames:
            sp = fr.get("source_pair_ids")
            if not isinstance(sp, list) or not sp:
                rel_empty += 1
            else:
                for pid in sp:
                    if pid not in pf:
                        rel_dangling += 1
            rp = str(fr.get("rgb_path", ""))
            if Path(rp).is_absolute() or not _is_inside_frames_images(rp, root):
                rel_bad_path += 1
            elif check_disk_rgb and not (root / rp).exists():
                rel_missing += 1
        if rel_empty:
            errs.append(f"frames_relative with empty source_pair_ids: {rel_empty}")
        if rel_dangling:
            errs.append(f"frames_relative dangling pair refs: {rel_dangling}")
        if rel_bad_path:
            errs.append(f"frames_relative invalid relative paths: {rel_bad_path}")
        if rel_missing:
            errs.append(f"frames_relative missing rgb on disk: {rel_missing}")

    geo_path = root / "pairs" / "pairs_index_geometry.jsonl"
    if geo_path.exists():
        geo_rows = load_jsonl(geo_path)
        bad_geo_pid = sum(1 for r in geo_rows if r.get("pair_id") not in pf)
        if bad_geo_pid:
            errs.append(f"pairs_index_geometry has {bad_geo_pid} pair_ids not in pairs.jsonl")
        if check_disk_rgb:
            missing_geo_files = 0
            for r in geo_rows:
                for side in ("source", "target"):
                    info = r.get(side)
                    if not isinstance(info, dict):
                        continue
                    for gk in ("rgb", "smplx", "depth", "normal", "skeleton", "keypoints_json"):
                        gp = info.get(gk)
                        if gp and not Path(str(gp)).exists():
                            missing_geo_files += 1
            if missing_geo_files:
                errs.append(f"pairs_index_geometry references {missing_geo_files} missing files")

    gmiss_path = root / "pairs" / "geometry_missing_frames.jsonl"
    if gmiss_path.exists():
        gmiss_rows = load_jsonl(gmiss_path)
        bad_gmiss = sum(1 for r in gmiss_rows if r.get("frame_id") not in ff)
        if bad_gmiss:
            errs.append(f"geometry_missing_frames has {bad_gmiss} frame_ids not in frames.jsonl")

    manifest_path = root / "pairs" / "pairs_manifest.json"
    if manifest_path.exists():
        man = load_json(manifest_path)
        if man.get("total_pairs") != len(pairs):
            errs.append(f"manifest total_pairs {man.get('total_pairs')} != len(pairs) {len(pairs)}")
        if "selected_pairs" in man and man.get("selected_pairs") != len(pairs):
            errs.append(f"manifest selected_pairs {man.get('selected_pairs')} != len(pairs) {len(pairs)}")
        if "unique_frames" in man and man.get("unique_frames") != len(frames):
            errs.append(f"manifest unique_frames {man.get('unique_frames')} != len(frames) {len(frames)}")
        mpairs = man.get("pairs")
        if isinstance(mpairs, list):
            if len(mpairs) != len(pairs):
                errs.append(f"manifest pairs len {len(mpairs)} != len(pairs) {len(pairs)}")
            m_pids = {x.get("pair_id") for x in mpairs}
            if m_pids != pf:
                errs.append(
                    f"manifest pair_ids mismatch (extra={len(m_pids - pf)}, missing={len(pf - m_pids)})"
                )

    summary_path = root / "pairs" / "summary.json"
    if summary_path.exists():
        summ = load_json(summary_path)
        if summ.get("selected_pairs") != len(pairs):
            errs.append(f"summary selected_pairs {summ.get('selected_pairs')} != len(pairs) {len(pairs)}")
        if "total_pairs" in summ and summ.get("total_pairs") != len(pairs):
            errs.append(f"summary total_pairs {summ.get('total_pairs')} != len(pairs) {len(pairs)}")
        if summ.get("unique_frames") != len(frames):
            errs.append(f"summary unique_frames {summ.get('unique_frames')} != len(frames) {len(frames)}")

    sft_rl_only_overlap_count = 0
    sft_path = root / "pairs" / "sft.jsonl"
    rl_only_path = root / "pairs" / "rl_only.jsonl"
    if sft_path.exists() and rl_only_path.exists():
        sft_rows = load_jsonl(sft_path)
        rl_rows = load_jsonl(rl_only_path)
        if len(sft_rows) + len(rl_rows) != len(pairs):
            errs.append(f"sft ({len(sft_rows)}) + rl_only ({len(rl_rows)}) != pairs ({len(pairs)})")
        s_ids = {r["pair_id"] for r in sft_rows}
        r_ids = {r["pair_id"] for r in rl_rows}
        sft_rl_only_overlap_count = len(s_ids & r_ids)

        def _pair_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
            return (
                str(row.get("source_tag", "")),
                str(row.get("pair_id", "")),
                str(row.get("source_frame_id", "")),
                str(row.get("target_frame_id", "")),
            )

        split_counter = collections.Counter(_pair_key(r) for r in (sft_rows + rl_rows))
        pairs_counter = collections.Counter(_pair_key(r) for r in pairs)
        if split_counter != pairs_counter:
            extra_split = sum((split_counter - pairs_counter).values())
            missing_split = sum((pairs_counter - split_counter).values())
            errs.append(
                f"sft + rl_only multiset != pairs.jsonl (extra={extra_split}, missing={missing_split})"
            )

    app_path = root / "pairs" / "single_v1_approved.jsonl"
    if app_path.exists():
        app_rows = load_jsonl(app_path)
        app_extra = {r["pair_id"] for r in app_rows} - pf
        if app_extra:
            errs.append(f"single_v1_approved has {len(app_extra)} pair_ids not in pairs.jsonl")

    if removed_pair_ids:
        pairs_dirs_root = root / "pairs" / "pairs"
        if pairs_dirs_root.is_dir():
            remaining_bad_dirs = sorted(
                pid for pid in removed_pair_ids if (pairs_dirs_root / pid).exists()
            )
            if remaining_bad_dirs:
                errs.append(
                    f"removed pair_ids still exist in pairs/pairs/: {len(remaining_bad_dirs)} ({remaining_bad_dirs[:5]})"
                )

    return {
        "root": str(root),
        "pairs": len(pairs),
        "frames": len(frames),
        "sft_rl_only_overlap_count": sft_rl_only_overlap_count,
        "errors": errs,
        "ok": len(errs) == 0,
    }


# ---------------------------------------------------------------------------
# Lock Probing, Process Inspection, Wait & Active Acquisition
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


def check_lock_status(
    lock_dir: Path,
    lock_names: list[str],
    process_patterns: tuple[str, ...] = LOCK_PROCESS_PATTERNS,
) -> dict[str, Any]:
    """Probe lock state via non-blocking `fcntl.flock(LOCK_EX | LOCK_NB)` + process scan."""
    locks_info: dict[str, dict[str, Any]] = {}
    any_locked = False
    for name in lock_names:
        lock_path = lock_dir / name
        existed = lock_path.exists()
        locked = False
        err_msg: str | None = None
        if fcntl is not None and lock_dir.exists():
            fh = None
            try:
                fh = open(lock_path, "a", encoding="utf-8")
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
            "exists": existed,
            "locked": locked,
            "error": err_msg,
        }
    active_procs = _inspect_active_processes(process_patterns)
    return {
        "lock_dir": str(lock_dir),
        "flock_supported": fcntl is not None,
        "locks": locks_info,
        "any_locked": any_locked,
        "active_processes": active_procs,
    }


def wait_for_locks(
    lock_dir: Path,
    lock_names: list[str],
    timeout_sec: float,
    poll_sec: float = 5.0,
) -> tuple[bool, dict[str, Any]]:
    """Wait until none of `lock_names` are held by `flock`, or timeout expires."""
    deadline = time.monotonic() + max(0.0, float(timeout_sec))
    while True:
        status = check_lock_status(lock_dir, lock_names)
        if not status["any_locked"]:
            return True, status
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False, status
        time.sleep(min(max(0.01, float(poll_sec)), remaining))


@contextmanager
def acquire_dataset_locks(
    lock_dir: Path,
    lock_names: list[str],
    timeout_sec: float,
    poll_sec: float = 5.0,
) -> Iterator[tuple[bool, dict[str, Any]]]:
    """Acquire all `lock_names` with `LOCK_EX | LOCK_NB`, releasing cleanly on exit."""
    if fcntl is None or not lock_names:
        yield True, check_lock_status(lock_dir, lock_names)
        return

    lock_dir.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + max(0.0, float(timeout_sec))
    ordered_names = sorted(set(lock_names))
    held_handles: list[Any] = []

    try:
        while True:
            held_handles = []
            failed = False
            for name in ordered_names:
                lp = lock_dir / name
                fh = open(lp, "a", encoding="utf-8")
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    held_handles.append(fh)
                except OSError as exc:
                    fh.close()
                    if isinstance(exc, BlockingIOError) or exc.errno in (errno.EACCES, errno.EAGAIN):
                        failed = True
                        break
                    raise
            if not failed:
                yield True, {
                    "lock_dir": str(lock_dir),
                    "flock_supported": True,
                    "acquired": ordered_names,
                    "any_locked": False,
                    "active_processes": _inspect_active_processes(),
                }
                return

            for fh in held_handles:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                finally:
                    fh.close()
            held_handles = []

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                status = check_lock_status(lock_dir, ordered_names)
                yield False, status
                return
            time.sleep(min(max(0.01, float(poll_sec)), remaining))
    finally:
        for fh in held_handles:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            fh.close()


# ---------------------------------------------------------------------------
# Verdict Loading & Dataset Manifest / Summary Recomputation
# ---------------------------------------------------------------------------

def load_and_validate_verdicts(path: Path, label: str) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label} verdicts file: {path}")
    rows = load_jsonl(path)
    bad_verdicts = [
        (r.get("sid") or r.get("pair_id"), r.get("verdict"))
        for r in rows
        if r.get("verdict") not in ("good", "bad")
    ]
    if bad_verdicts:
        raise ValueError(
            f"{label} contains {len(bad_verdicts)} non-final verdicts (expected only 'good'/'bad'): {bad_verdicts[:5]}"
        )
    return rows


def _pair_to_manifest_entry(row: dict[str, Any]) -> dict[str, Any]:
    scr = dict(row.get("screen", {}))
    src_rgb = str(row.get("source_rgb_path", ""))
    tgt_rgb = str(row.get("target_rgb_path", ""))
    note = row.get("note_id") or scr.get("note") or ""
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


def recompute_manifest_and_summary(
    dataset_root: Path,
    pairs: list[dict[str, Any]],
    frames: list[dict[str, Any]],
    manifest_orig: dict[str, Any] | None,
    summary_orig: dict[str, Any] | None,
    geo_rows: list[dict[str, Any]] | None,
    geo_missing_rows: list[dict[str, Any]] | None,
    sft_rows: list[dict[str, Any]] | None,
    ts: str,
    audit_key: str | None = None,
    audit_payload: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Recompute `pairs_manifest.json` & `summary.json` from post-sync rows."""
    pair_ids = {r["pair_id"] for r in pairs}
    frame_ids = {r["frame_id"] for r in frames}
    sources = dict(collections.Counter(r.get("source_tag", "") for r in pairs))
    video_pairs = sum(1 for r in pairs if _is_video_pair(r))
    photo_pairs = len(pairs) - video_pairs
    unique_sha = len({fr.get("rgb_sha256") for fr in frames if fr.get("rgb_sha256")})
    notes_with_frames = len({fr.get("clip_id") for fr in frames if fr.get("clip_id")})
    total_notes = len({r.get("note_id") for r in pairs if r.get("note_id")})

    if geo_missing_rows is not None:
        missing_fids = {r["frame_id"] for r in geo_missing_rows if r.get("frame_id") in frame_ids}
        frames_with_geo = len(frames) - len(missing_fids)
    elif geo_rows is not None:
        geo_fids: set[str] = set()
        for gr in geo_rows:
            for side in ("source", "target"):
                if isinstance(gr.get(side), dict) and gr[side].get("frame_id"):
                    geo_fids.add(gr[side]["frame_id"])
        frames_with_geo = len(frame_ids & geo_fids)
    else:
        frames_with_geo = (summary_orig or {}).get("frames_with_geometry", 0)

    pairs_with_geo = (
        len([gr for gr in geo_rows if gr.get("pair_id") in pair_ids])
        if geo_rows is not None
        else (summary_orig or {}).get("pairs_with_complete_geometry", 0)
    )

    if sft_rows is not None:
        sft_count = len(sft_rows)
    elif manifest_orig and manifest_orig.get("sft_pairs") == len(pairs):
        sft_count = len(pairs)
    else:
        sft_count = sum(1 for r in pairs if r.get("is_sft")) if any("is_sft" in r for r in pairs) else len(pairs)

    common_stats: dict[str, Any] = {
        "total_pairs": len(pairs),
        "selected_pairs": len(pairs),
        "unique_frames": len(frames),
        "unique_rgb_sha256": unique_sha,
        "notes_with_frames": notes_with_frames,
        "photo_pairs": photo_pairs,
        "video_pairs": video_pairs,
        "sources": sources,
        "frames_with_geometry": frames_with_geo,
        "pairs_with_complete_geometry": pairs_with_geo,
        "sft_pairs": sft_count,
        "updated_at": ts,
    }

    man_new: dict[str, Any] | None = None
    if manifest_orig is not None:
        man_new = dict(manifest_orig)
        existing_by_pid: dict[str, dict[str, Any]] = {}
        for item in manifest_orig.get("pairs", []):
            pid = item.get("pair_id")
            if pid and pid in pair_ids and pid not in existing_by_pid:
                existing_by_pid[pid] = item
        reconciled_pairs: list[dict[str, Any]] = []
        for row in pairs:
            pid = row["pair_id"]
            if pid in existing_by_pid:
                item = dict(existing_by_pid[pid])
                item["source_rgb_path"] = row.get("source_rgb_path", item.get("source_rgb_path"))
                item["target_rgb_path"] = row.get("target_rgb_path", item.get("target_rgb_path"))
                reconciled_pairs.append(item)
            else:
                reconciled_pairs.append(_pair_to_manifest_entry(row))
        man_new.update(common_stats)
        man_new["total_notes"] = total_notes
        man_new["pairs"] = reconciled_pairs
        if audit_key and audit_payload is not None:
            man_new[audit_key] = audit_payload

    summ_new: dict[str, Any] | None = None
    if summary_orig is not None:
        summ_new = dict(summary_orig)
        summ_new.update(common_stats)
        if "total_notes" in summ_new:
            summ_new["total_notes"] = total_notes
        if audit_key and audit_payload is not None:
            summ_new[audit_key] = audit_payload

    return man_new, summ_new


def _normalize_existing_pending_paths_in_dataset(
    dataset_root: Path,
    pairs: list[dict[str, Any]],
    frames: list[dict[str, Any]],
    rel_frames: list[dict[str, Any]],
    extra_pair_lists: list[list[dict[str, Any]]],
    geo_rows: list[dict[str, Any]] | None,
    apply: bool,
) -> dict[str, Any]:
    """Ensure no rows in a formal dataset point into `pending/`; copy RGBs to `<root>/frames/images/`."""
    frame_sha = {fr["frame_id"]: fr.get("rgb_sha256") for fr in frames}
    copied = 0
    already = 0
    errors: list[str] = []
    rewritten_paths = 0

    def _remap(rgb_str: str, note_id: str, frame_id: str) -> str:
        nonlocal copied, already, rewritten_paths
        if not rgb_str or _is_inside_frames_images(rgb_str, dataset_root):
            return rgb_str
        src_p = Path(rgb_str)
        dst_p = dataset_root / "frames" / "images" / note_id / src_p.name
        st = safe_copy_rgb_to_dataset(src_p, dst_p, frame_sha.get(frame_id), apply=apply)
        if st == "copied":
            copied += 1
        elif st in ("already_present", "would_copy"):
            already += 1
        elif st in ("src_missing", "sha256_mismatch", "existing_sha256_mismatch", "src_sha256_mismatch"):
            errors.append(f"{frame_id}: {st} ({src_p} -> {dst_p})")
            return rgb_str
        rewritten_paths += 1
        return str(dst_p)

    for row in pairs:
        note = str(row.get("note_id", ""))
        row["source_rgb_path"] = _remap(str(row.get("source_rgb_path", "")), note, str(row.get("source_frame_id", "")))
        row["target_rgb_path"] = _remap(str(row.get("target_rgb_path", "")), note, str(row.get("target_frame_id", "")))

    for plist in extra_pair_lists:
        for row in plist:
            note = str(row.get("note_id", ""))
            row["source_rgb_path"] = _remap(str(row.get("source_rgb_path", "")), note, str(row.get("source_frame_id", "")))
            row["target_rgb_path"] = _remap(str(row.get("target_rgb_path", "")), note, str(row.get("target_frame_id", "")))

    for fr in frames:
        note = str(fr.get("clip_id", ""))
        fr["rgb_path"] = _remap(str(fr.get("rgb_path", "")), note, str(fr.get("frame_id", "")))

    for fr in rel_frames:
        note = str(fr.get("clip_id", ""))
        rp = str(fr.get("rgb_path", ""))
        if not rp.startswith("frames/images/"):
            fr["rgb_path"] = f"frames/images/{note}/{Path(rp).name}"

    if geo_rows is not None:
        for gr in geo_rows:
            for side in ("source", "target"):
                info = gr.get(side)
                if isinstance(info, dict) and info.get("rgb"):
                    fid = str(info.get("frame_id", ""))
                    note = fid.rsplit("_", 1)[0] if "_" in fid else Path(str(info["rgb"])).parent.name
                    info["rgb"] = _remap(str(info["rgb"]), note, fid)

    return {
        "copied": copied,
        "already_or_planned": already,
        "rewritten_paths": rewritten_paths,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Source Cleanup (pic-v12, pic-v11, pic-v5, single-v1 check)
# ---------------------------------------------------------------------------

def _sync_source_manifest(
    manifest_path: Path,
    remove_pair_ids: set[str],
    restore_items: list[dict[str, Any]] | None,
    apply: bool,
    ts: str,
    audit_key: str,
) -> dict[str, Any]:
    if not manifest_path.exists():
        return {"manifest": str(manifest_path), "status": "missing"}
    data = load_json(manifest_path)
    orig_pairs = list(data.get("pairs", []))
    before = len(orig_pairs)
    kept = [x for x in orig_pairs if x.get("pair_id") not in remove_pair_ids]
    existing_ids = {x.get("pair_id") for x in kept}
    restored_ids: list[str] = []
    for item in restore_items or []:
        pid = item.get("pair_id")
        if pid and pid not in existing_ids:
            kept.append(item)
            existing_ids.add(pid)
            restored_ids.append(pid)
    removed_count = sum(1 for x in orig_pairs if x.get("pair_id") in remove_pair_ids)
    changed = removed_count > 0 or len(restored_ids) > 0 or data.get("total_pairs") != len(kept)
    if apply and changed:
        bak = backup_once(manifest_path, SYNC_BAK_SUFFIX)
        data["pairs"] = kept
        data["total_pairs"] = len(kept)
        data[audit_key] = {
            "date": ts[:10],
            "updated_at": ts,
            "removed_pair_ids": sorted(remove_pair_ids),
            "restored_pair_ids": sorted(restored_ids),
            "backup": str(bak),
        }
        atomic_write_json(manifest_path, data)
    return {
        "manifest": str(manifest_path),
        "before": before,
        "after": len(kept),
        "removed": removed_count,
        "restored": len(restored_ids),
        "changed": changed,
    }


def _find_pic_v11_backup_manifest_entry(pairs_dir: Path, pair_id: str) -> dict[str, Any] | None:
    for bak_path in sorted(pairs_dir.glob("pairs_manifest.json.bak_*"), reverse=True):
        try:
            data = load_json(bak_path)
        except Exception:
            continue
        for item in data.get("pairs", []):
            if item.get("pair_id") == pair_id:
                return item
    return None


def sync_sources(
    xhs_root: Path,
    backlog_rows: list[dict[str, Any]],
    v11v12_verdicts_path: Path,
    apply: bool,
    ts: str,
) -> dict[str, Any]:
    """Sync source pair directories and manifests for pic-v12, pic-v11, pic-v5, single-v1."""
    raw_root = xhs_root / "raw-picures"
    by_batch: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in backlog_rows:
        sid = str(row.get("sid", ""))
        batch = str(row.get("batch", ""))
        if sid.startswith("v12_") or batch in ("12", "pic-v12", "v12"):
            by_batch["pic-v12"].append(row)
        elif sid.startswith("v11_") or batch in ("11", "pic-v11", "v11"):
            by_batch["pic-v11"].append(row)
        elif sid.startswith("v5_") or batch in ("v5", "pic-v5", "5"):
            by_batch["pic-v5"].append(row)

    out: dict[str, Any] = {}

    # 1) pic-v12
    v12_root = raw_root / "pic-v12"
    v12_ops: list[dict[str, Any]] = []
    v12_rm_by_set: dict[str, set[str]] = collections.defaultdict(set)
    for row in by_batch["pic-v12"]:
        sid = str(row.get("sid", ""))
        set_name = str(row.get("set") or row.get("tier") or ("sft" if "_sft_" in sid else "rl"))
        pid = str(row["pair_id"])
        verdict = row["verdict"]
        if verdict == "bad":
            src = v12_root / "pairs" / set_name / pid
            dst = v12_root / "todelete" / STAGE_TAG / set_name / pid
            st = safe_backup_and_delete_dir(src, dst, apply=apply)
            v12_ops.append({"sid": sid, "set": set_name, "pair_id": pid, "verdict": verdict, "status": st, "src": str(src), "dst": str(dst)})
            if st in ("would_delete", "copied_deleted", "already_deleted_backup_ok"):
                v12_rm_by_set[set_name].add(pid)
        else:
            v12_ops.append({"sid": sid, "set": set_name, "pair_id": pid, "verdict": verdict, "status": "kept_good"})
    v12_manifests = [
        _sync_source_manifest(
            v12_root / "pairs" / s / "pairs_manifest.json",
            rm_ids,
            None,
            apply=apply,
            ts=ts,
            audit_key="deleted_visual_review_20261224",
        )
        for s, rm_ids in sorted(v12_rm_by_set.items())
    ]
    out["pic_v12"] = {"ops": v12_ops, "manifests": v12_manifests}

    # 2) pic-v11
    v11_root = raw_root / "pic-v11"
    v11_ops: list[dict[str, Any]] = []
    v11_restore_by_set: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in by_batch["pic-v11"]:
        sid = str(row.get("sid", ""))
        set_name = str(row.get("set") or row.get("tier") or ("sft" if "_sft_" in sid else "rl"))
        pid = str(row["pair_id"])
        verdict = row["verdict"]
        bak_dir = v11_root / "todelete" / "visual_review_20261222" / "two" / set_name / pid
        dst_dir = v11_root / "pairs" / set_name / pid
        if verdict == "bad":
            bak_ok = bak_dir.exists() and bool(_relative_files(bak_dir))
            v11_ops.append({"sid": sid, "set": set_name, "pair_id": pid, "verdict": verdict, "status": "already_backed_up" if bak_ok else "backup_missing", "backup": str(bak_dir)})
        else:
            st = safe_restore_dir_from_backup(bak_dir, dst_dir, apply=apply)
            entry = _find_pic_v11_backup_manifest_entry(v11_root / "pairs" / set_name, pid)
            if entry is not None:
                v11_restore_by_set[set_name].append(entry)
            else:
                st = f"{st}_no_manifest_entry"
            v11_ops.append({"sid": sid, "set": set_name, "pair_id": pid, "verdict": verdict, "status": st, "src_backup": str(bak_dir), "dst": str(dst_dir)})
    v11_manifests = [
        _sync_source_manifest(
            v11_root / "pairs" / s / "pairs_manifest.json",
            set(),
            items,
            apply=apply,
            ts=ts,
            audit_key="restored_visual_review_20261224",
        )
        for s, items in sorted(v11_restore_by_set.items())
    ]
    out["pic_v11"] = {"ops": v11_ops, "manifests": v11_manifests}

    # Update review_queue_v11v12_20261222/verdicts.jsonl
    v11v12_update = {"path": str(v11v12_verdicts_path), "updated": 0}
    if v11v12_verdicts_path.exists():
        q_rows = load_jsonl(v11v12_verdicts_path)
        by_sid = {r["sid"]: r for r in (by_batch["pic-v12"] + by_batch["pic-v11"]) if r.get("sid")}
        changed_rows = 0
        new_q_rows: list[dict[str, Any]] = []
        for qr in q_rows:
            upd = by_sid.get(qr.get("sid"))
            if upd is not None and qr.get("verdict") != upd["verdict"]:
                qr = dict(qr)
                qr["verdict"] = upd["verdict"]
                if upd.get("reason"):
                    qr["reason"] = upd["reason"]
                qr["reviewer"] = upd.get("reviewer", "agent_visual_round2_20261224")
                changed_rows += 1
            new_q_rows.append(qr)
        remaining_review = sum(1 for qr in new_q_rows if qr.get("verdict") == "review")
        v11v12_update["updated"] = changed_rows
        v11v12_update["remaining_review"] = remaining_review
        if apply and changed_rows > 0:
            backup_once(v11v12_verdicts_path, SYNC_BAK_SUFFIX)
            atomic_write_jsonl(v11v12_verdicts_path, new_q_rows)
    out["v11v12_verdicts_update"] = v11v12_update

    # 3) pic-v5
    v5_root = raw_root / "pic-v5"
    v5_ops: list[dict[str, Any]] = []
    v5_rm_ids: set[str] = set()
    for row in by_batch["pic-v5"]:
        sid = str(row.get("sid", ""))
        pid = str(row["pair_id"])
        verdict = row["verdict"]
        if verdict == "bad":
            src = v5_root / "one" / "pairs-final" / "rl" / pid
            dst = v5_root / "todelete" / STAGE_TAG / "one" / "rl" / pid
            st = safe_backup_and_delete_dir(src, dst, apply=apply)
            v5_ops.append({"sid": sid, "pair_id": pid, "verdict": verdict, "status": st, "src": str(src), "dst": str(dst)})
            if st in ("would_delete", "copied_deleted", "already_deleted_backup_ok"):
                v5_rm_ids.add(pid)
        else:
            v5_ops.append({"sid": sid, "pair_id": pid, "verdict": verdict, "status": "kept_good"})
    v5_manifests = []
    if v5_rm_ids:
        v5_manifests.append(
            _sync_source_manifest(
                v5_root / "one" / "pairs-final" / "rl" / "pairs_manifest.json",
                v5_rm_ids,
                None,
                apply=apply,
                ts=ts,
                audit_key="deleted_visual_review_20261224",
            )
        )
    out["pic_v5"] = {"ops": v5_ops, "manifests": v5_manifests}

    # 4) single-v1 verify-only assertion
    sv1_dir = raw_root / "single-v1" / "pairs" / "clean"
    sv1_check: dict[str, Any] = {"path": str(sv1_dir), "ok": False}
    if sv1_dir.exists() and (sv1_dir / "pairs_manifest.json").exists():
        man = load_json(sv1_dir / "pairs_manifest.json")
        ndirs = sum(1 for x in sv1_dir.iterdir() if x.is_dir() and x.name.startswith(("pair_", "vpair_")))
        total_pairs = man.get("total_pairs")
        nlist = len(man.get("pairs", []))
        sv1_check.update(
            {
                "total_pairs": total_pairs,
                "manifest_pairs": nlist,
                "dirs_on_disk": ndirs,
                "ok": (total_pairs == nlist == ndirs),
            }
        )
    else:
        sv1_check["error"] = "missing clean dir or pairs_manifest.json"
    out["single_v1_source"] = sv1_check
    return out


# ---------------------------------------------------------------------------
# Pending Targets Sync
# ---------------------------------------------------------------------------

def sync_pending_single_v1(
    pending_root: Path,
    sv1_verdicts_path: Path,
    apply: bool,
    ts: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Filter `pending/single-v1` using `sv1_verdicts_path` and return (report, good_pairs, kept_frames)."""
    if not pending_root.exists():
        return {"root": str(pending_root), "status": "missing"}, [], []

    pairs = load_jsonl(pending_root / "pairs" / "pairs.jsonl")
    frames = load_jsonl(pending_root / "frames" / "frames.jsonl")
    rel_p = pending_root / "frames" / "frames_relative.jsonl"
    rel_frames = load_jsonl(rel_p) if rel_p.exists() else []
    summary = load_json(pending_root / "pairs" / "summary.json")

    verdicts = load_and_validate_verdicts(sv1_verdicts_path, "single-v1")
    by_sid = {str(v["sid"]): v for v in verdicts if v.get("sid")}
    by_norm_pid = {normalize_sv1_pair_id(str(v["pair_id"])): v for v in verdicts if v.get("pair_id")}

    good_pairs: list[dict[str, Any]] = []
    bad_ids: set[str] = set()
    unmatched: list[str] = []
    for row in pairs:
        pid = str(row["pair_id"])
        v = by_sid.get(pid) or by_norm_pid.get(normalize_sv1_pair_id(pid))
        if v is None:
            unmatched.append(pid)
            continue
        if v["verdict"] == "bad":
            bad_ids.add(pid)
        else:
            r2 = dict(row)
            r2["review_status"] = "good"
            r2["review_reason"] = str(v.get("reason", ""))
            good_pairs.append(r2)
    if unmatched:
        raise ValueError(f"pending/single-v1 has {len(unmatched)} pairs unmatched in {sv1_verdicts_path}: {unmatched[:5]}")

    valid_sv1_ids = {r["pair_id"] for r in good_pairs}
    kept_frames, dropped_frames, touched_frames = filter_frames(frames, bad_ids, valid_pair_ids=valid_sv1_ids)
    kept_rel, dropped_rel, touched_rel = filter_frames(rel_frames, bad_ids, valid_pair_ids=valid_sv1_ids)

    new_summary = dict(summary)
    new_summary["selected_pairs"] = len(good_pairs)
    new_summary["unique_frames"] = len(kept_frames)
    new_summary["status"] = {"good": len(good_pairs)}
    new_summary["updated_at"] = ts
    new_summary["removed_bad_pairs"] = len(bad_ids)

    if apply and (bad_ids or touched_frames > 0 or touched_rel > 0 or summary.get("selected_pairs") != len(good_pairs)):
        for rel_file in ("pairs/pairs.jsonl", "pairs/summary.json", "frames/frames.jsonl"):
            backup_once(pending_root / rel_file, SYNC_BAK_SUFFIX)
        if rel_p.exists():
            backup_once(rel_p, SYNC_BAK_SUFFIX)
        atomic_write_jsonl(pending_root / "pairs" / "pairs.jsonl", good_pairs)
        atomic_write_jsonl(pending_root / "frames" / "frames.jsonl", kept_frames)
        if rel_p.exists():
            atomic_write_jsonl(rel_p, kept_rel)
        atomic_write_json(pending_root / "pairs" / "summary.json", new_summary)

    rep = {
        "root": str(pending_root),
        "pairs_before": len(pairs),
        "pairs_after": len(good_pairs),
        "bad_removed": len(bad_ids),
        "frames_before": len(frames),
        "frames_after": len(kept_frames),
        "frames_dropped": len(dropped_frames),
        "frames_touched": touched_frames,
        "frames_relative_dropped": len(dropped_rel),
        "bad_pair_ids": sorted(bad_ids),
    }
    return rep, good_pairs, kept_frames


def sync_pending_history(
    pending_root: Path,
    remote_queue_dir: Path,
    xhs_root: Path,
    pending_verdicts: list[dict[str, Any]],
    apply: bool,
    ts: str,
) -> dict[str, Any]:
    """Reconcile `pending/历史配对待核_20261224` from its 2,580 baseline + update remote queue."""
    if not pending_root.exists():
        return {"root": str(pending_root), "status": "missing"}

    pairs_p = pending_root / "pairs" / "pairs.jsonl"
    baseline_p = pending_root / "pairs" / "pairs.jsonl.bak_20261224_visual_review"
    src_pairs_p = baseline_p if baseline_p.exists() else pairs_p
    baseline_pairs = load_jsonl(src_pairs_p)

    frames_p = pending_root / "frames" / "frames.jsonl"
    frames_bak_p = pending_root / "frames" / "frames.jsonl.bak_20261224_visual_review"
    src_frames_p = frames_bak_p if frames_bak_p.exists() else frames_p
    rel_p = pending_root / "frames" / "frames_relative.jsonl"
    rel_bak_p = pending_root / "frames" / "frames_relative.jsonl.bak_20261224_visual_review"
    src_rel_p = rel_bak_p if rel_bak_p.exists() else rel_p
    frames = load_jsonl(src_frames_p)
    rel_frames = load_jsonl(src_rel_p) if src_rel_p.exists() else []
    summary = load_json(pending_root / "pairs" / "summary.json")

    by_pid: dict[str, dict[str, Any]] = {}
    by_sid: dict[str, dict[str, Any]] = {}
    for v in pending_verdicts:
        if v.get("pair_id"):
            by_pid[str(v["pair_id"])] = v
        if v.get("sid"):
            by_sid[str(v["sid"])] = v

    good_pairs: list[dict[str, Any]] = []
    bad_rows: list[dict[str, Any]] = []
    bad_ids: set[str] = set()
    unmatched: list[str] = []
    for row in baseline_pairs:
        pid = str(row["pair_id"])
        v = by_pid.get(pid) or by_sid.get(f"ph_{pid}") or by_sid.get(pid)
        if v is None:
            unmatched.append(pid)
            continue
        if v["verdict"] == "bad":
            bad_ids.add(pid)
            bad_rows.append(dict(v, bad_idx=len(bad_rows)))
        else:
            r2 = dict(row)
            r2["review_status"] = "good"
            r2["review_reason"] = str(v.get("reason", ""))
            good_pairs.append(r2)
    if unmatched:
        raise ValueError(
            f"pending_history baseline has {len(unmatched)} pairs unmatched in pending_verdicts: {unmatched[:5]}"
        )

    valid_hist_ids = {r["pair_id"] for r in good_pairs}
    kept_frames, dropped_frames, touched_frames = filter_frames(frames, bad_ids, valid_pair_ids=valid_hist_ids)
    kept_rel, dropped_rel, _ = filter_frames(rel_frames, bad_ids, valid_pair_ids=valid_hist_ids)

    # Restore any missing good-frame RGBs from todelete/visual_review_pending_20261224
    orphan_todelete = xhs_root / "raw-picures" / "todelete" / "visual_review_pending_20261224"
    restore_ops: list[dict[str, Any]] = []
    restore_errors: list[str] = []
    for fr in kept_frames:
        dst_rgb = Path(str(fr["rgb_path"]))
        if not dst_rgb.exists():
            cand = orphan_todelete / dst_rgb.name
            st = safe_restore_file_from_backup(cand, dst_rgb, fr.get("rgb_sha256"), apply=apply)
            restore_ops.append({"frame_id": fr["frame_id"], "src": str(cand), "dst": str(dst_rgb), "status": st})
            if st in ("backup_missing", "md5_mismatch", "sha256_mismatch", "existing_sha256_mismatch", "backup_sha256_mismatch"):
                restore_errors.append(f"{fr['frame_id']}: {st}")

    if apply and restore_errors:
        raise RuntimeError(f"pending_history frame restoration failed: {restore_errors[:5]}")

    # Check disk presence on good pairs & kept frames
    frames_missing_rgb = sum(
        1 for fr in kept_frames
        if not Path(str(fr["rgb_path"])).exists()
        and (apply or not (orphan_todelete / Path(str(fr["rgb_path"])).name).exists())
    )
    pairs_missing_rgb = sum(
        1 for r in good_pairs
        for k in ("source_rgb_path", "target_rgb_path")
        if not Path(str(r[k])).exists()
        and (apply or not (orphan_todelete / Path(str(r[k])).name).exists())
    )

    new_summary = dict(summary)
    new_summary.update(
        {
            "unique_frames": len(kept_frames),
            "selected_pairs": len(good_pairs),
            "pending_pairs_before_review": len(baseline_pairs),
            "removed_bad_pairs": len(bad_ids),
            "remaining_unverified_pairs": 0,
            "frames_missing_rgb": frames_missing_rgb,
            "pairs_missing_rgb": pairs_missing_rgb,
            "status": {"good": len(good_pairs)},
            "updated_at": ts,
        }
    )

    if apply:
        for rel_file in ("pairs/pairs.jsonl", "pairs/summary.json", "frames/frames.jsonl"):
            backup_once(pending_root / rel_file, SYNC_BAK_SUFFIX)
        if rel_p.exists():
            backup_once(rel_p, SYNC_BAK_SUFFIX)
        atomic_write_jsonl(pairs_p, good_pairs)
        atomic_write_jsonl(frames_p, kept_frames)
        if rel_p.exists():
            atomic_write_jsonl(rel_p, kept_rel)
        atomic_write_json(pending_root / "pairs" / "summary.json", new_summary)

    # Atomically update remote queue directory
    queue_report: dict[str, Any] = {"dir": str(remote_queue_dir), "updated": False}
    if remote_queue_dir.exists():
        bad_notes = len({v.get("note") or v.get("note_id") for v in bad_rows if v.get("note") or v.get("note_id")})
        q_stats = {
            "date": ts[:10],
            "updated_at": ts,
            "baseline_pairs": len(baseline_pairs),
            "queue_pairs": len(pending_verdicts),
            "good": len(good_pairs),
            "bad": len(bad_rows),
            "review": 0,
            "bad_notes": bad_notes,
            "restored_frames": len(restore_ops),
            "method": "2-round full visual review (133 overview + 1 cross + 560px A|B)",
        }
        q_readme = (
            f"# pending/历史配对待核 全量两轮目检与对账（{ts[:10]}）\n\n"
            f"## 目的\n\n"
            f"完成 `pending/历史配对待核_20261224` 全部 **{len(baseline_pairs)}** 对单人 RL 候选的完整两轮目检与索引对账，"
            f"消除首轮遗漏与 `review` 积压。\n\n"
            f"## 关键结论\n\n"
            f"- 最终判定：**{len(good_pairs)} good / {len(bad_rows)} bad / 0 review**（覆盖 {len(baseline_pairs)} 对，"
            f"涉及坏 note {bad_notes} 个）。\n"
            f"- 帧与索引对账：保留有效帧 **{len(kept_frames)}** 帧（剔除孤立坏对帧 {len(dropped_frames)} 条索引、"
            f"恢复误删帧 {len(restore_ops)} 张，原图零删除）。\n"
            f"- 保留于 `pending/` 等待 SDPose/SMPL-X 几何齐备后再入库。\n"
        )
        if apply:
            for fn in ("verdicts.jsonl", "bad_pairs.jsonl", "review_stats.json", "README.md"):
                backup_once(remote_queue_dir / fn, SYNC_BAK_SUFFIX)
            atomic_write_jsonl(remote_queue_dir / "verdicts.jsonl", pending_verdicts)
            atomic_write_jsonl(remote_queue_dir / "bad_pairs.jsonl", bad_rows)
            atomic_write_json(remote_queue_dir / "review_stats.json", q_stats)
            atomic_write_text(remote_queue_dir / "README.md", q_readme)
            queue_report["updated"] = True
        queue_report["stats"] = q_stats

    return {
        "root": str(pending_root),
        "baseline_source": str(src_pairs_p),
        "baseline_pairs": len(baseline_pairs),
        "pairs_after": len(good_pairs),
        "bad_removed": len(bad_ids),
        "frames_before": len(frames),
        "frames_after": len(kept_frames),
        "frames_dropped": len(dropped_frames),
        "frames_touched": touched_frames,
        "frames_relative_dropped": len(dropped_rel),
        "restored_frames": restore_ops,
        "frames_missing_rgb": frames_missing_rgb,
        "pairs_missing_rgb": pairs_missing_rgb,
        "remote_queue": queue_report,
    }


# ---------------------------------------------------------------------------
# Formal Dataset Sync Targets (T, U, F, S)
# ---------------------------------------------------------------------------

def _apply_pair_removals_to_dataset(
    dataset_root: Path,
    rm_ids: set[str],
    apply: bool,
    ts: str,
    audit_key: str,
    audit_reason: str,
    delete_pair_dirs: bool = False,
    extra_jsonl_names: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Filter `rm_ids` from a formal dataset atomically (pairs written before frames)."""
    pairs = load_jsonl(dataset_root / "pairs" / "pairs.jsonl")
    rm_rows = [r for r in pairs if r["pair_id"] in rm_ids]
    keep_pairs = [r for r in pairs if r["pair_id"] not in rm_ids]
    valid_pair_ids = {r["pair_id"] for r in keep_pairs}

    frames_p = dataset_root / "frames" / "frames.jsonl"
    frames = load_jsonl(frames_p)
    keep_frames, dropped_frames, touched_frames = filter_frames(frames, rm_ids, valid_pair_ids=valid_pair_ids)
    keep_frame_ids = {fr["frame_id"] for fr in keep_frames}

    rel_p = dataset_root / "frames" / "frames_relative.jsonl"
    rel_frames = load_jsonl(rel_p) if rel_p.exists() else []
    keep_rel, dropped_rel, touched_rel = filter_frames(rel_frames, rm_ids, valid_pair_ids=valid_pair_ids)

    geo_p = dataset_root / "pairs" / "pairs_index_geometry.jsonl"
    geo_rows = load_jsonl(geo_p) if geo_p.exists() else None
    keep_geo = [r for r in geo_rows if r["pair_id"] not in rm_ids] if geo_rows is not None else None

    gmiss_p = dataset_root / "pairs" / "geometry_missing_frames.jsonl"
    gmiss_rows = load_jsonl(gmiss_p) if gmiss_p.exists() else None
    keep_gmiss = [r for r in gmiss_rows if r["frame_id"] in keep_frame_ids] if gmiss_rows is not None else None

    extras: dict[str, tuple[Path, list[dict[str, Any]], list[dict[str, Any]]]] = {}
    for name in extra_jsonl_names:
        ep = dataset_root / "pairs" / name
        if ep.exists():
            orig = load_jsonl(ep)
            filt = [r for r in orig if r["pair_id"] not in rm_ids]
            extras[name] = (ep, orig, filt)

    man_p = dataset_root / "pairs" / "pairs_manifest.json"
    man_orig = load_json(man_p) if man_p.exists() else None
    summ_p = dataset_root / "pairs" / "summary.json"
    summ_orig = load_json(summ_p) if summ_p.exists() else None

    # Handle pairs/pairs/<pair_id>/ deletion for two / single-sft
    dir_ops: list[dict[str, Any]] = []
    if delete_pair_dirs:
        pairs_dir_root = dataset_root / "pairs" / "pairs"
        for pid in sorted(rm_ids):
            src_d = pairs_dir_root / pid
            dst_d = dataset_root / "todelete" / STAGE_TAG / pid
            if src_d.exists() or dst_d.exists():
                st = safe_backup_and_delete_dir(src_d, dst_d, apply=apply)
                dir_ops.append({"pair_id": pid, "src": str(src_d), "dst": str(dst_d), "status": st})
                if apply and st == "backup_mismatch":
                    raise RuntimeError(f"Backup MD5 mismatch for {src_d} -> {dst_d}")

    sft_rows = extras["sft.jsonl"][2] if "sft.jsonl" in extras else None
    audit_payload = {
        "date": ts[:10],
        "updated_at": ts,
        "removed": len(rm_rows),
        "by_tag": dict(collections.Counter(r.get("source_tag", "") for r in rm_rows)),
        "pair_ids": sorted(rm_ids),
        "dropped_frames": len(dropped_frames),
        "reason": audit_reason,
    }
    man_new, summ_new = recompute_manifest_and_summary(
        dataset_root,
        keep_pairs,
        keep_frames,
        man_orig,
        summ_orig,
        keep_geo,
        keep_gmiss,
        sft_rows,
        ts=ts,
        audit_key=audit_key,
        audit_payload=audit_payload,
    )

    needs_write = (
        len(rm_rows) > 0
        or len(dropped_frames) > 0
        or touched_frames > 0
        or len(dropped_rel) > 0
        or touched_rel > 0
        or (geo_rows is not None and len(geo_rows) != len(keep_geo))
        or (gmiss_rows is not None and len(gmiss_rows) != len(keep_gmiss))
        or any(len(orig) != len(filt) for _, orig, filt in extras.values())
        or (man_orig is not None and man_orig.get("total_pairs") != len(keep_pairs))
        or (summ_orig is not None and (summ_orig.get("selected_pairs") != len(keep_pairs) or summ_orig.get("unique_frames") != len(keep_frames)))
    )

    if apply and needs_write:
        # Backups first
        for p in [dataset_root / "pairs" / "pairs.jsonl", frames_p]:
            backup_once(p, SYNC_BAK_SUFFIX)
        for opt_p in [rel_p, geo_p, gmiss_p, man_p, summ_p]:
            if opt_p.exists():
                backup_once(opt_p, SYNC_BAK_SUFFIX)
        for _, (ep, _, _) in extras.items():
            backup_once(ep, SYNC_BAK_SUFFIX)

        # Write pairs + geometry index + split files BEFORE frames
        atomic_write_jsonl(dataset_root / "pairs" / "pairs.jsonl", keep_pairs)
        if keep_geo is not None:
            atomic_write_jsonl(geo_p, keep_geo)
        for _, (ep, _, filt) in extras.items():
            atomic_write_jsonl(ep, filt)
        atomic_write_jsonl(frames_p, keep_frames)
        if rel_p.exists():
            atomic_write_jsonl(rel_p, keep_rel)
        if keep_gmiss is not None:
            atomic_write_jsonl(gmiss_p, keep_gmiss)
        if man_new is not None:
            atomic_write_json(man_p, man_new)
        if summ_new is not None:
            atomic_write_json(summ_p, summ_new)

    return {
        "root": str(dataset_root),
        "status": "applied" if (apply and needs_write) else ("noop" if apply else "dry_run"),
        "removed": len(rm_rows),
        "by_tag": dict(collections.Counter(r.get("source_tag", "") for r in rm_rows)),
        "removed_pair_ids": sorted(r["pair_id"] for r in rm_rows),
        "pairs_before": len(pairs),
        "pairs_after": len(keep_pairs),
        "frames_before": len(frames),
        "frames_after": len(keep_frames),
        "frames_dropped": len(dropped_frames),
        "frames_touched": touched_frames,
        "frames_relative_dropped": len(dropped_rel),
        "geo_before": len(geo_rows) if geo_rows is not None else None,
        "geo_after": len(keep_geo) if keep_geo is not None else None,
        "extra_files": {
            name: {"before": len(orig), "after": len(filt)}
            for name, (_, orig, filt) in extras.items()
        },
        "dir_ops": dir_ops,
    }


def sync_two(
    datasets_root: Path,
    v12_bad_ids: set[str],
    lock_dir: Path,
    lock_timeout: float,
    lock_poll: float,
    apply: bool,
    ts: str,
) -> dict[str, Any]:
    """Sync `xiaohongshu(two)` (`T`) under `dual.lock` + `geometry_write.lock`."""
    t_root = datasets_root / "xiaohongshu(two)"
    u_sft_p = datasets_root / "xiaohognshu(two-rl)" / "pairs" / "sft.jsonl"
    if not t_root.exists():
        return {"root": str(t_root), "status": "missing"}

    t_pairs = load_jsonl(t_root / "pairs" / "pairs.jsonl")
    u_sft_pids = {r["pair_id"] for r in load_jsonl(u_sft_p)} if u_sft_p.exists() else set()

    rm_ids: set[str] = set()
    for r in t_pairs:
        pid = str(r["pair_id"])
        tag = str(r.get("source_tag", ""))
        if tag == "author8_video_sft" and u_sft_p.exists() and pid not in u_sft_pids:
            rm_ids.add(pid)
        elif tag == "picv12" and (pid in v12_bad_ids or (pid.startswith("picv12_") and pid[len("picv12_"):] in v12_bad_ids)):
            rm_ids.add(pid)

    if not apply:
        rep = _apply_pair_removals_to_dataset(
            t_root,
            rm_ids,
            apply=False,
            ts=ts,
            audit_key="deleted_visual_review_20261224",
            audit_reason="2026-12-24 同步 author8_video_sft 与 pic-v12 判坏对",
            delete_pair_dirs=True,
        )
        rep["lock_probe"] = check_lock_status(lock_dir, ["dual.lock", "geometry_write.lock"])
        return rep

    with acquire_dataset_locks(lock_dir, ["dual.lock", "geometry_write.lock"], lock_timeout, lock_poll) as (ok, lock_info):
        if not ok:
            staged = _apply_pair_removals_to_dataset(
                t_root, rm_ids, apply=False, ts=ts,
                audit_key="deleted_visual_review_20261224",
                audit_reason="staged", delete_pair_dirs=True,
            )
            return {
                "root": str(t_root),
                "status": "paused_on_lock",
                "lock_status": lock_info,
                "staged_plan": staged,
            }
        rep = _apply_pair_removals_to_dataset(
            t_root,
            rm_ids,
            apply=True,
            ts=ts,
            audit_key="deleted_visual_review_20261224",
            audit_reason="2026-12-24 同步 author8_video_sft 与 pic-v12 判坏对",
            delete_pair_dirs=True,
        )
        rep["lock_status"] = lock_info
        return rep


def sync_two_rl(
    datasets_root: Path,
    v12_bad_ids: set[str],
    v11_bad_ids: set[str],
    lock_dir: Path,
    lock_timeout: float,
    lock_poll: float,
    apply: bool,
    ts: str,
) -> dict[str, Any]:
    """Sync `xiaohognshu(two-rl)` (`U`) under `dual.lock` + `geometry_write.lock`."""
    u_root = datasets_root / "xiaohognshu(two-rl)"
    if not u_root.exists():
        return {"root": str(u_root), "status": "missing"}

    u_pairs = load_jsonl(u_root / "pairs" / "pairs.jsonl")
    rm_ids: set[str] = set()
    leaked_v11: list[str] = []
    for r in u_pairs:
        pid = str(r["pair_id"])
        tag = str(r.get("source_tag", ""))
        if tag == "picv12":
            core = pid[len("picv12_"):] if pid.startswith("picv12_") else pid
            if pid in v12_bad_ids or core in v12_bad_ids:
                rm_ids.add(pid)
        elif tag == "picv11":
            core = pid[len("picv11_"):] if pid.startswith("picv11_") else pid
            if pid in v11_bad_ids or core in v11_bad_ids:
                leaked_v11.append(pid)

    if leaked_v11:
        raise ValueError(f"two-rl unexpectedly contains pic-v11 bad/review pairs: {leaked_v11}")

    extra_names = ("sft.jsonl", "rl_only.jsonl", "added_20261224.jsonl")
    if not apply:
        rep = _apply_pair_removals_to_dataset(
            u_root,
            rm_ids,
            apply=False,
            ts=ts,
            audit_key="deleted_visual_review_20261224",
            audit_reason="2026-12-24 同步 pic-v12 高清复核判坏对",
            delete_pair_dirs=False,
            extra_jsonl_names=extra_names,
        )
        rep["picv11_bad_assert_zero"] = True
        rep["lock_probe"] = check_lock_status(lock_dir, ["dual.lock", "geometry_write.lock"])
        return rep

    with acquire_dataset_locks(lock_dir, ["dual.lock", "geometry_write.lock"], lock_timeout, lock_poll) as (ok, lock_info):
        if not ok:
            staged = _apply_pair_removals_to_dataset(
                u_root, rm_ids, apply=False, ts=ts,
                audit_key="deleted_visual_review_20261224",
                audit_reason="staged", delete_pair_dirs=False, extra_jsonl_names=extra_names,
            )
            return {
                "root": str(u_root),
                "status": "paused_on_lock",
                "lock_status": lock_info,
                "staged_plan": staged,
            }
        rep = _apply_pair_removals_to_dataset(
            u_root,
            rm_ids,
            apply=True,
            ts=ts,
            audit_key="deleted_visual_review_20261224",
            audit_reason="2026-12-24 同步 pic-v12 高清复核判坏对",
            delete_pair_dirs=False,
            extra_jsonl_names=extra_names,
        )
        rep["picv11_bad_assert_zero"] = True
        rep["lock_status"] = lock_info
        return rep


def sync_single_sft(
    datasets_root: Path,
    v5_bad_ids: set[str],
    lock_dir: Path,
    lock_timeout: float,
    lock_poll: float,
    apply: bool,
    ts: str,
) -> dict[str, Any]:
    """Sync `xiaohongshu(single-sft)` (`F`) under `single.lock` + `geometry_write.lock`."""
    f_root = datasets_root / "xiaohongshu(single-sft)"
    s_sft_p = datasets_root / "xiaohongshu(single-rl)" / "pairs" / "sft.jsonl"
    if not f_root.exists():
        return {"root": str(f_root), "status": "missing"}

    f_pairs = load_jsonl(f_root / "pairs" / "pairs.jsonl")
    s_sft_pids = {r["pair_id"] for r in load_jsonl(s_sft_p)} if s_sft_p.exists() else set()

    rm_ids: set[str] = set()
    for r in f_pairs:
        pid = str(r["pair_id"])
        tag = str(r.get("source_tag", ""))
        note = str(r.get("note_id", ""))
        if tag in ("author2", "picv3", "sft_single") and s_sft_p.exists() and pid not in s_sft_pids:
            rm_ids.add(pid)
        elif pid in SINGLE_SFT_CONSISTENCY_SV1_BAD:
            rm_ids.add(pid)
        elif pid in v5_bad_ids and note == PIC_V5_REVIEW_NOTE_ID:
            rm_ids.add(pid)

    extra_names = ("strict_metrics.jsonl",)
    if not apply:
        rep = _apply_pair_removals_to_dataset(
            f_root,
            rm_ids,
            apply=False,
            ts=ts,
            audit_key="deleted_visual_review_20261224",
            audit_reason="2026-12-24 同步 author2/picv3/sft_single/sv1/picv5 判坏对",
            delete_pair_dirs=True,
            extra_jsonl_names=extra_names,
        )
        rep["lock_probe"] = check_lock_status(lock_dir, ["single.lock", "geometry_write.lock"])
        return rep

    with acquire_dataset_locks(lock_dir, ["single.lock", "geometry_write.lock"], lock_timeout, lock_poll) as (ok, lock_info):
        if not ok:
            staged = _apply_pair_removals_to_dataset(
                f_root, rm_ids, apply=False, ts=ts,
                audit_key="deleted_visual_review_20261224",
                audit_reason="staged", delete_pair_dirs=True, extra_jsonl_names=extra_names,
            )
            return {
                "root": str(f_root),
                "status": "paused_on_lock",
                "lock_status": lock_info,
                "staged_plan": staged,
            }
        rep = _apply_pair_removals_to_dataset(
            f_root,
            rm_ids,
            apply=True,
            ts=ts,
            audit_key="deleted_visual_review_20261224",
            audit_reason="2026-12-24 同步 author2/picv3/sft_single/sv1/picv5 判坏对",
            delete_pair_dirs=True,
            extra_jsonl_names=extra_names,
        )
        rep["lock_status"] = lock_info
        return rep


def _compute_single_rl_plan(
    s_root: Path,
    v5_bad_ids: set[str],
    promoted_good_pairs: list[dict[str, Any]],
    promoted_frames: list[dict[str, Any]],
    apply: bool,
    ts: str,
) -> dict[str, Any]:
    pairs_p = s_root / "pairs" / "pairs.jsonl"
    sft_p = s_root / "pairs" / "sft.jsonl"
    rl_only_p = s_root / "pairs" / "rl_only.jsonl"
    added_p = s_root / "pairs" / "added_20261224.jsonl"
    approved_p = s_root / "pairs" / "single_v1_approved.jsonl"
    geo_p = s_root / "pairs" / "pairs_index_geometry.jsonl"
    gmiss_p = s_root / "pairs" / "geometry_missing_frames.jsonl"
    frames_p = s_root / "frames" / "frames.jsonl"
    rel_p = s_root / "frames" / "frames_relative.jsonl"
    man_p = s_root / "pairs" / "pairs_manifest.json"
    summ_p = s_root / "pairs" / "summary.json"

    s_pairs = load_jsonl(pairs_p)
    s_sft = load_jsonl(sft_p) if sft_p.exists() else []
    s_rl_only = load_jsonl(rl_only_p) if rl_only_p.exists() else []
    s_added = load_jsonl(added_p) if added_p.exists() else []
    s_approved = load_jsonl(approved_p) if approved_p.exists() else []
    s_geo = load_jsonl(geo_p) if geo_p.exists() else []
    s_gmiss = load_jsonl(gmiss_p) if gmiss_p.exists() else []
    s_frames = load_jsonl(frames_p)
    s_rel = load_jsonl(rel_p) if rel_p.exists() else []
    man_orig = load_json(man_p) if man_p.exists() else None
    summ_orig = load_json(summ_p) if summ_p.exists() else None

    # 1) Removals: sv1_pair_512/760 + any pic-v5 review->bad (matched by pair_id + note_id)
    rm_ids: set[str] = set()
    for r in s_pairs:
        pid = str(r["pair_id"])
        note = str(r.get("note_id", ""))
        if pid in SINGLE_RL_LEAKED_SV1_BAD:
            rm_ids.add(pid)
        elif pid in v5_bad_ids and note == PIC_V5_REVIEW_NOTE_ID:
            rm_ids.add(pid)

    keep_pairs = [r for r in s_pairs if r["pair_id"] not in rm_ids]
    keep_pair_ids_pre = {r["pair_id"] for r in keep_pairs}
    keep_sft = [r for r in s_sft if r["pair_id"] not in rm_ids]
    keep_rl_only = [r for r in s_rl_only if r["pair_id"] not in rm_ids]
    keep_added = [r for r in s_added if r["pair_id"] not in rm_ids]
    keep_approved = [r for r in s_approved if r["pair_id"] not in rm_ids and r["pair_id"] in keep_pair_ids_pre]
    keep_geo = [r for r in s_geo if r["pair_id"] not in rm_ids]
    keep_frames, dropped_frames, touched_frames = filter_frames(s_frames, rm_ids, valid_pair_ids=keep_pair_ids_pre)
    keep_rel, dropped_rel, touched_rel = filter_frames(s_rel, rm_ids, valid_pair_ids=keep_pair_ids_pre)

    # 2) Promotion from pending/single-v1
    existing_pids = {r["pair_id"] for r in keep_pairs}
    existing_keys = {
        (r.get("source_tag"), r.get("source_frame_id"), r.get("target_frame_id"))
        for r in keep_pairs
    }
    promoted_by_fid_map = {fr["frame_id"]: fr for fr in promoted_frames}
    actually_promoted: list[dict[str, Any]] = []
    img_copy_ops = {"copied": 0, "already_present": 0, "would_copy": 0, "errors": []}

    for prow in promoted_good_pairs:
        pid = str(prow["pair_id"])
        key = (prow.get("source_tag"), prow.get("source_frame_id"), prow.get("target_frame_id"))
        if pid in existing_pids or key in existing_keys:
            continue
        existing_pids.add(pid)
        existing_keys.add(key)

        note = str(prow.get("note_id", ""))
        src_fid = str(prow.get("source_frame_id", ""))
        tgt_fid = str(prow.get("target_frame_id", ""))
        src_orig = Path(str(prow["source_rgb_path"]))
        tgt_orig = Path(str(prow["target_rgb_path"]))
        src_dst = s_root / "frames" / "images" / note / src_orig.name
        tgt_dst = s_root / "frames" / "images" / note / tgt_orig.name

        for orig_p, dst_p, sha_expected in (
            (src_orig, src_dst, prow.get("source_sha256") or (promoted_by_fid_map.get(src_fid) or {}).get("rgb_sha256")),
            (tgt_orig, tgt_dst, prow.get("target_sha256") or (promoted_by_fid_map.get(tgt_fid) or {}).get("rgb_sha256")),
        ):
            st = safe_copy_rgb_to_dataset(orig_p, dst_p, sha_expected, apply=apply)
            if st in img_copy_ops:
                img_copy_ops[st] += 1
            else:
                img_copy_ops["errors"].append(f"{pid}: {st} ({orig_p} -> {dst_p})")

        new_pair = dict(prow)
        new_pair["source_rgb_path"] = str(src_dst)
        new_pair["target_rgb_path"] = str(tgt_dst)
        new_pair["review_status"] = "good"
        actually_promoted.append(new_pair)

    if apply and img_copy_ops["errors"]:
        raise RuntimeError(f"single-rl image copy verification failed: {img_copy_ops['errors'][:5]}")

    promoted_pids = {r["pair_id"] for r in actually_promoted}
    keep_pairs.extend(actually_promoted)
    for r in actually_promoted:
        if r.get("is_sft"):
            keep_sft.append(r)
        else:
            keep_rl_only.append(r)
        keep_added.append(r)
        keep_approved.append(r)

    # Merge frames from promoted_frames (only referencing active promoted pairs)
    frames_by_id = {fr["frame_id"]: dict(fr) for fr in keep_frames}
    rel_by_id = {fr["frame_id"]: dict(fr) for fr in keep_rel}
    new_frame_ids: list[str] = []
    for pfr in promoted_frames:
        fid = str(pfr["frame_id"])
        active_sp = [pid for pid in pfr.get("source_pair_ids", []) if pid in promoted_pids]
        if not active_sp:
            continue
        note = str(pfr.get("clip_id", ""))
        fname = Path(str(pfr["rgb_path"])).name
        new_abs_rgb = str(s_root / "frames" / "images" / note / fname)
        new_rel_rgb = f"frames/images/{note}/{fname}"
        if fid in frames_by_id:
            cur_sp = list(frames_by_id[fid].get("source_pair_ids", []))
            for pid in active_sp:
                if pid not in cur_sp:
                    cur_sp.append(pid)
            frames_by_id[fid]["source_pair_ids"] = cur_sp
        else:
            new_fr = dict(pfr)
            new_fr["source_pair_ids"] = active_sp
            new_fr["rgb_path"] = new_abs_rgb
            frames_by_id[fid] = new_fr
            keep_frames.append(new_fr)
            new_frame_ids.append(fid)
        if fid in rel_by_id:
            cur_sp = list(rel_by_id[fid].get("source_pair_ids", []))
            for pid in active_sp:
                if pid not in cur_sp:
                    cur_sp.append(pid)
            rel_by_id[fid]["source_pair_ids"] = cur_sp
        elif rel_p.exists():
            new_rfr = dict(pfr)
            new_rfr["source_pair_ids"] = active_sp
            new_rfr["rgb_path"] = new_rel_rgb
            rel_by_id[fid] = new_rfr
            keep_rel.append(new_rfr)

    # Refresh keep_frames/keep_rel from dict in insertion order
    keep_frames = list(frames_by_id.values())
    keep_rel = list(rel_by_id.values())

    # Normalize any pre-existing pending/ RGB paths inside S so check_dataset_integrity passes
    norm_res = _normalize_existing_pending_paths_in_dataset(
        s_root,
        keep_pairs,
        keep_frames,
        keep_rel,
        [keep_sft, keep_rl_only, keep_added, keep_approved],
        keep_geo,
        apply=apply,
    )
    if apply and norm_res["errors"]:
        raise RuntimeError(f"single-rl path normalization failed: {norm_res['errors'][:5]}")

    # Reconcile geometry_missing_frames.jsonl
    keep_frame_ids = {fr["frame_id"] for fr in keep_frames}
    geo_covered_fids = set()
    for gr in keep_geo:
        for side in ("source", "target"):
            if isinstance(gr.get(side), dict) and gr[side].get("frame_id"):
                geo_covered_fids.add(gr[side]["frame_id"])
    keep_gmiss_ids: list[str] = []
    seen_gmiss: set[str] = set()
    for r in s_gmiss:
        fid = r["frame_id"]
        if fid in keep_frame_ids and fid not in seen_gmiss:
            seen_gmiss.add(fid)
            keep_gmiss_ids.append(fid)
    for fid in new_frame_ids:
        if fid not in geo_covered_fids and fid not in seen_gmiss:
            seen_gmiss.add(fid)
            keep_gmiss_ids.append(fid)
    keep_gmiss = [{"frame_id": fid} for fid in keep_gmiss_ids]

    audit_payload = {
        "date": ts[:10],
        "updated_at": ts,
        "removed": len(rm_ids),
        "removed_pair_ids": sorted(rm_ids),
        "promoted_single_v1": len(actually_promoted),
        "new_frames": len(new_frame_ids),
        "reason": "2026-12-24 剔除漏删 sv1/pic-v5 坏对、转正 pending/single-v1 good 对并全量对账 manifest/summary",
    }
    man_new, summ_new = recompute_manifest_and_summary(
        s_root,
        keep_pairs,
        keep_frames,
        man_orig,
        summ_orig,
        keep_geo,
        keep_gmiss,
        keep_sft,
        ts=ts,
        audit_key="sync_20261224",
        audit_payload=audit_payload,
    )

    needs_write = (
        len(rm_ids) > 0
        or len(actually_promoted) > 0
        or len(dropped_frames) > 0
        or touched_frames > 0
        or len(dropped_rel) > 0
        or touched_rel > 0
        or norm_res["rewritten_paths"] > 0
        or len(keep_approved) != len(s_approved)
        or len(keep_gmiss) != len(s_gmiss)
        or (man_orig is not None and (man_orig.get("total_pairs") != len(keep_pairs) or len(man_orig.get("pairs", [])) != len(keep_pairs)))
        or (summ_orig is not None and (summ_orig.get("selected_pairs") != len(keep_pairs) or summ_orig.get("unique_frames") != len(keep_frames)))
    )

    if apply and needs_write:
        for p in [pairs_p, frames_p]:
            backup_once(p, SYNC_BAK_SUFFIX)
        for opt_p in [sft_p, rl_only_p, added_p, approved_p, geo_p, gmiss_p, rel_p, man_p, summ_p]:
            if opt_p.exists():
                backup_once(opt_p, SYNC_BAK_SUFFIX)

        atomic_write_jsonl(pairs_p, keep_pairs)
        if geo_p.exists():
            atomic_write_jsonl(geo_p, keep_geo)
        if sft_p.exists():
            atomic_write_jsonl(sft_p, keep_sft)
        if rl_only_p.exists():
            atomic_write_jsonl(rl_only_p, keep_rl_only)
        if added_p.exists():
            atomic_write_jsonl(added_p, keep_added)
        if approved_p.exists():
            atomic_write_jsonl(approved_p, keep_approved)
        atomic_write_jsonl(frames_p, keep_frames)
        if rel_p.exists():
            atomic_write_jsonl(rel_p, keep_rel)
        if gmiss_p.exists():
            atomic_write_jsonl(gmiss_p, keep_gmiss)
        if man_new is not None:
            atomic_write_json(man_p, man_new)
        if summ_new is not None:
            atomic_write_json(summ_p, summ_new)

    return {
        "root": str(s_root),
        "status": "applied" if (apply and needs_write) else ("noop" if apply else "dry_run"),
        "removed": len(rm_ids),
        "removed_pair_ids": sorted(rm_ids),
        "promoted_pairs": len(actually_promoted),
        "new_frames_added": len(new_frame_ids),
        "pairs_before": len(s_pairs),
        "pairs_after": len(keep_pairs),
        "frames_before": len(s_frames),
        "frames_after": len(keep_frames),
        "frames_dropped": len(dropped_frames),
        "frames_touched": touched_frames,
        "frames_relative_dropped": len(dropped_rel),
        "sft_after": len(keep_sft),
        "rl_only_after": len(keep_rl_only),
        "approved_after": len(keep_approved),
        "gmiss_after": len(keep_gmiss),
        "image_copy": img_copy_ops,
        "pending_path_normalization": norm_res,
    }


def sync_single_rl(
    datasets_root: Path,
    v5_bad_ids: set[str],
    promoted_good_pairs: list[dict[str, Any]],
    promoted_frames: list[dict[str, Any]],
    lock_dir: Path,
    lock_timeout: float,
    lock_poll: float,
    apply: bool,
    ts: str,
) -> dict[str, Any]:
    """Sync `xiaohongshu(single-rl)` (`S`) under `single.lock` + `geometry_write.lock`."""
    s_root = datasets_root / "xiaohongshu(single-rl)"
    if not s_root.exists():
        return {"root": str(s_root), "status": "missing"}

    if not apply:
        rep = _compute_single_rl_plan(s_root, v5_bad_ids, promoted_good_pairs, promoted_frames, apply=False, ts=ts)
        rep["lock_probe"] = check_lock_status(lock_dir, ["single.lock", "geometry_write.lock"])
        return rep

    with acquire_dataset_locks(lock_dir, ["single.lock", "geometry_write.lock"], lock_timeout, lock_poll) as (ok, lock_info):
        if not ok:
            staged = _compute_single_rl_plan(s_root, v5_bad_ids, promoted_good_pairs, promoted_frames, apply=False, ts=ts)
            return {
                "root": str(s_root),
                "status": "paused_on_lock",
                "lock_status": lock_info,
                "staged_plan": staged,
            }
        rep = _compute_single_rl_plan(s_root, v5_bad_ids, promoted_good_pairs, promoted_frames, apply=True, ts=ts)
        rep["lock_status"] = lock_info
        return rep


# ---------------------------------------------------------------------------
# End-to-End Orchestration & CLI
# ---------------------------------------------------------------------------

def run_sync(
    *,
    mode: str,
    datasets_root: Path = DEFAULT_DATASETS_ROOT,
    xhs_root: Path = DEFAULT_XHS_ROOT,
    lock_dir: Path = DEFAULT_LOCK_DIR,
    lock_timeout: float = 30.0,
    lock_poll: float = 5.0,
    pending_verdicts_path: Path = DEFAULT_PENDING_VERDICTS,
    backlog_verdicts_path: Path = DEFAULT_BACKLOG_VERDICTS,
    sv1_verdicts_path: Path = DEFAULT_SV1_VERDICTS,
    v11v12_verdicts_path: Path = DEFAULT_V11V12_VERDICTS,
    remote_hist_queue: Path = DEFAULT_REMOTE_HIST_QUEUE,
    report_out: Path | None = DEFAULT_REPORT_OUT,
    check_disk_rgb: bool = True,
) -> dict[str, Any]:
    ts = time.strftime("%Y-%m-%dT%H:%M:%S")
    report: dict[str, Any] = {
        "date": ts[:10],
        "ts": ts,
        "mode": mode,
        "lock_probe_initial": check_lock_status(lock_dir, ["single.lock", "dual.lock", "geometry_write.lock"]),
    }

    if mode == "verify-only":
        checks = {}
        for name, p in (
            ("two", datasets_root / "xiaohongshu(two)"),
            ("two-rl", datasets_root / "xiaohognshu(two-rl)"),
            ("single-sft", datasets_root / "xiaohongshu(single-sft)"),
            ("single-rl", datasets_root / "xiaohongshu(single-rl)"),
            ("pending_single_v1", datasets_root / "xiaohongshu(single-rl)" / "pending" / "single-v1"),
            ("pending_history", datasets_root / "xiaohongshu(single-rl)" / "pending" / "历史配对待核_20261224"),
        ):
            if p.exists():
                checks[name] = check_dataset_integrity(p, check_disk_rgb=check_disk_rgb)
        report["integrity_checks"] = checks
        report["all_ok"] = all(c["ok"] for c in checks.values())
        if report_out is not None:
            atomic_write_json(report_out, report)
        return report

    apply = mode == "apply"
    backlog_rows = load_and_validate_verdicts(backlog_verdicts_path, "backlog_review")
    pending_rows = load_and_validate_verdicts(pending_verdicts_path, "pending_history")

    v12_bad_ids = {
        str(r["pair_id"])
        for r in backlog_rows
        if r["verdict"] == "bad" and (str(r.get("sid", "")).startswith("v12_") or str(r.get("batch", "")) in ("12", "pic-v12", "v12"))
    }
    v11_bad_ids = {
        str(r["pair_id"])
        for r in backlog_rows
        if r["verdict"] == "bad" and (str(r.get("sid", "")).startswith("v11_") or str(r.get("batch", "")) in ("11", "pic-v11", "v11"))
    }
    v5_bad_ids = {
        str(r["pair_id"])
        for r in backlog_rows
        if r["verdict"] == "bad" and (str(r.get("sid", "")).startswith("v5_") or str(r.get("batch", "")) in ("v5", "pic-v5", "5"))
    }

    report["sources"] = sync_sources(xhs_root, backlog_rows, v11v12_verdicts_path, apply=apply, ts=ts)
    sv1_rep, good_sv1_pairs, good_sv1_frames = sync_pending_single_v1(
        datasets_root / "xiaohongshu(single-rl)" / "pending" / "single-v1",
        sv1_verdicts_path,
        apply=apply,
        ts=ts,
    )
    report["pending_single_v1"] = sv1_rep
    report["pending_history"] = sync_pending_history(
        datasets_root / "xiaohongshu(single-rl)" / "pending" / "历史配对待核_20261224",
        remote_hist_queue,
        xhs_root,
        pending_rows,
        apply=apply,
        ts=ts,
    )

    # Note: sync two-rl before two so two sees post-sync U/sft.jsonl
    report["two_rl"] = sync_two_rl(
        datasets_root, v12_bad_ids, v11_bad_ids, lock_dir, lock_timeout, lock_poll, apply=apply, ts=ts
    )
    two_timeout = 0.0 if report["two_rl"].get("status") == "paused_on_lock" else lock_timeout
    report["two"] = sync_two(
        datasets_root, v12_bad_ids, lock_dir, two_timeout, lock_poll, apply=apply, ts=ts
    )
    # Note: sync single-rl before single-sft so single-sft sees post-sync S/sft.jsonl
    report["single_rl"] = sync_single_rl(
        datasets_root, v5_bad_ids, good_sv1_pairs, good_sv1_frames, lock_dir, lock_timeout, lock_poll, apply=apply, ts=ts
    )
    sft_timeout = 0.0 if report["single_rl"].get("status") == "paused_on_lock" else lock_timeout
    report["single_sft"] = sync_single_sft(
        datasets_root, v5_bad_ids, lock_dir, sft_timeout, lock_poll, apply=apply, ts=ts
    )

    if apply:
        checks: dict[str, Any] = {}
        target_map = [
            ("two", datasets_root / "xiaohongshu(two)", set(report["two"].get("removed_pair_ids", []))),
            ("two-rl", datasets_root / "xiaohognshu(two-rl)", set(report["two_rl"].get("removed_pair_ids", []))),
            ("single-rl", datasets_root / "xiaohongshu(single-rl)", set(report["single_rl"].get("removed_pair_ids", []))),
            ("single-sft", datasets_root / "xiaohongshu(single-sft)", set(report["single_sft"].get("removed_pair_ids", []))),
            ("pending_single_v1", datasets_root / "xiaohongshu(single-rl)" / "pending" / "single-v1", set(sv1_rep.get("bad_pair_ids", []))),
            ("pending_history", datasets_root / "xiaohongshu(single-rl)" / "pending" / "历史配对待核_20261224", set()),
        ]
        for key, path, rm_ids in target_map:
            rep_key = key.replace("-", "_")
            if report.get(rep_key, {}).get("status") == "paused_on_lock":
                checks[key] = {"status": "paused_on_lock", "ok": True}
            elif path.exists():
                checks[key] = check_dataset_integrity(path, removed_pair_ids=rm_ids or None, check_disk_rgb=check_disk_rgb)
        report["integrity_checks"] = checks
        report["paused_targets"] = [
            k for k in ("two", "two_rl", "single_rl", "single_sft")
            if report.get(k, {}).get("status") == "paused_on_lock"
        ]

    if report_out is not None:
        atomic_write_json(report_out, report)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="XHS visual review source cleanup & lock-aware 4-dataset sync (2026-12-24)")
    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument("--dry-run", action="store_true", help="Compute sync plan without modifying disk (default)")
    mode_grp.add_argument("--apply", action="store_true", help="Apply source cleanup, pending sync, and unlocked dataset writes")
    mode_grp.add_argument("--verify-only", action="store_true", help="Run dataset integrity checks only without modifying disk")
    ap.add_argument("--lock-timeout", type=float, default=30.0, help="Seconds to wait for held flock files before pausing")
    ap.add_argument("--lock-poll", type=float, default=5.0, help="Poll interval seconds when waiting on locks")
    ap.add_argument("--lock-dir", type=Path, default=DEFAULT_LOCK_DIR)
    ap.add_argument("--datasets-root", type=Path, default=DEFAULT_DATASETS_ROOT)
    ap.add_argument("--xhs-root", type=Path, default=DEFAULT_XHS_ROOT)
    ap.add_argument("--pending-verdicts", type=Path, default=DEFAULT_PENDING_VERDICTS)
    ap.add_argument("--backlog-verdicts", type=Path, default=DEFAULT_BACKLOG_VERDICTS)
    ap.add_argument("--sv1-verdicts", type=Path, default=DEFAULT_SV1_VERDICTS)
    ap.add_argument("--v11v12-verdicts", type=Path, default=DEFAULT_V11V12_VERDICTS)
    ap.add_argument("--remote-hist-queue", type=Path, default=DEFAULT_REMOTE_HIST_QUEUE)
    ap.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_OUT)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.apply:
        mode = "apply"
    elif args.verify_only:
        mode = "verify-only"
    else:
        mode = "dry-run"

    report = run_sync(
        mode=mode,
        datasets_root=args.datasets_root,
        xhs_root=args.xhs_root,
        lock_dir=args.lock_dir,
        lock_timeout=args.lock_timeout,
        lock_poll=args.lock_poll,
        pending_verdicts_path=args.pending_verdicts,
        backlog_verdicts_path=args.backlog_verdicts,
        sv1_verdicts_path=args.sv1_verdicts,
        v11v12_verdicts_path=args.v11v12_verdicts,
        remote_hist_queue=args.remote_hist_queue,
        report_out=args.report_out,
    )
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if mode == "verify-only" and not report.get("all_ok", False):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
