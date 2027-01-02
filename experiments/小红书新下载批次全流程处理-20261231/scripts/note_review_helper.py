#!/usr/bin/env python3
"""Fast, multithreaded, SHA256-verified two-round visual review helper for XHS pairs.

Combines note-level Round 1 review for single-person intra-note pairs with standard
4x5 side-by-side ``A | B`` Round 1 review for dual-person pairs, followed by high-res
``640px/side`` 2x2 ``A | B`` Round 2 verification and strict binary finalization.

Subcommands:
- ``build-r1``: Verifies SHA256 of every unique image in parallel, decodes/thumbnails
  once into memory, packs single-person notes into compact Note Sheets
  (``single_note_page_001.jpg``, ...), renders dual-person pairs into 4x5 A|B sheets
  (``dual_ab_page_001.jpg``, ...), and writes ``single_notes_index.json``,
  ``dual_index.json``, and ``r1_summary.json``.
- ``expand-r1``: Strictly validates 100% coverage of single-note verdicts and dual R1
  verdicts, expands them into per-pair Round 1 verdicts (including optional automatic
  safety guard for borderline single-person pairs), and renders high-res 640px/side
  2x2 Round 2 A|B verification sheets + ``index.json``.
- ``finalize``: Strictly validates 100% queue coverage, 100% Round 2 coverage of
  ``r2_index["selected_sids"]``, and strictly binary final verdicts (``good``/``bad``,
  0 ``review`` allowed), then emits ``final_verdicts.jsonl``, the four approved subset
  manifests (``approved_single_sft.json``, ``approved_single_rl.json``,
  ``approved_dual_sft.json``, ``approved_dual_rl.json``), and ``summary.json`` in the
  exact schema consumed by ``stage_and_audit.py``.

Refuses to overwrite any non-empty output directory or existing output verdict file.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import threading
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

Image.MAX_IMAGE_PIXELS = 250_000_000

# ---------------------------------------------------------------------------
# Layout & Gate Constants
# ---------------------------------------------------------------------------

DEFAULT_WORKERS = 16

# Single-person Note Sheet geometry (1520 x <=1950 px per multi-note sheet)
NOTE_COLS = 6
NOTE_THUMB_W = 240
NOTE_THUMB_H = 300
NOTE_COL_GAP = 8
NOTE_ROW_GAP = 6
NOTE_BLOCK_PAD_X = 8
NOTE_BLOCK_PAD_BOTTOM = 4
NOTE_HEADER_H = 24
NOTE_HEADER_GAP = 4
NOTE_BLOCK_GAP = 6
NOTE_PAGE_PAD = 12
NOTE_PAGE_TITLE_H = 24
NOTE_MAX_ROWS_PER_PAGE = 6
NOTE_MAX_FRAMES_PER_PAGE = 36
NOTE_MAX_PAGE_HEIGHT = 1950
NOTE_JPEG_QUALITY = 90

# Dual-person Round 1 4x5 A|B sheet geometry (matches build_review_sheets.py)
DUAL_R1_COLS = 4
DUAL_R1_ROWS = 5
DUAL_R1_PER_PAGE = DUAL_R1_COLS * DUAL_R1_ROWS  # 20 pairs/page
DUAL_R1_IMG_W = 240
DUAL_R1_IMG_H = 260
DUAL_R1_JPEG_QUALITY = 90

# Round 2 high-res 2x2 A|B sheet geometry (matches build_review_sheets.py)
ROUND2_COLS = 2
ROUND2_ROWS = 2
ROUND2_PER_PAGE = ROUND2_COLS * ROUND2_ROWS  # 4 pairs/page
ROUND2_IMG_W = 640
ROUND2_IMG_H = 800
ROUND2_JPEG_QUALITY = 92

ALLOWED_NOTE_VERDICTS = frozenset({"good", "bad", "mixed"})
ALLOWED_R1_VERDICTS = frozenset({"good", "bad", "review"})
ALLOWED_R2_VERDICTS = frozenset({"good", "bad"})
R2_SCOPES = ("non_good", "review_only", "review_and_frame_bad")

# Automatic safety guard thresholds for note-passed single pairs
AUTO_GUARD_BURST_POSE_LT = 0.26
AUTO_GUARD_BURST_L1_LT = 10.0
AUTO_GUARD_FACE_LT = 0.50
AUTO_GUARD_PERSON_COL_LT = 0.56

LATIN_BOLD_FONTS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
)

CJK_FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
) + LATIN_BOLD_FONTS


# ---------------------------------------------------------------------------
# File, Hashing, JSON/JSONL, and Font Helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Missing JSON file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _write_text_atomic(path: Path, text: str, *, overwrite: bool = False) -> str:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{path.name}_{os.getpid()}_{threading.get_ident()}"
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return sha256_file(path)


def atomic_write_json(path: Path, obj: Any, *, overwrite: bool = False) -> str:
    text = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    return _write_text_atomic(path, text, overwrite=overwrite)


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]], *, overwrite: bool = False) -> str:
    lines = [json.dumps(r, ensure_ascii=False, allow_nan=False) for r in rows]
    text = ("\n".join(lines) + "\n") if lines else ""
    return _write_text_atomic(path, text, overwrite=overwrite)


def check_out_dir_empty(out_dir: Path, label: str = "--out-dir") -> None:
    """Refuse to overwrite an existing file or non-empty directory."""
    if out_dir.exists():
        if not out_dir.is_dir():
            raise FileExistsError(f"{label} exists and is not a directory: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(f"Refusing to overwrite non-empty {label}: {out_dir}")


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _to_float_or_none(val: Any) -> float | None:
    if val is None:
        return None
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return v


def _load_font(size: int, *, cjk: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = CJK_FONT_CANDIDATES if cjk else LATIN_BOLD_FONTS
    for path in candidates:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _select_font(
    text: str,
    latin_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    cjk_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if any(ord(ch) > 127 for ch in text):
        return cjk_font
    return latin_font


def _truncate(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    return text[: max(1, max_len - 3)] + "..."


def _draw_badge(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: Any,
    *,
    bg: tuple[int, int, int] = (18, 24, 34),
    fg: tuple[int, int, int] = (255, 255, 255),
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x, pad_y = 6, 3
    draw.rectangle([x, y, x + tw + 2 * pad_x, y + th + 2 * pad_y], fill=bg)
    draw.text((x + pad_x, y + pad_y - bbox[1]), text, fill=fg, font=font)


def _format_metrics_line(it: dict[str, Any], *, include_pcol: bool = False) -> str:
    mode = str(it.get("mode", "?"))
    tiers_str = "+".join(it.get("tiers") or []) or "none"
    bg = float(it.get("bg_sim", 0.0))
    face = float(it.get("face_sim", it.get("face_mean", 0.0)))
    l1 = float(it.get("l1_bg", 0.0))
    pose = float(it.get("pose_diff", it.get("pose_mean", 0.0)))
    base = f"{mode} | {tiers_str} | bg={bg:.2f} face={face:.2f} l1={l1:.1f} pose={pose:.2f}"
    if include_pcol and it.get("person_col_sim") is not None:
        pcol = float(it["person_col_sim"])
        return f"{base} col={pcol:.2f}"
    return base


# ---------------------------------------------------------------------------
# Queue & Verdict Loaders
# ---------------------------------------------------------------------------

def load_queue(queue_path: Path) -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
    """Load ``review_queue.json`` (dict with ``items``/``pairs``, or list) with strict validation."""
    doc = load_json(queue_path)
    meta: dict[str, Any] = {}
    if isinstance(doc, dict):
        if isinstance(doc.get("items"), list):
            items = list(doc["items"])
            meta = {k: v for k, v in doc.items() if k != "items"}
        elif isinstance(doc.get("pairs"), list):
            items = list(doc["pairs"])
            meta = {k: v for k, v in doc.items() if k != "pairs"}
        else:
            raise ValueError(f"Unsupported review_queue dict format in {queue_path} (expected 'items' or 'pairs')")
    elif isinstance(doc, list):
        items = list(doc)
    else:
        raise ValueError(f"Unsupported review_queue format in {queue_path}")

    seen_sids: set[str] = set()
    for idx, it in enumerate(items, 1):
        if not isinstance(it, dict):
            raise ValueError(f"Queue item #{idx} is not a JSON object")
        sid = it.get("sid")
        if not isinstance(sid, str) or not sid.strip():
            raise ValueError(f"Queue item #{idx} missing valid string 'sid'")
        if sid in seen_sids:
            raise ValueError(f"Duplicate sid in review_queue: {sid!r}")
        seen_sids.add(sid)

        mode = it.get("mode")
        if mode not in ("single", "dual"):
            raise ValueError(f"Queue item {sid!r} has invalid mode: {mode!r} (expected 'single' or 'dual')")
        for key in ("src_path_a", "src_path_b", "sha_a", "sha_b"):
            val = it.get(key)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"Queue item {sid!r} missing valid string {key!r}")

    return items, sha256_file(queue_path), meta


def load_pair_verdicts_jsonl(
    verdicts_path: Path,
    *,
    allowed_verdicts: frozenset[str],
    valid_sids: set[str],
    label: str,
) -> tuple[dict[str, dict[str, Any]], str]:
    """Parse and strictly validate a per-pair verdicts JSONL file."""
    if not verdicts_path.is_file():
        raise FileNotFoundError(f"Missing {label} verdicts file: {verdicts_path}")

    verdicts: dict[str, dict[str, Any]] = {}
    raw_lines = verdicts_path.read_text(encoding="utf-8").splitlines()
    for lineno, line in enumerate(raw_lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON in {label} ({verdicts_path}:{lineno}): {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Expected JSON object in {label} ({verdicts_path}:{lineno})")
        sid = row.get("sid")
        verdict = row.get("verdict")
        if not isinstance(sid, str) or not sid.strip():
            raise ValueError(f"Missing/invalid 'sid' in {label} ({verdicts_path}:{lineno})")
        if sid not in valid_sids:
            raise ValueError(f"Unknown sid in {label} ({verdicts_path}:{lineno}): {sid!r}")
        if sid in verdicts:
            raise ValueError(f"Duplicate sid in {label} ({verdicts_path}:{lineno}): {sid!r}")
        if not isinstance(verdict, str) or verdict not in allowed_verdicts:
            raise ValueError(
                f"Invalid verdict {verdict!r} for sid={sid!r} in {label} "
                f"(allowed: {sorted(allowed_verdicts)})"
            )
        verdicts[sid] = row

    return verdicts, sha256_file(verdicts_path)


def load_single_note_verdicts_jsonl(
    verdicts_path: Path,
    *,
    notes_by_id: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], str]:
    """Parse and strictly validate single-note verdicts JSONL with 100% note coverage."""
    if not verdicts_path.is_file():
        raise FileNotFoundError(f"Missing single-note verdicts file: {verdicts_path}")

    parsed: dict[str, dict[str, Any]] = {}
    raw_lines = verdicts_path.read_text(encoding="utf-8").splitlines()
    for lineno, line in enumerate(raw_lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON in single-note verdicts ({verdicts_path}:{lineno}): {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Expected JSON object in single-note verdicts ({verdicts_path}:{lineno})")

        note_id = row.get("note_id")
        if not isinstance(note_id, str) or not note_id.strip():
            raise ValueError(f"Missing/invalid 'note_id' in single-note verdicts ({verdicts_path}:{lineno})")
        if note_id not in notes_by_id:
            raise ValueError(f"Unknown note_id in single-note verdicts ({verdicts_path}:{lineno}): {note_id!r}")
        if note_id in parsed:
            raise ValueError(f"Duplicate note_id in single-note verdicts ({verdicts_path}:{lineno}): {note_id!r}")

        note_verdict = row.get("note_verdict")
        if not isinstance(note_verdict, str) or note_verdict not in ALLOWED_NOTE_VERDICTS:
            raise ValueError(
                f"Invalid note_verdict {note_verdict!r} for note_id={note_id!r} "
                f"(allowed: {sorted(ALLOWED_NOTE_VERDICTS)})"
            )

        n_frames = len(notes_by_id[note_id]["frames"])
        reason = "" if row.get("reason") is None else str(row.get("reason"))

        bad_frames = _parse_frame_index_list(
            row.get("bad_frames"), n_frames=n_frames, field="bad_frames", note_id=note_id
        )
        review_frames = _parse_frame_index_list(
            row.get("review_frames"), n_frames=n_frames, field="review_frames", note_id=note_id
        )
        outfit_groups = _parse_outfit_groups(
            row.get("outfit_groups"), n_frames=n_frames, note_id=note_id
        )
        review_pairs = _parse_review_pairs(
            row.get("review_pairs"), n_frames=n_frames, note_id=note_id
        )

        parsed[note_id] = {
            "note_id": note_id,
            "note_verdict": note_verdict,
            "reason": reason,
            "bad_frames": bad_frames,
            "review_frames": review_frames,
            "outfit_groups": outfit_groups,
            "review_pairs": review_pairs,
        }

    missing = set(notes_by_id.keys()) - set(parsed.keys())
    if missing:
        raise ValueError(
            f"Single-note verdicts incomplete: {len(missing)} note_id(s) missing "
            f"(sample: {sorted(missing)[:5]})"
        )

    return parsed, sha256_file(verdicts_path)


def _parse_frame_index_list(
    raw: Any,
    *,
    n_frames: int,
    field: str,
    note_id: str,
) -> list[int]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError(f"Field {field!r} for note_id={note_id!r} must be a list of ints")
    out: list[int] = []
    seen: set[int] = set()
    for val in raw:
        if not _is_strict_int(val):
            raise ValueError(f"Field {field!r} for note_id={note_id!r} contains non-int value: {val!r}")
        if not (0 <= val < n_frames):
            raise ValueError(
                f"Field {field!r} for note_id={note_id!r} has out-of-range fidx={val} (n_frames={n_frames})"
            )
        if val not in seen:
            seen.add(val)
            out.append(val)
    return out


def _parse_outfit_groups(
    raw: Any,
    *,
    n_frames: int,
    note_id: str,
) -> list[list[int]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError(f"Field 'outfit_groups' for note_id={note_id!r} must be a list of lists")
    groups: list[list[int]] = []
    frame_owner: dict[int, int] = {}
    for g_idx, grp in enumerate(raw):
        if not isinstance(grp, list) or not grp:
            raise ValueError(
                f"Field 'outfit_groups[{g_idx}]' for note_id={note_id!r} must be a non-empty list of ints"
            )
        clean_grp: list[int] = []
        seen_in_grp: set[int] = set()
        for val in grp:
            if not _is_strict_int(val):
                raise ValueError(
                    f"Field 'outfit_groups[{g_idx}]' for note_id={note_id!r} contains non-int value: {val!r}"
                )
            if not (0 <= val < n_frames):
                raise ValueError(
                    f"Field 'outfit_groups[{g_idx}]' for note_id={note_id!r} has out-of-range "
                    f"fidx={val} (n_frames={n_frames})"
                )
            if val in frame_owner and frame_owner[val] != g_idx:
                raise ValueError(
                    f"Frame {val} appears in multiple outfit_groups ({frame_owner[val]} and {g_idx}) "
                    f"for note_id={note_id!r}"
                )
            frame_owner[val] = g_idx
            if val not in seen_in_grp:
                seen_in_grp.add(val)
                clean_grp.append(val)
        groups.append(clean_grp)
    return groups


def _parse_review_pairs(
    raw: Any,
    *,
    n_frames: int,
    note_id: str,
) -> list[list[int]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError(f"Field 'review_pairs' for note_id={note_id!r} must be a list of [a, b] pairs")
    out: list[list[int]] = []
    seen: set[tuple[int, int]] = set()
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError(f"Invalid review_pairs entry {entry!r} for note_id={note_id!r} (expected [a, b])")
        a, b = entry[0], entry[1]
        if not (_is_strict_int(a) and _is_strict_int(b)):
            raise ValueError(f"Non-int frame index in review_pairs {entry!r} for note_id={note_id!r}")
        if not (0 <= a < n_frames and 0 <= b < n_frames) or a == b:
            raise ValueError(
                f"Invalid/out-of-range pair {entry!r} in review_pairs for note_id={note_id!r} (n_frames={n_frames})"
            )
        norm = (a, b) if a < b else (b, a)
        if norm not in seen:
            seen.add(norm)
            out.append([norm[0], norm[1]])
    return out


# ---------------------------------------------------------------------------
# Parallel SHA256 Verification & Thumbnail Loading
# ---------------------------------------------------------------------------

def _verify_and_thumbnail_images(
    image_specs: dict[str, dict[str, Any]],
    *,
    workers: int,
) -> dict[str, dict[tuple[int, int], Image.Image]]:
    """Verify SHA256 and decode+thumbnail every unique image once in parallel.

    ``image_specs`` maps ``path_str`` -> ``{"expected_sha": str, "sids": list[str],
    "boxes": set[tuple[int, int]]}``.
    Returns ``path_str -> {box: PIL.Image}`` with pixel data fully loaded for
    thread-safe concurrent pasting.
    """
    if workers < 1:
        raise ValueError(f"--workers must be >= 1, got {workers}")
    if not image_specs:
        return {}

    def _process_one(item: tuple[str, dict[str, Any]]) -> tuple[str, dict[tuple[int, int], Image.Image]]:
        path_str, spec = item
        img_path = Path(path_str)
        expected_sha = str(spec["expected_sha"])
        sample_sid = spec["sids"][0] if spec.get("sids") else "?"
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing image for {sample_sid}: {img_path}")
        actual_sha = sha256_file(img_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Image SHA256 mismatch for {sample_sid} ({img_path}): "
                f"expected {expected_sha}, got {actual_sha}"
            )

        thumbs: dict[tuple[int, int], Image.Image] = {}
        boxes = sorted(spec["boxes"], key=lambda b: b[0] * b[1], reverse=True)
        with Image.open(img_path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
        try:
            for box in boxes:
                copy_im = rgb.copy()
                copy_im.thumbnail(box, Image.Resampling.LANCZOS)
                copy_im.load()
                thumbs[box] = copy_im
        finally:
            rgb.close()
        return path_str, thumbs

    result: dict[str, dict[tuple[int, int], Image.Image]] = {}
    with ThreadPoolExecutor(max_workers=min(workers, len(image_specs))) as pool:
        for path_str, thumbs in pool.map(_process_one, image_specs.items()):
            result[path_str] = thumbs
    return result


def _register_image_spec(
    specs: dict[str, dict[str, Any]],
    *,
    path_str: str,
    expected_sha: str,
    sid: str,
    box: tuple[int, int],
) -> None:
    entry = specs.get(path_str)
    if entry is None:
        specs[path_str] = {"expected_sha": expected_sha, "sids": [sid], "boxes": {box}}
        return
    if entry["expected_sha"] != expected_sha:
        raise ValueError(
            f"Conflicting expected SHA256 in queue for {path_str}: "
            f"{entry['expected_sha']} vs {expected_sha} (sid={sid})"
        )
    entry["boxes"].add(box)
    if len(entry["sids"]) < 3:
        entry["sids"].append(sid)


# ---------------------------------------------------------------------------
# Rendering Helpers: Single Note Sheets & A|B Grid Sheets
# ---------------------------------------------------------------------------

def _note_block_height(n_frames: int) -> int:
    n_rows = max(1, math.ceil(n_frames / NOTE_COLS))
    return (
        NOTE_HEADER_H
        + NOTE_HEADER_GAP
        + n_rows * NOTE_THUMB_H
        + max(0, n_rows - 1) * NOTE_ROW_GAP
        + NOTE_BLOCK_PAD_BOTTOM
    )


def _pack_notes_into_pages(notes: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Pack consecutive note blocks vertically up to max 6 rows / <=36 frames / <=1950 px."""
    pages: list[list[dict[str, Any]]] = []
    cur_page: list[dict[str, Any]] = []
    cur_rows = 0
    cur_frames = 0
    cur_h = NOTE_PAGE_PAD + NOTE_PAGE_TITLE_H

    for note in notes:
        n_frames = len(note["frames"])
        n_rows = max(1, math.ceil(n_frames / NOTE_COLS))
        blk_h = _note_block_height(n_frames)
        added_h = blk_h + (NOTE_BLOCK_GAP if cur_page else 0)

        fits = (
            (not cur_page)
            or (
                cur_rows + n_rows <= NOTE_MAX_ROWS_PER_PAGE
                and cur_frames + n_frames <= NOTE_MAX_FRAMES_PER_PAGE
                and cur_h + added_h + NOTE_PAGE_PAD <= NOTE_MAX_PAGE_HEIGHT
            )
        )
        if not fits:
            pages.append(cur_page)
            cur_page = [note]
            cur_rows = n_rows
            cur_frames = n_frames
            cur_h = NOTE_PAGE_PAD + NOTE_PAGE_TITLE_H + blk_h
        else:
            cur_page.append(note)
            cur_rows += n_rows
            cur_frames += n_frames
            cur_h += added_h

    if cur_page:
        pages.append(cur_page)
    return pages


def _render_single_note_sheets(
    *,
    notes: list[dict[str, Any]],
    thumbs_by_path: dict[str, dict[tuple[int, int], Image.Image]],
    out_dir: Path,
    workers: int,
) -> list[dict[str, Any]]:
    packed_pages = _pack_notes_into_pages(notes)
    n_pages = len(packed_pages)
    if n_pages == 0:
        return []

    block_w = 2 * NOTE_BLOCK_PAD_X + NOTE_COLS * NOTE_THUMB_W + (NOTE_COLS - 1) * NOTE_COL_GAP
    canvas_w = 2 * NOTE_PAGE_PAD + block_w  # 1520 px
    thumb_box = (NOTE_THUMB_W, NOTE_THUMB_H)

    # Stamp page assignment onto every note before rendering
    for p_idx, page_notes in enumerate(packed_pages, 1):
        page_file = f"single_note_page_{p_idx:03d}.jpg"
        for note in page_notes:
            note["page"] = p_idx
            note["page_file"] = page_file

    def _render_one_page(task: tuple[int, list[dict[str, Any]]]) -> dict[str, Any]:
        page_num, page_notes = task
        f_title = _load_font(16, cjk=False)
        f_hdr = _load_font(14, cjk=False)
        f_hdr_cjk = _load_font(14, cjk=True)
        f_badge = _load_font(15, cjk=False)

        total_blocks_h = sum(_note_block_height(len(n["frames"])) for n in page_notes)
        total_gaps_h = max(0, len(page_notes) - 1) * NOTE_BLOCK_GAP
        canvas_h = NOTE_PAGE_PAD + NOTE_PAGE_TITLE_H + total_blocks_h + total_gaps_h + NOTE_PAGE_PAD

        canvas = Image.new("RGB", (canvas_w, canvas_h), (242, 245, 249))
        draw = ImageDraw.Draw(canvas)

        seq_start = page_notes[0]["note_seq"]
        seq_end = page_notes[-1]["note_seq"]
        frame_total = sum(len(n["frames"]) for n in page_notes)
        pair_total = sum(len(n["pairs"]) for n in page_notes)
        title_text = (
            f"SINGLE NOTE REVIEW R1  Page {page_num}/{n_pages}  |  "
            f"N{seq_start:03d}..N{seq_end:03d}  |  {len(page_notes)} notes / {frame_total}f / {pair_total}p"
        )
        draw.text((NOTE_PAGE_PAD, NOTE_PAGE_PAD + 1), title_text, fill=(15, 23, 42), font=f_title)

        y_cursor = NOTE_PAGE_PAD + NOTE_PAGE_TITLE_H
        for b_idx, note in enumerate(page_notes):
            blk_h = _note_block_height(len(note["frames"]))
            x0 = NOTE_PAGE_PAD
            y0 = y_cursor
            draw.rectangle(
                [x0, y0, x0 + block_w - 1, y0 + blk_h - 1],
                fill=(255, 255, 255),
                outline=(180, 192, 208),
                width=1,
            )

            hdr_fill = (24, 38, 58) if (b_idx % 2 == 0) else (36, 52, 74)
            draw.rectangle([x0, y0, x0 + block_w - 1, y0 + NOTE_HEADER_H - 1], fill=hdr_fill)

            note_seq = note["note_seq"]
            nid_short = str(note["note_id"])[:12]
            batch_str = str(note.get("batch") or "-")
            hdr_text = _truncate(
                f"N{note_seq:03d} | {nid_short} | {batch_str} | "
                f"{note['n_frames']}f / {note['n_pairs']}p (SFT:{note['n_sft']} RL:{note['n_rl']})",
                140,
            )
            draw.text(
                (x0 + 8, y0 + 4),
                hdr_text,
                fill=(248, 250, 252),
                font=_select_font(hdr_text, f_hdr, f_hdr_cjk),
            )

            frames_y0 = y0 + NOTE_HEADER_H + NOTE_HEADER_GAP
            for fr in note["frames"]:
                fidx = fr["fidx"]
                col = fidx % NOTE_COLS
                row = fidx // NOTE_COLS
                tx = x0 + NOTE_BLOCK_PAD_X + col * (NOTE_THUMB_W + NOTE_COL_GAP)
                ty = frames_y0 + row * (NOTE_THUMB_H + NOTE_ROW_GAP)
                draw.rectangle(
                    [tx, ty, tx + NOTE_THUMB_W - 1, ty + NOTE_THUMB_H - 1],
                    fill=(226, 232, 240),
                    outline=(203, 213, 225),
                    width=1,
                )
                thumb = thumbs_by_path[fr["abs_path"]][thumb_box]
                px = tx + (NOTE_THUMB_W - thumb.width) // 2
                py = ty + (NOTE_THUMB_H - thumb.height) // 2
                canvas.paste(thumb, (px, py))
                _draw_badge(draw, tx + 4, ty + 4, f"[{fidx}]", f_badge)

            y_cursor += blk_h + NOTE_BLOCK_GAP

        page_file = f"single_note_page_{page_num:03d}.jpg"
        page_path = out_dir / page_file
        canvas.save(page_path, format="JPEG", quality=NOTE_JPEG_QUALITY, subsampling=1)
        canvas.close()
        return {
            "page_num": page_num,
            "page_file": page_file,
            "page_sha": sha256_file(page_path),
            "width": int(canvas_w),
            "height": int(canvas_h),
            "note_count": len(page_notes),
            "frame_count": frame_total,
            "pair_count": pair_total,
            "note_seqs": [int(n["note_seq"]) for n in page_notes],
            "note_ids": [str(n["note_id"]) for n in page_notes],
        }

    tasks = list(enumerate(packed_pages, 1))
    with ThreadPoolExecutor(max_workers=min(workers, n_pages)) as pool:
        pages_meta = list(pool.map(_render_one_page, tasks))
    return pages_meta


def _render_ab_grid_sheets(
    *,
    entries: list[dict[str, Any]],
    thumbs_by_path: dict[str, dict[tuple[int, int], Image.Image]],
    out_dir: Path,
    file_prefix: str,
    cols: int,
    rows: int,
    img_w: int,
    img_h: int,
    title_prefix: str,
    header_lines: int,
    jpeg_quality: int,
    font_title_sz: int,
    font_hdr_sz: int,
    font_badge_sz: int,
    workers: int,
) -> list[dict[str, Any]]:
    if not entries:
        return []

    per_page = cols * rows
    pad = 16
    col_gap = 14
    row_gap = 14
    inner_gap = 8
    title_h = 34
    line_h = font_hdr_sz + 6
    label_h = header_lines * line_h + 8
    cell_w = 2 * img_w + inner_gap + 8
    cell_h = label_h + img_h + 8
    thumb_box = (img_w, img_h)

    n_pages = (len(entries) + per_page - 1) // per_page
    chunks = [entries[i * per_page : (i + 1) * per_page] for i in range(n_pages)]

    def _render_one_page(task: tuple[int, list[dict[str, Any]]]) -> dict[str, Any]:
        page_num, chunk = task
        f_title = _load_font(font_title_sz, cjk=False)
        f_hdr = _load_font(font_hdr_sz, cjk=False)
        f_hdr_cjk = _load_font(font_hdr_sz, cjk=True)
        f_badge = _load_font(font_badge_sz, cjk=False)

        actual_rows = min(rows, (len(chunk) + cols - 1) // cols)
        canvas_w = pad * 2 + cols * cell_w + (cols - 1) * col_gap
        canvas_h = pad * 2 + title_h + actual_rows * cell_h + max(0, actual_rows - 1) * row_gap
        canvas = Image.new("RGB", (canvas_w, canvas_h), (246, 248, 250))
        draw = ImageDraw.Draw(canvas)

        seq_start = chunk[0]["seq"]
        seq_end = chunk[-1]["seq"]
        draw.text(
            (pad, pad + 2),
            f"{title_prefix}  Page {page_num}/{n_pages}  |  items {len(chunk)}  |  "
            f"seq #{seq_start:04d}..#{seq_end:04d}  |  left=A right=B",
            fill=(16, 24, 38),
            font=f_title,
        )

        page_items: list[dict[str, Any]] = []
        for slot, ent in enumerate(chunk):
            c = slot % cols
            r = slot // cols
            x0 = pad + c * (cell_w + col_gap)
            y0 = pad + title_h + r * (cell_h + row_gap)
            draw.rectangle(
                [x0, y0, x0 + cell_w - 1, y0 + cell_h - 1],
                fill=(255, 255, 255),
                outline=(203, 213, 225),
                width=1,
            )

            for li, text in enumerate(ent["header_lines"][:header_lines]):
                color = (15, 23, 42) if li == 0 else ((180, 28, 28) if li == 2 else (51, 65, 85))
                draw.text(
                    (x0 + 6, y0 + 4 + li * line_h),
                    text,
                    fill=color,
                    font=_select_font(text, f_hdr, f_hdr_cjk),
                )

            iy = y0 + label_h
            it = ent["item"]
            for side_idx, (path_key, tag) in enumerate((("src_path_a", "A"), ("src_path_b", "B"))):
                sx = x0 + 4 + side_idx * (img_w + inner_gap)
                draw.rectangle(
                    [sx, iy, sx + img_w - 1, iy + img_h - 1],
                    fill=(226, 232, 240),
                    outline=(203, 213, 225),
                    width=1,
                )
                thumb = thumbs_by_path[str(it[path_key])][thumb_box]
                px = sx + (img_w - thumb.width) // 2
                py = iy + (img_h - thumb.height) // 2
                canvas.paste(thumb, (px, py))
                _draw_badge(draw, sx + 4, iy + 4, tag, f_badge)

            item_meta: dict[str, Any] = {
                "seq": int(ent["seq"]),
                "queue_seq": int(ent["queue_seq"]),
                "slot": int(slot),
                "sid": str(it["sid"]),
                "pair_id": str(it.get("pair_id", "")),
                "mode": str(it.get("mode", "")),
                "note_id": str(it.get("note_id", "")),
                "tiers": list(it.get("tiers") or []),
                "sha_a": str(it["sha_a"]),
                "sha_b": str(it["sha_b"]),
                "src_path_a": str(it["src_path_a"]),
                "src_path_b": str(it["src_path_b"]),
                "bg_sim": _to_float_or_none(it.get("bg_sim")),
                "face_sim": _to_float_or_none(it.get("face_sim", it.get("face_mean"))),
                "pose_diff": _to_float_or_none(it.get("pose_diff", it.get("pose_mean"))),
                "l1_bg": _to_float_or_none(it.get("l1_bg")),
                "person_col_sim": _to_float_or_none(it.get("person_col_sim")),
            }
            if "r2_seq" in ent:
                item_meta["r2_seq"] = int(ent["r2_seq"])
                item_meta["round1_verdict"] = str(ent["round1_verdict"])
                item_meta["round1_reason"] = str(ent["round1_reason"])
                item_meta["round1_source"] = str(ent["round1_source"])
            page_items.append(item_meta)

        page_file = f"{file_prefix}{page_num:03d}.jpg"
        page_path = out_dir / page_file
        canvas.save(page_path, format="JPEG", quality=jpeg_quality, subsampling=1)
        canvas.close()
        return {
            "page_num": page_num,
            "page_file": page_file,
            "page_sha": sha256_file(page_path),
            "width": int(canvas_w),
            "height": int(canvas_h),
            "count": len(page_items),
            "items": page_items,
        }

    tasks = list(enumerate(chunks, 1))
    with ThreadPoolExecutor(max_workers=min(workers, n_pages)) as pool:
        pages_meta = list(pool.map(_render_one_page, tasks))
    return pages_meta


# ---------------------------------------------------------------------------
# Subcommand 1: build-r1
# ---------------------------------------------------------------------------

def _resolve_single_note_id(it: dict[str, Any]) -> str:
    nid = str(it.get("note_id") or "").strip()
    tnid = str(it.get("target_note_id") or "").strip()
    if nid and tnid and nid != tnid:
        raise ValueError(
            f"Single pair {it['sid']!r} unexpectedly spans two note_ids: {nid!r} vs {tnid!r}"
        )
    if nid:
        return nid
    if tnid:
        return tnid
    rel_a = str(it.get("rel_a") or "")
    batch = str(it.get("batch") or "")
    if rel_a:
        return f"{batch}::{Path(rel_a).parent.as_posix()}"
    return Path(str(it["src_path_a"])).parent.name or str(it["sid"])


def build_r1(
    queue_path: Path,
    out_dir: Path,
    *,
    workers: int = DEFAULT_WORKERS,
) -> dict[str, Any]:
    """Build single-person Note Sheets + dual-person 4x5 A|B sheets for Round 1."""
    if workers < 1:
        raise ValueError(f"--workers must be >= 1, got {workers}")
    check_out_dir_empty(out_dir, "--out-dir")

    items, queue_sha, _queue_meta = load_queue(queue_path)

    single_rows: list[tuple[int, dict[str, Any]]] = []
    dual_rows: list[tuple[int, dict[str, Any]]] = []
    image_specs: dict[str, dict[str, Any]] = {}

    single_box = (NOTE_THUMB_W, NOTE_THUMB_H)
    dual_box = (DUAL_R1_IMG_W, DUAL_R1_IMG_H)

    for q_seq, it in enumerate(items, 1):
        mode = it["mode"]
        if mode == "single":
            single_rows.append((q_seq, it))
            box = single_box
        else:
            dual_rows.append((q_seq, it))
            box = dual_box
        _register_image_spec(
            image_specs,
            path_str=str(it["src_path_a"]),
            expected_sha=str(it["sha_a"]),
            sid=str(it["sid"]),
            box=box,
        )
        _register_image_spec(
            image_specs,
            path_str=str(it["src_path_b"]),
            expected_sha=str(it["sha_b"]),
            sid=str(it["sid"]),
            box=box,
        )

    # Verify SHA256 and decode/thumbnail every unique image once in parallel
    thumbs_by_path = _verify_and_thumbnail_images(image_specs, workers=workers)

    # Group single pairs by note_id
    pairs_by_note: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for q_seq, it in single_rows:
        nid = _resolve_single_note_id(it)
        pairs_by_note[nid].append((q_seq, it))

    # Build deterministic note descriptors sorted by (batch, note_id)
    raw_notes: list[dict[str, Any]] = []
    for nid, note_pair_rows in pairs_by_note.items():
        batches = sorted({str(it.get("batch") or "") for _qs, it in note_pair_rows})
        batch_label = batches[0] if len(batches) == 1 else "+".join(b for b in batches if b)

        # Unique frames within this note keyed by SHA256, ordered deterministically by filename
        frame_by_sha: dict[str, tuple[str, str]] = {}  # sha -> (filename, abs_path)
        for _qs, it in note_pair_rows:
            for p_key, s_key in (("src_path_a", "sha_a"), ("src_path_b", "sha_b")):
                abs_p = str(it[p_key])
                sha = str(it[s_key])
                fname = Path(abs_p).name
                prev = frame_by_sha.get(sha)
                if prev is None or (fname, abs_p) < prev:
                    frame_by_sha[sha] = (fname, abs_p)

        ordered_frames = sorted(
            ((fname, sha, abs_p) for sha, (fname, abs_p) in frame_by_sha.items()),
            key=lambda t: (t[0], t[1], t[2]),
        )
        frames_list: list[dict[str, Any]] = []
        fidx_by_sha: dict[str, int] = {}
        for fidx, (fname, sha, abs_p) in enumerate(ordered_frames):
            fidx_by_sha[sha] = fidx
            frames_list.append(
                {
                    "fidx": fidx,
                    "filename": fname,
                    "sha": sha,
                    "abs_path": abs_p,
                }
            )

        pairs_list: list[dict[str, Any]] = []
        n_sft = 0
        n_rl = 0
        for q_seq, it in note_pair_rows:
            tiers = list(it.get("tiers") or [])
            in_sft = bool(it.get("in_sft", "sft" in tiers))
            in_rl_strict = bool(it.get("in_rl_strict", "rl" in tiers))
            in_rl_union = bool(it.get("in_rl_union", in_sft or in_rl_strict))
            if in_sft:
                n_sft += 1
            if in_rl_strict:
                n_rl += 1
            a_fidx = fidx_by_sha[str(it["sha_a"])]
            b_fidx = fidx_by_sha[str(it["sha_b"])]
            pairs_list.append(
                {
                    "sid": str(it["sid"]),
                    "pair_id": str(it.get("pair_id", "")),
                    "queue_seq": int(q_seq),
                    "a_fidx": int(a_fidx),
                    "b_fidx": int(b_fidx),
                    "tiers": tiers,
                    "in_sft": in_sft,
                    "in_rl_strict": in_rl_strict,
                    "in_rl_union": in_rl_union,
                    "bg_sim": _to_float_or_none(it.get("bg_sim")),
                    "face_sim": _to_float_or_none(it.get("face_sim")),
                    "pose_diff": _to_float_or_none(it.get("pose_diff")),
                    "l1_bg": _to_float_or_none(it.get("l1_bg")),
                    "person_col_sim": _to_float_or_none(it.get("person_col_sim")),
                }
            )
        pairs_list.sort(key=lambda p: (min(p["a_fidx"], p["b_fidx"]), max(p["a_fidx"], p["b_fidx"]), p["sid"]))

        raw_notes.append(
            {
                "note_id": nid,
                "batch": batch_label,
                "n_frames": len(frames_list),
                "n_pairs": len(pairs_list),
                "n_sft": n_sft,
                "n_rl": n_rl,
                "frames": frames_list,
                "pairs": pairs_list,
            }
        )

    raw_notes.sort(key=lambda n: (n["batch"], n["note_id"]))
    for note_seq, note in enumerate(raw_notes, 1):
        note["note_seq"] = note_seq
        note["note_label"] = f"N{note_seq:03d}"

    # Prepare dual A|B entries
    dual_entries: list[dict[str, Any]] = []
    for dual_seq, (q_seq, it) in enumerate(dual_rows, 1):
        line1 = _truncate(f"#{dual_seq:04d} | {it['sid']}", 66)
        line2 = _truncate(_format_metrics_line(it), 68)
        dual_entries.append(
            {
                "seq": dual_seq,
                "queue_seq": q_seq,
                "item": it,
                "header_lines": [line1, line2],
            }
        )

    # Create output directory only after all validation & SHA checks succeeded
    out_dir.mkdir(parents=True, exist_ok=True)

    single_pages = _render_single_note_sheets(
        notes=raw_notes,
        thumbs_by_path=thumbs_by_path,
        out_dir=out_dir,
        workers=workers,
    )
    dual_pages = _render_ab_grid_sheets(
        entries=dual_entries,
        thumbs_by_path=thumbs_by_path,
        out_dir=out_dir,
        file_prefix="dual_ab_page_",
        cols=DUAL_R1_COLS,
        rows=DUAL_R1_ROWS,
        img_w=DUAL_R1_IMG_W,
        img_h=DUAL_R1_IMG_H,
        title_prefix="DUAL ROUND 1 REVIEW (4x5)",
        header_lines=2,
        jpeg_quality=DUAL_R1_JPEG_QUALITY,
        font_title_sz=18,
        font_hdr_sz=12,
        font_badge_sz=12,
        workers=workers,
    )

    total_single_frames = sum(n["n_frames"] for n in raw_notes)
    single_notes_index = {
        "schema": "xhs_single_notes_r1_v1",
        "queue_path": str(queue_path),
        "queue_sha": queue_sha,
        "total_single_pairs": len(single_rows),
        "total_notes": len(raw_notes),
        "total_unique_frames": total_single_frames,
        "total_pages": len(single_pages),
        "thumb_box": [NOTE_THUMB_W, NOTE_THUMB_H],
        "max_cols": NOTE_COLS,
        "max_rows_per_page": NOTE_MAX_ROWS_PER_PAGE,
        "pages": single_pages,
        "notes": raw_notes,
        "by_note_id": {n["note_id"]: idx for idx, n in enumerate(raw_notes)},
        "by_note_seq": {n["note_label"]: n["note_id"] for n in raw_notes},
    }
    single_notes_index_sha = atomic_write_json(out_dir / "single_notes_index.json", single_notes_index, overwrite=False)

    dual_index = {
        "schema": "xhs_dual_ab_r1_v1",
        "queue_path": str(queue_path),
        "queue_sha": queue_sha,
        "total_items": len(dual_rows),
        "per_page": DUAL_R1_PER_PAGE,
        "grid": [DUAL_R1_COLS, DUAL_R1_ROWS],
        "img_box": [DUAL_R1_IMG_W, DUAL_R1_IMG_H],
        "sids": [str(it["sid"]) for _qs, it in dual_rows],
        "pages": dual_pages,
    }
    dual_index_sha = atomic_write_json(out_dir / "dual_index.json", dual_index, overwrite=False)

    summary = {
        "schema": "xhs_note_review_r1_summary_v1",
        "queue_path": str(queue_path),
        "queue_sha": queue_sha,
        "total_queue_pairs": len(items),
        "total_single_pairs": len(single_rows),
        "total_single_notes": len(raw_notes),
        "total_single_frames": total_single_frames,
        "total_single_note_sheets": len(single_pages),
        "total_dual_pairs": len(dual_rows),
        "total_dual_sheets": len(dual_pages),
        "total_unique_images_verified": len(image_specs),
        "workers": int(workers),
        "single_notes_index_sha": single_notes_index_sha,
        "dual_index_sha": dual_index_sha,
        "script_sha": sha256_file(Path(__file__).resolve()),
    }
    atomic_write_json(out_dir / "r1_summary.json", summary, overwrite=False)
    return summary


# ---------------------------------------------------------------------------
# Subcommand 2: expand-r1
# ---------------------------------------------------------------------------

def _derive_single_pair_r1(
    pair: dict[str, Any],
    note_v: dict[str, Any],
    *,
    auto_guard: bool,
) -> tuple[str, str, str, list[str]]:
    """Derive (verdict, reason, r1_source, auto_guard_triggers) for one single pair."""
    a_fidx = int(pair["a_fidx"])
    b_fidx = int(pair["b_fidx"])
    note_verdict = note_v["note_verdict"]
    note_reason = note_v["reason"]
    bad_set = set(note_v["bad_frames"])
    review_frame_set = set(note_v["review_frames"])
    outfit_groups: list[list[int]] = note_v["outfit_groups"]
    review_pair_set = {(min(p[0], p[1]), max(p[0], p[1])) for p in note_v["review_pairs"]}

    group_of: dict[int, int] = {}
    for g_idx, grp in enumerate(outfit_groups):
        for fidx in grp:
            group_of[fidx] = g_idx

    # 1) Whole-note bad
    if note_verdict == "bad":
        return "bad", (note_reason or "整篇笔记判坏"), "single_note_bad", []

    # 2) Bad frame(s)
    bad_hits = [f for f in (a_fidx, b_fidx) if f in bad_set]
    if bad_hits:
        bad_str = ",".join(str(x) for x in bad_hits)
        reason = f"帧{bad_str}判坏: {note_reason}" if note_reason else f"帧{bad_str}判坏"
        return "bad", reason, "single_bad_frame", []

    # 3) Cross-outfit split when outfit_groups is provided
    if outfit_groups and a_fidx in group_of and b_fidx in group_of and group_of[a_fidx] != group_of[b_fidx]:
        tag = f"G{group_of[a_fidx]}vsG{group_of[b_fidx]}"
        reason = f"同笔记不同穿搭分组({tag}): {note_reason}" if note_reason else f"同笔记不同穿搭分组({tag})"
        return "bad", reason, "single_outfit_group", []

    # 4) Explicit review frame(s)
    rev_hits = [f for f in (a_fidx, b_fidx) if f in review_frame_set]
    if rev_hits:
        rev_str = ",".join(str(x) for x in rev_hits)
        reason = f"待R2高清复核(帧{rev_str}): {note_reason}" if note_reason else f"待R2高清复核(帧{rev_str})"
        return "review", reason, "single_review_frame", []

    # 5) Explicit review pair
    norm_pair = (a_fidx, b_fidx) if a_fidx < b_fidx else (b_fidx, a_fidx)
    if norm_pair in review_pair_set:
        pair_tag = f"[{norm_pair[0]},{norm_pair[1]}]"
        reason = f"待R2高清复核(帧对{pair_tag}): {note_reason}" if note_reason else f"待R2高清复核(帧对{pair_tag})"
        return "review", reason, "single_review_pair", []

    # 6) Unlisted frame when outfit_groups was explicitly specified -> fail-safe to review
    if outfit_groups and (a_fidx not in group_of or b_fidx not in group_of):
        unlisted = [f for f in (a_fidx, b_fidx) if f not in group_of]
        reason = (
            f"穿搭分组未覆盖帧{unlisted}待R2复核: {note_reason}"
            if note_reason
            else f"穿搭分组未覆盖帧{unlisted}待R2复核"
        )
        return "review", reason, "single_outfit_unlisted", []

    # 7) note_verdict == "mixed" without any frame/group/pair annotations -> fail-safe to review
    if (
        note_verdict == "mixed"
        and not bad_set
        and not review_frame_set
        and not outfit_groups
        and not review_pair_set
    ):
        reason = (
            f"笔记标为mixed未指定具体帧待R2复核: {note_reason}"
            if note_reason
            else "笔记标为mixed未指定具体帧待R2复核"
        )
        return "review", reason, "single_mixed_fallback", []

    # 8) Automatic safety guard on note-passed pair
    if auto_guard:
        triggers: list[str] = []
        details: list[str] = []
        pose = _to_float_or_none(pair.get("pose_diff"))
        l1 = _to_float_or_none(pair.get("l1_bg"))
        face = _to_float_or_none(pair.get("face_sim"))
        pcol = _to_float_or_none(pair.get("person_col_sim"))
        if pose is not None and l1 is not None and pose < AUTO_GUARD_BURST_POSE_LT and l1 < AUTO_GUARD_BURST_L1_LT:
            triggers.append("burst_dup")
            details.append(f"pose={pose:.2f},l1={l1:.1f}")
        if face is not None and face < AUTO_GUARD_FACE_LT:
            triggers.append("low_face")
            details.append(f"face={face:.2f}")
        if pcol is not None and pcol < AUTO_GUARD_PERSON_COL_LT:
            triggers.append("low_person_col")
            details.append(f"col={pcol:.2f}")
        if triggers:
            reason = f"自动边界复核(低pose/低face/低服饰色)[{'; '.join(details)}]"
            return "review", reason, "single_auto_guard", triggers

    # 9) Passed note-level review cleanly
    return "good", (note_reason or "同人同装单人姿态变化清晰"), "single_note_good", []


def _select_for_r2(verdict: str, r1_source: str, r2_scope: str) -> bool:
    if r2_scope == "non_good":
        return verdict != "good"
    if r2_scope == "review_only":
        return verdict == "review"
    if r2_scope == "review_and_frame_bad":
        return verdict == "review" or (verdict == "bad" and r1_source != "single_note_bad")
    raise ValueError(f"Unsupported --r2-scope: {r2_scope!r} (expected one of {R2_SCOPES})")


def expand_r1(
    *,
    r1_dir: Path,
    single_note_verdicts_path: Path,
    dual_r1_verdicts_path: Path,
    out_r1_pair_verdicts_path: Path,
    out_r2_dir: Path,
    queue_path: Path | None = None,
    workers: int = DEFAULT_WORKERS,
    auto_guard: bool = True,
    r2_scope: str = "non_good",
) -> dict[str, Any]:
    """Expand Round 1 note + dual verdicts to per-pair verdicts and render Round 2 high-res sheets."""
    if workers < 1:
        raise ValueError(f"--workers must be >= 1, got {workers}")
    if r2_scope not in R2_SCOPES:
        raise ValueError(f"Unsupported --r2-scope: {r2_scope!r} (expected one of {R2_SCOPES})")
    if out_r1_pair_verdicts_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing --out-r1-pair-verdicts: {out_r1_pair_verdicts_path}")
    check_out_dir_empty(out_r2_dir, "--out-r2-dir")

    single_idx_path = r1_dir / "single_notes_index.json"
    dual_idx_path = r1_dir / "dual_index.json"
    r1_summary_path = r1_dir / "r1_summary.json"
    single_index = load_json(single_idx_path)
    dual_index = load_json(dual_idx_path)
    r1_summary = load_json(r1_summary_path)

    queue_sha = str(single_index["queue_sha"])
    if str(dual_index["queue_sha"]) != queue_sha or str(r1_summary["queue_sha"]) != queue_sha:
        raise ValueError(f"Inconsistent queue_sha across index files in --r1-dir: {r1_dir}")

    # Optional queue verification if explicitly passed (or present at recorded path)
    resolved_queue_path = queue_path if queue_path is not None else Path(str(r1_summary["queue_path"]))
    if queue_path is not None:
        _, actual_q_sha, _ = load_queue(queue_path)
        if actual_q_sha != queue_sha:
            raise ValueError(
                f"Queue SHA256 mismatch between --queue ({actual_q_sha}) and --r1-dir ({queue_sha})"
            )

    notes_list: list[dict[str, Any]] = list(single_index["notes"])
    notes_by_id: dict[str, dict[str, Any]] = {str(n["note_id"]): n for n in notes_list}

    single_note_verdicts, single_v_sha = load_single_note_verdicts_jsonl(
        single_note_verdicts_path,
        notes_by_id=notes_by_id,
    )

    dual_sids_list: list[str] = list(dual_index.get("sids") or [])
    dual_sids = set(dual_sids_list)
    dual_verdicts, dual_v_sha = load_pair_verdicts_jsonl(
        dual_r1_verdicts_path,
        allowed_verdicts=ALLOWED_R1_VERDICTS,
        valid_sids=dual_sids,
        label="dual_r1",
    )
    missing_dual = dual_sids - set(dual_verdicts.keys())
    if missing_dual:
        raise ValueError(
            f"Dual Round 1 verdicts incomplete: {len(missing_dual)} dual sid(s) missing "
            f"(sample: {sorted(missing_dual)[:5]})"
        )

    # Expand every single pair and collect dual pairs into unified queue-ordered list
    expanded_records: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    # Tuple of (queue_seq, verdict_row, render_item_dict)

    r1_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    auto_guard_trigger_counts: Counter[str] = Counter()
    auto_guard_triggered_total = 0

    for note in notes_list:
        nid = str(note["note_id"])
        note_v = single_note_verdicts[nid]
        frames_by_fidx = {int(fr["fidx"]): fr for fr in note["frames"]}
        for pair in note["pairs"]:
            verdict, reason, r1_source, triggers = _derive_single_pair_r1(
                pair, note_v, auto_guard=auto_guard
            )
            r1_counts[verdict] += 1
            source_counts[r1_source] += 1
            if triggers:
                auto_guard_triggered_total += 1
                for trig in triggers:
                    auto_guard_trigger_counts[trig] += 1

            fa = frames_by_fidx[int(pair["a_fidx"])]
            fb = frames_by_fidx[int(pair["b_fidx"])]
            q_seq = int(pair["queue_seq"])
            verdict_row = {
                "sid": str(pair["sid"]),
                "pair_id": str(pair.get("pair_id", "")),
                "mode": "single",
                "note_id": nid,
                "verdict": verdict,
                "reason": reason,
                "r1_source": r1_source,
                "auto_guard_triggers": triggers,
            }
            render_item = {
                "sid": str(pair["sid"]),
                "pair_id": str(pair.get("pair_id", "")),
                "mode": "single",
                "note_id": nid,
                "tiers": list(pair.get("tiers") or []),
                "src_path_a": str(fa["abs_path"]),
                "src_path_b": str(fb["abs_path"]),
                "sha_a": str(fa["sha"]),
                "sha_b": str(fb["sha"]),
                "bg_sim": pair.get("bg_sim"),
                "face_sim": pair.get("face_sim"),
                "pose_diff": pair.get("pose_diff"),
                "l1_bg": pair.get("l1_bg"),
                "person_col_sim": pair.get("person_col_sim"),
            }
            expanded_records.append((q_seq, verdict_row, render_item))

    # Collect dual pairs from dual_index pages
    dual_items_seen: set[str] = set()
    for page in dual_index.get("pages") or []:
        for it in page.get("items") or []:
            sid = str(it["sid"])
            dual_items_seen.add(sid)
            dv = dual_verdicts[sid]
            verdict = str(dv["verdict"])
            reason = "" if dv.get("reason") is None else str(dv.get("reason"))
            r1_source = "dual_r1"
            r1_counts[verdict] += 1
            source_counts[r1_source] += 1

            q_seq = int(it["queue_seq"])
            verdict_row = {
                "sid": sid,
                "pair_id": str(it.get("pair_id", "")),
                "mode": "dual",
                "note_id": str(it.get("note_id", "")),
                "verdict": verdict,
                "reason": reason,
                "r1_source": r1_source,
                "auto_guard_triggers": [],
            }
            expanded_records.append((q_seq, verdict_row, it))

    if dual_items_seen != dual_sids:
        raise ValueError(
            f"dual_index.json inconsistency: pages cover {len(dual_items_seen)} sids vs {len(dual_sids)} listed"
        )

    expanded_records.sort(key=lambda t: t[0])
    expected_total = int(r1_summary["total_queue_pairs"])
    if len(expanded_records) != expected_total:
        raise ValueError(
            f"Expanded pair count mismatch: got {len(expanded_records)}, expected {expected_total}"
        )

    # Select pairs for Round 2 high-res verification and verify their image SHAs in parallel
    r2_entries: list[dict[str, Any]] = []
    r2_image_specs: dict[str, dict[str, Any]] = {}
    r2_box = (ROUND2_IMG_W, ROUND2_IMG_H)

    for q_seq, v_row, render_item in expanded_records:
        if _select_for_r2(v_row["verdict"], v_row["r1_source"], r2_scope):
            r2_seq = len(r2_entries) + 1
            r1_v = v_row["verdict"]
            r1_reason = v_row["reason"]
            r1_src = v_row["r1_source"]
            line1 = _truncate(
                f"#{q_seq:04d} (R2 #{r2_seq:03d}) | {v_row['sid']} | R1={r1_v.upper()}",
                118,
            )
            line2 = _truncate(_format_metrics_line(render_item, include_pcol=True), 118)
            line3 = _truncate(
                f"R1 [{r1_src}]: {r1_reason}" if r1_reason else f"R1 [{r1_src}]: (none)",
                118,
            )
            r2_entries.append(
                {
                    "seq": q_seq,
                    "queue_seq": q_seq,
                    "r2_seq": r2_seq,
                    "round1_verdict": r1_v,
                    "round1_reason": r1_reason,
                    "round1_source": r1_src,
                    "item": render_item,
                    "header_lines": [line1, line2, line3],
                }
            )
            _register_image_spec(
                r2_image_specs,
                path_str=str(render_item["src_path_a"]),
                expected_sha=str(render_item["sha_a"]),
                sid=str(v_row["sid"]),
                box=r2_box,
            )
            _register_image_spec(
                r2_image_specs,
                path_str=str(render_item["src_path_b"]),
                expected_sha=str(render_item["sha_b"]),
                sid=str(v_row["sid"]),
                box=r2_box,
            )

    # Verify every R2 image SHA256 & thumbnail once BEFORE writing any output files
    r2_thumbs = _verify_and_thumbnail_images(r2_image_specs, workers=workers)

    # Write expanded per-pair Round 1 verdicts atomically
    verdict_rows = [v_row for _qs, v_row, _it in expanded_records]
    r1_pair_verdicts_sha = atomic_write_jsonl(out_r1_pair_verdicts_path, verdict_rows, overwrite=False)

    # Render Round 2 high-res 640px/side 2x2 sheets in parallel
    out_r2_dir.mkdir(parents=True, exist_ok=True)
    r2_pages = _render_ab_grid_sheets(
        entries=r2_entries,
        thumbs_by_path=r2_thumbs,
        out_dir=out_r2_dir,
        file_prefix="page_",
        cols=ROUND2_COLS,
        rows=ROUND2_ROWS,
        img_w=ROUND2_IMG_W,
        img_h=ROUND2_IMG_H,
        title_prefix="ROUND 2 HIGH-RES RE-INSPECTION (2x2)",
        header_lines=3,
        jpeg_quality=ROUND2_JPEG_QUALITY,
        font_title_sz=24,
        font_hdr_sz=16,
        font_badge_sz=18,
        workers=workers,
    )

    selected_sids = [str(ent["item"]["sid"]) for ent in r2_entries]
    r2_index = {
        "schema": "xhs_note_review_r2_v1",
        "mode": "round2",
        "queue_path": str(resolved_queue_path),
        "queue_sha": queue_sha,
        "r1_dir": str(r1_dir),
        "r1_verdicts_path": str(out_r1_pair_verdicts_path),
        "r1_verdicts_sha": r1_pair_verdicts_sha,
        "single_note_verdicts_path": str(single_note_verdicts_path),
        "single_note_verdicts_sha": single_v_sha,
        "dual_r1_verdicts_path": str(dual_r1_verdicts_path),
        "dual_r1_verdicts_sha": dual_v_sha,
        "r2_scope": r2_scope,
        "auto_guard": bool(auto_guard),
        "auto_guard_triggered_count": int(auto_guard_triggered_total),
        "auto_guard_trigger_breakdown": dict(sorted(auto_guard_trigger_counts.items())),
        "r1_pair_counts": dict(sorted(r1_counts.items())),
        "r1_source_counts": dict(sorted(source_counts.items())),
        "total_queue_items": expected_total,
        "total_items": len(r2_entries),
        "selected_sids": selected_sids,
        "per_page": ROUND2_PER_PAGE,
        "grid": [ROUND2_COLS, ROUND2_ROWS],
        "img_box": [ROUND2_IMG_W, ROUND2_IMG_H],
        "pages": r2_pages,
        "script_sha": sha256_file(Path(__file__).resolve()),
    }
    atomic_write_json(out_r2_dir / "index.json", r2_index, overwrite=False)
    return r2_index


# ---------------------------------------------------------------------------
# Subcommand 3: finalize
# ---------------------------------------------------------------------------

def finalize_verdicts(
    *,
    queue_path: Path,
    r1_pair_verdicts_path: Path,
    r2_verdicts_path: Path,
    r2_index_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Strictly finalize Round 1 + Round 2 verdicts into approved subsets compatible with stage_and_audit.py."""
    check_out_dir_empty(out_dir, "--out-dir")

    items, queue_sha, _queue_meta = load_queue(queue_path)
    queue_sids = {str(it["sid"]) for it in items}

    r2_index = load_json(r2_index_path)
    if not isinstance(r2_index, dict) or not isinstance(r2_index.get("selected_sids"), list):
        raise ValueError(f"Invalid --r2-index format in {r2_index_path} (missing 'selected_sids' list)")
    r2_index_sha = sha256_file(r2_index_path)

    idx_queue_sha = r2_index.get("queue_sha")
    if idx_queue_sha is not None and str(idx_queue_sha) != queue_sha:
        raise ValueError(
            f"queue_sha mismatch between --queue ({queue_sha}) and --r2-index ({idx_queue_sha})"
        )

    selected_sids_list: list[str] = []
    seen_sel: set[str] = set()
    for s in r2_index["selected_sids"]:
        if not isinstance(s, str) or not s.strip():
            raise ValueError(f"Invalid sid in r2_index['selected_sids']: {s!r}")
        if s not in queue_sids:
            raise ValueError(f"Unknown sid in r2_index['selected_sids']: {s!r}")
        if s in seen_sel:
            raise ValueError(f"Duplicate sid in r2_index['selected_sids']: {s!r}")
        seen_sel.add(s)
        selected_sids_list.append(s)

    r1, r1_sha = load_pair_verdicts_jsonl(
        r1_pair_verdicts_path,
        allowed_verdicts=ALLOWED_R1_VERDICTS,
        valid_sids=queue_sids,
        label="round1",
    )
    idx_r1_sha = r2_index.get("r1_verdicts_sha")
    if idx_r1_sha is not None and str(idx_r1_sha) != r1_sha:
        raise ValueError(
            f"r1_verdicts_sha mismatch between --r1-pair-verdicts ({r1_sha}) and --r2-index ({idx_r1_sha})"
        )

    missing_r1 = queue_sids - set(r1.keys())
    if missing_r1:
        raise ValueError(
            f"Round 1 coverage violation: {len(missing_r1)} queue sid(s) missing "
            f"(sample: {sorted(missing_r1)[:5]})"
        )

    r2, r2_sha = load_pair_verdicts_jsonl(
        r2_verdicts_path,
        allowed_verdicts=ALLOWED_R2_VERDICTS,
        valid_sids=queue_sids,
        label="round2",
    )

    missing_r2 = seen_sel - set(r2.keys())
    if missing_r2:
        raise ValueError(
            f"Round 2 coverage violation: {len(missing_r2)} selected_sids missing from --r2-verdicts "
            f"(sample: {sorted(missing_r2)[:5]})"
        )

    # Also ensure zero R1 'review' sids are left unresolved
    unresolved_review = {
        sid for sid, row in r1.items() if row["verdict"] == "review" and sid not in r2
    }
    if unresolved_review:
        raise ValueError(
            f"Unresolved Round 1 'review' verdicts (0 'review' allowed): {len(unresolved_review)} sid(s) "
            f"(sample: {sorted(unresolved_review)[:5]})"
        )

    final_rows: list[dict[str, Any]] = []
    approved_single_sft: list[dict[str, Any]] = []
    approved_single_rl: list[dict[str, Any]] = []
    approved_dual_sft: list[dict[str, Any]] = []
    approved_dual_rl: list[dict[str, Any]] = []

    r1_counts: Counter[str] = Counter()
    r2_counts: Counter[str] = Counter()
    final_counts: Counter[str] = Counter()
    transition_counts: Counter[str] = Counter()

    for it in items:
        sid = str(it["sid"])
        row1 = r1[sid]
        v1 = str(row1["verdict"])
        reason1 = "" if row1.get("reason") is None else str(row1.get("reason"))
        r1_counts[v1] += 1

        row2 = r2.get(sid)
        if row2 is not None:
            v2: str | None = str(row2["verdict"])
            reason2: str | None = "" if row2.get("reason") is None else str(row2.get("reason"))
            r2_counts[v2] += 1
            final_v = v2
            final_reason = reason2
            decided_by = "round2"
        else:
            v2 = None
            reason2 = None
            final_v = v1
            final_reason = reason1
            decided_by = "round1"

        if final_v not in ALLOWED_R2_VERDICTS:
            raise ValueError(f"Non-binary final verdict {final_v!r} for sid={sid!r} (0 'review' allowed)")

        final_counts[final_v] += 1
        transition_counts[f"{v1}->{final_v}"] += 1

        final_rows.append(
            {
                "sid": sid,
                "pair_id": str(it.get("pair_id", "")),
                "mode": str(it.get("mode", "")),
                "tiers": list(it.get("tiers") or []),
                "sha_a": str(it["sha_a"]),
                "sha_b": str(it["sha_b"]),
                "round1_verdict": v1,
                "round1_reason": reason1,
                "round2_verdict": v2,
                "round2_reason": reason2,
                "final_verdict": final_v,
                "final_reason": final_reason,
                "decided_by": decided_by,
            }
        )

        if final_v == "good":
            approved_item = dict(it)
            approved_item["visual_review"] = "approved_r2" if decided_by == "round2" else "approved_r1"
            approved_item["training_approved"] = True
            approved_item["round1_verdict"] = v1
            approved_item["round2_verdict"] = v2
            approved_item["final_verdict"] = "good"
            approved_item["final_reason"] = final_reason

            mode = str(it.get("mode", ""))
            tiers = list(it.get("tiers") or [])
            in_sft = bool(it.get("in_sft", "sft" in tiers))
            in_rl_union = bool(it.get("in_rl_union", ("rl" in tiers) or ("sft" in tiers)))
            if mode == "single":
                if in_sft:
                    approved_single_sft.append(approved_item)
                if in_rl_union:
                    approved_single_rl.append(approved_item)
            elif mode == "dual":
                if in_sft:
                    approved_dual_sft.append(approved_item)
                if in_rl_union:
                    approved_dual_rl.append(approved_item)
            else:
                raise ValueError(f"Unexpected item mode {mode!r} for sid={sid!r}")

    out_dir.mkdir(parents=True, exist_ok=True)
    final_verdicts_path = out_dir / "final_verdicts.jsonl"
    final_verdicts_sha = atomic_write_jsonl(final_verdicts_path, final_rows, overwrite=False)

    subsets = (
        ("approved_single_sft.json", "single_sft", approved_single_sft),
        ("approved_single_rl.json", "single_rl", approved_single_rl),
        ("approved_dual_sft.json", "dual_sft", approved_dual_sft),
        ("approved_dual_rl.json", "dual_rl", approved_dual_rl),
    )
    subset_summary: dict[str, Any] = {}
    output_shas: dict[str, str] = {"final_verdicts.jsonl": final_verdicts_sha}

    for filename, subset_name, subset_pairs in subsets:
        unique_shas = {p[k] for p in subset_pairs for k in ("sha_a", "sha_b")}
        unique_notes = {p[k] for p in subset_pairs for k in ("note_id", "target_note_id") if p.get(k)}
        doc = {
            "schema": "xhs_approved_pairs_v1",
            "subset": subset_name,
            "queue_sha": queue_sha,
            "round1_verdicts_sha": r1_sha,
            "round2_verdicts_sha": r2_sha,
            "final_verdicts_sha": final_verdicts_sha,
            "total_pairs": len(subset_pairs),
            "unique_images": len(unique_shas),
            "unique_notes": len(unique_notes),
            "pairs": subset_pairs,
        }
        out_file = out_dir / filename
        file_sha = atomic_write_json(out_file, doc, overwrite=False)
        output_shas[filename] = file_sha
        subset_summary[subset_name] = {
            "file": filename,
            "sha256": file_sha,
            "total_pairs": len(subset_pairs),
            "unique_images": len(unique_shas),
            "unique_notes": len(unique_notes),
        }

    summary = {
        "schema": "xhs_review_aggregation_v1",
        "total_queue_pairs": len(items),
        "inputs": {
            "queue_path": str(queue_path),
            "queue_sha": queue_sha,
            "round1_verdicts_path": str(r1_pair_verdicts_path),
            "round1_verdicts_sha": r1_sha,
            "round2_verdicts_path": str(r2_verdicts_path),
            "round2_verdicts_sha": r2_sha,
            "r2_index_path": str(r2_index_path),
            "r2_index_sha": r2_index_sha,
            "script_sha": sha256_file(Path(__file__).resolve()),
        },
        "r2_scope": str(r2_index.get("r2_scope", "")),
        "r2_selected_count": len(selected_sids_list),
        "round1_counts": dict(sorted(r1_counts.items())),
        "round2_counts": dict(sorted(r2_counts.items())),
        "final_counts": dict(sorted(final_counts.items())),
        "transitions": dict(sorted(transition_counts.items())),
        "single_rl_strict_approved": sum(
            1 for p in approved_single_rl if bool(p.get("in_rl_strict", "rl" in (p.get("tiers") or [])))
        ),
        "single_rl_union_approved": len(approved_single_rl),
        "subsets": subset_summary,
        "output_shas": output_shas,
    }
    atomic_write_json(out_dir / "summary.json", summary, overwrite=False)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="subcommand", required=True)

    p1 = sub.add_parser(
        "build-r1",
        help="Build single-person Note Sheets and dual-person 4x5 A|B sheets for Round 1.",
    )
    p1.add_argument("--queue", type=Path, required=True, help="Path to review_queue.json.")
    p1.add_argument("--out-dir", type=Path, required=True, help="Output directory (must not be non-empty).")
    p1.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help=f"Thread count (default: {DEFAULT_WORKERS}).")

    p2 = sub.add_parser(
        "expand-r1",
        help="Expand Round 1 single-note + dual verdicts into per-pair verdicts and render Round 2 high-res sheets.",
    )
    p2.add_argument("--r1-dir", type=Path, required=True, help="Round 1 directory created by build-r1.")
    p2.add_argument("--single-note-verdicts", type=Path, required=True, help="Single-note verdicts JSONL.")
    p2.add_argument("--dual-r1-verdicts", type=Path, required=True, help="Dual-person Round 1 verdicts JSONL.")
    p2.add_argument("--out-r1-pair-verdicts", type=Path, required=True, help="Output expanded per-pair R1 JSONL.")
    p2.add_argument("--out-r2-dir", type=Path, required=True, help="Output directory for Round 2 640px/side sheets.")
    p2.add_argument("--queue", type=Path, default=None, help="Optional review_queue.json to cross-check SHA256.")
    p2.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help=f"Thread count (default: {DEFAULT_WORKERS}).")
    p2.add_argument(
        "--auto-guard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable automatic safety guard on note-passed single pairs (default: True).",
    )
    p2.add_argument(
        "--r2-scope",
        choices=R2_SCOPES,
        default="non_good",
        help="Which R1 pairs to render for Round 2 (default: non_good).",
    )

    p3 = sub.add_parser(
        "finalize",
        help="Strictly finalize Round 1 + Round 2 verdicts into approved manifests for stage_and_audit.py.",
    )
    p3.add_argument("--queue", type=Path, required=True, help="Path to review_queue.json.")
    p3.add_argument("--r1-pair-verdicts", type=Path, required=True, help="Expanded per-pair Round 1 JSONL.")
    p3.add_argument("--r2-verdicts", type=Path, required=True, help="Round 2 binary verdicts JSONL.")
    p3.add_argument("--r2-index", type=Path, required=True, help="Round 2 index.json produced by expand-r1.")
    p3.add_argument("--out-dir", type=Path, required=True, help="Output directory (must not be non-empty).")

    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.subcommand == "build-r1":
        res = build_r1(
            args.queue.resolve(strict=True),
            args.out_dir,
            workers=args.workers,
        )
    elif args.subcommand == "expand-r1":
        res = expand_r1(
            r1_dir=args.r1_dir.resolve(strict=True),
            single_note_verdicts_path=args.single_note_verdicts.resolve(strict=True),
            dual_r1_verdicts_path=args.dual_r1_verdicts.resolve(strict=True),
            out_r1_pair_verdicts_path=args.out_r1_pair_verdicts,
            out_r2_dir=args.out_r2_dir,
            queue_path=args.queue.resolve(strict=True) if args.queue is not None else None,
            workers=args.workers,
            auto_guard=args.auto_guard,
            r2_scope=args.r2_scope,
        )
    elif args.subcommand == "finalize":
        res = finalize_verdicts(
            queue_path=args.queue.resolve(strict=True),
            r1_pair_verdicts_path=args.r1_pair_verdicts.resolve(strict=True),
            r2_verdicts_path=args.r2_verdicts.resolve(strict=True),
            r2_index_path=args.r2_index.resolve(strict=True),
            out_dir=args.out_dir,
        )
    else:
        raise ValueError(f"Unknown subcommand: {args.subcommand!r}")

    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    if hasattr(os, "umask"):
        os.umask(0o077)
    raise SystemExit(main())
