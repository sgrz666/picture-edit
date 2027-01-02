#!/usr/bin/env python3
"""V12c two-round visual review sheet generator and finalizer.

Read-only against V12c auto candidate manifests (default:
``/data/shangguanrz/pic-edit-experiments/4.two-man/小红书V12双人补采配对与缓存校验-20261225/output/v12c/auto``).

Subcommands:
  build-r1  Verify SFT ⊆ RL and all source image SHA256s; write ``queue.json``
            and 4x5 (20 pairs/page, IMG_H=260) A|B JPEG contact sheets + ``index.json``.
  build-r2  Select every R1 verdict != "good" and render high-res 2x2
            (4 pairs/page, >=600px/side A|B) sheets + ``index.json``.
  finalize  Validate 100% coverage, 0 duplicates, 0 unknown sids, full R2 coverage
            of R1 non-good items, 0 remaining "review", re-check formal two-person
            datasets for unordered (sha_a, sha_b) duplicates, and emit
            ``final_verdicts.jsonl``, ``reviewed/{sft,rl}/pairs_manifest.json``,
            and ``reviewed/summary.json``.
"""
from __future__ import annotations

import argparse
from collections import Counter
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

DEFAULT_V12C_AUTO = Path(
    "/data/shangguanrz/pic-edit-experiments/4.two-man/"
    "小红书V12双人补采配对与缓存校验-20261225/output/v12c/auto"
)
DEFAULT_DATASETS_ROOT = Path("/data/shangguanrz/datasets")
FORMAL_TWO_DATASETS = ("xiaohongshu(two)", "xiaohognshu(two-rl)")

VALID_R1_VERDICTS = frozenset({"good", "bad", "review"})
VALID_FINAL_VERDICTS = frozenset({"good", "bad"})

FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
)

METRIC_KEYS = (
    "face_min",
    "face_mean",
    "bg_sim",
    "l1_bg",
    "pose_mean",
    "pose_diffs",
    "mask_pose",
    "person_col_sim",
    "sharpness_lap",
    "person_frac",
    "perm",
)


# ---------------------------------------------------------------------------
# Low-level IO, Hash & Font Helpers
# ---------------------------------------------------------------------------

def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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


def ensure_out_dir(out_dir: Path, overwrite: bool, sentinel_names: tuple[str, ...]) -> None:
    if out_dir.exists():
        if not out_dir.is_dir():
            raise ValueError(f"Output path exists and is not a directory: {out_dir}")
        existing = [name for name in sentinel_names if (out_dir / name).exists()]
        if existing and not overwrite:
            raise FileExistsError(
                f"Output directory {out_dir} already contains {existing}; "
                f"pass --overwrite or use a fresh --out-dir."
            )
    out_dir.mkdir(parents=True, exist_ok=True)


def load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in FONT_CANDIDATES:
        p = Path(candidate)
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def open_rgb_verified(path: Path, expected_sha: str | None = None) -> Image.Image:
    if not path.is_file():
        raise FileNotFoundError(f"Missing image file: {path}")
    if expected_sha is not None:
        actual = sha256_file(path)
        if actual != expected_sha:
            raise ValueError(f"SHA256 mismatch for {path}: expected {expected_sha}, got {actual}")
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def fit_to_box(im: Image.Image, box_w: int, box_h: int) -> Image.Image:
    """Resize image preserving aspect ratio to fit within (box_w, box_h)."""
    w, h = im.size
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image dimensions: {im.size}")
    scale = min(box_w / float(w), box_h / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    if (new_w, new_h) == (w, h):
        return im.copy()
    return im.resize((new_w, new_h), Image.Resampling.LANCZOS)


def _fmt_metric(val: Any, fmt: str = ".2f") -> str:
    if val is None:
        return "-"
    try:
        return format(float(val), fmt)
    except (TypeError, ValueError):
        return str(val)


def _unordered_sha_key(sha_a: str, sha_b: str) -> tuple[str, str]:
    return (sha_a, sha_b) if sha_a <= sha_b else (sha_b, sha_a)


# ---------------------------------------------------------------------------
# Queue Loading & Validation
# ---------------------------------------------------------------------------

def load_queue(queue_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw = load_json(queue_path)
    meta: dict[str, Any] = {}
    if isinstance(raw, list):
        entries = raw
    elif isinstance(raw, dict) and isinstance(raw.get("entries"), list):
        entries = raw["entries"]
        meta = {k: v for k, v in raw.items() if k != "entries"}
    else:
        raise ValueError(f"Unsupported queue.json structure in {queue_path}")

    meta_path = queue_path.with_name("queue_meta.json")
    if meta_path.is_file():
        file_meta = load_json(meta_path)
        if isinstance(file_meta, dict):
            meta = {**file_meta, **meta}

    seen_sids: set[str] = set()
    seen_pids: set[str] = set()
    for e in entries:
        sid = e.get("sid")
        pid = e.get("pair_id")
        if not sid or not pid:
            raise ValueError(f"Queue entry missing sid or pair_id: {e}")
        if sid in seen_sids:
            raise ValueError(f"Duplicate sid in queue: {sid}")
        if pid in seen_pids:
            raise ValueError(f"Duplicate pair_id in queue: {pid}")
        seen_sids.add(sid)
        seen_pids.add(pid)
    return entries, meta


def load_verdict_map(
    verdicts_path: Path,
    queue_sids: set[str],
    allowed_verdicts: frozenset[str],
    label: str,
    require_full_coverage: bool = False,
) -> dict[str, dict[str, Any]]:
    rows = load_jsonl(verdicts_path)
    by_sid: dict[str, dict[str, Any]] = {}
    duplicates: list[str] = []
    unknown: list[str] = []
    invalid: list[tuple[str, Any]] = []

    for row in rows:
        sid = row.get("sid")
        verdict = row.get("verdict")
        if not isinstance(sid, str) or not sid:
            raise ValueError(f"{label}: row missing valid 'sid': {row}")
        if sid in by_sid:
            duplicates.append(sid)
            continue
        if sid not in queue_sids:
            unknown.append(sid)
            continue
        if verdict not in allowed_verdicts:
            invalid.append((sid, verdict))
            continue
        by_sid[sid] = row

    errors: list[str] = []
    if duplicates:
        errors.append(f"{label}: {len(duplicates)} duplicate sids (e.g. {duplicates[:5]})")
    if unknown:
        errors.append(f"{label}: {len(unknown)} unknown sids (e.g. {unknown[:5]})")
    if invalid:
        errors.append(
            f"{label}: {len(invalid)} invalid verdicts (allowed={sorted(allowed_verdicts)}, e.g. {invalid[:5]})"
        )
    if require_full_coverage:
        missing = sorted(queue_sids - set(by_sid.keys()))
        if missing:
            errors.append(f"{label}: missing {len(missing)} queue sids (e.g. {missing[:5]})")

    if errors:
        raise ValueError("; ".join(errors))
    return by_sid


# ---------------------------------------------------------------------------
# Sheet Rendering
# ---------------------------------------------------------------------------

def _render_pair_grid_sheets(
    entries: list[dict[str, Any]],
    out_dir: Path,
    prefix: str,
    cols: int,
    rows_per_page: int,
    side_w: int,
    side_h: int,
    header_h: int,
    font_size: int,
    r1_context: dict[str, dict[str, Any]] | None = None,
    verify_sha: bool = True,
    quality: int = 90,
) -> list[dict[str, Any]]:
    page_size = cols * rows_per_page
    ab_gap = 6
    cell_pad = 8
    cell_w = side_w * 2 + ab_gap + cell_pad * 2
    cell_h = header_h + side_h + cell_pad * 2
    font = load_font(font_size)
    small_font = load_font(max(11, font_size - 2))

    pages_meta: list[dict[str, Any]] = []
    total_pages = (len(entries) + page_size - 1) // page_size if entries else 0

    for page_idx in range(total_pages):
        chunk = entries[page_idx * page_size : (page_idx + 1) * page_size]
        actual_rows = (len(chunk) + cols - 1) // cols
        actual_cols = min(cols, len(chunk)) if actual_rows == 1 else cols
        canvas_w = actual_cols * cell_w
        canvas_h = actual_rows * cell_h
        canvas = Image.new("RGB", (canvas_w, canvas_h), "#121820")
        draw = ImageDraw.Draw(canvas)

        page_items: list[dict[str, Any]] = []
        for slot_idx, entry in enumerate(chunk):
            c = slot_idx % actual_cols
            r = slot_idx // actual_cols
            x0 = c * cell_w
            y0 = r * cell_h

            # Subtle cell border & background
            is_sft = bool(entry.get("is_sft"))
            border_color = "#3b82f6" if not is_sft else "#f59e0b"
            draw.rectangle(
                [x0 + 2, y0 + 2, x0 + cell_w - 3, y0 + cell_h - 3],
                fill="#1a232e",
                outline=border_color,
                width=2,
            )

            img_a = open_rgb_verified(
                Path(entry["src_path_a"]),
                entry["sha_a"] if verify_sha else None,
            )
            img_b = open_rgb_verified(
                Path(entry["src_path_b"]),
                entry["sha_b"] if verify_sha else None,
            )
            fit_a = fit_to_box(img_a, side_w, side_h)
            fit_b = fit_to_box(img_b, side_w, side_h)

            ax_box = x0 + cell_pad
            bx_box = x0 + cell_pad + side_w + ab_gap
            img_y0 = y0 + cell_pad + header_h

            # Dark backdrop inside each A/B image frame
            draw.rectangle([ax_box, img_y0, ax_box + side_w - 1, img_y0 + side_h - 1], fill="#0b0f14")
            draw.rectangle([bx_box, img_y0, bx_box + side_w - 1, img_y0 + side_h - 1], fill="#0b0f14")

            canvas.paste(fit_a, (ax_box + (side_w - fit_a.width) // 2, img_y0 + (side_h - fit_a.height) // 2))
            canvas.paste(fit_b, (bx_box + (side_w - fit_b.width) // 2, img_y0 + (side_h - fit_b.height) // 2))

            # Corner A / B badges
            draw.rectangle([ax_box, img_y0, ax_box + 24, img_y0 + 20], fill="#000000")
            draw.text((ax_box + 6, img_y0 + 2), "A", fill="#38bdf8", font=small_font)
            draw.rectangle([bx_box, img_y0, bx_box + 24, img_y0 + 20], fill="#000000")
            draw.text((bx_box + 6, img_y0 + 2), "B", fill="#4ade80", font=small_font)

            # Annotation header
            m = entry.get("metrics") or {}
            tier_label = "SFT+RL" if is_sft else "RL"
            round_label = "CROSS" if entry.get("cross_round") else "R2"
            seq_num = entry.get("seq", entry.get("idx", slot_idx) + 1)
            line1 = f"#{seq_num:03d} | {entry['sid']}"
            line2 = (
                f"{tier_label} | {round_label} | "
                f"fmin={_fmt_metric(m.get('face_min'))} "
                f"bg={_fmt_metric(m.get('bg_sim'))} "
                f"l1={_fmt_metric(m.get('l1_bg'), '.1f')} "
                f"pose={_fmt_metric(m.get('pose_mean'))}"
            )
            tx = x0 + cell_pad + 2
            ty = y0 + cell_pad
            draw.text((tx, ty), line1, fill="#f8fafc", font=font)
            draw.text((tx, ty + font_size + 4), line2, fill="#fde68a" if is_sft else "#bae6fd", font=small_font)

            if r1_context is not None and entry["sid"] in r1_context:
                r1_row = r1_context[entry["sid"]]
                r1_v = str(r1_row.get("verdict", ""))
                r1_reason = str(r1_row.get("reason", ""))[:80]
                line3 = f"R1={r1_v.upper()} | {r1_reason}"
                line3_color = "#f87171" if r1_v == "bad" else "#fbbf24"
                draw.text((tx, ty + font_size * 2 + 8), line3, fill=line3_color, font=small_font)

            page_items.append(
                {
                    "slot": slot_idx,
                    "row": r,
                    "col": c,
                    "idx": entry["idx"],
                    "seq": seq_num,
                    "sid": entry["sid"],
                    "pair_id": entry["pair_id"],
                    "tiers": entry["tiers"],
                    "is_sft": is_sft,
                    "cross_round": bool(entry.get("cross_round")),
                }
            )

        sheet_name = f"{prefix}_page_{page_idx + 1:03d}.jpg"
        sheet_path = out_dir / sheet_name
        tmp_path = out_dir / f".{sheet_name}.tmp.{os.getpid()}.jpg"
        canvas.save(tmp_path, format="JPEG", quality=quality)
        os.replace(tmp_path, sheet_path)

        pages_meta.append(
            {
                "page": page_idx + 1,
                "sheet_name": sheet_name,
                "sheet_path": str(sheet_path.resolve()),
                "width": canvas_w,
                "height": canvas_h,
                "side_box": [side_w, side_h],
                "count": len(chunk),
                "sids": [e["sid"] for e in chunk],
                "items": page_items,
            }
        )

    return pages_meta


# ---------------------------------------------------------------------------
# Subcommand: build-r1
# ---------------------------------------------------------------------------

def build_r1(
    v12c_auto: Path,
    out_dir: Path,
    *,
    img_h: int = 260,
    cols: int = 4,
    rows_per_page: int = 5,
    overwrite: bool = False,
) -> dict[str, Any]:
    if img_h < 80:
        raise ValueError(f"img_h too small: {img_h}")
    if cols < 1 or rows_per_page < 1:
        raise ValueError("cols and rows_per_page must be >= 1")

    ensure_out_dir(out_dir, overwrite, ("queue.json", "index.json"))

    rl_path = v12c_auto / "rl" / "pairs_manifest.json"
    sft_path = v12c_auto / "sft" / "pairs_manifest.json"
    if not rl_path.is_file():
        raise FileNotFoundError(f"Missing RL manifest: {rl_path}")
    if not sft_path.is_file():
        raise FileNotFoundError(f"Missing SFT manifest: {sft_path}")

    rl_manifest = load_json(rl_path)
    sft_manifest = load_json(sft_path)
    rl_pairs = rl_manifest.get("pairs")
    sft_pairs = sft_manifest.get("pairs")
    if not isinstance(rl_pairs, list) or not isinstance(sft_pairs, list):
        raise ValueError("Manifests must contain a 'pairs' list")

    # Index and verify uniqueness inside RL and SFT
    rl_by_pid: dict[str, dict[str, Any]] = {}
    rl_sha_keys: set[tuple[str, str]] = set()
    for p in rl_pairs:
        pid = p["pair_id"]
        sha_a, sha_b = p["sha_a"], p["sha_b"]
        if sha_a == sha_b:
            raise ValueError(f"Self-pair in RL manifest: {pid}")
        key = _unordered_sha_key(sha_a, sha_b)
        if pid in rl_by_pid:
            raise ValueError(f"Duplicate pair_id in RL manifest: {pid}")
        if key in rl_sha_keys:
            raise ValueError(f"Duplicate unordered SHA pair in RL manifest: {pid}")
        rl_by_pid[pid] = p
        rl_sha_keys.add(key)

    sft_pids: set[str] = set()
    for p in sft_pairs:
        pid = p["pair_id"]
        if pid in sft_pids:
            raise ValueError(f"Duplicate pair_id in SFT manifest: {pid}")
        if pid not in rl_by_pid:
            raise ValueError(f"SFT pair_id {pid} is NOT in RL manifest (sft ⊆ rl violated)")
        rl_p = rl_by_pid[pid]
        if _unordered_sha_key(p["sha_a"], p["sha_b"]) != _unordered_sha_key(rl_p["sha_a"], rl_p["sha_b"]):
            raise ValueError(f"SFT pair {pid} SHA mismatch with RL manifest")
        if p["src_path_a"] != rl_p["src_path_a"] or p["src_path_b"] != rl_p["src_path_b"]:
            raise ValueError(f"SFT pair {pid} path mismatch with RL manifest")
        sft_pids.add(pid)

    # Deterministic ordering matching V12c mine.py
    ordered_rl = sorted(
        rl_pairs,
        key=lambda r: (str(r.get("dir_a", "")), str(r.get("dir_b", "")), str(r["pair_id"])),
    )

    # Verify every source file exists and matches expected SHA256 (cache per path to avoid redundant reads)
    verified_shas: dict[str, str] = {}
    queue_entries: list[dict[str, Any]] = []
    for idx, p in enumerate(ordered_rl):
        for side in ("a", "b"):
            sp = Path(p[f"src_path_{side}"])
            expected = p[f"sha_{side}"]
            key = str(sp)
            if key not in verified_shas:
                if not sp.is_file():
                    raise FileNotFoundError(f"Missing source image for {p['pair_id']} ({side}): {sp}")
                verified_shas[key] = sha256_file(sp)
            if verified_shas[key] != expected:
                raise ValueError(
                    f"SHA256 mismatch for {p['pair_id']} ({side}) at {sp}: "
                    f"expected {expected}, got {verified_shas[key]}"
                )

        pid = p["pair_id"]
        in_sft = pid in sft_pids
        raw_tiers = list(p.get("tiers") or [])
        norm_tiers: list[str] = []
        if in_sft:
            norm_tiers.append("sft")
        norm_tiers.append("rl")
        for t in raw_tiers:
            if t not in norm_tiers:
                norm_tiers.append(t)

        sid = f"v12c_{idx:03d}_{pid}"
        metrics = {k: p.get(k) for k in METRIC_KEYS if k in p}
        queue_entries.append(
            {
                "idx": idx,
                "seq": idx + 1,
                "sid": sid,
                "pair_id": pid,
                "tiers": norm_tiers,
                "is_sft": in_sft,
                "cross_round": bool(p.get("cross_round", False)),
                "dir_a": p.get("dir_a", ""),
                "dir_b": p.get("dir_b", ""),
                "src_a": p.get("src_a", Path(p["src_path_a"]).name),
                "src_b": p.get("src_b", Path(p["src_path_b"]).name),
                "src_path_a": p["src_path_a"],
                "src_path_b": p["src_path_b"],
                "sha_a": p["sha_a"],
                "sha_b": p["sha_b"],
                "metrics": metrics,
                "raw_pair": p,
            }
        )

    queue_path = out_dir / "queue.json"
    atomic_write_json(queue_path, queue_entries)
    queue_sha = sha256_file(queue_path)

    queue_meta = {
        "schema": "v12c_review_queue_meta_v1",
        "created_at": now_iso(),
        "v12c_auto": str(v12c_auto),
        "queue_sha": queue_sha,
        "total_pairs": len(queue_entries),
        "sft_pairs": len(sft_pids),
        "rl_only_pairs": len(queue_entries) - len(sft_pids),
        "unique_source_files_verified": len(verified_shas),
        "sft_manifest_path": str(sft_path),
        "rl_manifest_path": str(rl_path),
        "sft_manifest_sha": sha256_file(sft_path),
        "rl_manifest_sha": sha256_file(rl_path),
        "sft_manifest_meta": {k: v for k, v in sft_manifest.items() if k != "pairs"},
        "rl_manifest_meta": {k: v for k, v in rl_manifest.items() if k != "pairs"},
    }
    atomic_write_json(out_dir / "queue_meta.json", queue_meta)

    side_w = int(round(img_h * 0.85))  # 221px for img_h=260 -> cell ~464px wide, 4x5 = ~1856x1610
    pages = _render_pair_grid_sheets(
        queue_entries,
        out_dir=out_dir,
        prefix="r1",
        cols=cols,
        rows_per_page=rows_per_page,
        side_w=side_w,
        side_h=img_h,
        header_h=44,
        font_size=13,
        r1_context=None,
        verify_sha=False,  # already verified above
    )

    index_obj = {
        "schema": "v12c_review_r1_index_v1",
        "created_at": now_iso(),
        "queue_path": str(queue_path.resolve()),
        "queue_sha": queue_sha,
        "grid": {"cols": cols, "rows": rows_per_page, "pairs_per_page": cols * rows_per_page},
        "img_h": img_h,
        "side_w": side_w,
        "total_items": len(queue_entries),
        "sft_items": len(sft_pids),
        "total_pages": len(pages),
        "pages": pages,
    }
    atomic_write_json(out_dir / "index.json", index_obj)
    return index_obj


# ---------------------------------------------------------------------------
# Subcommand: build-r2
# ---------------------------------------------------------------------------

def build_r2(
    queue_path: Path,
    r1_verdicts_path: Path,
    out_dir: Path,
    *,
    side_px: int = 640,
    cols: int = 2,
    rows_per_page: int = 2,
    overwrite: bool = False,
) -> dict[str, Any]:
    if side_px < 600:
        raise ValueError(f"Round 2 requires >=600px/side A|B, got --side-px={side_px}")
    if cols < 1 or rows_per_page < 1:
        raise ValueError("cols and rows_per_page must be >= 1")

    ensure_out_dir(out_dir, overwrite, ("index.json",))
    entries, _meta = load_queue(queue_path)
    queue_sids = {e["sid"] for e in entries}
    r1_map = load_verdict_map(
        r1_verdicts_path,
        queue_sids=queue_sids,
        allowed_verdicts=VALID_R1_VERDICTS,
        label="r1_verdicts",
        require_full_coverage=True,
    )

    selected = [e for e in entries if r1_map[e["sid"]]["verdict"] != "good"]
    r1_counts = Counter(row["verdict"] for row in r1_map.values())

    pages = _render_pair_grid_sheets(
        selected,
        out_dir=out_dir,
        prefix="r2",
        cols=cols,
        rows_per_page=rows_per_page,
        side_w=side_px,
        side_h=side_px,
        header_h=74,
        font_size=16,
        r1_context=r1_map,
        verify_sha=True,
        quality=92,
    )

    index_obj = {
        "schema": "v12c_review_r2_index_v1",
        "created_at": now_iso(),
        "queue_path": str(queue_path.resolve()),
        "queue_sha": sha256_file(queue_path),
        "r1_verdicts_path": str(r1_verdicts_path.resolve()),
        "r1_verdicts_sha": sha256_file(r1_verdicts_path),
        "r1_counts": dict(r1_counts),
        "grid": {"cols": cols, "rows": rows_per_page, "pairs_per_page": cols * rows_per_page},
        "side_px": side_px,
        "total_items": len(selected),
        "total_pages": len(pages),
        "selected_sids": [e["sid"] for e in selected],
        "pages": pages,
    }
    atomic_write_json(out_dir / "index.json", index_obj)
    return index_obj


# ---------------------------------------------------------------------------
# Formal Dataset Duplicate Check (Read-Only)
# ---------------------------------------------------------------------------

def load_formal_two_pair_keys(
    datasets_root: Path,
    dataset_names: tuple[str, ...] = FORMAL_TWO_DATASETS,
) -> dict[str, dict[str, Any]]:
    """Read-only scan of formal two-person datasets for unordered (sha_a, sha_b) keys."""
    result: dict[str, dict[str, Any]] = {}
    for name in dataset_names:
        ds_root = datasets_root / name
        frames_p = ds_root / "frames" / "frames.jsonl"
        pairs_p = ds_root / "pairs" / "pairs.jsonl"
        if not frames_p.is_file() or not pairs_p.is_file():
            raise FileNotFoundError(
                f"Formal dataset '{name}' missing required files under {ds_root} "
                f"(expected frames/frames.jsonl and pairs/pairs.jsonl)"
            )
        stamps_before = (sha256_file(frames_p), sha256_file(pairs_p))
        frames_rows = load_jsonl(frames_p)
        pairs_rows = load_jsonl(pairs_p)
        frame_sha_by_id: dict[str, str] = {}
        for fr in frames_rows:
            fid = fr.get("frame_id")
            fsha = fr.get("rgb_sha256")
            if fid and fsha:
                frame_sha_by_id[str(fid)] = str(fsha)

        pair_keys: set[tuple[str, str]] = set()
        unresolved = 0
        for pr in pairs_rows:
            sa = pr.get("source_sha256") or frame_sha_by_id.get(str(pr.get("source_frame_id", "")))
            sb = pr.get("target_sha256") or frame_sha_by_id.get(str(pr.get("target_frame_id", "")))
            if sa and sb:
                pair_keys.add(_unordered_sha_key(str(sa), str(sb)))
            else:
                unresolved += 1

        stamps_after = (sha256_file(frames_p), sha256_file(pairs_p))
        if stamps_before != stamps_after:
            raise RuntimeError(f"Formal dataset '{name}' changed while reading!")

        result[name] = {
            "root": str(ds_root),
            "frames_sha": stamps_before[0],
            "pairs_sha": stamps_before[1],
            "frames_count": len(frames_rows),
            "pairs_count": len(pairs_rows),
            "unresolved_pairs": unresolved,
            "pair_keys": pair_keys,
        }
    return result


# ---------------------------------------------------------------------------
# Subcommand: finalize
# ---------------------------------------------------------------------------

def finalize_review(
    queue_path: Path,
    r1_verdicts_path: Path,
    r2_verdicts_path: Path,
    out_dir: Path,
    *,
    datasets_root: Path = DEFAULT_DATASETS_ROOT,
    v12c_auto: Path | None = None,
    verify_files: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    ensure_out_dir(out_dir, overwrite, ("final_verdicts.jsonl", "reviewed"))

    entries, meta = load_queue(queue_path)
    queue_sids = {e["sid"] for e in entries}

    r1_map = load_verdict_map(
        r1_verdicts_path,
        queue_sids=queue_sids,
        allowed_verdicts=VALID_R1_VERDICTS,
        label="r1_verdicts",
        require_full_coverage=True,
    )
    r2_map = load_verdict_map(
        r2_verdicts_path,
        queue_sids=queue_sids,
        allowed_verdicts=VALID_FINAL_VERDICTS,
        label="r2_verdicts",
        require_full_coverage=False,
    )

    # Every R1 non-good entry MUST be resolved in R2 (with 0 'review' remaining)
    r1_non_good = {sid for sid, row in r1_map.items() if row["verdict"] != "good"}
    missing_r2 = sorted(r1_non_good - set(r2_map.keys()))
    if missing_r2:
        raise ValueError(
            f"r2_verdicts missing {len(missing_r2)} R1 non-good sids (e.g. {missing_r2[:5]})"
        )

    # Re-check formal datasets (read-only)
    formal = load_formal_two_pair_keys(datasets_root)

    # Optional manifest metadata fallback from --v12c-auto
    sft_meta = dict(meta.get("sft_manifest_meta") or {})
    rl_meta = dict(meta.get("rl_manifest_meta") or {})
    auto_root = v12c_auto or (Path(meta["v12c_auto"]) if meta.get("v12c_auto") else None)
    if (not sft_meta or not rl_meta) and auto_root is not None:
        sft_p = auto_root / "sft" / "pairs_manifest.json"
        rl_p = auto_root / "rl" / "pairs_manifest.json"
        if not sft_meta and sft_p.is_file():
            sft_meta = {k: v for k, v in load_json(sft_p).items() if k != "pairs"}
        if not rl_meta and rl_p.is_file():
            rl_meta = {k: v for k, v in load_json(rl_p).items() if k != "pairs"}

    final_rows: list[dict[str, Any]] = []
    approved_sft: list[dict[str, Any]] = []
    approved_rl: list[dict[str, Any]] = []

    for entry in entries:
        sid = entry["sid"]
        r1_row = r1_map[sid]
        r2_row = r2_map.get(sid)
        if r2_row is not None:
            final_verdict = r2_row["verdict"]
            final_reason = r2_row.get("reason", "")
            decided_round = 2
        else:
            final_verdict = r1_row["verdict"]
            final_reason = r1_row.get("reason", "")
            decided_round = 1

        if final_verdict not in VALID_FINAL_VERDICTS:
            raise ValueError(f"Unresolved non-final verdict for {sid}: {final_verdict}")

        key = _unordered_sha_key(entry["sha_a"], entry["sha_b"])
        dup_in = sorted(name for name, info in formal.items() if key in info["pair_keys"])
        approved = final_verdict == "good" and not dup_in

        if approved and verify_files:
            for side in ("a", "b"):
                sp = Path(entry[f"src_path_{side}"])
                if not sp.is_file():
                    raise FileNotFoundError(f"Approved pair {sid} missing file: {sp}")
                if sha256_file(sp) != entry[f"sha_{side}"]:
                    raise ValueError(f"Approved pair {sid} SHA mismatch: {sp}")

        final_rows.append(
            {
                "sid": sid,
                "pair_id": entry["pair_id"],
                "tiers": entry["tiers"],
                "is_sft": bool(entry.get("is_sft")),
                "cross_round": bool(entry.get("cross_round", False)),
                "sha_a": entry["sha_a"],
                "sha_b": entry["sha_b"],
                "r1_verdict": r1_row["verdict"],
                "r1_reason": r1_row.get("reason", ""),
                "r2_verdict": r2_row["verdict"] if r2_row is not None else None,
                "r2_reason": r2_row.get("reason", "") if r2_row is not None else None,
                "final_verdict": final_verdict,
                "final_reason": final_reason,
                "decided_round": decided_round,
                "duplicate_in": dup_in,
                "approved": approved,
            }
        )

        if approved:
            base_pair = dict(entry.get("raw_pair") or {})
            if not base_pair:
                base_pair = {
                    "pair_id": entry["pair_id"],
                    "tiers": entry["tiers"],
                    "cross_round": bool(entry.get("cross_round", False)),
                    "dir_a": entry.get("dir_a", ""),
                    "dir_b": entry.get("dir_b", ""),
                    "src_a": entry.get("src_a", ""),
                    "src_b": entry.get("src_b", ""),
                    "src_path_a": entry["src_path_a"],
                    "src_path_b": entry["src_path_b"],
                    "sha_a": entry["sha_a"],
                    "sha_b": entry["sha_b"],
                    **(entry.get("metrics") or {}),
                }
            base_pair.update(
                {
                    "visual_review": "passed_2round",
                    "training_approved": True,
                    "review_sid": sid,
                    "review_round": decided_round,
                    "review_reason": final_reason,
                }
            )
            if "rl" in entry["tiers"]:
                approved_rl.append(base_pair)
            if entry.get("is_sft") or "sft" in entry["tiers"]:
                approved_sft.append(base_pair)

    sft_ids = {p["pair_id"] for p in approved_sft}
    rl_ids = {p["pair_id"] for p in approved_rl}
    if not sft_ids <= rl_ids:
        raise RuntimeError(f"Approved SFT is not a subset of approved RL: {sorted(sft_ids - rl_ids)[:5]}")

    final_verdicts_path = out_dir / "final_verdicts.jsonl"
    atomic_write_jsonl(final_verdicts_path, final_rows)
    final_verdicts_sha = sha256_file(final_verdicts_path)
    queue_sha = sha256_file(queue_path)
    r1_sha = sha256_file(r1_verdicts_path)
    r2_sha = sha256_file(r2_verdicts_path)
    ts = now_iso()

    reviewed_dir = out_dir / "reviewed"
    manifest_shas: dict[str, str] = {}
    for tier_name, tier_pairs, base_meta in (
        ("sft", approved_sft, sft_meta),
        ("rl", approved_rl, rl_meta),
    ):
        man = dict(base_meta)
        man.update(
            {
                "pairs": tier_pairs,
                "total_pairs": len(tier_pairs),
                "visual_review": "passed_2round",
                "training_approved": True,
                "queue_sha": queue_sha,
                "r1_verdicts_sha": r1_sha,
                "r2_verdicts_sha": r2_sha,
                "final_verdicts_sha": final_verdicts_sha,
                "finalized_at": ts,
            }
        )
        man_path = reviewed_dir / tier_name / "pairs_manifest.json"
        atomic_write_json(man_path, man)
        manifest_shas[tier_name] = sha256_file(man_path)

    r1_counts = Counter(row["verdict"] for row in r1_map.values())
    r2_counts = Counter(row["verdict"] for row in r2_map.values())
    final_counts = Counter(row["final_verdict"] for row in final_rows)
    dup_rows = [row for row in final_rows if row["duplicate_in"]]
    dup_good_rows = [row for row in final_rows if row["final_verdict"] == "good" and row["duplicate_in"]]

    summary = {
        "schema": "v12c_review_final_summary_v1",
        "visual_review": "passed_2round",
        "finalized_at": ts,
        "total_queue": len(entries),
        "r1_counts": dict(r1_counts),
        "r2_reviewed": len(r2_map),
        "r2_counts": dict(r2_counts),
        "final_counts": dict(final_counts),
        "remaining_review": sum(1 for row in final_rows if row["final_verdict"] == "review"),
        "duplicates_in_formal_total": len(dup_rows),
        "duplicates_in_formal_good_excluded": len(dup_good_rows),
        "duplicate_pair_ids": [row["pair_id"] for row in dup_rows],
        "approved": {
            "sft": {
                "count": len(approved_sft),
                "cross_round": sum(1 for p in approved_sft if p.get("cross_round")),
                "unique_frames": len({p[k] for p in approved_sft for k in ("sha_a", "sha_b")}),
                "manifest_sha": manifest_shas["sft"],
            },
            "rl": {
                "count": len(approved_rl),
                "rl_only_count": len(approved_rl) - len(approved_sft),
                "cross_round": sum(1 for p in approved_rl if p.get("cross_round")),
                "unique_frames": len({p[k] for p in approved_rl for k in ("sha_a", "sha_b")}),
                "manifest_sha": manifest_shas["rl"],
            },
        },
        "formal_datasets": {
            name: {
                "root": info["root"],
                "frames_sha": info["frames_sha"],
                "pairs_sha": info["pairs_sha"],
                "frames_count": info["frames_count"],
                "pairs_count": info["pairs_count"],
                "unresolved_pairs": info["unresolved_pairs"],
            }
            for name, info in formal.items()
        },
        "input_shas": {
            "queue_sha": queue_sha,
            "r1_verdicts_sha": r1_sha,
            "r2_verdicts_sha": r2_sha,
            "final_verdicts_sha": final_verdicts_sha,
        },
    }
    atomic_write_json(reviewed_dir / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p1 = sub.add_parser("build-r1", help="Build V12c review queue.json and 4x5 R1 contact sheets")
    p1.add_argument("--v12c-auto", type=Path, default=DEFAULT_V12C_AUTO)
    p1.add_argument("--out-dir", type=Path, required=True)
    p1.add_argument("--img-h", type=int, default=260)
    p1.add_argument("--cols", type=int, default=4)
    p1.add_argument("--rows", type=int, default=5)
    p1.add_argument("--overwrite", action="store_true")

    p2 = sub.add_parser("build-r2", help="Build high-res 2x2 (>=600px/side) R2 sheets for R1 non-good items")
    p2.add_argument("--queue", type=Path, required=True)
    p2.add_argument("--r1-verdicts", type=Path, required=True)
    p2.add_argument("--out-dir", type=Path, required=True)
    p2.add_argument("--side-px", type=int, default=640)
    p2.add_argument("--cols", type=int, default=2)
    p2.add_argument("--rows", type=int, default=2)
    p2.add_argument("--overwrite", action="store_true")

    p3 = sub.add_parser("finalize", help="Validate 2-round verdicts, dedup vs formal datasets, emit reviewed manifests")
    p3.add_argument("--queue", type=Path, required=True)
    p3.add_argument("--r1-verdicts", type=Path, required=True)
    p3.add_argument("--r2-verdicts", type=Path, required=True)
    p3.add_argument("--out-dir", type=Path, required=True)
    p3.add_argument("--datasets-root", type=Path, default=DEFAULT_DATASETS_ROOT)
    p3.add_argument("--v12c-auto", type=Path, default=None)
    p3.add_argument("--verify-files", action="store_true")
    p3.add_argument("--overwrite", action="store_true")

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.command == "build-r1":
        res = build_r1(
            args.v12c_auto,
            args.out_dir,
            img_h=args.img_h,
            cols=args.cols,
            rows_per_page=args.rows,
            overwrite=args.overwrite,
        )
        print(
            json.dumps(
                {
                    "command": "build-r1",
                    "total_items": res["total_items"],
                    "sft_items": res["sft_items"],
                    "total_pages": res["total_pages"],
                    "queue_sha": res["queue_sha"],
                },
                ensure_ascii=False,
            )
        )
    elif args.command == "build-r2":
        res = build_r2(
            args.queue,
            args.r1_verdicts,
            args.out_dir,
            side_px=args.side_px,
            cols=args.cols,
            rows_per_page=args.rows,
            overwrite=args.overwrite,
        )
        print(
            json.dumps(
                {
                    "command": "build-r2",
                    "total_items": res["total_items"],
                    "total_pages": res["total_pages"],
                    "side_px": res["side_px"],
                    "r1_counts": res["r1_counts"],
                },
                ensure_ascii=False,
            )
        )
    elif args.command == "finalize":
        res = finalize_review(
            args.queue,
            args.r1_verdicts,
            args.r2_verdicts,
            args.out_dir,
            datasets_root=args.datasets_root,
            v12c_auto=args.v12c_auto,
            verify_files=args.verify_files,
            overwrite=args.overwrite,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        raise ValueError(f"Unknown command: {args.command}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
