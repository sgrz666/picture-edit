#!/usr/bin/env python3
"""Visual review contact-sheet builder (Round 1 / Round 2) and strict verdict aggregator.

Modes:
- ``round1``: Verifies every image SHA256 against ``review_queue.json`` and renders
  4x5 (20 pairs/page) side-by-side ``A | B`` JPEG contact sheets (``IMG_H=260``) plus
  ``index.json``.
- ``round2``: Filters every item with Round 1 ``verdict != "good"`` (all ``bad`` and
  ``review`` items), verifies every image SHA256, and renders high-resolution 2x2
  (4 pairs/page, ``>=600px/side``) ``A | B`` JPEG sheets plus ``index.json``.
- ``aggregate``: Strictly merges Round 1 and Round 2 JSONL verdicts with hard errors on
  missing/duplicate/unknown ``sid``, unreviewed Round 1 ``bad``/``review`` items, or any
  remaining ``review`` verdict; writes ``final_verdicts.jsonl``, the four approved
  subset manifests, and ``summary.json`` with full SHA256 checksums.

Refuses to overwrite any existing ``--out-dir``.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from extract_features import load_json, sha256_file, write_json_atomic  # noqa: E402

ROUND1_COLS = 4
ROUND1_ROWS = 5
ROUND1_PER_PAGE = ROUND1_COLS * ROUND1_ROWS  # 20 pairs/page
ROUND1_IMG_W = 240
ROUND1_IMG_H = 260

ROUND2_COLS = 2
ROUND2_ROWS = 2
ROUND2_PER_PAGE = ROUND2_COLS * ROUND2_ROWS  # 4 pairs/page
ROUND2_IMG_W = 640
ROUND2_IMG_H = 800

ALLOWED_R1_VERDICTS = frozenset({"good", "bad", "review"})
ALLOWED_R2_VERDICTS = frozenset({"good", "bad"})

FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def load_queue(queue_path: Path) -> tuple[list[dict[str, Any]], str]:
    """Load ``review_queue.json`` (envelope dict or list) and verify unique sids."""
    doc = load_json(queue_path)
    if isinstance(doc, dict) and isinstance(doc.get("items"), list):
        items = list(doc["items"])
    elif isinstance(doc, list):
        items = list(doc)
    else:
        raise ValueError(f"Unsupported review_queue format in {queue_path}")

    seen: set[str] = set()
    for idx, it in enumerate(items, 1):
        sid = it.get("sid")
        if not isinstance(sid, str) or not sid.strip():
            raise ValueError(f"Queue item #{idx} missing valid string 'sid'")
        if sid in seen:
            raise ValueError(f"Duplicate sid in review_queue: {sid!r}")
        seen.add(sid)
    return items, sha256_file(queue_path)


def load_verdicts_jsonl(
    verdicts_path: Path,
    *,
    allowed_verdicts: frozenset[str],
    queue_sids: set[str],
    label: str,
) -> tuple[dict[str, dict[str, Any]], str]:
    """Parse and strictly validate a verdicts JSONL file against ``queue_sids``."""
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
        if sid not in queue_sids:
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


def verify_item_images(items: list[dict[str, Any]]) -> None:
    """Verify every referenced A/B image file exists and matches its recorded SHA256."""
    verified_cache: dict[str, str] = {}
    for it in items:
        sid = it["sid"]
        for path_key, sha_key in (("src_path_a", "sha_a"), ("src_path_b", "sha_b")):
            img_path = Path(str(it[path_key]))
            expected_sha = str(it[sha_key])
            key_str = str(img_path)
            if key_str not in verified_cache:
                if not img_path.is_file():
                    raise FileNotFoundError(f"Missing image for {sid} ({path_key}): {img_path}")
                verified_cache[key_str] = sha256_file(img_path)
            actual_sha = verified_cache[key_str]
            if actual_sha != expected_sha:
                raise ValueError(
                    f"Image SHA256 mismatch for {sid} ({path_key}={img_path}): "
                    f"expected {expected_sha}, got {actual_sha}"
                )


def _fit_image(path: Path, max_w: int, max_h: int) -> Image.Image:
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
    rgb.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
    return rgb


def _draw_badge(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, font: Any) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x, pad_y = 6, 3
    draw.rectangle([x, y, x + tw + 2 * pad_x, y + th + 2 * pad_y], fill=(18, 24, 34))
    draw.text((x + pad_x, y + pad_y - bbox[1]), text, fill=(255, 255, 255), font=font)


def _truncate(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    return text[: max(1, max_len - 3)] + "..."


def _format_metrics_line(it: dict[str, Any]) -> str:
    mode = str(it.get("mode", "?"))
    tiers_str = "+".join(it.get("tiers") or []) or "none"
    bg = float(it.get("bg_sim", 0.0))
    face = float(it.get("face_sim", it.get("face_mean", 0.0)))
    l1 = float(it.get("l1_bg", 0.0))
    pose = float(it.get("pose_diff", it.get("pose_mean", 0.0)))
    return f"{mode} | {tiers_str} | bg={bg:.2f} face={face:.2f} l1={l1:.1f} pose={pose:.2f}"


def _render_pages(
    *,
    entries: list[dict[str, Any]],
    out_dir: Path,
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
) -> list[dict[str, Any]]:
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

    f_title = _load_font(font_title_sz)
    f_hdr = _load_font(font_hdr_sz)
    f_badge = _load_font(font_badge_sz)

    pages_meta: list[dict[str, Any]] = []
    n_pages = (len(entries) + per_page - 1) // per_page if entries else 0

    for page_idx in range(n_pages):
        chunk = entries[page_idx * per_page : (page_idx + 1) * per_page]
        actual_rows = min(rows, (len(chunk) + cols - 1) // cols)
        canvas_w = pad * 2 + cols * cell_w + (cols - 1) * col_gap
        canvas_h = pad * 2 + title_h + actual_rows * cell_h + max(0, actual_rows - 1) * row_gap
        canvas = Image.new("RGB", (canvas_w, canvas_h), (246, 248, 250))
        draw = ImageDraw.Draw(canvas)

        seq_start = chunk[0]["seq"]
        seq_end = chunk[-1]["seq"]
        draw.text(
            (pad, pad + 2),
            f"{title_prefix}  Page {page_idx + 1}/{n_pages}  |  items {len(chunk)}  |  seq #{seq_start:04d}..#{seq_end:04d}  |  left=A right=B",
            fill=(16, 24, 38),
            font=f_title,
        )

        page_items: list[dict[str, Any]] = []
        for slot, ent in enumerate(chunk):
            c = slot % cols
            r = slot // cols
            x0 = pad + c * (cell_w + col_gap)
            y0 = pad + title_h + r * (cell_h + row_gap)
            draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + cell_h - 1], fill=(255, 255, 255), outline=(203, 213, 225), width=1)

            for li, text in enumerate(ent["header_lines"][:header_lines]):
                color = (15, 23, 42) if li == 0 else ((180, 28, 28) if li == 2 else (51, 65, 85))
                draw.text((x0 + 6, y0 + 4 + li * line_h), text, fill=color, font=f_hdr)

            iy = y0 + label_h
            it = ent["item"]
            for side_idx, (path_key, tag) in enumerate((("src_path_a", "A"), ("src_path_b", "B"))):
                sx = x0 + 4 + side_idx * (img_w + inner_gap)
                draw.rectangle([sx, iy, sx + img_w - 1, iy + img_h - 1], fill=(226, 232, 240), outline=(203, 213, 225), width=1)
                im = _fit_image(Path(str(it[path_key])), img_w, img_h)
                px = sx + (img_w - im.width) // 2
                py = iy + (img_h - im.height) // 2
                canvas.paste(im, (px, py))
                _draw_badge(draw, sx + 4, iy + 4, tag, f_badge)

            item_meta = {
                "seq": int(ent["seq"]),
                "slot": int(slot),
                "sid": str(it["sid"]),
                "pair_id": str(it.get("pair_id", "")),
                "mode": str(it.get("mode", "")),
                "tiers": list(it.get("tiers") or []),
                "sha_a": str(it["sha_a"]),
                "sha_b": str(it["sha_b"]),
                "src_path_a": str(it["src_path_a"]),
                "src_path_b": str(it["src_path_b"]),
            }
            if "r2_seq" in ent:
                item_meta["r2_seq"] = int(ent["r2_seq"])
                item_meta["round1_verdict"] = str(ent["round1_verdict"])
                item_meta["round1_reason"] = str(ent["round1_reason"])
            page_items.append(item_meta)

        page_file = f"page_{page_idx + 1:03d}.jpg"
        page_path = out_dir / page_file
        canvas.save(page_path, format="JPEG", quality=jpeg_quality, subsampling=1)
        pages_meta.append(
            {
                "page_num": page_idx + 1,
                "page_file": page_file,
                "page_sha": sha256_file(page_path),
                "width": int(canvas_w),
                "height": int(canvas_h),
                "count": len(page_items),
                "items": page_items,
            }
        )

    return pages_meta


# ---------------------------------------------------------------------------
# Subcommand implementations
# ---------------------------------------------------------------------------

def build_round1(queue_path: Path, out_dir: Path) -> dict[str, Any]:
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing --out-dir: {out_dir}")
    items, queue_sha = load_queue(queue_path)
    verify_item_images(items)

    entries: list[dict[str, Any]] = []
    for seq, it in enumerate(items, 1):
        line1 = _truncate(f"#{seq:04d} | {it['sid']}", 66)
        line2 = _truncate(_format_metrics_line(it), 68)
        entries.append({"seq": seq, "item": it, "header_lines": [line1, line2]})

    out_dir.mkdir(parents=True, exist_ok=False)
    pages = _render_pages(
        entries=entries,
        out_dir=out_dir,
        cols=ROUND1_COLS,
        rows=ROUND1_ROWS,
        img_w=ROUND1_IMG_W,
        img_h=ROUND1_IMG_H,
        title_prefix="ROUND 1 REVIEW (4x5)",
        header_lines=2,
        jpeg_quality=90,
        font_title_sz=18,
        font_hdr_sz=12,
        font_badge_sz=12,
    )
    index_doc = {
        "schema": "xhs_review_sheets_round1_v1",
        "mode": "round1",
        "queue_path": str(queue_path),
        "queue_sha": queue_sha,
        "total_items": len(items),
        "per_page": ROUND1_PER_PAGE,
        "grid": [ROUND1_COLS, ROUND1_ROWS],
        "img_box": [ROUND1_IMG_W, ROUND1_IMG_H],
        "pages": pages,
    }
    write_json_atomic(out_dir / "index.json", index_doc, overwrite=False)
    return index_doc


def build_round2(queue_path: Path, round1_verdicts_path: Path, out_dir: Path) -> dict[str, Any]:
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing --out-dir: {out_dir}")
    items, queue_sha = load_queue(queue_path)
    queue_sids = {it["sid"] for it in items}
    r1_verdicts, r1_sha = load_verdicts_jsonl(
        round1_verdicts_path,
        allowed_verdicts=ALLOWED_R1_VERDICTS,
        queue_sids=queue_sids,
        label="round1",
    )
    missing_r1 = queue_sids - set(r1_verdicts.keys())
    if missing_r1:
        raise ValueError(
            f"Round 1 verdicts incomplete: {len(missing_r1)} queue sid(s) missing "
            f"(sample: {sorted(missing_r1)[:5]})"
        )

    flagged: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    for seq, it in enumerate(items, 1):
        v = r1_verdicts[it["sid"]]
        if v["verdict"] != "good":
            flagged.append((seq, it, v))

    verify_item_images([it for _seq, it, _v in flagged])

    entries: list[dict[str, Any]] = []
    for r2_seq, (orig_seq, it, v) in enumerate(flagged, 1):
        r1_verdict = str(v["verdict"])
        r1_reason = str(v.get("reason", ""))
        line1 = _truncate(f"#{orig_seq:04d} (R2 #{r2_seq:03d}) | {it['sid']} | R1={r1_verdict.upper()}", 118)
        line2 = _truncate(_format_metrics_line(it), 118)
        line3 = _truncate(f"R1 reason: {r1_reason}" if r1_reason else "R1 reason: (none)", 118)
        entries.append(
            {
                "seq": orig_seq,
                "r2_seq": r2_seq,
                "round1_verdict": r1_verdict,
                "round1_reason": r1_reason,
                "item": it,
                "header_lines": [line1, line2, line3],
            }
        )

    out_dir.mkdir(parents=True, exist_ok=False)
    pages = _render_pages(
        entries=entries,
        out_dir=out_dir,
        cols=ROUND2_COLS,
        rows=ROUND2_ROWS,
        img_w=ROUND2_IMG_W,
        img_h=ROUND2_IMG_H,
        title_prefix="ROUND 2 HIGH-RES RE-INSPECTION (2x2)",
        header_lines=3,
        jpeg_quality=92,
        font_title_sz=24,
        font_hdr_sz=16,
        font_badge_sz=18,
    )
    index_doc = {
        "schema": "xhs_review_sheets_round2_v1",
        "mode": "round2",
        "queue_path": str(queue_path),
        "queue_sha": queue_sha,
        "round1_verdicts_path": str(round1_verdicts_path),
        "round1_verdicts_sha": r1_sha,
        "total_queue_items": len(items),
        "total_items": len(entries),
        "per_page": ROUND2_PER_PAGE,
        "grid": [ROUND2_COLS, ROUND2_ROWS],
        "img_box": [ROUND2_IMG_W, ROUND2_IMG_H],
        "pages": pages,
    }
    write_json_atomic(out_dir / "index.json", index_doc, overwrite=False)
    return index_doc


def _write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> str:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    tmp = path.parent / f".tmp_{path.name}_{os.getpid()}"
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return sha256_file(path)


def aggregate_verdicts(
    queue_path: Path,
    round1_verdicts_path: Path,
    round2_verdicts_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing --out-dir: {out_dir}")

    items, queue_sha = load_queue(queue_path)
    queue_sids = {it["sid"] for it in items}

    r1, r1_sha = load_verdicts_jsonl(
        round1_verdicts_path,
        allowed_verdicts=ALLOWED_R1_VERDICTS,
        queue_sids=queue_sids,
        label="round1",
    )
    missing_r1 = queue_sids - set(r1.keys())
    if missing_r1:
        raise ValueError(
            f"Round 1 coverage violation: {len(missing_r1)} queue sid(s) missing "
            f"(sample: {sorted(missing_r1)[:5]})"
        )

    r2, r2_sha = load_verdicts_jsonl(
        round2_verdicts_path,
        allowed_verdicts=ALLOWED_R2_VERDICTS,
        queue_sids=queue_sids,
        label="round2",
    )

    r1_flagged = {sid for sid, row in r1.items() if row["verdict"] != "good"}
    missing_r2 = r1_flagged - set(r2.keys())
    if missing_r2:
        raise ValueError(
            f"Round 2 coverage violation: {len(missing_r2)} Round 1 bad/review sid(s) lack Round 2 verdict "
            f"(sample: {sorted(missing_r2)[:5]})"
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
        sid = it["sid"]
        row1 = r1[sid]
        v1 = str(row1["verdict"])
        reason1 = str(row1.get("reason", ""))
        r1_counts[v1] += 1

        row2 = r2.get(sid)
        if row2 is not None:
            v2 = str(row2["verdict"])
            reason2 = str(row2.get("reason", ""))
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

    out_dir.mkdir(parents=True, exist_ok=False)
    final_verdicts_path = out_dir / "final_verdicts.jsonl"
    final_verdicts_sha = _write_jsonl_atomic(final_verdicts_path, final_rows)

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
        write_json_atomic(out_file, doc, overwrite=False)
        file_sha = sha256_file(out_file)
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
            "round1_verdicts_path": str(round1_verdicts_path),
            "round1_verdicts_sha": r1_sha,
            "round2_verdicts_path": str(round2_verdicts_path),
            "round2_verdicts_sha": r2_sha,
            "script_sha": sha256_file(Path(__file__).resolve()),
        },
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
    write_json_atomic(out_dir / "summary.json", summary, overwrite=False)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)

    p1 = sub.add_parser("round1", help="Build 4x5 Round 1 review contact sheets.")
    p1.add_argument("--queue", type=Path, required=True, help="review_queue.json path.")
    p1.add_argument("--out-dir", type=Path, required=True, help="Output directory (must not exist).")

    p2 = sub.add_parser("round2", help="Build 2x2 high-res Round 2 re-inspection sheets for non-good items.")
    p2.add_argument("--queue", type=Path, required=True, help="review_queue.json path.")
    p2.add_argument("--round1-verdicts", type=Path, required=True, help="Round 1 verdicts JSONL.")
    p2.add_argument("--out-dir", type=Path, required=True, help="Output directory (must not exist).")

    p3 = sub.add_parser("aggregate", help="Strictly aggregate Round 1 + Round 2 verdicts into final approved sets.")
    p3.add_argument("--queue", type=Path, required=True, help="review_queue.json path.")
    p3.add_argument("--round1-verdicts", type=Path, required=True, help="Round 1 verdicts JSONL.")
    p3.add_argument("--round2-verdicts", type=Path, required=True, help="Round 2 verdicts JSONL.")
    p3.add_argument("--out-dir", type=Path, required=True, help="Output directory (must not exist).")

    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mode == "round1":
        res = build_round1(args.queue.resolve(strict=True), args.out_dir)
    elif args.mode == "round2":
        res = build_round2(
            args.queue.resolve(strict=True),
            args.round1_verdicts.resolve(strict=True),
            args.out_dir,
        )
    elif args.mode == "aggregate":
        res = aggregate_verdicts(
            args.queue.resolve(strict=True),
            args.round1_verdicts.resolve(strict=True),
            args.round2_verdicts.resolve(strict=True),
            args.out_dir,
        )
    else:
        raise ValueError(f"Unknown mode: {args.mode!r}")

    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    if hasattr(os, "umask"):
        os.umask(0o077)
    raise SystemExit(main())
