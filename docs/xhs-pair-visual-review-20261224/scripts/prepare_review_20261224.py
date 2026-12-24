#!/usr/bin/env python3
"""Prepare Round 2 high-resolution A|B visual review assets for 2026-12-24 XHS wave.

Supports:
1. `pending/历史配对待核_20261224` candidates:
   - Maps Round 1 flagged `note_index`/`bad_frames`/`review_frames` + `cross` flags
     from `round1_overview_verdicts.jsonl` to unique `pair_id`s;
   - Merges optional prior `bad_pairs.jsonl` (144 prior-flagged pairs) so false
     positives can be re-evaluated at full resolution;
   - Merges any pairs in `pairs.jsonl.bak_20261224_visual_review` missing from
     `queue.json` (14 non-queue pairs: 3 `picv4` + 11 `picv5`);
   - Resolves frame image paths with fallback to
     `todelete/visual_review_pending_20261224/<basename>` when frames were moved.
2. Existing `review` backlog (`11` pairs: 5 `pic-v12`, 3 `pic-v11`, 3 `pic-v5`).
3. Renders >=560px/side labeled `A|B` composite sheets, `round2_index.json`, and
   chunked worklists for parallel subagent visual inspection.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

DEFAULT_QUEUE = Path("/data/shangguanrz/review_queue_pending_history_20261224/queue.json")
DEFAULT_NOTE_MANIFEST = Path(
    "/data/shangguanrz/review_queue_pending_history_20261224/note_manifest.json"
)
DEFAULT_PAIRS_BAK = Path(
    "/data/shangguanrz/datasets/xiaohongshu(single-rl)/pending/"
    "历史配对待核_20261224/pairs/pairs.jsonl.bak_20261224_visual_review"
)
DEFAULT_PRIOR_BAD = Path(
    "/data/shangguanrz/review_queue_pending_history_20261224/bad_pairs.jsonl"
)
DEFAULT_FALLBACK_DIR = Path(
    "/data/shangguanrz/xiaohongshu/raw-picures/todelete/visual_review_pending_20261224"
)
DEFAULT_V11V12_VERDICTS = Path(
    "/data/shangguanrz/xiaohongshu/review_queue_v11v12_20261222/verdicts.jsonl"
)
DEFAULT_V5_QUEUE = (
    Path(__file__).resolve().parents[2]
    / "xhs-pair-visual-review-20261222"
    / "review_queue.jsonl"
)
DEFAULT_XHS_ROOT = Path("/data/shangguanrz/xiaohongshu")
DEFAULT_OUT_DIR = Path("/data/shangguanrz/xhs_review_20261224/round2_sheets")

FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/arial.ttf",
)


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            text = line.strip()
            if not text:
                continue
            try:
                rows.append(json.loads(text))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{lineno}: {exc}") from exc
    return rows


def load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for cand in FONT_CANDIDATES:
        p = Path(cand)
        if not p.exists():
            continue
        for idx in (2, 0):
            try:
                return ImageFont.truetype(str(p), size, index=idx)
            except Exception:
                continue
        try:
            return ImageFont.truetype(str(p), size)
        except Exception:
            continue
    return ImageFont.load_default()


def resolve_frame_image_path(
    path_str: str | Path,
    fallback_dir: Path | None = DEFAULT_FALLBACK_DIR,
) -> Path:
    """Resolve an image path, falling back to `fallback_dir/<basename>` if moved."""
    primary = Path(path_str)
    if primary.exists():
        return primary
    if fallback_dir is not None:
        fallback = Path(fallback_dir) / primary.name
        if fallback.exists():
            return fallback
    raise FileNotFoundError(
        f"Image not found at primary path {primary} or fallback {fallback_dir}"
    )


def _normalize_idx_set(values: Any) -> set[int]:
    out: set[int] = set()
    if not values:
        return out
    for v in values:
        out.add(int(v))
    return out


def _extract_reason_for_idx(reason_field: Any, idx: int) -> str:
    if isinstance(reason_field, dict):
        val = reason_field.get(str(idx), reason_field.get(idx, ""))
        return str(val).strip() if val is not None else ""
    if reason_field is None:
        return ""
    return str(reason_field).strip()


def _parse_r1_verdicts(
    r1_rows: list[dict[str, Any]],
) -> tuple[dict[int, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Split Round 1 rows into note-level map and cross/pair-level map."""
    note_map: dict[int, dict[str, Any]] = {}
    cross_map: dict[str, dict[str, Any]] = {}
    for row in r1_rows:
        rtype = row.get("type")
        if rtype == "cross" or ("note_index" not in row and ("pair_id" in row or "sid" in row)):
            pid = row.get("pair_id") or row.get("sid")
            if not pid:
                raise ValueError(f"Cross/pair Round 1 row missing pair_id/sid: {row}")
            if pid.startswith("ph_"):
                pid_norm = pid[3:]
            else:
                pid_norm = pid
            cross_map[pid_norm] = row
        elif "note_index" in row:
            ni = int(row["note_index"])
            note_map[ni] = row
        else:
            raise ValueError(f"Unrecognized Round 1 verdict row schema: {row}")
    return note_map, cross_map


def collect_pending_history_r2_candidates(
    queue: list[dict[str, Any]],
    note_manifest: dict[str, Any],
    pairs_bak_rows: list[dict[str, Any]],
    r1_rows: list[dict[str, Any]],
    prior_bad_rows: list[dict[str, Any]] | None = None,
    fallback_dir: Path | None = DEFAULT_FALLBACK_DIR,
) -> list[dict[str, Any]]:
    """Collect deduplicated Round 2 candidates for `pending/历史配对待核_20261224`.

    Includes:
    1. Any pair flagged `bad` or `review` via Round 1 note-level or cross-level verdicts;
    2. All prior-flagged `bad_pairs.jsonl` entries (e.g. 144 prior-bad pairs);
    3. All pairs in `pairs_bak_rows` absent from `queue` (14 non-queue pairs).
    """
    queue_by_pid: dict[str, dict[str, Any]] = {}
    for entry in queue:
        pid = entry.get("pair_id") or entry.get("sid")
        if pid.startswith("ph_") and "pair_id" not in entry:
            pid = pid[3:]
        queue_by_pid[pid] = entry

    bak_by_pid: dict[str, dict[str, Any]] = {}
    for row in pairs_bak_rows:
        pid = row["pair_id"]
        if pid in bak_by_pid:
            raise ValueError(f"Duplicate pair_id in baseline pairs_bak: {pid}")
        bak_by_pid[pid] = row

    note_verdicts, cross_verdicts = _parse_r1_verdicts(r1_rows)

    candidates: dict[str, dict[str, Any]] = {}

    def ensure_cand(pid: str) -> dict[str, Any]:
        if pid in candidates:
            return candidates[pid]
        q_ent = queue_by_pid.get(pid)
        b_ent = bak_by_pid.get(pid)
        if b_ent is None and q_ent is None:
            raise KeyError(f"Candidate pair_id {pid} not found in pairs_bak or queue")
        pa_raw = (b_ent or q_ent).get("source_rgb_path") or (q_ent or {}).get("pa")
        pb_raw = (b_ent or q_ent).get("target_rgb_path") or (q_ent or {}).get("pb")
        note_id = (b_ent or {}).get("note_id") or (q_ent or {}).get("note", "")
        target_note_id = (
            (b_ent or {}).get("target_note_id")
            or (q_ent or {}).get("target_note")
            or note_id
        )
        fa = (b_ent or {}).get("source_frame_id") or (q_ent or {}).get("fa", "")
        fb = (b_ent or {}).get("target_frame_id") or (q_ent or {}).get("fb", "")
        source_tag = (b_ent or q_ent or {}).get("source_tag", "")
        sid = (q_ent or {}).get("sid") or f"ph_{pid}"

        pa_resolved = str(resolve_frame_image_path(pa_raw, fallback_dir=fallback_dir))
        pb_resolved = str(resolve_frame_image_path(pb_raw, fallback_dir=fallback_dir))

        cand = {
            "scope": "pending_history",
            "sid": sid,
            "pair_id": pid,
            "source_tag": source_tag,
            "note_id": note_id,
            "target_note_id": target_note_id,
            "fa": fa,
            "fb": fb,
            "pa": pa_resolved,
            "pb": pb_resolved,
            "origins": [],
            "r1_verdict": "good",
            "r1_flags": [],
        }
        candidates[pid] = cand
        return cand

    # 1. Round 1 note-level flags
    for nd in note_manifest.get("notes", []):
        ni = int(nd["note_index"])
        vd = note_verdicts.get(ni)
        if vd is None:
            continue
        bad_idxs = _normalize_idx_set(vd.get("bad_frames"))
        rev_idxs = _normalize_idx_set(vd.get("review_frames"))
        if not bad_idxs and not rev_idxs:
            continue
        reasons = vd.get("reason")
        for p in nd.get("pairs", []):
            a_idx = int(p["a_idx"])
            b_idx = int(p["b_idx"])
            hit_bad = [i for i in (a_idx, b_idx) if i in bad_idxs]
            hit_rev = [i for i in (a_idx, b_idx) if i in rev_idxs]
            if not hit_bad and not hit_rev:
                continue
            pid = p["pair_id"]
            cand = ensure_cand(pid)
            if "r1_flagged" not in cand["origins"]:
                cand["origins"].append("r1_flagged")
            if hit_bad:
                cand["r1_verdict"] = "bad"
            elif cand["r1_verdict"] != "bad":
                cand["r1_verdict"] = "review"
            for side, idx in (("A", a_idx), ("B", b_idx)):
                if idx in bad_idxs:
                    cand["r1_flags"].append(
                        f"r1:note{ni}:f{idx}({side}):bad:{_extract_reason_for_idx(reasons, idx)}"
                    )
                elif idx in rev_idxs:
                    cand["r1_flags"].append(
                        f"r1:note{ni}:f{idx}({side}):review:{_extract_reason_for_idx(reasons, idx)}"
                    )

    # 2. Round 1 cross / pair-level flags
    for pid, row in cross_verdicts.items():
        v = row.get("verdict")
        if v in ("bad", "review"):
            cand = ensure_cand(pid)
            if "r1_cross_flagged" not in cand["origins"]:
                cand["origins"].append("r1_cross_flagged")
            if v == "bad" or cand["r1_verdict"] != "bad":
                cand["r1_verdict"] = v
            cand["r1_flags"].append(f"r1:cross:{v}:{row.get('reason', '')}")

    # 3. Prior bad_pairs.jsonl (e.g. 144 prior-flagged pairs)
    for row in prior_bad_rows or []:
        pid = row.get("pair_id")
        if not pid:
            sid = row.get("sid", "")
            pid = sid[3:] if sid.startswith("ph_") else sid
        cand = ensure_cand(pid)
        if "prior_bad" not in cand["origins"]:
            cand["origins"].append("prior_bad")
        cand["r1_flags"].append(f"prior_bad:{row.get('reason', '')}")

    # 4. Non-queue pairs in pairs_bak_rows (14 pairs: picv4 + picv5)
    for pid, row in bak_by_pid.items():
        if pid not in queue_by_pid:
            cand = ensure_cand(pid)
            if "non_queue" not in cand["origins"]:
                cand["origins"].append("non_queue")
            cand["r1_flags"].append(f"non_queue:{row.get('source_tag', '')}")

    # Preserve deterministic baseline ordering (then any extra sorted)
    order = {row["pair_id"]: idx for idx, row in enumerate(pairs_bak_rows)}
    return sorted(
        candidates.values(),
        key=lambda c: (order.get(c["pair_id"], 10**9), c["pair_id"]),
    )


def _find_pair_ab_images(pair_dir: Path) -> tuple[Path, Path]:
    if not pair_dir.is_dir():
        raise FileNotFoundError(f"Pair directory not found: {pair_dir}")
    a_files = sorted(pair_dir.glob("a_*.jpg")) or sorted(pair_dir.glob("a_*.*"))
    b_files = sorted(pair_dir.glob("b_*.jpg")) or sorted(pair_dir.glob("b_*.*"))
    if not a_files or not b_files:
        raise FileNotFoundError(f"Missing a_*/b_* images in {pair_dir}")
    return a_files[0], b_files[0]


def collect_backlog_review_items(
    v11v12_verdicts: list[dict[str, Any]],
    v5_queue_rows: list[dict[str, Any]],
    xhs_root: Path = DEFAULT_XHS_ROOT,
) -> list[dict[str, Any]]:
    """Collect the 11 existing `review` backlog items (pic-v12: 5, pic-v11: 3, pic-v5: 3)."""
    items: list[dict[str, Any]] = []

    for row in v11v12_verdicts:
        if row.get("verdict") != "review":
            continue
        batch_num = int(row["batch"])
        tier = row["tier"]
        pid = row["pair_id"]
        if batch_num == 12:
            source_batch = "pic-v12"
            pair_dir = xhs_root / "raw-picures" / "pic-v12" / "pairs" / tier / pid
        elif batch_num == 11:
            source_batch = "pic-v11"
            active_dir = xhs_root / "raw-picures" / "pic-v11" / "pairs" / tier / pid
            todelete_dir = (
                xhs_root
                / "raw-picures"
                / "pic-v11"
                / "todelete"
                / "visual_review_20261222"
                / "two"
                / tier
                / pid
            )
            pair_dir = active_dir if active_dir.is_dir() else todelete_dir
        else:
            raise ValueError(f"Unexpected batch in v11v12_verdicts: {row}")

        pa, pb = _find_pair_ab_images(pair_dir)
        items.append(
            {
                "scope": "backlog_review",
                "source_batch": source_batch,
                "batch": row["batch"],
                "tier": tier,
                "set": tier,
                "sid": row["sid"],
                "pair_id": pid,
                "source_tag": source_batch,
                "note_id": row.get("note_id", ""),
                "target_note_id": row.get("note_id", ""),
                "fa": row.get("a", pa.name),
                "fb": row.get("b", pb.name),
                "pa": str(pa),
                "pb": str(pb),
                "origins": ["backlog_review"],
                "r1_verdict": "review",
                "r1_flags": [f"prior_review:{row.get('reason', '')}"],
            }
        )

    for row in v5_queue_rows:
        if row.get("verdict") != "review":
            continue
        pid = row["pair_id"]
        pair_dir = (
            xhs_root / "raw-picures" / "pic-v5" / "one" / "pairs-final" / "rl" / pid
        )
        pa, pb = _find_pair_ab_images(pair_dir)
        items.append(
            {
                "scope": "backlog_review",
                "source_batch": "pic-v5",
                "batch": row.get("batch", "v5"),
                "tier": row.get("tier", "v5_one"),
                "set": row.get("set", "rl"),
                "sid": row["sid"],
                "pair_id": pid,
                "source_tag": "pic-v5",
                "note_id": row.get("note_a", ""),
                "target_note_id": row.get("note_b", row.get("note_a", "")),
                "fa": row.get("frame_a", pa.stem),
                "fb": row.get("frame_b", pb.stem),
                "pa": str(pa),
                "pb": str(pb),
                "origins": ["backlog_review"],
                "r1_verdict": "review",
                "r1_flags": [f"prior_review:{row.get('reason', '')}"],
            }
        )

    return items


def render_ab_sheet(
    item: dict[str, Any],
    out_path: Path,
    side_height: int = 560,
    quality: int = 92,
) -> dict[str, Any]:
    """Render a single >=560px/side high-res A|B composite verification sheet."""
    if side_height < 560:
        raise ValueError(f"side_height must be >= 560px per SPEC, got {side_height}")

    pad, gap, header_h, footer_h = 12, 12, 40, 32
    with Image.open(item["pa"]) as raw_a:
        ia = ImageOps.exif_transpose(raw_a).convert("RGB")
    with Image.open(item["pb"]) as raw_b:
        ib = ImageOps.exif_transpose(raw_b).convert("RGB")

    wa = max(1, int(round(ia.width * side_height / ia.height)))
    wb = max(1, int(round(ib.width * side_height / ib.height)))
    ia = ia.resize((wa, side_height), Image.LANCZOS)
    ib = ib.resize((wb, side_height), Image.LANCZOS)

    width = pad * 2 + wa + gap + wb
    height = pad + header_h + side_height + footer_h + pad
    sheet = Image.new("RGB", (width, height), (250, 250, 250))
    draw = ImageDraw.Draw(sheet)
    font_body = load_font(15)
    font_title = load_font(18)

    origins = ",".join(item.get("origins", []))
    tag = item.get("source_batch") or item.get("source_tag") or ""
    header = (
        f"[{item['scope']}] {tag}  {item['pair_id']}  "
        f"({origins})  A:{str(item.get('fa', ''))[-20:]}  B:{str(item.get('fb', ''))[-20:]}"
    )
    draw.text((pad, 10), header[:160], fill=(15, 15, 15), font=font_title)

    xa = pad
    xb = pad + wa + gap
    y = pad + header_h
    sheet.paste(ia, (xa, y))
    sheet.paste(ib, (xb, y))
    draw.rectangle([xa, y, xa + wa - 1, y + side_height - 1], outline=(180, 180, 180))
    draw.rectangle([xb, y, xb + wb - 1, y + side_height - 1], outline=(180, 180, 180))

    draw.rectangle([xa + 2, y + 2, xa + 30, y + 26], fill=(20, 20, 20))
    draw.text((xa + 8, y + 4), "A", fill=(255, 255, 0), font=font_title)
    draw.rectangle([xb + 2, y + 2, xb + 30, y + 26], fill=(20, 20, 20))
    draw.text((xb + 8, y + 4), "B", fill=(255, 255, 0), font=font_title)

    flags_text = " | ".join(str(x) for x in item.get("r1_flags", []))
    draw.text((pad, y + side_height + 6), flags_text[:200], fill=(110, 20, 20), font=font_body)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=quality, optimize=True)
    return {
        **item,
        "sheet": str(out_path),
        "sheet_name": out_path.name,
        "side_height": side_height,
        "sheet_size": [width, height],
    }


def write_worklists(
    entries: list[dict[str, Any]],
    out_dir: Path,
    chunk_size: int = 25,
) -> dict[str, Any]:
    """Write `round2_index.json` and chunked Round 2 worklists."""
    out_dir.mkdir(parents=True, exist_ok=True)
    wl_dir = out_dir / "worklists"
    wl_dir.mkdir(parents=True, exist_ok=True)
    for old in wl_dir.glob("chunk_*.json"):
        old.unlink()

    index_path = out_dir / "round2_index.json"
    index_path.write_text(
        json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    chunks = [entries[i : i + chunk_size] for i in range(0, len(entries), chunk_size)]
    manifest: list[dict[str, Any]] = []
    for idx, ch in enumerate(chunks, 1):
        cpath = wl_dir / f"chunk_{idx:03d}.json"
        cpath.write_text(json.dumps(ch, ensure_ascii=False, indent=1), encoding="utf-8")
        manifest.append(
            {
                "chunk": cpath.name,
                "path": str(cpath),
                "n": len(ch),
                "scopes": sorted({e["scope"] for e in ch}),
            }
        )
    (wl_dir / "index.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return {
        "total_items": len(entries),
        "chunks": len(chunks),
        "index_path": str(index_path),
        "worklists_dir": str(wl_dir),
    }


def build_round2_assets(
    items: list[dict[str, Any]],
    out_dir: Path,
    side_height: int = 560,
    chunk_size: int = 25,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Render all Round 2 `A|B` sheets (or plan in dry-run) and write worklists."""
    sheets_dir = out_dir / "sheets"
    entries: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        safe_scope = item["scope"]
        fname = f"r2_{idx:04d}_{safe_scope}_{item['pair_id']}.jpg"
        sheet_path = sheets_dir / fname
        if dry_run:
            entries.append(
                {
                    **item,
                    "sheet": str(sheet_path),
                    "sheet_name": fname,
                    "side_height": side_height,
                }
            )
        else:
            entries.append(render_ab_sheet(item, sheet_path, side_height=side_height))
    summary = write_worklists(entries, out_dir=out_dir, chunk_size=chunk_size)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Prepare Round 2 high-res A|B sheets and worklists for 2026-12-24 XHS visual review."
    )
    ap.add_argument(
        "--mode",
        choices=("pending_history", "backlog", "all"),
        default="all",
        help="Which candidate set(s) to include.",
    )
    ap.add_argument("--r1-verdicts", type=Path, default=None, help="Path to round1_overview_verdicts.jsonl")
    ap.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    ap.add_argument("--note-manifest", type=Path, default=DEFAULT_NOTE_MANIFEST)
    ap.add_argument("--pairs-bak", type=Path, default=DEFAULT_PAIRS_BAK)
    ap.add_argument("--prior-bad", type=Path, default=DEFAULT_PRIOR_BAD)
    ap.add_argument("--fallback-dir", type=Path, default=DEFAULT_FALLBACK_DIR)
    ap.add_argument("--v11v12-verdicts", type=Path, default=DEFAULT_V11V12_VERDICTS)
    ap.add_argument("--v5-queue", type=Path, default=DEFAULT_V5_QUEUE)
    ap.add_argument("--xhs-root", type=Path, default=DEFAULT_XHS_ROOT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--side-height", type=int, default=560)
    ap.add_argument("--chunk-size", type=int, default=25)
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    all_items: list[dict[str, Any]] = []

    if args.mode in ("pending_history", "all"):
        if args.r1_verdicts is None:
            raise ValueError("--r1-verdicts is required for mode pending_history/all")
        queue = load_json(args.queue)
        nm = load_json(args.note_manifest)
        pairs_bak = load_jsonl(args.pairs_bak)
        r1_rows = load_jsonl(args.r1_verdicts)
        prior_bad = load_jsonl(args.prior_bad) if args.prior_bad and args.prior_bad.exists() else []
        ph_items = collect_pending_history_r2_candidates(
            queue=queue,
            note_manifest=nm,
            pairs_bak_rows=pairs_bak,
            r1_rows=r1_rows,
            prior_bad_rows=prior_bad,
            fallback_dir=args.fallback_dir,
        )
        all_items.extend(ph_items)

    if args.mode in ("backlog", "all"):
        v11v12 = load_jsonl(args.v11v12_verdicts)
        v5q = load_jsonl(args.v5_queue)
        backlog_items = collect_backlog_review_items(
            v11v12_verdicts=v11v12,
            v5_queue_rows=v5q,
            xhs_root=args.xhs_root,
        )
        all_items.extend(backlog_items)

    summary = build_round2_assets(
        all_items,
        out_dir=args.out_dir,
        side_height=args.side_height,
        chunk_size=args.chunk_size,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
