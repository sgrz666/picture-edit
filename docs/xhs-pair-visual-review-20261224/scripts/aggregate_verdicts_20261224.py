#!/usr/bin/env python3
"""Aggregate Round 1 and Round 2 visual review verdicts for 2026-12-24 XHS wave.

Produces:
1. `pending_history_final_verdicts.jsonl` (exact 2,580 lines, no missing,
   no duplicate, `verdict in {"good", "bad"}`, 0 `"review"`).
2. `backlog_review_verdicts.jsonl` (exact 11 lines: 5 `pic-v12` + 3 `pic-v11`
   + 3 `pic-v5`, `verdict in {"good", "bad"}`, 0 `"review"`).

Enforces completeness and zero-`review` invariants, raising `ValueError` (and
exiting non-zero in CLI) if any pair is missing, duplicated, or left `"review"`.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

VALID_FINAL_VERDICTS = frozenset({"good", "bad"})
VALID_R1_VERDICTS = frozenset({"good", "bad", "review"})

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
DEFAULT_V11V12_VERDICTS = Path(
    "/data/shangguanrz/xiaohongshu/review_queue_v11v12_20261222/verdicts.jsonl"
)
DEFAULT_REVIEW_DIR = Path(__file__).resolve().parents[1]
DEFAULT_V5_QUEUE = (
    Path(__file__).resolve().parents[2]
    / "xhs-pair-visual-review-20261222"
    / "review_queue.jsonl"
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


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp_agg")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    atomic_write_text(path, content)


def _norm_pid(row: dict[str, Any]) -> str:
    pid = row.get("pair_id")
    if pid:
        return str(pid)
    sid = str(row.get("sid", ""))
    if sid.startswith("ph_"):
        return sid[3:]
    return sid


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


def resolve_r1_pair_verdicts(
    queue: list[dict[str, Any]],
    note_manifest: dict[str, Any],
    r1_rows: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Resolve Round 1 note-level + cross-level verdicts to every queue pair."""
    expected_notes = {int(n["note_index"]): n for n in note_manifest.get("notes", [])}
    note_pair_ids = {
        p["pair_id"] for n in expected_notes.values() for p in n.get("pairs", [])
    }
    queue_pids: set[str] = set()
    for ent in queue:
        pid = _norm_pid(ent)
        if pid in queue_pids:
            raise ValueError(f"Duplicate pair_id in queue.json: {pid}")
        queue_pids.add(pid)

    expected_cross_pids = queue_pids - note_pair_ids

    note_verdicts: dict[int, dict[str, Any]] = {}
    cross_verdicts: dict[str, dict[str, Any]] = {}
    for row in r1_rows:
        rtype = row.get("type")
        if rtype == "cross" or ("note_index" not in row and ("pair_id" in row or "sid" in row)):
            pid = _norm_pid(row)
            if not pid:
                raise ValueError(f"Round 1 cross row missing pair_id/sid: {row}")
            if pid in cross_verdicts:
                raise ValueError(f"Duplicate Round 1 cross verdict for pair_id: {pid}")
            v = row.get("verdict")
            if v not in VALID_R1_VERDICTS:
                raise ValueError(
                    f"Invalid Round 1 cross verdict {v!r} for {pid}; expected {sorted(VALID_R1_VERDICTS)}"
                )
            cross_verdicts[pid] = row
        elif "note_index" in row:
            ni = int(row["note_index"])
            if ni not in expected_notes:
                raise ValueError(f"Unknown note_index {ni} in Round 1 verdicts")
            if ni in note_verdicts:
                raise ValueError(f"Duplicate Round 1 verdict for note_index {ni}")
            note_verdicts[ni] = row
        else:
            raise ValueError(f"Unrecognized Round 1 verdict row: {row}")

    missing_notes = sorted(set(expected_notes) - set(note_verdicts))
    if missing_notes:
        raise ValueError(
            f"Missing {len(missing_notes)} Round 1 note verdicts: {missing_notes[:10]}"
        )

    missing_cross = sorted(expected_cross_pids - set(cross_verdicts))
    if missing_cross:
        raise ValueError(
            f"Missing {len(missing_cross)} Round 1 cross verdicts: {missing_cross[:10]}"
        )

    extra_cross = sorted(set(cross_verdicts) - expected_cross_pids)
    if extra_cross:
        raise ValueError(
            f"Unexpected Round 1 cross verdicts not in cross set: {extra_cross[:10]}"
        )

    pair_map: dict[str, dict[str, Any]] = {}
    for ni, nd in sorted(expected_notes.items()):
        vd = note_verdicts[ni]
        bad_idxs = _normalize_idx_set(vd.get("bad_frames"))
        rev_idxs = _normalize_idx_set(vd.get("review_frames"))
        reasons = vd.get("reason")
        for p in nd.get("pairs", []):
            pid = p["pair_id"]
            if pid in pair_map:
                raise ValueError(f"Duplicate pair_id {pid} in note_manifest")
            a_idx = int(p["a_idx"])
            b_idx = int(p["b_idx"])
            hit_bad = [i for i in (a_idx, b_idx) if i in bad_idxs]
            hit_rev = [i for i in (a_idx, b_idx) if i in rev_idxs]
            if hit_bad:
                verdict = "bad"
            elif hit_rev:
                verdict = "review"
            else:
                verdict = "good"
            parts: list[str] = []
            for idx in hit_bad or hit_rev:
                msg = _extract_reason_for_idx(reasons, idx)
                if msg and msg not in parts:
                    parts.append(msg)
            pair_map[pid] = {
                "verdict": verdict,
                "reason": "; ".join(parts),
                "source": "round1_note",
            }

    for pid in sorted(expected_cross_pids):
        row = cross_verdicts[pid]
        if pid in pair_map:
            raise ValueError(f"Pair {pid} appears in both note_manifest and cross")
        pair_map[pid] = {
            "verdict": row["verdict"],
            "reason": str(row.get("reason", "")).strip(),
            "source": "round1_cross",
        }

    stats = {
        "notes_expected": len(expected_notes),
        "notes_judged": len(note_verdicts),
        "cross_expected": len(expected_cross_pids),
        "cross_judged": len(cross_verdicts),
        "queue_pairs": len(queue_pids),
        "r1_verdict_counts": dict(Counter(v["verdict"] for v in pair_map.values())),
    }
    return pair_map, stats


def aggregate_pending_history_verdicts(
    pairs_bak_rows: list[dict[str, Any]],
    queue: list[dict[str, Any]],
    note_manifest: dict[str, Any],
    r1_rows: list[dict[str, Any]],
    r2_rows: list[dict[str, Any]],
    prior_bad_rows: list[dict[str, Any]] | None = None,
    expected_count: int | None = 2580,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Produce complete, duplicate-free, zero-`review` verdicts for pending_history."""
    bak_by_pid: dict[str, dict[str, Any]] = {}
    for row in pairs_bak_rows:
        pid = row["pair_id"]
        if pid in bak_by_pid:
            raise ValueError(f"Duplicate pair_id in baseline pairs_bak: {pid}")
        bak_by_pid[pid] = row

    if expected_count is not None and len(bak_by_pid) != expected_count:
        raise ValueError(
            f"Baseline pairs_bak count mismatch: expected {expected_count}, got {len(bak_by_pid)}"
        )

    queue_by_pid: dict[str, dict[str, Any]] = {}
    for ent in queue:
        pid = _norm_pid(ent)
        queue_by_pid[pid] = ent

    r1_pair_map, r1_stats = resolve_r1_pair_verdicts(queue, note_manifest, r1_rows)

    prior_bad_pids: set[str] = set()
    for row in prior_bad_rows or []:
        pid = _norm_pid(row)
        if pid not in bak_by_pid:
            raise ValueError(f"Prior bad pair_id {pid} not found in baseline pairs_bak")
        prior_bad_pids.add(pid)

    non_queue_pids = set(bak_by_pid) - set(queue_by_pid)
    r1_flagged_pids = {
        pid for pid, info in r1_pair_map.items() if info["verdict"] in ("bad", "review")
    }
    r2_required_pids = r1_flagged_pids | prior_bad_pids | non_queue_pids

    # Parse Round 2 verdicts belonging to pending_history
    r2_ph_map: dict[str, dict[str, Any]] = {}
    for row in r2_rows:
        scope = row.get("scope")
        if scope is not None and scope != "pending_history":
            continue
        pid = _norm_pid(row)
        sid = str(row.get("sid", ""))
        if scope is None:
            # Combined Round 2 file without explicit scope: match pending_history pairs
            if pid not in bak_by_pid and not sid.startswith("ph_"):
                continue
        if pid not in bak_by_pid:
            raise ValueError(f"Round 2 pending_history verdict for unknown pair_id: {pid}")
        if pid in r2_ph_map:
            raise ValueError(f"Duplicate Round 2 verdict for pending_history pair_id: {pid}")
        v = row.get("verdict")
        if v not in VALID_FINAL_VERDICTS:
            raise ValueError(
                f"Invalid/non-final Round 2 verdict {v!r} for {pid}; "
                f"must be in {sorted(VALID_FINAL_VERDICTS)} (0 'review' allowed)"
            )
        r2_ph_map[pid] = row

    missing_r2 = sorted(r2_required_pids - set(r2_ph_map))
    if missing_r2:
        raise ValueError(
            f"Missing {len(missing_r2)} Round 2 verdicts for required pending_history "
            f"candidates: {missing_r2[:10]}"
        )

    final_rows: list[dict[str, Any]] = []
    overturned_from_prior_bad = 0
    overturned_from_r1 = 0
    source_counts: Counter[str] = Counter()

    for base in pairs_bak_rows:
        pid = base["pair_id"]
        q_ent = queue_by_pid.get(pid, {})
        sid = q_ent.get("sid") or f"ph_{pid}"

        if pid in r2_ph_map:
            r2 = r2_ph_map[pid]
            verdict = r2["verdict"]
            reason = str(r2.get("reason", "")).strip()
            verdict_source = "round2_ab"
            if pid in prior_bad_pids and verdict == "good":
                overturned_from_prior_bad += 1
            if pid in r1_flagged_pids and verdict == "good":
                overturned_from_r1 += 1
        else:
            r1 = r1_pair_map.get(pid)
            if r1 is None:
                raise ValueError(f"Pair {pid} missing both Round 1 and Round 2 verdicts")
            verdict = r1["verdict"]
            reason = r1["reason"]
            verdict_source = "round1_clean"

        if verdict not in VALID_FINAL_VERDICTS:
            raise ValueError(
                f"Final verdict for {pid} is {verdict!r}; zero 'review' backlog allowed"
            )

        source_counts[verdict_source] += 1
        final_rows.append(
            {
                "sid": sid,
                "pair_id": pid,
                "source_tag": base.get("source_tag", ""),
                "note_id": base.get("note_id", ""),
                "target_note_id": base.get("target_note_id", base.get("note_id", "")),
                "fa": base.get("source_frame_id", ""),
                "fb": base.get("target_frame_id", ""),
                "pa": base.get("source_rgb_path", ""),
                "pb": base.get("target_rgb_path", ""),
                "verdict": verdict,
                "reason": reason,
                "verdict_source": verdict_source,
            }
        )

    if len(final_rows) != len(bak_by_pid):
        raise ValueError(
            f"Completeness assertion failed: {len(final_rows)} != {len(bak_by_pid)}"
        )

    verdict_counts = Counter(r["verdict"] for r in final_rows)
    if verdict_counts.get("review", 0) != 0:
        raise ValueError("Zero-review invariant violated in pending_history output")

    summary = {
        "total_pairs": len(final_rows),
        "good": verdict_counts["good"],
        "bad": verdict_counts["bad"],
        "review": 0,
        "r2_required": len(r2_required_pids),
        "r1_flagged": len(r1_flagged_pids),
        "prior_bad": len(prior_bad_pids),
        "non_queue": len(non_queue_pids),
        "overturned_from_prior_bad_to_good": overturned_from_prior_bad,
        "overturned_from_r1_to_good": overturned_from_r1,
        "verdict_sources": dict(source_counts),
        "r1_stats": r1_stats,
    }
    return final_rows, summary


def aggregate_backlog_review_verdicts(
    v11v12_verdicts: list[dict[str, Any]],
    v5_queue_rows: list[dict[str, Any]],
    r2_rows: list[dict[str, Any]],
    expected_counts: dict[str, int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Aggregate Round 2 final verdicts for the 11 `review` backlog pairs."""
    if expected_counts is None:
        expected_counts = {"pic-v12": 5, "pic-v11": 3, "pic-v5": 3}

    expected_items: list[dict[str, Any]] = []
    for row in v11v12_verdicts:
        if row.get("verdict") != "review":
            continue
        batch_num = int(row["batch"])
        if batch_num == 12:
            src_batch = "pic-v12"
        elif batch_num == 11:
            src_batch = "pic-v11"
        else:
            raise ValueError(f"Unexpected batch in v11v12_verdicts: {row}")
        expected_items.append(
            {
                "sid": row["sid"],
                "pair_id": row["pair_id"],
                "source_batch": src_batch,
                "batch": row["batch"],
                "tier": row["tier"],
                "set": row["tier"],
                "note_id": row.get("note_id", ""),
                "a": row.get("a", ""),
                "b": row.get("b", ""),
            }
        )

    for row in v5_queue_rows:
        if row.get("verdict") != "review":
            continue
        expected_items.append(
            {
                "sid": row["sid"],
                "pair_id": row["pair_id"],
                "source_batch": "pic-v5",
                "batch": row.get("batch", "v5"),
                "tier": row.get("tier", "v5_one"),
                "set": row.get("set", "rl"),
                "note_id": row.get("note_a", ""),
                "a": row.get("frame_a", ""),
                "b": row.get("frame_b", ""),
            }
        )

    by_batch_count = Counter(it["source_batch"] for it in expected_items)
    for batch_name, exp_n in expected_counts.items():
        if by_batch_count[batch_name] != exp_n:
            raise ValueError(
                f"Expected {exp_n} review backlog items for {batch_name}, "
                f"found {by_batch_count[batch_name]}"
            )

    expected_by_sid = {it["sid"]: it for it in expected_items}
    if len(expected_by_sid) != len(expected_items):
        raise ValueError("Duplicate sid in expected backlog items")
    expected_by_pid = {it["pair_id"]: it for it in expected_items}
    pid_unique = len(expected_by_pid) == len(expected_items)

    r2_backlog_by_sid: dict[str, dict[str, Any]] = {}
    for row in r2_rows:
        scope = row.get("scope")
        if scope is not None and scope != "backlog_review":
            continue
        sid = row.get("sid")
        pid = row.get("pair_id")
        matched_sid: str | None = None
        if sid and sid in expected_by_sid:
            matched_sid = sid
        elif scope == "backlog_review" and pid and pid_unique and pid in expected_by_pid:
            matched_sid = expected_by_pid[pid]["sid"]
        elif scope == "backlog_review":
            raise ValueError(f"Unknown backlog_review verdict row: {row}")
        else:
            continue

        if matched_sid in r2_backlog_by_sid:
            raise ValueError(f"Duplicate Round 2 backlog verdict for {matched_sid}")
        v = row.get("verdict")
        if v not in VALID_FINAL_VERDICTS:
            raise ValueError(
                f"Invalid/non-final backlog verdict {v!r} for {matched_sid}; "
                f"must be in {sorted(VALID_FINAL_VERDICTS)}"
            )
        r2_backlog_by_sid[matched_sid] = row

    missing = sorted(set(expected_by_sid) - set(r2_backlog_by_sid))
    if missing:
        raise ValueError(f"Missing {len(missing)} backlog Round 2 verdicts: {missing}")

    final_rows: list[dict[str, Any]] = []
    for it in expected_items:
        r2 = r2_backlog_by_sid[it["sid"]]
        final_rows.append(
            {
                **it,
                "verdict": r2["verdict"],
                "reason": str(r2.get("reason", "")).strip(),
                "verdict_source": "round2_ab",
            }
        )

    counts_by_batch: dict[str, dict[str, int]] = {}
    for bname in sorted(by_batch_count):
        sub = [r for r in final_rows if r["source_batch"] == bname]
        counts_by_batch[bname] = {
            "total": len(sub),
            "good": sum(1 for r in sub if r["verdict"] == "good"),
            "bad": sum(1 for r in sub if r["verdict"] == "bad"),
        }

    summary = {
        "total_pairs": len(final_rows),
        "good": sum(1 for r in final_rows if r["verdict"] == "good"),
        "bad": sum(1 for r in final_rows if r["verdict"] == "bad"),
        "review": 0,
        "by_batch": counts_by_batch,
    }
    return final_rows, summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Aggregate Round 1 + Round 2 verdicts with strict completeness assertions."
    )
    ap.add_argument(
        "--r1-verdicts",
        type=Path,
        default=DEFAULT_REVIEW_DIR / "round1_overview_verdicts.jsonl",
    )
    ap.add_argument(
        "--r2-verdicts",
        type=Path,
        default=DEFAULT_REVIEW_DIR / "round2_ab_verdicts.jsonl",
    )
    ap.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    ap.add_argument("--note-manifest", type=Path, default=DEFAULT_NOTE_MANIFEST)
    ap.add_argument("--pairs-bak", type=Path, default=DEFAULT_PAIRS_BAK)
    ap.add_argument("--prior-bad", type=Path, default=DEFAULT_PRIOR_BAD)
    ap.add_argument("--v11v12-verdicts", type=Path, default=DEFAULT_V11V12_VERDICTS)
    ap.add_argument("--v5-queue", type=Path, default=DEFAULT_V5_QUEUE)
    ap.add_argument(
        "--out-pending",
        type=Path,
        default=DEFAULT_REVIEW_DIR / "pending_history_final_verdicts.jsonl",
    )
    ap.add_argument(
        "--out-backlog",
        type=Path,
        default=DEFAULT_REVIEW_DIR / "backlog_review_verdicts.jsonl",
    )
    ap.add_argument("--out-summary", type=Path, default=None)
    ap.add_argument(
        "--expected-pending-count",
        type=int,
        default=2580,
        help="Expected baseline pair count for pending_history (0 to disable).",
    )
    ap.add_argument("--skip-pending", action="store_true")
    ap.add_argument("--skip-backlog", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    r2_rows = load_jsonl(args.r2_verdicts)
    result: dict[str, Any] = {}

    if not args.skip_pending:
        queue = load_json(args.queue)
        nm = load_json(args.note_manifest)
        pairs_bak = load_jsonl(args.pairs_bak)
        r1_rows = load_jsonl(args.r1_verdicts)
        prior_bad = (
            load_jsonl(args.prior_bad) if args.prior_bad and args.prior_bad.exists() else []
        )
        exp_cnt = None if args.expected_pending_count <= 0 else args.expected_pending_count
        ph_rows, ph_summary = aggregate_pending_history_verdicts(
            pairs_bak_rows=pairs_bak,
            queue=queue,
            note_manifest=nm,
            r1_rows=r1_rows,
            r2_rows=r2_rows,
            prior_bad_rows=prior_bad,
            expected_count=exp_cnt,
        )
        atomic_write_jsonl(args.out_pending, ph_rows)
        result["pending_history"] = ph_summary
        result["out_pending"] = str(args.out_pending)

    if not args.skip_backlog:
        v11v12 = load_jsonl(args.v11v12_verdicts)
        v5q = load_jsonl(args.v5_queue)
        bl_rows, bl_summary = aggregate_backlog_review_verdicts(
            v11v12_verdicts=v11v12,
            v5_queue_rows=v5q,
            r2_rows=r2_rows,
        )
        atomic_write_jsonl(args.out_backlog, bl_rows)
        result["backlog_review"] = bl_summary
        result["out_backlog"] = str(args.out_backlog)

    if args.out_summary is not None:
        atomic_write_text(
            args.out_summary, json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        )

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
