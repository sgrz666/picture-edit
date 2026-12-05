"""V3 编排：pilot -> extract -> migrate -> finalize -> verify。

只抽帧配对，不跑 SMPL-X 几何、不训练、不生成训练缓存。
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(EXP_DIR / "source"))

from hia_source import inventory
from v3_body import video_body_gate
from v3_duplicates import find_duplicate_links
from v3_finalize import _pairs_v3, finalize_v3
from v3_migrate import migrate
from v3_verify import verify_v3
import v3_pipeline


DEFAULTS = {
    "raw": "/data/shangguanrz/pic-edit-datasets-test/HIA-RAW",
    "out": "/data/shangguanrz/data(to-train)/hia",
    "config": str(EXP_DIR / "configs/hia_v3_kneeup_hand_strict_v1.json"),
    "hand_model": "/data/shangguanrz/pic-edit-runtime/hia_v2_20261026/hand_landmarker.task",
    "gate_id": "hia_kneeup_v3_hand_strict_1",
    "legacy_root": "/data/shangguanrz/HIA",
}


def _json_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _quantiles(values):
    values = sorted(values)
    if not values:
        return {}
    def q(f):
        return values[max(0, min(len(values) - 1, int(len(values) * f) - 1))]
    return {"p25": q(.25), "p50": q(.50), "p75": q(.75), "p90": q(.90),
            "p99": q(.99), "max": values[-1]}


def pilot_clips(raw_root):
    rows = inventory(raw_root)
    by_shard = {}
    for row in rows:
        by_shard.setdefault(row["shard"], []).append(row)
    selected = []
    for shard in sorted(by_shard):
        shard_rows = sorted(by_shard[shard], key=lambda row: (row["uncompressed_bytes"], row["clip_id"]))
        if not shard_rows:
            continue
        picks = sorted({0, len(shard_rows) // 3, 2 * len(shard_rows) // 3, len(shard_rows) - 1})
        selected.extend(shard_rows[index] for index in picks)
    return [row["clip_id"] for row in selected]


def _pipeline_args(args, clips_file=None, per_shard=1000):
    return SimpleNamespace(
        raw=args.raw, out=str(Path(args.out) / "dense_pool"),
        hand_model=args.hand_model, config=args.config, gate_id=args.gate_id,
        sample_fps=args.sample_fps, max_frames=args.max_frames,
        max_frames_per_video=args.max_frames_per_video, min_frames=args.min_frames,
        min_gap=args.min_gap, min_body_distance=args.min_body_distance,
        delta_sec=args.delta_sec, per_shard=per_shard, clips_file=clips_file,
        limit_videos=None, workers=args.workers, queue_size=args.queue_size,
        seed=args.seed)


def run_pilot(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    clip_ids = pilot_clips(args.raw)
    clips_file = out / "pilot_clips.json"
    if clips_file.exists():
        existing = _load(clips_file)
        if existing != clip_ids:
            raise RuntimeError("existing pilot_clips.json differs")
    else:
        _json_new(clips_file, clip_ids)
    pool = out / "dense_pool"
    pool.mkdir(exist_ok=True)
    v3_pipeline.run(_pipeline_args(args, clips_file=str(clips_file), per_shard=1000))
    records = {}
    for clip in clip_ids:
        path = pool / "records" / (clip + ".json")
        if path.is_file():
            records[clip] = _load(path)
    evaluated = sum(len(record.get("evaluations", [])) for record in records.values())
    body_pass_videos = sum(1 for record in records.values()
                           if (record.get("body_gate") or {}).get("passed"))
    selected_counts, pair_counts, body_rates = [], [], []
    body_frames = body_frames_hand = 0
    both_hand_frames = 0
    for record in records.values():
        selected = record.get("frames", [])
        selected_counts.append(len(selected))
        body_rates.append((record.get("body_gate") or {}).get("body_rate", 0.))
        for evaluation in record.get("evaluations", []):
            if evaluation.get("body_full"):
                body_frames += 1
                if evaluation.get("hand_a_trainable") or evaluation.get("hand_b_trainable"):
                    body_frames_hand += 1
        both_hand_frames += sum(1 for frame in selected if frame["quality"].get("strict_subset"))
        rows = []
        for frame in selected:
            row = dict(frame)
            row["split"] = "pilot"
            rows.append(row)
        cfg = {"max_sources_per_target": 8, "min_time_gap_sec": .25,
               "min_pose_distance": .06, "min_hand_distance": .10,
               "min_face_distance": .06, "confidence_threshold": .3}
        pair_counts.append(sum(1 for _ in _pairs_v3(rows, cfg, args.seed)) if rows else 0)
    run_summaries = sorted(pool.glob("run_summary_*.json"))
    throughput = None
    if run_summaries:
        summary = _load(run_summaries[-1])
        if summary.get("elapsed_sec"):
            throughput = summary.get("evaluated_frames", 0) / summary["elapsed_sec"]
    report = {
        "schema": "hia_v3_pilot_report",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "clip_ids": len(clip_ids),
        "records": len(records),
        "evaluated_frames": evaluated,
        "body_pass_videos": body_pass_videos,
        "body_video_rate": body_pass_videos / len(records) if records else 0.,
        "body_rate_quantiles": _quantiles(body_rates),
        "selected_frames_quantiles": _quantiles(selected_counts),
        "pairs_per_video_quantiles": _quantiles(pair_counts),
        "pairs_total": int(sum(pair_counts)),
        "body_frames": body_frames,
        "body_frames_with_any_trainable_hand": body_frames_hand,
        "body_frames_any_trainable_rate": body_frames_hand / body_frames if body_frames else 0.,
        "both_hand_trainable_selected": both_hand_frames,
        "throughput_frames_per_sec": throughput,
        "stop_criteria": {
            "body_video_rate_below_35pct": (body_pass_videos / len(records) if records else 0.) < .35,
            "body_any_hand_below_12pct": (body_frames_hand / body_frames if body_frames else 0.) < .12,
        },
    }
    _json_new(out / "pilot_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def run_extract(args):
    v3_pipeline.run(_pipeline_args(args, per_shard=1000))


def run_migrate(args):
    out = Path(args.out)
    result = migrate(args.legacy_root, str(out / "dense_pool"),
                     str(out / "legacy_migration"), args.config, args.gate_id)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def run_finalize(args):
    out = Path(args.out)
    pool = out / "dense_pool"
    legacy = out / "legacy_migration"
    legacy_path = legacy / "legacy_frames.jsonl"
    frozen = {}
    if (legacy / "legacy_split.json").is_file():
        frozen = _load(legacy / "legacy_split.json")
    audit_path = Path(args.audit)
    if not audit_path.is_file():
        raise FileNotFoundError(f"missing v3 audit file: {audit_path}")
    audit = _load(audit_path)
    if audit.get("review", {}).get("passed") is not True:
        raise RuntimeError("v3 audit review has not passed; do pilot blind review first")
    duplicate_links = []
    if args.dedup:
        dedup = find_duplicate_links(str(pool), allowed_strata=None)
        duplicate_links = dedup["links"]
        _json_new(out / "provenance" / "duplicate_links.json", dedup)
    release = out / "release"
    summary = finalize_v3(str(pool), str(release), audit, seed=args.seed,
                          ratios=(.8, .1, .1), duplicate_links=duplicate_links,
                          max_sources_per_target=8, min_time_gap_sec=.25,
                          min_pose_distance=.06, min_hand_distance=.10,
                          min_face_distance=.06, confidence_threshold=.3,
                          frozen_splits=frozen, legacy_path=str(legacy_path),
                          expected_records=args.expected_records, partial=False)
    _json_new(out / "provenance" / "finalize_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def run_verify(args):
    result = verify_v3(str(Path(args.out) / "release"), check_hashes=not args.no_hashes)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--stage", required=True,
                        choices=("pilot", "extract", "migrate", "finalize", "verify"))
    parser.add_argument("--raw", default=DEFAULTS["raw"])
    parser.add_argument("--out", default=DEFAULTS["out"])
    parser.add_argument("--config", default=DEFAULTS["config"])
    parser.add_argument("--hand-model", default=DEFAULTS["hand_model"])
    parser.add_argument("--gate-id", default=DEFAULTS["gate_id"])
    parser.add_argument("--legacy-root", default=DEFAULTS["legacy_root"])
    parser.add_argument("--audit", default=str(EXP_DIR / "configs/quality_gate_audit_v3.json"))
    parser.add_argument("--sample-fps", type=float, default=15.)
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--max-frames-per-video", type=int, default=40)
    parser.add_argument("--min-frames", type=int, default=4)
    parser.add_argument("--min-gap", type=float, default=.12)
    parser.add_argument("--min-body-distance", type=float, default=.01)
    parser.add_argument("--delta-sec", type=float, default=.25)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--queue-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261103)
    parser.add_argument("--expected-records", type=int, default=25000)
    parser.add_argument("--no-dedup", dest="dedup", action="store_false")
    parser.add_argument("--no-hashes", action="store_true")
    args = parser.parse_args(argv)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if args.stage == "pilot":
        run_pilot(args)
    elif args.stage == "extract":
        run_extract(args)
    elif args.stage == "migrate":
        run_migrate(args)
    elif args.stage == "finalize":
        run_finalize(args)
    else:
        result = run_verify(args)
        raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
