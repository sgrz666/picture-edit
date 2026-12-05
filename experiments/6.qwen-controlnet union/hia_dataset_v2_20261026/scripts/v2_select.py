"""Stable cross-shard calibration/cohort selection; never changes source media."""
import argparse
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from hia_source import inventory
from v2_pipeline import json_new


def main(args):
    sources = inventory(args.raw)
    eligible = {row["clip_id"]: row for row in sources}
    excluded = set()
    if args.calibration:
        excluded.update(("000555", "000777", "000999"))
        if args.v1_release:
            for split in ("val", "test"):
                path = Path(args.v1_release) / "manifests" / f"{split}.jsonl"
                excluded.update(json.loads(line)["clip_id"] for line in path.read_text().splitlines() if line.strip())
    if args.from_records:
        ids = {path.stem for pool in args.from_records for path in (Path(pool) / "records").glob("*.json")}
        selected = sorted(ids & eligible.keys() - excluded)
    else:
        grouped = {}
        for row in sources:
            if row["clip_id"] not in excluded:
                grouped.setdefault(row["shard"], []).append(row["clip_id"])
        selected = []
        for shard, ids in sorted(grouped.items()):
            random.Random(f"{args.seed}:{shard}").shuffle(ids)
            selected.extend(ids[:args.per_shard])
        selected.sort()
    json_new(args.out, selected)
    print(json.dumps({"selected_videos": len(selected), "excluded_video_ids": sorted(excluded),
                      "shards": len({eligible[clip]["shard"] for clip in selected}), "out": args.out}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--per-shard", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261027)
    parser.add_argument("--calibration", action="store_true")
    parser.add_argument("--v1-release")
    parser.add_argument("--from-records", action="append", default=[])
    main(parser.parse_args())
