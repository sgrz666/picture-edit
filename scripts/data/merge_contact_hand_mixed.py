#!/usr/bin/env python3
"""Merge Global/Local manifests without duplicating shared Global rows."""

import argparse
from collections import Counter
import copy
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _canonical_row(row):
    result = copy.deepcopy(row)
    for field in ("source_refs", "target", "condition", "source_condition", "context", "current_support", "regions"):
        if field not in result or result[field] is None:
            continue
        if field == "source_refs":
            result[field] = [{"sha256": entry["sha256"]} for entry in result[field]]
        else:
            result[field] = {"sha256": result[field]["sha256"]}
    return json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def merge_rows(rows):
    merged = {}
    for row in rows:
        pair_id = row["id"]
        if pair_id in merged:
            if _canonical_row(merged[pair_id]) != _canonical_row(row):
                raise ValueError(f"Conflicting duplicate manifest row: {pair_id}")
            continue
        merged[pair_id] = row
    return list(merged.values())


def _asset(path, out):
    from src.pose_edit.common import sha256_file

    return {"path": Path(os.path.relpath(path, out)).as_posix(), "sha256": sha256_file(path)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)

    from src.pose_edit.common import sha256_file

    out = args.out.resolve()
    out.mkdir()
    rows, sources = [], []
    for manifest in args.input:
        manifest = manifest.resolve(strict=True)
        sources.append({"path": str(manifest), "sha256": sha256_file(manifest)})
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for field in ("source_refs", "target", "condition", "source_condition", "context", "current_support", "regions"):
                if field not in row or row[field] is None:
                    continue
                if field == "source_refs":
                    row[field] = [_asset((manifest.parent / entry["path"]).resolve(strict=True), out) for entry in row[field]]
                else:
                    row[field] = _asset((manifest.parent / row[field]["path"]).resolve(strict=True), out)
            rows.append(row)
    rows = merge_rows(rows)
    modes = Counter(row["mode"] for row in rows)
    contexts = Counter(row.get("context_kind") for row in rows if row["mode"] == "local")
    with (out / "manifest.jsonl").open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    audit = {"sources": sources, "rows": len(rows), "modes": dict(modes),
             "local_contexts": dict(contexts), "manifest_sha256": sha256_file(out / "manifest.jsonl")}
    (out / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    main()
