#!/usr/bin/env python3
"""Rebuild S1 Global/Local region packs with non-overlapping wrist transition masks."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _asset(path, out):
    from src.pose_edit.common import sha256_file

    return {"path": Path(os.path.relpath(path, out)).as_posix(), "sha256": sha256_file(path)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)

    import torch

    from src.pose_control.contact_hand_adapter.geometry import pixel_geometry
    from src.pose_control.contact_hand_adapter.runtime import load_condition, make_local_plan
    from src.pose_control.contact_hand_adapter.training import RegionSupervision, token_regions, wrist_transition
    from src.pose_edit.common import sha256_file

    manifest = args.manifest.resolve(strict=True)
    out = args.out.resolve()
    out.mkdir()
    (out / "regions-global").mkdir()
    (out / "regions-local").mkdir()
    rows, counters = [], Counter()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        root = manifest.parent
        condition_path = (root / row["condition"]["path"]).resolve(strict=True)
        if sha256_file(condition_path) != row["condition"]["sha256"]:
            raise ValueError(f"Condition SHA mismatch for {row['id']}")
        condition = load_condition(condition_path)
        current_support = None
        if row["mode"] == "local":
            support_path = (root / row["current_support"]["path"]).resolve(strict=True)
            if sha256_file(support_path) != row["current_support"]["sha256"]:
                raise ValueError(f"Current support SHA mismatch for {row['id']}")
            support_record = torch.load(support_path, map_location="cpu", weights_only=True)
            if support_record.get("canvas_sha") != condition.canvas.fingerprint():
                raise ValueError(f"Current support canvas mismatch for {row['id']}")
            current_support = support_record["support"]
            plan = make_local_plan(condition, size=512, slots=row.get("slots"),
                                   current_support=current_support, dilation=row.get("local_dilation", 8))
            region_condition = plan.condition
            destination = out / "regions-local" / f"{row['id']}.pt"
        else:
            region_condition = condition
            destination = out / "regions-global" / f"{row['id']}.pt"
        heatmaps, hands = pixel_geometry(region_condition)
        wrists = wrist_transition(heatmaps, hands)
        torch.save({"canvas_sha": region_condition.canvas.fingerprint(), "hands": hands, "wrists": wrists}, destination)
        masks = token_regions(region_condition.canvas, RegionSupervision(hands, wrists), "cpu")
        wrist_tokens = float(masks["wrist"].sum())
        if wrist_tokens <= 0:
            counters["zero_wrist_rows"] += 1
        else:
            counters["nonzero_wrist_rows"] += 1
        counters[f"{row['mode']}_rows"] += 1
        counters["wrist_token_area"] += wrist_tokens
        for field in ("source_refs", "target", "condition", "source_condition", "context", "current_support"):
            if field not in row or row[field] is None:
                continue
            if field == "source_refs":
                row[field] = [_asset((root / entry["path"]).resolve(strict=True), out) for entry in row[field]]
            else:
                row[field] = _asset((root / row[field]["path"]).resolve(strict=True), out)
        row["regions"] = _asset(destination, out)
        rows.append(row)
    with (out / "manifest.jsonl").open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    audit = {"source_manifest": str(manifest), "source_manifest_sha256": sha256_file(manifest),
             "rows": len(rows), "counters": dict(counters), "wrist_definition": "EDT 16px ring where wrist-core dilation first exits hand support"}
    (out / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    main()
