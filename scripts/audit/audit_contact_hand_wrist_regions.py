#!/usr/bin/env python3
"""Audit tokenized wrist coverage and token-area distributions row by row."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def summarize_wrist_rows(rows):
    import numpy as np

    areas = [float(row["wrist_tokens"]) for row in rows]
    nonzero = [area for area in areas if area > 0]
    groups = {}
    for row in rows:
        key = "/".join(str(row[name]) for name in ("mode", "context_kind", "category", "motion_bin", "subject"))
        group = groups.setdefault(key, {"rows": 0, "nonzero_wrist_rows": 0, "wrist_token_area": 0.})
        group["rows"] += 1
        group["nonzero_wrist_rows"] += int(row["wrist_tokens"] > 0)
        group["wrist_token_area"] += row["wrist_tokens"]
    quantiles = {}
    if nonzero:
        values = np.quantile(nonzero, [0, .1, .5, .9, 1])
        quantiles = dict(zip(("min", "p10", "p50", "p90", "max"), map(float, values)))
    return {
        "rows": len(rows), "nonzero_wrist_rows": len(nonzero), "zero_wrist_rows": len(areas) - len(nonzero),
        "coverage": len(nonzero) / len(rows) if rows else 0.,
        "nonzero_below_half_token": sum(area < .5 for area in nonzero),
        "nonzero_token_area": dict(quantiles), "groups": groups,
    }


def build_wrist_audit(manifest, manifest_sha, rows):
    return {"manifest": str(manifest), "manifest_sha256": manifest_sha,
            **summarize_wrist_rows(rows), "row_details": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)

    import torch
    from src.pose_control.contact_hand_adapter.runtime import load_condition, make_local_plan
    from src.pose_control.contact_hand_adapter.training import RegionSupervision, load_manifest, token_regions
    from src.pose_edit.common import sha256_file

    manifest = args.manifest.resolve(strict=True)
    records = load_manifest(manifest)
    rows = []
    for index, record in enumerate(records, start=1):
        condition = load_condition(record["condition"])
        if record["mode"] == "local":
            support_record = torch.load(record["current_support"], map_location="cpu", weights_only=True)
            if support_record.get("canvas_sha") != condition.canvas.fingerprint():
                raise ValueError(f"Current support canvas mismatch: {record['id']}")
            condition = make_local_plan(condition, size=512, slots=record.get("slots"),
                                        current_support=support_record["support"],
                                        dilation=record.get("local_dilation", 8)).condition
        region = torch.load(record["regions"], map_location="cpu", weights_only=True)
        if region.pop("canvas_sha", None) != condition.canvas.fingerprint():
            raise ValueError(f"Region canvas mismatch: {record['id']}")
        masks = token_regions(condition.canvas, RegionSupervision(**region), "cpu")
        quality = record.get("interhand", {}).get("quality", {})
        rows.append({
            "id": record["id"], "mode": record["mode"], "context_kind": record.get("context_kind"),
            "category": quality.get("category"), "motion_bin": quality.get("motion_bin"),
            "subject": record["group"], "wrist_tokens": float(masks["wrist"].sum()),
        })
        if index % 500 == 0:
            print(f"audited {index}/{len(records)}", flush=True)
    output = build_wrist_audit(manifest, sha256_file(manifest), rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in output.items() if key != "row_details"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
