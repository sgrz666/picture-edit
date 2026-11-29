#!/usr/bin/env python3
"""Add SHA-bound Source/Synthetic local rows to full Contact Hand global pairs."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.pose_edit.common import sha256_file


def _asset(path, out):
    return {"path": Path(os.path.relpath(path, out)).as_posix(), "sha256": sha256_file(path)}


def build_local_manifest(manifest, out, *, local_size=512, dilation=8, seed=42):
    from src.pose_edit.common import sha256_file
    from src.pose_control.contact_hand_adapter.geometry import pixel_geometry
    from src.pose_control.contact_hand_adapter.runtime import load_condition, make_local_plan
    from src.pose_control.contact_hand_adapter.training import (
        load_manifest, load_training_pair, wrist_transition,
    )

    manifest = Path(manifest).resolve(strict=True)
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    if type(local_size) is not int or local_size < 32 or local_size % 32 or type(dilation) is not int or dilation < 0:
        raise ValueError("Local size must be 32-aligned and dilation must be nonnegative")
    records = load_manifest(manifest)
    raw_rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(raw_rows) != len(records):
        raise ValueError("Manifest row count changed while reading")
    out.mkdir()
    (out / "regions").mkdir()
    (out / "support").mkdir()
    rows, details = [], []
    counts = Counter()
    for pair_index, (raw, record) in enumerate(zip(raw_rows, records)):
        if raw["mode"] != "global":
            raise ValueError("Local sample builder requires global source rows")
        if record["rgb_labels"] is not None:
            raise ValueError("Local RGB labels must be transformed explicitly; refusing to relabel them silently")
        global_row = dict(raw)
        for key in ("source_refs", "target", "condition", "source_condition"):
            value = record[key]
            if key == "source_refs":
                global_row[key] = [_asset(path, out) for path in value]
            else:
                global_row[key] = _asset(value, out)
        rows.append(global_row)
        counts["global"] += 1
        if record["split"] != "train":
            continue
        if record["source_condition"] is None:
            raise ValueError("Train rows require source geometry to build the current/target edit union")
        target_condition = load_condition(record["condition"])
        source_condition = load_condition(record["source_condition"])
        if target_condition.canvas.fingerprint() != source_condition.canvas.fingerprint():
            raise ValueError("Source and target geometry must share one full CanvasSpec")
        _, current_support = pixel_geometry(source_condition)
        support_path = out / "support" / f"{raw['id']}-current.pt"
        import torch
        torch.save({"canvas_sha": target_condition.canvas.fingerprint(), "support": current_support}, support_path)
        plan = make_local_plan(target_condition, size=local_size, current_support=current_support, dilation=dilation)
        heatmaps, hands = pixel_geometry(plan.condition)
        region_path = out / "regions" / f"{raw['id']}-local.pt"
        torch.save({"canvas_sha": plan.condition.canvas.fingerprint(), "hands": hands,
                    "wrists": wrist_transition(heatmaps, hands)}, region_path)
        for kind in ("source", "synthetic"):
            local = dict(global_row)
            local.update({
                "id": f"{raw['id']}-local-{kind}", "mode": "local", "context_kind": kind,
                "context": global_row["source_refs"][0], "current_support": _asset(support_path, out),
                "regions": _asset(region_path, out), "slots": list(plan.slots),
                "local_dilation": dilation,
            })
            rows.append(local)
            if kind == "synthetic":
                local["synthetic_seed"] = seed + pair_index
            counts[kind] += 1
        details.append({"id": raw["id"], "slots": list(plan.slots), "box": list(plan.box),
                        "global_canvas_sha": target_condition.canvas.fingerprint(),
                        "local_canvas_sha": plan.condition.canvas.fingerprint()})
    with (out / "manifest.jsonl").open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    checked = load_manifest(out / "manifest.jsonl")
    verified = 0
    for record in checked:
        if record["mode"] == "local":
            pair = load_training_pair(record, local_size=local_size)
            if pair.target.size != (local_size, local_size):
                raise ValueError("Local target did not use the requested square canvas")
            verified += 1
    audit = {
        "source_manifest": str(manifest), "source_manifest_sha256": sha256_file(manifest),
        "local_size": local_size, "dilation": dilation, "seed": seed,
        "global": counts["global"], "local": {"source": counts["source"], "synthetic": counts["synthetic"]},
        "coarse_rows": 0, "coarse_policy": "not generated; zero sampling weight required",
        "canvas_sha_verified": verified, "pairs": details,
    }
    with (out / "audit.json").open("x", encoding="utf-8") as handle:
        json.dump(audit, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--local-size", type=int, default=512)
    parser.add_argument("--dilation", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    audit = build_local_manifest(args.manifest, args.out, local_size=args.local_size,
                                 dilation=args.dilation, seed=args.seed)
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    main()
