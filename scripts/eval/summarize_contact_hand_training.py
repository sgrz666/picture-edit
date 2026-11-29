#!/usr/bin/env python3
"""Summarize immutable Contact Hand Adapter training diagnostics and identity."""

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import re


def _mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def _finite(value):
    if isinstance(value, dict):
        return all(_finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite(item) for item in value)
    if isinstance(value, (int, float)):
        return math.isfinite(value)
    return True


def summarize_diagnostics(rows):
    if not rows:
        raise ValueError("Training diagnostics are empty")
    rows = sorted(rows, key=lambda row: row["update"])
    window = max(1, len(rows) // 4)
    first, last = rows[:window], rows[-window:]

    def scalar(name, selected):
        return _mean(row[name] for row in selected)

    regions = sorted({name for row in rows for name in row["region_losses"]})
    modules = sorted({name for row in rows for name in row["module_gradients"]})
    layers = sorted({layer for row in rows for layer in row["diagnostics"].get("layers", {})}, key=int)
    output = {
        "updates": len(rows), "first_update": rows[0]["update"], "last_update": rows[-1]["update"],
        "finite": _finite(rows),
        "loss": {"first_quarter": scalar("loss", first), "last_quarter": scalar("loss", last),
                 "min": min(row["loss"] for row in rows), "max": max(row["loss"] for row in rows)},
        "grad": {"first_quarter": scalar("grad", first), "last_quarter": scalar("grad", last),
                 "min": min(row["grad"] for row in rows), "max": max(row["grad"] for row in rows)},
        "region_losses": {name: {"first_quarter": _mean(row["region_losses"].get(name) for row in first),
                                  "last_quarter": _mean(row["region_losses"].get(name) for row in last)}
                          for name in regions},
        "module_gradients": {name: {"last_quarter": _mean(row["module_gradients"].get(name) for row in last),
                                     "max": max(row["module_gradients"].get(name, 0.) for row in rows)}
                             for name in modules},
        "layers": {}, "peak_vram": {},
    }
    for layer in layers:
        values = [row["diagnostics"]["layers"][layer] for row in rows if layer in row["diagnostics"].get("layers", {})]
        output["layers"][layer] = {
            "gate_means_first": values[0]["gate_means"], "gate_means_last": values[-1]["gate_means"],
            "injection_first": values[0]["injection"], "injection_last": values[-1]["injection"],
            "residual_rms_first": values[0]["residual_rms"], "residual_rms_last": values[-1]["residual_rms"],
        }
    for name in ("allocated_gib", "reserved_gib"):
        values = [(row.get("vram") or {}).get(name) for row in rows]
        output["peak_vram"][name] = max((value for value in values if value is not None), default=None)
    return output


def final_feature_cache(text):
    matches = re.findall(r"feature_cache=(\{[^}]*\})", text)
    return ast.literal_eval(matches[-1]) if matches else None


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    import torch

    record = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    training = record["training"]
    output = {
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": _sha(args.checkpoint),
        "step": record["step"], "base_sha256": record["base_sha"], "config": record["config"],
        "trainable_parameters": sum(value.numel() for value in record["adapter"].values() if value.is_floating_point()),
        "parent_sha256": training.get("parent_sha"), "signature": training["signature"],
        **summarize_diagnostics(training["diagnostics"]),
    }
    if args.log is not None:
        output["final_feature_cache"] = final_feature_cache(args.log.read_text())
    with args.out.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: value for key, value in output.items() if key not in ("signature", "config")}, indent=2))


if __name__ == "__main__":
    main()
