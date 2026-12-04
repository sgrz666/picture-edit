#!/usr/bin/env python3
"""Generate Adapter-only Coarse Global contexts and bind them as Local training rows."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _asset(path, out):
    from src.pose_edit.common import sha256_file

    return {"path": Path(os.path.relpath(path, out)).as_posix(), "sha256": sha256_file(path)}


def _rebase_row(row, root, out):
    result = dict(row)
    for field in ("source_refs", "target", "condition", "source_condition"):
        if field not in result or result[field] is None:
            continue
        if field == "source_refs":
            result[field] = [_asset((root / entry["path"]).resolve(strict=True), out) for entry in result[field]]
        else:
            result[field] = _asset((root / result[field]["path"]).resolve(strict=True), out)
    return result


def build_coarse_local_row(row, root, condition, source_support, coarse_path, out, *,
                           local_size=512, dilation=8):
    import torch

    from src.pose_control.contact_hand_adapter.geometry import pixel_geometry
    from src.pose_control.contact_hand_adapter.runtime import make_local_plan
    from src.pose_control.contact_hand_adapter.training import RegionSupervision, token_regions, wrist_transition

    out = Path(out)
    (out / "support").mkdir(exist_ok=True)
    (out / "regions").mkdir(exist_ok=True)
    pair_id = row["id"]
    support_path = out / "support" / f"{pair_id}-coarse-current.pt"
    torch.save({"canvas_sha": condition.canvas.fingerprint(), "support": source_support}, support_path)
    plan = make_local_plan(condition, size=local_size, current_support=source_support, dilation=dilation)
    heatmaps, hands = pixel_geometry(plan.condition)
    region_path = out / "regions" / f"{pair_id}-coarse-local.pt"
    wrists = wrist_transition(heatmaps, hands)
    torch.save({"canvas_sha": plan.condition.canvas.fingerprint(), "hands": hands,
                "wrists": wrists}, region_path)
    local = _rebase_row(row, root, out)
    local.update({
        "id": f"{pair_id}-local-coarse", "mode": "local", "context_kind": "coarse",
        "context": _asset(Path(coarse_path).resolve(strict=True), out),
        "current_support": _asset(support_path, out), "regions": _asset(region_path, out),
        "slots": list(plan.slots), "local_dilation": dilation,
        "wrist_token_area": float(token_regions(plan.condition.canvas, RegionSupervision(hands, wrists), "cpu")["wrist"].sum()),
    })
    return local


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--adapter-sha", required=True)
    parser.add_argument("--base-sha", required=True)
    parser.add_argument("--adapter-strength", type=float, default=1.)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    if args.steps < 1 or (args.limit is not None and args.limit < 1):
        parser.error("steps and limit must be positive")
    if not math.isfinite(args.adapter_strength) or args.adapter_strength < 0:
        parser.error("adapter strength must be finite and nonnegative")

    import torch
    from diffusers import QwenImage21Pipeline

    from src.pose_control.contact_hand_adapter import install_hand_adapter
    from src.pose_control.contact_hand_adapter.geometry import pixel_geometry
    from src.pose_control.contact_hand_adapter.runtime import generate, load_adapter, load_condition
    from src.pose_control.contact_hand_adapter.training import open_rgb
    from src.pose_edit.common import sha256_file

    manifest = args.manifest.resolve(strict=True)
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [row for row in rows if row["split"] == "train" and row["mode"] == "global"]
    if args.limit is not None:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError("No global train rows for Coarse generation")
    if sha256_file(args.adapter) != args.adapter_sha:
        raise ValueError("Adapter SHA256 mismatch")
    out = args.out.resolve()
    out.mkdir()
    (out / "images").mkdir()
    device = torch.device(args.device)
    pipe = QwenImage21Pipeline.from_pretrained(args.model, local_files_only=True,
                                               torch_dtype=torch.bfloat16).to(device)
    for module in (pipe.transformer, pipe.vae, pipe.text_encoder):
        module.eval().requires_grad_(False)
    adapter, _ = load_adapter(args.adapter, base_sha=args.base_sha)
    install_hand_adapter(pipe.transformer, adapter.to(device).eval())
    output_rows, counters = [], Counter()
    for row in rows:
        root = manifest.parent
        condition = load_condition((root / row["condition"]["path"]).resolve(strict=True))
        source_condition = load_condition((root / row["source_condition"]["path"]).resolve(strict=True))
        source = open_rgb((root / row["source_refs"][0]["path"]).resolve(strict=True))
        _, source_support = pixel_geometry(source_condition)
        generated = generate(pipe, condition, prompt=row["prompt"], references=(source,), seed=args.seed,
                             steps=args.steps, strength=args.adapter_strength,
                             source_hashes=(row["source_refs"][0]["sha256"],))
        generated = condition.canvas.unpad(generated).convert("RGB")
        coarse_path = out / "images" / f"{row['id']}-coarse.png"
        generated.save(coarse_path)
        output_rows.append(_rebase_row(row, root, out))
        local = build_coarse_local_row(row, root, condition, source_support, coarse_path, out)
        output_rows.append(local)
        counters["global"] += 1
        counters["coarse_local"] += 1
        counters["coarse_wrist_nonzero"] += int(local["wrist_token_area"] > 0)
        counters["coarse_wrist_qualified"] += int(local["wrist_token_area"] >= .5)
    with (out / "manifest.jsonl").open("x", encoding="utf-8") as handle:
        for row in output_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    audit = {"source_manifest": str(manifest), "source_manifest_sha256": sha256_file(manifest),
             "adapter_sha256": args.adapter_sha, "base_sha256": args.base_sha,
             "steps": args.steps, "seed": args.seed, "adapter_strength": args.adapter_strength,
             "counters": dict(counters),
             "wrist_coverage": counters["coarse_wrist_nonzero"] / max(1, counters["coarse_local"]),
             "qualified_wrist_coverage": counters["coarse_wrist_qualified"] / max(1, counters["coarse_local"]),
             "gt_rgb_used_for_generation": False}
    (out / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False))
    if audit["qualified_wrist_coverage"] < .95:
        raise SystemExit("Coarse Local qualified wrist coverage is below .95")


if __name__ == "__main__":
    main()
