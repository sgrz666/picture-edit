#!/usr/bin/env python3
"""Counterfactual pose-response and inference-variant diagnostics for Contact Hand Adapter."""

import argparse
from collections import defaultdict
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


VARIANTS = (
    ("native-global", 0., False, "enhanced"),
    ("native-local", 0., True, "enhanced"),
    ("adapter-global-025", .25, False, "enhanced"),
    ("adapter-global-050", .50, False, "enhanced"),
    ("adapter-global-075", .75, False, "enhanced"),
    ("adapter-global-100", 1., False, "enhanced"),
    ("adapter-local-025", .25, True, "enhanced"),
    ("adapter-local-050", .50, True, "enhanced"),
    ("adapter-local-075", .75, True, "enhanced"),
    ("adapter-local-100", 1., True, "enhanced"),
    ("adapter-local-050-dilation0", .50, True, "enhanced"),
    ("adapter-local-100-dilation0", 1., True, "enhanced"),
    ("adapter-global-routing", 1., False, "routing"),
    ("adapter-global-support-v3", 1., False, "support_v3"),
    ("adapter-global-support-raw", 1., False, "support_raw"),
    ("adapter-global-no-receiver", 1., False, "no_receiver"),
    ("adapter-global-no-bypass", 1., False, "no_bypass"),
)


def select_variants(names):
    if names is None:
        return VARIANTS
    known = {row[0] for row in VARIANTS}
    unknown = set(names) - known
    if unknown:
        raise ValueError(f"Unknown diagnostic variants: {sorted(unknown)}")
    return tuple(row for row in VARIANTS if row[0] in names)


def local_dilation_for_variant(name):
    return 0 if name.endswith("dilation0") else 8


def variant_config(config, name):
    changes = {
        "routing": {"injection_mask_mode": "routing"},
        "support_v3": {"support_mode": "v3"},
        "support_raw": {"support_mode": "raw"},
        "no_receiver": {"contact_receiver_embedding": False},
        "no_bypass": {"gate_type_bypass": False},
    }
    return replace(config, **changes.get(name, {}))


def select_counterfactual(records, *, groups=1):
    grouped = defaultdict(list)
    for record in records:
        meta = record.get("interhand", {})
        key = (record["group"], meta.get("capture"), meta.get("camera"))
        grouped[key].append(record)
    selected = []
    for key in sorted(grouped, key=str):
        rows = grouped[key]
        targets = []
        seen = set()
        for row in rows[1:]:
            if row["target_sha"] == rows[0]["source_hashes"][0]:
                continue
            if row["target_sha"] not in seen:
                targets.append(row)
                seen.add(row["target_sha"])
            if len(targets) == 2:
                break
        if len(targets) == 2:
            selected.append((rows[0], targets))
            if len(selected) == groups:
                break
    return selected


def _asset(path, root):
    from src.pose_edit.common import sha256_file

    return {"path": Path(os.path.relpath(path, root)).as_posix(), "sha256": sha256_file(path)}


def build_counterfactual_manifest(records, out, *, groups=1):
    import torch

    from src.pose_control.contact_hand_adapter.runtime import condition_record, load_condition

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "conditions").mkdir()
    rows, audit = [], []
    appearance_fields = ("appearance", "appearance_valid", "appearance_sources", "appearance_parts",
                         "appearance_mask", "appearance_dino", "appearance_dino_valid",
                         "appearance_dino_model_sha", "appearance_dino_crop_sha")
    for source, targets in select_counterfactual(records, groups=groups):
        source_condition = load_condition(source["condition"])
        appearance = {name: getattr(source_condition, name) for name in appearance_fields}
        for target in targets:
            condition = load_condition(target["condition"])
            if condition.canvas.fingerprint() != source_condition.canvas.fingerprint():
                raise ValueError("Counterfactual source and target must share one CanvasSpec")
            condition = replace(condition, **appearance).validate()
            pair_id = f"cf-{source['id']}-{target['id']}"
            pack = out / "conditions" / f"{pair_id}.pt"
            torch.save(condition_record(condition), pack)
            meta = dict(target["interhand"])
            meta["counterfactual_source_frame"] = source["interhand"].get("source_frame")
            rows.append({
                "id": pair_id, "group": source["group"], "split": "val", "mode": "global",
                "prompt": source["prompt"], "source_refs": [_asset(source["source_refs"][0], out)],
                "target": _asset(target["target"], out), "condition": _asset(pack, out),
                "source_condition": _asset(source["source_condition"], out), "interhand": meta,
            })
            audit.append({"id": pair_id, "source": source["id"], "target": target["id"],
                          "source_sha": source["source_hashes"][0], "target_sha": target["target_sha"]})
    if not rows:
        raise ValueError("No same-sequence counterfactual targets were found")
    manifest = out / "manifest.jsonl"
    with manifest.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out / "audit.json").write_text(json.dumps({"pairs": audit}, indent=2) + "\n", encoding="utf-8")
    return manifest


def _reference_joints(hands):
    import numpy as np

    points = np.full((134, 2), np.nan)
    for offset, joints in zip((92, 113), hands):
        for index, xy in enumerate(joints):
            if xy is not None:
                points[offset + index] = xy
    return points, np.isfinite(points).all(1) & (points >= 0).all(1) & (points < 512).all(1)


def _hand_score(target, visible, pred, pred_valid):
    import numpy as np

    from src.pose_control.qwen21_full.region_rewards import LEFT21, RIGHT21, pose_metrics

    existing = pose_metrics(target, visible, pred, pred_valid, (512, 512))
    scores = {}
    for side, ids in (("left", LEFT21), ("right", RIGHT21)):
        if not visible[ids[0]] or visible[ids].sum() < 8:
            continue
        wanted = np.array(ids)[visible[ids]]
        scale = np.linalg.norm(np.ptp(target[wanted], axis=0))
        if scale < 8:
            continue
        matched = np.zeros(len(wanted), dtype=bool) if pred is None else pred_valid[wanted]
        distances = (np.linalg.norm(pred[wanted[matched]] - target[wanted[matched]], axis=1)
                     if matched.any() else np.empty(0))
        scores[side] = {
            "points": len(wanted), "matched": int(matched.sum()),
            "hand_pck_005": float((distances <= .05 * scale).sum() / len(wanted)),
            "hand_pck_010": float((distances <= .10 * scale).sum() / len(wanted)),
            "wrist_relative": existing[side + "_hand"]["gesture_reward"],
            "hand_detected": bool(pred is not None and pred_valid[ids[0]] and matched.sum() >= 8),
        }
    return scores


def _mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--adapter-sha", required=True)
    parser.add_argument("--base-sha", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--groups", type=int, default=1)
    parser.add_argument("--variants", nargs="+", choices=[row[0] for row in VARIANTS])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    if args.steps < 1 or args.groups < 1:
        parser.error("steps and groups must be positive")
    variants = select_variants(args.variants)

    import numpy as np
    from PIL import Image
    import torch
    from diffusers import QwenImage21Pipeline

    from src.pose_control.contact_hand_adapter import install_hand_adapter
    from src.pose_control.contact_hand_adapter.geometry import pixel_geometry
    from src.pose_control.contact_hand_adapter.runtime import generate, load_adapter, load_condition
    from src.pose_control.contact_hand_adapter.training import load_manifest, open_rgb
    from src.pose_edit.common import sha256_file
    from scripts.eval.evaluate_contact_hand_adapter import (
        letterbox_image, original_foreground_mask, target_joint_record, unpad_generated,
    )

    if sha256_file(args.adapter) != args.adapter_sha:
        raise ValueError("Adapter SHA256 mismatch")
    records = load_manifest(args.manifest)
    args.out.mkdir(parents=True, exist_ok=False)
    counterfactual = build_counterfactual_manifest(records, args.out / "counterfactual", groups=args.groups)
    cases = load_manifest(counterfactual)
    device = torch.device(args.device)
    pipe = QwenImage21Pipeline.from_pretrained(args.model, local_files_only=True,
                                               torch_dtype=torch.bfloat16).to(device)
    for module in (pipe.transformer, pipe.vae, pipe.text_encoder):
        module.eval().requires_grad_(False)
    adapter, info = load_adapter(args.adapter, base_sha=args.base_sha)
    install_hand_adapter(pipe.transformer, adapter.to(device).eval())
    base_config = adapter.config
    base_bypass = adapter.typed_gate.type_bypass if adapter.typed_gate is not None else None
    results = []
    for case in cases:
        condition = load_condition(case["condition"])
        source = open_rgb(case["source_refs"][0])
        target = open_rgb(case["target"])
        context = condition.canvas.image(source)
        _, target_support = pixel_geometry(condition)
        _, source_support = pixel_geometry(load_condition(case["source_condition"]))
        original_mask = original_foreground_mask(condition, target_support, source_support)
        eval_canvas = __import__("scripts.eval.evaluate_contact_hand_adapter", fromlist=["_square_canvas"])._square_canvas(
            condition.canvas.original_hw, 512)
        background = ~(np.asarray(eval_canvas.image(Image.fromarray(original_mask.astype(np.uint8) * 255))) >= 128)
        source_array = np.asarray(letterbox_image(source), dtype=np.float32)
        target_array = np.asarray(letterbox_image(target), dtype=np.float32)
        visible = torch.zeros(4, 21, dtype=torch.bool)
        view = case["interhand"]["target_view_joint_valid"]
        visible[:2] = torch.tensor(view, dtype=torch.bool)
        joints = target_joint_record(condition, 512, visible)
        case_dir = args.out / case["id"]
        case_dir.mkdir()
        native_array = None
        for name, strength, local, config_name in variants:
            adapter.config = variant_config(base_config, config_name)
            if adapter.typed_gate is not None:
                adapter.typed_gate.type_bypass = None if config_name == "no_bypass" else base_bypass
            generated = generate(pipe, condition, prompt=case["prompt"], references=(source,), seed=args.seed,
                                 steps=args.steps, strength=strength, local_context=context if local else None,
                                 local_size=512, local_dilation=local_dilation_for_variant(name),
                                 source_hashes=case["source_hashes"])
            image = letterbox_image(unpad_generated(condition, generated))
            image.save(case_dir / f"{name}.png")
            array = np.asarray(image, dtype=np.float32)
            if native_array is None:
                native_array = array
            results.append({
                "case": case["id"], "variant": name, "strength": strength, "local": local,
                "local_dilation": local_dilation_for_variant(name),
                "target_mae_0_255": float(np.abs(array - target_array).mean()),
                "background_mae_0_255": float(np.abs(array[background] - source_array[background]).mean())
                if background.any() else None,
                "native_response_mae_0_255": float(np.abs(array - native_array).mean()),
                "target_joints": {"target": joints}, "image": str(case_dir / f"{name}.png"),
            })
        (args.out / "diagnostics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"case": case["id"], "variants": len(variants)}), flush=True)

    del pipe, adapter
    torch.cuda.empty_cache()
    output = {"adapter_sha256": args.adapter_sha, "adapter_step": info["step"], "steps": args.steps,
              "seed": args.seed, "results": results}
    (args.out / "diagnostics.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"cases": len(cases), "variants": len(variants), "images": len(results)}), flush=True)


if __name__ == "__main__":
    main()
