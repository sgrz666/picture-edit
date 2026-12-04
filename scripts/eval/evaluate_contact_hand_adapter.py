#!/usr/bin/env python3
"""Generate matched native/Adapter Global-Local comparisons for held-out InterHand pairs."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _square_canvas(hw, size):
    from src.data.canvas_contract import CanvasSpec, LETTERBOX

    height, width = hw
    scale = size / max(height, width)
    resized = (max(1, round(height * scale)), max(1, round(width * scale)))
    offset = ((size - resized[1]) // 2, (size - resized[0]) // 2)
    return CanvasSpec(hw, resized, (size, size), offset, LETTERBOX)


def apply_injection_mask_override(adapter, mode):
    if mode is None:
        return adapter
    if mode not in ("routing", "independent"):
        raise ValueError("Injection mask override must be routing or independent")
    if adapter.config.architecture_version != 3:
        raise ValueError("Injection mask override requires a V3 Adapter")
    from dataclasses import replace

    adapter.config = replace(adapter.config, injection_mask_mode=mode)
    return adapter


def generation_options(args, condition, source):
    if args.mode not in ("global", "global-local"):
        raise ValueError("Evaluation mode must be global or global-local")
    return {"strength": args.adapter_strength,
            "prior_strength": 0. if getattr(args, "hand_prior_mode", "local") == "global" else args.hand_prior_strength,
            "local_context": condition.canvas.image(source) if args.mode == "global-local" else None}


def unpad_generated(condition, image):
    return condition.canvas.unpad(image.convert("RGB"))


def local_edit_mask(condition, *, size=512, dilation=8):
    """Render the exact union of Local edit masks into the evaluation canvas."""
    from PIL import Image, ImageChops
    from src.pose_control.contact_hand_adapter.runtime import _local_plans

    width, height = condition.canvas.canvas_hw
    full = Image.new("L", (width, height), 0)
    for plan in _local_plans(condition, size=size, slots=None, margin=.25, current_support=None,
                             dilation=dilation, single=False):
        current = full.crop(plan.box)
        full.paste(ImageChops.lighter(current, plan.mask), plan.box[:2])
    original = condition.canvas.unpad(full)
    return _square_canvas(condition.canvas.original_hw, size).image(original)


def letterbox_image(image, size=512):
    return _square_canvas((image.height, image.width), size).image(image.convert("RGB"))


def target_joint_record(condition, size=512, visible=None):
    import torch

    canvas = _square_canvas(condition.canvas.original_hw, size)
    xy = condition.joints[..., :2].double()
    inverse = condition.canvas.inverse_transform
    original = xy @ inverse[:2, :2].T + inverse[:2, 2]
    projected = original @ canvas.transform[:2, :2].T + canvas.transform[:2, 2]
    visible = condition.visible if visible is None else visible
    visible = visible & condition.projected_joints()
    records = []
    for slot in (0, 1):
        hand = []
        for joint in range(21):
            hand.append([float(value) for value in projected[slot, joint].tolist()]
                        if visible[slot, joint] else None)
        records.append(hand)
    return records


def original_foreground_mask(condition, target_support, source_support=None):
    import torch

    foreground = target_support
    if source_support is not None:
        foreground = torch.maximum(foreground, source_support)
    x0, y0, x1, y1 = condition.canvas.valid_rect
    return foreground.amax(0)[y0:y1, x0:x1].numpy() >= .5


def _sha(path):
    from src.pose_edit.common import sha256_file

    return sha256_file(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--adapter-sha", required=True)
    parser.add_argument("--adapter-strength", type=float, default=1.)
    parser.add_argument("--injection-mask-mode", choices=("routing", "independent"),
                        help="Optional matched inference-only override recorded in every receipt")
    parser.add_argument("--mode", choices=("global", "global-local"), default="global-local")
    parser.add_argument("--hand-prior", type=Path)
    parser.add_argument("--hand-prior-sha")
    parser.add_argument("--hand-prior-strength", type=float, default=0.)
    parser.add_argument("--hand-prior-mode", choices=("local", "global"), default="local",
                        help="Local target-token injection or constant standard all-token LoRA hooks")
    parser.add_argument("--base-sha")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    if args.steps < 1 or (args.limit is not None and args.limit < 1):
        parser.error("steps and limit must be positive")
    if (not math.isfinite(args.adapter_strength) or args.adapter_strength < 0
            or not math.isfinite(args.hand_prior_strength) or args.hand_prior_strength < 0
            or bool(args.hand_prior) != bool(args.hand_prior_sha)
            or (args.hand_prior is None and args.hand_prior_strength)):
        parser.error("Invalid adapter/prior strength or incomplete prior binding")

    import numpy as np
    from PIL import Image
    import torch
    from diffusers import QwenImage21Pipeline

    from src.pose_control.contact_hand_adapter import install_hand_adapter
    from src.pose_control.contact_hand_adapter.geometry import pixel_geometry
    from src.pose_control.contact_hand_adapter.runtime import base_fingerprint, generate, load_adapter, load_condition
    from src.pose_control.contact_hand_adapter.training import load_manifest, open_rgb

    if _sha(args.adapter) != args.adapter_sha:
        raise ValueError("Adapter SHA256 does not match --adapter-sha")
    base_sha = args.base_sha or base_fingerprint(args.model)
    records = [row for row in load_manifest(args.manifest) if row["split"] in ("val", "validation", "test")]
    if args.limit is not None:
        records = records[:args.limit]
    if not records:
        raise ValueError("No held-out rows in the evaluation manifest")
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    pipe = QwenImage21Pipeline.from_pretrained(args.model, local_files_only=True,
                                               torch_dtype=torch.bfloat16).to(device)
    for module in (pipe.transformer, pipe.vae, pipe.text_encoder):
        module.eval().requires_grad_(False)
    adapter, info = load_adapter(args.adapter, base_sha=base_sha)
    apply_injection_mask_override(adapter, args.injection_mask_mode)
    prior = None
    if args.hand_prior is not None:
        if _sha(args.hand_prior) != args.hand_prior_sha:
            raise ValueError("Hand prior SHA256 does not match --hand-prior-sha")
        from src.pose_control.contact_hand_adapter.prior import load_hand_prior

        prior = load_hand_prior(args.hand_prior, sha256=args.hand_prior_sha).eval().requires_grad_(False)
    if args.hand_prior_mode == "global" and prior is not None:
        from scripts.eval.standard_hand_prior import install_standard_hand_prior

        install_hand_adapter(pipe.transformer, adapter.to(device).eval())
        install_standard_hand_prior(pipe.transformer, prior.to(device), strength=args.hand_prior_strength)
    else:
        install_hand_adapter(pipe.transformer, adapter.to(device).eval(),
                             hand_prior=None if prior is None else prior.to(device))
    manifest_sha = _sha(args.manifest)
    summary = []
    for record in records:
        condition = load_condition(record["condition"])
        source = open_rgb(record["source_refs"][0])
        target = open_rgb(record["target"])
        _, target_support = pixel_geometry(condition)
        source_support = None
        if record.get("source_condition") is not None:
            _, source_support = pixel_geometry(load_condition(record["source_condition"]))
        eval_canvas = _square_canvas(condition.canvas.original_hw, 512)
        original_mask = original_foreground_mask(condition, target_support, source_support)
        background = ~(np.asarray(eval_canvas.image(Image.fromarray(original_mask.astype(np.uint8) * 255))) >= 128)
        eval_visible = torch.zeros(4, 21, dtype=torch.bool)
        view = record.get("interhand", {}).get("target_view_joint_valid")
        if view is not None:
            eval_visible[:2] = torch.tensor(view, dtype=torch.bool)
        for seed in args.seeds:
            case = args.out / f"{record['id']}-seed{seed}"
            case.mkdir()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            options = generation_options(args, condition, source)
            if args.hand_prior_mode == "global" and prior is not None:
                pipe.transformer._contact_hand_standard_prior_enabled = False
            baseline = generate(pipe, condition, prompt=record["prompt"], references=(source,), seed=seed,
                                steps=args.steps, strength=0., prior_strength=0.,
                                local_context=options["local_context"], local_size=512,
                                source_hashes=record["source_hashes"])
            if args.hand_prior_mode == "global" and prior is not None:
                pipe.transformer._contact_hand_standard_prior_enabled = True
            adapted = generate(pipe, condition, prompt=record["prompt"], references=(source,), seed=seed,
                               steps=args.steps, local_size=512, source_hashes=record["source_hashes"], **options)
            elapsed = time.perf_counter() - started
            peak = ({"allocated_gib": torch.cuda.max_memory_allocated(device) / 2 ** 30,
                     "reserved_gib": torch.cuda.max_memory_reserved(device) / 2 ** 30}
                    if device.type == "cuda" else None)
            images = {"source": letterbox_image(source), "target": letterbox_image(target),
                      "baseline": letterbox_image(unpad_generated(condition, baseline)),
                      "lora": letterbox_image(unpad_generated(condition, adapted)),
                      "background": Image.fromarray(background.astype(np.uint8) * 255)}
            if options["local_context"] is not None:
                images["edit_mask"] = local_edit_mask(condition, dilation=8)
            for name, image in images.items():
                image.save(case / f"{name}.png")
            source_array = np.asarray(images["source"], dtype=np.float32)
            target_array = np.asarray(images["target"], dtype=np.float32)
            metrics = {}
            for arm in ("baseline", "lora"):
                array = np.asarray(images[arm], dtype=np.float32)
                metrics[arm] = {
                    "target_mae_0_255": float(np.abs(array - target_array).mean()),
                    "background_mae_0_255": float(np.abs(array[background] - source_array[background]).mean())
                    if background.any() else None,
                }
            receipt = {
                "split": record["split"], "id": record["id"], "group": record["group"], "seed": seed,
                "base_manifest_sha256": manifest_sha, "comparison_adapter_sha256": args.adapter_sha,
                "adapter_step": info["step"], "base_sha256": base_sha, "steps": args.steps,
                "mode": args.mode, "adapter_strength": args.adapter_strength,
                "adapter_config": asdict(adapter.config),
                "injection_mask_mode_override": args.injection_mask_mode,
                "hand_prior": None if prior is None else prior.provenance(),
                "hand_prior_strength": args.hand_prior_strength, "hand_prior_mode": args.hand_prior_mode,
                "interhand": {key: record.get("interhand", {}).get(key) for key in
                              ("hand_type", "capture", "sequence", "camera", "quality")},
                "elapsed_seconds": elapsed, "peak_vram": peak,
                "target_joints": {"target": target_joint_record(condition, 512, eval_visible)},
                "png_sha256": {name: _sha(case / f"{name}.png") for name in images}, "metrics": metrics,
            }
            (case / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            summary.append({"id": record["id"], "seed": seed, "metrics": metrics})
            print(json.dumps(summary[-1]), flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
