"""Hand Corrector training and the common feedback prompt used at sampling and KD."""
from __future__ import annotations

from dataclasses import replace
from io import BytesIO
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .config import claim_directory, sha256_json
from .correction import TEACHER_ARMS, ablation_prompt
from .correction_data import _asset_bytes, load_correction_data, write_correction_data
from .gates import _complete_gate
from .sft import run_correction_sft
from .spatial_rl import _write_json


HANDS = ("left_hand", "right_hand")


def feedback_text(original: str, region: dict) -> str:
    """Use exactly the A5 semantics (including diagnosis) for both SFT and online queries."""
    if region["body_part"] not in HANDS or not region["correction_prompt"].strip():
        raise ValueError("Hand Corrector needs actionable hand feedback")
    return ablation_prompt("A5", original, region)[1]


def deform_hand(correct: Image.Image, *, bbox, joint, offset) -> Image.Image:
    """Controlled local deformation of a real hand around one SDPose joint, in canvas pixels."""
    x0, y0, x1, y1 = bbox
    cx, cy, confidence = joint
    dx, dy = offset
    radius = min(cx - x0, x1 - cx, cy - y0, y1 - cy)
    if not (0 <= x0 < cx < x1 <= correct.width and 0 <= y0 < cy < y1 <= correct.height
            and 0.30 <= confidence <= 1 and 0 < math.hypot(dx, dy) <= radius / 2):
        raise ValueError("Expected a visible SDPose joint and a bounded local displacement")
    image = correct.convert("RGB")
    crop = torch.from_numpy(np.array(image.crop(bbox))).permute(2, 0, 1).float()
    y, x = torch.meshgrid(torch.arange(y0, y1), torch.arange(x0, x1), indexing="ij")
    falloff = (1 - ((x - cx).square() + (y - cy).square()) / radius ** 2).clamp_min(0).square()
    grid = torch.stack(((x - x0 + .5 - dx * falloff) / (x1 - x0),
                        (y - y0 + .5 - dy * falloff) / (y1 - y0)), dim=-1)
    warped = F.grid_sample(crop[None], grid[None] * 2 - 1, align_corners=False, padding_mode="border")
    image.paste(Image.fromarray(warped[0].round().byte().permute(1, 2, 0).numpy()), (x0, y0))
    return image


def hand_pair(row: dict) -> dict | None:
    region = next(r for r in row["critique_before"]["regions"] if r["region_id"] == row["target_region_id"])
    if region["body_part"] not in HANDS:
        return None
    gate = row["gate"]
    if (row["arm"] not in TEACHER_ARMS or not gate["passed"] or gate.get("reasons") or not _complete_gate(gate)
            or gate["region_id"] != region["region_id"] or gate["target"]["delta"] <= 0
            or not region["evaluable"] or region["visibility"] not in ("visible", "partial")
            or row["failed"]["sha256"] == row["corrected"]["sha256"]):
        raise ValueError("Hand Corrector requires an independently verified improved hand pair")
    origin = row.get("pair_source", "student")
    if origin == "local_deformation":
        spec = row["deformation"]
        if spec["pose_backend"] != "sdpose" or spec["image_sha256"] != row["corrected"]["sha256"]:
            raise ValueError("Synthetic hand geometry must be bound to the correct SDPose image")
        with Image.open(BytesIO(_asset_bytes(row["corrected"], "corrected"))) as correct:
            expected = deform_hand(correct, bbox=spec["bbox"], joint=spec["joint"], offset=spec["offset"])
            with Image.open(BytesIO(_asset_bytes(row["failed"], "failed"))) as failed:
                if failed.tobytes() != expected.tobytes() or failed.tobytes() == correct.tobytes():
                    raise ValueError("Synthetic pair does not reproduce the local joint deformation")
    elif origin != "student":
        raise ValueError("Unknown hand pair source")
    prompt = row["original_prompt"]
    return {**row, "pair_source": origin, "correction_prompt": feedback_text(prompt, region)[len(prompt) + 2:]}


def run_hand_corrector(cfg, *, dataset: Path, output: Path, device: str, steps: int, inference_steps: int):
    """Compile a hand-only committed dataset, then train in its own LoRA directory."""
    if not cfg.enable_correction_sft:
        raise ValueError("Hand Corrector requires enable_correction_sft")
    pairs = [pair for row in load_correction_data(dataset) if (pair := hand_pair(row)) is not None]
    if not pairs:
        raise ValueError("No approved hand corrections")
    claim_directory(output)
    corpus = output / "hand-pairs.jsonl"
    marker = write_correction_data(corpus, pairs)
    cfg = replace(cfg, sft=replace(cfg.sft, mode="feedback_conditioned"))
    report = run_correction_sft(cfg, dataset=corpus, output=output / "hand-corrector", device=device,
                                steps=steps, inference_steps=inference_steps)
    conditions = sorted({sha256_json([row["source"]["sha256"], row["pose"]["sha256"]]) for row in pairs})
    receipt = {"schema": "hand_corrector_v2", "training_conditions": conditions, "dataset": marker,
               "base_manifest_sha256": report["base_manifest_sha256"], "checkpoint": report["checkpoint"],
               "policy_version": report["policy_version"]}
    _write_json(output / "corrector.json", receipt)
    return receipt
