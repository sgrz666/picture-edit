"""Train and verify a Qwen LoRA on accepted semantic corrections."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import math
from pathlib import Path
from pickle import UnpicklingError
import random

from PIL import Image
import torch

from src.pose_control.qwen21_full.frozen_bfs_lora import _file_sha256

from .checkpoint import LORA_FILENAME, load_checkpoint, save_checkpoint
from .conditioning import Condition, encode_condition, encode_image, predict_velocity
from .config import SFTConfigSpec, SemanticRLConfig, claim_directory, sha256_bytes, sha256_json
from .correction_data import SCHEMA, _aligned, _asset_bytes, _commit_path, _mask_tensor, load_correction_data
from .lora import lora_parameters_digest, select_trainable_and_frozen, verify_freeze_integrity
from .runtime import load_pipeline
from .sampler import decode_latent, sample_candidate
from .spatial_rl import _frozen_digest, _write_json


MODES = ("feedback_conditioned", "feedback_free")
WEIGHTINGS = ("uniform", "pixel_weight", "region_balanced_v1", "error_adaptive")
_REGIONS = {"hands", "face", "body", "background"}


@dataclass(frozen=True)
class SFTExample:
    case_id: str
    arm: str
    condition: Condition
    target_latent: torch.Tensor
    error_mask: torch.Tensor
    region_masks: dict[str, torch.Tensor]
    severity: float
    target_sha256: str
    mask_sha256: str


def _region_group(name: str) -> str:
    part = name.rsplit(":", 1)[-1]
    return "hands" if part in ("left_hand", "right_hand", "interaction") else part


def _severity(row: dict) -> float:
    matches = [region for region in row["critique_before"]["regions"] if region["region_id"] == row["target_region_id"]]
    if len(matches) != 1 or matches[0].get("evaluable") is False:
        raise ValueError("Correction SFT needs a scored Y0 target region")
    effective = matches[0].get("score_value")
    score = matches[0]["score"] if effective is None else effective
    if type(score) not in (float, int) or not 0 <= score <= 4 or not math.isfinite(score):
        raise ValueError("Correction SFT target severity requires a verified score in [0, 4]")
    return (4 - score) / 4


def _training_masks(row: dict, tokens: int, device: torch.device) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    raw = _asset_bytes(row["error_mask"], "error_mask")
    try:
        payload = torch.load(BytesIO(raw), weights_only=True, map_location="cpu")
    except (RuntimeError, OSError, ValueError, EOFError, UnpicklingError) as exc:
        raise ValueError("Correction SFT mask requires a weights-only PyTorch tensor") from exc
    if isinstance(payload, torch.Tensor):
        mask, regions = payload, {}
    elif isinstance(payload, dict) and "error_mask" in payload and payload.keys() <= {"error_mask", "region_masks"}:
        mask, regions = payload["error_mask"], payload.get("region_masks", {})
    else:
        raise ValueError("Correction SFT mask payload does not match the dataset schema")
    _mask_tensor(mask, tokens, "error_mask", nonempty=True)
    error_mask = mask.detach().to(device, torch.float32)
    if not isinstance(regions, dict) or any(not isinstance(name, str) or not name for name in regions):
        raise ValueError("Correction SFT region masks must be named tensors")
    region_masks = {}
    for name, value in regions.items():
        _mask_tensor(value, tokens, f"region mask {name}")
        group = _region_group(name)
        if group in _REGIONS:
            value = value.detach().to(device, torch.float32)
            if group in region_masks:
                value = (region_masks[group] + value).clamp_max(1)
            region_masks[group] = value
    group = _region_group(row["target_region_id"])
    if group in _REGIONS and (group not in region_masks or not region_masks[group].any()):
        region_masks[group] = error_mask
    return error_mask, region_masks


@torch.no_grad()
def prepare_sft_example(pipe, row: dict, *, base_sha256: str, mode: str) -> SFTExample:
    """Build frozen pre-encoded conditions, the verified RGB target, and its token masks."""
    if mode not in MODES:
        raise ValueError("Unsupported correction SFT mode")
    if row.get("schema") != SCHEMA or row.get("gate", {}).get("passed") is not True:
        raise ValueError("Correction SFT requires a passed semantic correction gate")
    hw = tuple(row["target_hw"])
    if len(hw) != 2 or not _aligned(hw):
        raise ValueError("Correction SFT target needs a 32-pixel-aligned canvas")
    height, width = hw
    raw = _asset_bytes(row["corrected"], "corrected")
    with Image.open(BytesIO(raw)) as image:
        if image.mode != "RGB" or image.size != (width, height):
            raise ValueError("Correction SFT Y1 must be RGB on the exact target canvas")
        clean = encode_image(pipe, image)

    prompt = row["original_prompt"]
    roles = ("source", "pose")
    if mode == "feedback_conditioned":
        correction = row["correction_prompt"]
        if not isinstance(correction, str) or not correction.strip():
            raise ValueError("Feedback-conditioned SFT requires an explicit correction prompt")
        prompt = f"{prompt}\n\n{correction}"
        roles += ("failed",)
    refs = {role: row[role]["path"] for role in roles}
    if any(not Path(path).is_absolute() for path in refs.values()):
        raise ValueError("Correction SFT references require absolute paths")
    condition = encode_condition(pipe, prompt, refs, target_hw=hw, base_sha256=base_sha256)
    if tuple((role, sha) for role, _, sha, _ in condition.references) != tuple((role, row[role]["sha256"]) for role in roles):
        raise ValueError("Correction SFT reference SHA256 or order differs")
    tokens = (height // 16) * (width // 16)
    if clean.shape != (1, tokens, 64) or not torch.isfinite(clean).all():
        raise ValueError("Correction SFT Y1 latent does not match the target token grid")
    clean = clean.detach().to(condition.reference_latents)
    error_mask, region_masks = _training_masks(row, tokens, clean.device)
    return SFTExample(row["case_id"], row["arm"], condition, clean, error_mask, region_masks, _severity(row),
                      row["corrected"]["sha256"], row["error_mask"]["sha256"])


def _region_weights(cfg: SFTConfigSpec) -> dict[str, float]:
    weights = cfg.region_weights
    if (not isinstance(weights, dict) or not weights.keys() <= {*_REGIONS, "global"}
            or not weights or any(type(v) not in (int, float) or v < 0 or not math.isfinite(v) for v in weights.values())
            or not any(weights.values())):
        raise ValueError("Correction SFT region weights must be finite, nonnegative, and use known regions")
    return weights


def _weighted_loss(token_error: torch.Tensor, example: SFTExample, cfg: SFTConfigSpec) -> torch.Tensor:
    if cfg.weighting == "uniform":
        return token_error.mean()
    if cfg.weighting in ("pixel_weight", "error_adaptive"):
        emphasis = 1 + example.severity if cfg.weighting == "error_adaptive" else 1
        weights = 1 + emphasis * example.error_mask
        return (token_error * weights).sum() / weights.sum()
    if cfg.weighting != "region_balanced_v1":
        raise ValueError("Unsupported correction SFT weighting")

    coverage = {**example.region_masks, "global": 1 - example.error_mask}
    losses, total_weight = [], 0.0
    for name, weight in _region_weights(cfg).items():
        mask = coverage.get(name)
        if weight > 0 and mask is not None and mask.any():
            losses.append(weight * (mask * token_error).sum() / mask.sum())
            total_weight += weight
    if not losses:
        raise ValueError("Correction SFT example has no positively weighted regional coverage")
    return torch.stack(losses).sum() / total_weight


def sft_training_loss(transformer, example: SFTExample, *, cfg: SFTConfigSpec,
                      generator: torch.Generator) -> torch.Tensor:
    """Sample a Flow Matching time and compute a scalar loss on the Y1 output tokens."""
    clean = example.target_latent.float()
    sigma = torch.rand((), device=clean.device, dtype=torch.float32, generator=generator)
    noise = torch.randn(clean.shape, device=clean.device, dtype=torch.float32, generator=generator)
    noisy = ((1 - sigma) * clean + sigma * noise).to(example.target_latent.dtype)
    target_velocity = noise - clean
    predicted = predict_velocity(transformer, example.condition, noisy, sigma * 1000)
    token_error = (predicted.float() - target_velocity).square().mean(dim=(0, 2))
    return _weighted_loss(token_error, example, cfg)


def run_correction_sft(cfg: SemanticRLConfig, *, dataset: Path, output: Path, device: str,
                       steps: int, inference_steps: int = 6) -> dict:
    """Run an isolated SFT arm, reload its full checkpoint and save a seed-locked ODE sample."""
    cfg.require_single_prompt()
    if any(type(n) is not int or n < 1 for n in (steps, inference_steps)):
        raise ValueError("Correction SFT requires positive optimizer and inference step counts")
    if not cfg.train_lora or cfg.sft.mode not in MODES or cfg.sft.weighting not in WEIGHTINGS:
        raise ValueError("Correction SFT requires LoRA and a supported conditioning and weighting mode")
    if (not all(type(x) in (float, int) and math.isfinite(x) for x in (cfg.sft.lr, cfg.sft.max_grad, cfg.sft.weight_decay))
            or cfg.sft.lr <= 0 or cfg.sft.max_grad <= 0 or cfg.sft.weight_decay < 0):
        raise ValueError("Correction SFT requires finite learning rate, clipping and regularization parameters")
    if type(cfg.seed) is not int or not 0 <= cfg.seed < 2**64:
        raise ValueError("Correction SFT requires an unsigned 64-bit seed")
    if cfg.sft.weighting == "region_balanced_v1":
        _region_weights(cfg.sft)
    if not cfg.lora.init_from or not cfg.lora.init_sha256:
        raise ValueError("Correction SFT requires a SHA-pinned accepted parent LoRA")
    parent_path = Path(cfg.lora.init_from).resolve(strict=True)
    parent_sha = _file_sha256(parent_path)
    if parent_sha != cfg.lora.init_sha256:
        raise ValueError("Correction SFT parent LoRA SHA256 differs")
    parent = {"path": str(parent_path), "sha256": parent_sha}

    dataset = dataset.resolve(strict=True)
    dataset_sha = _file_sha256(dataset)
    marker_path = _commit_path(dataset)
    marker_sha = _file_sha256(marker_path) if marker_path.is_file() else None
    rows = load_correction_data(dataset)
    if _file_sha256(dataset) != dataset_sha or _file_sha256(marker_path) != marker_sha:
        raise ValueError("Correction SFT dataset or commit changed during validation")
    dataset_record = {"path": str(dataset), "sha256": dataset_sha, "rows": len(rows),
                      "commit_path": str(marker_path), "commit_file_sha256": marker_sha}

    claim_directory(output)
    _write_json(output / "config.json", cfg.to_dict())
    cuda = torch.device(device).type == "cuda"
    if cuda:
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    pipe, base_sha, initial_policy, initialization = load_pipeline(cfg, device, train_lora=True)
    transformer = pipe.transformer
    active, frozen = select_trainable_and_frozen(transformer)
    freeze = verify_freeze_integrity(transformer, expected_lora_count=len(active))
    if cfg.rl.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()
    transformer.train()
    optimizer = torch.optim.AdamW(active, lr=cfg.sft.lr, weight_decay=cfg.sft.weight_decay)
    initial_digest = lora_parameters_digest(transformer)
    print("Verifying frozen Qwen tensors before correction SFT", flush=True)
    frozen_digest = _frozen_digest(pipe)

    torch.manual_seed(cfg.seed)
    order = list(range(len(rows)))
    random.Random(cfg.seed).shuffle(order)
    prepared, history = {}, []
    for step in range(1, steps + 1):
        index = order[(step - 1) % len(order)]
        if index not in prepared:
            prepared[index] = prepare_sft_example(pipe, rows[index], base_sha256=base_sha, mode=cfg.sft.mode)
        example = prepared[index]
        latent_device = example.target_latent.device
        generator = torch.cuda.default_generators[latent_device.index] if cuda else torch.default_generator

        optimizer.zero_grad(set_to_none=True)
        loss = sft_training_loss(transformer, example, cfg=cfg.sft, generator=generator)
        if not torch.isfinite(loss):
            raise RuntimeError("Correction SFT produced a non-finite loss")
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(active, cfg.sft.max_grad, error_if_nonfinite=True))
        if norm <= 0:
            raise RuntimeError("Correction SFT produced no LoRA gradient")
        optimizer.step()
        metric = {"step": step, "case_id": example.case_id, "arm": example.arm,
                  "loss": float(loss.detach()), "gradient_norm": norm,
                  "condition_sha256": example.condition.condition_sha256,
                  "target_sha256": example.target_sha256, "mask_sha256": example.mask_sha256}
        _write_json(output / f"update-{step:06d}.json", metric)
        history.append(metric)
        print(f"Correction SFT step {step}/{steps}: loss {metric['loss']:.6g}, gradient {norm:.6g}", flush=True)
    optimizer.zero_grad(set_to_none=True)
    verify_freeze_integrity(transformer, expected_lora_count=len(active))
    if not all(torch.isfinite(value).all() for value in active):
        raise RuntimeError("Correction SFT produced non-finite LoRA weights")
    final_digest = lora_parameters_digest(transformer)
    if initial_digest == final_digest:
        raise RuntimeError("Correction SFT did not change the LoRA")
    policy = sha256_json({"base_manifest_sha256": base_sha, "lora": final_digest, "step": steps,
                          "dataset_sha256": dataset_sha, "mode": cfg.sft.mode, "weighting": cfg.sft.weighting})
    checkpoint = output / f"checkpoint-{steps:06d}"
    marker = save_checkpoint(checkpoint, transformer, optimizer, cfg=cfg, step=steps, base_sha256=base_sha,
                             policy_version=policy, extra={"dataset": dataset_record, "parent": parent,
                                                           "example_order": order, "mode": cfg.sft.mode,
                                                           "weighting": cfg.sft.weighting})
    restored = load_checkpoint(checkpoint, transformer, None, cfg=cfg, base_sha256=base_sha)
    if restored["commit_sha256"] != marker["commit_sha256"] or lora_parameters_digest(transformer) != final_digest:
        raise RuntimeError("Correction SFT reload did not reproduce the checkpoint LoRA")

    transformer.eval()
    smoke = prepared[order[0]]
    seed = (cfg.seed + 10000) % 2**64
    rollout = sample_candidate(pipe, smoke.condition, seed=seed, steps=inference_steps, policy_version=policy)
    image = decode_latent(pipe, rollout.final_latent, smoke.condition.target_hw)
    if image.size != smoke.condition.target_hw[::-1] or rollout.replay:
        raise RuntimeError("Correction SFT smoke failed the locked ODE and canvas contract")
    image_path = output / "smoke.png"
    with image_path.open("xb") as stream:
        image.convert("RGB").save(stream, format="PNG")
    frozen_unchanged = _frozen_digest(pipe) == frozen_digest and all(p.grad is None for p in frozen)
    if not frozen_unchanged:
        raise RuntimeError("A frozen Qwen parameter changed during correction SFT")

    report = {
        "schema": "semantic_correction_sft_v1", "run_signature": cfg.signature(), "base_manifest_sha256": base_sha,
        "dataset": dataset_record, "parent": parent, "initial_policy_version": initial_policy,
        "initialization": initialization, "mode": cfg.sft.mode, "weighting": cfg.sft.weighting,
        "optimizer_updates": history, "policy_version": policy, "freeze": freeze,
        "frozen_sha256": frozen_digest, "frozen_unchanged": frozen_unchanged,
        "initial_lora_digest": initial_digest, "final_lora_digest": final_digest,
        "checkpoint": {"path": checkpoint.name, "commit_sha256": marker["commit_sha256"], "reloaded": True,
                       "weights_sha256": marker["files"][LORA_FILENAME]},
        "smoke": {"image": {"path": image_path.name, "sha256": sha256_bytes(image_path.read_bytes())},
                  "case_id": smoke.case_id, "arm": smoke.arm, "seed": seed, "steps": inference_steps,
                  "condition": smoke.condition.record(), "schedule": rollout.schedule, "policy_version": policy,
                  "initial_noise_sha256": rollout.initial_noise_sha256},
        "peak_allocated_cuda_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
        "peak_reserved_cuda_bytes": torch.cuda.max_memory_reserved(device) if cuda else None,
    }
    _write_json(output / "run.json", report)
    return report
