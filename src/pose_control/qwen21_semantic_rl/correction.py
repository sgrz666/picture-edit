"""Equal-budget correction prompts and native Qwen-Image-2.1 Teacher sampling."""
from __future__ import annotations

from io import BytesIO
import math
from pathlib import Path

from PIL import Image
import torch
from torch.nn import functional as F

from .conditioning import Condition, _grid, encode_condition, image_slot_spans
from .config import assert_no_secrets, sha256_bytes
from .judge.schema import ERRORS, PARTS
from .sampler import _tensor_sha256, decode_latent, sample_candidate


_GENERIC_QUALITY = (
    "Improve the visual quality of the result with coherent proportions, "
    "clean boundaries and natural detail. Preserve the requested edit and composition."
)

# Experimental arm: A4's full semantic feedback plus a token mask that pins the rest of Y0.
MASK_GUIDED_ARM = "A7"
TEACHER_ARMS = ("A4", "A5", MASK_GUIDED_ARM)
# Historical identifiers remain stable in receipts and checkpoint provenance.
CORRECTION_NAMES = {
    "A0": "原始提示词重新生成",
    "A1": "增加通用质量提示词",
    "A2": "只指定修复部位",
    "A3": "指定修复部位和错误类型",
    "A4": "增加具体错误描述和修复提示词",
    "A5": "修复提示词＋失败图片",
    "A6": "使用其他样本的修复提示词",
    MASK_GUIDED_ARM: "修复提示词＋失败图片＋局部蒙版",
}


def mask_guided_prompt(original_prompt: str, region: dict) -> str:
    """Full semantic feedback, as in A4, for the mask-guided correction."""
    return ablation_prompt("A4", original_prompt, region)[1]


def _target_name(region: dict) -> str:
    person_id, part = region.get("person_id"), region.get("body_part")
    if not isinstance(person_id, str) or not person_id.strip() or part not in PARTS:
        raise ValueError("Feedback needs a validated person and body part")
    people = person_id.split("_")
    subject = " and ".join(
        f"Person {person[1:]}" if person.startswith("p") and person[1:].isdigit() else person
        for person in people
    )
    return f"{part.replace('_', ' ')} of {subject}"


def ablation_prompt(
    arm: str, original_prompt: str, region: dict, shuffled_region: dict | None = None,
) -> tuple[str, str]:
    """Hold the original request fixed and vary only the arm's feedback or image mode."""
    if arm not in ("A0", "A1", "A2", "A3", "A4", "A5", "A6"):
        raise ValueError("Unknown correction ablation arm")
    if not isinstance(original_prompt, str) or not original_prompt.strip():
        raise ValueError("An original editing prompt is required")
    assert_no_secrets(original_prompt, context="original editing prompt")
    if arm == "A0":
        return "prompt_only", original_prompt
    if arm == "A1":
        return "prompt_only", f"{original_prompt}\n\n{_GENERIC_QUALITY}"
    if arm == "A6":
        if not isinstance(shuffled_region, dict) or shuffled_region is region:
            raise ValueError("A6 requires shuffled feedback from a separate case")
        region = shuffled_region

    lines = [f"Refine the {_target_name(region)}."]
    if arm != "A2":
        error = region.get("error_type")
        if error not in ERRORS:
            raise ValueError("Feedback needs a validated error category")
        lines.append(f"Address the {error} defect.")
    if arm in ("A4", "A5", "A6"):
        for key, label in (
            ("visual_evidence", "Observed evidence"),
            ("diagnosis", "Diagnosis"),
            ("correction_prompt", "Requested correction"),
        ):
            value = region.get(key, "")
            if not isinstance(value, str):
                raise ValueError("Semantic feedback fields must be text")
            if value.strip():
                lines.append(f"{label}. {value.strip()}")
        preserve = region.get("preserve_constraints", [])
        if not isinstance(preserve, list) or not all(isinstance(value, str) for value in preserve):
            raise ValueError("Preservation constraints must be a list of text")
        if preserve:
            lines.extend(("Preserve the following details.", *(f"- {value.strip()}" for value in preserve if value.strip())))
    prompt = original_prompt + "\n\n" + "\n".join(lines)
    assert_no_secrets(prompt, context="correction prompt")
    return ("image_conditioned" if arm == "A5" else "prompt_only"), prompt


def _token_mask(mask: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    th, tw = _grid(hw)
    if (not torch.is_tensor(mask) or mask.layout != torch.strided or mask.is_complex()
            or tuple(mask.shape) not in (hw, (th * tw,))):
        raise ValueError("Error mask must be an RGB-canvas [H,W] or row-major [T] real tensor")
    pixels = mask.detach().cpu()
    if not torch.isfinite(pixels).all() or ((pixels < 0) | (pixels > 1)).any():
        raise ValueError("Error mask values must be finite in [0,1]")
    pixels = pixels.float()
    if tuple(pixels.shape) == hw:
        return F.avg_pool2d(pixels[None, None], kernel_size=16).reshape(th * tw)
    return pixels.contiguous()


def _schedule_details(
    schedule: dict, *, steps: int, requested_sigmas: list[float], use_kv_cache: bool,
) -> dict:
    timesteps, sigmas = schedule["timesteps"], schedule["sigmas"]
    if (len(timesteps) != steps or len(sigmas) != steps + 1
            or not all(math.isfinite(v) for v in (*timesteps, *sigmas))):
        raise RuntimeError("Qwen scheduler changed the requested correction step count or schedule")
    return {
        **schedule, "requested_sigmas": requested_sigmas, "true_cfg_scale": 1.0, "use_kv_cache": use_kv_cache,
    }


def _reference_images(condition: Condition) -> list[Image.Image]:
    images = []
    for role, path, sha, (th, tw) in condition.references:
        data = path.read_bytes()
        if sha256_bytes(data) != sha:
            raise ValueError(f"The {role} reference changed after Qwen condition encoding")
        with Image.open(BytesIO(data)) as image:
            if image.size != (16 * tw, 16 * th):
                raise ValueError(f"The {role} reference canvas changed after Qwen condition encoding")
            images.append(image.convert("RGBA"))
    return images


def _official_euler(
    pipe, condition: Condition, *, seed: int, steps: int, sigmas: list[float],
) -> tuple[Image.Image, str, dict]:
    """Check the actual KV prefill against the native two-encoder condition."""
    images = _reference_images(condition)
    height, width = condition.target_hw
    th, tw = condition.target_token_hw
    device, dtype = condition.prompt_embeds.device, condition.prompt_embeds.dtype
    generator = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn((1, 1, 64, th, tw), device=device, dtype=dtype, generator=generator)
    initial = pipe._pack_latents(noise, 1, 64, th, tw)
    initial_sha = _tensor_sha256(noise)
    expected_shapes = [[(1, h, w) for h, w in (*condition.reference_token_hws, (th, tw))]]
    refs = condition.reference_latents
    seen = 0

    def verify_prefill(_module, _args, kwargs):
        nonlocal seen
        if kwargs.get("kv_cache_mode") != ("extract" if seen == 0 else "cached"):
            raise RuntimeError("Official Qwen correction did not use its expected KV cache mode")
        if seen == 0:
            condition.verify_frozen()
            if (kwargs["img_shapes"] != expected_shapes or not torch.equal(kwargs["img_mask"], condition.img_mask)
                    or not torch.equal(kwargs["encoder_hidden_states"], condition.prompt_embeds)):
                raise RuntimeError("Official Qwen vision slots differ from the locked correction condition")
            actual_refs, actual_noise = kwargs["hidden_states"].split((refs.size(1), initial.size(1)), dim=1)
            if not torch.equal(actual_refs, refs):
                raise RuntimeError("Official Qwen reference latent order or values differ from the locked correction condition")
            if not torch.equal(actual_noise, initial):
                raise RuntimeError("Official Qwen changed the seeded initial correction noise")
        seen += 1

    handle = pipe.transformer.register_forward_pre_hook(verify_prefill, with_kwargs=True)
    try:
        result = pipe(
            prompt=condition.prompt, image=images, height=height, width=width, output_resolution=height,
            num_inference_steps=steps, sigmas=sigmas, true_cfg_scale=1.0, use_kv_cache=True,
            generator=generator, latents=initial, output_type="pil",
        )
    finally:
        handle.remove()
    if seen != steps or pipe.num_timesteps != steps or len(result.images) != 1:
        raise RuntimeError("Official Qwen correction did not generate a single image for the locked step count")
    schedule = {
        "scheduler": type(pipe.scheduler).__name__,
        "scheduler_config": dict(pipe.scheduler.config),
        "timesteps": pipe.scheduler.timesteps.detach().cpu().tolist(),
        "sigmas": pipe.scheduler.sigmas.detach().cpu().tolist(),
    }
    return result.images[0], initial_sha, schedule


def _repaint_step(
    candidate: torch.Tensor, noise: torch.Tensor, sigma: float, *, failed: torch.Tensor, mask: torch.Tensor,
) -> torch.Tensor:
    if not 0 <= sigma <= 1:
        raise ValueError("Mask-guided Euler requires a flow sigma in [0,1]")
    known = torch.lerp(failed.float(), noise.float(), sigma).to(candidate.dtype)
    blended = torch.lerp(known.float(), candidate.float(), mask).to(candidate.dtype)
    return torch.where(mask == 1, candidate, torch.where(mask == 0, known, blended))


def generate_correction(
    pipe, *, source: Path, pose: Path, failed: Path | None, prompt: str, mode: str, seed: int,
    steps: int, hw: tuple[int, int], base_sha256: str, policy_version: str,
    interaction: Path | None = None, error_mask: torch.Tensor | None = None,
) -> tuple[Image.Image, dict]:
    """Generate one RGB Teacher candidate and its exact condition and schedule trace.

    Mask-guided mode reuses one fixed noise sample for the failed latent at every
    Euler step. Mask values 0 and 1 respectively preserve and edit packed tokens.
    """
    if mode not in ("prompt_only", "image_conditioned", "mask_guided"):
        raise ValueError("Unknown correction mode")
    if not isinstance(prompt, str) or not prompt.strip() or not isinstance(policy_version, str) or not policy_version:
        raise ValueError("Teacher correction needs a prompt and locked policy version")
    if type(steps) is not int or steps < 1 or type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Teacher correction requires a positive step count and unsigned integer seed")
    if len(hw) != 2 or any(type(side) is not int for side in hw):
        raise ValueError("Teacher correction requires an integer RGB canvas shape")
    _grid(hw)
    assert_no_secrets((prompt, policy_version), context="correction inputs")
    if mode == "prompt_only" and failed is not None:
        raise ValueError("prompt_only mode requires failed=None")
    if mode != "prompt_only" and failed is None:
        raise ValueError("Image-conditioned correction needs the failed candidate")
    if (mode == "mask_guided") != (error_mask is not None):
        raise ValueError("An error mask is required only for mask_guided mode")
    mask = _token_mask(error_mask, hw) if error_mask is not None else None
    refs = {"source": source, "pose": pose}
    if interaction is not None:
        refs["interaction"] = interaction
    if failed is not None:
        refs["failed"] = failed
    condition = encode_condition(pipe, prompt, refs, target_hw=hw, base_sha256=base_sha256)
    grid = condition.target_token_hw
    tokens = math.prod(grid)
    ref_slots = image_slot_spans(condition.img_mask[:, :-(tokens // 4)],
                                 tuple(h * w // 4 for h, w in condition.reference_token_hws))
    if pipe.scheduler.config.get("stochastic_sampling", False):
        raise ValueError("Teacher correction requires deterministic Euler scheduling")
    use_kv = (mask is None and hw[0] == hw[1]
              and all(ref_grid == grid for ref_grid in condition.reference_token_hws)
              and bool(getattr(pipe.transformer.config, "causal_condition", False)))
    requested_sigmas = [i / steps for i in range(steps, 0, -1)]
    mask_record = None
    if use_kv:
        sampler_name = "official_kv_euler"
        image, noise_sha, schedule = _official_euler(
            pipe, condition, seed=seed, steps=steps, sigmas=requested_sigmas,
        )
    else:
        sampler_name = "mask_guided_euler" if mask is not None else "custom_euler"
        blend = None
        if mask is not None:
            failed_latents = condition.reference_latents[:, -tokens:]
            weights = mask.to(failed_latents.device).reshape(1, tokens, 1)

            def blend(candidate, noise, sigma):
                return _repaint_step(candidate, noise, sigma, failed=failed_latents, mask=weights)

        rollout = sample_candidate(
            pipe, condition, seed=seed, steps=steps, policy_version=policy_version, sigmas=requested_sigmas,
            ode_post_step=blend,
        )
        noise_sha, schedule = rollout.initial_noise_sha256, rollout.schedule
        if mask is not None:
            if schedule["sigmas"][0] != 1 or schedule["sigmas"][-1] != 0:
                raise RuntimeError("Mask-guided Euler requires exact noise and clean sigma endpoints")
            preserved = mask == 0
            known = failed_latents.detach().cpu()[:, preserved]
            actual = rollout.final_latent[:, preserved]
            if not torch.equal(actual, known):
                raise RuntimeError("Mask-guided Euler did not preserve the failed latent at sigma zero")
            mask_record = {
                "input_shape": list(error_mask.shape), "token_hw": list(grid), "sha256": _tensor_sha256(mask),
                "preserved_tokens": int(preserved.sum()), "editable_tokens": int((mask > 0).sum()),
                "max_preserved_latent_error": 0.0,
            }
        image = decode_latent(pipe, rollout.final_latent, hw)
    if not isinstance(image, Image.Image) or image.size != hw[::-1]:
        raise ValueError("Teacher correction returned an unbound RGB canvas")
    image = image.convert("RGB")
    trace = {
        "schema": "semantic_correction_generation_v1", "mode": mode, "seed": seed, "steps": steps,
        "policy_version": policy_version, "base_manifest_sha256": base_sha256,
        "condition_sha256": condition.condition_sha256, "condition": condition.record(),
        "reference_roles": list(condition.roles),
        "vision_slot_spans": [list(span) for span in ref_slots], "initial_noise_sha256": noise_sha,
        "sampler": sampler_name, "use_kv_cache": use_kv, "error_mask": mask_record,
        "schedule": _schedule_details(schedule, steps=steps, requested_sigmas=requested_sigmas, use_kv_cache=use_kv),
        "rgb_sha256": sha256_bytes(image.tobytes()),
    }
    assert_no_secrets(trace, context="Teacher correction trace")
    return image, trace
