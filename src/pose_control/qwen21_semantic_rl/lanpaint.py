"""Native PyTorch LanPaint (BiG Score + Overdamped FLD) sampler for Qwen-Image-2.1.

Faithfully ports the Rectified Flow inpainting equations from ``scraed/LanPaint``
(arXiv:2502.03491, ``lanpaint.py`` & ``nodes.py``) directly onto the repository's
``QwenImage21Pipeline`` without ComfyUI or extra package dependencies.

Mask polarity convention:
- Public API uses repository convention: ``edit_mask == 1`` means EDIT (inpaint),
  ``edit_mask == 0`` means PRESERVE (known).
- Internally converted to ``known_mask = 1.0 - edit_mask`` to match LanPaint's
  ``latent_mask`` (1 = known, 0 = unknown).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

from PIL import Image
import torch
from torch.nn import functional as F

from .conditioning import _grid, encode_image, image_slot_spans
from .config import sha256_bytes, sha256_json
from .sampler import _tensor_sha256, decode_latent, prepare_schedule


@dataclass(frozen=True)
class LanPaintConfig:
    """Hyperparameters matching the official Qwen-Image-2.1 LanPaint workflow."""

    steps: int = 20
    lanpaint_steps: int = 5
    step_size: float = 0.2
    lambda_: float = 5.0
    beta: float = 1.0
    friction: float = 15.0
    true_cfg_scale: float = 4.0
    prompt_mode: str = "image_first"
    early_stop: int = 1
    min_step_frac: float = 1.0
    negative_prompt: str = ""
    use_kv_cache: bool = True

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise ValueError("LanPaint requires steps >= 1")
        if self.lanpaint_steps < 0:
            raise ValueError("lanpaint_steps must be nonnegative")
        if self.step_size <= 0 or not math.isfinite(self.step_size):
            raise ValueError("step_size must be finite and positive")
        if self.lambda_ < 0 or not math.isfinite(self.lambda_):
            raise ValueError("lambda_ must be finite and nonnegative")
        if self.beta <= 0 or not math.isfinite(self.beta):
            raise ValueError("beta must be finite and positive")
        if self.true_cfg_scale < 1.0 or not math.isfinite(self.true_cfg_scale):
            raise ValueError("true_cfg_scale must be finite and >= 1.0")
        if self.prompt_mode not in ("image_first", "prompt_first"):
            raise ValueError("prompt_mode must be 'image_first' or 'prompt_first'")
        if self.early_stop < 0:
            raise ValueError("early_stop must be nonnegative")
        if not 0.0 <= self.min_step_frac <= 1.0:
            raise ValueError("min_step_frac must be in [0, 1]")

    @property
    def cfg_big(self) -> float:
        if self.prompt_mode == "image_first":
            return self.true_cfg_scale
        return -0.5

    def to_dict(self) -> dict:
        return {
            "steps": self.steps,
            "lanpaint_steps": self.lanpaint_steps,
            "step_size": self.step_size,
            "lambda": self.lambda_,
            "beta": self.beta,
            "friction": self.friction,
            "true_cfg_scale": self.true_cfg_scale,
            "cfg_big": self.cfg_big,
            "prompt_mode": self.prompt_mode,
            "early_stop": self.early_stop,
            "min_step_frac": self.min_step_frac,
            "negative_prompt": self.negative_prompt,
            "use_kv_cache": self.use_kv_cache,
        }


@dataclass(frozen=True)
class LocalRefinerCondition:
    """Frozen multi-image Qwen-Image-2.1 condition for local LanPaint refinement."""

    prompt: str
    negative_prompt: str
    roles: tuple[str, ...]
    reference_shas: tuple[str, ...]
    reference_token_hws: tuple[tuple[int, int], ...]
    canvas_role: str
    target_hw: tuple[int, int]
    base_sha256: str
    condition_sha256: str
    reference_latents: torch.Tensor
    canvas_latent: torch.Tensor
    prompt_embeds: torch.Tensor
    prompt_mask: torch.Tensor | None
    img_mask: torch.Tensor
    neg_prompt_embeds: torch.Tensor | None
    neg_prompt_mask: torch.Tensor | None
    neg_img_mask: torch.Tensor | None

    @property
    def target_token_hw(self) -> tuple[int, int]:
        return self.target_hw[0] // 16, self.target_hw[1] // 16

    def record(self) -> dict:
        return {
            "schema": "local_refiner_condition_v1",
            "condition_sha256": self.condition_sha256,
            "base_manifest_sha256": self.base_sha256,
            "target_hw": list(self.target_hw),
            "canvas_role": self.canvas_role,
            "prompt": self.prompt,
            "negative_prompt": self.negative_prompt,
            "has_negative_embeds": self.neg_prompt_embeds is not None,
            "references": [
                {"role": role, "sha256": sha, "token_hw": list(hw)}
                for role, sha, hw in zip(self.roles, self.reference_shas, self.reference_token_hws, strict=True)
            ],
        }


def _pack_edit_mask(edit_mask: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
    """Convert an RGB [H, W] or packed [T] edit mask (1=edit, 0=keep) to binary [1, T, 1]."""
    th, tw = _grid(target_hw)
    if (
        not torch.is_tensor(edit_mask)
        or edit_mask.is_complex()
        or tuple(edit_mask.shape) not in (target_hw, (th * tw,))
    ):
        raise ValueError(f"edit_mask must have shape {target_hw} or ({th * tw},), got {tuple(edit_mask.shape)}")
    values = edit_mask.detach().float()
    if not torch.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("edit_mask values must be finite in [0, 1]")
    if tuple(values.shape) == target_hw:
        pooled = F.avg_pool2d(values[None, None], kernel_size=16).reshape(th * tw)
    else:
        pooled = values.reshape(th * tw)
    # Match LanPaint KSamplerX0Inpaint binary thresholding at 0.5 on token grid.
    return (pooled > 0.5).float().reshape(1, th * tw, 1)


@torch.no_grad()
def encode_local_refiner_condition(
    pipe,
    prompt: str,
    references: Mapping[str, Image.Image],
    *,
    canvas_role: str = "canvas",
    target_hw: tuple[int, int],
    base_sha256: str,
    need_negative: bool = True,
    negative_prompt: str = "",
) -> LocalRefinerCondition:
    """Encode ordered PIL reference images into a frozen Qwen-Image-2.1 refiner condition."""
    if not references or canvas_role not in references:
        raise ValueError(f"references must contain canvas_role={canvas_role!r}")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("A non-empty prompt is required")
    if pipe.vae_scale_factor != 16 or pipe.latent_channels != 64:
        raise ValueError("Local refiner requires Qwen-Image-2.1 (vae_scale_factor=16, latent_channels=64)")
    th, tw = _grid(target_hw)

    roles: list[str] = []
    ref_shas: list[str] = []
    ref_hws: list[tuple[int, int]] = []
    rgba_images: list[Image.Image] = []
    canvas_index = -1

    for idx, (role, im) in enumerate(references.items()):
        rgba = im.convert("RGBA")
        if role == canvas_role:
            if (rgba.height, rgba.width) != target_hw:
                raise ValueError(
                    f"Canvas role {role!r} size {(rgba.height, rgba.width)} does not match target_hw={target_hw}"
                )
            canvas_index = idx
        grid_hw = _grid((rgba.height, rgba.width))
        roles.append(role)
        ref_shas.append(sha256_bytes(rgba.tobytes()))
        ref_hws.append(grid_hw)
        rgba_images.append(rgba)

    text_device = next(pipe.text_encoder.parameters()).device
    dit_device = next(pipe.transformer.parameters()).device
    expected_spans = tuple(h * w // 4 for h, w in ref_hws)

    embeds, prompt_mask, ref_mask = pipe.encode_prompt(prompt, image=rgba_images, device=text_device)
    ref_mask = ref_mask.bool()
    image_slot_spans(ref_mask, expected_spans)
    img_mask = torch.cat((ref_mask, ref_mask.new_ones(1, th * tw // 4)), dim=1)

    neg_embeds = neg_mask = neg_img_mask = None
    if need_negative:
        neg_embeds, neg_mask, neg_ref_mask = pipe.encode_prompt(
            negative_prompt, image=rgba_images, device=text_device
        )
        neg_ref_mask = neg_ref_mask.bool()
        image_slot_spans(neg_ref_mask, expected_spans)
        neg_img_mask = torch.cat((neg_ref_mask, neg_ref_mask.new_ones(1, th * tw // 4)), dim=1)

    encoded_refs = [encode_image(pipe, im).to(dit_device, dtype=embeds.dtype) for im in rgba_images]
    ref_latents = torch.cat(encoded_refs, dim=1)
    canvas_latent = encoded_refs[canvas_index].clone()

    digest = sha256_json({
        "schema": "local_refiner_condition_v1",
        "base_manifest_sha256": base_sha256,
        "prompt": prompt,
        "negative_prompt": negative_prompt if need_negative else None,
        "canvas_role": canvas_role,
        "target_hw": list(target_hw),
        "references": [[r, s, list(hw)] for r, s, hw in zip(roles, ref_shas, ref_hws, strict=True)],
        "dtype": str(embeds.dtype),
    })

    return LocalRefinerCondition(
        prompt=prompt,
        negative_prompt=negative_prompt,
        roles=tuple(roles),
        reference_shas=tuple(ref_shas),
        reference_token_hws=tuple(ref_hws),
        canvas_role=canvas_role,
        target_hw=target_hw,
        base_sha256=base_sha256,
        condition_sha256=digest,
        reference_latents=ref_latents,
        canvas_latent=canvas_latent,
        prompt_embeds=embeds.to(dit_device),
        prompt_mask=None if prompt_mask is None else prompt_mask.to(dit_device),
        img_mask=img_mask.to(dit_device),
        neg_prompt_embeds=None if neg_embeds is None else neg_embeds.to(dit_device),
        neg_prompt_mask=None if neg_mask is None else neg_mask.to(dit_device),
        neg_img_mask=None if neg_img_mask is None else neg_img_mask.to(dit_device),
    )


class _KVCachePair:
    """Manage cond/uncond causal KV caches across outer Euler + inner Langevin calls."""

    def __init__(self, transformer, *, enabled: bool, need_uncond: bool) -> None:
        self.enabled = False
        self.cond_cache = None
        self.neg_cache = None
        self.cond_extracted = False
        self.neg_extracted = False
        if not enabled:
            return
        cfg = getattr(transformer, "config", None)
        blocks = getattr(transformer, "transformer_blocks", None)
        if not (cfg is not None and bool(getattr(cfg, "causal_condition", False)) and blocks is not None):
            return
        try:
            from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache
        except Exception:
            try:
                from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import QwenImage21KVCache
            except Exception:
                return
        num_blocks = len(blocks)
        self.cond_cache = QwenImage21KVCache(num_blocks)
        self.neg_cache = QwenImage21KVCache(num_blocks) if need_uncond else None
        self.enabled = True

    def next_kwargs(self, *, negative: bool) -> dict:
        if not self.enabled:
            return {}
        if negative:
            if self.neg_cache is None:
                return {}
            mode = "cached" if self.neg_extracted else "extract"
            self.neg_extracted = True
            return {"kv_cache": self.neg_cache, "kv_cache_mode": mode}
        mode = "cached" if self.cond_extracted else "extract"
        self.cond_extracted = True
        return {"kv_cache": self.cond_cache, "kv_cache_mode": mode}


def _predict_velocity_cond(
    transformer,
    condition: LocalRefinerCondition,
    target: torch.Tensor,
    timestep: float | torch.Tensor,
    *,
    negative: bool = False,
    kv_caches: _KVCachePair | None = None,
) -> torch.Tensor:
    th, tw = condition.target_token_hw
    grids = (*condition.reference_token_hws, (th, tw))
    if negative:
        if condition.neg_prompt_embeds is None or condition.neg_img_mask is None:
            raise ValueError("Negative prompt embeddings were not encoded for CFG")
        enc_states = condition.neg_prompt_embeds
        enc_mask = condition.neg_prompt_mask
        img_mask = condition.neg_img_mask
        ctx_name = "uncond"
    else:
        enc_states = condition.prompt_embeds
        enc_mask = condition.prompt_mask
        img_mask = condition.img_mask
        ctx_name = "cond"

    inputs = {
        "hidden_states": torch.cat((condition.reference_latents, target), dim=1),
        "timestep": torch.as_tensor(timestep, device=target.device, dtype=target.dtype).expand(1) / 1000,
        "encoder_hidden_states": enc_states,
        "encoder_hidden_states_mask": enc_mask,
        "img_shapes": [[(1, h, w) for h, w in grids]],
        "img_mask": img_mask,
        "return_dict": False,
    }
    if kv_caches is not None:
        inputs.update(kv_caches.next_kwargs(negative=negative))
    cache_ctx = getattr(transformer, "cache_context", None)
    if callable(cache_ctx):
        with cache_ctx(ctx_name):
            prediction = transformer(**inputs)[0]
    else:
        prediction = transformer(**inputs)[0]
    return prediction[:, -target.size(1):]


def predict_x0_pair(
    transformer,
    condition: LocalRefinerCondition,
    x_flow: torch.Tensor,
    sigma: float,
    timestep: float | torch.Tensor,
    *,
    cfg: float,
    cfg_big: float,
    kv_caches: _KVCachePair | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predict clean latent estimates (x0, x0_BIG) under Rectified Flow."""
    v_cond = _predict_velocity_cond(transformer, condition, x_flow, timestep, negative=False, kv_caches=kv_caches)
    need_uncond = (cfg > 1.0) or (abs(cfg_big - cfg) > 1e-6)
    if not need_uncond:
        x0 = (x_flow.float() - sigma * v_cond.float()).to(x_flow.dtype)
        return x0, x0

    v_uncond = _predict_velocity_cond(transformer, condition, x_flow, timestep, negative=True, kv_caches=kv_caches)
    diff = v_cond.float() - v_uncond.float()
    v_main = v_uncond.float() + cfg * diff
    x0 = (x_flow.float() - sigma * v_main).to(x_flow.dtype)
    if abs(cfg_big - cfg) <= 1e-6:
        return x0, x0
    v_big = v_uncond.float() + cfg_big * diff
    x0_big = (x_flow.float() - sigma * v_big).to(x_flow.dtype)
    return x0, x0_big


def flow_sigma_to_vp(sigma: float) -> tuple[float, float]:
    """Convert Rectified Flow sigma in [0, 1] to VP (abt, scale = sqrt(abt) + sqrt(1-abt))."""
    s = float(min(max(sigma, 0.0), 1.0))
    one_minus = 1.0 - s
    denom = one_minus * one_minus + s * s
    abt = (one_minus * one_minus) / denom
    scale = math.sqrt(abt) + math.sqrt(max(0.0, 1.0 - abt))
    return abt, scale


def effective_langevin_steps(
    base_steps: int,
    abt: float,
    *,
    steps_remaining: int,
    early_stop: int,
    min_step_frac: float,
) -> int:
    """Match upstream LanPaint ``min_step_frac_effective_steps`` + ``EarlyStop`` schedule."""
    if base_steps <= 0 or steps_remaining <= early_stop:
        return 0
    # At sigma == 1.0 (abt == 0), sqrt(abt) == 0 so BiG score has zero dependence on x0/y.
    if abt <= 1e-12:
        return 0
    rem_noise = max(0.0, 1.0 - abt)
    if rem_noise <= 1e-6:
        return 0
    if min_step_frac <= 0.0 or rem_noise >= min_step_frac:
        return base_steps
    return int(round(base_steps * (rem_noise / min_step_frac)))


def _advance_time_overdamped(
    x_t: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    C: torch.Tensor,
    D: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Exact OU substep for dx = -A x dt + C dt + D dW_t in float32."""
    A_dt = A * dt
    exp_neg = torch.exp(-A_dt)
    abs_A = torch.abs(A)
    k = torch.where(abs_A < 1e-8, dt, (-torch.expm1(-A_dt)) / A)
    k2 = torch.where(abs_A < 1e-8, dt, (-torch.expm1(-2.0 * A_dt)) / (2.0 * A))
    mean = exp_neg * x_t + k * C
    var = (D * D) * k2
    noise = torch.randn(x_t.shape, dtype=torch.float32, device=x_t.device, generator=generator)
    return mean + noise * torch.sqrt(torch.clamp(var, min=0.0))


@torch.no_grad()
def lanpaint_step(
    transformer,
    condition: LocalRefinerCondition,
    x: torch.Tensor,
    *,
    y_latent: torch.Tensor,
    fixed_noise: torch.Tensor,
    known_mask: torch.Tensor,
    sigma: float,
    next_sigma: float,
    timestep: float | torch.Tensor,
    steps_remaining: int,
    cfg: LanPaintConfig,
    generator: torch.Generator,
    kv_caches: _KVCachePair | None = None,
) -> tuple[torch.Tensor, int]:
    """Run one outer Euler step with LanPaint replace + BiG Score + Overdamped FLD inner steps.

    Args:
        known_mask: ``[1, T, 1]`` float tensor where 1 = preserve (known), 0 = edit (unknown).
    Returns:
        ``(x_next, inner_steps_executed)``
    """
    dtype = x.dtype
    abt, scale = flow_sigma_to_vp(sigma)
    known = known_mask.to(device=x.device, dtype=torch.float32)
    unknown = 1.0 - known
    y_f = y_latent.float()

    # 1. Replace known region with exact flow-noised known latent at current sigma.
    y_noisy = (1.0 - sigma) * y_f + sigma * fixed_noise.float()
    x_flow_f = x.float() * unknown + y_noisy * known

    # 2. Switch from Rectified Flow to Variance-Preserving coordinates.
    x_t = x_flow_f * scale

    # 3. Inner Overdamped Fast Langevin Dynamics with Bidirectional Guided (BiG) Score.
    n_eff = effective_langevin_steps(
        cfg.lanpaint_steps,
        abt,
        steps_remaining=steps_remaining,
        early_stop=cfg.early_stop,
        min_step_frac=cfg.min_step_frac,
    )
    if n_eff > 0:
        one_minus_abt = max(1.0 - abt, 1e-6)
        sqrt_abt = math.sqrt(abt)
        eff_step_size = cfg.step_size * max(one_minus_abt, cfg.min_step_frac)
        dtx = eff_step_size
        dty = eff_step_size * cfg.beta
        A_x = 1.0 / one_minus_abt
        A_y = (1.0 + cfg.lambda_) / one_minus_abt
        A = A_x * unknown + A_y * known
        dt = dtx * unknown + dty * known
        D = math.sqrt(2.0)

        def coef_c(cur_x_t: torch.Tensor) -> torch.Tensor:
            cur_flow = (cur_x_t / scale).to(dtype)
            x0, x0_big = predict_x0_pair(
                transformer, condition, cur_flow, sigma, timestep,
                cfg=cfg.true_cfg_scale, cfg_big=cfg.cfg_big, kv_caches=kv_caches,
            )
            score_x = -(cur_x_t - x0.float())
            score_y = -(1.0 + cfg.lambda_) * (cur_x_t - y_f) + cfg.lambda_ * (cur_x_t - x0_big.float())
            x0_eff = cur_x_t + score_x * unknown + score_y * known
            return (sqrt_abt * x0_eff - cur_x_t) / one_minus_abt + A * cur_x_t

        prev_c: torch.Tensor | None = None
        for _ in range(n_eff):
            if prev_c is None:
                c_val = coef_c(x_t)
                x_t = _advance_time_overdamped(x_t, dt, A, c_val, D, generator)
                prev_c = c_val
            else:
                x_t = _advance_time_overdamped(x_t, dt * 0.5, A, prev_c, D, generator)
                c_new = coef_c(x_t)
                x_t = x_t + (c_new - prev_c) * dt
                x_t = _advance_time_overdamped(x_t, dt * 0.5, A, c_new, D, generator)
                prev_c = c_new

    # 4. Return to Rectified Flow coordinates and compute final clean x0 prediction.
    x_after = (x_t / scale).to(dtype)
    x0_out, _ = predict_x0_pair(
        transformer, condition, x_after, sigma, timestep,
        cfg=cfg.true_cfg_scale, cfg_big=cfg.true_cfg_scale, kv_caches=kv_caches,
    )
    x0_merged = x0_out.float() * unknown + y_f * known

    # 5. Outer Euler step: exact flow update x_next = x + (next_sigma - sigma) * (x - x0_merged) / sigma.
    if next_sigma <= 0.0:
        x_next = x0_merged.to(dtype)
    else:
        v_eff = (x_after.float() - x0_merged) / max(sigma, 1e-6)
        x_next = (x_after.float() + (next_sigma - sigma) * v_eff).to(dtype)
    return x_next, n_eff


@torch.no_grad()
def sample_lanpaint(
    pipe,
    condition: LocalRefinerCondition,
    edit_mask: torch.Tensor,
    *,
    seed: int,
    cfg: LanPaintConfig = LanPaintConfig(),
    use_repaint: bool = False,
) -> tuple[Image.Image, dict]:
    """Run masked local inpainting on a Qwen-Image-2.1 canvas via LanPaint (or RePaint ablation).

    Args:
        edit_mask: ``[H, W]`` or ``[T]`` tensor with ``1 = edit``, ``0 = preserve``.
    Returns:
        ``(decoded_pil_rgb, trace_dict)``
    """
    th, tw = condition.target_token_hw
    device = condition.canvas_latent.device
    dtype = condition.canvas_latent.dtype

    edit_tokens = _pack_edit_mask(edit_mask, condition.target_hw).to(device=device, dtype=torch.float32)
    known_tokens = 1.0 - edit_tokens

    scheduler, mu = prepare_schedule(pipe, th * tw, cfg.steps, device)
    sigma_values = scheduler.sigmas.detach().cpu().tolist()
    timesteps = scheduler.timesteps.detach().cpu().tolist()

    generator = torch.Generator(device=device).manual_seed(seed)
    noise_5d = torch.randn((1, 1, 64, th, tw), device=device, dtype=dtype, generator=generator)
    noise_sha = _tensor_sha256(noise_5d)
    fixed_noise = pipe._pack_latents(noise_5d, 1, 64, th, tw)
    y_latent = condition.canvas_latent

    # Start from pure noise at sigma_0 (matching ComfyUI LanPaint_KSampler denoise=1.0).
    s0 = float(sigma_values[0])
    latent = ((1.0 - s0) * y_latent.float() + s0 * fixed_noise.float()).to(dtype)

    need_uncond = (cfg.true_cfg_scale > 1.0) or (abs(cfg.cfg_big - cfg.true_cfg_scale) > 1e-6)
    kv_caches = _KVCachePair(pipe.transformer, enabled=cfg.use_kv_cache, need_uncond=need_uncond)

    inner_counts: list[int] = []
    total_steps = len(timesteps)
    for i, timestep in enumerate(scheduler.timesteps):
        sigma = float(sigma_values[i])
        next_sigma = float(sigma_values[i + 1])
        if use_repaint:
            x0_out, _ = predict_x0_pair(
                pipe.transformer, condition, latent, sigma, timestep,
                cfg=cfg.true_cfg_scale, cfg_big=cfg.true_cfg_scale, kv_caches=kv_caches,
            )
            v_eff = (latent.float() - x0_out.float()) / max(sigma, 1e-6)
            candidate = (latent.float() + (next_sigma - sigma) * v_eff).to(dtype)
            known_next = ((1.0 - next_sigma) * y_latent.float() + next_sigma * fixed_noise.float()).to(dtype)
            latent = torch.where(known_tokens.bool(), known_next, candidate)
            inner_counts.append(0)
        else:
            latent, n_eff = lanpaint_step(
                pipe.transformer,
                condition,
                latent,
                y_latent=y_latent,
                fixed_noise=fixed_noise,
                known_mask=known_tokens,
                sigma=sigma,
                next_sigma=next_sigma,
                timestep=timestep,
                steps_remaining=total_steps - i,
                cfg=cfg,
                generator=generator,
                kv_caches=kv_caches,
            )
            inner_counts.append(n_eff)

    # Hard latent preservation assertion on known tokens at sigma = 0.
    preserved_sel = known_tokens[0, :, 0] > 0.5
    max_known_latent_err = 0.0
    if bool(preserved_sel.any()):
        max_known_latent_err = float(
            (latent[:, preserved_sel].float() - y_latent[:, preserved_sel].float()).abs().max().item()
        )
        if max_known_latent_err > 1e-5:
            raise RuntimeError(
                f"LanPaint known-region latent drift exceeded tolerance: {max_known_latent_err:.3e}"
            )

    decoded = decode_latent(pipe, latent, condition.target_hw).convert("RGB")
    trace = {
        "schema": "lanpaint_refiner_trace_v1",
        "sampler": "repaint_baseline" if use_repaint else "lanpaint_fld_big",
        "seed": seed,
        "initial_noise_sha256": noise_sha,
        "config": cfg.to_dict(),
        "kv_cache_active": kv_caches.enabled,
        "condition": condition.record(),
        "token_hw": [th, tw],
        "edit_tokens": int((edit_tokens > 0.5).sum().item()),
        "known_tokens": int(preserved_sel.sum().item()),
        "max_known_latent_error": max_known_latent_err,
        "inner_langevin_steps": inner_counts,
        "total_inner_steps": int(sum(inner_counts)),
        "schedule": {
            "mu": mu,
            "sigmas": sigma_values,
            "timesteps": timesteps,
        },
        "rgb_sha256": sha256_bytes(decoded.tobytes()),
    }
    return decoded, trace
