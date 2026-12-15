"""Official Euler denoising with explicit stochastic Flow-SDE replay steps."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from io import BytesIO
import json
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image
import torch

from src.data.canvas_contract import CanvasSpec

from .conditioning import Condition, predict_velocity
from .config import assert_no_secrets, sha256_bytes
from .flow_sde import TokenReplay, transition_tokens
from .output_image import save_generated


@dataclass(frozen=True)
class Rollout:
    seed: int
    initial_noise_sha256: str
    final_latent: torch.Tensor
    replay: tuple[TokenReplay, ...]
    step_latents: tuple[torch.Tensor, ...]
    condition_sha256: str
    policy_version: str
    noise_level: float
    schedule: dict


SDE_WINDOWS = {"early": (1, 2, 3), "middle": (4, 5, 6), "late": (7, 8, 9), "spread": (2, 5, 8)}


def intervention_step(window, sigmas, group_index):
    """One valid transition per candidate, rotating only over the selected ten-step window."""
    if window not in SDE_WINDOWS or len(sigmas) != 11:
        raise ValueError("Expected a named ten-step intervention")
    valid = [i for i in SDE_WINDOWS[window] if 0 <= sigmas[i+1] < sigmas[i] < 1]
    if not valid:
        raise ValueError("No valid interior sigma in the selected window")
    return choose_sde_steps(valid, "cycle", group_index)


def choose_sde_steps(steps: Sequence[int], mode: str, group_index: int) -> tuple[int, ...]:
    values = tuple(steps)
    if group_index < 0 or len(set(values)) != len(values) or any(type(i) is not int or i < 0 for i in values):
        raise ValueError("SDE indices must be distinct nonnegative integers and group index must be nonnegative")
    if mode == "multi":
        return tuple(sorted(values))
    if mode == "cycle":
        return (values[group_index % len(values)],) if values else ()
    raise ValueError(f"Unknown SDE mode {mode}")


def prepare_schedule(pipe, token_count: int, steps: int, device: torch.device, sigmas=None):
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_shift, retrieve_timesteps

    if steps <= 0:
        raise ValueError("A rollout requires at least one denoising step")
    scheduler = type(pipe.scheduler).from_config(pipe.scheduler.config)
    if scheduler.config.get("stochastic_sampling", False):
        raise ValueError("Expected a deterministic Euler scheduler outside explicit SDE steps")
    mu = calculate_shift(
        token_count, scheduler.config.get("base_image_seq_len", 256),
        scheduler.config.get("max_image_seq_len", 4096), scheduler.config.get("base_shift", 0.5),
        scheduler.config.get("max_shift", 1.15),
    )
    raw_sigmas = np.linspace(1.0, 1 / steps, steps) if sigmas is None else sigmas
    retrieve_timesteps(scheduler, steps, device, sigmas=raw_sigmas, mu=mu)
    scheduler.set_begin_index(0)
    return scheduler, mu


def _tensor_sha256(tensor: torch.Tensor) -> str:
    return sha256_bytes(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())


@torch.no_grad()
def sample_candidate(
    pipe,
    condition: Condition,
    *,
    seed: int,
    steps: int,
    policy_version: str,
    sde_steps: Sequence[int] = (),
    noise_level: float = 0.7,
    save_all_step_latents: bool = False,
    sigmas=None,
    ode_post_step: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor] | None = None,
    velocity_intervention: Callable[[int, torch.Tensor, float, torch.Tensor], torch.Tensor] | None = None,
) -> Rollout:
    th, tw = condition.target_token_hw
    device, dtype = condition.prompt_embeds.device, condition.prompt_embeds.dtype
    scheduler, mu = prepare_schedule(pipe, th * tw, steps, device, sigmas)
    sde_steps = choose_sde_steps(sde_steps, "multi", 0)
    if ode_post_step is not None and sde_steps:
        raise ValueError("ODE post-step blending requires a deterministic rollout")
    sigma_values = scheduler.sigmas.detach().cpu().tolist()
    if any(i >= len(scheduler.timesteps) or not 0 < sigma_values[i] < 1 for i in sde_steps):
        raise ValueError("Each SDE step must exist and start at an interior sigma (0 < sigma < 1)")
    if not policy_version:
        raise ValueError("A policy version is required to reconstruct the trajectory")

    generator = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn((1, 1, 64, th, tw), device=device, dtype=dtype, generator=generator)
    noise_sha = _tensor_sha256(noise)
    latent = pipe._pack_latents(noise, 1, 64, th, tw)
    initial_latent = latent
    replay = []
    all_latents = [latent.cpu().contiguous()] if save_all_step_latents else []
    timesteps = scheduler.timesteps.detach().cpu().tolist()
    for i, timestep in enumerate(scheduler.timesteps):
        velocity = predict_velocity(pipe.transformer, condition, latent, timestep)
        if velocity_intervention is not None:
            velocity = velocity_intervention(i, latent, timesteps[i], velocity)
        # Advancing Euler's scheduler index is required even when the SDE action replaces its output.
        candidate = scheduler.step(velocity, timestep, latent, return_dict=False)[0]
        if i in sde_steps:
            sigma, next_sigma = sigma_values[i:i + 2]
            candidate, logp, _, _ = transition_tokens(
                latent, velocity, sigma, next_sigma, noise_level=noise_level, generator=generator,
            )
            replay.append(TokenReplay(
                latent.cpu().contiguous(), candidate.cpu().contiguous(), logp.cpu().contiguous(),
                i, timesteps[i], sigma, next_sigma, condition.condition_sha256, policy_version, noise_level,
            ))
        if ode_post_step is not None:
            candidate = ode_post_step(candidate, initial_latent, sigma_values[i + 1])
            if (candidate.shape, candidate.dtype, candidate.device) != (latent.shape, latent.dtype, latent.device):
                raise ValueError("ODE post-step blending must preserve the packed target contract")
        latent = candidate
        if save_all_step_latents:
            all_latents.append(latent.cpu().contiguous())

    schedule = {
        "scheduler": type(scheduler).__name__,
        "scheduler_config": dict(scheduler.config),
        "mu": mu,
        "sigmas": sigma_values,
        "timesteps": timesteps,
        "sde_steps": list(sde_steps),
    }
    if velocity_intervention is not None:
        schedule["intervention"] = True
    return Rollout(
        seed, noise_sha, latent.cpu().contiguous(), tuple(replay), tuple(all_latents),
        condition.condition_sha256, policy_version, noise_level, schedule,
    )


def replay_transition(
    transformer,
    condition: Condition,
    row: TokenReplay,
    rollout_policy_version: str,
    *,
    noise_level: float,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Evaluate the observed action under the current weights for the locked rollout batch."""
    condition.verify_identity()
    if row.condition_sha256 != condition.condition_sha256:
        raise ValueError("Replay condition does not match the rollout")
    if row.policy_version != rollout_policy_version:
        raise ValueError("Replay policy version is stale or belongs to another batch")
    if row.noise_level != noise_level:
        raise ValueError("Replay noise level does not match the sampled transition")
    device = condition.reference_latents.device
    state = row.state.to(device)
    velocity = predict_velocity(transformer, condition, state, row.timestep)
    _, logp, mean, variance = transition_tokens(
        state, velocity, row.sigma, row.next_sigma, noise_level=noise_level, action=row.action.to(device),
    )
    return logp, mean, variance


@torch.no_grad()
def decode_latent(pipe, latent: torch.Tensor, hw: tuple[int, int]) -> Image.Image:
    h, w = hw
    vae = next(pipe.vae.parameters())
    value = pipe._unpack_latents(latent.to(vae.device), h, w, pipe.vae_scale_factor).to(vae.dtype)
    mean = value.new_tensor(pipe.vae.config.latents_mean).view(1, 64, 1, 1, 1)
    std = value.new_tensor(pipe.vae.config.latents_std).view(1, 64, 1, 1, 1)
    pixels = pipe.vae.decode(value * std + mean, return_dict=False)[0][:, :, 0]
    return pipe.image_processor.postprocess(pixels, output_type="pil")[0]


def save_rollout(directory: Path, image: Image.Image, rollout: Rollout, condition: Condition, *,
                 target_canvas: CanvasSpec | None = None, prompt_binding: dict | None = None) -> dict:
    if image.size != condition.target_hw[::-1] or rollout.condition_sha256 != condition.condition_sha256:
        raise ValueError("Image or rollout condition does not match the bound canvas")
    record = {
        "schema": "semantic_rl_rollout_v1",
        "seed": rollout.seed,
        "initial_noise_sha256": rollout.initial_noise_sha256,
        "initial_noise_shape": [1, 1, 64, *condition.target_token_hw],
        "dtype": str(rollout.final_latent.dtype),
        "device_type": condition.reference_latents.device.type,
        "noise_level": rollout.noise_level,
        "policy_version": rollout.policy_version,
        "condition": condition.record(),
        "schedule": rollout.schedule,
        "replay_steps": len(rollout.replay),
        "saved_step_latents": len(rollout.step_latents),
    }
    if prompt_binding is not None:
        record.update(schema="semantic_rl_rollout_v2", prompt_binding=prompt_binding)
    assert_no_secrets(record, context="rollout")
    directory.mkdir(parents=True, exist_ok=False)
    record.update(save_generated(directory / "image.png", image, target_canvas))
    trajectory = {
        "final_latent": rollout.final_latent,
        "replay": [asdict(row) for row in rollout.replay],
        "step_latents": rollout.step_latents,
    }
    trajectory_data = BytesIO()
    torch.save(trajectory, trajectory_data)
    binary = trajectory_data.getvalue()
    (directory / "trajectory.pt").write_bytes(binary)
    record["trajectory"] = {"path": "trajectory.pt", "sha256": sha256_bytes(binary)}
    (directory / "rollout.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return record


@torch.no_grad()
def official_ode_parity(pipe, condition: Condition, *, seed: int, policy_version: str) -> dict:
    """Run two independent six-step Euler generations on identical native canvases."""
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions

    h, w = condition.target_hw
    if h != w or condition.roles != ("source", "pose"):
        raise ValueError("The official parity fixture uses two references and a square target")
    images = []
    for _, path, sha, _ in condition.references:
        data = path.read_bytes()
        if sha256_bytes(data) != sha:
            raise ValueError("A reference changed between condition encoding and official parity")
        with Image.open(BytesIO(data)) as image:
            width, height, _ = calculate_dimensions(h * w, image.width / image.height)
            if image.size != (width, height):
                raise ValueError("The official parity fixture must already match the Pipeline reference scale")
            images.append(image.convert("RGBA"))
    sigmas = np.linspace(1.0, 1 / 6, 6)
    ours = sample_candidate(pipe, condition, steps=6, seed=seed, policy_version=policy_version, sigmas=sigmas)
    official = pipe(
        prompt=condition.prompt, image=images, height=h, width=w, num_inference_steps=6,
        generator=torch.Generator(device=condition.prompt_embeds.device).manual_seed(seed),
        sigmas=sigmas, true_cfg_scale=1.0, use_kv_cache=False, output_resolution=h, output_type="latent",
    ).images.cpu()
    error = float((ours.final_latent.float() - official.float()).norm() / official.float().norm().clamp_min(1e-12))
    ours_rgb = np.asarray(decode_latent(pipe, ours.final_latent, (h, w)), dtype=np.float32)
    official_rgb = np.asarray(decode_latent(pipe, official, (h, w)), dtype=np.float32)
    mse = float(np.mean(((ours_rgb - official_rgb) / 255) ** 2))
    psnr = float(-10 * np.log10(mse)) if mse else None
    return {
        "passed": bool(np.isfinite(error) and (error < 1e-2 or mse == 0 or psnr > 35)),
        "latent_relative_l2_error": error,
        "rgb_psnr_db": psnr,
        "rgb_identical": mse == 0,
        "seed": seed,
        "condition_sha256": condition.condition_sha256,
        "policy_version": policy_version,
        "schedule": ours.schedule,
    }
