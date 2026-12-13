"""Frozen Qwen-Image-2.1 conditions on ordered, pre-aligned image canvases."""
from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Mapping

from PIL import Image
import torch

from .config import sha256_bytes, sha256_json


_ROLE_ORDERS = {
    ("source", "pose"),
    ("source", "pose", "interaction"),
    ("source", "pose", "failed"),
    ("source", "pose", "interaction", "failed"),
}


def condition_digest(prompt, base_sha, hw, references, dtype):
    """One versioned identity for encoding, live replay and saved candidate audits."""
    return sha256_json({
        "schema": "semantic_rl_condition_v1", "base_manifest_sha256": base_sha,
        "prompt": prompt, "target_hw": list(hw), "references": list(references), "dtype": str(dtype),
    })


@dataclass(frozen=True)
class Condition:
    prompt: str
    references: tuple[tuple[str, Path, str, tuple[int, int]], ...]
    target_hw: tuple[int, int]
    base_sha256: str
    condition_sha256: str
    reference_latents: torch.Tensor
    prompt_embeds: torch.Tensor
    prompt_mask: torch.Tensor | None
    img_mask: torch.Tensor
    _versions: tuple[int | None, ...] = field(init=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "_versions", self._tensor_versions())

    def _tensor_versions(self) -> tuple[int | None, ...]:
        return tuple(
            None if tensor is None or tensor.is_inference() else tensor._version
            for tensor in (self.reference_latents, self.prompt_embeds, self.prompt_mask, self.img_mask)
        )

    def verify_identity(self) -> None:
        expected = condition_digest(self.prompt, self.base_sha256, self.target_hw,
                                    ((role, sha, hw) for role, _, sha, hw in self.references),
                                    self.prompt_embeds.dtype)
        if expected != self.condition_sha256:
            raise ValueError("Replay condition metadata differs from its recorded SHA256")

    def verify_frozen(self) -> None:
        if self._tensor_versions() != self._versions:
            raise ValueError("Encoded condition tensors changed in place")

    @property
    def roles(self) -> tuple[str, ...]:
        return tuple(role for role, _, _, _ in self.references)

    @property
    def reference_token_hws(self) -> tuple[tuple[int, int], ...]:
        return tuple(hw for _, _, _, hw in self.references)

    @property
    def target_token_hw(self) -> tuple[int, int]:
        return self.target_hw[0] // 16, self.target_hw[1] // 16

    def record(self) -> dict:
        return {
            "condition_sha256": self.condition_sha256,
            "base_manifest_sha256": self.base_sha256,
            "target_hw": list(self.target_hw),
            "prompt": self.prompt,
            "dtype": str(self.prompt_embeds.dtype),
            "references": [
                {"role": role, "path": str(path), "sha256": sha, "token_hw": list(hw)}
                for role, path, sha, hw in self.references
            ],
        }


def _grid(hw: tuple[int, int]) -> tuple[int, int]:
    h, w = hw
    if any(side < 32 or side % 32 for side in hw):
        raise ValueError(f"Qwen-Image-2.1 requires an exact 32-pixel-aligned canvas, got {hw}")
    return h // 16, w // 16


def image_slot_spans(mask: torch.Tensor, expected: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    """Validate each uninterrupted image-pad span, including reference order."""
    if mask.ndim != 2 or mask.shape[0] != 1 or mask.dtype != torch.bool:
        raise ValueError("Expected a batch-one boolean image pad mask")
    transitions = torch.nn.functional.pad(mask[0].to(torch.int8), (1, 1)).diff()
    starts = torch.where(transitions == 1)[0].tolist()
    ends = torch.where(transitions == -1)[0].tolist()
    if tuple(end - start for start, end in zip(starts, ends)) != expected:
        raise ValueError(f"Wrong per-image vision slots: {list(zip(starts, ends))}, expected sizes {expected}")
    return tuple(zip(starts, ends))


@torch.no_grad()
def encode_image(pipe, image: Image.Image) -> torch.Tensor:
    """Normalize and pack one VAE canvas into [1, H/16*W/16, 64]."""
    h, w = _grid((image.height, image.width))
    vae_param = next(pipe.vae.parameters())
    value = pipe.image_processor.preprocess(image.convert("RGBA"), width=image.width, height=image.height)
    value = value.unsqueeze(2).to(device=vae_param.device, dtype=vae_param.dtype)
    latent = pipe._encode_vae_image(value, torch.Generator(device=vae_param.device).manual_seed(0))
    if latent.shape != (1, 64, 1, h, w):
        raise ValueError(f"Unexpected Qwen-Image-2.1 VAE shape {tuple(latent.shape)}")
    return pipe._pack_latents(latent, 1, 64, h, w)


@torch.no_grad()
def encode_condition(
    pipe,
    prompt: str,
    references: Mapping[str, str | Path],
    *,
    target_hw: tuple[int, int],
    base_sha256: str,
) -> Condition:
    """Read the exact canvases used in both frozen encoders and bind their provenance."""
    if tuple(references) not in _ROLE_ORDERS:
        raise ValueError("Expected ordered [source, pose, (interaction), (failed)] references")
    if pipe.vae_scale_factor != 16 or pipe.latent_channels != 64:
        raise ValueError("This condition contract requires Qwen-Image-2.1 unpatched 64-channel latents")
    if len(base_sha256) != 64 or any(c not in "0123456789abcdef" for c in base_sha256):
        raise ValueError("A pinned base manifest SHA256 is required")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("An editing prompt is required")
    th, tw = _grid(target_hw)
    provenance, images = [], []
    for role, location in references.items():
        path = Path(location).resolve(strict=True)
        data = path.read_bytes()
        with Image.open(BytesIO(data)) as im:
            image = im.convert("RGBA")
        if role in ("pose", "failed") and (image.height, image.width) != target_hw:
            raise ValueError(f"{role} must already be aligned to the target canvas")
        provenance.append((role, path, sha256_bytes(data), _grid((image.height, image.width))))
        images.append(image)

    text_device = next(pipe.text_encoder.parameters()).device
    dit_device = next(pipe.transformer.parameters()).device
    embeds, prompt_mask, ref_mask = pipe.encode_prompt(prompt, image=images, device=text_device)
    if ref_mask.shape != embeds.shape[:2]:
        raise ValueError("Qwen VLM mask and embedding shapes differ")
    ref_mask = ref_mask.bool()
    image_slot_spans(ref_mask, tuple(h * w // 4 for _, _, _, (h, w) in provenance))
    img_mask = torch.cat((ref_mask, ref_mask.new_ones(1, th * tw // 4)), dim=1)
    refs = torch.cat([encode_image(pipe, image).to(dit_device, dtype=embeds.dtype) for image in images], dim=1)
    condition_sha = condition_digest(prompt, base_sha256, target_hw,
                                     ((role, sha, hw) for role, _, sha, hw in provenance), embeds.dtype)
    return Condition(
        prompt, tuple(provenance), target_hw, base_sha256, condition_sha,
        refs, embeds.to(dit_device), None if prompt_mask is None else prompt_mask.to(dit_device),
        img_mask.to(dit_device),
    )


def build_transformer_inputs(condition: Condition, target: torch.Tensor, timestep: float | torch.Tensor) -> dict:
    condition.verify_frozen()
    th, tw = condition.target_token_hw
    if target.shape != (1, th * tw, 64) or target.device != condition.reference_latents.device:
        raise ValueError("Packed target must match its condition canvas and device")
    if target.dtype != condition.reference_latents.dtype:
        raise ValueError("Target and reference latent dtypes differ")
    grids = (*condition.reference_token_hws, (th, tw))
    return {
        "hidden_states": torch.cat((condition.reference_latents, target), dim=1),
        "timestep": torch.as_tensor(timestep, device=target.device, dtype=target.dtype).expand(1) / 1000,
        "encoder_hidden_states": condition.prompt_embeds,
        "encoder_hidden_states_mask": condition.prompt_mask,
        "img_shapes": [[(1, h, w) for h, w in grids]],
        "img_mask": condition.img_mask,
        "return_dict": False,
    }


def predict_velocity(transformer, condition: Condition, target: torch.Tensor, timestep: float | torch.Tensor) -> torch.Tensor:
    with transformer.cache_context("cond"):
        prediction = transformer(**build_transformer_inputs(condition, target, timestep))[0]
    image_tokens = condition.reference_latents.size(1) + target.size(1)
    # Qwen projects the joint text and image sequence, after expanding each image slot four-fold.
    text_tokens = condition.img_mask.size(1) - image_tokens // 4
    if prediction.shape != (1, text_tokens + image_tokens, target.size(2)):
        raise ValueError(f"Unexpected Qwen joint output shape {tuple(prediction.shape)}")
    return prediction[:, -target.size(1):]
