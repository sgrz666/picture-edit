"""Qwen-Image-2.1 DiT LoRA discovery, injection, SHA-checked loading, and freeze auditing."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.pose_control.qwen21_full.frozen_bfs_lora import (
    _file_sha256,
    _freeze_report,
    _is_lora_parameter,
    _require_clean_transformer,
    _tensor_digest,
)


DEFAULT_ATTN_PATTERNS = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0")
DEFAULT_IMG_MLP_PATTERNS = ("img_mlp.proj", "img_mlp.gate_layer", "img_mlp.out")
TEXT_STREAM_PATTERNS = (
    "attn.add_q_proj",
    "attn.add_k_proj",
    "attn.add_v_proj",
    "attn.to_add_out",
    "txt_mlp.proj",
    "txt_mlp.gate_layer",
    "txt_mlp.out",
)


def inspect_linear_modules(transformer: nn.Module) -> dict[str, Any]:
    """Inspect all nn.Linear submodules inside transformer_blocks and classify them."""
    all_linears: list[tuple[str, tuple[int, int]]] = []
    suffix_counts: dict[str, int] = {}
    sample_names: dict[str, str] = {}
    for name, mod in transformer.named_modules():
        if isinstance(mod, nn.Linear):
            shape = (int(mod.out_features), int(mod.in_features))
            all_linears.append((name, shape))
            suffix = re.sub(r"transformer_blocks\.\d+\.", "transformer_blocks.*.", name)
            suffix_counts[suffix] = suffix_counts.get(suffix, 0) + 1
            sample_names.setdefault(suffix, f"{name} {shape}")
    return {
        "total_linear_layers": len(all_linears),
        "patterns": {k: {"count": suffix_counts[k], "example": sample_names[k]} for k in sorted(suffix_counts)},
    }


def discover_target_modules(
    transformer: nn.Module,
    requested_suffixes: list[str] | tuple[str, ...] | None = None,
    *,
    include_text_stream: bool = False,
) -> list[str]:
    """Discover exact Linear module names on the live Qwen2.1 Transformer."""
    suffixes = list(requested_suffixes or (*DEFAULT_ATTN_PATTERNS, *DEFAULT_IMG_MLP_PATTERNS))
    if include_text_stream:
        for pat in TEXT_STREAM_PATTERNS:
            if pat not in suffixes:
                suffixes.append(pat)

    matched: list[str] = []
    for name, mod in transformer.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if any(name.endswith(s) or name == s for s in suffixes):
            matched.append(name)

    if not matched:
        summary = inspect_linear_modules(transformer)
        raise RuntimeError(
            f"No Linear target modules matched suffixes={suffixes}. "
            f"Available patterns: {list(summary['patterns'].keys())[:20]}"
        )
    return matched


def infer_diffusers_lora_spec(lora_path: str | Path) -> dict[str, Any]:
    """Read rank and target module names directly from a diffusers safetensors LoRA checkpoint."""
    from safetensors import safe_open

    path = Path(lora_path).expanduser().resolve(strict=True)
    ranks: set[int] = set()
    targets: set[str] = set()
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        for k in keys:
            if ".lora_A." in k:
                t = f.get_tensor(k)
                ranks.add(int(t.shape[0]))
                mod = k.split(".lora_A.")[0]
                if mod.startswith("transformer."):
                    mod = mod[len("transformer.") :]
                targets.add(mod)
    if len(ranks) != 1:
        raise ValueError(f"Expected uniform LoRA rank in {path}, found {sorted(ranks)}")
    return {
        "path": str(path),
        "sha256": _file_sha256(path),
        "rank": next(iter(ranks)),
        "target_modules": sorted(targets),
        "tensor_count": len(keys),
    }


def freeze_non_lora_modules(pipe, *, enable_native_adapter: bool = False) -> dict[str, Any]:
    """Freeze Qwen base weights, VLM encoder, VAE, and disable Native Adapter."""
    if enable_native_adapter:
        raise ValueError("Stage 1 Semantic Feedback RL requires enable_native_adapter=False")
    for attr in ("text_encoder", "vae", "transformer"):
        mod = getattr(pipe, attr, None)
        if mod is not None:
            mod.eval()
            mod.requires_grad_(False)
    if hasattr(pipe.transformer, "_native_v62_execution"):
        # Ensure any attached native runtime stays disabled without mutating existing weights.
        setattr(pipe.transformer, "_semantic_rl_native_disabled", True)
    return {"text_encoder_frozen": True, "vae_frozen": True, "native_adapter_enabled": False}


def inject_lora(
    pipe,
    *,
    rank: int = 32,
    alpha: int = 32,
    dropout: float = 0.0,
    target_suffixes: list[str] | None = None,
    include_text_stream: bool = False,
    adapter_name: str = "semantic_rl",
    init_from: str | Path | None = None,
    init_sha256: str | None = None,
) -> dict[str, Any]:
    """Inject trainable PEFT LoRA into Qwen2.1 Transformer, optionally loading a SFT LoRA."""
    from peft import LoraConfig

    transformer = pipe.transformer
    _require_clean_transformer(transformer)
    freeze_non_lora_modules(pipe, enable_native_adapter=False)

    override_reason = None
    effective_rank = int(rank)
    effective_alpha = int(alpha)
    discovered_targets = discover_target_modules(
        transformer, target_suffixes, include_text_stream=include_text_stream
    )

    if init_from is not None:
        spec = infer_diffusers_lora_spec(init_from)
        if init_sha256 and spec["sha256"] != init_sha256:
            raise ValueError(f"SFT LoRA SHA mismatch: got {spec['sha256']}, expected {init_sha256}")
        if spec["rank"] != effective_rank or set(spec["target_modules"]) != set(discovered_targets):
            override_reason = (
                f"Loaded init_from LoRA spec (rank={spec['rank']}, targets={len(spec['target_modules'])}) "
                f"overrides config (rank={effective_rank}, targets={len(discovered_targets)})"
            )
            effective_rank = spec["rank"]
            effective_alpha = spec["rank"]
            discovered_targets = spec["target_modules"]

    lora_cfg = LoraConfig(
        r=effective_rank,
        lora_alpha=effective_alpha,
        lora_dropout=float(dropout),
        target_modules=discovered_targets,
        init_lora_weights=True,
    )
    transformer.add_adapter(lora_cfg, adapter_name=adapter_name)
    if hasattr(transformer, "set_adapter"):
        transformer.set_adapter(adapter_name)

    if init_from is not None:
        from safetensors.torch import load_file

        raw_state = load_file(str(Path(init_from).expanduser().resolve(strict=True)), device="cpu")
        loaded = 0
        for name, mod in transformer.named_modules():
            for part in ("A", "B"):
                col = getattr(mod, f"lora_{part}", None)
                if col and adapter_name in col:
                    key_prefixed = f"transformer.{name}.lora_{part}.weight"
                    key_plain = f"{name}.lora_{part}.weight"
                    src = raw_state.get(key_prefixed, raw_state.get(key_plain))
                    if src is None:
                        raise KeyError(f"Missing LoRA tensor in {init_from}: {key_prefixed}")
                    with torch.no_grad():
                        col[adapter_name].weight.copy_(src.to(dtype=col[adapter_name].weight.dtype, device=col[adapter_name].weight.device))
                    loaded += 1
        if loaded == 0:
            raise RuntimeError(f"Loaded 0 LoRA tensors from {init_from}")

    active_params, frozen_params = select_trainable_and_frozen(transformer)
    lora_param_count = sum(p.numel() for p in active_params)
    return {
        "adapter_name": adapter_name,
        "rank": effective_rank,
        "alpha": effective_alpha,
        "dropout": float(dropout),
        "target_module_count": len(discovered_targets),
        "target_modules_sample": discovered_targets[:10],
        "trainable_tensors": len(active_params),
        "trainable_parameters": lora_param_count,
        "frozen_tensors": len(frozen_params),
        "init_from": None if init_from is None else str(init_from),
        "init_sha256": None if init_from is None else infer_diffusers_lora_spec(init_from)["sha256"],
        "override_reason": override_reason,
        "lora_digest": lora_parameters_digest(transformer),
    }


def select_trainable_and_frozen(transformer: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Enable requires_grad ONLY on LoRA parameters; return (active, frozen)."""
    active: list[nn.Parameter] = []
    frozen: list[nn.Parameter] = []
    for name, param in transformer.named_parameters():
        if _is_lora_parameter(name):
            param.requires_grad_(True)
            active.append(param)
        else:
            param.requires_grad_(False)
            frozen.append(param)
    if not active:
        raise RuntimeError("No LoRA parameters found on transformer")
    return active, frozen


def lora_parameters_digest(transformer: nn.Module) -> str:
    """Compute deterministic SHA256 digest of all LoRA tensors."""
    return _tensor_digest(
        (name, param) for name, param in transformer.named_parameters() if _is_lora_parameter(name)
    )


def load_lora_weights(
    transformer: nn.Module, path: str | Path, *, sha256: str, adapter_name: str = "semantic_rl",
) -> dict[str, Any]:
    """Swap the tensors of one PEFT adapter in place after file and tensor digests match."""
    from safetensors.torch import load as load_safetensors

    from .checkpoint import LORA_FILENAME, _check_tensors, _lora_inventory

    location = Path(path).resolve(strict=True)
    if location.is_dir():
        location = location / LORA_FILENAME
    if _file_sha256(location) != sha256:
        raise ValueError(f"LoRA SHA256 differs: {location}")
    exported = load_safetensors(location.read_bytes())
    live, wires = _lora_inventory(transformer, adapter_name)
    _check_tensors(exported, {wires[name]: parameter for name, parameter in live.items()}, kind="LoRA")
    digest = _tensor_digest(zip(live, (exported[wires[name]] for name in live), strict=True))
    with torch.no_grad():
        for name, parameter in live.items():
            parameter.copy_(exported[wires[name]])
    if lora_parameters_digest(transformer) != digest:
        raise RuntimeError("In-place LoRA load failed its parameter digest check")
    return {"path": str(location), "sha256": sha256, "lora_digest": digest, "tensor_count": len(live)}


def verify_freeze_integrity(transformer: nn.Module, *, expected_lora_count: int | None = None) -> dict[str, Any]:
    """Assert only LoRA parameters are trainable and return a report."""
    report = _freeze_report(transformer)
    non_lora_trainable = [n for n in report["trainable_parameter_names"] if not _is_lora_parameter(n)]
    if non_lora_trainable:
        raise RuntimeError(f"Non-LoRA parameters became trainable: {non_lora_trainable[:5]}")
    if expected_lora_count is not None and len(report["trainable_parameter_names"]) != expected_lora_count:
        raise RuntimeError("Trainable LoRA tensor count changed unexpectedly")
    return report


def save_lora_safetensors(
    transformer: nn.Module,
    out_dir: str | Path,
    *,
    adapter_name: str = "semantic_rl",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save diffusers-compatible pytorch_lora_weights.safetensors + .commit.json."""
    from safetensors.torch import save_file

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    weights_path = out_path / "pytorch_lora_weights.safetensors"
    state: dict[str, torch.Tensor] = {}
    for name, mod in transformer.named_modules():
        for part in ("A", "B"):
            col = getattr(mod, f"lora_{part}", None)
            if col and adapter_name in col:
                state[f"transformer.{name}.lora_{part}.weight"] = col[adapter_name].weight.detach().cpu().contiguous()
    if not state:
        raise RuntimeError(f"No LoRA tensors found for adapter={adapter_name}")
    save_file(state, str(weights_path))
    sha = _file_sha256(weights_path)
    commit = {
        "schema_version": 1,
        "adapter_name": adapter_name,
        "weights_file": str(weights_path),
        "weights_sha256": sha,
        "lora_digest": _tensor_digest(state.items()),
        "tensor_count": len(state),
        "metadata": metadata or {},
    }
    commit_path = out_path / "lora.commit.json"
    commit_path.write_text(json.dumps(commit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return commit
