"""Immutable, committed LoRA checkpoints with exact AdamW, RNG and reference resume."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch
from safetensors.torch import load as load_safetensors, save_file as save_safetensors

from src.pose_control.qwen21_full.frozen_bfs_lora import _file_sha256, _is_lora_parameter, _tensor_digest
from src.pose_control.qwen21_full.native_v5.training.io import sync_directory, write_json
from src.pose_control.qwen21_full.native_v62.training.checkpointing import capture_rng, restore_rng

from .config import SemanticRLConfig, assert_no_secrets, sha256_bytes, sha256_json
from .lora import verify_freeze_integrity


SCHEMA = "semantic_rl_checkpoint_v1"
COMMIT_FILENAME = ".commit.json"
LORA_FILENAME = "pytorch_lora_weights.safetensors"
TRAINING_FILENAME = "training.pt"


def _is_sha256(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _verify_base(cfg: SemanticRLConfig, expected: str) -> None:
    if not _is_sha256(expected) or expected != cfg.base_manifest_sha256:
        raise ValueError("Checkpoint base SHA256 differs from the configured base manifest")


def _initialization(cfg: SemanticRLConfig) -> dict:
    if cfg.lora.init_from and not _is_sha256(cfg.lora.init_sha256):
        raise ValueError("Checkpoint SFT initialization requires a pinned LoRA SHA256")
    return {
        "kind": "sft_lora" if cfg.lora.init_from else "seeded_lora",
        "path": cfg.lora.init_from, "sha256": cfg.lora.init_sha256,
        "seed": cfg.seed, "adapter_name": cfg.lora.adapter_name,
    }


def _lora_inventory(transformer, adapter_name: str) -> tuple[dict, dict]:
    verify_freeze_integrity(transformer)
    live, export_keys = {}, {}
    for name, parameter in transformer.named_parameters():
        if not _is_lora_parameter(name):
            continue
        parts = name.rsplit(".", 3)
        if (len(parts) != 4 or parts[1] not in ("lora_A", "lora_B")
                or parts[2:] != [adapter_name, "weight"]):
            raise ValueError(f"Checkpoint expects one matching PEFT LoRA adapter; unexpected parameter {name}")
        module, part, _, _ = parts
        live[name] = parameter
        export_keys[name] = f"transformer.{module}.{part}.weight"
    if not live:
        raise ValueError("Checkpoint requires instantiated LoRA parameters")
    return live, export_keys


def _check_tensors(saved, expected: dict, *, kind: str) -> None:
    if not isinstance(saved, dict) or saved.keys() != expected.keys():
        raise ValueError(f"Checkpoint {kind} tensor names differ")
    for name, tensor in saved.items():
        parameter = expected[name]
        if not isinstance(tensor, torch.Tensor) or tensor.shape != parameter.shape:
            raise ValueError(f"Checkpoint {kind} tensor shape differs for {name}")
        if tensor.dtype != parameter.dtype or tensor.layout != parameter.layout or tensor.device.type == "meta":
            raise ValueError(f"Checkpoint {kind} tensor dtype or layout differs for {name}")


def _reference_inventory(reference, live: dict) -> dict | None:
    if reference is None:
        return None
    parameters, weights = reference.parameters, reference.weights
    if not parameters or len(parameters) != len(weights) or tuple(w._version for w in weights) != reference.versions:
        raise ValueError("Frozen reference state is invalid or was modified")
    names = {id(parameter): name for name, parameter in live.items()}
    bound = {}
    for parameter, weight in zip(parameters, weights, strict=True):
        name = names.get(id(parameter))
        if name is None or name in bound:
            raise ValueError("Frozen reference parameters must identify distinct live LoRA tensors")
        bound[name] = weight
    _check_tensors(bound, {name: live[name] for name in bound}, kind="reference")
    return bound


def _optimizer_groups(optimizer, live: dict, *, kind="AdamW") -> list[list[str]]:
    if not ((kind == "AdamW" and isinstance(optimizer, torch.optim.AdamW))
            or (kind == "Adam" and type(optimizer) is torch.optim.Adam)):
        raise ValueError("Checkpoint optimizer must match " + kind)
    names = {id(parameter): name for name, parameter in live.items()}
    groups, seen = [], set()
    for group in optimizer.param_groups:
        group_names = []
        for parameter in group["params"]:
            name = names.get(id(parameter))
            if name is None or name in seen or not parameter.requires_grad:
                raise ValueError("Optimizer groups must contain distinct trainable LoRA parameters")
            seen.add(name)
            group_names.append(name)
        groups.append(group_names)
    if not seen:
        raise ValueError("Optimizer groups contain no LoRA parameters")
    return groups


def _verify_optimizer_state(saved: dict, groups: list[list[str]], live: dict) -> None:
    if not isinstance(saved, dict) or set(saved) != {"state", "param_groups"}:
        raise ValueError("Invalid AdamW checkpoint state")
    if not isinstance(groups, list) or len(saved["param_groups"]) != len(groups):
        raise ValueError("AdamW checkpoint group count differs")
    slot_names, amsgrad = {}, {}
    used_names = set()
    for group, names in zip(saved["param_groups"], groups, strict=True):
        if len(group["params"]) != len(names):
            raise ValueError("AdamW checkpoint parameter count differs")
        for slot, name in zip(group["params"], names, strict=True):
            if type(slot) is not int or slot in slot_names or name not in live or name in used_names:
                raise ValueError("AdamW checkpoint parameter identity differs")
            slot_names[slot] = name
            used_names.add(name)
            amsgrad[slot] = group["amsgrad"]
    if not used_names or not isinstance(saved["state"], dict) or not saved["state"].keys() <= slot_names.keys():
        raise ValueError("AdamW checkpoint specifies unknown parameter slots")
    for slot, state in saved["state"].items():
        if not state:
            continue
        names = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq") if amsgrad[slot] else ("exp_avg", "exp_avg_sq")
        if state.keys() != {*names, "step"}:
            raise ValueError("AdamW checkpoint moments differ")
        parameter = live[slot_names[slot]]
        _check_tensors({name: state[name] for name in names}, dict.fromkeys(names, parameter), kind="AdamW")
        step = state["step"]
        if not isinstance(step, torch.Tensor) or step.ndim != 0 or not step.is_floating_point():
            raise ValueError("AdamW checkpoint step must be a floating-point scalar tensor")
        if not math.isfinite(step.item()) or step.item() < 0:
            raise ValueError("AdamW checkpoint step must be finite and nonnegative")


def _capture_rng() -> dict:
    if torch.cuda.is_available() and not torch.cuda.is_initialized():
        torch.cuda.init()
    return capture_rng()


def _verify_rng(rng: dict, *, resume: bool) -> None:
    try:
        random.Random().setstate(rng["python"])
        numpy = rng["numpy"]
        np.random.RandomState(0).set_state((
            numpy["algorithm"], numpy["keys"].numpy().astype(np.uint32), numpy["position"],
            numpy["has_gauss"], numpy["cached_gaussian"],
        ))
        torch.Generator(device="cpu").set_state(rng["torch"])
        cuda = rng["cuda"]
        if not isinstance(cuda, list) or any(t.dtype != torch.uint8 or t.ndim != 1 for t in cuda):
            raise ValueError("invalid CUDA stream state")
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        raise ValueError("Invalid checkpoint RNG state") from exc
    if resume:
        if len(cuda) != torch.cuda.device_count():
            raise ValueError("Checkpoint CUDA RNG topology differs")
        for index, state in enumerate(cuda):
            torch.Generator(device=f"cuda:{index}").set_state(state)


def save_checkpoint(directory: Path, transformer, optimizer, *, cfg: SemanticRLConfig, step: int,
                    base_sha256: str, policy_version: str, reference=None, extra: dict | None = None,
                    policy_state=None) -> dict:
    """Commit a new directory at a completed optimizer-update boundary."""
    _verify_base(cfg, base_sha256)
    if type(step) is not int or step < 0:
        raise ValueError("Checkpoint step must be a nonnegative integer")
    if not isinstance(policy_version, str) or not policy_version.strip():
        raise ValueError("Checkpoint requires a policy version")
    if extra is not None and not isinstance(extra, dict):
        raise ValueError("Checkpoint extra metadata must be a dict")
    extra = json.loads(json.dumps(extra or {}, allow_nan=False))
    metadata = {
        "schema": SCHEMA, "step": step, "base_manifest_sha256": base_sha256,
        "run_signature": cfg.signature(), "policy_version": policy_version,
        "initialization": _initialization(cfg), "parent": extra.get("parent"), "extra": extra,
    }
    assert_no_secrets(metadata, context="semantic RL checkpoint")
    live, export_keys = _lora_inventory(transformer, cfg.lora.adapter_name)
    ref = _reference_inventory(reference, live)
    # Preserve historical AdamW markers verbatim. Only signed EditNFT uses Adam.
    kind = "AdamW"
    if type(optimizer) is torch.optim.Adam and _is_sha256(extra.get("edit_nft_signature")):
        kind = metadata["optimizer_kind"] = "Adam"
    groups = _optimizer_groups(optimizer, live, kind=kind)
    optimizer_state = optimizer.state_dict()
    _verify_optimizer_state(optimizer_state, groups, live)

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    lora = {name: parameter.detach().to(device="cpu", copy=True).contiguous() for name, parameter in live.items()}
    ref = {name: weight.detach().to(device="cpu", copy=True).contiguous() for name, weight in ref.items()} if ref else None
    rng = _capture_rng()
    metadata.update(lora_digest=_tensor_digest(lora.items()), optimizer_groups=groups,
                    reference_digest=_tensor_digest(ref.items()) if ref is not None else None)
    export_path = directory / LORA_FILENAME
    save_safetensors({export_keys[name]: weight for name, weight in lora.items()}, str(export_path))
    with export_path.open("r+b") as stream:
        os.fsync(stream.fileno())
    training_path = directory / TRAINING_FILENAME
    payload = {"metadata": metadata, "optimizer": optimizer_state, "rng": rng, "reference": ref}
    if policy_state is not None:
        if policy_state.reference is not reference or policy_state.updates != step:
            raise ValueError("Policy snapshot and update counter differ")
        ps_names = [
            next(name for name, param in live.items() if param is target)
            for target in policy_state.parameters
        ]
        ps_dict = policy_state.state_dict()
        ps_dict["names"] = ps_names
        payload["policy_state"] = ps_dict
    with training_path.open("xb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    sync_directory(directory)
    record = {**metadata, "files": {path.name: _file_sha256(path) for path in (export_path, training_path)}}
    record["commit_sha256"] = sha256_json(record)
    write_json(directory / COMMIT_FILENAME, record)
    sync_directory(directory.parent)
    return record


def _read_commit(directory: Path, cfg: SemanticRLConfig, base_sha256: str) -> tuple[dict, dict]:
    try:
        record = json.loads((directory / COMMIT_FILENAME).read_bytes())
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("Checkpoint requires a completed .commit.json record") from exc
    if not isinstance(record, dict) or record.get("schema") != SCHEMA:
        raise ValueError("Checkpoint commit schema differs")
    if record.get("commit_sha256") != sha256_json({k: v for k, v in record.items() if k != "commit_sha256"}):
        raise ValueError("Checkpoint commit SHA256 differs")
    if record.get("base_manifest_sha256") != base_sha256:
        raise ValueError("Checkpoint base SHA256 differs")
    if record.get("run_signature") != cfg.signature() or record.get("initialization") != _initialization(cfg):
        raise ValueError("Checkpoint run signature or initialization differs")
    files = record.get("files")
    if (not isinstance(files, dict) or files.keys() != {LORA_FILENAME, TRAINING_FILENAME}
            or not all(_is_sha256(digest) for digest in files.values())):
        raise ValueError("Checkpoint commit file SHA256 inventory differs")
    metadata = {key: value for key, value in record.items() if key not in ("files", "commit_sha256")}
    return record, metadata


def _read_payloads(directory: Path, files: dict) -> tuple[dict, dict]:
    try:
        lora_bytes = (directory / LORA_FILENAME).read_bytes()
        if sha256_bytes(lora_bytes) != files[LORA_FILENAME]:
            raise ValueError(f"Checkpoint {LORA_FILENAME} SHA256 differs")
        with (directory / TRAINING_FILENAME).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != files[TRAINING_FILENAME]:
                raise ValueError(f"Checkpoint {TRAINING_FILENAME} SHA256 differs")
            stream.seek(0)
            training = torch.load(stream, map_location="cpu", weights_only=True)
    except OSError as exc:
        raise ValueError("Checkpoint payload files are missing or unreadable") from exc
    return load_safetensors(lora_bytes), training


def load_checkpoint(directory: Path, transformer, optimizer, *, cfg: SemanticRLConfig, base_sha256: str,
                    reference=None, policy_state=None) -> dict:
    """Verify and restore LoRA. Pass AdamW to also restore training state and global RNG."""
    _verify_base(cfg, base_sha256)
    directory = Path(directory)
    record, metadata = _read_commit(directory, cfg, base_sha256)
    live, export_keys = _lora_inventory(transformer, cfg.lora.adapter_name)
    live_reference = _reference_inventory(reference, live)
    exported, training = _read_payloads(directory, record["files"])
    if training.get("metadata") != metadata:
        raise ValueError("Checkpoint training identity differs from its commit")
    _check_tensors(exported, {export_keys[name]: value for name, value in live.items()}, kind="LoRA")
    lora = {name: exported[key] for name, key in export_keys.items()}
    if _tensor_digest(lora.items()) != record["lora_digest"]:
        raise ValueError("Checkpoint LoRA digest differs")

    saved_reference = training["reference"]
    if saved_reference is not None:
        if not isinstance(saved_reference, dict) or not saved_reference or not saved_reference.keys() <= live.keys():
            raise ValueError("Checkpoint reference tensor names differ")
        _check_tensors(saved_reference, {name: live[name] for name in saved_reference}, kind="reference")
    ref_digest = _tensor_digest(saved_reference.items()) if saved_reference is not None else None
    if ref_digest != record["reference_digest"]:
        raise ValueError("Checkpoint frozen reference digest differs")
    if live_reference is not None:
        _check_tensors(saved_reference, live_reference, kind="reference")
    elif optimizer is not None and saved_reference is not None:
        raise ValueError("Training resume requires the checkpoint's frozen reference object")

    groups = record["optimizer_groups"]
    _verify_optimizer_state(training["optimizer"], groups, live)
    if optimizer is not None and _optimizer_groups(optimizer, live, kind=record.get("optimizer_kind", "AdamW")) != groups:
        raise ValueError("Optimizer parameter groups or order differ from the checkpoint")
    _verify_rng(training["rng"], resume=optimizer is not None)

    if policy_state is not None:
        state = training.get("policy_state")
        if (not state or state.get("updates") != record["step"] or policy_state.reference is not reference
                or optimizer is None):
            raise ValueError("Missing or incompatible Old policy snapshot")
        expected_names = [
            next(name for name, param in live.items() if param is target)
            for target in policy_state.parameters
        ]
        saved_names = state.get("names")
        if saved_names is not None and list(saved_names) != expected_names:
            raise ValueError("Checkpoint Old policy parameter names or order differ")
        policy_state.load_state_dict(state)
    elif optimizer is not None and "policy_state" in training:
        raise ValueError("A face-hand resume requires Old policy restoration")
    if optimizer is not None:
        optimizer.load_state_dict(training["optimizer"])
    with torch.no_grad():
        for name, parameter in live.items():
            parameter.copy_(lora[name])
        if live_reference is not None:
            for name, weight in live_reference.items():
                weight.copy_(saved_reference[name])
            reference.versions = tuple(weight._version for weight in reference.weights)
    if optimizer is not None:
        restore_rng(training["rng"])
    return record
