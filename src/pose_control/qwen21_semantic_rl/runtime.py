"""Load the isolated vanilla Qwen runtime with a reproducible LoRA initializer."""
from __future__ import annotations

from functools import lru_cache
import hashlib
from pathlib import Path

import torch

from .config import SemanticRLConfig, sha256_bytes, sha256_json
from .lora import freeze_non_lora_modules, inject_lora


def _file_version(path: Path) -> tuple[int, int, int, int, int]:
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@lru_cache(maxsize=128)
def _file_digest(path: Path, version: tuple[int, int, int, int, int]) -> str:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if _file_version(path) != version:
        raise RuntimeError(f"Model file changed during SHA256 verification: {path.name}")
    return digest


def verify_base_manifest(model_path: Path, sha_file: Path, expected_manifest_sha: str) -> dict:
    """Verify the pinned manifest and each declared file before loading the base."""
    if not sha_file.is_file():
        return {"verified": False, "reason": "base_manifest_missing"}
    data = sha_file.read_bytes()
    manifest_sha = sha256_bytes(data)
    if manifest_sha != expected_manifest_sha:
        return {"verified": False, "manifest_sha256": manifest_sha, "reason": "base_manifest_sha_mismatch"}
    expected: dict[Path, str] = {}
    for line in data.decode("utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            return {"verified": False, "manifest_sha256": manifest_sha, "reason": "invalid_base_manifest_entry"}
        digest, filename = parts[0], parts[1].lstrip("*")
        relative = Path(filename)
        if (len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
                or not relative.parts or relative.anchor or ".." in relative.parts
                or "\\" in filename or relative in expected):
            return {"verified": False, "manifest_sha256": manifest_sha, "reason": "invalid_base_manifest_entry"}
        expected[relative] = digest
    missing, mismatches = [], []
    checked = 0
    for relative, digest in expected.items():
        path = model_path / relative
        if not path.is_file():
            missing.append(relative.as_posix())
            continue
        if _file_digest(path.resolve(strict=True), _file_version(path)) != digest:
            mismatches.append(relative.as_posix())
        checked += 1
    return {
        "verified": checked > 0 and not missing and not mismatches,
        "files_expected": len(expected), "files_checked": checked,
        "missing": missing[:5], "mismatches": mismatches[:5], "manifest_sha256": manifest_sha,
    }


def load_pipeline(cfg: SemanticRLConfig, device: str, *, train_lora: bool | None = None):
    from diffusers import QwenImage21Pipeline

    if cfg.enable_native_adapter:
        raise ValueError("Semantic RL training currently requires a vanilla Qwen-Image-2.1 Transformer")
    if not Path(cfg.model_path).is_dir():
        raise FileNotFoundError(f"Qwen base directory missing: {cfg.model_path}")
    verified = verify_base_manifest(Path(cfg.model_path), Path(cfg.base_sha256_file), cfg.base_manifest_sha256)
    if not verified["verified"]:
        raise ValueError(f"Qwen base verification failed: {verified}")
    base_sha = verified["manifest_sha256"]
    dtype = torch.bfloat16 if cfg.rl.precision == "bf16" else torch.float32
    pipe = QwenImage21Pipeline.from_pretrained(cfg.model_path, torch_dtype=dtype, local_files_only=True)
    report = None
    if cfg.train_lora if train_lora is None else train_lora:
        if cfg.lora.init_from and not cfg.lora.init_sha256:
            raise ValueError("Pin init_sha256 along with init_from when loading an SFT LoRA")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(cfg.seed)
            report = inject_lora(
                pipe, rank=cfg.lora.rank, alpha=cfg.lora.alpha, dropout=cfg.lora.dropout,
                target_suffixes=cfg.lora.target_modules, include_text_stream=cfg.lora.include_text_stream,
                adapter_name=cfg.lora.adapter_name, init_from=cfg.lora.init_from, init_sha256=cfg.lora.init_sha256,
            )
    else:
        freeze_non_lora_modules(pipe)
    pipe.to(device)
    pipe.transformer.eval()
    policy = sha256_json({"base_manifest_sha256": base_sha, "dtype": str(dtype), "lora": report})
    return pipe, base_sha, policy, report
