"""Checkpoint loading, SFT lineage verification, and V9.1/V9.1.1 RL resume helpers."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any

import torch

from ....native_faceid.contracts import FACEID_SCHEMA, FACEID_SCHEMA_V1
from ...native_v62.training.checkpointing import load_committed
from ...native_v62.training.io import file_sha, verify
from ..contracts import ARCHITECTURE as V91_ARCH


def git_commit_hash(repo_root: Path | None = None) -> str | None:
    root = repo_root or Path(__file__).resolve().parents[5]
    try:
        out = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except Exception:
        return None


def load_v91_sft_checkpoint(
    reference: dict[str, Any],
    *,
    config_schema: str,
    require_sft_trained: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Strictly load a V9.1 or V9.1.1 checkpoint with SHA256 and schema verification.

    Supports both:
    - Committed training checkpoints with a matching `.commit.json` (e.g., NativeV62Trainer style)
    - Verified `native_full_v91` SFT or migration checkpoints with pinned SHA256
    """
    verified_ref = verify(reference)
    path = Path(verified_ref['path']).resolve()
    commit_path = path.with_suffix('.commit.json')

    if commit_path.is_file():
        commit = json.loads(commit_path.read_text(encoding='utf8'))
        if commit.get('checkpoint', {}).get('sha256') == verified_ref['sha256'] and commit.get('schema', '').endswith('_training_commit_v1'):
            saved, ref, _ = load_committed(verified_ref, schema=config_schema)
        else:
            saved = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
            ref = verified_ref
    else:
        saved = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        ref = verified_ref

    if saved.get('architecture') != V91_ARCH or 'native_rl_state' in saved:
        raise ValueError(f'V9.1 RL reference must be an original {V91_ARCH} checkpoint')

    runtime_cfg = saved.get('runtime_config', {})
    faceid_schema = runtime_cfg.get('faceid_schema')
    if faceid_schema not in (FACEID_SCHEMA, FACEID_SCHEMA_V1):
        raise ValueError(f'Unsupported FaceID schema in checkpoint: {faceid_schema!r}')

    meta = saved.get('metadata', {})
    state = saved.get('training_state', {})
    stage_cfg = state.get('config', {}).get('stage', {})
    completed_updates = meta.get('completed_updates') or state.get('stage_update') or 0
    is_init_only = bool(meta.get('inheritance') and not completed_updates)

    if require_sft_trained and is_init_only:
        raise ValueError(
            'Checkpoint is an untrained V9.1/V9.1.1 FaceID migration initialization '
            '(completed_updates=0). Complete FaceID SFT first or explicitly allow init checkpoint for geometry-only/smoke.'
        )

    lineage = {
        'architecture': V91_ARCH,
        'faceid_schema': faceid_schema,
        'checkpoint_sha256': ref['sha256'],
        'stage': stage_cfg.get('stage_id') or meta.get('phase'),
        'completed_updates': int(completed_updates),
        'global_updates': state.get('global_update'),
        'parent': state.get('parent') or meta.get('parent') or meta.get('init_checkpoint'),
        'init_sha256': meta.get('init_sha256'),
        'is_faceid_sft_trained': int(completed_updates) > 0,
        'inheritance': meta.get('inheritance'),
    }
    return saved, ref, lineage
