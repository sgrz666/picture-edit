"""Token layout, config security, and LoRA freeze unit tests."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pose_control.qwen21_semantic_rl.config import assert_no_secrets, load_config
from src.pose_control.qwen21_semantic_rl.lora import (
    discover_target_modules,
    lora_parameters_digest,
    select_trainable_and_frozen,
    verify_freeze_integrity,
)


def _pack_latents_mirror(latents: torch.Tensor, batch_size: int, channels: int, height: int, width: int) -> torch.Tensor:
    return latents.view(batch_size, channels, height * width).transpose(1, 2)


def test_pack_latents_row_major_layout():
    th, tw, c = 6, 8, 64
    latent = torch.zeros((1, 1, c, th, tw), dtype=torch.float32)
    for row in range(th):
        for col in range(tw):
            latent[0, 0, 0, row, col] = float(row * tw + col)
    packed = _pack_latents_mirror(latent, 1, c, th, tw)
    assert packed.shape == (1, th * tw, c)
    for row in range(th):
        for col in range(tw):
            idx = row * tw + col
            assert packed[0, idx, 0].item() == float(idx)


@pytest.mark.skipif(os.environ.get("SEMANTIC_RL_TEST_DEVICE") != "cuda", reason="Requires CUDA + QwenImage21Pipeline")
def test_real_diffusers_pack_latents_row_major():
    from diffusers import QwenImage21Pipeline

    th, tw, c = 32, 32, 64
    latent = torch.zeros((1, 1, c, th, tw), dtype=torch.float32)
    for row in range(th):
        for col in range(tw):
            latent[0, 0, 0, row, col] = float(row * tw + col)
    packed = QwenImage21Pipeline._pack_latents(latent, 1, c, th, tw)
    assert packed.shape == (1, th * tw, c)
    expected = torch.arange(th * tw, dtype=torch.float32)
    assert torch.equal(packed[0, :, 0], expected)


def test_config_rejects_secrets():
    cfg = load_config(ROOT / "configs" / "semantic_feedback_rl.yaml")
    assert cfg.train_lora is True
    assert cfg.enable_native_adapter is False
    assert cfg.lora.rank == 32
    assert cfg.lora.alpha == 32
    assert cfg.rl.group_size == 8
    with pytest.raises(ValueError):
        assert_no_secrets({"api_key": "sk-deadbeef1234"}, context="unit_test")


def test_saved_json_config_preserves_signature(tmp_path):
    import json

    cfg = load_config(ROOT / "configs" / "semantic_feedback_rl.yaml")
    file = tmp_path / "config.json"
    file.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    loaded = load_config(file)
    assert loaded.rl.lr == cfg.rl.lr
    assert loaded.signature() == cfg.signature()


def test_discover_target_modules_and_freeze():
    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = nn.Module()
            self.attn.to_q = nn.Linear(8, 8)
            self.attn.to_k = nn.Linear(8, 8)
            self.attn.to_v = nn.Linear(8, 8)
            self.attn.to_out = nn.ModuleList([nn.Linear(8, 8)])
            self.attn.add_q_proj = nn.Linear(8, 8)
            self.img_mlp = nn.Module()
            self.img_mlp.proj = nn.Linear(8, 16)
            self.img_mlp.gate_layer = nn.Linear(8, 16)
            self.img_mlp.out = nn.Linear(16, 8)
            self.txt_mlp = nn.Module()
            self.txt_mlp.proj = nn.Linear(8, 16)

    class _DummyTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer_blocks = nn.ModuleList([_Block()])
            # Fake lora attributes for freeze test
            self.transformer_blocks[0].attn.to_q.lora_A = nn.ParameterDict({"default": nn.Linear(8, 2, bias=False)})
            self.transformer_blocks[0].attn.to_q.lora_B = nn.ParameterDict({"default": nn.Linear(2, 8, bias=False)})

    m = _DummyTransformer()
    targets = discover_target_modules(m, include_text_stream=False)
    assert len(targets) == 7
    assert all("add_q_proj" not in t and "txt_mlp" not in t for t in targets)

    targets_txt = discover_target_modules(m, include_text_stream=True)
    assert any("add_q_proj" in t for t in targets_txt)
    assert any("txt_mlp.proj" in t for t in targets_txt)

    active, frozen = select_trainable_and_frozen(m)
    assert len(active) == 2
    assert len(frozen) > 0
    rep = verify_freeze_integrity(m, expected_lora_count=2)
    assert not rep["all_parameters_frozen"]
    dig = lora_parameters_digest(m)
    assert len(dig) == 64
