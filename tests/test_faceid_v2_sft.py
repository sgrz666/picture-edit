"""Offline tests for the single-person V2 SFT experiment, no checkpoints required."""

import importlib
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn
import torch.nn.functional as F


@pytest.fixture(scope="module")
def exp():
    import sys

    root = Path(__file__).resolve().parents[1]
    path = root / "experiments/单人面部身份V2静态注入微调-20261219/scripts"
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(path))
        names = ("engine", "train", "assets", "gate", "evaluate", "pose")
        original = {k: sys.modules.get(k) for k in names}
        for k in names:
            sys.modules.pop(k, None)
        try:
            yield SimpleNamespace(**{n: importlib.import_module(n) for n in names})
        finally:
            for k, v in original.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
            torch.set_num_threads(previous)


def test_w600k_misses_and_note_average(exp):
    score = exp.evaluate.balanced(
        [dict(note="x", w600k=None), dict(note="x", w600k=0.8), dict(note="y", w600k=0.6)]
    )
    assert score == pytest.approx((0.45 + 0.8) / 2)
    right = dict(box=[30, 30, 60, 60], score=0.9)
    wrong = dict(box=[5, 5, 20, 20], score=0.99)
    assert exp.evaluate.select([wrong, right], [29, 29, 61, 61]) == right
    assert exp.evaluate.select([wrong], [29, 29, 61, 61]) is None


def test_source_loss_through_tiny_qwen(exp, tmp_path):
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21Transformer2DModel
    from src.pose_control.faceid_v2.adapter import Config
    from src.data.canvas_contract import CanvasSpec

    torch.manual_seed(13)
    e = exp.engine.Engine.__new__(exp.engine.Engine)
    e.device = "cpu"
    e.adapter = exp.engine.StaticFaceID(
        Config(layers=(0, 1), width=64, tokens=4, base=32, rank=8, gains=(1.0, 1.0))
    )
    e.model = (
        QwenImage21Transformer2DModel(
            num_layers=3,
            attention_head_dim=16,
            num_attention_heads=2,
            context_in_dim=32,
            axes_dims_rope=(2, 6, 8),
        )
        .eval()
        .requires_grad_(False)
    )

    class VAE(nn.Module):
        dtype = torch.float32
        config = SimpleNamespace(latents_mean=[0.0] * 64, latents_std=[1.0] * 64)

        def decode(self, x, return_dict):
            return (F.interpolate(x[:, :3, 0], scale_factor=16, mode="bilinear").tanh().unsqueeze(2),)

    e.vae = VAE()
    e.pipe = SimpleNamespace(
        vae=e.vae,
        vae_scale_factor=16,
        _unpack_latents=lambda tokens, h, w, scale: tokens.transpose(1, 2).reshape(
            1, 64, 1, h // scale, w // scale
        ),
    )
    e.arc = (
        nn.Sequential(nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(48, 16)).eval().requires_grad_(False)
    )
    e.source_cache = {}
    e.install()
    src = tmp_path / "source.png"
    Image.fromarray(np.random.default_rng(1).integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(src)
    ref = dict(path=str(src), sha256=exp.assets.digest(src))
    e.frames = {
        k: dict(
            rgb_sha256=ref["sha256"],
            valid=True,
            original_hw=[64, 64],
            landmarks5=[[18, 21], [43, 22], [31, 30], [25, 43], [39, 42]],
        )
        for k in ["source", "target"]
    }
    pair = dict(
        qwen_condition_profile="single_2ref",
        reference_roles=("source", "target_pose"),
        reference_latents=torch.randn(1, 8, 64),
        reference_token_hws=[(2, 2), (2, 2)],
        source_token_hw=(2, 2),
        target_token_hw=(4, 4),
        target_latent=torch.randn(1, 16, 64) * 0.1,
        prompt_embeds=torch.randn(1, 5, 32),
        prompt_mask=torch.ones(1, 5, dtype=torch.bool),
        img_mask=torch.tensor([[False, True, False, True, False] + [True] * 4]),
    )
    pair["source_latent"] = pair["reference_latents"][:, :4]
    can = CanvasSpec(original_hw=(64, 64), resized_hw=(64, 64), canvas_hw=(64, 64), offset_xy=(0, 0))
    data = dict(
        pair=pair,
        identity=torch.randn(1, 512),
        local=torch.randn(1, 49, 512),
        roi=torch.ones(1, 16),
        hw=(4, 4),
        loss_roi=torch.ones(1, 16),
        cov=torch.ones(1, 16),
        can=can,
        key="s",
        v=dict(source_rgb=ref, target_rgb=dict(ref, path="target.png")),
    )
    noise = torch.randn_like(pair["target_latent"])
    first = exp.gate.id_grad(e, data, noise)
    assert first["norms"]["output"] > 0 and first["norms"]["fusion"] == 0
    opt = torch.optim.AdamW(e.adapter.parameters(), lr=0.0001)
    opt.step()
    second = exp.gate.id_grad(e, data, noise)
    assert all(0 < n < math.inf for n in second["norms"].values())
    for step in [500, 501]:
        record = exp.train.train_step(e, opt, iter([data] * 4), step)
        assert record["grad_norm"] > 0
        assert sum("id" in m for m in record["micro"]) == int(step == 501)
    sig = dict(init="local")
    exp.train.checkpoint(tmp_path, e, opt, 501, sig)
    assert exp.train.restore(tmp_path / "update_00501.commit.json", e, sig, opt) == 501
    with pytest.raises(ValueError):
        exp.train.restore(tmp_path / "update_00501.commit.json", e, dict(init="wrong"), opt)
    assert not any(p.grad is not None for p in e.model.parameters())
