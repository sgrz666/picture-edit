import hashlib
import json
import random

import numpy as np
import pytest
import torch

from src.pose_control.qwen21_full.native_rl.runner import FrozenReference
from src.pose_control.qwen21_semantic_rl.config import load_config, sha256_json


class _TinyPolicy(torch.nn.Module):
    def __init__(self, *, dtype=torch.float32, device="cpu"):
        super().__init__()
        self.base = torch.nn.Linear(3, 2, bias=False, dtype=dtype, device=device).requires_grad_(False)
        self.projection = torch.nn.Module()
        self.projection.lora_A = torch.nn.ModuleDict({
            "semantic_rl": torch.nn.Linear(3, 2, bias=False, dtype=dtype, device=device),
        })
        self.projection.lora_B = torch.nn.ModuleDict({
            "semantic_rl": torch.nn.Linear(2, 2, bias=False, dtype=dtype, device=device),
        })

    def forward(self, value):
        return self.base(value) + self.projection.lora_B["semantic_rl"](self.projection.lora_A["semantic_rl"](value))

    def adapter_parameters(self):
        return list(self.projection.parameters())


def _update(model, optimizer):
    value = torch.ones(4, 3, device=model.base.weight.device, dtype=model.base.weight.dtype)
    model(value).square().mean().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def _save(path, model, optimizer, cfg, **kwargs):
    from src.pose_control.qwen21_semantic_rl.checkpoint import save_checkpoint

    return save_checkpoint(path, model, optimizer, cfg=cfg, step=1, base_sha256=cfg.base_manifest_sha256,
                           policy_version="policy-one", **kwargs)


def _load(path, model, optimizer, cfg, **kwargs):
    from src.pose_control.qwen21_semantic_rl.checkpoint import load_checkpoint

    base = kwargs.pop("base_sha256", cfg.base_manifest_sha256)
    return load_checkpoint(path, model, optimizer, cfg=cfg, base_sha256=base, **kwargs)


def test_checkpoint_round_trip_optimizer_rng_and_cpu_frozen_reference(tmp_path):
    from safetensors.torch import load_file

    cfg = load_config()
    model = _TinyPolicy()
    params = model.adapter_parameters()
    reference = FrozenReference(params, storage_device="cpu")
    optimizer = torch.optim.AdamW(params, lr=0.03, amsgrad=True)
    _update(model, optimizer)
    random.seed(123)
    np.random.seed(124)
    torch.manual_seed(125)
    parent = {"sha256": "a" * 64, "step": 0}
    checkpoint = tmp_path / "step-one"
    marker = _save(checkpoint, model, optimizer, cfg, reference=reference,
                   extra={"parent": parent, "rollout_sha256": "b" * 64})
    python_draw, numpy_draw, torch_draw = random.random(), np.random.random(3), torch.rand(3)

    assert marker == json.loads((checkpoint / ".commit.json").read_bytes())
    assert marker["commit_sha256"] == sha256_json({k: v for k, v in marker.items() if k != "commit_sha256"})
    assert marker["parent"] == parent
    assert marker["run_signature"] == cfg.signature()
    assert marker["initialization"]["seed"] == cfg.seed
    assert marker["step"] == 1 and marker["policy_version"] == "policy-one"
    assert marker["reference_digest"]
    assert set(marker["files"]) == {"pytorch_lora_weights.safetensors", "training.pt"}
    export = load_file(str(checkpoint / "pytorch_lora_weights.safetensors"))
    assert set(export) == {"transformer.projection.lora_A.weight", "transformer.projection.lora_B.weight"}
    for filename, digest in marker["files"].items():
        assert hashlib.sha256((checkpoint / filename).read_bytes()).hexdigest() == digest
    torch.load(checkpoint / "training.pt", weights_only=True, map_location="cpu")

    restored = _TinyPolicy()
    fresh_base = restored.base.weight.detach().clone()
    fresh_params = restored.adapter_parameters()
    fresh_optimizer = torch.optim.AdamW(fresh_params, lr=0.5)
    fresh_reference = FrozenReference(reversed(fresh_params), storage_device="cpu")
    assert _load(checkpoint, restored, fresh_optimizer, cfg, reference=fresh_reference) == marker
    assert random.random() == python_draw
    np.testing.assert_array_equal(np.random.random(3), numpy_draw)
    torch.testing.assert_close(torch.rand(3), torch_draw, rtol=0, atol=0)
    torch.testing.assert_close(restored.base.weight, fresh_base, rtol=0, atol=0)

    for original, loaded in zip(params, fresh_params, strict=True):
        torch.testing.assert_close(original, loaded, rtol=0, atol=0)
        for key in ("step", "exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            torch.testing.assert_close(optimizer.state[original][key], fresh_optimizer.state[loaded][key], rtol=0, atol=0)
    assert fresh_optimizer.param_groups[0]["lr"] == 0.03
    with torch.no_grad(), fresh_reference.use():
        for expected, actual in zip(reference.weights, fresh_params, strict=True):
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    for original, loaded in zip(params, fresh_params, strict=True):
        torch.testing.assert_close(original, loaded, rtol=0, atol=0)


def test_eval_load_restores_adapter_without_requiring_reference_or_touching_rng(tmp_path):
    cfg = load_config()
    model = _TinyPolicy()
    params = model.adapter_parameters()
    checkpoint = tmp_path / "eval"
    _save(checkpoint, model, torch.optim.AdamW(params), cfg, reference=FrozenReference(params))
    model_out = _TinyPolicy()
    expected_rng = torch.get_rng_state().clone()
    expected_python = random.getstate()
    _load(checkpoint, model_out, None, cfg)

    torch.testing.assert_close(torch.get_rng_state(), expected_rng, rtol=0, atol=0)
    assert random.getstate() == expected_python
    for trained, loaded in zip(params, model_out.adapter_parameters(), strict=True):
        torch.testing.assert_close(trained, loaded, rtol=0, atol=0)
    with pytest.raises(ValueError, match="reference"):
        _load(checkpoint, model_out, torch.optim.AdamW(model_out.adapter_parameters()), cfg)


def test_checkpoint_protects_fresh_path_and_rejects_incomplete_or_corrupt_payload(tmp_path):
    cfg = load_config()
    model = _TinyPolicy()
    optimizer = torch.optim.AdamW(model.adapter_parameters())
    checkpoint = tmp_path / "reserved"
    checkpoint.mkdir()
    with pytest.raises(ValueError, match="commit"):
        _load(checkpoint, model, optimizer, cfg)
    with pytest.raises(FileExistsError):
        _save(checkpoint, model, optimizer, cfg)

    checkpoint = tmp_path / "valid"
    marker = _save(checkpoint, model, optimizer, cfg)
    with pytest.raises(FileExistsError):
        _save(checkpoint, model, optimizer, cfg)
    assert marker == json.loads((checkpoint / ".commit.json").read_bytes())
    out = _TinyPolicy()
    before = [p.detach().clone() for p in out.adapter_parameters()]
    with (checkpoint / "training.pt").open("ab") as stream:
        stream.write(b"unexpected bytes")
    with pytest.raises(ValueError, match="SHA256"):
        _load(checkpoint, out, None, cfg)
    for parameter, previous in zip(out.adapter_parameters(), before, strict=True):
        torch.testing.assert_close(parameter, previous, rtol=0, atol=0)


def test_checkpoint_rejects_stale_config_base_dtype_and_optimizer_order(tmp_path):
    cfg = load_config()
    model = _TinyPolicy()
    checkpoint = tmp_path / "strict"
    _save(checkpoint, model, torch.optim.AdamW(model.adapter_parameters()), cfg)
    other = _TinyPolicy()
    stale = load_config()
    stale.rl.steps += 1

    with pytest.raises(ValueError, match="signature"):
        _load(checkpoint, other, None, stale)
    with pytest.raises(ValueError, match="base"):
        _load(checkpoint, other, None, cfg, base_sha256="c" * 64)
    with pytest.raises(ValueError, match="dtype"):
        _load(checkpoint, _TinyPolicy(dtype=torch.float64), None, cfg)
    with pytest.raises(ValueError, match="Optimizer.*order"):
        _load(checkpoint, other, torch.optim.AdamW(reversed(other.adapter_parameters())), cfg)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA RNG streams require CUDA")
def test_training_resume_restores_all_cuda_rng_streams(tmp_path):
    cfg = load_config()
    model = _TinyPolicy(device="cuda:0")
    optimizer = torch.optim.AdamW(model.adapter_parameters())
    torch.cuda.manual_seed_all(43)
    checkpoint = tmp_path / "cuda"
    _save(checkpoint, model, optimizer, cfg)
    expected = [torch.rand(3, device=f"cuda:{index}") for index in range(torch.cuda.device_count())]

    _load(checkpoint, model, optimizer, cfg)

    for index, values in enumerate(expected):
        torch.testing.assert_close(torch.rand(3, device=f"cuda:{index}"), values, rtol=0, atol=0)
