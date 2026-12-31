"""Probe FSDP2 local gather input construction without starting a collective (torch 2.8)."""

import json
import torch
import torch.distributed as dist
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.device_mesh import init_device_mesh
from torch.testing._internal.distributed.fake_pg import FakeStore
from torchao.quantization import quantize_
from torchao.prototype.quantized_training.int8 import (
    Int8WeightOnlyQuantizedTrainingConfig,
)


def check_partial(mesh, world):
    """Keep *frozen* ragged INT8 weights replicated, never exclude LoRA."""
    from torch.distributed.tensor import DTensor

    block = torch.nn.ModuleDict(
        {
            str(r): torch.nn.Linear(32, r, bias=False, dtype=torch.bfloat16)
            for r in [256, 4096, 6656, 19968]
        }
    )
    quantize_(block, Int8WeightOnlyQuantizedTrainingConfig())
    block.requires_grad_(False)
    replicated = {p for p in block.parameters() if p.shape[0] % world}
    # A trainable rank-8 matrix must remain under FSDP management.
    block["adapter"] = torch.nn.Linear(32, 8, bias=False, dtype=torch.bfloat16)
    fully_shard(list(block.values()), mesh=mesh, ignored_params=replicated)
    for param in block["19968"]._get_fsdp_state()._fsdp_param_group.fsdp_params:
        param.init_dtype_attrs(MixedPrecisionPolicy())
        _ = param.all_gather_inputs
    if not isinstance(block["adapter"].weight, DTensor):
        raise AssertionError("adapter was incorrectly excluded from FSDP")
    return {
        name: "shard" if isinstance(layer.weight, DTensor) else "replicate"
        for name, layer in block.items()
    }


def probe(world):
    dist.init_process_group("fake", store=FakeStore(), rank=world - 1, world_size=world)
    try:
        mesh = init_device_mesh("cpu", (world,))
        result = {}
        for rows in [256, 4096, 6656, 19968]:
            mod = torch.nn.Linear(32, rows, bias=False, dtype=torch.bfloat16)
            quantize_(mod, Int8WeightOnlyQuantizedTrainingConfig())
            mod.requires_grad_(False)
            try:
                fully_shard(mod, mesh=mesh)
                param = mod._get_fsdp_state()._fsdp_param_group.fsdp_params[0]
                param.init_dtype_attrs(MixedPrecisionPolicy())
                local = param.all_gather_inputs
                result[rows] = [list(t.shape) for t in local]
            except (AssertionError, RuntimeError, NotImplementedError) as e:
                result[rows] = f"{type(e).__name__}: {e}"
        result["selective"] = check_partial(mesh, world)
        return result
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    print(json.dumps({n: probe(n) for n in [2, 3]}, indent=2))
