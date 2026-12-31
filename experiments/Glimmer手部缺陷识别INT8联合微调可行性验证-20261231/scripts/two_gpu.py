"""Two-GPU FSDP2 + DCP check. Deliberately restricted to the synthetic fixture."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_state_dict,
    set_state_dict,
)
from torch.distributed.fsdp import fully_shard

from smoke import (
    FAMILIES,
    FIXTURE_SHA,
    batch,
    family,
    load_base,
    load_lora,
    optimizer,
    require,
)

OPTIONS = StateDictOptions(ignore_frozen_params=True, strict=False)


def build(folder):
    torch.manual_seed(37)
    model, _ = load_lora(*load_base(folder, "ao"), "ao")
    base = model.get_base_model().model
    for block in [*base.vision_tower.layers, *base.language_model.layers]:
        fully_shard(block)
    fully_shard(model)
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    require(len(params) == 62, "wrong number of trainable tensors")
    return model, params, optimizer(params)


def snapshot(model):
    # Copy only local shards of the tiny model, including AO's quantization scale.
    frozen = []
    sizes = []
    for name, p in model.named_parameters():
        if p.requires_grad:
            continue
        require(p.grad is None, name)
        w = p.to_local()
        if hasattr(w, "int_data"):
            frozen.extend((w.int_data, w.scale))
            require(
                w.int_data.numel() * 2 == p.numel() and w.int_data.dtype == torch.int8,
                name,
            )
            sizes.append(w.int_data.numel())
        else:
            frozen.append(w)
    require(len(sizes) == 16, "wrong sharded INT8 tensor count")
    return [v.detach().clone() for v in frozen], sum(sizes)


def state(model, params, opt):
    weights, optim = get_state_dict(model, opt, options=OPTIONS)
    require(
        weights.keys() == params.keys(),
        "DCP model state must contain only the adapters",
    )
    return {"adapter": weights, "optimizer": optim}


def update(model, params, opt, data):
    opt.zero_grad(set_to_none=True)
    model.train()
    last = {n: p.to_local().detach().clone() for n, p in params.items()}
    loss = model(**data).loss
    require(torch.isfinite(loss).item(), "nonfinite loss")
    loss.backward()
    for n, p in params.items():
        require(
            p.grad is not None and torch.isfinite(p.grad.to_local()).all().item(), n
        )
    opt.step()
    updates = {
        family(n) for n, p in params.items() if not torch.equal(last[n], p.to_local())
    }
    require(updates == set(FAMILIES), str(updates))
    return {"loss": loss.item(), "changed": sorted(updates)}


def run(folder, out, rank):
    if rank == 0:
        out.mkdir(exist_ok=False)
    dist.barrier()
    torch.manual_seed(20261231)
    data = batch()
    if rank:
        data["pixel_values"].neg_()
    model, params, opt = build(folder)
    before, size = snapshot(model)
    first = update(model, params, opt, data)
    ckpt = out / "step1"
    dcp.save(state(model, params, opt), checkpoint_id=ckpt)
    second = update(model, params, opt, data)

    rebuilt, params2, opt2 = build(folder)
    restored = state(rebuilt, params2, opt2)
    dcp.load(restored, checkpoint_id=ckpt)
    missing = set_state_dict(
        rebuilt,
        opt2,
        model_state_dict=restored["adapter"],
        optim_state_dict=restored["optimizer"],
        options=OPTIONS,
    )
    require(
        not missing.unexpected_keys
        and not set(missing.missing_keys).intersection(params2),
        "adapter load failed",
    )
    replay = update(rebuilt, params2, opt2, data)
    require(
        second == replay
        and all(
            torch.equal(v.to_local(), params2[k].to_local()) for k, v in params.items()
        ),
        "resume diverged",
    )
    for net in [model, rebuilt]:
        after, _ = snapshot(net)
        require(
            all(torch.equal(a, b) for a, b in zip(before, after, strict=True)),
            "base changed",
        )
    dist.barrier()
    report = dict(
        fixture_sha256=FIXTURE_SHA,
        rank=rank,
        world=2,
        quantized=16,
        int8_local_bytes=size,
        steps=[first, second],
        replay_exact=True,
    )
    with (out / f"rank{rank}.json").open("x") as f:
        json.dump(report, f, indent=2)
    print("FSDP2 + DCP", rank, report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    require(
        int(os.environ["WORLD_SIZE"]) == int(os.environ["LOCAL_WORLD_SIZE"]) == 2,
        "one node, two ranks required",
    )
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", timeout=timedelta(seconds=60), device_id=torch.device("cuda", rank)
    )
    try:
        run(args.folder, args.out, rank)
    finally:
        dist.destroy_process_group()
