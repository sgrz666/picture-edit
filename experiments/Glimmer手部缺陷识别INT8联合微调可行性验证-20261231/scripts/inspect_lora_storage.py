"""Read a verified BF16 LoRA checkpoint on CPU. No optimizer step or CUDA load."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from safetensors import safe_open
import torch


def inspect(run):
    metrics = json.loads((run / "result.json").read_bytes())
    if metrics["base_precision"] != "bf16" or metrics["int8_linear"] != 0:
        raise ValueError("expected the unquantized BF16 run")
    folder = run / "step4_diagnostic_only"
    for name in ("adapter_model.safetensors", "optimizer.pt"):
        with (folder / name).open("rb") as f:
            if (
                hashlib.file_digest(f, "sha256").hexdigest()
                != metrics["checkpoint"][name]
            ):
                raise ValueError(f"checkpoint changed: {name}")

    tensors = Counter()
    params = Counter()
    with safe_open(
        folder / "adapter_model.safetensors", framework="pt", device="cpu"
    ) as data:
        for name in data.keys():
            t = data.get_tensor(name)
            if t.dtype != torch.bfloat16 or not name.endswith(
                (".lora_A.weight", ".lora_B.weight")
            ):
                raise ValueError(name)
            group = next(
                k
                for k in (
                    "vision_tower",
                    "vision_adapter",
                    "vision_projection",
                    "language_model",
                )
                if k in name.split(".")
            )
            tensors[group] += 1
            params[group] += t.numel()
    sizes = Counter()

    def on_cpu(storage, location):
        sizes[location] += storage.nbytes()
        return storage

    opt = torch.load(folder / "optimizer.pt", weights_only=True, map_location=on_cpu)
    state = opt["state"]
    if (
        len(state) != sum(tensors.values())
        or sum(params.values()) != metrics["trainable"]
    ):
        raise ValueError("adapter and optimizer coverage differ")
    moments = Counter()
    for entry in state.values():
        if set(entry) != {"step", "exp_avg", "exp_avg_sq"} or entry["step"].item() != 4:
            raise ValueError("expected step 4 AdamW state")
        for name in ("exp_avg", "exp_avg_sq"):
            t = entry[name]
            if t.dtype != torch.bfloat16:
                raise ValueError(f"unexpected {name} dtype")
            moments[name] += t.numel() * t.element_size()
    weight_bytes = sum(params.values()) * 2
    if moments != {"exp_avg": weight_bytes, "exp_avg_sq": weight_bytes} or sizes[
        "cuda:0"
    ] != sum(moments.values()):
        raise ValueError("unexpected device or state bytes")
    return dict(
        checkpoint_sha256=metrics["checkpoint"]["adapter_model.safetensors"],
        optimizer_sha256=metrics["checkpoint"]["optimizer.pt"],
        trainable=sum(params.values()),
        tensor_count=sum(tensors.values()),
        bf16_params_by_branch=params,
        adapter_bytes=weight_bytes,
        adamw_bf16_bytes=moments,
        optimizer_storage_by_device=sizes,
        estimated_dense_bf16_grad_bytes=weight_bytes,
        estimated_live_training_bytes=2 * weight_bytes + sum(moments.values()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    report = json.dumps(inspect(args.run), indent=2)
    if args.save:
        with args.save.open("x", encoding="utf8") as f:
            print(report, file=f)
    print(report)
