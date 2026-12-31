"""Test PEFT with a tiny random Glimmer. Synthetic inputs only, no downloads."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from importlib.metadata import version
import torch
import bitsandbytes as bnb
import transformers
import peft
from peft import get_peft_model, LoraConfig, PeftModel
from transformers import (
    BitsAndBytesConfig,
    MuseGlimmerForConditionalGeneration as Glimmer,
)

FAMILIES = ("language_model", "vision_tower", "vision_adapter", "vision_projection")
DT = torch.bfloat16


def require(ok, what):
    if not ok:
        raise RuntimeError(what)


FIXTURE_SHA = "5fa34fffa53d36d35e4f29aee9c6aa18cb14ee032f11f4f0e79885a2b5ba67f5"
CONFIG_SHA = "d1af9f73df85f11459884e35176ba091241dd38219ca229cb48b99dac33d90c3"


def verify_fixture(folder):
    for name, sha in [("model.safetensors", FIXTURE_SHA), ("config.json", CONFIG_SHA)]:
        with (folder / name).open("rb") as f:
            require(
                hashlib.file_digest(f, "sha256").hexdigest() == sha,
                f"unexpected synthetic fixture: {name}",
            )


def family(key):
    return next(k for k in FAMILIES if k in key.split("."))


def load_base(folder, mode):
    verify_fixture(folder)
    kw = {}
    if mode == "bnb":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_has_fp16_weight=False,
            llm_int8_skip_modules=[
                "model.vision_tower",
                "model.vision_adapter",
                "model.vision_projection",
                "lm_head",
            ],
        )
    m = Glimmer.from_pretrained(
        folder,
        local_files_only=True,
        dtype=DT,
        use_safetensors=True,
        device_map={"": torch.cuda.current_device()},
        attn_implementation="eager",
        **kw,
    )
    m.requires_grad_(False)
    m.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    modules = {k: v for k, v in m.named_modules() if isinstance(v, torch.nn.Linear)}
    for k, mod in modules.items():
        if k.startswith("model.language_model.layers.") and mode == "bnb":
            require(
                isinstance(mod, bnb.nn.Linear8bitLt)
                and mod.weight.dtype == torch.int8
                and not mod.state.has_fp16_weights,
                k,
            )
        else:
            require(type(mod) is torch.nn.Linear and mod.weight.dtype == DT, k)
    targets = [n for n in modules if n != "lm_head" and "patch_embedder" not in n]
    require(
        Counter(map(family, targets)) == dict(zip(FAMILIES, (16, 12, 2, 1))),
        str(targets),
    )
    return m, targets


def digest(m):
    """Include quantized weights AND scales. Only cheap on the tiny fixture."""
    h = hashlib.sha256()

    def update(t):
        h.update(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())

    for n, p in m.named_parameters():
        if "lora_" in n:
            continue
        require(not p.requires_grad and p.grad is None, n)
        if hasattr(p, "int_data"):
            update(p.int_data)
            update(p.scale)
        else:
            update(p)
    for sub in m.modules():
        if isinstance(sub, bnb.nn.Linear8bitLt):
            update(sub.state.SCB if sub.state.SCB is not None else sub.weight.SCB)
    return h.hexdigest()


def load_lora(m, targets, mode, path=None):
    if path is None:
        cfg = LoraConfig(
            r=8, lora_alpha=16, target_modules=targets, lora_dropout=0.0, bias="none"
        )
        m = get_peft_model(m, cfg, autocast_adapter_dtype=False)
    else:
        m = PeftModel.from_pretrained(
            m,
            path,
            is_trainable=True,
            autocast_adapter_dtype=False,
            local_files_only=True,
        )
    if mode == "ao":
        # Convert after PEFT injection. The TorchAO training handler makes the
        # replacement weight trainable, so freeze it again before AdamW/FSDP.
        from torchao.quantization import quantize_
        from torchao.prototype.quantized_training.int8 import (
            Int8WeightOnlyQuantizedTrainingConfig,
        )

        quantize_(
            m,
            Int8WeightOnlyQuantizedTrainingConfig(),
            filter_fn=lambda mod, fqn: (
                type(mod) is torch.nn.Linear
                and ".language_model.layers." in fqn
                and fqn.endswith(".base_layer")
            ),
        )
        num = 0
        for n, p in m.named_parameters():
            if hasattr(p, "int_data"):
                require(
                    p.int_data.dtype == torch.int8 and ".language_model.layers." in n, n
                )
                p.requires_grad_(False)
                num += 1
        require(num == 16, "wrong count")
    params = {n: p for n, p in m.named_parameters() if p.requires_grad}
    require(
        len(params) == 2 * len(targets) and all(".lora_" in k for k in params),
        "trainable set",
    )
    for p in params.values():
        if p.dtype != DT:
            p.data = p.data.to(DT)
    return m, params


def optimizer(params):
    # Elevated LR for five updates on the one synthetic example only.
    return torch.optim.AdamW(params.values(), lr=0.002, weight_decay=0.0)


def batch():
    """One non-square patch grid, six image tokens, five supervised answer tokens."""
    ids = torch.tensor(
        [[1] + [510] * 6 + [9, 21, 54, 17, 63, 112, 45, 19, 2]], device="cuda"
    )
    labels = ids.clone()
    labels[:, :-5] = -100
    return dict(
        input_ids=ids,
        labels=labels,
        pixel_values=torch.randn(24, 1176, device="cuda", dtype=DT),
        image_grid_thw=torch.tensor([[1, 4, 6]], device="cuda"),
        use_cache=False,
    )


def step(m, params, opt, data, iteration):
    m.train()
    opt.zero_grad(set_to_none=True)
    before = {k: p.detach().clone() for k, p in params.items()}
    loss = m(**data).loss
    require(torch.isfinite(loss).item(), "nonfinite loss")
    loss.backward()
    grad = Counter()
    for k, p in params.items():
        require(p.grad is not None and torch.isfinite(p.grad).all().item(), k)
        if p.grad.abs().max() > 0:
            grad[family(k)] += 1
    opt.step()
    require(
        all(torch.isfinite(p).all().item() and p.dtype == DT for p in params.values()),
        "nonfinite or non-BF16 adapter",
    )
    changed = Counter(
        family(k) for k, p in params.items() if not torch.equal(before[k], p)
    )
    print(iteration, loss.item(), dict(grad), dict(changed), flush=True)
    require(
        set(grad) == set(changed) == set(FAMILIES), "missing LoRA gradients or changes"
    )
    return dict(loss=loss.item(), nonzero_grads=grad, updated=changed)


def evaluate(m, data):
    m.eval()
    with torch.no_grad():
        return m(**data).logits.detach().float().cpu()


def run(folder, out, mode):
    torch.manual_seed(20261231)
    data = batch()
    base, targets = load_base(folder, mode)
    orig = evaluate(base, data)
    torch.manual_seed(37)
    m, params = load_lora(base, targets, mode)
    opt = optimizer(params)
    if mode == "ao":
        with m.disable_adapter():
            orig = evaluate(m, data)
    require(torch.equal(evaluate(m, data), orig), "zero LoRA changed logits")
    frozen = digest(m)
    steps = [step(m, params, opt, data, i) for i in range(1, 5)]
    require(steps[-1]["loss"] < steps[0]["loss"], "synthetic loss did not decrease")
    require(digest(m) == frozen, "base drift")
    reference = evaluate(m, data)
    require(not torch.equal(reference, orig), "LoRA has no effect")
    path = out / "adapter"
    m.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)
    torch.save(opt.state_dict(), out / "optimizer.pt")
    resumed, params2 = load_lora(*load_base(folder, mode), mode, path=path)
    opt2 = optimizer(params2)
    opt2.load_state_dict(torch.load(out / "optimizer.pt", weights_only=True))
    diff = (evaluate(resumed, data) - reference).abs().max().item()
    require(diff == 0 and digest(resumed) == frozen, f"reload error {diff}")
    control = step(m, params, opt, data, 5)
    replay = step(resumed, params2, opt2, data, 5)
    require(
        control == replay
        and params.keys() == params2.keys()
        and all(torch.equal(v, params2[k]) for k, v in params.items()),
        "resume step mismatch",
    )
    require(digest(resumed) == digest(m) == frozen, "frozen after resume")
    res = dict(
        fixture_sha256=FIXTURE_SHA,
        versions=dict(
            torch=torch.__version__,
            transformers=transformers.__version__,
            peft=peft.__version__,
            bitsandbytes=bnb.__version__,
            torchao=version("torchao") if mode == "ao" else None,
        ),
        gpu=torch.cuda.get_device_name(),
        mode=mode,
        trainable=sum(p.numel() for p in params.values()),
        dtype=str(DT),
        frozen_sha256=frozen,
        steps=steps + [control],
        reload_max_abs=diff,
        replay_exact=True,
    )
    with (out / "result.json").open("x") as f:
        json.dump(res, f, indent=2)
    print(mode, "PASS", diff, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("mode", choices=("bf16", "bnb", "ao"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=False)
    run(args.folder, args.out, args.mode)
