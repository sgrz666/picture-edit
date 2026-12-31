"""Bounded single-GPU smoke test, not a hand-quality training job.

Only locally pinned BF16 assets are accepted. The input is one deterministic
noise tensor and a JSON abstention. Never merge this diagnostic adapter.
"""

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

import bitsandbytes as bnb
import torch
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    MuseGlimmerForConditionalGeneration as Glimmer,
)
from smoke import DT, FAMILIES, family, load_lora, require

BASE = Path(__file__).resolve().parents[1]
LOCK = BASE / "data/bf16-files.json"
MANIFEST_SHA = "03f2ab7fc66b0da91e89731293aa235080fc1b202ffea3c42372b1f98c208283"
GIB = 1024**3
LR = 5e-5


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(folder, inputs_only=False):
    raw = LOCK.read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(raw).hexdigest() == MANIFEST_SHA, "unexpected HF revision")
    manifest = json.loads(raw)
    files = {}
    for row in manifest["files"]:
        p = folder / row["path"]
        if inputs_only and p.suffix == ".safetensors":
            continue
        require(p.is_file() and p.stat().st_size == row["size"], p.name)
        if row["sha256"]:
            require(sha(p) == row["sha256"], "wrong SHA256: " + p.name)
        else:
            blob = b"blob " + str(row["size"]).encode() + b"\0" + p.read_bytes()
            require(
                hashlib.sha1(blob).hexdigest() == row["git_blob"],
                "wrong Git blob: " + p.name,
            )
        files[p.name] = (p.stat().st_size, p.stat().st_mtime_ns)
        print("verified", p.name, flush=True)
    return files


def make_batch(folder, long_input=False):
    proc = AutoProcessor.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    generator = torch.Generator().manual_seed(20261231)
    height, width = (1036, 1400) if long_input else (336, 448)
    noise = torch.randint(
        0, 256, (3, height, width), dtype=torch.uint8, generator=generator
    )
    prompt = "只看图中的手。如果无法判断手指数量，请返回不可判。"
    answer = '{"assessable":false,"extended_long_fingers":null,"defects":null,"severity":null,"quality_score":null}'
    turns = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": prompt}],
        },
        {"role": "assistant", "content": answer},
    ]
    rendered = proc.apply_chat_template(
        turns,
        tokenize=False,
        reasoning_effort="low",
        current_date="",
        add_generation_prompt=False,
    )
    encoded = proc(
        text=rendered,
        images=[noise],
        do_resize=False,
        return_tensors="pt",
        add_special_tokens=False,
    )
    ids = encoded["input_ids"]
    end = proc.tokenizer.encode(answer, add_special_tokens=False)
    eot = proc.tokenizer.convert_tokens_to_ids("<|eot|>")
    if ids[0, -len(end) - 1 :].tolist() != end + [eot]:
        raise ValueError("Could not isolate the exact JSON answer before EOT")
    labels = torch.full_like(ids, -100)
    labels[0, -len(end) - 1 : -1] = ids[0, -len(end) - 1 : -1]
    grid = encoded["image_grid_thw"]
    observed = int((ids == 200092).sum())
    if observed != int(grid.prod()) // 4 or observed == 0:
        raise ValueError("image token count mismatch")
    batch = dict(
        input_ids=ids,
        attention_mask=encoded["attention_mask"],
        pixel_values=encoded["pixel_values"].to(torch.bfloat16),
        image_grid_thw=grid,
        labels=labels,
        use_cache=False,
    )
    if long_input:
        require(ids.shape == (1, 2040), "unexpected tokenization for long input")
        for k, value in (
            ("input_ids", 200018),
            ("attention_mask", 0),
            ("labels", -100),
        ):
            batch[k] = torch.nn.functional.pad(batch[k], (0, 8), value=value)
    return batch


def signature(data, long_input=False):
    sig = {}
    for key, v in data.items():
        if torch.is_tensor(v):
            raw = v.contiguous().view(torch.uint8).numpy().tobytes()
            sig[key] = {
                "shape": list(v.shape),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
    sig["answer_tokens"] = int((data["labels"] != -100).sum())
    sig["image_tokens"] = int((data["input_ids"] == 200092).sum())
    require(
        sig["answer_tokens"] == 28
        and sig["image_tokens"] == (1850 if long_input else 192)
        and data["input_ids"].shape == (1, 2048 if long_input else 382),
        "wrong template, crop or loss mask",
    )
    return sig


@contextmanager
def measure(report, stage):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    try:
        yield
    finally:
        torch.cuda.synchronize()
        mem = dict(
            seconds=round(time.monotonic() - start, 3),
            peak_allocated_gib=round(torch.cuda.max_memory_allocated() / GIB, 3),
            peak_reserved_gib=round(torch.cuda.max_memory_reserved() / GIB, 3),
            end_allocated_gib=round(torch.cuda.memory_allocated() / GIB, 3),
        )
        report["memory"][stage] = mem
        print(stage, mem, flush=True)


def build(folder, *, precision, adapter=None):
    kwargs = {}
    if precision == "int8":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_has_fp16_weight=False,
            llm_int8_skip_modules=[
                "model.vision_tower",
                "model.vision_adapter",
                "model.vision_projection",
                "lm_head",
            ],
        )
    m, info = Glimmer.from_pretrained(
        folder,
        dtype=DT,
        attn_implementation="sdpa",
        device_map={"": 0},
        use_safetensors=True,
        local_files_only=True,
        output_loading_info=True,
        **kwargs,
    )
    for k in (
        "missing_keys",
        "unexpected_keys",
        "mismatched_keys",
        "error_msgs",
        "conversion_errors",
    ):
        require(not info.get(k), f"load error: {k} {str(info.get(k))[:160]}")
    m.requires_grad_(False)
    m.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    targets = []
    for name, mod in m.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        if precision == "int8" and name.startswith("model.language_model.layers."):
            require(
                isinstance(mod, bnb.nn.Linear8bitLt)
                and mod.weight.dtype == torch.int8
                and not mod.state.has_fp16_weights,
                name,
            )
        else:
            require(type(mod) is torch.nn.Linear and mod.weight.dtype == DT, name)
        if name != "lm_head" and "patch_embedder" not in name:
            targets.append(name)
    require(
        Counter(map(family, targets)) == dict(zip(FAMILIES, (416, 300, 2, 1))),
        "LoRA target mismatch",
    )
    # Isolate adapter initialization from any random numbers used by the loader.
    torch.manual_seed(20261231)
    model, params = load_lora(
        m, targets, "bnb" if precision == "int8" else "bf16", path=adapter
    )
    require(all(p.is_cuda for p in model.parameters()), "CPU or disk offload detected")
    require(
        sum(p.numel() for p in params.values()) == 65941504
        and all(p.dtype == DT for p in params.values()),
        "trainable parameters",
    )
    opt = torch.optim.AdamW(params.values(), lr=LR, weight_decay=0.0, betas=(0.9, 0.95))
    return model, params, opt


def adapter_digest(params):
    h = hashlib.sha256()
    for k, p in sorted(params.items()):
        h.update(k.encode())
        h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def train_step(model, params, opt, data, report, number):
    opt.zero_grad(set_to_none=True)
    model.train()
    with measure(report, f"step{number}_forward"):
        loss = model(**data).loss
        require(torch.isfinite(loss).item(), "non-finite loss")
    with measure(report, f"step{number}_backward"):
        loss.backward()
    with measure(report, f"step{number}_update"):
        before = {n: p.detach().clone() for n, p in params.items()}
        grads = Counter()
        for n, p in params.items():
            require(p.grad is not None, n)
            magnitude = p.grad.detach().abs().amax().item()
            require(0 <= magnitude < float("inf"), "non-finite gradient: " + n)
            if magnitude > 0:
                grads[family(n)] += 1
        norm = torch.nn.utils.clip_grad_norm_(
            list(params.values()), 1.0, error_if_nonfinite=True
        )
        require(
            all(p.grad is None for p in model.parameters() if not p.requires_grad),
            "base gradient",
        )
        opt.step()
        changed = Counter(
            family(n) for n, p in params.items() if not torch.equal(before[n], p)
        )
        require(
            set(grads) == set(changed) == set(FAMILIES),
            "missing gradient or update in a branch",
        )
        require(
            all(torch.isfinite(p).all().item() for p in params.values()),
            "nonfinite LoRA",
        )
    row = dict(
        step=number,
        loss=loss.item(),
        grad_norm=norm.item(),
        nonzero_grad_tensors=grads,
        updated_tensors=changed,
    )
    print("METRICS", json.dumps(row), flush=True)
    return row


def run(args):
    files = verify(args.folder, inputs_only=args.inputs_only)
    data = make_batch(args.folder)
    inputs = signature(data)
    print("input", json.dumps(inputs), flush=True)
    if args.check_2048:
        longer = make_batch(args.folder, True)
        long_inputs = signature(longer, True)
        print("long input", json.dumps(long_inputs), flush=True)
    if args.inputs_only:
        return
    require(torch.cuda.device_count() == 1, "set CUDA_VISIBLE_DEVICES to one GPU")
    require(torch.cuda.is_bf16_supported(), "BF16 required")
    require(
        os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8",
        "set CUBLAS_WORKSPACE_CONFIG=:4096:8 before launch",
    )
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_cudnn_sdp(False)
    free, total = torch.cuda.mem_get_info()
    cap = (
        args.cap_gib
        if args.cap_gib is not None
        else (79 if args.base_precision == "bf16" else 52)
    )
    require(0 < cap * GIB < total, "invalid single-GPU allocator limit")
    # The allocator limit is a ceiling. Check available memory against the
    # measured working set plus headroom, not the entire ceiling.
    minimum = 72 if args.base_precision == "bf16" else 56
    require(free >= minimum * GIB, f"less than {minimum} GiB free on selected GPU")
    torch.cuda.set_per_process_memory_fraction(cap * GIB / total)
    args.out.mkdir(exist_ok=False)
    torch.manual_seed(20261231)
    report = dict(
        task="synthetic_30b_single_gpu_no_hand_labels",
        lock_sha256=MANIFEST_SHA,
        inputs=inputs,
        versions={
            n: version(n)
            for n in (
                "torch",
                "transformers",
                "peft",
                "bitsandbytes",
                "accelerate",
                "torchvision",
            )
        },
        device=torch.cuda.get_device_name(),
        attention="sdpa",
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cudnn_sdpa=torch.backends.cuda.cudnn_sdp_enabled(),
        cublas_workspace_config=os.environ["CUBLAS_WORKSPACE_CONFIG"],
        device_count=torch.cuda.device_count(),
        free_gib=round(free / GIB, 3),
        total_gib=round(total / GIB, 3),
        cap_gib=cap,
        base_precision=args.base_precision,
        visible_device=os.environ.get("CUDA_VISIBLE_DEVICES"),
        seed=20261231,
        runner_sha256=sha(Path(__file__)),
        lora_code_sha256=sha(BASE / "scripts/smoke.py"),
        memory={},
        steps=[],
        lr=LR,
    )
    data = {k: v.cuda() if torch.is_tensor(v) else v for k, v in data.items()}
    with measure(report, "load"):
        model, params, opt = build(args.folder, precision=args.base_precision)
    report["trainable"] = sum(p.numel() for p in params.values())
    report["int8_linear"] = sum(
        isinstance(m, bnb.nn.Linear8bitLt) for m in model.modules()
    )
    expected_int8 = 416 if args.base_precision == "int8" else 0
    require(report["int8_linear"] == expected_int8, "unexpected quantized matrix count")
    frozen_by_dtype = Counter()
    for p in model.parameters():
        if not p.requires_grad:
            frozen_by_dtype[str(p.dtype)] += p.numel()
    quantized = 25_163_726_848 if expected_int8 else 0
    require(
        frozen_by_dtype
        == Counter(
            {"torch.bfloat16": 29_776_626_688 - quantized, "torch.int8": quantized}
        ),
        f"unexpected base dtypes: {frozen_by_dtype}",
    )
    report["frozen_by_dtype"] = frozen_by_dtype
    report["initial_lora_sha256"] = adapter_digest(params)
    print("BASE", dict(frozen_by_dtype), report["initial_lora_sha256"], flush=True)
    # The adapters start with a zero B matrix. Compare to the same frozen base.
    with measure(report, "zero_lora"), torch.no_grad():
        model.eval()
        with model.disable_adapter():
            baseline = model(**data).loss.item()
        initial = model(**data).loss.item()
        require(baseline == initial, "zero LoRA altered loss")
        report["zero_lora_loss"] = initial
    snapshot = [
        (p, p.data_ptr(), p._version) for p in model.parameters() if not p.requires_grad
    ]
    for step in range(1, 5):
        report["steps"].append(train_step(model, params, opt, data, report, step))
    path = args.out / "step4_diagnostic_only"
    with measure(report, "save"):
        model.save_pretrained(
            path, safe_serialization=True, save_embedding_layers=False
        )
        torch.save(opt.state_dict(), path / "optimizer.pt")
        report["checkpoint"] = {p.name: sha(p) for p in path.iterdir() if p.is_file()}
    # Replay the next update from the same resident frozen base, including Adam moments.
    at_save = adapter_digest(params)
    order = list(params)
    rng = (torch.get_rng_state(), torch.cuda.get_rng_state())
    ref = train_step(model, params, opt, data, report, 5)
    report["steps"].append(ref)
    expected = adapter_digest(params)
    control = {n: p.detach().cpu() for n, p in params.items()}
    if args.check_2048:
        long_report = dict(
            inputs=long_inputs, memory={}, after_step5_lora_sha256=expected
        )
        long_batch = {
            k: v.cuda() if torch.is_tensor(v) else v for k, v in longer.items()
        }
        long_report["step"] = train_step(model, params, opt, long_batch, long_report, 6)
        with (args.out / "long.json").open("x") as f:
            json.dump(long_report, f, indent=2)
        print("PASS 2048", flush=True)
        del long_batch
    require(
        all(
            p.data_ptr() == ptr and p._version == v and p.grad is None
            for p, ptr, v in snapshot
        ),
        "frozen parameter changed",
    )
    report["frozen_storage_versions_unchanged"] = True
    del opt, params, snapshot
    with measure(report, "reload"):
        base = model.unload()
        del model
        targets = [
            k
            for k, v in base.named_modules()
            if isinstance(v, torch.nn.Linear)
            and k != "lm_head"
            and "patch_embedder" not in k
        ]
        rebuilt, params = load_lora(
            base, targets, "bnb" if expected_int8 else "bf16", path=path
        )
        require(list(params) == order, "optimizer parameter order changed")
        require(adapter_digest(params) == at_save, "LoRA reload mismatch")
        opt = torch.optim.AdamW(
            params.values(), lr=LR, weight_decay=0.0, betas=(0.9, 0.95)
        )
        opt.load_state_dict(
            torch.load(path / "optimizer.pt", map_location="cpu", weights_only=True)
        )
        torch.set_rng_state(rng[0])
        torch.cuda.set_rng_state(rng[1])
    replay = train_step(rebuilt, params, opt, data, report, "5_replay")
    report["replay_loss"] = replay["loss"]
    report["replay_adapter_exact"] = expected == adapter_digest(params)
    report["step5_lora_sha256"] = expected
    report["replay_loss_exact"] = ref["loss"] == replay["loss"]
    report["replay_lora_sha256"] = adapter_digest(params)
    diff = Counter()
    max_error = 0.0
    for name, p in params.items():
        delta = (control[name].float() - p.detach().cpu().float()).abs()
        diff[family(name)] += torch.count_nonzero(delta).item()
        max_error = max(max_error, delta.max().item())
    report["different_elements"] = diff
    report["max_abs_lora_error"] = max_error
    print(
        "replay",
        report["replay_loss_exact"],
        report["replay_adapter_exact"],
        dict(diff),
        max_error,
        flush=True,
    )
    require(
        all(
            ((args.folder / n).stat().st_size, (args.folder / n).stat().st_mtime_ns)
            == stamp
            for n, stamp in files.items()
        ),
        "base files changed",
    )
    with (args.out / "result.json").open("x") as f:
        json.dump(report, f, indent=2)
    require(
        report["replay_loss_exact"] and report["replay_adapter_exact"],
        "resume diverged",
    )
    print("PASS", ref["loss"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--inputs-only", action="store_true")
    p.add_argument("--base-precision", choices=("int8", "bf16"), default="int8")
    p.add_argument(
        "--cap-gib", type=int, help="PyTorch allocation limit per process, in GiB"
    )
    p.add_argument(
        "--check-2048",
        action="store_true",
        help="Add an update with 1850 image tokens, 2040 valid tokens and 8 pads",
    )
    args = p.parse_args()
    if not args.inputs_only and args.out is None:
        p.error("provide a new output directory")
    run(args)
