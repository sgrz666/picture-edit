"""方案 B 的独立运行目录、执行状态与 CLI 编排。"""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import time


def new_run_directory(workspace, name):
    if not name or name in (".", "..") or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError("run name must be a single safe path component")
    target = Path(workspace).resolve() / "runs" / name
    target.mkdir(parents=True, exist_ok=False)
    return target


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path, data):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def append_jsonl(path, data):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def summarize_progress(workspace):
    work = Path(workspace)
    trained, images = [], 0
    for summary_path in (work / "runs").glob("*/summary.json"):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("kind") == "train" and summary.get("complete") and summary.get("optimizer_step") == 512:
            trained.append(summary["arm"])
        if summary.get("kind") == "infer" and summary.get("split") == "test":
            images += summary.get("produced", 0)
    return dict(completed_training_arms=sorted(set(trained)), test_images=images,
                complete=set(trained) == {"union_lora_joint", "union_lora_target"} and images >= 1024)


def load_records(workspace, split, supervision=False):
    suffix = "supervision" if supervision else "conditions"
    return read_jsonl(Path(workspace) / "data" / f"{split}_{suffix}.jsonl")


def model_signature():
    from .pipeline import DEFAULT_BASE, DEFAULT_SOURCE, VIDEOX_PIN, UNION_REVISION_PIN, model_asset_signature
    paths = [DEFAULT_BASE / "model_index.json", DEFAULT_BASE / "transformer/config.json",
             DEFAULT_BASE / "transformer/diffusion_pytorch_model.safetensors.index.json",
             DEFAULT_BASE / "scheduler/scheduler_config.json", DEFAULT_BASE / "vae/config.json"]
    return dict(videox_commit=VIDEOX_PIN, union_revision=UNION_REVISION_PIN, assets=model_asset_signature(DEFAULT_BASE),
                configs={str(p): file_sha256(p) for p in paths if p.is_file()})


def command_audit(args):
    import subprocess
    from src.data.qwen21_union_dataset import read_records, audit_records
    from .pipeline import verify_source, DEFAULT_SOURCE
    result = audit_records(read_records(args.project_root))
    result["videox_commit"] = verify_source(DEFAULT_SOURCE)
    result["project_head"] = subprocess.check_output(["git", "-C", str(args.project_root), "rev-parse", "HEAD"], text=True).strip()
    directory = Path(args.workspace) / "audit"
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / (datetime.now().strftime("%Y%m%dT%H%M%S") + ".json"), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_cache(args):
    from .cache import precompute_conditions, precompute_supervision
    from .pipeline import build_pipeline
    pipe, audit = build_pipeline(kind="encoder", device="cuda", offload=None)
    signature = model_signature()
    cache_root = Path(args.workspace) / "cache"
    started = time.monotonic()
    for split in args.conditions.split(","):
        records = load_records(args.workspace, split)
        if args.limit:
            records = records[:args.limit]
        for index, record in enumerate(records):
            precompute_conditions(pipe, [record], cache_root, signature)
            if (index + 1) % 10 == 0 or index == 0:
                print(json.dumps(dict(stage="condition_cache", split=split, completed=index + 1, total=len(records), seconds=round(time.monotonic() - started, 1))), flush=True)
    if args.supervision:
        if args.supervision != "train":
            raise ValueError("only train supervision may be encoded")
        records = load_records(args.workspace, "train", True)
        if args.limit:
            records = records[:args.limit]
        for index, record in enumerate(records):
            precompute_supervision(pipe, [{**record, "split": "train"}], cache_root, signature)
            if (index + 1) % 50 == 0 or index == 0:
                print(json.dumps(dict(stage="supervision_cache", completed=index + 1, total=len(records))), flush=True)
    target = Path(args.workspace) / "cache" / ("completed_" + datetime.now().strftime("%Y%m%dT%H%M%S") + ".json")
    write_json(target, dict(conditions=args.conditions, supervision=args.supervision, limit=args.limit,
                            model_signature=signature, backend=audit, seconds=time.monotonic() - started))


def _decode(pipe, latents, device):
    import torch
    latents = pipe._unpack_latents(latents, 512, 512, pipe.vae_scale_factor).to(pipe.vae.dtype)
    mean = torch.as_tensor(pipe.vae.config.latents_mean, device=device, dtype=latents.dtype).view(1, 64, 1, 1, 1)
    std = torch.as_tensor(pipe.vae.config.latents_std, device=device, dtype=latents.dtype).view(1, 64, 1, 1, 1)
    pixels = pipe.vae.decode(latents * std + mean, return_dict=False)[0][:, :, 0]
    image = pipe.image_processor.postprocess(pixels, output_type="pil")[0].convert("RGBA")
    from PIL import Image
    result = Image.new("RGBA", image.size, "white")
    return Image.alpha_composite(result, image).convert("RGB")


def generate_cached(pipe, condition, seed, *, steps=40, native=False, control_scale=1.0):
    import numpy as np
    import torch
    from .training import transformer_inputs
    device = "cuda"
    dtype = torch.bfloat16
    generator = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn((1, 1024, 64), generator=generator, device=device, dtype=dtype)
    config = pipe.scheduler.config
    slope = (config.get("max_shift", 1.15) - config.get("base_shift", .5)) / (config.get("max_image_seq_len", 4096) - config.get("base_image_seq_len", 256))
    shift = config.get("base_shift", .5) + (1024 - config.get("base_image_seq_len", 256)) * slope
    pipe.scheduler.set_timesteps(sigmas=np.linspace(1., 1. / steps, steps), device=device, mu=shift)
    pipe.scheduler.set_begin_index(0)
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
        for timestep in pipe.scheduler.timesteps:
            inputs = transformer_inputs(condition, latents, timestep.reshape(1) / 1000, device=device, dtype=dtype)
            if native:
                inputs.pop("control_context")
                inputs.pop("control_context_scale")
            else:
                inputs["control_context_scale"] = control_scale
            prediction = pipe.transformer(**inputs, return_dict=False)[0][:, -1024:]
            if not torch.isfinite(prediction).all():
                raise FloatingPointError("nonfinite transformer prediction")
            latents = pipe.scheduler.step(prediction, timestep, latents, return_dict=False)[0].to(dtype)
        if not torch.isfinite(latents).all():
            raise FloatingPointError("nonfinite generated latents")
        return _decode(pipe, latents, device)


def command_infer(args):
    import gc
    import torch
    from .cache import load_condition
    from .pipeline import build_pipeline
    from .weights import install_control_lora, load_lora_state_dict
    records = load_records(args.workspace, args.split)
    if args.limit:
        records = records[:args.limit]
    arms = args.arms.split(",")
    seeds = [int(seed) for seed in args.seeds.split(",")]
    run = new_run_directory(args.workspace, args.name)
    produced = 0
    for arm in arms:
        native = arm == "native"
        scope = "target" if arm in ("union_lora_target", "union_target_frozen") else "joint"
        setup = None
        if arm.startswith("union_lora_"):
            checkpoint = args.target_checkpoint if scope == "target" else args.joint_checkpoint
            if not checkpoint:
                raise ValueError(f"{arm} requires an explicit checkpoint")
            manifest = json.loads((Path(checkpoint) / "checkpoint.json").read_text())
            if manifest["metadata"]["scope"] != scope or manifest["metadata"]["lock_sha256"] != file_sha256(Path(args.workspace) / "data/lock.json"):
                raise ValueError("inference checkpoint scope/data signature differs")
            state_path = Path(checkpoint) / "state.pt"
            if file_sha256(state_path) != manifest["state_sha256"]:
                raise ValueError("checkpoint checksum differs")
            state = torch.load(state_path, map_location="cpu", weights_only=False)
            def setup(transformer):
                result = install_control_lora(transformer)
                load_lora_state_dict(transformer, state["lora"])
                return result
        pipe, audit = build_pipeline(kind="native" if native else "union", scope=scope,
                                     device="cuda", offload="model_group_offload", cached=True,
                                     transformer_setup=setup)
        write_json(run / f"backend_{arm}.json", audit)
        for record in records:
            condition = load_condition(Path(args.workspace) / "cache", record["sample_id"])
            for seed in seeds:
                output = run / f"{record['sample_id']}_{arm}_{seed}.png"
                torch.cuda.reset_peak_memory_stats()
                started = time.monotonic()
                image = generate_cached(pipe, condition, seed, steps=args.steps, native=native,
                                         control_scale=0. if arm == "union_zero" else 1.)
                with output.open("xb") as stream:
                    image.save(stream, format="PNG")
                row = dict(sample_id=record["sample_id"], dataset=record["dataset"], group_id=record["group_id"],
                           split=args.split, arm=arm, seed=seed, steps=args.steps, out=str(output),
                           seconds=round(time.monotonic() - started, 3), peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
                           image_sha256=file_sha256(output))
                append_jsonl(run / "records.jsonl", row)
                produced += 1
                print(json.dumps(dict(stage="infer", produced=produced, expected=len(records) * len(arms) * len(seeds), **row)), flush=True)
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
    write_json(run / "summary.json", dict(kind="infer", split=args.split, produced=produced,
               expected=len(records) * len(arms) * len(seeds), complete=True, arms=arms, seeds=seeds,
               lock_sha256=file_sha256(Path(args.workspace) / "data/lock.json")))


def load_cached_sample(workspace, sample_id):
    from .cache import load_condition, load_supervision
    root = Path(workspace) / "cache"
    return load_condition(root, sample_id), load_supervision(root, sample_id)


def initialize_training(workspace, scope, run_dir):
    """Both arms and the gates start from one immutable LoRA initialization."""
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler
    from .pipeline import build_transformer, DEFAULT_BASE
    from .weights import install_control_lora, lora_state_dict, load_lora_state_dict, control_lora_targets
    from .training import balanced_sample_order, make_optimizer, make_lr_scheduler
    model, audit = build_transformer(scope=scope, device="cpu")
    torch.manual_seed(3407)
    lora_audit = install_control_lora(model)
    initial_root = Path(workspace) / "initialization"
    initial_root.mkdir(parents=True, exist_ok=True)
    initial_path = initial_root / "lora_rank16_seed3407.pt"
    if initial_path.exists():
        load_lora_state_dict(model, torch.load(initial_path, map_location="cpu", weights_only=True))
    else:
        with initial_path.open("xb") as stream:
            torch.save(lora_state_dict(model), stream)
    model.enable_gradient_checkpointing()
    model = model.to("cuda")
    records = load_records(workspace, "train")
    samples = {dataset: [r["sample_id"] for r in records if r["dataset"] == dataset] for dataset in ("iper", "tiktok", "hi4d")}
    order = balanced_sample_order(samples)
    signature = model_signature()
    metadata = dict(scope=scope, base_fingerprint=signature["assets"]["fingerprint"],
                    union_fingerprint=audit["union_sha256"], lock_sha256=file_sha256(Path(workspace) / "data/lock.json"),
                    preprocessing_version="qwen21-union-prepared512-v1", rank=16, alpha=16,
                    lora_targets=list(control_lora_targets()), dataset_order=["iper", "tiktok", "hi4d"],
                    trajectory_sha256=hashlib.sha256(json.dumps(order).encode()).hexdigest(),
                    initial_lora_sha256=file_sha256(initial_path))
    if run_dir is not None:
        write_json(Path(run_dir) / "model_audit.json", dict(model=audit, lora=lora_audit, metadata=metadata))
    optimizer = make_optimizer(model)
    lr = make_lr_scheduler(optimizer)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(str(DEFAULT_BASE), subfolder="scheduler")
    return dict(model=model, optimizer=optimizer, lr_scheduler=lr, scheduler=scheduler,
                metadata=metadata, sample_order=order, initial_lora=initial_path)


def validation_generation(workspace, model, run_dir, step, arm):
    """Reuse cached conditions; no VLM or validation GT latent enters this path."""
    import gc
    from types import SimpleNamespace
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.image_processor import VaeImageProcessor
    from .pipeline import _upstream, DEFAULT_BASE
    from .cache import load_condition
    _, models, pipelines, _ = _upstream()
    torch.cuda.empty_cache()
    vae = models.AutoencoderKLQwenImage21.from_pretrained(str(DEFAULT_BASE), subfolder="vae").to(dtype=torch.bfloat16, device="cuda").eval().requires_grad_(False)
    pipe = SimpleNamespace(transformer=model, vae=vae, vae_scale_factor=16,
        image_processor=VaeImageProcessor(vae_scale_factor=16, vae_latent_channels=64),
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(str(DEFAULT_BASE), subfolder="scheduler"),
        _unpack_latents=pipelines.QwenImage21ControlPipeline._unpack_latents)
    target = Path(run_dir) / f"validation_{step:06d}"
    target.mkdir(exist_ok=False)
    model.eval()
    for index, record in enumerate(load_records(workspace, "val")):
        image = generate_cached(pipe, load_condition(Path(workspace) / "cache", record["sample_id"]), 42)
        output = target / (record["sample_id"] + ".png")
        with output.open("xb") as stream:
            image.save(stream, format="PNG")
        append_jsonl(target / "records.jsonl", dict(sample_id=record["sample_id"], dataset=record["dataset"], group_id=record["group_id"],
                     split="val", arm=arm, optimizer_step=step, seed=42, out=str(output)))
        if (index + 1) % 12 == 0:
            print(json.dumps(dict(stage="validation_generation", optimizer_step=step, completed=index + 1, total=72)), flush=True)
    del pipe, vae
    gc.collect()
    torch.cuda.empty_cache()
    model.train()


def command_train(args):
    import signal
    from dataclasses import asdict
    from .checkpoint import TrainingCursor, save_checkpoint, load_checkpoint
    from .training import run_training_updates, TrainingResourceError
    from .weights import frozen_parameter_digest
    work = Path(args.workspace)
    gate_files = list((work / "runs").glob("*/gate.json"))
    passed = {json.loads(p.read_text()).get("kind") for p in gate_files if json.loads(p.read_text()).get("gate_pass")}
    if not {"smoke", "overfit"} <= passed:
        raise ValueError("formal training requires passed smoke and overfit gates")
    run = new_run_directory(work, args.name)
    scope = "target" if args.arm == "union_lora_target" else "joint"
    state = initialize_training(work, scope, run)
    model, optimizer, lr = state["model"], state["optimizer"], state["lr_scheduler"]
    cursor = TrainingCursor()
    if args.resume:
        cursor = load_checkpoint(args.resume, model, optimizer, lr, expected_metadata=state["metadata"])
    freeze_before = frozen_parameter_digest(model)
    write_json(run / "frozen_before.json", dict(sha256=freeze_before))
    stop = {"requested": False}
    def request_stop(signum, frame):
        stop["requested"] = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    def save(cursor, label=None):
        return save_checkpoint(run / (label or f"checkpoint_{cursor.optimizer_step:06d}"), model, optimizer, lr,
                               metadata=state["metadata"], cursor=cursor)
    save(cursor)
    validation_generation(work, model, run, cursor.optimizer_step, args.arm)
    def on_microstep(event):
        append_jsonl(run / "microsteps.jsonl", event)
    def on_update(event):
        clean = {k: v for k, v in event.items() if k != "cursor"}
        append_jsonl(run / "updates.jsonl", clean)
        print(json.dumps({k: v for k, v in clean.items() if k != "trajectory"}), flush=True)
        if event["optimizer_step"] in (128, 256, 512):
            save(event["cursor"])
        if event["optimizer_step"] in (256, 512):
            validation_generation(work, model, run, event["optimizer_step"], args.arm)
    try:
        result = run_training_updates(model, optimizer=optimizer, lr_scheduler=lr, scheduler=state["scheduler"],
            sample_order=state["sample_order"], load_sample=lambda sid: load_cached_sample(work, sid),
            updates=args.updates, cursor=cursor, on_microstep=on_microstep, on_update=on_update,
            stop_requested=lambda: stop["requested"])
    except TrainingResourceError as error:
        report = {k: asdict(v) if k == "cursor" else v for k, v in error.report.items() if k != "updates"}
        write_json(run / "resource_failure.json", dict(error=str(error), **report))
        raise
    cursor = result["cursor"]
    if result["stopped_early"]:
        save(cursor, f"interrupted_{cursor.optimizer_step:06d}")
    freeze_after = frozen_parameter_digest(model)
    if freeze_before != freeze_after:
        raise RuntimeError("frozen base/Union parameters changed during training")
    write_json(run / "summary.json", dict(kind="train", arm=args.arm, optimizer_step=cursor.optimizer_step,
         complete=cursor.optimizer_step == args.updates, frozen_unchanged=True,
         elapsed_seconds=result["elapsed_seconds"], max_memory_allocated=result["max_memory_allocated"],
         metadata=state["metadata"]))


def command_smoke(args):
    from .gates import run_smoke_gates
    run = new_run_directory(args.workspace, args.name)
    result = run_smoke_gates(args.workspace, run)
    write_json(run / "gate.json", dict(kind="smoke", **result))
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_overfit(args):
    from .gates import overfit_gate
    run = new_run_directory(args.workspace, args.name)
    result = overfit_gate(args.workspace, run, updates=args.updates)
    write_json(run / "gate.json", dict(kind="overfit", **result))
    print(json.dumps(result, ensure_ascii=False, indent=2))


def parser():
    result = argparse.ArgumentParser(description="Qwen21 Union 方案 B")
    result.add_argument("command", choices=("audit", "select", "cache", "smoke", "overfit", "train", "infer", "evaluate", "report", "status"))
    result.add_argument("--workspace", type=Path, required=True)
    result.add_argument("--project-root", type=Path, default=Path("/home/shangguanrz/project/pic-edit"))
    result.add_argument("--protocol", default="pilot_b_v1")
    result.add_argument("--name")
    result.add_argument("--run")
    result.add_argument("--conditions", default="train,val,test")
    result.add_argument("--supervision", default="train")
    result.add_argument("--limit", type=int)
    result.add_argument("--split", default="test", choices=("train", "val", "test", "overfit6"))
    result.add_argument("--arm", default="union_lora_joint", choices=("union_lora_joint", "union_lora_target"))
    result.add_argument("--arms", default="native,union_frozen,union_lora_joint,union_lora_target")
    result.add_argument("--seeds", default="42,43")
    result.add_argument("--steps", type=int, default=40)
    result.add_argument("--updates", type=int, default=512)
    result.add_argument("--joint-checkpoint", type=Path)
    result.add_argument("--target-checkpoint", type=Path)
    result.add_argument("--resume", type=Path)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    if args.limit is not None and args.limit < 1:
        raise ValueError("limit must be positive")
    if args.command in ("smoke", "overfit", "train", "infer") and not args.name:
        raise ValueError("this command requires a unique --name")
    if args.command == "select":
        from src.data.qwen21_union_dataset import build_pilot
        if args.protocol != "pilot_b_v1":
            raise ValueError("unknown protocol")
        print(json.dumps(build_pilot(args.project_root, args.workspace), ensure_ascii=False, indent=2))
    elif args.command == "status":
        print(json.dumps(summarize_progress(args.workspace), indent=2))
    else:
        globals()["command_" + args.command](args)
