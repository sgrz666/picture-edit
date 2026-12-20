"""Continuous single-GPU 4k SFT. A resume always writes a new run directory."""

import argparse
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import torch

from assets import BASE, MODEL, digest, require, read, rows, write
from engine import Engine, INIT_SHA, sample, to_device
from evaluate import Evaluation, compare
from gate import check_archive, frozen_versions
from review import board
from scripts.train.train_qwen21_native_full_v911_faceid_10k import NoteBalancedSampler
from src.pose_control.contact_hand_adapter.runtime import base_fingerprint
from torch.nn.attention import sdpa_kernel, SDPBackend

SEED = 42
ACCUMULATION = 4
STAGES = (500, 1000, 2000, 4000)
SCHEMA = "qwen21_single_static_faceid_v2_1"


def lr(step):
    return (
        1.0e-4 * step / 200
        if step <= 200
        else 1.0e-5 + 4.5e-5 * (1 + math.cos(math.pi * (step - 200) / 3800))
    )


def batches(data, start):
    sampler = NoteBalancedSampler(data, SEED)

    def get(i):
        return sample(data[sampler.sample_index(i)])

    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(get, start * ACCUMULATION)
        for i in range(start * ACCUMULATION, STAGES[-1] * ACCUMULATION):
            item = future.result()
            if i + 1 < STAGES[-1] * ACCUMULATION:
                future = pool.submit(get, i + 1)
            yield item


def checkpoint(root, engine, optimizer, step, signature):
    path = root / f"update_{step:05d}.pt"
    with path.open("xb") as f:
        torch.save(
            dict(
                schema=SCHEMA,
                step=step,
                signature=signature,
                model=engine.adapter.state_dict(),
                optimizer=optimizer.state_dict(),
            ),
            f,
        )
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(
        state["model"].keys() == engine.adapter.state_dict().keys()
        and all(torch.equal(state["model"][k], v.cpu()) for k, v in engine.adapter.state_dict().items()),
        "checkpoint readback",
    )
    ref = dict(path=str(path.resolve()), sha256=digest(path), step=step, signature=signature)
    write(path.with_suffix(".commit.json"), ref)
    return ref


def restore(commit, engine, signature, optimizer=None):
    ref = read(commit)
    require(ref["signature"] == signature and digest(ref["path"]) == ref["sha256"], commit)
    state = torch.load(ref["path"], map_location="cpu", weights_only=True)
    require(
        state["schema"] == SCHEMA and state["signature"] == signature and state["step"] == ref["step"],
        "wrong stage",
    )
    engine.adapter.load_state_dict(state["model"], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
    return state["step"]


def verify_base(root):
    # A completed, independent fingerprint of this exact pinned model can be
    # reused within the same experiment while all component files predate it.
    log = root / "logs/fingerprint.log"
    if (
        log.is_file()
        and log.read_text().strip() == BASE
        and all(f.stat().st_mtime_ns < log.stat().st_mtime_ns for f in MODEL.rglob("*") if f.is_file())
    ):
        return
    require(base_fingerprint(MODEL) == BASE, "Qwen SHA mismatch")


def sources():
    root = Path(__file__).resolve().parent
    import src.pose_control.faceid_v2.adapter as adapter
    import third_party.faceid_v2 as upstream

    paths = [
        *root.glob("*.py"),
        *Path(adapter.__file__).parent.glob("*.py"),
        *Path(upstream.__file__).parent.glob("*.py"),
    ]
    return {
        f"{p.parent.parent.name}/{p.parent.name}/{p.name}" if p.parent != root else p.name: digest(p)
        for p in paths
    }


def train_step(e, optimizer, stream, step):
    start = time.monotonic()
    optimizer.zero_grad(set_to_none=True)
    params = list(e.adapter.parameters())
    for group in optimizer.param_groups:
        group["lr"] = lr(step)
    log = []
    for micro in range(ACCUMULATION):
        d = to_device(next(stream), e.device)
        rng = torch.Generator(device=e.device).manual_seed(SEED + step * ACCUMULATION + micro)
        use_id = step > 500 and micro == 0
        sigma = (
            0.30
            if use_id
            else float(torch.randn(1, generator=rng, device=e.device).sigmoid().clamp(0.02, 0.98))
        )
        noise = torch.randn(
            d["pair"]["target_latent"].shape, dtype=torch.float32, device=e.device, generator=rng
        )
        fm, face, identity = e.objective(d, sigma, noise, use_id)
        loss = (fm + 0.5 * face) / ACCUMULATION
        metrics = dict(pair=d["key"], sigma=sigma, fm=fm.item(), face=face.item())
        if use_id:
            # One eligible microbatch per update, normalize ID over that one observation.
            metrics["id"] = identity.item()
            if step == 501 or step % 100 == 0:
                grad = torch.autograd.grad(0.1 * identity, params, retain_graph=True)
                metrics["id_norm"] = float(torch.stack([x.square().sum() for x in grad]).sum().sqrt())
                require(math.isfinite(metrics["id_norm"]) and metrics["id_norm"] > 0, "ID gradient lost")
                del grad
            loss = loss + 0.1 * identity
        require(torch.isfinite(loss).item(), metrics)
        loss.backward()
        log.append(metrics)
    norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
    require(norm > 0, "no gradient")
    optimizer.step()
    return dict(
        update=step,
        lr=lr(step),
        grad_norm=norm,
        micro=log,
        seconds=time.monotonic() - start,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
    )


def main(args):
    root, run = args.root.resolve(), args.out.resolve()
    check_archive(root)
    gate = read(root / "gate.json")
    require(
        gate["parent"] == BASE
        and gate["initialization"] == INIT_SHA
        and gate["archive"] == digest(root / "audit.json"),
        "gate mismatch",
    )
    use_math = gate["recompute_error"] >= 0.001
    require(
        gate["isolated_error"] < 0.001 and (not use_math or gate["math_error"] < 0.001),
        "recomputation gate failed",
    )
    if use_math:
        torch.backends.cudnn.deterministic = True
    verify_base(root)
    torch.manual_seed(SEED)
    require(torch.cuda.mem_get_info()[0] >= max(40, gate["peak_gib"] + 5) * 2**30, "insufficient free GPU")
    run.mkdir()
    e = Engine(root)
    e.install()
    signature = dict(
        schema=SCHEMA,
        base=BASE,
        init=INIT_SHA,
        gate=digest(root / "gate.json"),
        archive=gate["archive"],
        config=asdict(e.adapter.config),
        seed=SEED,
        batch=ACCUMULATION,
        steps=STAGES,
        warmup_fm=500,
        id_sigma=0.30,
        train_attention="math" if use_math else "default",
        validation_attention="default",
        weights=dict(global_fm=1.0, face_fm=0.5, source_id=0.1),
        code=sources(),
    )
    signature = json.loads(json.dumps(signature))
    optimizer = torch.optim.AdamW(e.adapter.parameters(), lr=lr(1), weight_decay=0.01)
    frozen = frozen_versions(e)
    require(frozen and len(frozen) == gate["frozen"], "frozen parameter count")
    start = 0
    candidates = []
    if args.resume:
        start = restore(args.resume, e, signature, optimizer)
        for s in STAGES:
            if s < start:
                entry = read(args.resume.parent / f"validation_{s}.json")
                candidates.append(entry)
                write(run / f"validation_{s}.json", entry)
    write(
        run / "run.json",
        dict(
            signature=signature,
            resume=read(args.resume) if args.resume else None,
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
        ),
    )
    print("TRAIN", run, start, flush=True)
    stream = batches(rows("train_full"), start)
    evaluator = None
    val_folder = run / "验证集"
    baseline = None
    with (run / "training.jsonl").open("x", buffering=1) as f:
        for step in range(start, STAGES[-1] + 1):
            if step > start:
                with sdpa_kernel([SDPBackend.MATH]) if use_math else nullcontext():
                    record = train_step(e, optimizer, stream, step)
                f.write(json.dumps(record, allow_nan=False) + "\n")
                if step <= 3 or step % 10 == 0 or step == 501:
                    print(
                        "update", step, record["seconds"], record["grad_norm"], record["micro"][0], flush=True
                    )
            if step == 0 or (step % 250 and step not in STAGES):
                continue
            require(frozen_versions(e) == frozen, "frozen weight changed")
            ref = checkpoint(run, e, optimizer, step, signature)
            if step not in STAGES:
                continue
            e.adapter.eval()
            if evaluator is None:
                evaluator = Evaluation()
                refs = evaluator.prepare(e, "val_40", val_folder)
                baseline = evaluator.measure(e, refs, val_folder, "原生Qwen", 0.0)
            metrics = evaluator.measure(e, refs, val_folder, f"静态身份第{step}步", 1.0)
            entry = dict(checkpoint=ref, score=metrics["score"], comparison=compare(baseline, metrics))
            write(run / f"validation_{step}.json", entry)
            print("validation", step, entry["score"], entry["comparison"], flush=True)
            candidates.append(entry)
            e.adapter.train()
    require(len(candidates) == len(STAGES), "missing validation")
    board(val_folder)
    best = max(candidates, key=lambda x: (x["score"], -x["checkpoint"]["step"]))
    write(run / "selected.json", best)
    ref = best["checkpoint"]
    restore(Path(ref["path"]).with_suffix(".commit.json"), e, signature)
    e.adapter.eval()
    test = run / "测试集"
    refs = evaluator.prepare(e, "test_64", test)
    native = evaluator.measure(e, refs, test, "原生Qwen", 0.0)
    repeat = evaluator.measure(e, refs, test, "原生Qwen复跑", 0.0)
    final = evaluator.measure(e, refs, test, "验证集最高身份分", 1.0)
    board(test)
    require(frozen_versions(e) == frozen, "frozen state changed")
    report = dict(
        selected=ref,
        last=candidates[-1]["checkpoint"],
        test=compare(native, final),
        baseline_drift=compare(native, repeat),
        native=native["score"],
        score=final["score"],
    )
    write(run / "complete.json", report)
    print("COMPLETE", report["test"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--resume", type=Path, help="Path to a verified *.commit.json")
    main(parser.parse_args())
