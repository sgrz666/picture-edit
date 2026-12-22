"""Before training: native parity and two isolated ID gradients on a real pair."""

import json
from pathlib import Path
import sys
import torch
import numpy as np

from assets import BASE, PINS, digest, read, require, rows, verify_pins, write
from engine import Engine, INIT_SHA, sample, to_device


def frozen_versions(engine):
    return [
        (id(p), p._version)
        for net in (engine.model, engine.vae, engine.arc)
        for p in net.parameters()
        if not p.requires_grad and p.grad is None
    ]


def check_archive(root):
    verify_pins()
    report = read(root / "audit.json")
    require(report["pins"] == {str(k): v for k, v in PINS.items()}, "archive lock mismatch")
    for name, size in (("train_full", len(rows("train_full"))), ("val_40", 40), ("test_64", 64)):
        group = report["splits"][name]
        require(
            size > 0 and group["pairs"] == size
            and all(group["coverage"].get(k) == size for k in ("source_rgb", "target_rgb", "sdpose")),
            name,
        )


def id_grad(engine, item, noise):
    engine.adapter.zero_grad(set_to_none=True)
    global_fm, face_fm, identity = engine.objective(item, 0.30, noise, True)
    require(identity.requires_grad, "ID loss detached")
    identity.backward()
    grads = {}
    for name, p in engine.adapter.named_parameters():
        require(p.grad is not None, name)
        group = name.split(".")[0] if not name.endswith(".up.weight") else "output"
        grads[group] = grads.get(group, 0.0) + p.grad.square().sum()
    info = dict(
        loss=float(identity.detach()),
        fm=float(global_fm.detach()),
        face=float(face_fm.detach()),
        norms={k: float(v.sqrt()) for k, v in grads.items()},
    )
    print(json.dumps(info, allow_nan=False), flush=True)
    return info


def flat(e):
    return torch.cat([p.grad.flatten() for p in e.adapter.parameters()])


def checkpoint_probe(e, d, noise):
    """Isolate the Qwen VJP from grid_sample / VAE backward and fused SDPA."""
    from torch.nn.attention import sdpa_kernel, SDPBackend

    target = d["pair"]["target_latent"].float()
    mixed = 0.7 * target + 0.30 * noise
    x = mixed.to(d["pair"]["prompt_embeds"].dtype)
    cotangent = None
    grads = []
    velocities = []
    with sdpa_kernel([SDPBackend.MATH]):
        for checked in (True, False):
            if checked:
                e.model.enable_gradient_checkpointing(gradient_checkpointing_func=e.writer.checkpoint)
            else:
                e.model.disable_gradient_checkpointing()
            e.adapter.zero_grad(set_to_none=True)
            v = e.predict(d, x, 0.30, e.writes(d)).float()
            velocities.append(v.detach())
            if cotangent is None:
                loss = e.id_loss(d, mixed - 0.30 * v)
                cotangent = torch.autograd.grad(loss, v)[0].detach()
            v.backward(cotangent)
            grads.append(flat(e))
    require(torch.equal(*velocities), "unfused Qwen velocity mismatch")
    err = float((grads[0] - grads[1]).norm() / grads[0].norm())
    print("fixed ID cotangent / math SDPA", err, flush=True)
    require(err < 0.001, "isolated checkpoint gradient mismatch")
    return err


def gate(root, dest):
    check_archive(root)
    torch.manual_seed(42)
    require(torch.cuda.mem_get_info()[0] >= 40 * 2**30, "free GPU memory below 40 GiB")
    d = to_device(sample(rows("train_full")[0]), "cuda")
    e = Engine(root)
    require(not any(p.requires_grad for net in (e.model, e.vae, e.arc) for p in net.parameters()), "unfrozen")
    versions = frozen_versions(e)
    print("models loaded", d["key"], flush=True)
    trace = []
    base = e.generate(d, 0.0, trace=trace)
    e.install()
    parity = {}
    for name, gain in [("off", 0.0), ("zero_init", 1.0)]:
        other = []
        image = e.generate(d, gain, trace=other)
        parity[name] = dict(
            steps=sum(torch.equal(x, y) for x, y in zip(trace, other)),
            pixel_max=int(np.abs(np.asarray(base, int) - np.asarray(image, int)).max()),
        )
        print(name, parity[name], flush=True)
        require(parity[name] == dict(steps=40, pixel_max=0), "parity failed")
    noise = torch.randn_like(d["pair"]["target_latent"], dtype=torch.float32)
    first = id_grad(e, d, noise)
    require(first["norms"]["output"] > 0 and first["norms"]["fusion"] == 0, "zero head gate")
    torch.optim.AdamW(e.adapter.parameters(), lr=1.0e-4, weight_decay=0.0).step()
    second = id_grad(e, d, noise)
    require(all(v > 0 for v in second["norms"].values()), "missing upstream ID gradient")
    checked = flat(e)
    id_grad(e, d, noise)
    repeat_error = float((checked - flat(e)).norm() / checked.norm())
    e.model.disable_gradient_checkpointing()
    plain = id_grad(e, d, noise)
    actual = flat(e)
    grad_error = float((actual - checked).norm() / checked.norm())
    print("same path vs switched", repeat_error, grad_error, flush=True)
    isolated = checkpoint_probe(e, d, noise)
    if grad_error >= 0.001:
        from torch.nn.attention import sdpa_kernel, SDPBackend

        with sdpa_kernel([SDPBackend.MATH]):
            torch.backends.cudnn.deterministic = True
            e.model.enable_gradient_checkpointing(gradient_checkpointing_func=e.writer.checkpoint)
            id_grad(e, d, noise)
            ref = flat(e)
            e.model.disable_gradient_checkpointing()
            id_grad(e, d, noise)
            math_error = float((ref - flat(e)).norm() / ref.norm())
        print("full ID path math SDPA", math_error, flush=True)
        require(math_error < 0.001, f"math checkpoint gradient mismatch {math_error}")
    else:
        math_error = None
    with torch.no_grad():
        w = e.writes(d)
        x = noise.to(d["pair"]["prompt_embeds"].dtype)
        e.predict(d, x, 0.3, w)
        e.predict(d, -x, 0.3, e.writes(d))
        repeat = e.writes(d)
        alternate = e.writes(dict(d, identity=-d["identity"]))
        require(all(torch.equal(a, b) for a, b in zip(w.deltas, repeat.deltas)), "unstable static writes")
        require(
            any(not torch.equal(a, b) for a, b in zip(w.deltas, alternate.deltas)), "no identity response"
        )
    require(versions and frozen_versions(e) == versions, "frozen parameter mutation")
    result = dict(
        parent=BASE,
        initialization=INIT_SHA,
        pair=d["key"],
        parity=parity,
        gradients=[first, second, plain],
        recompute_error=grad_error,
        repeat_error=repeat_error,
        isolated_error=isolated,
        math_error=math_error,
        frozen=len(versions),
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        archive=digest(root / "audit.json"),
    )
    write(dest, result)
    print("PASS", result, flush=True)


if __name__ == "__main__":
    gate(Path(sys.argv[1]), Path(sys.argv[2]))
