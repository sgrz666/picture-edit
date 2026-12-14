"""Offline preparation, validation and paired render plan."""

from pathlib import Path
import torch
from ..config import load_config, sha256_json
from ..spatial_rl import _selected_groups, _write_json
from .bank import compile_bank, validate, load_banks
from .captioner import request, Precomputed, local_captioner


def register(sub):
    for name in ("prepare-prompt-bank", "validate-prompt-bank", "prompt-exploration-eval"):
        p = sub.add_parser(name)
        p.set_defaults(func=run)
        p.add_argument("--manifest", type=Path, action="append", required=True)
        p.add_argument("--group-id", action="append", required=True)
        p.add_argument("--evidence-mode", choices=("deployment-compatible", "oracle-reference"))
        if name == "prepare-prompt-bank":
            p.add_argument("--descriptions", type=Path)
            p.add_argument(
                "--backend", choices=("precomputed", "qwen-vl", "molmo3", "requests"), default="precomputed"
            )
            p.add_argument("--model-path", type=Path)
            p.add_argument("--revision")
        else:
            p.add_argument("--prompt-bank", type=Path, required=True)
        if name != "validate-prompt-bank":
            p.add_argument("--output", type=Path, required=True)
        if name == "prompt-exploration-eval":
            p.add_argument("--seeds", type=int, nargs=4, required=True)
            p.add_argument("--render", action="store_true")
            p.add_argument("--init-lora", type=Path)
            p.add_argument("--init-sha")
            p.add_argument("--device", default="cuda:0")


def prepare(args, selected, mode):
    from .grounding import verify_sources

    requests = {g["group_id"]: request(g, mode) for g, _, _ in selected}
    for group, root, _ in selected:
        verify_sources(group, root)
    if args.backend == "requests":
        _write_json(
            args.output, {k: dict(request=req, request_sha256=sha256_json(req)) for k, req in requests.items()}
        )
        return
    if args.backend == "precomputed":
        if not args.descriptions:
            raise ValueError("Precomputed mode requires --descriptions")
        captioner = Precomputed(args.descriptions)
    else:
        if not args.model_path or not args.revision:
            raise ValueError("Pin a local model directory and revision")
        assets = {
            digest: root / g[role]["path"]
            for g, root, _ in selected
            for role, digest in requests[g["group_id"]]["images"].items()
        }
        captioner = local_captioner(args.model_path, args.revision, args.backend, assets)
    banks = {}
    for group, root, _ in selected:
        key = group["group_id"]
        record = captioner.describe(requests[key])
        banks[key] = compile_bank(group, mode, record, root=root)
        validate(banks[key], group, mode, root=root)
    _write_json(args.output, banks)


def plan(selected, banks, seeds):
    if len(set(seeds)) != 4 or any(not 0 <= s < 2**64 for s in seeds):
        raise ValueError("Use four distinct seeds")
    return [
        dict(
            group_id=g["group_id"],
            manifest_sha256=sha,
            seed=seed,
            prompt_id=pid,
            prompt_bank_sha256=banks[g["group_id"]]["sha256"],
            prompt=banks[g["group_id"]]["prompts"][pid],
        )
        for g, _, sha in selected
        for seed in seeds
        for pid in ("P0", "P1", "P2", "P3")
    ]


@torch.no_grad()
def evaluate(args, cfg, selected, banks):
    from ..evaluation import _pinned_lora, _open_arm
    from ..single_sample import render_fixed, _save_fixed
    from ..catalog import load_target_canvas

    rows = plan(selected, banks, args.seeds)
    if args.render and not (args.init_lora and args.init_sha):
        raise ValueError("Rendering requires a SHA-pinned LoRA")
    args.output.mkdir(parents=True, exist_ok=False)
    _write_json(
        args.output / "plan.json",
        dict(
            rows=rows,
            steps=cfg.rl.eval_steps,
            init_sha=args.init_sha,
            base=cfg.base_manifest_sha256,
            evidence_mode=cfg.prompt_exploration.evidence_mode,
        ),
    )
    if not args.render:
        return
    pin = _pinned_lora(args.init_lora, args.init_sha, arm="paired", base_sha=cfg.base_manifest_sha256)
    pipe, base, policy, _ = _open_arm(cfg, pin, device=args.device)
    lookup = {g["group_id"]: (g, root) for g, root, _ in selected}
    noises = {}
    for row in rows:
        key = row["group_id"]
        group, root = lookup[key]
        image, trace = render_fixed(
            pipe,
            root,
            dict(group, prompt=row["prompt"]["text"]),
            tuple(group["hw"]),
            seed=row["seed"],
            steps=cfg.rl.eval_steps,
            base_sha=base,
            policy=policy,
        )
        if noises.setdefault((key, row["seed"]), trace["initial_noise_sha256"]) != trace["initial_noise_sha256"]:
            raise ValueError("Paired initial noise differs")
        dest = args.output / key / str(row["seed"])
        dest.mkdir(parents=True, exist_ok=True)
        row["result"] = _save_fixed(
            dest / (row["prompt_id"] + ".png"),
            image,
            trace,
            policy,
            target_canvas=load_target_canvas(group) if group.get("canvas") else None,
        )
    _write_json(args.output / "results.json", dict(rows=rows, policy=policy))


def run(args):
    cfg = load_config(args.config)
    settings = cfg.prompt_exploration
    if args.evidence_mode:
        settings.evidence_mode = args.evidence_mode
    selected = _selected_groups(args.manifest, args.group_id, cfg)
    if args.command == "prepare-prompt-bank":
        if args.output.exists():
            raise FileExistsError(args.output)
        try:
            prepare(args, selected, settings.evidence_mode)
        except Exception as exc:
            failure = args.output.with_suffix(args.output.suffix + ".failure.json")
            if not failure.exists():
                _write_json(
                    failure,
                    dict(
                        error=type(exc).__name__,
                        reason=str(exc) if isinstance(exc, ValueError) else "caption preparation failed",
                    ),
                )
            raise
    else:
        settings.prompt_bank_path = str(args.prompt_bank)
        banks = load_banks(selected, settings)
        if args.command == "prompt-exploration-eval":
            evaluate(args, cfg, selected, banks)
        else:
            print({k: v["sha256"] for k, v in banks.items()})
    return 0
