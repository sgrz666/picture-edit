#!/usr/bin/env python3
"""Train only the independent Contact Hand Adapter from immutable source/target pairs."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def check_wrist_coverage(eligible, total, minimum):
    if total < 1 or not 0 <= minimum <= 1:
        raise ValueError("Wrist coverage requires a nonempty train split and threshold in [0,1]")
    ratio = eligible / total
    if ratio + 1e-12 < minimum:
        raise ValueError(f"wrist coverage {ratio:.4f} is below required {minimum:.4f}")
    return ratio


def feature_cache_metadata(pair, *, base_sha, code_sha, transformer_sha, pipeline_sha, dtype, device):
    """Bind a cached encoding to the current pair, never to a sampler loop variable."""
    if pair.cache_binding is None:
        raise ValueError("Every cached training pair must retain its manifest cache binding")
    target_sha, context_sha, synthetic_seed = pair.cache_binding
    return dict(base_sha=base_sha, source_hashes=pair.source_hashes, context_sha=context_sha,
                target_sha=target_sha, prompt=pair.prompt, canvas_sha=pair.condition.canvas.fingerprint(),
                synthetic_seed=synthetic_seed, code_sha=code_sha, transformer_sha=transformer_sha,
                pipeline_sha=pipeline_sha, dtype=dtype, device=device)


def parse_region_weights(options):
    allowed = {"contact", "hand", "wrist", "other"}
    weights = {}
    for option in options:
        name, separator, raw = option.partition("=")
        if not separator or name not in allowed or name in weights:
            raise ValueError(f"Expected a unique region weight NAME=VALUE, got {option!r}")
        try:
            value = float(raw)
        except ValueError as error:
            raise ValueError(f"Region {name} requires a numeric weight") from error
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid region weight for {name}")
        weights[name] = value
    return weights


def _sample_sigma(rng, fixed=None):
    import torch

    if fixed is None:
        return torch.rand(1, generator=rng).clamp(.001, .999)
    if not math.isfinite(fixed) or not .001 <= fixed <= .999:
        raise ValueError("Fixed sigma must be finite and in [0.001, 0.999]")
    return torch.tensor([fixed], dtype=torch.float32)


def epoch_pair_indices(size, first_item, item_count, seed):
    """Shuffle each complete epoch and resume at an absolute microbatch offset."""
    if size < 1 or min(first_item, item_count) < 0:
        raise ValueError("An epoch sampler needs nonempty data and nonnegative offsets")
    stop = first_item + item_count
    for epoch in range(first_item // size, (stop + size - 1) // size):
        order = list(range(size))
        random.Random(seed + epoch).shuffle(order)
        epoch_start = epoch * size
        yield from order[max(0, first_item - epoch_start):min(size, stop - epoch_start)]


def _gradient_norms(adapter):
    import torch

    norms = {}
    for name, module in adapter.named_children():
        squares = [parameter.grad.detach().float().square().sum()
                   for parameter in module.parameters() if parameter.grad is not None]
        norms[name] = float(torch.stack(squares).sum().sqrt().item()) if squares else 0.
    return norms


def _diagnostic_summary(rows):
    import torch

    if not rows:
        return {"calls": 0, "layers": {}}
    layers = {}
    for layer in sorted({row["layer"] for row in rows}):
        selected = [row for row in rows if row["layer"] == layer]
        gates = torch.tensor([row["gate_means"] for row in selected], dtype=torch.float32)
        layers[str(layer)] = {
            "calls": len(selected), "gate_means": gates.mean(0).tolist(),
            "injection": sum(row["injection"] for row in selected) / len(selected),
            "residual_rms": sum(row["residual_rms"] for row in selected) / len(selected),
        }
    sigmas = [row["sigma"] for row in rows]
    return {"calls": len(rows), "sigma_mean": sum(sigmas) / len(sigmas),
            "sigma_min": min(sigmas), "sigma_max": max(sigmas), "layers": layers}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--check-data", action="store_true", help="Verify the manifest, images and hand geometry on CPU")
    parser.add_argument("--model", type=Path, help="Local Qwen-Image-2.1 directory")
    parser.add_argument("--base-sha", help="Use a previously audited aggregate Qwen SHA256 without rehashing every shard")
    parser.add_argument("--out", type=Path, help="New independent Adapter checkpoint")
    restart = parser.add_mutually_exclusive_group()
    restart.add_argument("--resume", type=Path, help="Resume the same training signature and optimizer")
    restart.add_argument("--init-adapter", type=Path, help="Warm-start a new stage with a fresh optimizer")
    parser.add_argument("--updates", type=int, default=100, help="Final optimizer update")
    parser.add_argument("--save-every", type=int, default=100, help="Write immutable intermediate checkpoints every N updates")
    parser.add_argument("--accumulate", type=int, default=8)
    parser.add_argument("--sample-order", choices=("random", "epoch"), default="random",
                        help="Shuffle once per epoch for full coverage instead of drawing with replacement")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--local-size", type=int, default=512)
    parser.add_argument("--local-fraction", type=float, help="Fraction of samples drawn from local rows")
    parser.add_argument("--local-context-weights", type=float, nargs=3, metavar=("SOURCE", "COARSE", "SYNTHETIC"),
                        help="Relative weights for the three context kinds when sampling local training rows")
    parser.add_argument("--person-swap-probability", type=float, default=.5,
                        help="Probability of exchanging whole A/B actors on an eligible training row (default: 0.5)")
    parser.add_argument("--surface-tokens", type=int, choices=(32, 64), default=64)
    parser.add_argument("--injection-layers", type=int, choices=(8, 16), default=8)
    parser.add_argument("--contact-level", choices=("hand", "part", "surface"), default="surface")
    parser.add_argument("--image-feedback", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--hand-lora-rank", type=int, default=0)
    parser.add_argument("--residual-mode", choices=("compressed", "low_rank", "direct"), default="compressed")
    parser.add_argument("--spatial-mode", choices=("instance", "average"), default="instance")
    parser.add_argument("--gate-mode", choices=("typed", "uniform"), default="typed")
    parser.add_argument("--appearance-mode", choices=("part", "global", "off"), default="part")
    parser.add_argument("--appearance-dino", action=argparse.BooleanOptionalAction, default=True,
                        help="Use cached SHA-bound source DINO features when present")
    parser.add_argument("--support-mode", choices=("v3", "raw", "sqrt", "max"), default="v3",
                        help="Hand support enhancement; v3 preserves the original checkpoint behavior")
    parser.add_argument("--injection-mask-mode", choices=("routing", "independent"), default="routing",
                        help="Keep typed injection strength separate from the routing softmax denominator")
    parser.add_argument("--contact-receiver-embedding", action=argparse.BooleanOptionalAction, default=False,
                        help="Give every contact token an explicit receiver hand-slot embedding")
    parser.add_argument("--gate-type-bypass", action=argparse.BooleanOptionalAction, default=False,
                        help="Add a zero-initialized feature bypass to each typed gate")
    parser.add_argument("--hand-prior", type=Path, help="Pinned frozen official hand LoRA checkpoint")
    parser.add_argument("--hand-prior-sha", help="Expected SHA256 of the official hand prior")
    parser.add_argument("--hand-prior-strength", type=float, help="Frozen prior gain (default: 1 when supplied)")
    parser.add_argument("--rgb-evaluator", type=Path, help="Frozen TorchScript taking [1,3,H,W] and returning named heads")
    parser.add_argument("--rgb-evaluator-sha", help="Expected SHA256 of the frozen TorchScript evaluator")
    parser.add_argument("--rgb-feature-model", type=Path, help="Local frozen DINO ViT directory for target perceptual loss")
    parser.add_argument("--rgb-feature-sha", help="Expected aggregate DINO model/config/processor SHA256")
    parser.add_argument("--objective-weight", action="append", default=[], metavar="NAME=VALUE",
                        help="Repeat for flow, joint, pose_2d, pose_3d, part, anatomy, contact, occlusion, collision, appearance, perceptual")
    parser.add_argument("--region-weight", action="append", default=[], metavar="NAME=VALUE",
                        help="Override Region FM weights: contact, hand, wrist, other")
    parser.add_argument("--min-wrist-coverage", type=float, default=0.,
                        help="Minimum fraction of train rows with nonempty tokenized wrist supervision")
    parser.add_argument("--rgb-weight", type=float, help="Legacy common weight for named V2.1 RGB labels")
    parser.add_argument("--rgb-sigma-max", type=float, default=.35)
    parser.add_argument("--fixed-sigma", type=float, help="Optional fixed flow sigma for deterministic preflight")
    parser.add_argument("--feature-cache-dir", type=Path, help="Optional SHA-bound frozen VLM/VAE feature cache")
    parser.add_argument("--raster-device", help="Device for hand supervision rasterization, e.g. cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if (args.base_sha is not None and (len(args.base_sha) != 64
            or any(char not in "0123456789abcdef" for char in args.base_sha))):
        parser.error("--base-sha must be a lowercase SHA256")
    if (min(args.updates, args.accumulate, args.save_every) < 1 or not math.isfinite(args.lr) or args.lr <= 0
            or not 0 < args.rgb_sigma_max <= 1
            or (args.fixed_sigma is not None and not .001 <= args.fixed_sigma <= .999)
            or (args.rgb_weight is not None and (not math.isfinite(args.rgb_weight) or args.rgb_weight <= 0))
            or (args.local_fraction is not None and not 0 <= args.local_fraction <= 1)
            or not 0 <= args.min_wrist_coverage <= 1
            or not 0 <= args.person_swap_probability <= 1):
        parser.error("Invalid training updates, learning rate, local fraction, person swap probability or RGB settings")
    if not args.check_data and (args.model is None or args.out is None):
        parser.error("Training requires --model and --out")
    if args.sample_order == "epoch" and (args.local_fraction is not None or args.local_context_weights is not None):
        parser.error("Epoch order uses every row and cannot impose global/local sampling quotas")
    if args.hand_prior_strength is None:
        args.hand_prior_strength = 1. if args.hand_prior is not None else 0.
    if (bool(args.hand_prior) != bool(args.hand_prior_sha) or not math.isfinite(args.hand_prior_strength)
            or args.hand_prior_strength < 0 or (args.hand_prior is None and args.hand_prior_strength)):
        parser.error("A frozen hand prior requires --hand-prior, --hand-prior-sha and a nonnegative strength")
    if (args.rgb_evaluator_sha and args.rgb_evaluator is None) or (args.rgb_weight is not None and
            (args.rgb_evaluator is None or args.objective_weight)):
        parser.error("--rgb-weight and --rgb-evaluator-sha require an evaluator; use --objective-weight for per-head weights")

    import torch
    from src.pose_control.contact_hand_adapter.objectives import LEGACY_RGB_OBJECTIVES, RGB_OBJECTIVES, objective_weights
    from src.pose_control.contact_hand_adapter.training import (
        LOCAL_CONTEXT_KINDS, LocalContextMixture, load_manifest, load_training_pair, token_regions,
        training_output_data,
    )
    from src.pose_edit.common import sha256_file

    try:
        weights = {name: weight for name, weight in objective_weights(args.objective_weight).items() if weight > 0}
    except ValueError as error:
        parser.error(str(error))
    try:
        args.region_weights = parse_region_weights(args.region_weight)
    except ValueError as error:
        parser.error(str(error))
    legacy_rgb = args.rgb_evaluator is not None and not args.objective_weight
    candidate_aux = LEGACY_RGB_OBJECTIVES if legacy_rgb else tuple(name for name in weights if name != "flow")
    if candidate_aux and args.rgb_sigma_max < .001:
        parser.error("Output objectives require --rgb-sigma-max >= 0.001 (minimum sampled sigma)")
    if bool(args.rgb_evaluator) != any(name in RGB_OBJECTIVES for name in candidate_aux):
        parser.error("Enabled evaluator heads require --rgb-evaluator; provide its named positive objective weights")
    if args.rgb_evaluator is not None:
        evaluator_sha = sha256_file(args.rgb_evaluator)
        if args.rgb_evaluator_sha is not None and args.rgb_evaluator_sha != evaluator_sha:
            parser.error("Frozen RGB evaluator SHA256 differs from --rgb-evaluator-sha")
        args.rgb_evaluator_sha = evaluator_sha
    if args.hand_prior is not None and sha256_file(args.hand_prior) != args.hand_prior_sha:
        parser.error("Frozen hand prior SHA256 differs from --hand-prior-sha")
    perceptual = "perceptual" in weights
    if bool(args.rgb_feature_model) != perceptual or bool(args.rgb_feature_sha) != perceptual:
        parser.error("Enable perceptual with --rgb-feature-model and --rgb-feature-sha together")
    if perceptual:
        from src.pose_control.contact_hand_adapter.appearance import dino_model_fingerprint

        if dino_model_fingerprint(args.rgb_feature_model) != args.rgb_feature_sha:
            parser.error("Local DINO feature model SHA256 differs from --rgb-feature-sha")

    records = load_manifest(args.manifest)
    train_rows = [row for row in records if row["split"] == "train"]
    local_rows = [row for row in train_rows if row["mode"] == "local"]
    global_rows = [row for row in train_rows if row["mode"] == "global"]
    if (args.local_fraction is not None and ((args.local_fraction > 0 and not local_rows)
                                             or (args.local_fraction < 1 and not global_rows))):
        parser.error("Training manifest lacks the requested global/local sample pools")
    try:
        mixture = LocalContextMixture(local_rows, args.local_context_weights) if args.local_context_weights else None
    except ValueError as error:
        parser.error(str(error))
    check_rng = torch.Generator().manual_seed(args.seed)
    swap_counts = Counter()
    eligible_counts = Counter()
    appearance_model_shas = set()
    wrist_counts = Counter()
    selected_kinds = {kind for kind, weight in zip(LOCAL_CONTEXT_KINDS, args.local_context_weights or ()) if weight > 0}
    for index, record in enumerate(records, 1):
        swap_people = record["split"] == "train" and args.person_swap_probability > 0
        pair = load_training_pair(record, local_size=args.local_size, swap_people=swap_people, rng=check_rng,
                                  raster_device=args.raster_device)
        if record["split"] == "train":
            wrist_counts["total"] += 1
            wrist_masks = token_regions(pair.condition.canvas, pair.regions, "cpu")
            wrist_counts["eligible"] += int(wrist_masks["wrist"].any())
        if args.appearance_dino and pair.condition.appearance_dino_model_sha is not None:
            appearance_model_shas.add(pair.condition.appearance_dino_model_sha)
        is_local = record["mode"] == "local"
        if (candidate_aux and record["split"] == "train"
                and ((is_local and args.local_fraction != 0 and (mixture is None or record["context_kind"] in selected_kinds))
                     or (not is_local and args.local_fraction != 1))):
            active, _, _ = training_output_data(pair, candidate_aux)
            eligible_counts.update(active)
        if swap_people:
            swap_counts[pair.person_swap_status] += 1
        if args.raster_device is not None and (index % 500 == 0 or index == len(records)):
            print(f"preflight={index}/{len(records)} raster_device={args.raster_device}", flush=True)
    if len(appearance_model_shas) > 1:
        parser.error("One stage must use a single frozen appearance DINO model SHA256")
    args.appearance_dino_model_sha = next(iter(appearance_model_shas), None)
    args.wrist_coverage = check_wrist_coverage(wrist_counts["eligible"], wrist_counts["total"],
                                               args.min_wrist_coverage)
    if legacy_rgb:
        weights.update({name: args.rgb_weight or .1 for name in LEGACY_RGB_OBJECTIVES if eligible_counts[name]})
        if len(weights) == 1:
            parser.error("Output-side RGB supervision requires eligible legacy training labels")
    missing = [name for name in weights if name != "flow" and not eligible_counts[name]]
    if missing:
        parser.error(f"No qualified reachable training rows for {', '.join(missing)}")
    args.objective_weights = dict(sorted(weights.items()))
    counts = Counter((row["split"], row["mode"]) for row in records)
    print(json.dumps({f"{split}/{mode}": count for (split, mode), count in sorted(counts.items())}), flush=True)
    context_counts = Counter(row["context_kind"] for row in local_rows)
    print(f"local_context_rows={dict(context_counts)} person_swap_rows={dict(swap_counts)}", file=sys.stderr, flush=True)
    print(f"objective_weights={weights} objective_eligible_rows={dict(eligible_counts)} "
          f"wrist_coverage={args.wrist_coverage:.4f} wrist_rows={dict(wrist_counts)} "
          f"appearance_dino_model_sha={args.appearance_dino_model_sha}", file=sys.stderr, flush=True)
    if args.check_data:
        return
    if args.out.exists():
        raise FileExistsError(args.out)
    _train(args, train_rows, mixture)


def _train(args, records, mixture):
    import torch
    from diffusers import QwenImage21Pipeline
    from diffusers.models.transformers import transformer_qwenimage21
    from diffusers.pipelines.qwenimage21 import pipeline_qwenimage21

    from src.pose_control.contact_hand_adapter import AdapterConfig, ContactHandAdapter, install_hand_adapter
    from src.pose_control.contact_hand_adapter.runtime import base_fingerprint, initialize_adapter, load_adapter, save_adapter
    from src.pose_control.contact_hand_adapter import training
    from src.pose_control.contact_hand_adapter.objectives import (
        check_output_gradients, image_output_supervision, load_perceptual_features, output_supervision,
    )
    from src.pose_control.contact_hand_adapter.training import (
        REGION_WEIGHTS, FlowBatch, decode_clean_latent, encode_pair, feature_cache_key, load_feature_batch,
        load_training_pair, predict_flow, region_flow_objective, save_feature_batch,
        token_regions, training_output_data,
    )
    from src.pose_edit.common import sha256_file

    pools = {mode: [row for row in records if row["mode"] == mode] for mode in ("global", "local")}
    if not records or (args.local_fraction is not None and
                       ((args.local_fraction > 0 and not pools["local"]) or
                        (args.local_fraction < 1 and not pools["global"]))):
        raise ValueError("Training manifest lacks the requested global/local sample pools")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    args.region_weights = {**REGION_WEIGHTS, **args.region_weights}
    base_sha = args.base_sha or base_fingerprint(args.model)
    prior = None
    if args.hand_prior is not None:
        from src.pose_control.contact_hand_adapter.prior import load_hand_prior

        prior = load_hand_prior(args.hand_prior, sha256=args.hand_prior_sha).eval().requires_grad_(False)
    package = Path(training.__file__).parent
    runtime_sources = ("appearance", "augmentation", "conditions", "geometry", "integration", "model",
                       "objectives", "prior", "routing", "runtime", "training")
    source_hashes = {name: sha256_file(package / f"{name}.py") for name in runtime_sources}
    signature = dict(manifest_sha=sha256_file(args.manifest), seed=args.seed, accumulate=args.accumulate,
                     local_size=args.local_size, local_fraction=args.local_fraction, lr=args.lr,
                     local_context_weights=args.local_context_weights, person_swap_probability=args.person_swap_probability,
                     objective_weights=args.objective_weights, region_weights=args.region_weights,
                     min_wrist_coverage=args.min_wrist_coverage, wrist_coverage=args.wrist_coverage,
                     rgb_evaluator_sha=args.rgb_evaluator_sha,
                     rgb_feature_sha=args.rgb_feature_sha, rgb_sigma_max=args.rgb_sigma_max, fixed_sigma=args.fixed_sigma,
                     dtype=str(dtype),
                     appearance_dino_model_sha=args.appearance_dino_model_sha,
                     hand_prior=None if prior is None else prior.provenance(), hand_prior_strength=args.hand_prior_strength,
                     adapter_code_sha=source_hashes, train_entry_sha=sha256_file(__file__), torch_version=str(torch.__version__),
                     qwen_transformer_sha=sha256_file(transformer_qwenimage21.__file__),
                     qwen_pipeline_sha=sha256_file(pipeline_qwenimage21.__file__))
    print(f"Qwen {args.model.resolve()} SHA256={base_sha}", flush=True)
    cache_root = None if args.feature_cache_dir is None else Path(args.feature_cache_dir).resolve()
    if cache_root is not None:
        cache_root.mkdir(parents=True, exist_ok=True)
    cache_counts = Counter()
    cache_code_sha = source_hashes["training"] + ":" + sha256_file(package / "runtime.py")
    torch.manual_seed(args.seed)
    config = AdapterConfig(architecture_version=3, surface_tokens=args.surface_tokens, image_feedback=args.image_feedback,
                           contact_level=args.contact_level, hand_lora_rank=args.hand_lora_rank,
                           residual_mode=args.residual_mode, spatial_mode=args.spatial_mode, gate_mode=args.gate_mode,
                           appearance_mode=args.appearance_mode, appearance_dino=args.appearance_dino,
                           support_mode=args.support_mode, injection_mask_mode=args.injection_mask_mode,
                           contact_receiver_embedding=args.contact_receiver_embedding,
                           gate_type_bypass=args.gate_type_bypass,
                           layers=tuple(range(32 // args.injection_layers - 1, 32, 32 // args.injection_layers)))
    signature["adapter_config"] = asdict(config)
    if args.sample_order == "epoch":
        signature["sample_order"] = args.sample_order
    if args.raster_device is not None:
        signature["raster_device"] = args.raster_device
    step, saved = 0, None
    parent_path = args.resume or args.init_adapter
    parent_sha = sha256_file(parent_path) if parent_path else None
    if args.resume:
        adapter, record = load_adapter(args.resume, base_sha=base_sha)
        step, saved = record["step"], record["training"]
        if saved is None or saved["signature"] != signature or step >= args.updates or adapter.config != config:
            raise ValueError("Resume requires the same data/training signature and a later update")
        print(f"Parent {args.resume.resolve()} SHA256={parent_sha} update={step}", flush=True)
    else:
        adapter = ContactHandAdapter(config)
        if args.init_adapter:
            parent_step = initialize_adapter(adapter, args.init_adapter, base_sha=base_sha)
            print(f"Warm start {args.init_adapter.resolve()} SHA256={parent_sha} update={parent_step}", flush=True)
        else:
            print(f"Adapter initialization seed={args.seed}, architecture={config}", flush=True)
    pipe = QwenImage21Pipeline.from_pretrained(args.model, local_files_only=True, torch_dtype=dtype).to(device)
    for module in (pipe.transformer, pipe.vae, pipe.text_encoder):
        module.eval().requires_grad_(False)
    prior_options = {} if prior is None else {"hand_prior": prior.to(device)}
    install_hand_adapter(pipe.transformer, adapter.to(device).train(), **prior_options)
    pipe.transformer.enable_gradient_checkpointing()
    adapter_parameters = tuple(parameter for parameter in adapter.parameters() if parameter.requires_grad)
    optimizer = torch.optim.AdamW(adapter_parameters, lr=args.lr)
    rng = torch.Generator().manual_seed(args.seed)
    noise_rng = torch.Generator(device=device).manual_seed(args.seed + 1)
    if saved is not None:
        optimizer.load_state_dict(saved["optimizer"])
        rng.set_state(saved["sample_rng"])
        noise_rng.set_state(saved["noise_rng"])
    evaluator = (torch.jit.load(str(args.rgb_evaluator), map_location=device).eval().requires_grad_(False)
                 if args.rgb_evaluator else None)
    features = load_perceptual_features(args.rgb_feature_model, device=device) if args.rgb_feature_model else None
    objective_names = tuple(name for name in args.objective_weights if name != "flow")
    gradient_checks = dict(saved.get("gradient_checks", {})) if saved is not None else {}
    observed_coverage = Counter(saved.get("objective_coverage", {})) if saved is not None else Counter()
    curve_history = list(saved.get("diagnostics", [])) if saved is not None else []
    adapter.capture_diagnostics = True
    epoch_order = None
    if args.sample_order == "epoch":
        epoch_order = epoch_pair_indices(len(records), step * args.accumulate,
                                         (args.updates - step) * args.accumulate, args.seed)
        print(f"sampling=epoch train_rows={len(records)} optimizer_updates={args.updates}", flush=True)

    def save(path, update):
        state = dict(signature=signature, optimizer=optimizer.state_dict(), sample_rng=rng.get_state(),
                     noise_rng=noise_rng.get_state(), parent_sha=parent_sha, gradient_checks=gradient_checks,
                     objective_coverage=dict(observed_coverage), diagnostics=curve_history)
        sha = save_adapter(path, adapter, base_sha=base_sha, step=update, training=state)
        print(f"Adapter {path.resolve()} SHA256={sha} update={update}", flush=True)

    for update in range(step + 1, args.updates + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        optimizer.zero_grad(set_to_none=True)
        window = []
        for micro in range(args.accumulate):
            index = (update - 1) * args.accumulate + micro
            pool = records
            if args.local_fraction is not None:
                ratio = args.local_fraction
                local = math.floor((index + 1) * ratio) > math.floor(index * ratio)
                pool = pools["local" if local else "global"]
            row = (pool[int(torch.randint(len(pool), (), generator=rng))] if epoch_order is None
                   else records[next(epoch_order)])
            if mixture is not None and row["mode"] == "local":
                row = mixture.sample(rng)
            swap_people = (args.person_swap_probability > 0
                           and torch.rand((), generator=rng).item() < args.person_swap_probability)
            pair = load_training_pair(row, local_size=args.local_size, swap_people=swap_people, rng=rng,
                                      raster_device=args.raster_device)
            sigma = _sample_sigma(rng, args.fixed_sigma)
            auxiliary = (training_output_data(pair, objective_names)
                         if objective_names and sigma.item() <= args.rgb_sigma_max else ((), {}, None))
            masks = token_regions(pair.condition.canvas, pair.regions, "cpu")
            window.append((pair, sigma, auxiliary, masks))
        counts = {name: sum(bool(masks[name].any()) for _, _, _, masks in window) for name in REGION_WEIGHTS}
        rgb_counts = Counter(name for _, _, (active, _, _), _ in window for name in active)
        observed_coverage.update(rgb_counts)
        context_counts = Counter(pair.context_kind for pair, _, _, _ in window if pair.context_kind is not None)
        swap_counts = Counter(pair.person_swap_status for pair, _, _, _ in window)
        total = 0.
        head_terms = Counter()
        region_terms = Counter()
        micro_diagnostics = []
        for pair, sigma, (active, labels, image_data), _ in window:
            if cache_root is None:
                batch = encode_pair(pipe, condition=pair.condition, references=pair.references,
                                    target=pair.target, prompt=pair.prompt, source_hashes=pair.source_hashes)
            else:
                metadata = feature_cache_metadata(
                    pair, base_sha=base_sha, code_sha=cache_code_sha,
                    transformer_sha=signature["qwen_transformer_sha"],
                    pipeline_sha=signature["qwen_pipeline_sha"], dtype=str(dtype), device=str(device))
                key = feature_cache_key(**metadata)
                cache_path = cache_root / f"{key}.pt"
                if cache_path.exists():
                    batch = load_feature_batch(cache_path, key, metadata, pair.condition)
                    cache_counts["hit"] += 1
                else:
                    batch = encode_pair(pipe, condition=pair.condition, references=pair.references,
                                        target=pair.target, prompt=pair.prompt, source_hashes=pair.source_hashes)
                    save_feature_batch(cache_root, key, batch, metadata)
                    cache_counts["miss"] += 1
                batch = FlowBatch(
                    pair.condition, batch.target.to(device), batch.references.to(device),
                    batch.prompt_embeds.to(device),
                    None if batch.prompt_mask is None else batch.prompt_mask.to(device),
                    batch.img_mask.to(device), batch.img_shapes, batch.source_hashes)
            noise = torch.randn(batch.target.shape, device=device, generator=noise_rng)
            prediction, velocity, clean = predict_flow(pipe.transformer, batch, sigma.to(device), noise,
                                                       prior_strength=args.hand_prior_strength if prior is not None else None)
            micro_diagnostics.extend(adapter.diagnostics_history)
            adapter.diagnostics_history.clear()
            adapter.capture_diagnostics = False
            loss, terms = region_flow_objective(prediction, velocity, pair.condition.canvas, pair.regions,
                                               denominators=counts, weights=args.region_weights)
            for name, value in terms.items():
                region_terms[name] += value.detach().item()
            loss = loss * args.objective_weights["flow"]
            if active:
                decoded = decode_clean_latent(pipe, clean, pair.condition.canvas)
                scores = output_supervision(evaluator(decoded), labels) if labels else {}
                scores.update(image_output_supervision(decoded, pair.target, image_data, active, features))
                new_heads = {name: value for name, value in scores.items() if name not in gradient_checks}
                if new_heads:
                    measured = check_output_gradients(clean, new_heads, adapter_parameters=adapter_parameters)
                    gradient_checks.update(measured)
                    print(f"objective_gradient={json.dumps(measured, sort_keys=True)}", flush=True)
                for name, value in scores.items():
                    contribution = value / rgb_counts[name]
                    head_terms[name] += contribution.detach().item()
                    loss = loss + args.objective_weights[name] * contribution
            if not torch.isfinite(loss):
                raise RuntimeError("The hand training loss is non-finite")
            loss.backward()
            adapter.capture_diagnostics = True
            total += loss.detach().item()
        norm = torch.nn.utils.clip_grad_norm_(adapter_parameters, 1., error_if_nonfinite=True)
        if not norm.item():
            raise RuntimeError("No Adapter gradient on this training update")
        module_gradients = _gradient_norms(adapter)
        diagnostics = _diagnostic_summary(micro_diagnostics)
        vram = ({"allocated_gib": torch.cuda.max_memory_allocated(device) / 2 ** 30,
                 "reserved_gib": torch.cuda.max_memory_reserved(device) / 2 ** 30}
                if device.type == "cuda" else None)
        curve_history.append({"update": update, "loss": total, "grad": norm.item(),
                              "region_losses": dict(region_terms), "module_gradients": module_gradients,
                              "diagnostics": diagnostics, "vram": vram})
        optimizer.step()
        print(f"update={update} loss={total:.6f} grad={norm.item():.6f} rgb_eligible={dict(rgb_counts)} "
              f"rgb_losses={dict(head_terms)} region_losses={dict(region_terms)} "
              f"contexts={dict(context_counts)} person_swap={dict(swap_counts)} "
              f"feature_cache={dict(cache_counts)}", flush=True)
        print(f"module_gradients={json.dumps(module_gradients, sort_keys=True)} "
              f"diagnostics={json.dumps(diagnostics, sort_keys=True)} vram={json.dumps(vram, sort_keys=True)}", flush=True)
        if update < args.updates and update % args.save_every == 0 and all(name in gradient_checks for name in objective_names):
            save(args.out.with_name(f"{args.out.stem}.step-{update:06d}{args.out.suffix}"), update)
    missed = [name for name in objective_names if name not in gradient_checks]
    if missed:
        raise RuntimeError(f"Training completed without a qualified gradient measurement for {', '.join(missed)}")
    save(args.out, args.updates)
    print(f"trainable={sum(p.numel() for p in adapter.parameters())}")


if __name__ == "__main__":
    main()
