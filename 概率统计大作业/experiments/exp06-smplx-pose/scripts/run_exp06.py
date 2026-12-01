"""Fit unconditional 63D SMPL-X body-pose densities on video-disjoint data."""

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from pose_eval import DIM, GeodesicBank, chart_membership, exact_velocity_trace, fit_gaussian, normalization
from pose_eval import principal_angles_deg, video_bootstrap

EXPERIMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT.parent / "exp01-gaussian" / "scripts"))
sys.path.insert(0, str(EXPERIMENT.parent / "complex-distributions" / "scripts"))
from baselines import fit_baselines
from gaussian import integrate, reverse_density
from learning import VelocityMLP, fit_model, model_field
from metrics import sample_metrics

SEEDS = (101, 211, 307, 401, 503)
MESH_SHA = "376021446ddc86e99acacd795182bbef903e61d33b76b9d8b359c2b0865bd992"


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def stream(seed, index):
    return np.random.default_rng(np.random.SeedSequence([seed, index]))


def split_arrays(data_path, quick):
    data, groups = {}, {}
    with np.load(data_path, allow_pickle=False) as archive:
        for split in ("train", "val", "test"):
            points = archive[split]
            clips = archive[f"{split}_groups"]
            if (points.ndim != 2 or points.shape != (len(clips), DIM) or len(points) < 2
                or clips.ndim != 1 or not np.isfinite(points).all() or not chart_membership(points).all()):
                raise ValueError(f"Invalid canonical pose rows in {split}")
            if (not np.issubdtype(clips.dtype, np.str_) or np.any(clips == "")
                or any(set(clips) & set(previous) for previous in groups.values())):
                raise ValueError(f"Invalid or overlapping source-video IDs in {split}")
            if quick:
                limit = 320 if split == "train" else 64
                selection = np.sort(stream(2026, limit).choice(len(points), min(len(points), limit), replace=False))
                points, clips = points[selection], clips[selection]
            data[split] = np.ascontiguousarray(points, dtype=np.float64)
            groups[split] = clips
    return data, groups


def save_reload(model, path, mean, scale, seed, source, steps, device):
    checkpoint = {
        "state_dict": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
        "mean": torch.from_numpy(mean),
        "scale": torch.from_numpy(scale),
        "seed": seed,
        "steps": steps,
        "input_sha256": source,
        "representation": "SMPL-X body_pose principal rotation vectors, radians, 21x3",
    }
    with path.open("xb") as handle:
        torch.save(checkpoint, handle)
    digest = sha256(path)
    loaded = torch.load(path, weights_only=True, map_location="cpu")
    restored = VelocityMLP(DIM).to(device)
    restored.load_state_dict(loaded["state_dict"], strict=True)
    if (loaded["input_sha256"] != source or loaded["seed"] != seed
        or not torch.equal(loaded["mean"], checkpoint["mean"])
        or not torch.equal(loaded["scale"], checkpoint["scale"])
        or any(not torch.equal(checkpoint["state_dict"][key], restored.state_dict()[key].cpu())
               for key in checkpoint["state_dict"])):
        raise ValueError(f"Checkpoint readback differs for seed {seed}")
    return restored.eval(), digest


def likelihood(field, normalized, steps):
    return np.concatenate([
        reverse_density(field, normalized[start:start + 128], steps, "rk4")[1]
        for start in range(0, len(normalized), 128)
    ])


def scores(generated, real, geodesic, directions, threshold, reference_angles):
    if not np.isfinite(generated).all():
        raise FloatingPointError("Generated pose coordinates contain nonfinite values")
    angle_errors = np.abs(np.quantile(principal_angles_deg(generated), [0.5, 0.95], axis=0) - reference_angles)
    return {
        **sample_metrics(generated, real, directions),
        "axis_angle_chart_rate": float(chart_membership(generated).mean()),
        "nearest_train_median_deg": float(np.median(geodesic)),
        "nearest_train_p95_deg": float(np.quantile(geodesic, 0.95)),
        "above_validation_p95_rate": float(np.mean(geodesic > threshold)),
        "joint_angle_median_mae_deg": float(np.mean(angle_errors[0])),
        "joint_angle_p95_mae_deg": float(np.mean(angle_errors[1])),
    }


def summarize(trials, nll, groups):
    result = {}
    fm_test = np.mean(nll["flow_matching"], axis=0)
    for method, arrays in nll.items():
        examples = [row["methods"][method] for row in trials]
        row = {}
        for key in examples[0]:
            if isinstance(examples[0][key], (int, float)):
                values = [example[key] for example in examples]
                row[key] = {"mean": float(np.mean(values)),
                            "seed_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None}
        test = np.mean(arrays, axis=0)
        row["test_nll_video_bootstrap"] = video_bootstrap(test, groups, seed=731)
        row["fm_minus_method_nll_video_bootstrap"] = video_bootstrap(fm_test - test, groups, seed=731)
        row["test_nll_by_video_group"] = [
            {"frames": int(np.sum(groups == group)), "mean": float(np.mean(test[groups == group])),
             "fm_minus_method": float(np.mean((fm_test - test)[groups == group]))}
            for group in np.unique(groups)
        ]
        result[method] = row
    return result


def run(args, data, groups, output, source_sha, mesh_sha):
    quick = args.quick
    device = args.device
    seeds = SEEDS[:1] if quick else SEEDS
    steps, batch, ode_steps = (4, 32, 2) if quick else (2400, 256, 32)
    train, val, test = data["train"], data["val"], data["test"]
    mean, scale = normalization(train)
    normalized = (test - mean) / scale
    log_jacobian = np.log(scale).sum()
    gauss = fit_gaussian(train)
    directions = stream(637, 0).standard_normal((96, DIM))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    bank = GeodesicBank(train, device)
    val_distances = bank.nearest_degrees(val)
    test_distances = bank.nearest_degrees(test)
    threshold = float(np.quantile(val_distances, 0.95))
    reference_angles = np.quantile(principal_angles_deg(test), [0.5, 0.95], axis=0)
    test_geodesic_bootstrap = video_bootstrap((test_distances > threshold).astype(float), groups["test"], seed=731)
    methods = ("flow_matching", "realnvp", "gmm", "gaussian")
    grouped_nll = {name: [] for name in methods}
    demos = {"held_out": test[stream(101, 8).permutation(len(test))[:4]]}
    trials = []
    (output / "checkpoints").mkdir()
    for seed in seeds:
        started = time.perf_counter()
        path = output / "checkpoints" / f"fm-seed-{seed}.pt"
        model, loss = fit_model(None, (train - mean) / scale, seed=seed, steps=steps, batch_size=batch,
                                device=device)
        model, model_sha = save_reload(model, path, mean, scale, seed, source_sha, steps, device)
        field = exact_velocity_trace(model)
        raw_logpdf = likelihood(field, normalized, ode_steps) - log_jacobian
        latent = stream(seed, 1).standard_normal(test.shape)
        generated = integrate(model_field(model), latent, 0, 1, ode_steps, "rk4") * scale + mean
        fitted = fit_baselines(train, val, seed=seed, steps=steps, batch_size=batch, device=device)
        fitted["gaussian"] = gauss
        drawings = {"flow_matching": generated}
        logpdfs = {"flow_matching": raw_logpdf}
        for name, model_baseline in fitted.items():
            drawings[name] = model_baseline.sample(stream(seed, 1), len(test))
            logpdfs[name] = model_baseline.logpdf(test)
        row = {"seed": seed, "checkpoint": path.relative_to(output).as_posix(), "checkpoint_sha256": model_sha,
               "train_loss": loss, "methods": {}}
        for name in methods:
            raw_scores = -logpdfs[name] / DIM
            if not np.isfinite(raw_scores).all():
                raise FloatingPointError(f"Nonfinite test NLL from {name}, seed {seed}")
            grouped_nll[name].append(raw_scores)
            draw = drawings[name]
            row["methods"][name] = {
                "nll_nats_per_dim": float(raw_scores.mean()),
                **scores(draw, test, bank.nearest_degrees(draw), directions, threshold, reference_angles),
            }
            if name in ("gmm", "realnvp"):
                row["methods"][name]["fit"] = fitted[name].details
            if seed == seeds[0]:
                demos[name] = draw[:4]

        audit = (val[:min(48, len(val))] - mean) / scale
        value, trace = field(audit[:8], 0.63)
        autograd_value, autograd_trace = model_field(model, with_divergence=True)(audit[:8], 0.63)
        trace_error = float(np.max(np.abs(trace - autograd_trace)))
        velocity_error = float(np.max(np.abs(value - autograd_value)))
        if trace_error > 3e-4 or velocity_error > 3e-5:
            raise RuntimeError(f"Exact trace and autograd disagree for seed {seed}")
        regular = likelihood(field, audit, ode_steps)
        refined = likelihood(field, audit, 2 * ode_steps)
        row["likelihood_audit"] = {"validation_count": len(audit), "audit_time": 0.63,
                                  "trace_max_abs_error": trace_error, "velocity_max_abs_error": velocity_error,
                                  "refinement_mae_per_dim": float(np.mean(np.abs(refined - regular)) / DIM)}
        row["wall_seconds"] = time.perf_counter() - started
        trials.append(row)
        write_json(output / f"trial-{seed}.json", row)
        with (output / f"generated-{seed}.npz").open("xb") as handle:
            np.savez_compressed(handle, **drawings)
        print("seed", seed, {name: round(row["methods"][name]["nll_nats_per_dim"], 5) for name in methods},
              f'{row["wall_seconds"]:.1f}s', flush=True)

    from pose_plots import plot_diagnostics

    results = {
        "mode": "quick" if quick else "main",
        "data_sha256": source_sha, "data_manifest_sha256": sha256(args.data.with_name("data_manifest.json")),
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                        "device": device, "gpu": torch.cuda.get_device_name() if device == "cuda" else None},
        "protocol": {"seeds": list(seeds), "model_updates": steps, "batch": batch, "rk4_steps": ode_steps,
                     "exact_divergence": True, "model_dim": DIM, "sliced_directions": len(directions),
                     "gaussian_covariance_ridge_standardized": 0.005, "generated_per_method": len(test)},
        "data_counts": {split: {"frames": len(data[split]), "video_groups": int(len(np.unique(groups[split])))}
                        for split in data},
        "reference": {"validation_pose_geodesic_p95_deg": threshold,
                      "test_pose_geodesic_median_deg": float(np.median(test_distances)),
                      "test_pose_above_validation_p95": test_geodesic_bootstrap,
                      "test_pose_chart_rate": float(chart_membership(test).mean())},
        "trials": trials,
        "summary": summarize(trials, grouped_nll, groups["test"]),
        "mesh": None,
    }
    if not args.skip_mesh:
        from pose_mesh import render_mesh_grid

        results["mesh"] = render_mesh_grid(demos, args.smplx_model, output / "pose-mesh-grid.png", device)
        results["mesh"]["model_sha256"] = mesh_sha
    plot_diagnostics(results, output / "metrics.png")
    write_json(output / "results.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--smplx-model", type=Path)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--skip-mesh", action="store_true", help="Numerical smoke test without licensed assets")
    args = parser.parse_args()
    if not args.run_name.isascii() or not args.run_name.replace("-", "").replace("_", "").isalnum():
        parser.error("--run-name must contain only ASCII letters, digits, hyphens or underscores")
    if args.threads < 1 or (args.device == "cuda" and not torch.cuda.is_available()):
        parser.error("Positive thread count and available device required")
    if args.skip_mesh and not args.quick:
        parser.error("--skip-mesh is only available for a numerical smoke test")
    mesh_sha = None
    if not args.skip_mesh:
        if args.smplx_model is None:
            parser.error("--smplx-model is required for mesh validation")
        mesh_sha = sha256(args.smplx_model)
        if mesh_sha != MESH_SHA:
            parser.error("--smplx-model must match the frozen SMPL-X neutral model SHA")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    data, groups = split_arrays(args.data, args.quick)
    source_sha = sha256(args.data)
    with args.data.with_name("data_manifest.json").open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest["archive"]["sha256"] != source_sha:
        parser.error("The pose archive SHA256 differs from the binding in data_manifest.json")
    output = EXPERIMENT / "output" / args.run_name
    output.mkdir(exist_ok=False, parents=True)
    with threadpool_limits(limits=args.threads):
        run(args, data, groups, output, source_sha, mesh_sha)
    print("Saved", output / "results.json", flush=True)


if __name__ == "__main__":
    main()
