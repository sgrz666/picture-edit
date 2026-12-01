"""Run EXP-02 through EXP-05 on fixed synthetic targets and independent streams."""

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from likelihood import hutchinson_field
from metrics import density_metrics, sample_metrics, sliced_w1
from targets import make_target

EXPERIMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT.parent / "exp01-gaussian" / "scripts"))
from gaussian import integrate, reverse_density
from learning import fit_model, model_field

SEEDS = (101, 211, 307, 401, 503)
DIMENSIONS = (8, 16, 32, 64, 128)
DATA_SIZES = (1_000, 3_000, 10_000, 30_000, 100_000)


def stream(seed, number):
    return np.random.default_rng(np.random.SeedSequence([seed, number]))


def projections(dim, count=64):
    vectors = stream(2633, dim).normal(size=(count, dim))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def evaluate_job(name, dim, size, seed, config):
    started = time.perf_counter()
    target = make_target(name, dim)
    widest = make_target("banana", max(config["dimensions"])) if name == "banana" else target

    def draw(count, number):
        return np.ascontiguousarray(widest.sample(stream(seed, number), count)[:, :dim])

    train = draw(config["gmm_pool"] if name == "gmm" else size, 0)[:size]
    validation = draw(config["density_count"], 1)
    test = draw(config["density_count"], 2)
    target_draws = draw(config["sample_count"], 3)
    replicate = draw(config["sample_count"], 4)
    base = np.ascontiguousarray(stream(seed, 5).normal(size=(len(target_draws), widest.dim))[:, :dim])
    true_log = target.logpdf(test)
    directions = projections(dim)
    blocks = projections(2, 16) if name == "banana" else None
    primary = size == config["main_size"]
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    normalized_test = (test - mean) / scale
    if name in ("moons", "spiral"):
        centers = cKDTree(target.means)
        reference_distances = centers.query(target_draws)[0]
        distance_threshold = float(np.quantile(reference_distances, 0.95))

    def scores(observations, log_density):
        result = sample_metrics(observations, target_draws, directions, blocks)
        result.update(density_metrics(log_density, true_log, dim))
        if name == "gmm":
            weights = target.mode_weights(observations)
            result.update(mode_weights=weights.tolist(), mode_total_variation=float(np.abs(weights - target.weights).sum() / 2))
        if name in ("moons", "spiral"):
            distances = centers.query(observations)[0]
            result.update(curve_distance_mean=float(distances.mean()),
                          curve_distance_upper_tail=float(np.mean(distances > distance_threshold)))
        return result

    training_start = time.perf_counter()
    model, history = fit_model(None, (train - mean) / scale, seed=seed, steps=config["steps"],
                               batch_size=config["batch"], device=config["device"])
    training_seconds = time.perf_counter() - training_start
    model_hash = hashlib.sha256()
    for key, value in model.state_dict().items():
        model_hash.update(key.encode("ascii"))
        model_hash.update(value.detach().cpu().numpy().tobytes())
    field = model_field(model)
    exact_trace = model_field(model, with_divergence=True)
    trace = exact_trace if dim <= 8 else hutchinson_field(model, stream(seed, 6), len(test), dim)
    sample_start = time.perf_counter()
    generated = integrate(field, base, 0, 1, config["sample_steps"], "rk4") * scale + mean
    sample_seconds = time.perf_counter() - sample_start
    density_start = time.perf_counter()
    _, log_estimate = reverse_density(trace, normalized_test, config["density_steps"], "rk4")
    density_seconds = time.perf_counter() - density_start
    methods = {
        "flow_matching": scores(generated, log_estimate - np.log(scale).sum()),
        "target_replicate": scores(replicate, true_log),
        "standard_gaussian": scores(base, -0.5 * (dim * np.log(2 * np.pi) + (test**2).sum(1))),
    }
    if primary:
        from baselines import fit_baselines

        baselines = fit_baselines(train, validation, seed=seed, steps=config["steps"], batch_size=config["batch"],
                                  device=config["device"])
        for key, baseline in baselines.items():
            sampled = baseline.sample(stream(seed, 7), len(base))
            methods[key] = scores(sampled, baseline.logpdf(test))
            methods[key]["fit"] = baseline.details

    result = {
        "target": name, "dim": dim, "train_size": size, "seed": seed,
        "methods": methods, "training_history": history,
        "fm_parameter_count": sum(p.numel() for p in model.parameters()),
        "fm_weight_sha256": model_hash.hexdigest(),
        "data_sha256": {label: hashlib.sha256(data.tobytes()).hexdigest()
                        for label, data in (("train", train), ("validation", validation), ("test", test),
                                            ("target_draws", target_draws), ("latent", base))},
        "normalization": {"mean": mean.tolist(), "population_std": scale.tolist()},
        "fm_train_seconds": training_seconds, "fm_sample_seconds": sample_seconds, "fm_density_seconds": density_seconds,
        "fm_trace": "exact" if dim <= 8 else "hutchinson_rademacher_2",
    }
    if name in ("moons", "spiral"):
        result["curve_distance_threshold"] = distance_threshold
    if primary and seed == config["seeds"][0]:
        count = config["audit_count"]
        audit_test = (validation[:count] - mean) / scale
        trace_probe = hutchinson_field(model, stream(seed, 8), count, dim)
        audit_trace = exact_trace if dim <= 8 else trace_probe
        _, low = reverse_density(audit_trace, audit_test, config["density_steps"], "rk4")
        _, high = reverse_density(audit_trace, audit_test, config["density_steps"] * 2, "rk4")
        result["density_audit"] = {
            "count": count,
            "step_change_mae_per_dim": float(np.mean(np.abs(high - low)) / dim),
        }
        if dim in (2, 8, 128):
            if dim <= 8:
                exact = high
                _, approximate = reverse_density(trace_probe, audit_test, config["density_steps"] * 2, "rk4")
            else:
                approximate = high
                _, exact = reverse_density(exact_trace, audit_test, config["density_steps"] * 2, "rk4")
            result["density_audit"].update(
                probe_minus_exact_mean_per_dim=float(np.mean(approximate - exact) / dim),
                probe_minus_exact_mae_per_dim=float(np.mean(np.abs(approximate - exact)) / dim),
            )
    if primary and name == "gmm":
        reference = integrate(field, base, 0, 1, config["solver_reference_steps"], "rk4")
        solvers = []
        for steps in config["sweep"]:
            for method, count in (("euler", steps), ("rk4", steps), ("euler", 4 * steps)):
                started_solver = time.perf_counter()
                samples = integrate(field, base, 0, 1, count, method)
                solvers.append({
                    "compare_steps": steps, "method": method, "steps": count,
                    "nfe": count if method == "euler" else count * 4,
                    "wall_seconds": time.perf_counter() - started_solver,
                    "endpoint_rmse": float(np.sqrt(np.mean(((samples - reference) * scale)**2))),
                    "sliced_w1": sliced_w1(samples * scale + mean, target_draws, directions),
                })
        result["solver_sweep"] = solvers
    example = None
    if primary and seed == config["seeds"][0] and (dim == 2 or dim == 128):
        example = (target_draws, generated)
    result["wall_seconds"] = time.perf_counter() - started
    return result, example


def configuration(quick):
    if quick:
        return {
            "seeds": SEEDS[:1], "main_size": 200, "gmm_pool": 400, "sizes": (100, 200, 400),
            "dimensions": (8, 128), "steps": 4, "batch": 16, "sample_count": 64, "density_count": 32,
            "sample_steps": 2, "density_steps": 2, "audit_count": 4,
            "solver_reference_steps": 16, "sweep": (2, 4),
        }
    return {
        "seeds": SEEDS, "main_size": 10_000, "gmm_pool": max(DATA_SIZES), "sizes": DATA_SIZES,
        "dimensions": DIMENSIONS, "steps": 1200, "batch": 256, "sample_count": 2048, "density_count": 512,
        "sample_steps": 16, "density_steps": 32, "audit_count": 16,
        "solver_reference_steps": 128, "sweep": (4, 8, 16, 32),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--quick", action="store_true", help="Small end-to-end pipeline check")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if not args.run_name.isascii() or not args.run_name.replace("-", "").replace("_", "").isalnum():
        parser.error("--run-name must contain only ASCII letters, digits, hyphens or underscores")
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment")
    output = EXPERIMENT / "output" / args.run_name
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    config = configuration(args.quick)
    config.update(device=args.device, cpu_threads=args.threads)
    jobs = [("gmm", 2, size) for size in config["sizes"]]
    jobs += [(name, 2, config["main_size"]) for name in ("moons", "spiral")]
    jobs += [("banana", dim, config["main_size"]) for dim in config["dimensions"]]
    environment = {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
                   "platform": platform.platform()}
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        environment["gpu"] = torch.cuda.get_device_name()
        environment["cuda"] = torch.version.cuda
    rows, examples = [], {}
    with threadpool_limits(limits=args.threads), (output / "trials.jsonl").open("x", encoding="utf-8") as journal:
        for name, dim, size in jobs:
            for seed in config["seeds"]:
                result, example = evaluate_job(name, dim, size, seed, config)
                rows.append(result)
                if example is not None:
                    examples[(name, dim)] = example
                journal.write(json.dumps(result, allow_nan=False) + "\n")
                journal.flush()
                fm = result["methods"]["flow_matching"]
                print(f'{len(rows)}/{len(jobs)*len(config["seeds"])} {name} d={dim} n={size} seed={seed}'
                      f' KL/d={fm["kl_per_dim"]:.5f} SW1={fm["sliced_w1"]:.5f}'
                      f' ({result["wall_seconds"]:.1f}s)', flush=True)

    from study_plots import write_results

    write_results(output, rows, examples, config, environment, args.quick)


if __name__ == "__main__":
    main()
