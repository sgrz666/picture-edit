"""Run the three stages of the Gaussian experiment into a fresh output directory."""

import argparse
import json
import platform
import re
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
import scipy
import torch
from scipy import stats

from gaussian import CASES, integrate, reverse_density
from learning import fit_model, model_field
from plots import write_figures


EXPERIMENT = Path(__file__).resolve().parents[1]
SEEDS = (101, 202, 303, 404, 505)
ODE_STEPS = (8, 16, 32, 64, 128)
DENSITY_STEPS = 32


def create_run(output, name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("--run-name must use ASCII letters, digits, hyphens or underscores")
    run = output / name
    run.mkdir(parents=True, exist_ok=False)
    (run / "images").mkdir()
    return run


def endpoints(case, rng, n):
    x0 = rng.standard_normal((n, case.dim))
    x1 = case.exact_flow(rng.standard_normal((n, case.dim)), 1.0)
    return x0, x1


def moments(x):
    return x.mean(axis=0), np.atleast_2d(np.cov(x, rowvar=False, ddof=0))


def rmse(delta):
    return float(np.sqrt(np.mean(delta**2)))


def path_check(case, rng, n):
    x0, x1 = endpoints(case, rng, n)
    rows = []
    for t in np.linspace(0, 1, 11):
        xt = (1 - t) * x0 + t * x1
        xf = case.exact_flow(x0, t)
        mean, covariance = case.path_moments(t)
        mean_sample, covariance_sample = moments(xt)
        mean_flow, covariance_flow = moments(xf)
        residual = x1 - x0 - case.field(xt, t)
        rows.append({
            "t": float(t),
            "analytic_mean": mean.tolist(),
            "analytic_covariance": covariance.tolist(),
            "interpolation_mean": mean_sample.tolist(),
            "interpolation_covariance": covariance_sample.tolist(),
            "oracle_flow_mean": mean_flow.tolist(),
            "oracle_flow_covariance": covariance_flow.tolist(),
            "oracle_residual_mse": float(np.mean(residual**2)),
            "analytic_residual_mse": float(case.noise_floor(t)),
            "oracle_residual_mean_max_abs": float(np.max(np.abs(residual.mean(axis=0)))),
            "oracle_residual_xt_covariance_max_abs": float(np.max(np.abs(
                (residual - residual.mean(axis=0)).T @ (xt - mean_sample) / n
            ))),
        })
    return rows


def solver_check(case, rng, n):
    x0, _ = endpoints(case, rng, n)
    x1 = case.exact_flow(x0, 1.0)
    exact_logp = case.logpdf(x1)
    table = {}
    for method in ("euler", "rk4"):
        rows = []
        for steps in ODE_STEPS:
            xf = integrate(case.field, x0, 0, 1, steps, method)
            xb, logp = reverse_density(case.field_with_divergence, x1, steps, method)
            rows.append({
                "steps": steps,
                "nfe": steps * (1 if method == "euler" else 4),
                "forward_rmse": rmse(xf - x1),
                "reverse_rmse": rmse(xb - x0),
                "logpdf_rmse": rmse(logp - exact_logp),
            })
        orders = {}
        for metric in ("forward_rmse", "reverse_rmse", "logpdf_rmse"):
            orders[metric] = float(-np.polyfit(
                np.log([row["steps"] for row in rows[-3:]]),
                np.log([row[metric] for row in rows[-3:]]), 1,
            )[0])
        table[method] = {"rows": rows, "orders_last_three": orders}
    return table


def distribution_metrics(case, generated, reference):
    mean, covariance = moments(generated)
    if case.dim == 1:
        distance = np.mean(np.abs(np.sort(generated[:, 0]) - np.sort(reference[:, 0])))
        shape = {"w1": float(distance),
                 "ks_statistic": float(stats.kstest(
                     generated[:, 0], "norm",
                     args=(case.mean[0], np.sqrt(case.covariance[0, 0])),
                 ).statistic)}
    else:
        angles = np.arange(32) * np.pi / 32
        directions = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        a = np.sort(generated @ directions.T, axis=0)
        b = np.sort(reference @ directions.T, axis=0)
        shape = {"sliced_w1_32": float(np.mean(np.abs(a - b)))}
    return {
        **shape, "mean": mean.tolist(), "covariance": covariance.tolist(),
        "mean_error_l2": float(np.linalg.norm(mean - case.mean)),
        "covariance_error_frobenius": float(np.linalg.norm(covariance - case.covariance)),
    }


def learning_check(case, seed, budget):
    base, test, sample, density = np.random.SeedSequence(seed).spawn(4)
    x0_train, x1_train = endpoints(case, np.random.default_rng(base), budget["train_pairs"])
    model, history = fit_model(x0_train, x1_train, seed=seed, steps=budget["updates"])
    model = model.double()
    field, field_div = model_field(model), model_field(model, with_divergence=True)

    test_rng = np.random.default_rng(test)
    x0, x1 = endpoints(case, test_rng, budget["test_pairs"])
    t = test_rng.uniform(size=len(x0))
    u = x1 - x0
    xt = x0 + t[:, None] * u
    oracle = case.field(xt, t)
    with torch.inference_mode():
        predicted = torch.cat([
            model(xb, tb) for xb, tb in zip(
                torch.from_numpy(xt).split(1024), torch.from_numpy(t).split(1024),
            )
        ]).numpy()
    field_test = {
        "raw_target_mse": float(np.mean((predicted - u)**2)),
        "realized_oracle_target_mse": float(np.mean((oracle - u)**2)),
        "analytic_noise_floor_uniform_t": float(case.uniform_noise_floor()),
        "analytic_noise_floor_realized_times": float(case.noise_floor(t).mean()),
        "excess_field_mse": float(np.mean((predicted - oracle)**2)),
        "raw_mse_cross_term": float(2 * np.mean((predicted - oracle) * (oracle - u))),
    }

    x0_draw, x1_ref = endpoints(case, np.random.default_rng(sample), budget["sample_pairs"])
    x1_draw = integrate(field, x0_draw, 0, 1, DENSITY_STEPS, "rk4")
    x1_exact = case.exact_flow(x0_draw, 1.0)
    sample_metrics = distribution_metrics(case, x1_draw, x1_ref)
    sample_metrics["paired_endpoint_rmse"] = rmse(x1_draw - x1_exact)
    sample_metrics["exact_flow_reference"] = distribution_metrics(case, x1_exact, x1_ref)

    _, probe = endpoints(case, np.random.default_rng(density), budget["density_points"])
    _, logp = reverse_density(field_div, probe, DENSITY_STEPS, "rk4")
    probe_error = logp - case.logpdf(probe)
    density_metrics = {
        "logpdf_rmse": rmse(probe_error),
        "logpdf_mae": float(np.mean(np.abs(probe_error))),
        "logpdf_mean_signed_error": float(np.mean(probe_error)),
    }
    row = {"seed": seed, "train_history": history, "heldout_field": field_test,
           "samples": sample_metrics, "density": density_metrics}
    return row, field_div, x1_draw


def run_checks(results, quick):
    for dimension, case in results["cases"].items():
        rk4 = case["phase2"]["rk4"]
        euler = case["phase2"]["euler"]
        assert 0.85 < euler["orders_last_three"]["forward_rmse"] < 1.15, dimension
        assert 3.7 < rk4["orders_last_three"]["forward_rmse"] < 4.3, dimension
        assert rk4["rows"][-1]["logpdf_rmse"] < 1e-7, dimension
        assert rk4["rows"][-1]["reverse_rmse"] < 1e-7, dimension
        assert all(np.isfinite(row["heldout_field"]["excess_field_mse"])
                   for row in case["phase3"]), dimension
        if not quick:
            for row in case["phase3"]:
                assert row["heldout_field"]["excess_field_mse"] < 0.6, (dimension, row)
                assert row["density"]["logpdf_rmse"] < 1.0, (dimension, row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True, help="new directory name under output/")
    parser.add_argument("--quick", action="store_true", help="one seed and a reduced smoke-test budget")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    run = create_run(EXPERIMENT / "output", args.run_name)
    started = perf_counter()
    if args.quick:
        budget = dict(path_samples=10000, oracle_samples=512, train_pairs=2048,
                      updates=100, test_pairs=2048, sample_pairs=512, density_points=64)
    else:
        budget = dict(path_samples=150000, oracle_samples=4096, train_pairs=16384,
                      updates=1600, test_pairs=32768, sample_pairs=4096, density_points=256)
    results = {
        "schema_version": 1, "run_name": args.run_name, "quick": args.quick,
        "software": {"python": platform.python_version(), "torch": torch.__version__,
                     "numpy": np.__version__, "scipy": scipy.__version__,
                     "matplotlib": matplotlib.__version__, "platform": platform.platform()},
        "budget": {**budget, "cpu_threads": args.threads, "batch_size": 256,
                   "initial_lr": 0.001, "final_lr": 0.0001,
                   "learned_solver": "rk4", "learned_solver_steps": DENSITY_STEPS,
                   "seed_split": "SeedSequence(seed).spawn(4): train, test, sample, density",
                   "seeds": list(SEEDS[:1] if args.quick else SEEDS),
                   "phase1_rng_seed": 901, "phase2_rng_seed": 902},
        "cases": {},
    }
    visuals = {}
    for name, case in CASES.items():
        case_result = {
            "target_mean": case.mean.tolist(), "target_covariance": case.covariance.tolist(),
            "phase1": path_check(case, np.random.default_rng(901), budget["path_samples"]),
            "phase2": solver_check(case, np.random.default_rng(902), budget["oracle_samples"]),
            "phase3": [],
        }
        results["cases"][name] = case_result
        print(f"{name} oracle: RK4 128-step logpdf RMSE "
              f"{case_result['phase2']['rk4']['rows'][-1]['logpdf_rmse']:.3g}", flush=True)
        for seed in results["budget"]["seeds"]:
            seed_started = perf_counter()
            row, field_div, draws = learning_check(case, seed, budget)
            if seed == SEEDS[0]:
                visuals[name] = (field_div, draws)
            row["elapsed_seconds"] = perf_counter() - seed_started
            case_result["phase3"].append(row)
            print(f"{name}, seed {seed}: held-out field MSE "
                  f"{row['heldout_field']['excess_field_mse']:.5f}, density logpdf RMSE "
                  f"{row['density']['logpdf_rmse']:.5f}, {row['elapsed_seconds']:.1f}s", flush=True)
    run_checks(results, args.quick)
    results["checks_passed"] = True
    write_figures(run / "images", results, visuals, DENSITY_STEPS)
    results["elapsed_seconds"] = perf_counter() - started
    (run / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n",
                                      encoding="utf-8")
    print(f"Saved {run.relative_to(EXPERIMENT).as_posix()}/results.json", flush=True)


if __name__ == "__main__":
    main()
