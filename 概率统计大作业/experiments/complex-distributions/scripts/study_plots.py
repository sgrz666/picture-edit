"""Aggregate independent trials and render figures from their recorded metrics."""

import json
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student_t

from targets import make_target


def summarize(values):
    count = len(values)
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1)) if count > 1 else None
    radius = float(student_t.ppf(0.975, count - 1) * sd / np.sqrt(count)) if sd is not None else None
    return {"count": count, "mean": mean, "sd": sd, "t95_halfwidth": radius}


def summarize_trials(rows):
    groups = defaultdict(list)
    solvers = defaultdict(list)
    for row in rows:
        for method, scores in row["methods"].items():
            groups[(row["target"], row["dim"], row["train_size"], method)].append(scores)
        for solver in row.get("solver_sweep", []):
            solvers[(solver["compare_steps"], solver["method"], solver["steps"], solver["nfe"])].append(solver)

    result = []
    for (target, dim, size, method), group in sorted(groups.items()):
        scores = {key: summarize([item[key] for item in group]) for key, value in group[0].items()
                  if isinstance(value, (float, int))}
        result.append({"target": target, "dim": dim, "train_size": size, "method": method, "scores": scores})
    sweep = []
    for (compare, method, steps, nfe), group in sorted(solvers.items()):
        scores = {key: summarize([item[key] for item in group]) for key in ("endpoint_rmse", "sliced_w1")}
        sweep.append({"compare_steps": compare, "method": method, "steps": steps, "nfe": nfe, "scores": scores})
    return result, sweep


def plot_targets(directory, examples):
    figure, axes = plt.subplots(1, 3, figsize=(12, 4.3), constrained_layout=True)
    names = (("gmm", "Six-mode Gaussian mixture"), ("moons", "Two noisy moons"), ("spiral", "Two noisy spirals"))
    for axis, (name, title) in zip(axes, names):
        observations, generated = examples[(name, 2)]
        low, high = np.quantile(observations, [0.001, 0.999], axis=0)
        grid = np.meshgrid(*(np.linspace(lower - 0.45, upper + 0.45, 96) for lower, upper in zip(low, high)))
        log_density = make_target(name).logpdf(np.column_stack([coord.ravel() for coord in grid]))
        density = np.exp(log_density).reshape(grid[0].shape)
        axis.contour(*grid, density, density.max() * np.array([0.12, 0.25, 0.45, 0.7]), colors="#dd682c",
                     linewidths=1.0)
        axis.scatter(*generated[:1600].T, alpha=0.30, s=7, c="#1f528e", linewidths=0)
        axis.set(xlabel="$x_1$", ylabel="$x_2$", title=title)
        axis.set_aspect("equal", adjustable="box")
    figure.suptitle("Flow Matching samples (blue) and exact target contours (orange), first seed")
    figure.savefig(directory / "target-contours.png", dpi=160)
    plt.close(figure)


def plot_covariance(directory, example):
    target, response = example
    target_cov = np.cov(target, rowvar=False)
    response_cov = np.cov(response, rowvar=False)
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.5), constrained_layout=True)
    for axis, matrix, title, limit in zip(axes, (target_cov, response_cov, response_cov - target_cov),
        ("Target sample", "Flow Matching sample", "Difference"), (1.0, 1.0, 0.2)):
        artist = axis.imshow(matrix, vmin=-limit, vmax=limit, cmap="coolwarm", interpolation="nearest")
        axis.set(title=title, xlabel="Coordinate", ylabel="Coordinate")
        figure.colorbar(artist, ax=axis, shrink=0.78, extend="both")
    figure.suptitle("Sample covariance in 128 dimensions, first seed")
    figure.savefig(directory / "covariance-128d.png", dpi=160)
    plt.close(figure)


def plot_errors(directory, groups, sweep):
    figure, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), constrained_layout=True)

    def curve(axis, rows, x, y, label):
        rows = sorted(rows, key=lambda row: row[x])
        values = [r["scores"][y] for r in rows]
        axis.errorbar([r[x] for r in rows], [v["mean"] for v in values],
                      yerr=[v["sd"] or 0.0 for v in values], marker="o", label=label, capsize=3)

    for method in ("flow_matching", "realnvp", "gmm", "standard_gaussian"):
        rows = [r for r in groups if r["target"] == "banana" and r["method"] == method]
        if rows:
            curve(axes[0, 0], rows, "dim", "kl_per_dim", method.replace("_", " "))
            curve(axes[0, 1], rows, "dim", "block_sliced_w1", method.replace("_", " "))
    for axis, ylabel in zip(axes[0], ("Estimated KL / dimension", "Average block sliced W1")):
        axis.set(xlabel="Dimension", ylabel=ylabel, xscale="log", title="Banana blocks")
        axis.legend(fontsize=8)
    for method in ("flow_matching", "target_replicate"):
        rows = [r for r in groups if r["target"] == "gmm" and r["method"] == method]
        curve(axes[1, 0], rows, "train_size", "sliced_w1", method.replace("_", " "))
    axes[1, 0].set(xlabel="Training sample size", ylabel="Sliced W1", xscale="log", title="Sample size sweep")
    for method in ("euler", "rk4"):
        rows = {r["nfe"]: r for r in sweep if r["method"] == method}
        curve(axes[1, 1], list(rows.values()), "nfe", "endpoint_rmse", method.upper())
    axes[1, 1].set(xlabel="Velocity evaluations (NFE)", ylabel="Endpoint RMSE", xscale="log", yscale="log",
                   title="Solver error on a fixed learned field")
    for axis in axes.flat:
        axis.grid(alpha=0.22)
    axes[1, 0].legend(fontsize=8)
    axes[1, 1].legend(fontsize=8)
    figure.suptitle("Statistical and numerical error (bars show one seed SD)")
    figure.savefig(directory / "error-analysis.png", dpi=160)
    plt.close(figure)


def write_results(output, rows, examples, config, environment, quick):
    groups, sweep = summarize_trials(rows)
    images = output / "images"
    images.mkdir()
    plot_targets(images, examples)
    plot_covariance(images, examples[("banana", 128)])
    plot_errors(images, groups, sweep)
    data = {"mode": "quick" if quick else "main", "config": config, "environment": environment,
            "aggregate": groups, "solver_sweep": sweep}
    (output / "summary.json").write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")
