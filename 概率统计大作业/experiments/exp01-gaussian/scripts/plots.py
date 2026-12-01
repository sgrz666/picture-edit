"""Static figures for inspecting the Gaussian experiment."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from gaussian import CASES, reverse_density


BLUE = "#204d91"
TEAL = "#007970"
ORANGE = "#b85520"
GRAY = "#7d8997"


def _save(fig, destination):
    fig.savefig(destination, dpi=180, facecolor="white")
    plt.close(fig)


def trajectory_figure(path):
    case = CASES["1d"]
    rng = np.random.default_rng(813)
    initial = rng.normal(size=(9, 1))
    target = case.mean + np.sqrt(case.covariance[0, 0]) * rng.normal(size=initial.shape)
    times = np.linspace(0, 1, 201)
    interpolation = (1 - times[:, None]) * initial.T + times[:, None] * target.T
    ode = np.stack([case.exact_flow(initial, t)[:, 0] for t in times])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, layout="constrained")
    palette = plt.get_cmap("tab10").colors[:len(initial)]
    for axis, paths, title in zip(axes, (interpolation, ode), ("Independent endpoint interpolation", "Analytic ODE")):
        for curve, color in zip(paths.T, palette):
            axis.plot(times, curve, color=color, lw=1.3, alpha=0.86)
        axis.plot(times, times * case.mean[0], color="#25272b", ls="--", lw=1.6, label="Marginal mean")
        axis.set(xlabel="Time t", title=title, xlim=(0, 1))
        axis.grid(alpha=0.22)
    axes[0].set_ylabel("Position x")
    axes[1].legend(frameon=False)
    fig.suptitle("Gaussian probability paths from the same initial particles")
    _save(fig, path)


def oracle_figure(path, results):
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.2), layout="constrained")
    for row, (name, case) in enumerate(results["cases"].items()):
        times = [p["t"] for p in case["phase1"]]
        axis = axs[row, 0]
        i, j = (0, 0) if name == "1d" else (0, 1)
        for key, style in (("analytic", {"c": BLUE, "lw": 2}),
                           ("interpolation", {"c": ORANGE, "ls": "", "marker": ".", "ms": 8}),
                           ("oracle_flow", {"c": TEAL, "ls": "", "marker": "+", "ms": 7})):
            values = [p[key + "_covariance"][i][j] for p in case["phase1"]]
            axis.plot(times, values, label=key.replace("_", " "), **style)
        axis.set(xlabel="Time t", ylabel="Variance" if name == "1d" else "Off-diagonal covariance",
                 title=f"{name.upper()} marginal of the interpolation")
        axis.legend(frameon=False, fontsize=9)

        axis = axs[row, 1]
        for method, color in (("euler", ORANGE), ("rk4", BLUE)):
            points = case["phase2"][method]["rows"]
            for metric, linestyle, label in (("forward_rmse", "-", "endpoint"),
                                              ("logpdf_rmse", "--", "log density")):
                axis.loglog([p["steps"] for p in points], [p[metric] for p in points],
                            ls=linestyle, marker="o", ms=4, color=color,
                            label=f"{method.upper()} {label}")
        axis.set(xlabel="ODE steps", ylabel="RMSE", title=f"{name.upper()} oracle discretization")
        axis.legend(frameon=False, fontsize=8)
    for axis in axs.ravel():
        axis.grid(alpha=0.20)
    _save(fig, path)


def learning_figure(path, results):
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.2), layout="constrained")
    for row, (name, case) in enumerate(results["cases"].items()):
        models = case["phase3"]
        axis = axs[row, 0]
        for index, seed in enumerate(models):
            history = seed["train_history"]
            axis.plot([p["step"] for p in history], [p["minibatch_raw_mse"] for p in history],
                      marker="o", ms=3, lw=1.4, alpha=0.7, label=f"Seed {seed['seed']}",
                      color=plt.get_cmap("tab10")(index))
        floor = models[0]["heldout_field"]["analytic_noise_floor_uniform_t"]
        axis.axhline(floor, ls="--", color="#263445", label="Analytic noise floor")
        axis.set(xlabel="Optimizer updates", ylabel="Raw regression MSE",
                 title=f"{name.upper()} paired conditional training")
        axis.legend(frameon=False, fontsize=8, ncols=2)

        axis = axs[row, 1]
        seeds = [str(m["seed"]) for m in models]
        positions = np.arange(len(seeds))
        errors = [m["heldout_field"]["excess_field_mse"] for m in models]
        endpoints = [m["samples"]["paired_endpoint_rmse"] for m in models]
        density = [m["density"]["logpdf_rmse"] for m in models]
        axis.scatter(positions - 0.20, errors, color=BLUE, marker="o", label="Field MSE")
        axis.scatter(positions, endpoints, color=TEAL, marker="s", label="Endpoint RMSE")
        axis.scatter(positions + 0.20, density, color=ORANGE, marker="D", label="Log-density RMSE")
        axis.set_xticks(positions, seeds)
        axis.set(yscale="log", xlabel="Seed", ylabel="Error (log scale)",
                 title=f"{name.upper()} independent evaluations")
        axis.legend(frameon=False, fontsize=8)
    for axis in axs.ravel():
        axis.grid(alpha=0.20)
    _save(fig, path)


def density_figure(path, visuals, density_steps):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    scalar, plane = CASES["1d"], CASES["2d"]
    scalar_field_div, scalar_draws = visuals["1d"]
    plane_field_div, plane_draws = visuals["2d"]
    x = np.linspace(-5, 11, 161)
    _, learned_scalar = reverse_density(scalar_field_div, x[:, None], density_steps, "rk4")
    left.hist(scalar_draws[:, 0], bins=36, density=True, color="#cce7e2", label="MLP samples")
    left.plot(x, np.exp(scalar.logpdf(x[:, None])), color=BLUE, lw=2, label="Analytic density")
    left.plot(x, np.exp(learned_scalar), color=ORANGE, ls="--", lw=2, label="MLP CNF density")
    left.set(xlabel="x", ylabel="Probability density", title="1D endpoint, seed 101")
    left.legend(frameon=False, fontsize=8)

    gx, gy = np.meshgrid(np.linspace(-3.5, 9.5, 40), np.linspace(-6.5, 2.5, 36))
    grid = np.column_stack((gx.ravel(), gy.ravel()))
    _, learned_plane = reverse_density(plane_field_div, grid, density_steps, "rk4")
    learned_plane = learned_plane.reshape(gx.shape)
    analytic_plane = plane.logpdf(grid).reshape(gx.shape)
    reference_peak = plane.logpdf(plane.mean[None, :])[0]
    levels = reference_peak - stats.chi2.ppf([0.95, 0.80, 0.50], df=2) / 2
    right.scatter(plane_draws[::2, 0], plane_draws[::2, 1], s=6, alpha=0.22,
                  color=TEAL, edgecolors="none", label="MLP samples")
    right.contour(gx, gy, analytic_plane, levels=levels, colors=BLUE, linestyles="solid",
                  linewidths=1.6)
    right.contour(gx, gy, learned_plane, levels=levels, colors=ORANGE, linestyles="dashed",
                  linewidths=1.6)
    right.plot([], color=BLUE, label="Analytic log density")
    right.plot([], color=ORANGE, ls="--", label="MLP CNF log density")
    right.set(xlim=(gx.min(), gx.max()), ylim=(gy.min(), gy.max()), aspect="equal",
              xlabel="x₁", ylabel="x₂", title="2D endpoint, seed 101")
    right.legend(frameon=False, fontsize=8, loc="upper left")
    _save(fig, path)


def write_figures(directory, results, visuals, density_steps):
    trajectory_figure(directory / "gaussian-trajectories.png")
    oracle_figure(directory / "gaussian-oracle.png", results)
    learning_figure(directory / "gaussian-learning.png", results)
    density_figure(directory / "gaussian-density.png", visuals, density_steps)
