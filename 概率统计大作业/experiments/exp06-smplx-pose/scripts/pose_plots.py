"""Comparison of held-out density and generated SMPL-X pose statistics."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_diagnostics(results, path):
    labels = ["Flow Matching", "RealNVP", "GMM", "Gaussian"]
    methods = ["flow_matching", "realnvp", "gmm", "gaussian"]
    colors = ["#174d8b", "#bc6629", "#377a64", "#8c637d"]
    positions = np.arange(len(labels))
    figure, axes = plt.subplots(1, 3, figsize=(12.3, 4.5), layout="constrained")
    for axis, metric, title, xlabel in zip(
        axes,
        ("nll_nats_per_dim", "sliced_w1", "above_validation_p95_rate"),
        ("Held-out likelihood", "Distribution distance", "Far from training poses"),
        ("NLL (nat per dimension, lower is better)", "Sliced W1 (radians, lower is better)", "Above validation p95 (%)"),
    ):
        for index, (method, color) in enumerate(zip(methods, colors)):
            values = [row["methods"][method][metric] for row in results["trials"]]
            if metric == "above_validation_p95_rate":
                values = np.multiply(values, 100)
            axis.scatter(values, np.full(len(values), index), s=22, color=color, alpha=0.60, zorder=2)
            axis.scatter(np.mean(values), index, s=58, facecolors="white", edgecolors=color, lw=1.4,
                         marker="D", zorder=3)
        if metric == "above_validation_p95_rate":
            held_out = results["reference"]["test_pose_above_validation_p95"]["mean"] * 100
            axis.axvline(held_out, color="#484f57", ls="--", lw=1.3, label="Held-out clips")
            axis.set_xlim(left=0)
            axis.legend(frameon=False, fontsize=8, loc="upper right")
        axis.set(yticks=positions, yticklabels=labels, title=title, xlabel=xlabel, ylim=(3.6, -0.6))
        axis.grid(axis="x", alpha=0.24)
    figure.suptitle("63D SMPL-X body poses  |  Circles: seeds   Diamonds: mean")
    with path.open("xb") as handle:
        figure.savefig(handle, format="png", dpi=160, facecolor="white")
    plt.close(figure)
