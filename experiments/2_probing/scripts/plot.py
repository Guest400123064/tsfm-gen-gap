"""Plot capacity, sufficient statistics, and the probe predictor."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gap.plotting import (  # noqa: E402
    ACCENT,
    INK,
    MUTED,
    TEXT_WIDTH,
    apply_style,
    save_figure,
)

FAILING = {5, 6, 7, 9, 10, 11, 13, 14, 15}


def plot_capacity(data: dict) -> plt.Figure:
    """Landmark and PCA capacity against the model's own retention."""
    apply_style()
    records = data["bands"]
    bands = sorted(records, key=float)
    x = np.arange(len(bands))
    p0 = np.asarray([records[band]["p0"]["landmark"]["r2"] for band in bands])
    landmark = np.asarray([records[band]["p20"]["landmark"]["r2"] for band in bands])
    pca2 = np.asarray([records[band]["p20"]["pca2"]["r2"] for band in bands])
    pca4 = np.asarray([records[band]["p20"]["pca4"]["r2"] for band in bands])
    model = np.asarray([records[band]["model_r"] for band in bands])
    failing = np.asarray([float(band) in FAILING for band in bands])

    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 3.0), constrained_layout=True)
    axes[0].plot(x, p0, color=MUTED, lw=0.9, label="p0 landmark")
    axes[0].plot(x, landmark, marker="o", color=INK, lw=1.0, label="P20 landmark")
    axes[0].plot(x, pca2, marker="s", color=ACCENT, lw=0.9, label="P20 PCA2")
    axes[0].plot(x, pca4, marker="^", color="#0072B2", lw=0.9, label="P20 PCA4")
    axes[0].scatter(x[failing], landmark[failing], color=ACCENT, s=14, zorder=4)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("held-out $R^2$")
    axes[0].set_title("Capacity across bands")
    axes[0].legend(fontsize=6, ncol=2)

    axes[1].scatter(landmark, model, color=ACCENT, s=20, label="P20 landmark")
    axes[1].scatter(pca2, model, color=INK, s=20, marker="s", label="P20 PCA2")
    for index, band in enumerate(bands):
        if float(band) in (5, 7, 10, 15):
            axes[1].annotate(
                f"b{band}", (landmark[index], model[index]), fontsize=6, color=MUTED
            )
    axes[1].set_xlim(-0.05, 1.05)
    axes[1].set_ylim(-0.05, 1.1)
    axes[1].set_xlabel("probe $R^2$")
    axes[1].set_ylabel("model retention $r$")
    axes[1].set_title("Probe vs behaviour")
    axes[1].legend(fontsize=6)
    axes[0].set_xticks(x[::2])
    axes[0].set_xticklabels([f"{float(band):g}" for band in bands[::2]], fontsize=6)
    axes[0].set_xlabel("band $b$")
    return fig


def plot_stats(data: dict) -> plt.Figure:
    """Phase, advance, and target probes."""
    apply_style()
    records = data["bands"]
    bands = list(records)
    x = np.arange(len(bands))
    phase = np.asarray([records[band]["phase_r2"] for band in bands])
    delta = np.asarray([records[band]["delta_cos"] for band in bands])
    target = np.asarray([records[band]["target_r2"] for band in bands])

    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.6), constrained_layout=True)
    axes[0].bar(x, phase, color=INK, width=0.6)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("$R^2$")
    axes[0].set_title("Current phase")
    axes[1].bar(x, delta, color=ACCENT, width=0.6)
    axes[1].axhline(0.387, color=MUTED, ls=(0, (2, 2)), lw=0.8)
    axes[1].set_ylim(0, 1.0)
    axes[1].set_ylabel("cosine")
    axes[1].set_title(r"Advance $\Delta$")
    axes[2].bar(x, target, color=INK, width=0.6)
    axes[2].axhline(0, color=MUTED, lw=0.8)
    axes[2].set_ylim(-0.5, 0.9)
    axes[2].set_ylabel("$R^2$")
    axes[2].set_title("Target coefficient")
    for axis in axes:
        axis.set_xticks(x)
        axis.set_xticklabels([f"b{band}" for band in bands], fontsize=7)
    return fig


def plot_predictor(data: dict) -> plt.Figure:
    """Probe, direct ridge, and model delta-k."""
    apply_style()
    records = data["bands"]
    bands = list(records)
    x = np.arange(len(bands))
    probe = np.asarray([records[band]["probe_dk"] for band in bands])
    direct = np.asarray([records[band]["direct_dk"] for band in bands])
    model = np.asarray([records[band]["model_dk"] for band in bands])
    width = 0.26

    fig, ax = plt.subplots(figsize=(TEXT_WIDTH / 2, 2.6), constrained_layout=True)
    ax.bar(x - width, probe, width=width, color=ACCENT, label="probe")
    ax.bar(x, direct, width=width, color=MUTED, label="direct ridge")
    ax.bar(x + width, model, width=width, color=INK, label="model")
    ax.set_xticks(x, [f"b{band}" for band in bands])
    ax.set_ylabel(r"$\Delta k$ (lower is better)")
    ax.set_title("Probe predictor (appendix)")
    ax.legend(fontsize=6)
    return fig


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--capacity", type=Path, default=HERE.parent / "outputs/capacity.json"
    )
    parser.add_argument(
        "--stats", type=Path, default=HERE.parent / "outputs/stats.json"
    )
    parser.add_argument(
        "--predictor", type=Path, default=HERE.parent / "outputs/predictor.json"
    )
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "figs")
    args = parser.parse_args(argv)

    save_figure(
        plot_capacity(json.loads(args.capacity.read_text())),
        args.output_dir / "capacity.png",
    )
    save_figure(
        plot_stats(json.loads(args.stats.read_text())),
        args.output_dir / "stats.png",
    )
    save_figure(
        plot_predictor(json.loads(args.predictor.read_text())),
        args.output_dir / "predictor.png",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
