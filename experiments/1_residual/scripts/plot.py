"""Plot natural and controlled-advance residual compositions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gap import plotting  # noqa: E402

CANONICAL = [4.0, 5.0, 5.3, 7.0, 8.0, 10.3]
COMPONENTS = ["E_gain", "E_phase", "E_aniso", "E_out"]
LABELS = ["Gain", "Phase", "Anisotropy", "Out of band"]
COLORS = ["#0072B2", "#D55E00", "#CC79A7", "#999999"]


def stacked_bars(ax: plt.Axes, records: list[dict], annotate: bool = False) -> None:
    x = np.arange(len(records))
    positive = np.zeros(len(records))
    negative = np.zeros(len(records))
    for component, label, color in zip(COMPONENTS, LABELS, COLORS, strict=True):
        values = np.asarray(
            [record["metrics"][f"{component}_mean"] for record in records]
        )
        if component == "E_aniso":
            values[np.abs(values) < 1e-12] = 0
        bottom = np.where(values >= 0, positive, negative)
        ax.bar(x, values, bottom=bottom, color=color, width=0.75, label=label)
        positive += np.maximum(values, 0)
        negative += np.minimum(values, 0)
    ax.set_xticks(x, [f"{record['b']:g}" for record in records], rotation=45)
    ax.set_xlabel("Band")
    ax.set_ylabel("Normalized error energy")
    ax.grid(axis="x", visible=False)
    if annotate:
        for index, record in enumerate(records):
            metrics = record["metrics"]
            annotation = f"g={metrics['g_mean']:.2f}\nψ={metrics['psi_mean']:.2f}"
            if abs(metrics["E_aniso_mean"]) >= 1e-12:
                annotation += f"\naniso={metrics['E_aniso_mean']:.1e}"
            ax.text(
                index,
                positive[index] + 0.025 * max(positive.max(), 0.1),
                annotation,
                ha="center",
                va="bottom",
                fontsize=6,
            )
        ax.set_ylim(top=positive.max() * 1.28)


def natural_figure(records: list[dict], path: Path) -> None:
    fig = plt.figure(figsize=(plotting.TEXT_WIDTH, 8.0))
    grid = GridSpec(3, 2, figure=fig, hspace=0.5, wspace=0.28)
    canonical = [record for record in records if record["b"] in CANONICAL]
    ax = fig.add_subplot(grid[0, :])
    stacked_bars(ax, canonical, annotate=True)
    ax.set_title("A  Canonical natural continuations (32 phases per band)", loc="left")
    ax.legend(ncol=4, loc="upper right")

    ax = fig.add_subplot(grid[1, :])
    stacked_bars(ax, records)
    ax.set_title("B  All 19 natural bands", loc="left")

    total = [record["metrics"]["E_total_mean"] for record in records]
    predictors = [
        ("p20_harmonic_r2", "p20 harmonic $R^2$"),
        ("p20_pca4_r2", "p20 PCA4 target $R^2$"),
    ]
    for column, (predictor, label) in enumerate(predictors):
        ax = fig.add_subplot(grid[2, column])
        x = [record["joins"][predictor] for record in records]
        scatter = ax.scatter(x, total, c=plotting.INK, s=22)
        for record in canonical:
            ax.annotate(
                f"{record['b']:g}",
                (record["joins"][predictor], record["metrics"]["E_total_mean"]),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=6,
            )
        ax.set_yscale("log")
        ax.set_xlabel(label)
        ax.set_ylabel("Total normalized error")
        panel = "C" if column == 0 else "D"
        ax.set_title(f"{panel}  Descriptive join (n=19)", loc="left")
        scatter.set_rasterized(True)
    plotting.save_figure(fig, path)


def advance_figure(records: list[dict], path: Path) -> None:
    bands = sorted({record["b"] for record in records})
    deltas = sorted({record["delta"] for record in records})
    fig = plt.figure(figsize=(plotting.TEXT_WIDTH, 7.0))
    grid = GridSpec(2, 3, figure=fig, height_ratios=[4, 1.2], hspace=0.42, wspace=0.5)
    components = ["E_gain", "E_phase", "E_out"]
    labels = ["Gain", "Phase", "Out of band"]
    for column, (component, label) in enumerate(zip(components, labels, strict=True)):
        values = np.asarray(
            [
                next(
                    record["metrics"][f"{component}_mean"]
                    for record in records
                    if record["b"] == band and record["delta"] == delta
                )
                for band in bands
                for delta in deltas
            ]
        ).reshape(len(bands), len(deltas))
        ax = fig.add_subplot(grid[0, column])
        image = ax.imshow(values, origin="lower", aspect="auto", cmap="viridis", vmin=0)
        ax.set_title(f"{'ABC'[column]}  {label}", loc="left")
        ax.set_xticks([0, 5, 10, 15, 19], ["0", "0.5", "1.0", "1.5", "1.9"])
        ax.set_xlabel("Advance Δ/π")
        ax.set_yticks(np.arange(len(bands)), [f"{band:g}" for band in bands])
        if column == 0:
            ax.set_ylabel("Band")
        ax.grid(visible=False)
        for row, band in enumerate(bands):
            natural = (2 * band) % 2
            natural_index = int(np.round(natural * 10)) % 20
            ax.scatter(
                natural_index,
                row,
                marker="*",
                s=45,
                facecolor="white",
                edgecolor=plotting.INK,
                linewidth=0.5,
            )
        fig.colorbar(image, ax=ax, pad=0.02, fraction=0.05)

    ax = fig.add_subplot(grid[1, :])
    copy_phase = [2 * (1 - np.cos(delta)) for delta in deltas]
    copy_total = [
        next(
            record["copy_reference"]["E_total_mean"]
            for record in records
            if record["b"] == 5.3 and record["delta"] == delta
        )
        for delta in deltas
    ]
    ax.plot(
        np.asarray(deltas) / np.pi,
        copy_phase,
        color=plotting.INK,
        label="Copy phase",
    )
    ax.plot(
        np.asarray(deltas) / np.pi,
        copy_total,
        color=plotting.MUTED,
        linestyle="--",
        label="Copy total (b=5.3)",
    )
    ax.set_xlabel("Advance Δ/π")
    ax.set_ylabel("Copy error")
    ax.set_title("D  Analytic last-patch copy reference", loc="left")
    ax.legend(ncol=2)
    plotting.save_figure(fig, path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-dir", type=Path, default=HERE.parent / "outputs")
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "figs")
    args = parser.parse_args(argv)
    data = json.loads((args.input_dir / "decomposition.json").read_text())
    plotting.apply_style()
    natural_figure(data["natural"], args.output_dir / "natural_residuals.png")
    advance_figure(data["advance"], args.output_dir / "advance_residuals.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
