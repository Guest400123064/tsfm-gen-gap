"""Plot the natural-continuation teaser and the band-advance heatmap."""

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
    COLUMN_WIDTH,
    INK,
    MODEL_COLORS,
    MODEL_LABELS,
    MUTED,
    apply_style,
    save_figure,
)


def matrix(model: dict, bands: np.ndarray, deltas: np.ndarray) -> np.ndarray:
    lookup = {(cell["b"], cell["delta"]): cell["mse_mean"] for cell in model["cells"]}
    return np.asarray([[lookup[(float(b), float(d))] for d in deltas] for b in bands])


def limits(data: dict, names: tuple[str, ...], bands, deltas) -> tuple[float, float]:
    values = np.concatenate(
        [matrix(data["models"][name], bands, deltas).ravel() for name in names]
    )
    values = np.log10(np.maximum(values, 1e-8))
    return float(np.floor(np.percentile(values, 1))), float(
        np.ceil(np.percentile(values, 99))
    )


def draw_heatmap(
    ax: plt.Axes,
    data: dict,
    name: str,
    bands: np.ndarray,
    deltas: np.ndarray,
    vmin: float,
    vmax: float,
) -> plt.Axes:
    image = ax.imshow(
        np.log10(np.maximum(matrix(data["models"][name], bands, deltas), 1e-8)),
        origin="lower",
        aspect="auto",
        extent=(-0.05, deltas[-1] / np.pi + 0.05, bands[0] - 0.125, bands[-1] + 0.125),
        cmap="magma",
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )
    ax.grid(False)
    ax.scatter(2 * bands % 2, bands, s=3, color="white", alpha=0.85, linewidths=0)
    ax.set_xlabel(r"Phase advance $\Delta/\pi$")
    ax.set_xticks([0, 0.5, 1.0, 1.5])
    ax.set_yticks([1, 4, 7, 10, 13, 15])
    ax.set_title(MODEL_LABELS[name], loc="left")
    return image


def plot_teaser(data: dict) -> plt.Figure:
    apply_style()
    model = data["models"]["timesfm"]
    natural = sorted(
        (cell for cell in model["cells"] if cell["natural"]),
        key=lambda cell: cell["b"],
    )
    bands = np.asarray([cell["b"] for cell in natural])
    mse = np.asarray([cell["mse_mean"] for cell in natural])

    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        3,
        1,
        figsize=(COLUMN_WIDTH, COLUMN_WIDTH * 5 / 4),
        constrained_layout=True,
    )
    ax_a.plot(
        bands,
        mse,
        color=MODEL_COLORS["timesfm"],
        lw=1.2,
        marker="o",
        ms=2.4,
    )
    for band in (7.0, 8.0):
        index = int(np.flatnonzero(bands == band)[0])
        ax_a.scatter(
            [band],
            [mse[index]],
            s=38,
            facecolors="white",
            edgecolors=INK,
            linewidths=1.0,
            zorder=5,
        )
    ax_a.set_yscale("log")
    ax_a.set_xlim(0.25, 15)
    ax_a.set_xticks([1, 3, 5, 7, 8, 10, 12, 15])
    ax_a.set_xlabel("Band $b$ (cycles per 32 samples)")
    ax_a.set_ylabel("NMSE")
    ax_a.set_title("(a) Natural continuation", loc="left")

    for ax, band, letter, outcome in (
        (ax_b, 7.0, "b", "Copy failure"),
        (ax_c, 8.0, "c", "Copy success"),
    ):
        example = model["examples"][f"{band:g}"]
        context = np.asarray(example["context"])
        prediction = np.asarray(example["prediction"])
        dense_time = np.linspace(-64, 31, 1200)
        truth = np.sqrt(2) * np.cos(2 * np.pi * band * (len(context) + dense_time) / 32)
        ax.axvspan(0, 31, color=MUTED, alpha=0.07, lw=0)
        ax.axvline(0, color=MUTED, lw=0.7, ls=(0, (2, 2)))
        ax.plot(dense_time, truth, color=MUTED, lw=1.0)
        ax.plot(
            np.arange(32),
            prediction,
            color=MODEL_COLORS["timesfm"],
            lw=1.1,
            marker="o",
            ms=2.2,
            markevery=2,
        )
        ax.set_title(f"({letter}) {outcome}: $b={band:g}$", loc="left")
        ax.set_xlim(-64, 31)
        ax.set_ylim(-2.2, 2.2)
        ax.set_xticks([-60, -40, -20, 0, 20])
        ax.set_yticks([-2, 0, 2])
        ax.set_xlabel("Time relative to forecast origin")
        ax.set_ylabel("Amplitude")
    return fig


def plot_heatmap(data: dict) -> plt.Figure:
    apply_style()
    bands = np.asarray(data["design"]["bands"])
    deltas = np.asarray(data["design"]["deltas"])
    vmin, vmax = limits(data, tuple(data["models"]), bands, deltas)
    fig, ax = plt.subplots(
        figsize=(COLUMN_WIDTH, COLUMN_WIDTH * 9 / 16), constrained_layout=True
    )
    image = draw_heatmap(ax, data, "timesfm", bands, deltas, vmin, vmax)
    ax.set_ylabel("Band $b$ (cycles per 32 samples)")
    fig.colorbar(
        image,
        ax=ax,
        fraction=0.035,
        pad=0.02,
        label=r"$\log_{10}$ NMSE",
    )
    return fig


def plot_appendix(data: dict) -> plt.Figure:
    apply_style()
    bands = np.asarray(data["design"]["bands"])
    deltas = np.asarray(data["design"]["deltas"])
    names = ("timesfm", "bolt", "timestral")
    vmin, vmax = limits(data, names, bands, deltas)
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(COLUMN_WIDTH, COLUMN_WIDTH * 2.4),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    image = None
    for ax, name in zip(axes, names, strict=True):
        image = draw_heatmap(ax, data, name, bands, deltas, vmin, vmax)
    for ax in axes[:-1]:
        ax.set_xlabel("")
    axes[0].set_ylabel("Band $b$ (cycles per 32 samples)")
    fig.colorbar(
        image,
        ax=axes,
        fraction=0.025,
        pad=0.02,
        label=r"$\log_{10}$ NMSE",
    )
    return fig


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--sweep", type=Path, default=HERE.parent / "outputs/sweep.json"
    )
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "figs")
    args = parser.parse_args(argv)

    data = json.loads(args.sweep.read_text())
    save_figure(plot_teaser(data), args.output_dir / "teaser.png")
    save_figure(plot_heatmap(data), args.output_dir / "heatmap.png")
    save_figure(plot_appendix(data), args.output_dir / "appendix_heatmaps.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
