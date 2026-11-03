"""Plot the failure census and phase-advance sweep."""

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
    MODEL_COLORS,
    MODEL_LABELS,
    MUTED,
    TEXT_WIDTH,
    apply_style,
    save_figure,
)

MARKERS = {"timesfm": "o", "bolt": "s", "timestral": "^"}
FAILING = {5, 6, 7, 9, 10, 11, 13, 14, 15}


def band_list(data: dict) -> list[float]:
    """Numeric bands from a census or advance artifact."""
    return sorted({float(value["b"]) for value in data["cells"]})


def plot_census(data: dict) -> plt.Figure:
    """Retention and phase error across bands and models."""
    apply_style()
    bands = [float(value) for value in data["design"]["bands"]]
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.8), constrained_layout=True)
    for name, model in data["models"].items():
        values = [model["bands"][f"{band:g}"] for band in bands]
        retention = np.asarray([value["r_mean"] for value in values])
        spread = np.asarray([value["r_sd"] for value in values])
        axes[0].errorbar(
            bands,
            retention,
            yerr=spread,
            color=MODEL_COLORS[name],
            marker=MARKERS[name],
            capsize=1.5,
            elinewidth=0.7,
            label=MODEL_LABELS[name],
        )
        if name == "timesfm":
            phase = []
            reliable = []
            for band in bands:
                cells = [cell for cell in model["cells"] if cell["b"] == band]
                angle = np.asarray(
                    [
                        abs(np.angle(complex(cell["khat_real"], cell["khat_imag"])))
                        for cell in cells
                    ]
                )
                phase.append(np.rad2deg(np.mean(angle)))
                reliable.append(np.mean([cell["r"] for cell in cells]) >= 0.05)
            phase = np.asarray(phase)
            reliable = np.asarray(reliable)
            axes[1].plot(
                bands,
                np.where(reliable, phase, np.nan),
                color=MODEL_COLORS[name],
                marker=MARKERS[name],
            )
            axes[1].scatter(
                np.asarray(bands)[~reliable],
                phase[~reliable],
                facecolors="none",
                edgecolors=MUTED,
                s=22,
                linewidths=0.8,
            )

    axes[0].axhline(0.5, color=ACCENT, lw=0.8, ls=(0, (2, 2)))
    axes[0].set_ylim(-0.05, 1.1)
    axes[0].set_ylabel("energy retention $r$")
    axes[0].set_title("Pure-tone continuation")
    axes[1].set_ylim(-5, 185)
    axes[1].set_yticks([0, 90, 180])
    axes[1].set_ylabel(r"mean $|\arg \hat{k}|$ (deg)")
    axes[1].set_title("TimesFM phase error")
    for ax in axes:
        ax.set_xlabel("band $b$ (cycles / 32 samples)")
        ax.set_xticks([value for value in bands if value.is_integer()])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3)
    fig.text(
        0.5,
        -0.03,
        "Open grey markers: $r<0.05$; phase is weakly identified.",
        ha="center",
        color=MUTED,
        fontsize=7,
    )
    return fig


def advance_matrix(data: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return bands, deltas, and a band-by-delta retention matrix."""
    bands = sorted({float(cell["b"]) for cell in data["cells"].values()})
    deltas = sorted({float(cell["delta"]) for cell in data["cells"].values()})
    matrix = np.full((len(bands), len(deltas)), np.nan)
    for i, band in enumerate(bands):
        for j, delta in enumerate(deltas):
            cell = data["cells"].get(f"{band:g}|{delta:.6f}")
            if cell is not None:
                matrix[i, j] = cell["r_mean"]
    return np.asarray(bands), np.asarray(deltas), matrix


def plot_advance_heatmap(data: dict) -> plt.Figure:
    """Retention over the full band-by-advance grid."""
    apply_style()
    bands, deltas, matrix = advance_matrix(data)
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 4.8), constrained_layout=True)
    image = ax.imshow(
        matrix,
        origin="lower",
        aspect="auto",
        cmap="magma",
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )
    ax.set_xticks(np.arange(len(deltas))[::2])
    ax.set_xticklabels([f"{value / np.pi:.1f}" for value in deltas[::2]])
    ax.set_yticks(np.arange(len(bands))[::2])
    ax.set_yticklabels([f"{value:g}" for value in bands[::2]])
    ax.set_xlabel(r"per-patch advance $\Delta/\pi$")
    ax.set_ylabel("band $b$")
    ax.set_title("TimesFM retention across the advance sweep")
    ax.grid(False)
    colorbar = fig.colorbar(image, ax=ax, pad=0.015)
    colorbar.set_label("energy retention $r$")
    return fig


def plot_advance_curves(data: dict) -> plt.Figure:
    """Retention vs advance for selected working and failing bands."""
    apply_style()
    bands, deltas, matrix = advance_matrix(data)
    selected = [4, 5, 6, 7, 8, 10, 14]
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH / 2, 2.8), constrained_layout=True)
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(selected)))
    for band, color in zip(selected, colors, strict=True):
        index = int(np.argmin(np.abs(bands - band)))
        label = f"b={band:g}" + (" (fail)" if band in FAILING else "")
        ax.plot(deltas / np.pi, matrix[index], marker="o", color=color, label=label)
    ax.axhline(0.5, color=ACCENT, lw=0.8, ls=(0, (2, 2)))
    ax.set_xlabel(r"per-patch advance $\Delta/\pi$")
    ax.set_ylabel("energy retention $r$")
    ax.set_ylim(-0.05, 1.08)
    ax.set_title("Selected bands")
    ax.legend(ncol=2, fontsize=6)
    return fig


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--census", type=Path, default=HERE.parent / "outputs/census.json"
    )
    parser.add_argument(
        "--advance", type=Path, default=HERE.parent / "outputs/advance.json"
    )
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "figs")
    args = parser.parse_args(argv)

    census = json.loads(args.census.read_text())
    advance = json.loads(args.advance.read_text())
    save_figure(plot_census(census), args.output_dir / "census.png")
    save_figure(plot_advance_heatmap(advance), args.output_dir / "advance_heatmap.png")
    save_figure(plot_advance_curves(advance), args.output_dir / "advance_curves.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
