"""Plot the failure census and dense phase-advance sweep."""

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
    MODEL_COLORS,
    MODEL_LABELS,
    MUTED,
    TEXT_WIDTH,
    apply_style,
    save_figure,
)

MARKERS = {"timesfm": "o", "bolt": "s", "timestral": "^"}
CANONICAL = [4.0, 5.0, 5.3, 7.0, 8.0, 10.3]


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


def advance_matrix(
    data: dict, metric: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return numeric axes and one band-by-delta metric matrix."""
    bands = np.asarray(data["design"]["bands"], dtype=float)
    deltas = np.asarray(data["design"]["deltas"], dtype=float)
    lookup = {(cell["b"], cell["delta"]): cell for cell in data["cells"]}
    matrix = np.asarray(
        [[lookup[(float(b), float(d))][metric] for d in deltas] for b in bands]
    )
    return bands, deltas, matrix


def natural_points(data: dict) -> tuple[np.ndarray, np.ndarray]:
    cells = [cell for cell in data["cells"] if cell["natural"]]
    return (
        np.asarray([cell["delta"] for cell in cells]),
        np.asarray([cell["b"] for cell in cells]),
    )


def plot_advance_heatmap(data: dict) -> plt.Figure:
    """Retention, phasor error, and waveform error over the complete grid."""
    apply_style()
    metrics = [
        ("r_mean", "energy retention $r$", "magma"),
        ("dk_mean", r"phasor error $\Delta k$", "viridis"),
        ("waveform_mse_mean", "normalized waveform MSE", "cividis"),
    ]
    bands = np.asarray(data["design"]["bands"])
    deltas = np.asarray(data["design"]["deltas"])
    extent = [
        (deltas[0] - 0.05 * np.pi) / np.pi,
        (deltas[-1] + 0.05 * np.pi) / np.pi,
        bands[0] - 0.05,
        bands[-1] + 0.05,
    ]
    natural_delta, natural_band = natural_points(data)
    fig, axes = plt.subplots(3, 1, figsize=(TEXT_WIDTH, 7.5), constrained_layout=True)
    for ax, (metric, label, cmap) in zip(axes, metrics, strict=True):
        _bands, _deltas, matrix = advance_matrix(data, metric)
        image = ax.imshow(
            matrix,
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap=cmap,
            interpolation="nearest",
        )
        ax.scatter(
            natural_delta / np.pi,
            natural_band,
            facecolors="none",
            edgecolors="white",
            s=5,
            linewidths=0.35,
        )
        ax.set_ylabel("band $b$")
        ax.set_yticks([1, 4, 5, 8, 10, 12, 15])
        ax.grid(False)
        colorbar = fig.colorbar(image, ax=ax, pad=0.015)
        colorbar.set_label(label)
    axes[0].set_title("TimesFM response over 141 bands and 20 advances")
    axes[-1].set_xlabel(r"total per-patch advance $\Delta/\pi$")
    fig.text(
        0.5,
        -0.015,
        "Open white circles: natural continuation; $\\Delta=0$: repeated-patch copy.",
        ha="center",
        color=MUTED,
        fontsize=7,
    )
    return fig


def plot_advance_curves(data: dict) -> plt.Figure:
    """Canonical retention and phasor-error curves with analytic copy references."""
    apply_style()
    bands, deltas, retention = advance_matrix(data, "r_mean")
    _bands, _deltas, delta_k = advance_matrix(data, "dk_mean")
    fig, axes = plt.subplots(
        2,
        len(CANONICAL),
        figsize=(TEXT_WIDTH, 4.4),
        sharex=True,
        constrained_layout=True,
    )
    for column, band in enumerate(CANONICAL):
        index = int(np.argmin(np.abs(bands - band)))
        cells = [cell for cell in data["cells"] if cell["b"] == bands[index]]
        natural_cell = next(cell for cell in cells if cell["natural"])
        natural_x = natural_cell["delta"] / np.pi
        views = [
            (retention, "r_mean", np.ones_like(deltas)),
            (delta_k, "dk_mean", np.abs(np.exp(1j * deltas) - 1)),
        ]
        for row, (matrix, metric, copy_values) in enumerate(views):
            ax = axes[row, column]
            ax.plot(deltas / np.pi, matrix[index], color=INK, marker="o", ms=2.5)
            ax.plot(
                deltas / np.pi,
                copy_values,
                color=MUTED,
                lw=0.8,
                ls=(0, (2, 2)),
            )
            ax.scatter(
                [natural_x],
                [natural_cell[metric]],
                color=ACCENT,
                marker="D",
                s=20,
                zorder=4,
            )
            ax.set_ylim(bottom=0)
            ax.grid(True)
        axes[0, column].set_title(f"$b={band:g}$")
        axes[1, column].set_xlabel(r"$\Delta/\pi$")
    axes[0, 0].set_ylabel("retention $r$")
    axes[1, 0].set_ylabel(r"phasor error $\Delta k$")
    handles = [axes[0, 0].lines[0], axes[0, 0].lines[1], axes[0, 0].collections[0]]
    fig.legend(
        handles,
        ["TimesFM", "analytic copy", "natural continuation"],
        loc="outside upper center",
        ncol=3,
    )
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
