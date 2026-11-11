"""Plot appendix controls: spectral, toy, and aliasing."""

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


def plot_spectral(data: dict) -> plt.Figure:
    """Coefficient advance and the integer vs fractional patch spectrum."""
    apply_style()
    bands = sorted(data, key=float)
    advance = np.asarray([data[band]["coefficient_advance"] for band in bands])
    frac = np.asarray([float(band) % 1 for band in bands])
    expected = 2 * np.pi * frac

    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.6), constrained_layout=True)
    axes[0].plot(bands, advance, marker="o", color=INK, label="measured")
    axes[0].plot(bands, expected, marker="x", color=ACCENT, ls="none", label="2π frac")
    axes[0].set_ylim(-0.2, 2 * np.pi + 0.2)
    axes[0].set_xlabel("band $b$")
    axes[0].set_ylabel("coefficient advance")
    axes[0].set_title("Per-patch phase advance")
    axes[0].legend(fontsize=6)

    for band, color, label in (("4", INK, "b=4"), ("5.3", ACCENT, "b=5.3")):
        if band in data:
            magnitude = np.asarray(data[band]["magnitude"])
            axes[1].plot(magnitude, marker="o", color=color, label=label)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("DFT bin")
    axes[1].set_ylabel("mean magnitude")
    axes[1].set_title("Patch spectrum")
    axes[1].legend(fontsize=6)
    return fig


def _seed_runs(data: dict) -> list[dict]:
    return [data["runs"][seed] for seed in sorted(data["runs"], key=int)]


def _natural_panel(axis, runs: list[dict], bands: list[float], key: str) -> None:
    for run in runs:
        axis.plot(
            bands,
            [run["natural"][f"{band:g}"][key] for band in bands],
            color=MUTED,
            lw=0.7,
            alpha=0.7,
        )
    mean = [
        np.mean([run["natural"][f"{band:g}"][key] for run in runs]) for band in bands
    ]
    axis.plot(bands, mean, marker="o", color=INK)
    axis.axhline(0.5, color=ACCENT, ls=(0, (2, 2)), lw=0.8)


def _advance_panel(
    axis, runs: list[dict], bands: list[float], colors: dict[float, str]
) -> None:
    deltas = np.asarray(
        [
            cell["delta"]
            for cell in sorted(
                runs[0]["controlled"][f"{bands[0]:g}"]["deltas"].values(),
                key=lambda cell: cell["delta"],
            )
        ]
    )
    for band in bands:
        curves = []
        for run in runs:
            cells = sorted(
                run["controlled"][f"{band:g}"]["deltas"].values(),
                key=lambda cell: cell["delta"],
            )
            curves.append([cell["dk"] for cell in cells])
        curves = np.asarray(curves)
        axis.plot(
            deltas / np.pi,
            curves.mean(axis=0),
            color=colors[band],
            label=f"b{band:g}",
        )
        axis.fill_between(
            deltas / np.pi,
            curves.min(axis=0),
            curves.max(axis=0),
            color=colors[band],
            alpha=0.15,
            lw=0,
        )
    axis.axvline(0.0, color=MUTED, ls=(0, (2, 2)), lw=0.8)
    axis.axhline(1.0, color=ACCENT, ls=(0, (2, 2)), lw=0.8)
    axis.set_xlabel("per-patch advance $\\Delta/\\pi$")
    axis.set_ylabel("phasor error $\\Delta k$")
    axis.legend(fontsize=6)


def plot_toy(data: dict) -> plt.Figure:
    """Natural bands and controlled advances for the sparse-band SimTFM."""
    apply_style()
    runs = _seed_runs(data)
    bands = data["design"]["natural_bands"]
    train_bands = set(data["design"]["train_bands"])
    train = [band for band in data["design"]["controlled_bands"] if band in train_bands]
    held_out = [
        band for band in data["design"]["controlled_bands"] if band not in train_bands
    ]

    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 5.0), constrained_layout=True)
    _natural_panel(axes[0, 0], runs, bands, "r")
    axes[0, 0].set_xlabel("band $b$")
    axes[0, 0].set_ylabel("energy retention $r$")
    axes[0, 0].set_title(f"Natural continuation ({len(runs)} seeds)")

    for run in runs:
        target = [run["natural"][f"{band:g}"]["target"]["linear_r2"] for band in bands]
        ring = [run["natural"][f"{band:g}"]["ring_r2"] for band in bands]
        axes[0, 1].plot(bands, target, color=MUTED, lw=0.7, alpha=0.7)
        axes[0, 1].plot(bands, ring, color=MUTED, lw=0.7, alpha=0.7)
    mean_target = [
        np.mean([run["natural"][f"{band:g}"]["target"]["linear_r2"] for run in runs])
        for band in bands
    ]
    mean_ring = [
        np.mean([run["natural"][f"{band:g}"]["ring_r2"] for run in runs])
        for band in bands
    ]
    axes[0, 1].plot(bands, mean_target, marker="o", color=INK, label="target $R^2$")
    axes[0, 1].plot(bands, mean_ring, marker="s", color=ACCENT, label="ring $R^2$")
    axes[0, 1].axhline(0.0, color=MUTED, lw=0.8)
    axes[0, 1].set_xlabel("band $b$")
    axes[0, 1].set_ylabel("held-out-phase fit")
    axes[0, 1].set_title("State: target decode and ring")
    axes[0, 1].legend(fontsize=6)

    _advance_panel(axes[1, 0], runs, train, {4: INK, 8: ACCENT})
    axes[1, 0].set_title("Controlled advances: training bands")
    held_colors = dict(
        zip(
            held_out,
            plt.cm.viridis(np.linspace(0.05, 0.9, len(held_out))),
            strict=True,
        )
    )
    _advance_panel(axes[1, 1], runs, held_out, held_colors)
    axes[1, 1].set_title("Controlled advances: held-out bands")
    return fig


def plot_aliasing(data: dict) -> plt.Figure:
    """Rectangular-window leakage proxy across bands."""
    apply_style()
    records = data["bands"]
    bands = sorted(records, key=float)
    leakage = np.asarray([records[band]["leakage"] for band in bands])
    predicted = np.asarray([records[band]["predicted_failure"] for band in bands])
    colors = [ACCENT if value else MUTED for value in predicted]
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH / 2, 2.5), constrained_layout=True)
    ax.bar([f"b{band}" for band in bands], leakage, color=colors)
    ax.set_ylabel("out-of-bin energy fraction")
    ax.set_title("Leakage proxy (appendix)")
    ax.tick_params(axis="x", rotation=35)
    ax.text(
        0.02,
        0.95,
        "red: proxy predicts failure",
        transform=ax.transAxes,
        color=ACCENT,
        fontsize=6,
        va="top",
    )
    return fig


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--spectral", type=Path, default=HERE.parent / "outputs/spectral.json"
    )
    parser.add_argument("--toy", type=Path, default=HERE.parent / "outputs/toy.json")
    parser.add_argument(
        "--aliasing", type=Path, default=HERE.parent / "outputs/aliasing.json"
    )
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "figs")
    args = parser.parse_args(argv)

    save_figure(
        plot_spectral(json.loads(args.spectral.read_text())),
        args.output_dir / "spectral.png",
    )
    save_figure(plot_toy(json.loads(args.toy.read_text())), args.output_dir / "toy.png")
    save_figure(
        plot_aliasing(json.loads(args.aliasing.read_text())),
        args.output_dir / "aliasing.png",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
