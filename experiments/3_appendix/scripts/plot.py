"""Plot appendix controls: spectral, DFT, toy, and aliasing."""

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


def plot_dft(data: dict) -> plt.Figure:
    """Retention and ring fit across cross-bin coupling."""
    apply_style()
    alphas = sorted(data["runs"], key=float)
    retention, ring = [], []
    for alpha in alphas:
        metrics = data["runs"][alpha]["metrics"]
        retention.append(np.mean([value["r"] for value in metrics.values()]))
        ring.append(np.mean([value["ring_r2"] for value in metrics.values()]))
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.5), constrained_layout=True)
    axes[0].plot(alphas, retention, marker="o", color=INK)
    axes[0].set_ylim(0.98, 1.01)
    axes[0].set_ylabel("mean retention")
    axes[0].set_title("DFT control: retention")
    axes[1].plot(alphas, ring, marker="s", color=ACCENT)
    axes[1].set_ylim(0.98, 1.001)
    axes[1].set_ylabel("mean ring $R^2$")
    axes[1].set_title("DFT control: geometry")
    for axis in axes:
        axis.set_xlabel("cross-bin coupling $\\alpha$")
    return fig


def plot_toy(data: dict) -> plt.Figure:
    """Held-out band retention and ring fit for the SimTFM diet."""
    apply_style()
    alphas = sorted(data["runs"], key=float)
    bands = sorted(data["runs"][alphas[0]]["metrics"], key=float)
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.7), constrained_layout=True)
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(alphas)))
    for alpha, color in zip(alphas, colors, strict=True):
        metrics = data["runs"][alpha]["metrics"]
        retention = [metrics[band]["r"] for band in bands]
        ring = [metrics[band]["ring_r2"] for band in bands]
        axes[0].plot(bands, retention, marker="o", color=color, label=f"α={alpha}")
        axes[1].plot(bands, ring, marker="s", color=color, label=f"α={alpha}")
    axes[0].axhline(0.5, color=ACCENT, ls=(0, (2, 2)), lw=0.8)
    axes[0].set_ylabel("energy retention $r$")
    axes[0].set_title("Train {4,8}: held-out bands")
    axes[1].set_ylabel("last-layer ring $R^2$")
    axes[1].set_title("Ring fit")
    for axis in axes:
        axis.set_xlabel("band $b$")
        axis.legend(fontsize=6)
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
    parser.add_argument("--dft", type=Path, default=HERE.parent / "outputs/dft.json")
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
    save_figure(plot_dft(json.loads(args.dft.read_text())), args.output_dir / "dft.png")
    save_figure(plot_toy(json.loads(args.toy.read_text())), args.output_dir / "toy.png")
    save_figure(
        plot_aliasing(json.loads(args.aliasing.read_text())),
        args.output_dir / "aliasing.png",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
