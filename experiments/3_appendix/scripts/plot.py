"""Plot spectral, toy, and aliasing appendix controls."""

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
            axes[1].plot(data[band]["magnitude"], marker="o", color=color, label=label)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("DFT bin")
    axes[1].set_ylabel("mean magnitude")
    axes[1].set_title("Patch spectrum")
    axes[1].legend(fontsize=6)
    return fig


def plot_toy(data: dict) -> plt.Figure:
    """Mean natural retention and ring fit across training seeds."""
    apply_style()
    bands = data["design"]["natural_bands"]
    keys = [f"{band:g}" for band in bands]
    runs = list(data["runs"].values())
    retention = np.asarray(
        [[run["natural"][band]["r"] for band in keys] for run in runs]
    )
    ring = np.asarray(
        [[run["natural"][band]["ring_r2"] for band in keys] for run in runs]
    )
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.7), constrained_layout=True)
    for values, axis, label in (
        (retention, axes[0], "energy retention $r$"),
        (ring, axes[1], "last-layer ring $R^2$"),
    ):
        axis.errorbar(bands, values.mean(0), yerr=values.std(0), marker="o", color=INK)
        axis.set_xlabel("band $b$")
        axis.set_ylabel(label)
    axes[0].axhline(0.5, color=ACCENT, ls=(0, (2, 2)), lw=0.8)
    axes[0].set_title("Natural continuation")
    axes[1].set_title("Ring geometry")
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
    return fig


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "figs")
    args = parser.parse_args(argv)
    inputs = HERE.parent / "outputs"
    for name, function in (
        ("spectral", plot_spectral),
        ("toy", plot_toy),
        ("aliasing", plot_aliasing),
    ):
        save_figure(
            function(json.loads((inputs / f"{name}.json").read_text())),
            args.output_dir / f"{name}.png",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
