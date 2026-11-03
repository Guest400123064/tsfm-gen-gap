"""Plot ring geometry and readout alignment."""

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


def plot_geometry(data: dict) -> plt.Figure:
    """Tokenizer vs last-layer harmonic fit across bands."""
    apply_style()
    records = data["bands"]
    bands = np.asarray([record["b"] for record in records])
    p0 = np.asarray([record["p0"]["harmonic_r2"] for record in records])
    p20 = np.asarray([record["p20"]["harmonic_r2"] for record in records])
    top2 = np.asarray([record["p20"]["top2_share"] for record in records])
    angle = np.asarray(
        [record.get("p20_plane_angle_prev", np.nan) for record in records]
    )
    failing = np.asarray(
        [float(band).is_integer() and int(band) in FAILING for band in bands]
    )

    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.9), constrained_layout=True)
    axes[0].plot(bands, p0, color=MUTED, lw=0.8, label="tokenizer")
    axes[0].plot(bands, p20, color=INK, lw=1.0, label="last layer")
    axes[0].scatter(
        bands[failing],
        p20[failing],
        color=ACCENT,
        s=18,
        zorder=3,
        label="integer failure",
    )
    axes[0].axhline(1.0, color=MUTED, lw=0.7, ls=(0, (2, 2)))
    axes[0].set_ylim(-1.1, 1.05)
    axes[0].set_ylabel("harmonic $R^2$")
    axes[0].set_title("Ring fit on held-out phases")
    axes[0].legend(fontsize=6)

    axes[1].plot(bands, top2, color=INK, lw=1.0, label="top-2 share")
    axes[1].plot(
        bands,
        np.where(np.isfinite(angle), np.cos(angle), np.nan),
        color=ACCENT,
        lw=0.9,
        label=r"$\cos$ adjacent plane angle",
    )
    axes[1].set_ylim(-0.1, 1.02)
    axes[1].set_ylabel("share / cosine")
    axes[1].set_title("Low-dimensionality and continuity")
    axes[1].legend(fontsize=6)
    for axis in axes:
        axis.set_xlabel("band $b$ (cycles / 32 samples)")
    return fig


def plot_readout(data: dict) -> plt.Figure:
    """Principal cosines, ring energy, and local Jacobian alignment."""
    apply_style()
    records = data["bands"]
    bands = sorted(records, key=float)
    labels = [f"b{band}" for band in bands]
    cosine = np.asarray([np.mean(records[band]["principal_cos"]) for band in bands])
    energy = np.asarray([records[band]["ring_energy_in_Rb"] for band in bands])
    local = np.asarray([records[band]["local_row_cos_median"] for band in bands])
    x = np.arange(len(bands))

    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.8), constrained_layout=True)
    width = 0.26
    axes[0].bar(x - width, cosine, width=width, color=INK, label="principal cosine")
    axes[0].bar(x, energy, width=width, color=ACCENT, label="ring energy")
    axes[0].bar(x + width, local, width=width, color=MUTED, label="local Jacobian")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("score")
    axes[0].set_title("Alignment with the residual readout")
    axes[0].legend(fontsize=6)

    axes[1].plot(x, cosine, marker="o", color=INK, label="principal cosine")
    axes[1].plot(x, energy, marker="s", color=ACCENT, label="ring energy")
    axes[1].plot(x, local, marker="^", color=MUTED, label="local Jacobian")
    axes[1].set_xticks(x, labels)
    axes[1].set_ylim(0, 1.0)
    axes[1].set_ylabel("score")
    axes[1].set_title("Same values, line view")
    axes[1].legend(fontsize=6)
    return fig


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--geometry", type=Path, default=HERE.parent / "outputs/geometry.json"
    )
    parser.add_argument(
        "--readout", type=Path, default=HERE.parent / "outputs/readout.json"
    )
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "figs")
    args = parser.parse_args(argv)

    save_figure(
        plot_geometry(json.loads(args.geometry.read_text())),
        args.output_dir / "geometry.png",
    )
    save_figure(
        plot_readout(json.loads(args.readout.read_text())),
        args.output_dir / "readout.png",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
