"""Plot the axial/tangential p20 intervention response matrices."""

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

from gap.plotting import INK, TEXT_WIDTH, apply_style, save_figure  # noqa: E402

EPS = "0.05"


def plot_intervention(data: dict) -> plt.Figure:
    """One 2x2 response matrix per band at the chosen perturbation size."""
    apply_style()
    bands = [f"{float(band):g}" for band in data["design"]["bands"]]
    n_band = len(bands)
    n_col = min(4, n_band)
    n_row = int(np.ceil(n_band / n_col))
    fig, axes = plt.subplots(
        n_row,
        n_col,
        figsize=(TEXT_WIDTH, 1.55 * n_row + 0.55),
        constrained_layout=True,
        squeeze=False,
    )
    flat_axes = axes.ravel()
    image = None
    for ax in flat_axes[n_band:]:
        ax.axis("off")
    for ax, band in zip(flat_axes, bands, strict=False):
        record = data["bands"][band]
        eps = EPS if EPS in record["matrix"] else next(iter(record["matrix"]))
        matrix = record["matrix"][eps]
        values = np.asarray(
            [
                [matrix["radial_gain"], matrix["radial_phase"]],
                [matrix["tangent_gain"], matrix["tangent_phase"]],
            ]
        )
        image = ax.imshow(values, cmap="RdBu_r", vmin=-0.1, vmax=1.05, origin="upper")
        ax.set_xticks([0, 1], ["log|z|", "arg z"], fontsize=5)
        ax.set_yticks([0, 1], ["radial", "tangent"], fontsize=5)
        ax.grid(False)
        for row in range(2):
            for column in range(2):
                value = values[row, column]
                ax.text(
                    column,
                    row,
                    f"{value:+.3f}",
                    ha="center",
                    va="center",
                    fontsize=5.5,
                    color="white" if abs(value) > 0.55 else INK,
                )
        ring = record["geometry"]["harmonic_r2"]
        retention = record["baseline"]["r_mean"]
        ax.set_title(f"b={band}  ring {ring:.2f}  r {retention:.2f}", fontsize=6)
    colorbar = fig.colorbar(
        image, ax=flat_axes[:n_band].tolist(), pad=0.012, fraction=0.025
    )
    colorbar.set_label("central response per relative $\\epsilon$", fontsize=6)
    fig.suptitle(
        "p20 radial/tangential intervention ($\\epsilon=0.05$ ring radius)",
        fontsize=8,
    )
    return fig


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--input",
        type=Path,
        default=HERE.parent / "outputs/intervention.json",
    )
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "figs/intervention.png"
    )
    args = parser.parse_args(argv)
    data = json.loads(args.input.read_text())
    save_figure(plot_intervention(data), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
