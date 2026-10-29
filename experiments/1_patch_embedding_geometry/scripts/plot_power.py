"""Plot tokenizer harmonic geometry over an input-power sweep."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gap.plotting import MUTED, TEXT_WIDTH, apply_style, save_figure  # noqa: E402


def power_scaling(arrays: np.lib.npyio.NpzFile) -> plt.Figure:
    bands = arrays["bands"]
    powers = arrays["powers"]
    cmap = plt.colormaps["viridis"]
    norm = Normalize(vmin=bands.min(), vmax=bands.max())
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 5.2), constrained_layout=True)
    reference = int(np.argmin(np.abs(powers - 1)))

    for i, band in enumerate(bands):
        color = cmap(norm(band))
        axes[0, 0].loglog(powers, arrays["radii"][i], color=color)
        axes[0, 1].loglog(powers, arrays["center_norms"][i], color=color)
        axes[1, 0].semilogx(powers, arrays["plane_cos"][i], color=color)
        axes[1, 1].semilogx(powers, arrays["harmonic_r2"][i], color=color)
    axes[0, 0].loglog(
        powers,
        arrays["radii"][0, reference] * np.sqrt(powers),
        color=MUTED,
        ls=(0, (2, 2)),
        label="slope 0.5",
    )
    axes[0, 0].set_title("Harmonic radius")
    axes[0, 0].set_ylabel("RMS radius")
    axes[0, 0].legend()
    axes[0, 1].set_title("Center displacement from origin")
    axes[0, 1].set_ylabel("center norm")
    axes[1, 0].set_title("Plane agreement with unit power")
    axes[1, 0].set_ylabel("principal cosine")
    axes[1, 0].set_ylim(0, 1.02)
    axes[1, 1].set_title("Held-out harmonic reconstruction")
    axes[1, 1].set_ylabel("$R^2$")
    for ax in axes.flat:
        ax.set_xlabel("input power")
        ax.grid(True)
    fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, label="band b", pad=0.02
    )
    return fig


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-npz", type=Path, default=Path("outputs/power.npz"))
    ap.add_argument("--output-dir", type=Path, default=Path("figs"))
    args = ap.parse_args(argv)
    apply_style()
    with np.load(args.input_npz) as arrays:
        save_figure(power_scaling(arrays), args.output_dir / "power_scaling.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
