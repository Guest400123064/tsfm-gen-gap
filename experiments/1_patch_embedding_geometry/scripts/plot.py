"""Plot harmonic patch geometry and its frequency continuity."""

from __future__ import annotations

import argparse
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

LAYER_COLORS = (INK, ACCENT)


def ring_atlas(arrays: np.lib.npyio.NpzFile) -> plt.Figure:
    bands = arrays["bands"]
    phases = arrays["phases"]
    selected = [b for b in (4.5, 7, 8) if b in bands]
    fig, axes = plt.subplots(
        2, len(selected), figsize=(TEXT_WIDTH, 4.8), constrained_layout=True
    )
    for row, prefix in enumerate(("", "last_")):
        for col, band in enumerate(selected):
            ax = axes[row, col]
            i = int(np.argmin(np.abs(bands - band)))
            z = arrays[f"{prefix}coordinates"][i]
            closed = np.vstack([z, z[0]])
            ellipse = arrays[f"{prefix}ellipse"][i]
            fit = (ellipse @ np.vstack([np.cos(phases), np.sin(phases)])).T
            fit = np.vstack([fit, fit[0]])
            ax.plot(fit[:, 0], fit[:, 1], color=MUTED, lw=0.8, ls=(0, (2, 2)))
            points = ax.scatter(
                z[:, 0], z[:, 1], c=phases, s=10, cmap="twilight", zorder=2
            )
            quarter = len(phases) // 4
            ax.scatter(
                z[[0, quarter, 2 * quarter], 0],
                z[[0, quarter, 2 * quarter], 1],
                c=INK,
                s=18,
                zorder=3,
            )
            ax.scatter(
                z[3 * quarter, 0],
                z[3 * quarter, 1],
                facecolors="none",
                edgecolors=ACCENT,
                s=28,
                zorder=3,
            )
            ax.plot(closed[:, 0], closed[:, 1], color=MUTED, lw=0.4, zorder=1)
            ax.set_title(
                f"b={band:g} | $q_2$={arrays[f'{prefix}top2_share'][i]:.3f} | "
                f"$R^2$={arrays[f'{prefix}harmonic_r2'][i]:.3f}"
            )
            ax.set_xlabel("harmonic plane 1")
            if col == 0:
                ax.set_ylabel(
                    f"{'Tokenizer' if row == 0 else 'Last layer'}\nharmonic plane 2"
                )
            ax.set_aspect("equal")
            ax.grid(True)
    fig.colorbar(
        points,
        ax=axes,
        label="phase",
        pad=0.02,
        ticks=[0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi],
    )
    return fig


def frequency_trajectories(arrays: np.lib.npyio.NpzFile) -> plt.Figure:
    bands = arrays["bands"]
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 3.2), constrained_layout=True)
    for ax, prefix, title in zip(
        axes, ("", "last_"), ("Tokenizer", "Last layer"), strict=True
    ):
        z = arrays[f"{prefix}landmark_pca"]
        center = arrays[f"{prefix}center_pca"]
        for phase in range(4):
            ax.plot(z[:, phase, 0], z[:, phase, 1], color=MUTED, lw=0.4)
            points = ax.scatter(
                z[:, phase, 0], z[:, phase, 1], c=bands, s=5, cmap="viridis"
            )
        ax.plot(center[:, 0], center[:, 1], color=ACCENT, lw=1.2, label="center")
        ax.set_title(f"{title}: landmark-fitted PCA")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.grid(True)
        ax.legend()
    fig.colorbar(points, ax=axes, label="band b", pad=0.02)
    return fig


def frequency_continuity(arrays: np.lib.npyio.NpzFile) -> plt.Figure:
    bands = arrays["bands"]
    mids = (bands[:-1] + bands[1:]) / 2
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 5.0), constrained_layout=True)
    for prefix, label, color in zip(
        ("", "last_"), ("Tokenizer", "Last layer"), LAYER_COLORS, strict=True
    ):
        axes[0, 0].plot(mids, arrays[f"{prefix}plane_cos"], color=color, label=label)
        axes[0, 1].plot(
            bands[1:-1],
            arrays[f"{prefix}center_tangents"],
            color=color,
            ls=(0, (2, 2)),
        )
        landmark = arrays[f"{prefix}landmark_tangents"]
        axes[0, 1].plot(bands[1:-1], np.median(landmark, axis=0), color=color)
        axes[0, 1].fill_between(
            bands[1:-1],
            landmark.min(axis=0),
            landmark.max(axis=0),
            color=color,
            alpha=0.1,
        )
        axes[1, 0].plot(bands, arrays[f"{prefix}harmonic_r2"], color=color)
    axes[1, 1].plot(bands, arrays["cross_plane_cos"], color=ACCENT)

    axes[0, 0].set_title("Adjacent-frequency plane agreement")
    axes[0, 0].set_ylabel("principal cosine")
    axes[0, 0].legend()
    axes[0, 1].set_title("Path tangent agreement")
    axes[0, 1].set_ylabel("cosine")
    axes[1, 0].set_title("Held-out harmonic reconstruction")
    axes[1, 0].set_ylabel("$R^2$")
    axes[1, 0].axhline(1, color=MUTED, lw=0.7, ls=(0, (2, 2)))
    axes[1, 1].set_title("Tokenizer-to-last plane agreement")
    axes[1, 1].set_ylabel("principal cosine")
    axes[1, 1].set_ylim(0, 1.02)
    for ax in axes.flat:
        ax.set_xlabel("band b")
        ax.grid(True)
    return fig


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-npz", type=Path, default=Path("outputs/geometry.npz"))
    ap.add_argument("--output-dir", type=Path, default=Path("figs"))
    args = ap.parse_args(argv)
    apply_style()
    with np.load(args.input_npz) as arrays:
        save_figure(ring_atlas(arrays), args.output_dir / "ring_atlas.png")
        save_figure(
            frequency_trajectories(arrays),
            args.output_dir / "frequency_trajectories.png",
        )
        save_figure(
            frequency_continuity(arrays), args.output_dir / "frequency_continuity.png"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
