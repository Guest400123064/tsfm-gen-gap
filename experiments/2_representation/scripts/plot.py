"""Plot ring geometry, capacity, decoding, and layer robustness results."""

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

CANONICAL = ["4", "5", "5.3", "7", "8", "10.3"]


def plot_geometry(data: dict, advance: dict) -> plt.Figure:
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
    natural_r = {
        float(cell["b"]): cell["r_mean"] for cell in advance["cells"] if cell["natural"]
    }
    failing = np.asarray([natural_r.get(float(band), np.inf) < 0.5 for band in bands])

    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.9), constrained_layout=True)
    axes[0].plot(bands, p0, color=MUTED, lw=0.8, label="tokenizer")
    axes[0].plot(bands, p20, color=INK, lw=1.0, label="last layer")
    axes[0].scatter(
        bands[failing],
        p20[failing],
        color=ACCENT,
        s=18,
        zorder=3,
        label="natural $r<0.5$",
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


def plot_capacity(data: dict) -> plt.Figure:
    """Landmark and PCA capacity against the model's own retention."""
    apply_style()
    records = data["bands"]
    bands = sorted(records, key=float)
    x = np.arange(len(bands))
    p0 = np.asarray([records[band]["p0"]["landmark"]["r2"] for band in bands])
    landmark = np.asarray([records[band]["p20"]["landmark"]["r2"] for band in bands])
    pca2 = np.asarray([records[band]["p20"]["pca2"]["r2"] for band in bands])
    pca4 = np.asarray([records[band]["p20"]["pca4"]["r2"] for band in bands])
    model = np.asarray([records[band]["model_r"] for band in bands])
    failing = model < 0.5

    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 3.0), constrained_layout=True)
    axes[0].plot(x, p0, color=MUTED, lw=0.9, label="p0 landmark")
    axes[0].plot(x, landmark, marker="o", color=INK, lw=1.0, label="p20 landmark")
    axes[0].plot(x, pca2, marker="s", color=ACCENT, lw=0.9, label="p20 PCA2")
    axes[0].plot(x, pca4, marker="^", color="#0072B2", lw=0.9, label="p20 PCA4")
    axes[0].scatter(
        x[failing],
        landmark[failing],
        facecolors="none",
        edgecolors=ACCENT,
        s=32,
        linewidths=0.9,
        zorder=4,
        label="natural $r<0.5$",
    )
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("held-out $R^2$")
    axes[0].set_title("Capacity across bands")
    axes[0].legend(fontsize=6, ncol=2)

    axes[1].scatter(landmark, model, color=ACCENT, s=20, label="p20 landmark")
    axes[1].scatter(pca2, model, color=INK, s=20, marker="s", label="p20 PCA2")
    for index, band in enumerate(bands):
        if float(band) in (5, 7, 10, 15):
            axes[1].annotate(
                f"b{band}", (landmark[index], model[index]), fontsize=6, color=MUTED
            )
    axes[1].set_xlim(-0.05, 1.05)
    axes[1].set_ylim(-0.05, 1.1)
    axes[1].set_xlabel("probe $R^2$")
    axes[1].set_ylabel("model retention $r$")
    axes[1].set_title("Probe vs behaviour")
    axes[1].legend(fontsize=6)
    axes[0].set_xticks(x[::2])
    axes[0].set_xticklabels([f"{float(band):g}" for band in bands[::2]], fontsize=6)
    axes[0].set_xlabel("band $b$")
    return fig


def plot_decoding(data: dict) -> plt.Figure:
    """Linear/quadratic p20 probes with p0 and shuffle references."""
    apply_style()
    records = data["bands"]
    x = np.arange(len(CANONICAL))
    width = 0.34
    families = [
        ("phase", "Last-patch phase"),
        ("delta", r"Advance $\Delta$: last token"),
        ("target", "Next-window target phasor"),
    ]
    difference_improves = any(
        records[band]["delta"]["p20_diff"]["quadratic"]["score"]["r2"]
        - records[band]["delta"]["p20"]["quadratic"]["score"]["r2"]
        > 0.1
        for band in CANONICAL
    )
    if difference_improves:
        families.append(("delta_diff", r"Advance $\Delta$: token difference"))
    fig, axes = plt.subplots(
        2, 2, figsize=(TEXT_WIDTH, 5.4), sharey=True, constrained_layout=True
    )
    flat_axes = axes.ravel()
    for ax in flat_axes[len(families) :]:
        ax.axis("off")
    for ax, (family, title) in zip(flat_axes, families, strict=False):
        source_family = "delta" if family == "delta_diff" else family
        state = "p20_diff" if family == "delta_diff" else "p20"
        linear = np.asarray(
            [
                records[b][source_family][state]["linear"]["score"]["r2"]
                for b in CANONICAL
            ]
        )
        quadratic = np.asarray(
            [
                records[b][source_family][state]["quadratic"]["score"]["r2"]
                for b in CANONICAL
            ]
        )
        p0 = np.asarray(
            [
                records[b][source_family][
                    "p0_diff" if family == "delta_diff" else "p0"
                ]["quadratic"]["score"]["r2"]
                for b in CANONICAL
            ]
        )
        shuffle = np.asarray(
            [
                records[b][source_family][state]["quadratic"]["shuffle"]["r2"]
                for b in CANONICAL
            ]
        )
        mean = np.asarray(
            [records[b][source_family][state]["mean"]["r2"] for b in CANONICAL]
        )
        ax.bar(x - width / 2, linear, width=width, color=INK, label="p20 linear")
        ax.bar(
            x + width / 2, quadratic, width=width, color=ACCENT, label="p20 quadratic"
        )
        clipped = p0 < -2
        ax.scatter(
            x[~clipped],
            p0[~clipped],
            marker="o",
            facecolors="none",
            edgecolors=MUTED,
            s=18,
            label="p0/p0_diff quadratic",
        )
        ax.scatter(
            x[clipped],
            np.full(clipped.sum(), -2),
            marker="v",
            facecolors="none",
            edgecolors=MUTED,
            s=18,
        )
        for index in np.flatnonzero(clipped):
            ax.annotate(
                f"{p0[index]:.1f}",
                (x[index], -2),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                fontsize=5,
                color=MUTED,
            )
        ax.scatter(x, shuffle, marker="x", color=MUTED, s=16, label="p20 shuffle")
        ax.scatter(x, mean, marker="_", color=MUTED, s=24, label="mean baseline")
        ax.axhline(0, color=MUTED, lw=0.7)
        ax.set_ylim(-2.1, 1.1)
        ax.set_xticks(x, [f"b{b}" for b in CANONICAL], fontsize=6)
        ax.set_title(title, fontsize=8)
        ax.grid(True)
    flat_axes[0].set_ylabel("held-out $R^2$")
    flat_axes[2].set_ylabel("held-out $R^2$")
    handles, labels = flat_axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=5, fontsize=6)
    fig.text(
        0.5,
        -0.015,
        "Open triangles: p0 or p0_diff $R^2<-2$, with actual values annotated.",
        ha="center",
        color=MUTED,
        fontsize=6,
    )
    return fig


def plot_layers(data: dict) -> plt.Figure:
    """Linear advance and target decoding across captured layers."""
    apply_style()
    bands = [f"{float(band):g}" for band in data["design"]["bands"]]
    layers = ["p0", *(f"p{p}" for p in data["design"].get("layers", [5, 10, 15, 20]))]
    families = [
        ("delta", r"Advance $\Delta$ (linear)"),
        ("target", "Target phasor (linear)"),
    ]
    values = {}
    for family, _title in families:
        try:
            values[family] = np.asarray(
                [
                    [
                        data["bands"][band]["layers"][family][layer]["linear"]["score"][
                            "r2"
                        ]
                        for band in bands
                    ]
                    for layer in layers
                ]
            )
        except KeyError as error:
            raise KeyError(
                "layers.png needs a decoding.json rerun with the layer probes"
            ) from error

    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.6), constrained_layout=True)
    image = None
    for ax, (family, title) in zip(axes, families, strict=True):
        image = ax.imshow(
            values[family],
            cmap="viridis",
            vmin=-0.2,
            vmax=1.0,
            origin="upper",
            aspect="auto",
        )
        ax.set_xticks(np.arange(len(bands)), [f"b{band}" for band in bands], fontsize=6)
        ax.set_yticks(np.arange(len(layers)), layers, fontsize=6)
        ax.grid(False)
        ax.set_title(title, fontsize=8)
        for row in range(len(layers)):
            for column in range(len(bands)):
                value = values[family][row, column]
                ax.text(
                    column,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=4.8,
                    color="white" if value < 0.55 else INK,
                )
    colorbar = fig.colorbar(image, ax=axes, pad=0.012, fraction=0.025)
    colorbar.set_label("held-out $R^2$", fontsize=6)
    return fig


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--capacity", type=Path, default=HERE.parent / "outputs/capacity.json"
    )
    parser.add_argument(
        "--geometry", type=Path, default=HERE.parent / "outputs/geometry.json"
    )
    parser.add_argument(
        "--advance",
        type=Path,
        default=ROOT / "experiments/0_failure/outputs/advance.json",
    )
    parser.add_argument(
        "--decoding", type=Path, default=HERE.parent / "outputs/decoding.json"
    )
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "figs")
    args = parser.parse_args(argv)

    save_figure(
        plot_geometry(
            json.loads(args.geometry.read_text()), json.loads(args.advance.read_text())
        ),
        args.output_dir / "geometry.png",
    )
    save_figure(
        plot_capacity(json.loads(args.capacity.read_text())),
        args.output_dir / "capacity.png",
    )
    decoding = json.loads(args.decoding.read_text())
    save_figure(
        plot_decoding(decoding),
        args.output_dir / "decoding.png",
    )
    save_figure(
        plot_layers(decoding),
        args.output_dir / "layers.png",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
