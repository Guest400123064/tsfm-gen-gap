"""Plot forecast examples and energy/phase errors from the saved census."""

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

EXAMPLES = {"timesfm": (4, 5), "bolt": (2, 5), "timestral": (4, 10)}
PHASE_FLOOR = 0.05


def forecast_figure(data: dict, arrays: np.lib.npyio.NpzFile) -> plt.Figure:
    bands = data["design"]["bands"]
    n_phase = data["design"]["n_phase"]
    horizon = data["design"]["horizon"]
    n_context = 64
    models = [name for name in EXAMPLES if name in data["models"]]
    fig, axes = plt.subplots(
        2,
        len(models),
        figsize=(TEXT_WIDTH, 4.1),
        sharex=True,
        sharey=True,
        constrained_layout=True,
        squeeze=False,
    )

    for col, name in enumerate(models):
        result = data["models"][name]
        ctx = result["context"]
        pred = arrays[f"{name}_pred"]
        color = MODEL_COLORS[name]
        examples = zip(("working", "failing"), EXAMPLES[name], strict=True)
        for row, (kind, b) in enumerate(examples):
            ax = axes[row, col]
            index = bands.index(b) * n_phase
            forecast = pred[index]
            t = np.arange(horizon)
            dense_t = np.linspace(-n_context, horizon, 2000)
            actual = np.sqrt(2.0) * np.cos(2 * np.pi * b * (dense_t + ctx) / 32)
            is_context = dense_t < 0

            ax.axvspan(-0.5, horizon, color="#F5F5F5", zorder=0)
            ax.plot(dense_t[is_context], actual[is_context], color=MUTED, lw=1.1)
            ax.plot(dense_t[~is_context], actual[~is_context], color=INK, lw=1.7)
            ax.plot(t, forecast, color=color, lw=1.5)
            ax.axvline(0, color=MUTED, lw=0.7, ls=(0, (2, 2)), zorder=1)
            title = f"{MODEL_LABELS[name]}\n" if row == 0 else ""
            ax.set_title(f"{title}{kind} · b = {b}")
            ax.set_ylabel("amplitude" if col == 0 else "")
            ax.text(
                0.03,
                0.04,
                f"r = {result['bands'][str(b)]['r_mean']:.2f}",
                transform=ax.transAxes,
                color=color,
                fontsize=7,
                fontweight="bold",
            )
            ax.set_xlabel("forecast step" if row == 1 else "")
            ax.set_xlim(-n_context, horizon)
            ax.set_xticks([-64, -32, 0, 16, 32])
            ax.set_ylim(-1.75, 1.75)

    handles = [
        plt.Line2D([], [], color=MUTED, label="context"),
        plt.Line2D([], [], color=INK, label="actual"),
        plt.Line2D([], [], color=ACCENT, label="forecast (model colors)"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=3)
    return fig


def error_figure(data: dict) -> plt.Figure:
    bands = data["design"]["bands"]
    models = [name for name in EXAMPLES if name in data["models"]]
    fig, axes = plt.subplots(
        2,
        len(models),
        figsize=(TEXT_WIDTH, 4.2),
        sharex=True,
        sharey="row",
        constrained_layout=True,
        squeeze=False,
    )

    for col, name in enumerate(models):
        result = data["models"][name]
        color = MODEL_COLORS[name]
        retention = []
        phase_error = []
        for b in bands:
            cells = [c for c in result["cells"] if c["b"] == b]
            retention.append(np.mean([c["r"] for c in cells]))
            errors = [
                abs(np.angle(complex(c["khat_real"], c["khat_imag"]))) for c in cells
            ]
            phase_error.append(np.rad2deg(np.mean(errors)))
        retention = np.asarray(retention)
        phase_error = np.asarray(phase_error)
        reliable = retention >= PHASE_FLOOR

        energy_ax, phase_ax = axes[:, col]
        energy_ax.axhline(1, color=MUTED, lw=0.8, ls=(0, (2, 2)))
        energy_ax.plot(bands, retention, marker="o", color=color)
        energy_ax.set_ylim(-0.04, 1.12)
        energy_ax.set_title(MODEL_LABELS[name])
        energy_ax.set_ylabel("energy retention r" if col == 0 else "")

        phase_ax.axhline(0, color=MUTED, lw=0.8)
        phase_ax.plot(
            bands,
            np.where(reliable, phase_error, np.nan),
            marker="o",
            color=color,
        )
        phase_ax.scatter(
            np.asarray(bands)[~reliable],
            phase_error[~reliable],
            s=22,
            facecolors="none",
            edgecolors=MUTED,
            linewidths=0.8,
        )
        phase_ax.set_ylim(-5, 185)
        phase_ax.set_yticks([0, 90, 180])
        phase_ax.set_xlabel("band b (cycles / 32 samples)")
        phase_ax.set_ylabel("mean |phase error| (deg)" if col == 0 else "")
        phase_ax.set_xticks(bands)

    fig.text(
        0.5,
        -0.025,
        f"Open grey markers: r < {PHASE_FLOOR:.2f}; phase is weakly identified.",
        ha="center",
        color=MUTED,
        fontsize=7,
    )
    return fig


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-json", type=Path, default=Path("outputs/census.json"))
    ap.add_argument("--input-npz", type=Path, default=Path("outputs/census.npz"))
    ap.add_argument("--output-dir", type=Path, default=Path("figs"))
    args = ap.parse_args(argv)

    apply_style()
    data = json.loads(args.input_json.read_text())
    with np.load(args.input_npz) as arrays:
        save_figure(
            forecast_figure(data, arrays), args.output_dir / "forecast_examples.png"
        )
    save_figure(error_figure(data), args.output_dir / "error_decomposition.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
