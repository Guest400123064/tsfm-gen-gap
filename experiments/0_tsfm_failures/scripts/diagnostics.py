"""Plot representative working and failing forecasts from the saved census."""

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

EXAMPLES = dict.fromkeys(MODEL_LABELS, (8, 4.5, 7))
KINDS = ("working integer", "working off-grid", "failing integer")


def forecast_panel(
    ax: plt.Axes,
    b: float,
    ctx: int,
    forecast: np.ndarray,
    color: str,
    n_context: int = 64,
) -> None:
    horizon = len(forecast)
    dense_t = np.linspace(-n_context, horizon, 2000)
    actual = np.sqrt(2.0) * np.cos(2 * np.pi * b * (dense_t + ctx) / 32)
    is_context = dense_t < 0

    ax.axvspan(-0.5, horizon, color="#F5F5F5", zorder=0)
    ax.plot(dense_t[is_context], actual[is_context], color=MUTED, lw=1.1)
    ax.plot(dense_t[~is_context], actual[~is_context], color=INK, lw=1.7)
    ax.plot(np.arange(horizon), forecast, color=color, lw=1.5)
    ax.axvline(0, color=MUTED, lw=0.7, ls=(0, (2, 2)), zorder=1)
    ax.set_xlim(-n_context, horizon)


def forecast_figure(data: dict, arrays: np.lib.npyio.NpzFile) -> plt.Figure:
    bands = data["design"]["bands"]
    n_phase = data["design"]["n_phase"]
    models = [name for name in EXAMPLES if name in data["models"]]
    fig, axes = plt.subplots(
        3,
        len(models),
        figsize=(TEXT_WIDTH, 5.8),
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
        examples = zip(KINDS, EXAMPLES[name], strict=True)
        for row, (kind, b) in enumerate(examples):
            ax = axes[row, col]
            index = bands.index(b) * n_phase
            forecast_panel(ax, b, ctx, pred[index], color)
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
            ax.set_xlabel("forecast step" if row == 2 else "")
            ax.set_xticks([-64, -32, 0, 16, 32])
            ax.set_ylim(-1.9, 1.9)

    handles = [
        plt.Line2D([], [], color=MUTED, label="context"),
        plt.Line2D([], [], color=INK, label="actual"),
        plt.Line2D([], [], color=ACCENT, label="forecast (model colors)"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=3)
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
