"""Plot per-model appendix galleries for every probed pure-tone band."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from diagnostics import EXAMPLES, forecast_panel  # noqa: E402

from gap.plotting import (  # noqa: E402
    INK,
    MODEL_COLORS,
    MODEL_LABELS,
    MUTED,
    TEXT_WIDTH,
    apply_style,
    save_figure,
)


def gallery_figure(name: str, data: dict, arrays: np.lib.npyio.NpzFile) -> plt.Figure:
    bands = data["design"]["bands"]
    n_phase = data["design"]["n_phase"]
    result = data["models"][name]
    pred = arrays[f"{name}_pred"]
    color = MODEL_COLORS[name]
    n_cols = 4
    n_rows = math.ceil(len(bands) / n_cols)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(TEXT_WIDTH, 1.65 * n_rows + 0.35),
        sharex=True,
        sharey=True,
        constrained_layout=True,
        squeeze=False,
    )

    for index, b in enumerate(bands):
        ax = axes.flat[index]
        row = index * n_phase
        forecast_panel(ax, b, result["context"], pred[row], color, n_context=32)
        r = result["bands"][str(b)]["r_mean"]
        ax.set_title(f"b = {b} · r = {r:.2f}", fontsize=8)
        ax.set_xticks([-32, 0, 32])
        ax.set_ylim(-2.1, 2.1)
        ax.set_xlabel("forecast step" if index >= len(bands) - n_cols else "")
        ax.set_ylabel("amplitude" if index % n_cols == 0 else "")

    for ax in axes.flat[len(bands) :]:
        ax.remove()

    handles = [
        plt.Line2D([], [], color=MUTED, label="context"),
        plt.Line2D([], [], color=INK, label="actual"),
        plt.Line2D([], [], color=color, label="forecast"),
    ]
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncol=3,
        title=MODEL_LABELS[name],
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
        for name in EXAMPLES:
            if name in data["models"]:
                fig = gallery_figure(name, data, arrays)
                save_figure(fig, args.output_dir / f"appendix_{name}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
