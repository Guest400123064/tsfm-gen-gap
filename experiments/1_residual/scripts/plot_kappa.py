"""Plot per-model complex frequency responses."""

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
    COLUMN_WIDTH,
    MODEL_COLORS,
    MODEL_LABELS,
    MODEL_LINESTYLES,
    apply_style,
    save_figure,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--input", type=Path, default=HERE.parent / "outputs/kappa.json"
    )
    parser.add_argument("--output", type=Path, default=HERE.parent / "figs/kappa.png")
    args = parser.parse_args(argv)

    data = json.loads(args.input.read_text())
    apply_style()
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(COLUMN_WIDTH, COLUMN_WIDTH),
        sharex=True,
        constrained_layout=True,
    )
    for name, result in data["models"].items():
        bands = np.asarray([cell["b"] for cell in result["bands"]])
        gains = np.asarray([cell["abs_kappa"] for cell in result["bands"]])
        phases = np.asarray([cell["arg_kappa_deg"] for cell in result["bands"]])
        style = {
            "color": MODEL_COLORS[name],
            "ls": MODEL_LINESTYLES[name],
            "lw": 1.3,
        }
        axes[0].plot(bands, gains, **style, label=MODEL_LABELS[name])
        axes[1].plot(bands, phases, **style)
    axes[0].set_ylim(-0.05, 1.12)
    axes[0].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axes[0].set_ylabel(r"$|\hat{\kappa}_b|$")
    axes[0].set_title("(a) Amplitude gain", loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncol=2,
        handlelength=2.0,
        columnspacing=0.8,
    )
    axes[1].set_ylim(-180, 180)
    axes[1].set_yticks([-180, -90, 0, 90, 180])
    axes[1].set_ylabel(r"$\arg\hat{\kappa}_b$ (deg)")
    axes[1].set_title("(b) Phase offset", loc="left")
    axes[1].set_xlabel("Band $b$ (cycles per 32 samples)")
    axes[1].set_xlim(0.25, 15)
    axes[1].set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
    save_figure(fig, args.output)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
