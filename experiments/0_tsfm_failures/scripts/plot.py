"""Plot the pure-tone retention census."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gap.plotting import (  # noqa: E402
    MODEL_COLORS,
    MODEL_LABELS,
    MUTED,
    TEXT_WIDTH,
    apply_style,
    save_figure,
)

MARKERS = {"timesfm": "o", "bolt": "s", "timestral": "^"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=Path("outputs/census.json"))
    ap.add_argument("--output", type=Path, default=Path("figs/retention_vs_band.png"))
    args = ap.parse_args(argv)

    apply_style()
    data = json.loads(args.input.read_text())
    bands = data["design"]["bands"]
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.65), constrained_layout=True)

    for name, result in data["models"].items():
        color = MODEL_COLORS[name]
        marker = MARKERS[name]
        summary = result["bands"]
        r = [summary[str(b)]["r_mean"] for b in bands]
        r_sd = [summary[str(b)]["r_sd"] for b in bands]
        dk = [summary[str(b)]["dk_mean"] for b in bands]
        axes[0].errorbar(
            bands,
            r,
            yerr=r_sd,
            marker=marker,
            color=color,
            label=MODEL_LABELS[name],
            capsize=1.5,
            elinewidth=0.7,
        )
        axes[1].plot(bands, dk, marker=marker, color=color, label=MODEL_LABELS[name])

    axes[0].axhline(1.0, color=MUTED, lw=0.8, ls=(0, (2, 2)))
    axes[0].set_ylim(-0.05, 1.1)
    axes[0].set_xlabel("band b (cycles / 32 samples)")
    axes[0].set_ylabel("energy retention r")
    axes[0].set_title("Energy retention")
    axes[0].set_xticks(bands)

    axes[1].axhline(0.0, color=MUTED, lw=0.8, ls=(0, (2, 2)))
    axes[1].set_xlabel("band b (cycles / 32 samples)")
    axes[1].set_ylabel(r"mean $|\hat{k}-1|$")
    axes[1].set_title("Phase-aware amplitude error")
    axes[1].set_xticks(bands)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(data["models"]))

    save_figure(fig, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
