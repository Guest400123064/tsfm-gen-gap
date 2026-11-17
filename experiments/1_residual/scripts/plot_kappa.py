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
from gap.plotting import MODEL_COLORS, TEXT_WIDTH, apply_style, save_figure  # noqa: E402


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
        2, 1, figsize=(TEXT_WIDTH, 3.0), sharex=True, constrained_layout=True
    )
    for name, result in data["models"].items():
        bands = np.asarray([cell["b"] for cell in result["bands"]])
        gains = np.asarray([cell["abs_kappa"] for cell in result["bands"]])
        phases = np.asarray([cell["arg_kappa_deg"] for cell in result["bands"]])
        axes[0].plot(bands, gains, color=MODEL_COLORS[name], lw=1.0, label=name)
        axes[1].plot(bands, phases, color=MODEL_COLORS[name], lw=1.0)
    axes[0].set_ylabel("|κ|")
    axes[1].set_ylabel("arg κ (deg)")
    axes[1].set_xlabel("band (cycles per 32 samples)")
    axes[0].legend(frameon=False, ncol=3, fontsize=7)
    axes[0].set_title("Forecast-only frequency response", loc="left")
    save_figure(fig, args.output)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
