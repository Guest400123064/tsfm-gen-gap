"""Plot the pure-tone retention census."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=Path("outputs/census.json"))
    ap.add_argument("--output", type=Path, default=Path("figs/retention_vs_band.png"))
    args = ap.parse_args(argv)

    data = json.loads(args.input.read_text())
    bands = data["design"]["bands"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)

    styles = {
        "timesfm": ("o", "C0"),
        "bolt": ("s", "C1"),
        "timestral": ("^", "C2"),
    }
    for name, result in data["models"].items():
        marker, color = styles.get(name, ("o", None))
        summary = result["bands"]
        r = [summary[str(b)]["r_mean"] for b in bands]
        r_sd = [summary[str(b)]["r_sd"] for b in bands]
        dk = [summary[str(b)]["dk_mean"] for b in bands]
        axes[0].errorbar(
            bands, r, yerr=r_sd, marker=marker, color=color, label=name, capsize=2
        )
        axes[1].plot(bands, dk, marker=marker, color=color, label=name)

    axes[0].axhline(1.0, color="0.7", lw=0.8, ls=":")
    axes[0].set_ylim(-0.05, 1.1)
    axes[0].set_xlabel("band b (cycles / 32 samples)")
    axes[0].set_ylabel("retention r")
    axes[0].set_title("pure-tone retention")
    axes[0].legend(fontsize=8)

    axes[1].axhline(0.0, color="0.7", lw=0.8, ls=":")
    axes[1].set_xlabel("band b (cycles / 32 samples)")
    axes[1].set_ylabel("mean delta k")
    axes[1].set_title("phase-aware error")
    axes[1].legend(fontsize=8)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    plt.close(fig)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
