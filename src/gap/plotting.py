"""Shared publication plotting style (AAAI double-column dimensions)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt

COLUMN_WIDTH = 3.25
TEXT_WIDTH = 7.0
INK = "#262626"
MUTED = "#999999"
GRID = "#E5E5E5"
ACCENT = "#D55E00"
MODEL_COLORS = {
    "timesfm": "#D55E00",
    "bolt": "#0072B2",
    "timestral": "#009E73",
}
MODEL_LABELS = {
    "timesfm": "TimesFM 2.5",
    "bolt": "Chronos-Bolt",
    "timestral": "Timestral-209M",
}
STYLE: dict[str, Any] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.titleweight": "bold",
    "axes.labelsize": 8,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "lines.linewidth": 1.4,
    "lines.markersize": 4,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def apply_style() -> None:
    """Apply the shared style without third-party plotting dependencies."""
    cast(Any, plt.rcParams).update(STYLE)


def save_figure(fig: plt.Figure, path: Path) -> None:
    """Save a README image and its vector counterpart."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    print(f"wrote {path} and {path.with_suffix('.pdf')}")
