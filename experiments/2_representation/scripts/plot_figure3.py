"""Figure 3: ring geometry, reader NMSE, and intervention summary."""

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
    BAND_COLORS,
    COLUMN_WIDTH,
    MUTED,
    READER_COLORS,
    apply_style,
    save_figure,
)


def ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    result = np.empty(len(values), dtype=float)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        result[order[start:stop]] = (start + stop - 1) / 2
        start = stop
    return result


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    xr = ranks(np.asarray(x, dtype=float))
    yr = ranks(np.asarray(y, dtype=float))
    return float(np.corrcoef(xr, yr)[0, 1])


def intervention_summary(intervention: dict, geometry: dict) -> dict:
    ring = {
        float(record["b"]): record["p20"]["harmonic_r2"] for record in geometry["bands"]
    }
    rows = []
    for key, record in intervention["bands"].items():
        band = float(key)
        if band not in ring:
            continue
        matrix = record["matrix"]["0.05"]
        rows.append(
            {
                "b": band,
                "ring_r2": ring[band],
                "radial_gain": matrix["radial_gain"],
                "tangent_phase": matrix["tangent_phase"],
                "cross_phase": matrix["radial_phase"],
                "cross_gain": matrix["tangent_gain"],
            }
        )
    ring_values = np.asarray([row["ring_r2"] for row in rows])
    return {
        "n_bands": len(rows),
        "eps": 0.05,
        "rho_ring_vs_abs_tangent_phase": spearman(
            ring_values, np.abs([row["tangent_phase"] for row in rows])
        ),
        "rho_ring_vs_abs_radial_gain": spearman(
            ring_values, np.abs([row["radial_gain"] for row in rows])
        ),
        "median_abs_tangent_phase": float(
            np.median([abs(row["tangent_phase"]) for row in rows])
        ),
        "median_abs_radial_gain": float(
            np.median([abs(row["radial_gain"]) for row in rows])
        ),
        "rows": rows,
    }


def plot_reprojection(data: dict) -> plt.Figure:
    bands = np.asarray(data["design"]["bands"])
    rows = data["bands"]
    baseline = np.asarray([row["baseline_nmse"] for row in rows])
    filtered = np.asarray([row["filtered_nmse"] for row in rows])
    random = np.asarray([row["random_control_nmse"] for row in rows])
    copy = np.isclose(bands % 1, 0)

    apply_style()
    fig, ax = plt.subplots(
        figsize=(COLUMN_WIDTH, COLUMN_WIDTH), constrained_layout=True
    )
    ax.scatter(
        baseline[copy],
        filtered[copy],
        c=BAND_COLORS["copy"],
        s=14,
        alpha=0.85,
        edgecolors="none",
        label="Copy",
        zorder=2,
    )
    ax.scatter(
        baseline[~copy],
        filtered[~copy],
        c=BAND_COLORS["rotation"],
        s=14,
        alpha=0.85,
        edgecolors="none",
        label="Rotation",
        zorder=2,
    )
    ax.scatter(
        baseline,
        random,
        c=MUTED,
        s=12,
        marker="x",
        linewidths=0.7,
        alpha=0.65,
        label="Random control",
        zorder=1,
    )
    limit = max(float(baseline.max()), float(filtered.max()), float(random.max())) * 1.1
    ax.plot([0, limit], [0, limit], color=MUTED, lw=0.7, ls=(0, (4, 2)))
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_xlabel("Baseline NMSE")
    ax.set_ylabel("Filtered NMSE")
    ax.set_title("Off-ring filtering", loc="left")
    ax.legend(loc="lower right")
    return fig


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--geometry", type=Path, default=HERE.parent / "outputs/geometry.json"
    )
    parser.add_argument(
        "--readout", type=Path, default=HERE.parent / "outputs/readout.json"
    )
    parser.add_argument(
        "--intervention", type=Path, default=HERE.parent / "outputs/intervention.json"
    )
    parser.add_argument("--figure", type=Path, default=HERE.parent / "figs/figure3.png")
    parser.add_argument(
        "--summary", type=Path, default=HERE.parent / "outputs/figure3_summary.json"
    )
    args = parser.parse_args(argv)

    geometry = json.loads(args.geometry.read_text())
    readout = json.loads(args.readout.read_text())
    intervention = json.loads(args.intervention.read_text())
    bands = np.asarray(geometry["design"]["bands"])
    layers = geometry["design"]["layers"]
    ring = np.asarray(
        [
            [record[f"p{layer}"]["harmonic_r2"] for record in geometry["bands"]]
            for layer in layers
        ]
    )
    nmse = np.asarray([record["nmse"] for record in geometry["bands"]])
    p20 = np.asarray([record["p20"]["harmonic_r2"] for record in geometry["bands"]])
    reader = {float(cell["b"]): cell for cell in readout["bands"]}
    e_in = np.asarray([reader[float(b)]["e_in_model"] for b in bands])
    within_ring = np.asarray([reader[float(b)]["within"]["ring"] for b in bands])
    within_pca2 = np.asarray([reader[float(b)]["within"]["pca2"] for b in bands])
    within_pca4 = np.asarray([reader[float(b)]["within"]["pca4"] for b in bands])
    pooled = np.asarray([reader[float(b)]["pooled"] for b in bands])
    integer = np.isclose(bands % 1, 0)

    summary = readout["summary"]
    summary["intervention"] = intervention_summary(intervention, geometry)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")

    apply_style()
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(COLUMN_WIDTH, COLUMN_WIDTH * 2.2),
        constrained_layout=True,
    )
    image = axes[0].imshow(
        ring,
        aspect="auto",
        origin="lower",
        cmap="cividis",
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    axes[0].grid(False)
    axes[0].set_yticks(range(len(layers)), [f"$p_{{{layer}}}$" for layer in layers])
    axes[0].set_xticks([0, 15, 30, 45, 59], ["0.25", "4", "7.75", "11.5", "15"])
    axes[0].set_xlabel("Band $b$")
    axes[0].set_title("(a) Ring $R^2$ by layer", loc="left")
    fig.colorbar(
        image,
        ax=axes[0],
        fraction=0.046,
        pad=0.02,
        ticks=[0, 0.5, 1],
        label="Held-out $R^2$",
    )

    axes[1].scatter(
        nmse[integer],
        p20[integer],
        c=BAND_COLORS["copy"],
        s=13,
        alpha=0.85,
        edgecolors="none",
        label="Copy",
    )
    axes[1].scatter(
        nmse[~integer],
        p20[~integer],
        c=BAND_COLORS["rotation"],
        s=13,
        alpha=0.85,
        edgecolors="none",
        label="Rotation",
    )
    axes[1].set_xlabel("Model NMSE")
    axes[1].set_ylabel("Held-out $p_{20}$ ring $R^2$")
    axes[1].set_title("(b) Geometry vs. failure", loc="left")
    axes[1].legend(loc="lower left")

    reader_series = {
        "Ring": (within_ring, READER_COLORS["ring"], "o"),
        "PCA2": (within_pca2, READER_COLORS["pca2"], "s"),
        "PCA4": (within_pca4, READER_COLORS["pca4"], "^"),
        "Pooled": (pooled, READER_COLORS["pooled"], "D"),
    }
    for label, (values, color, marker) in reader_series.items():
        axes[2].scatter(
            e_in,
            values,
            c=color,
            s=9,
            marker=marker,
            alpha=0.75,
            edgecolors="none",
            label=label,
        )
    limit = (
        max(
            float(np.max(e_in)),
            float(np.max(within_ring)),
            float(np.max(within_pca2)),
            float(np.max(within_pca4)),
            float(np.max(pooled)),
        )
        * 1.2
    )
    axes[2].plot([0, limit], [0, limit], color=MUTED, lw=0.7, ls=(0, (4, 2)))
    axes[2].set_xscale("symlog", linthresh=1e-3)
    axes[2].set_yscale("symlog", linthresh=1e-3)
    axes[2].set_xlim(0, limit)
    axes[2].set_ylim(0, limit)
    axes[2].set_xlabel("Model in-band error")
    axes[2].set_ylabel("Reader NMSE")
    axes[2].set_title("(c) Phase readers", loc="left")
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2)

    save_figure(fig, args.figure)
    print(f"wrote {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
