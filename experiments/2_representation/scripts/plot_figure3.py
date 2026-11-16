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

from gap.plotting import TEXT_WIDTH, apply_style, save_figure  # noqa: E402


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
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.55), constrained_layout=True)
    image = axes[0].imshow(
        ring,
        aspect="auto",
        origin="lower",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    axes[0].set_yticks(range(len(layers)), [f"p{layer}" for layer in layers])
    axes[0].set_xticks([0, 15, 30, 45, 59], ["0.25", "4", "7.75", "11.5", "15"])
    axes[0].set_xlabel("band")
    axes[0].set_title("(a) ring R² by depth", loc="left")
    fig.colorbar(image, ax=axes[0], fraction=0.046, pad=0.02)

    axes[1].scatter(nmse[integer], p20[integer], c="#D55E00", s=9, label="integer")
    axes[1].scatter(nmse[~integer], p20[~integer], c="#0072B2", s=9, label="fractional")
    axes[1].set_xlabel("model NMSE")
    axes[1].set_ylabel("p20 ring R²")
    axes[1].set_title("(b) geometry vs failure", loc="left")
    axes[1].legend(frameon=False, fontsize=6.5, loc="lower left")

    axes[2].scatter(e_in, within_ring, c="#D55E00", s=7, label="ring")
    axes[2].scatter(e_in, within_pca2, c="#E69F00", s=7, label="PCA2")
    axes[2].scatter(e_in, within_pca4, c="#009E73", s=7, label="PCA4")
    axes[2].scatter(e_in, pooled, c="#0072B2", s=7, label="pooled")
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
    axes[2].plot([0, limit], [0, limit], color="0.6", lw=0.6, ls="--")
    axes[2].set_xscale("symlog", linthresh=1e-3)
    axes[2].set_yscale("symlog", linthresh=1e-3)
    axes[2].set_xlim(0, limit)
    axes[2].set_ylim(0, limit)
    axes[2].set_xlabel("model in-band error")
    axes[2].set_ylabel("reader NMSE")
    axes[2].set_title("(c) readers", loc="left", fontsize=8)
    axes[2].legend(frameon=False, fontsize=5.8, loc="lower right", ncol=2)

    save_figure(fig, args.figure)
    print(f"wrote {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
