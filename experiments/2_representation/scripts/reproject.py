"""Project p20 states onto the landmark ring and rerun the deployed head."""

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

from gap import backends, data, geometry  # noqa: E402
from gap.plotting import apply_style, save_figure  # noqa: E402

CONTEXT = 512
HORIZON = 32
N_PHASE = data.N_PHASE
BANDS = np.round(np.arange(0.25, 15.01, 0.25), 2)
PHASES = data.phase_grid(N_PHASE)
GRID = np.linspace(0, 2 * np.pi, 1024, endpoint=False)


def nearest_ring(
    states: np.ndarray, center: np.ndarray, a: np.ndarray, b: np.ndarray
) -> np.ndarray:
    """Project each state to the nearest grid point on the fitted ellipse."""
    vectors = states - center
    ring = np.cos(GRID)[:, None] * a[None, :] + np.sin(GRID)[:, None] * b[None, :]
    distance = (
        np.sum(vectors**2, axis=1)[:, None]
        + np.sum(ring**2, axis=1)[None, :]
        - 2 * vectors @ ring.T
    )
    phase = GRID[np.argmin(distance, axis=1)]
    return center + np.cos(phase)[:, None] * a + np.sin(phase)[:, None] * b


def nmse(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean((prediction - target) ** 2) / np.mean(target**2))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--states", type=Path, default=HERE.parent / "outputs/states.npz"
    )
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/reprojection.json"
    )
    parser.add_argument(
        "--figure", type=Path, default=HERE.parent / "figs/reprojection.png"
    )
    args = parser.parse_args(argv)

    cache = np.load(args.states)
    bands = cache["bands"]
    last_phases = cache["last_phases"].reshape(len(bands), len(PHASES))
    target = cache["target"].reshape(len(bands), len(PHASES), HORIZON)
    states = cache["p20"].reshape(len(bands), len(PHASES), -1)
    x, _, _, _ = data.pure_tone_contexts(
        BANDS, PHASES, context=CONTEXT, horizon=HORIZON
    )
    model = backends.load_model("timesfm", CONTEXT, args.batch)
    baseline = backends.forecast_with_state_delta(model, x, None)
    deltas = np.empty_like(states, dtype=np.float32)
    fits = {}
    for index, band in enumerate(bands):
        fit = geometry.harmonic_geometry(
            states[index], last_phases[index], landmarks=(0, 4, 8)
        )
        projection = nearest_ring(states[index], fit["center"], fit["a"], fit["b"])
        deltas[index] = projection - states[index]
        fits[float(band)] = {
            "harmonic_r2": float(fit["harmonic_r2"]),
            "radius": float(fit["radius"]),
        }
    reprojected = backends.forecast_with_state_delta(
        model, x, deltas.reshape(-1, deltas.shape[-1])
    )
    baseline_nmse = np.asarray(
        [
            [
                nmse(baseline[index * len(PHASES) + k], target[index, k])
                for k in range(len(PHASES))
            ]
            for index in range(len(bands))
        ]
    ).mean(axis=1)
    reprojected_nmse = np.asarray(
        [
            [
                nmse(reprojected[index * len(PHASES) + k], target[index, k])
                for k in range(len(PHASES))
            ]
            for index in range(len(bands))
        ]
    ).mean(axis=1)
    cells = [
        {
            "b": float(band),
            **fits[float(band)],
            "baseline_nmse": float(baseline_nmse[index]),
            "reprojected_nmse": float(reprojected_nmse[index]),
            "delta_nmse": float(reprojected_nmse[index] - baseline_nmse[index]),
        }
        for index, band in enumerate(bands)
    ]
    failing = baseline_nmse > 0.5
    summary = {
        "baseline_mean_nmse": float(baseline_nmse.mean()),
        "reprojected_mean_nmse": float(reprojected_nmse.mean()),
        "baseline_median_nmse": float(np.median(baseline_nmse)),
        "reprojected_median_nmse": float(np.median(reprojected_nmse)),
        "bands_improved": int(np.sum(reprojected_nmse < baseline_nmse)),
        "failing_bands": int(failing.sum()),
        "failing_bands_improved": int(
            np.sum((reprojected_nmse < baseline_nmse) & failing)
        ),
        "largest_improvement": float(np.min(reprojected_nmse - baseline_nmse)),
        "largest_worsening": float(np.max(reprojected_nmse - baseline_nmse)),
    }
    output = {
        "design": {
            "model": backends.TIMESFM_ID,
            "bands": BANDS.tolist(),
            "n_phase": len(PHASES),
            "context": CONTEXT,
            "horizon": HORIZON,
            "ring_fit": "landmark phases 0,4,8; nearest point on fitted ellipse",
            "intervention": (
                "replace p20 last token by nearest ring point before the deployed head"
            ),
        },
        "summary": summary,
        "bands": cells,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")

    apply_style()
    fig, ax = plt.subplots(figsize=(3.35, 2.5), constrained_layout=True)
    integer = np.isclose(bands % 1, 0)
    ax.scatter(
        baseline_nmse[integer],
        reprojected_nmse[integer],
        c="#D55E00",
        s=10,
        label="integer",
    )
    ax.scatter(
        baseline_nmse[~integer],
        reprojected_nmse[~integer],
        c="#0072B2",
        s=10,
        label="fractional",
    )
    limit = max(float(baseline_nmse.max()), float(reprojected_nmse.max())) * 1.2
    ax.plot([0, limit], [0, limit], color="0.6", lw=0.6, ls="--")
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_xlabel("baseline NMSE")
    ax.set_ylabel("ring-reprojected NMSE")
    ax.set_title("E6: ring projection", loc="left")
    ax.legend(frameon=False, fontsize=6.5)
    save_figure(fig, args.figure)
    print(json.dumps(summary, indent=2))
    print(f"wrote {args.output}")
    print(f"wrote {args.figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
