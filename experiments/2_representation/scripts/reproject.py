"""Remove the off-ring component from p20 and rerun the deployed head."""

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

from gap import backends, data  # noqa: E402
from gap.plotting import apply_style, save_figure  # noqa: E402

CONTEXT = 512
HORIZON = 32
N_PHASE = data.N_PHASE
BANDS = np.round(np.arange(0.25, 15.01, 0.25), 2)
PHASES = data.phase_grid(N_PHASE)


def ring_filter(states: np.ndarray, phases: np.ndarray) -> tuple[np.ndarray, dict]:
    """Least-squares harmonic fit on all phases, evaluated at each phase."""
    design = np.column_stack([np.ones(len(phases)), np.cos(phases), np.sin(phases)])
    center, a, b = np.linalg.lstsq(design, states, rcond=None)[0]
    fitted = center + np.cos(phases)[:, None] * a + np.sin(phases)[:, None] * b
    residual = np.sum((states - fitted) ** 2)
    variation = np.sum((states - states.mean(axis=0)) ** 2)
    return fitted, {
        "harmonic_r2": float(1 - residual / (variation + 1e-30)),
        "radius": float(np.sqrt((np.linalg.norm(a) ** 2 + np.linalg.norm(b) ** 2) / 2)),
    }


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

    filtered = np.empty_like(states, dtype=np.float32)
    random_control = np.empty_like(states, dtype=np.float32)
    fits = {}
    rng = np.random.default_rng(0)
    for index, band in enumerate(bands):
        fitted, fit = ring_filter(states[index], last_phases[index])
        delta = fitted - states[index]
        norm = np.linalg.norm(delta, axis=1, keepdims=True)
        random_direction = rng.normal(size=states[index].shape)
        random_direction /= np.linalg.norm(random_direction, axis=1, keepdims=True)
        filtered[index] = fitted
        random_control[index] = states[index] + random_direction * norm
        fits[float(band)] = {
            **fit,
            "delta_norm_over_radius": float(
                np.median(norm[:, 0]) / (fit["radius"] + 1e-30)
            ),
        }

    filtered_prediction = backends.forecast_with_state_delta(
        model, x, (filtered - states).reshape(-1, states.shape[-1])
    )
    random_prediction = backends.forecast_with_state_delta(
        model, x, (random_control - states).reshape(-1, states.shape[-1])
    )

    def per_band(prediction: np.ndarray) -> np.ndarray:
        return np.asarray(
            [
                [
                    nmse(prediction[index * len(PHASES) + k], target[index, k])
                    for k in range(len(PHASES))
                ]
                for index in range(len(bands))
            ]
        ).mean(axis=1)

    baseline_nmse = per_band(baseline)
    filtered_nmse = per_band(filtered_prediction)
    random_nmse = per_band(random_prediction)
    failing = baseline_nmse > 0.5
    cells = [
        {
            "b": float(band),
            **fits[float(band)],
            "baseline_nmse": float(baseline_nmse[index]),
            "filtered_nmse": float(filtered_nmse[index]),
            "random_control_nmse": float(random_nmse[index]),
            "delta_nmse": float(filtered_nmse[index] - baseline_nmse[index]),
        }
        for index, band in enumerate(bands)
    ]
    summary = {
        "baseline_mean_nmse": float(baseline_nmse.mean()),
        "filtered_mean_nmse": float(filtered_nmse.mean()),
        "random_mean_nmse": float(random_nmse.mean()),
        "baseline_median_nmse": float(np.median(baseline_nmse)),
        "filtered_median_nmse": float(np.median(filtered_nmse)),
        "bands_improved": int(np.sum(filtered_nmse < baseline_nmse)),
        "failing_bands": int(failing.sum()),
        "failing_bands_improved": int(
            np.sum((filtered_nmse < baseline_nmse) & failing)
        ),
        "largest_improvement": float(np.min(filtered_nmse - baseline_nmse)),
        "largest_worsening": float(np.max(filtered_nmse - baseline_nmse)),
        "median_delta_norm_over_radius": float(
            np.median([cell["delta_norm_over_radius"] for cell in cells])
        ),
    }
    output = {
        "design": {
            "model": backends.TIMESFM_ID,
            "bands": BANDS.tolist(),
            "n_phase": len(PHASES),
            "context": CONTEXT,
            "horizon": HORIZON,
            "ring_fit": (
                "least squares on all 16 phases; evaluate at each state's phase"
            ),
            "intervention": "remove the off-ring component from p20 last token",
            "random_control": "remove a random full-state component with the same norm",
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
        filtered_nmse[integer],
        c="#D55E00",
        s=10,
        label="integer",
    )
    ax.scatter(
        baseline_nmse[~integer],
        filtered_nmse[~integer],
        c="#0072B2",
        s=10,
        label="fractional",
    )
    ax.scatter(
        baseline_nmse,
        random_nmse,
        c="0.7",
        s=6,
        marker="x",
        label="random control",
    )
    limit = (
        max(
            float(baseline_nmse.max()),
            float(filtered_nmse.max()),
            float(random_nmse.max()),
        )
        * 1.2
    )
    ax.plot([0, limit], [0, limit], color="0.4", lw=0.6, ls="--")
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_xlabel("baseline NMSE")
    ax.set_ylabel("filtered NMSE")
    ax.set_title("E6: ring-filtered p20", loc="left")
    ax.legend(frameon=False, fontsize=6)
    save_figure(fig, args.figure)
    print(json.dumps(summary, indent=2))
    print(f"wrote {args.output}")
    print(f"wrote {args.figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
