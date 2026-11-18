"""Axial/tangential p20 interventions across the maintained band set."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gap import backends, data, geometry, probe, residual  # noqa: E402

CONTEXT = 512
HORIZON = 32
N_PHASE = 16
NATIVE_HORIZON = 128
BANDS = np.round(np.arange(0.25, 15.01, 0.25), 2)
DEFAULT_BANDS = np.r_[BANDS[:57:3], BANDS[59]]


def response(
    prediction: np.ndarray, target: np.ndarray, z_baseline: np.ndarray, band: float
) -> dict[str, float]:
    """Gain/phase change relative to the baseline forecast plus target metrics."""
    z = np.asarray([probe.project(row, band) for row in prediction])
    log_amplitude = np.log(np.maximum(np.abs(z), 1e-12)) - np.log(
        np.maximum(np.abs(z_baseline), 1e-12)
    )
    phase = np.angle(z / z_baseline)
    retention = np.asarray(
        [
            probe.retention(pred, truth, band)
            for pred, truth in zip(prediction, target, strict=True)
        ]
    )
    delta_k = np.asarray(
        [
            probe.delta_k(pred, truth, band)
            for pred, truth in zip(prediction, target, strict=True)
        ]
    )
    out = np.asarray(
        [
            residual.decompose(pred, truth, band)["E_out"]
            for pred, truth in zip(prediction, target, strict=True)
        ]
    )
    return {
        "delta_log_amplitude_mean": float(log_amplitude.mean()),
        "delta_log_amplitude_std": float(log_amplitude.std()),
        "delta_log_amplitude_abs_mean": float(np.abs(log_amplitude).mean()),
        "delta_phase_mean": float(phase.mean()),
        "delta_phase_std": float(phase.std()),
        "delta_phase_abs_mean": float(np.abs(phase).mean()),
        "r_mean": float(retention.mean()),
        "dk_mean": float(delta_k.mean()),
        "E_out_mean": float(out.mean()),
    }


def baseline_response(
    prediction: np.ndarray, target: np.ndarray, band: float
) -> dict[str, float]:
    """Target metrics for the unperturbed forecast."""
    z = np.asarray([probe.project(row, band) for row in prediction])
    retention = np.asarray(
        [
            probe.retention(pred, truth, band)
            for pred, truth in zip(prediction, target, strict=True)
        ]
    )
    delta_k = np.asarray(
        [
            probe.delta_k(pred, truth, band)
            for pred, truth in zip(prediction, target, strict=True)
        ]
    )
    mse = np.asarray(
        [
            np.mean((pred - truth) ** 2) / np.mean(truth**2)
            for pred, truth in zip(prediction, target, strict=True)
        ]
    )
    return {
        "r_mean": float(retention.mean()),
        "r_std": float(retention.std()),
        "dk_mean": float(delta_k.mean()),
        "waveform_mse_mean": float(mse.mean()),
        "z_abs_mean": float(np.abs(z).mean()),
    }


def random_in_plane(
    plane: np.ndarray, n_phase: int, rng: np.random.Generator
) -> np.ndarray:
    """Random unit directions inside the fitted ring plane."""
    angles = rng.uniform(0.0, 2.0 * np.pi, n_phase)
    directions = np.cos(angles)[:, None] * plane[0] + np.sin(angles)[:, None] * plane[1]
    return directions / np.linalg.norm(directions, axis=1, keepdims=True)


def random_full(n_phase: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    """Random unit directions in the full state."""
    directions = rng.normal(size=(n_phase, dim))
    return directions / np.linalg.norm(directions, axis=1, keepdims=True)


def plane_normal(
    plane: np.ndarray, n_phase: int, dim: int, rng: np.random.Generator
) -> np.ndarray:
    """Random unit directions orthogonal to the fitted ring plane."""
    directions = rng.normal(size=(n_phase, dim))
    directions -= (directions @ plane.T) @ plane
    return directions / np.linalg.norm(directions, axis=1, keepdims=True)


def even_ring(states: np.ndarray, phases: np.ndarray) -> dict:
    """Fit the even-phase harmonic ring used by the geometry group."""
    even = np.arange(0, len(phases), 2)
    odd = np.arange(1, len(phases), 2)
    design = np.column_stack(
        [np.ones(len(even)), np.cos(phases[even]), np.sin(phases[even])]
    )
    center, a, b = np.linalg.lstsq(design, states[even], rcond=None)[0]
    coefficients = np.column_stack([a, b])
    plane = np.linalg.svd(coefficients, full_matrices=False)[0].T
    train_prediction = (
        center + np.cos(phases[even])[:, None] * a + np.sin(phases[even])[:, None] * b
    )
    test_prediction = (
        center + np.cos(phases[odd])[:, None] * a + np.sin(phases[odd])[:, None] * b
    )
    train_residual = np.sum((states[even] - train_prediction) ** 2)
    test_residual = np.sum((states[odd] - test_prediction) ** 2)
    train_variation = np.sum((states[even] - states[even].mean(axis=0)) ** 2)
    test_variation = np.sum((states[odd] - states[odd].mean(axis=0)) ** 2)
    singular = np.linalg.svd(coefficients, compute_uv=False)
    return {
        "center": center,
        "a": a,
        "b": b,
        "plane": plane,
        "radius": float(np.sqrt((np.linalg.norm(a) ** 2 + np.linalg.norm(b) ** 2) / 2)),
        "harmonic_r2": float(1 - test_residual / (test_variation + 1e-30)),
        "train_r2": float(1 - train_residual / (train_variation + 1e-30)),
        "condition": float(singular[1] / (singular[0] + 1e-30)),
    }


def band_seed(seed: int, band: float) -> int:
    """Stable per-band control seed, independent of band-list position."""
    return seed + round(1000 * float(band))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--bands",
        type=float,
        nargs="+",
        default=DEFAULT_BANDS.tolist(),
    )
    parser.add_argument("--n-phase", type=int, default=N_PHASE)
    parser.add_argument("--eps", type=float, nargs="+", default=[0.01, 0.05, 0.1])
    parser.add_argument("--control-eps", type=float, default=0.05)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/intervention.json"
    )
    args = parser.parse_args(argv)

    phases = data.phase_grid(args.n_phase)
    model = backends.load_model("timesfm", CONTEXT, args.batch)
    output = {
        "design": {
            "model": backends.TIMESFM_ID,
            "context": CONTEXT,
            "horizon": HORIZON,
            "native_horizon": NATIVE_HORIZON,
            "bands": args.bands,
            "n_phase": args.n_phase,
            "eps_relative_to_ring_radius": args.eps,
            "control_eps": args.control_eps,
            "seed": args.seed,
            "control_seed": "seed + round(1000 * band), stable per band",
            "intervention": "add eps * ring_radius * unit_direction to p20 last token",
            "directions": [
                "radial",
                "tangent",
                "random_in_plane",
                "random_full",
                "plane_normal",
            ],
        },
        "bands": {},
    }

    for band in args.bands:
        x, y, _, last_phases = data.pure_tone_contexts(
            [band], phases, context=CONTEXT, horizon=HORIZON
        )
        _p0, p20 = backends.capture_timesfm(
            model, x, horizon=HORIZON, batch=args.batch, revin=True
        )
        geom = even_ring(p20, last_phases)
        a = np.asarray(geom["a"], dtype=float)
        b = np.asarray(geom["b"], dtype=float)
        plane = np.asarray(geom["plane"], dtype=float)
        radius = float(geom["radius"])
        radial, tangent = geometry.ring_directions(a, b, last_phases)
        dim = p20.shape[1]
        rng = np.random.default_rng(band_seed(args.seed, band))
        controls = {
            "random_in_plane": random_in_plane(plane, args.n_phase, rng),
            "random_full": random_full(args.n_phase, dim, rng),
            "plane_normal": plane_normal(plane, args.n_phase, dim, rng),
        }

        baseline = backends.forecast_with_state_delta(model, x, None)
        reference = backends.forecast(
            "timesfm", model, x, batch=args.batch, horizon=HORIZON
        )
        zero = backends.forecast_with_state_delta(model, x, np.zeros_like(p20))
        sanity = {
            "max_abs_baseline_vs_forecast": float(np.max(np.abs(baseline - reference))),
            "max_abs_zero_hook_vs_baseline": float(np.max(np.abs(zero - baseline))),
        }
        if sanity["max_abs_baseline_vs_forecast"] > 1e-4:
            raise RuntimeError(f"baseline path mismatch at b={band:g}: {sanity}")
        if sanity["max_abs_zero_hook_vs_baseline"] > 1e-5:
            raise RuntimeError(f"zero-hook mismatch at b={band:g}: {sanity}")

        z_baseline = np.asarray([probe.project(row, band) for row in baseline])
        base = baseline_response(baseline, y, band)
        response_by_direction: dict[str, dict] = {}
        for name, directions in [("radial", radial), ("tangent", tangent)]:
            response_by_direction[name] = {}
            for eps in args.eps:
                delta = eps * radius * directions
                plus = backends.forecast_with_state_delta(model, x, delta)
                minus = backends.forecast_with_state_delta(model, x, -delta)
                response_by_direction[name][f"{eps:g}"] = {
                    "plus": response(plus, y, z_baseline, band),
                    "minus": response(minus, y, z_baseline, band),
                }
            print(f"b={band:g} {name} complete", flush=True)

        matrix = {}
        for eps in args.eps:
            radial_plus = response_by_direction["radial"][f"{eps:g}"]["plus"]
            radial_minus = response_by_direction["radial"][f"{eps:g}"]["minus"]
            tangent_plus = response_by_direction["tangent"][f"{eps:g}"]["plus"]
            tangent_minus = response_by_direction["tangent"][f"{eps:g}"]["minus"]
            j_r_gain = (
                radial_plus["delta_log_amplitude_mean"]
                - radial_minus["delta_log_amplitude_mean"]
            ) / (2 * eps)
            j_r_phase = (
                radial_plus["delta_phase_mean"] - radial_minus["delta_phase_mean"]
            ) / (2 * eps)
            j_t_gain = (
                tangent_plus["delta_log_amplitude_mean"]
                - tangent_minus["delta_log_amplitude_mean"]
            ) / (2 * eps)
            j_t_phase = (
                tangent_plus["delta_phase_mean"] - tangent_minus["delta_phase_mean"]
            ) / (2 * eps)
            diagonal = j_t_phase
            matrix[f"{eps:g}"] = {
                "radial_gain": float(j_r_gain),
                "radial_phase": float(j_r_phase),
                "tangent_gain": float(j_t_gain),
                "tangent_phase": float(j_t_phase),
                "diagonal_ratio_radial_gain_over_tangent_phase": float(
                    j_r_gain / diagonal
                )
                if abs(diagonal) > 1e-12
                else None,
            }

        control_response = {}
        for name, directions in controls.items():
            delta = args.control_eps * radius * directions
            control_response[name] = {
                "plus": response(
                    backends.forecast_with_state_delta(model, x, delta),
                    y,
                    z_baseline,
                    band,
                ),
                "minus": response(
                    backends.forecast_with_state_delta(model, x, -delta),
                    y,
                    z_baseline,
                    band,
                ),
            }
        print(f"b={band:g} controls complete", flush=True)

        output["bands"][f"{band:g}"] = {
            "band": band,
            "geometry": {
                "harmonic_r2": float(geom["harmonic_r2"]),
                "radius": radius,
                "condition": float(geom["condition"]),
                "plane_orthonormal_max_error": float(
                    np.max(np.abs(plane @ plane.T - np.eye(2)))
                ),
            },
            "baseline": base,
            "sanity": sanity,
            "response": response_by_direction,
            "matrix": matrix,
            "controls": control_response,
        }
        print(
            f"b={band:g} baseline r={base['r_mean']:.3f} "
            f"ring={geom['harmonic_r2']:.3f}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
