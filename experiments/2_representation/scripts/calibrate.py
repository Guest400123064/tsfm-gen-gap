"""Analytical two-parameter ring-plane calibration on held-out phases."""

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
DELTA = 0.05
BANDS = [5.3, 4.0, 5.0, 7.0]
LANDMARKS = np.asarray([0, 4, 8], dtype=int)
TRAIN = np.asarray([0, 2, 4, 6, 8, 10, 12, 14], dtype=int)
TEST = np.asarray([1, 3, 5, 7, 9, 11, 13, 15], dtype=int)


def score(prediction: np.ndarray, target: np.ndarray, band: float) -> dict[str, float]:
    """Waveform MSE plus band-projected diagnostics."""
    error = prediction - target
    mse = np.mean(error**2, axis=1)
    energy = np.mean(target**2, axis=1)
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
    components = [
        residual.decompose(pred, truth, band)
        for pred, truth in zip(prediction, target, strict=True)
    ]
    return {
        "mse_mean": float(np.mean(mse)),
        "mse_median": float(np.median(mse)),
        "nmse_mean": float(np.mean(mse / energy)),
        "r_mean": float(np.mean(retention)),
        "dk_mean": float(np.mean(delta_k)),
        "E_gain_mean": float(np.mean([item["E_gain"] for item in components])),
        "E_phase_mean": float(np.mean([item["E_phase"] for item in components])),
        "E_out_mean": float(np.mean([item["E_out"] for item in components])),
    }


def linear_fit(
    base: np.ndarray,
    d_radial: np.ndarray,
    d_tangent: np.ndarray,
    target: np.ndarray,
    indices: np.ndarray,
    bound: float | None = None,
) -> tuple[float, float, float]:
    """Least-squares two-parameter correction for waveform MSE.

    Returns ``(alpha, beta, condition)`` in units of the ring radius. If
    ``bound`` is positive, the solution is constrained to the box
    ``|alpha|, |beta| <= bound`` by checking the analytic boundary optima.
    """
    a_rr = sum(float(d_radial[i] @ d_radial[i]) for i in indices)
    a_rt = sum(float(d_radial[i] @ d_tangent[i]) for i in indices)
    a_tt = sum(float(d_tangent[i] @ d_tangent[i]) for i in indices)
    b_r = sum(float(d_radial[i] @ (target[i] - base[i])) for i in indices)
    b_t = sum(float(d_tangent[i] @ (target[i] - base[i])) for i in indices)
    matrix = np.asarray([[a_rr, a_rt], [a_rt, a_tt]])
    vector = np.asarray([b_r, b_t])
    condition = float(np.linalg.cond(matrix))
    solution = np.linalg.lstsq(matrix + 1e-12 * np.eye(2), vector, rcond=None)[0]
    alpha, beta = float(solution[0]), float(solution[1])
    if bound is None or bound <= 0 or max(abs(alpha), abs(beta)) <= bound:
        return alpha, beta, condition

    def objective(a: float, b: float) -> float:
        value = np.asarray([a, b])
        return float(value @ matrix @ value - 2 * vector @ value)

    candidates = []
    for fixed in (-bound, bound):
        if a_tt > 0:
            candidates.append(
                (fixed, float(np.clip((b_t - a_rt * fixed) / a_tt, -bound, bound)))
            )
        if a_rr > 0:
            candidates.append(
                (float(np.clip((b_r - a_rt * fixed) / a_rr, -bound, bound)), fixed)
            )
        candidates.append((fixed, -bound))
        candidates.append((fixed, bound))
    best = min(candidates, key=lambda item: objective(*item))
    return float(best[0]), float(best[1]), condition


def corrected(
    model,
    x: np.ndarray,
    radius: float,
    radial: np.ndarray,
    tangent: np.ndarray,
    indices: np.ndarray,
    alpha: np.ndarray | float,
    beta: np.ndarray | float,
) -> np.ndarray:
    """Apply a two-parameter correction and run the deployed head."""
    alpha = np.asarray(alpha, dtype=float)
    beta = np.asarray(beta, dtype=float)
    delta = (
        alpha.reshape(-1, 1) * radius * radial[indices]
        + beta.reshape(-1, 1) * radius * tangent[indices]
    )
    return backends.forecast_with_state_delta(model, x[indices], delta)


def add_diagnostics(
    record: dict[str, float],
    baseline: dict[str, float],
    alpha: float | None = None,
    beta: float | None = None,
) -> dict[str, float]:
    record["mse_ratio_vs_none"] = record["mse_mean"] / (baseline["mse_mean"] + 1e-30)
    if alpha is not None and beta is not None:
        record["alpha"] = float(alpha)
        record["beta"] = float(beta)
        record["parameter_norm"] = float(np.hypot(alpha, beta))
    return record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bands", type=float, nargs="+", default=BANDS)
    parser.add_argument("--n-phase", type=int, default=N_PHASE)
    parser.add_argument("--delta", type=float, default=DELTA)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bound", type=float, default=0.0)
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/calibration.json"
    )
    args = parser.parse_args(argv)

    phases = data.phase_grid(args.n_phase)
    model = backends.load_model("timesfm", CONTEXT, args.batch)
    output = {
        "design": {
            "model": backends.TIMESFM_ID,
            "context": CONTEXT,
            "horizon": HORIZON,
            "bands": args.bands,
            "n_phase": args.n_phase,
            "finite_difference_delta": args.delta,
            "parameter_bound": args.bound,
            "landmarks": LANDMARKS.tolist(),
            "train_phases": TRAIN.tolist(),
            "test_phases": TEST.tolist(),
            "calibration": "minimize waveform MSE over calibration phases",
            "parameters": "alpha * radius * radial + beta * radius * tangent at p20",
            "note": "band-projected metrics are diagnostics, not the fit objective",
        },
        "bands": {},
    }

    for band_index, band in enumerate(args.bands):
        x, y, _, last_phases = data.pure_tone_contexts(
            [band], phases, context=CONTEXT, horizon=HORIZON
        )
        _p0, p20 = backends.capture_timesfm(
            model, x, horizon=HORIZON, batch=args.batch, revin=True
        )
        geom = geometry.harmonic_geometry(p20, last_phases)
        a = np.asarray(geom["a"], dtype=float)
        b = np.asarray(geom["b"], dtype=float)
        radius = float(geom["radius"])
        radial, tangent = geometry.ring_directions(a, b, last_phases)

        base = backends.forecast_with_state_delta(model, x, None)
        reference = backends.forecast(
            "timesfm", model, x, batch=args.batch, horizon=HORIZON
        )
        zero = backends.forecast_with_state_delta(model, x, np.zeros_like(p20))
        sanity = {
            "max_abs_baseline_vs_forecast": float(np.max(np.abs(base - reference))),
            "max_abs_zero_hook_vs_baseline": float(np.max(np.abs(zero - base))),
        }
        if sanity["max_abs_baseline_vs_forecast"] > 1e-4:
            raise RuntimeError(f"baseline path mismatch at b={band:g}: {sanity}")
        if sanity["max_abs_zero_hook_vs_baseline"] > 1e-5:
            raise RuntimeError(f"zero-hook mismatch at b={band:g}: {sanity}")

        plus_r = backends.forecast_with_state_delta(
            model, x, args.delta * radius * radial
        )
        minus_r = backends.forecast_with_state_delta(
            model, x, -args.delta * radius * radial
        )
        plus_t = backends.forecast_with_state_delta(
            model, x, args.delta * radius * tangent
        )
        minus_t = backends.forecast_with_state_delta(
            model, x, -args.delta * radius * tangent
        )
        d_radial = (plus_r - minus_r) / (2 * args.delta)
        d_tangent = (plus_t - minus_t) / (2 * args.delta)

        baseline = score(base[TEST], y[TEST], band)
        calibrations: dict[str, dict[str, float]] = {
            "none": add_diagnostics(baseline.copy(), baseline)
        }
        for name, indices in [("landmark3", LANDMARKS), ("all8", TRAIN)]:
            alpha, beta, condition = linear_fit(
                base, d_radial, d_tangent, y, indices, bound=args.bound
            )
            prediction = corrected(model, x, radius, radial, tangent, TEST, alpha, beta)
            record = add_diagnostics(
                score(prediction, y[TEST], band), baseline, alpha, beta
            )
            record["condition"] = condition
            calibrations[name] = record

        rng = np.random.default_rng(args.seed + band_index)
        random_parameters = rng.normal(size=2)
        random_norm = float(np.linalg.norm(random_parameters))
        target_norm = max(calibrations["all8"]["parameter_norm"], 1e-3)
        random_parameters *= target_norm / (random_norm + 1e-12)
        prediction = corrected(
            model,
            x,
            radius,
            radial,
            tangent,
            TEST,
            random_parameters[0],
            random_parameters[1],
        )
        calibrations["random"] = add_diagnostics(
            score(prediction, y[TEST], band),
            baseline,
            random_parameters[0],
            random_parameters[1],
        )

        permutation = rng.permutation(len(TRAIN))
        shuffled_target = y.copy()
        shuffled_target[TRAIN] = y[TRAIN][permutation]
        alpha_s, beta_s, condition_s = linear_fit(
            base, d_radial, d_tangent, shuffled_target, TRAIN, bound=args.bound
        )
        prediction = corrected(model, x, radius, radial, tangent, TEST, alpha_s, beta_s)
        calibrations["shuffled"] = add_diagnostics(
            score(prediction, y[TEST], band), baseline, alpha_s, beta_s
        )
        calibrations["shuffled"]["condition"] = condition_s

        oracle_alpha = []
        oracle_beta = []
        for index in TEST:
            alpha_i, beta_i, _ = linear_fit(
                base, d_radial, d_tangent, y, np.asarray([index]), bound=args.bound
            )
            oracle_alpha.append(alpha_i)
            oracle_beta.append(beta_i)
        prediction = corrected(
            model,
            x,
            radius,
            radial,
            tangent,
            TEST,
            np.asarray(oracle_alpha),
            np.asarray(oracle_beta),
        )
        calibrations["oracle"] = add_diagnostics(
            score(prediction, y[TEST], band), baseline
        )
        calibrations["oracle"]["alpha_mean"] = float(np.mean(oracle_alpha))
        calibrations["oracle"]["beta_mean"] = float(np.mean(oracle_beta))
        calibrations["oracle"]["parameter_norm_mean"] = float(
            np.mean(np.hypot(oracle_alpha, oracle_beta))
        )

        output["bands"][f"{band:g}"] = {
            "band": band,
            "geometry": {
                "harmonic_r2": float(geom["harmonic_r2"]),
                "radius": radius,
                "condition": float(geom["condition"]),
            },
            "baseline": baseline,
            "sanity": sanity,
            "calibrations": calibrations,
        }
        print(
            f"b={band:g} none={baseline['mse_mean']:.4f} "
            f"landmark={calibrations['landmark3']['mse_mean']:.4f} "
            f"all={calibrations['all8']['mse_mean']:.4f} "
            f"oracle={calibrations['oracle']['mse_mean']:.4f}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
