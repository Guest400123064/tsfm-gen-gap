"""Decode sufficient statistics and synthesize the next 32 samples."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gap import backends, data, probe  # noqa: E402

BANDS = [4.0, 5.0, 8.0, 5.3]
DELTAS = np.asarray(
    [0.0, math.pi / 6, math.pi / 3, math.pi / 2, 2 * math.pi / 3, math.pi]
)
CONTEXT = 512
HORIZON = 32
N_PHASE = 16
PHASES = data.phase_grid(N_PHASE)


def synthesize(band: float, phase: np.ndarray) -> np.ndarray:
    """Unit-power waveform at ``band`` with the given start phase."""
    tau = np.arange(HORIZON)
    return np.sqrt(2.0) * np.cos(2 * np.pi * band * tau[None, :] / 32 + phase[:, None])


def metrics(
    prediction: np.ndarray, target: np.ndarray, band: float
) -> tuple[float, float]:
    """Median retention and delta-k."""
    retention = [
        probe.retention(prediction[i], target[i], band) for i in range(len(prediction))
    ]
    delta_k = [
        probe.delta_k(prediction[i], target[i], band) for i in range(len(prediction))
    ]
    return float(np.median(retention)), float(np.median(delta_k))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/predictor.json"
    )
    args = parser.parse_args(argv)

    x, y, keys, last_phases = data.phase_advance_contexts(
        BANDS, DELTAS, PHASES, context=CONTEXT, horizon=HORIZON
    )
    model = backends.load_model("timesfm", CONTEXT, args.batch)
    _p0, p20 = backends.capture_timesfm(
        model, x, horizon=HORIZON, batch=args.batch, revin=True
    )
    model_prediction = backends.forecast(
        "timesfm", model, x, batch=args.batch, horizon=HORIZON
    )

    records = {}
    for band in BANDS:
        index = np.asarray([key[0] == band for key in keys])
        states = p20[index]
        target = y[index]
        phase_target = np.column_stack(
            [np.cos(last_phases[index]), np.sin(last_phases[index])]
        )
        delta_target = np.repeat(
            np.column_stack([np.cos(DELTAS), np.sin(DELTAS)]), N_PHASE, axis=0
        )
        coefficient = np.asarray([probe.project(row, band) for row in target])
        target_coefficient = np.column_stack([coefficient.real, coefficient.imag])

        phase_pred = np.zeros_like(phase_target)
        delta_pred = np.zeros_like(delta_target)
        direct_pred = np.zeros_like(target_coefficient)
        for delta_index in range(len(DELTAS)):
            test = np.arange(len(states)) // N_PHASE == delta_index
            train = ~test
            phase_pred[test] = probe.ridge_fit_predict(
                states[train], phase_target[train], states[test]
            )
            delta_pred[test] = probe.ridge_fit_predict(
                states[train], delta_target[train], states[test]
            )
            direct_pred[test] = probe.ridge_fit_predict(
                states[train], target_coefficient[train], states[test]
            )

        phase_hat = np.arctan2(phase_pred[:, 1], phase_pred[:, 0])
        delta_hat = np.arctan2(delta_pred[:, 1], delta_pred[:, 0])
        probe_wave = synthesize(band, phase_hat + delta_hat)
        direct_phase = np.arctan2(direct_pred[:, 1], direct_pred[:, 0])
        direct_wave = synthesize(band, direct_phase)

        probe_r, probe_dk = metrics(probe_wave, target, band)
        direct_r, direct_dk = metrics(direct_wave, target, band)
        model_r, model_dk = metrics(model_prediction[index], target, band)
        phase_error = float(
            np.median(np.abs(np.angle(np.exp(1j * (phase_hat - last_phases[index])))))
        )
        records[f"{band:g}"] = {
            "probe_r": probe_r,
            "probe_dk": probe_dk,
            "direct_r": direct_r,
            "direct_dk": direct_dk,
            "model_r": model_r,
            "model_dk": model_dk,
            "phase_error_median": phase_error,
            "delta_error_median": float(
                np.median(
                    np.abs(np.angle(np.exp(1j * (delta_hat - DELTAS.repeat(N_PHASE)))))
                )
            ),
        }
        print(
            f"b={band:g} probe_dk={probe_dk:.3f} "
            f"direct_dk={direct_dk:.3f} model_dk={model_dk:.3f}"
        )

    output = {
        "design": {
            "model": backends.TIMESFM_ID,
            "bands": BANDS,
            "deltas": DELTAS.tolist(),
            "n_phase": N_PHASE,
            "context": CONTEXT,
            "protocol": "leave-one-delta-out; decode phase and delta; synthesize",
            "caveat": "r is 1 by construction; dk and phase error are the metrics",
        },
        "bands": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
