"""Probe phase, phase advance, and target coefficient from P20."""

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


def r2(truth: np.ndarray, prediction: np.ndarray) -> float:
    """Held-out R² for a 2-D target."""
    residual = float(np.sum((truth - prediction) ** 2))
    total = float(np.sum((truth - truth.mean(axis=0)) ** 2))
    return 1 - residual / (total + 1e-30)


def phase_probe(states: np.ndarray, target: np.ndarray, n_delta: int) -> float:
    """Leave-one-phase-out score over all deltas."""
    prediction = np.zeros_like(target)
    for index in range(N_PHASE):
        test = np.arange(len(states)) % N_PHASE == index
        train = ~test
        prediction[test] = probe.ridge_fit_predict(
            states[train], target[train], states[test]
        )
    return r2(target, prediction)


def leave_delta_out(
    states: np.ndarray,
    target: np.ndarray,
    n_delta: int,
    average_phases: bool = True,
) -> np.ndarray:
    """Leave-one-delta-out predictions, one row per held-out phase."""
    prediction = np.zeros_like(target)
    for index in range(n_delta):
        test = np.arange(len(states)) // N_PHASE == index
        train = ~test
        prediction[test] = probe.ridge_fit_predict(
            states[train], target[train], states[test]
        )
    if average_phases:
        return prediction.reshape(n_delta, N_PHASE, -1).mean(axis=1)
    return prediction


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/stats.json"
    )
    args = parser.parse_args(argv)

    x, y, keys, last_phases = data.phase_advance_contexts(
        BANDS, DELTAS, PHASES, context=CONTEXT, horizon=HORIZON
    )
    model = backends.load_model("timesfm", CONTEXT, args.batch)
    _p0, p20 = backends.capture_timesfm(
        model, x, horizon=HORIZON, batch=args.batch, revin=True
    )
    records = {}
    for band in BANDS:
        index = np.asarray([key[0] == band for key in keys])
        states = p20[index]
        targets = np.asarray([probe.project(row, band) for row in y[index]])
        target = np.column_stack([targets.real, targets.imag])
        phase_target = np.column_stack(
            [np.cos(last_phases[index]), np.sin(last_phases[index])]
        )
        delta_target = np.repeat(
            np.column_stack([np.cos(DELTAS), np.sin(DELTAS)]), N_PHASE, axis=0
        )

        phase_r2 = phase_probe(states, phase_target, len(DELTAS))
        delta_pred = leave_delta_out(states, delta_target, len(DELTAS))
        true_delta = np.column_stack([np.cos(DELTAS), np.sin(DELTAS)])
        delta_cos = float(
            np.mean(
                np.sum(delta_pred * true_delta, axis=1)
                / (
                    np.linalg.norm(delta_pred, axis=1)
                    * np.linalg.norm(true_delta, axis=1)
                    + 1e-12
                )
            )
        )
        delta_error = float(
            np.mean(
                np.abs(
                    np.angle(
                        np.exp(
                            1j
                            * (
                                np.arctan2(delta_pred[:, 1], delta_pred[:, 0])
                                - np.arctan2(true_delta[:, 1], true_delta[:, 0])
                            )
                        )
                    )
                )
            )
        )
        target_pred = leave_delta_out(states, target, len(DELTAS), average_phases=False)
        target_r2 = r2(target, target_pred)
        records[f"{band:g}"] = {
            "phase_r2": phase_r2,
            "delta_cos": delta_cos,
            "delta_error": delta_error,
            "target_r2": target_r2,
        }
        print(
            f"b={band:g} phase={phase_r2:.3f} "
            f"delta={delta_cos:.3f} target={target_r2:.3f}"
        )

    output = {
        "design": {
            "model": backends.TIMESFM_ID,
            "bands": BANDS,
            "deltas": DELTAS.tolist(),
            "n_phase": N_PHASE,
            "context": CONTEXT,
            "probe": "phase leave-one-phase-out; delta/target leave-one-delta-out",
        },
        "bands": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
