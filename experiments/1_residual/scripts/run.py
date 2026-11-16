"""Full-waveform decomposition from stored behavior forecasts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gap import data, probe  # noqa: E402

HORIZON = 32


def decompose(prediction: np.ndarray, target: np.ndarray, band: float) -> dict:
    basis = probe.band_basis(HORIZON, band)
    gram = basis.T @ basis
    inverse = np.linalg.inv(gram)
    coefficient = inverse @ basis.T @ target
    fitted = inverse @ basis.T @ prediction
    target_in = basis @ coefficient
    pred_in = basis @ fitted
    energy = float(np.mean(target**2))
    z = coefficient[0] - 1j * coefficient[1]
    z_hat = fitted[0] - 1j * fitted[1]
    ratio = z_hat / z
    gain = abs(ratio)
    phase = float(np.angle(ratio))
    e_in = float(np.mean((pred_in - target_in) ** 2) / energy)
    e_out = float(np.mean((prediction - pred_in) ** 2) / energy)
    e_gain = (gain - 1) ** 2
    e_phase = 2 * gain * (1 - np.cos(phase))
    return {
        "e_total": float(np.mean((prediction - target) ** 2) / energy),
        "e_in": e_in,
        "e_out": e_out,
        "e_gain": float(e_gain),
        "e_phase": float(e_phase),
        "e_aniso": float(e_in - e_gain - e_phase),
    }


def score(
    prediction: np.ndarray, target: np.ndarray, bands: np.ndarray, deltas: np.ndarray
) -> list[dict]:
    n_phase = len(target) // (len(bands) * len(deltas))
    shape = (len(bands), len(deltas), n_phase, HORIZON)
    prediction = prediction.reshape(shape)
    target = target.reshape(shape)
    cells = []
    for i, band in enumerate(bands):
        for j, delta in enumerate(deltas):
            parts = [
                decompose(prediction[i, j, k], target[i, j, k], band)
                for k in range(n_phase)
            ]
            cells.append(
                {
                    "b": float(band),
                    "delta": float(delta),
                    "mse_mean": float(np.mean([part["e_total"] for part in parts])),
                    "e_in_mean": float(np.mean([part["e_in"] for part in parts])),
                    "e_out_mean": float(np.mean([part["e_out"] for part in parts])),
                    "e_gain_mean": float(np.mean([part["e_gain"] for part in parts])),
                    "e_phase_mean": float(np.mean([part["e_phase"] for part in parts])),
                    "e_aniso_mean": float(np.mean([part["e_aniso"] for part in parts])),
                    "natural": bool(np.isclose(delta, data.natural_delta(band))),
                    "copy": bool(float(band).is_integer() and delta == 0),
                }
            )
    return cells


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--forecasts",
        type=Path,
        default=HERE.parent.parent / "0_failure/outputs/forecasts.npz",
    )
    parser.add_argument(
        "--sweep",
        type=Path,
        default=HERE.parent.parent / "0_failure/outputs/sweep.json",
    )
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/decomposition.json"
    )
    args = parser.parse_args(argv)

    forecasts = np.load(args.forecasts)
    bands = forecasts["bands"]
    deltas = forecasts["deltas"]
    target = forecasts["target"]
    sweep = json.loads(args.sweep.read_text())
    models = {}
    for name in forecasts.files:
        if name in {"target", "bands", "deltas"}:
            continue
        cells = score(forecasts[name], target, bands, deltas)
        models[name] = {
            "id": sweep["models"].get(name, {}).get("id", name),
            "cells": cells,
        }
        print(f"{name}: mean NMSE {np.mean([cell['mse_mean'] for cell in cells]):.4f}")
    output = {
        "design": {
            "source": str(args.forecasts),
            "bands": bands.tolist(),
            "deltas": deltas.tolist(),
            "n_phase": len(target) // (len(bands) * len(deltas)),
            "horizon": HORIZON,
            "metric": "E_total = E_out + E_gain + E_phase + E_aniso",
        },
        "models": models,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
