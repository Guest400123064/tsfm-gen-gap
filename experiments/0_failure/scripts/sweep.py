"""Dense pure-tone sweep on pretrained forecasters."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gap import backends, data, probe  # noqa: E402

BANDS = np.round(np.arange(0.25, 15.01, 0.25), 2)
DELTAS = data.DELTAS
PHASES = data.phase_grid(data.N_PHASE)
CONTEXT = 512
HORIZON = 32
MODELS = ("timesfm", "bolt", "timestral")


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
        "z": z,
        "z_hat": z_hat,
    }


def score(
    prediction: np.ndarray,
    target: np.ndarray,
    context: np.ndarray,
) -> list[dict]:
    shape = (len(BANDS), len(DELTAS), len(PHASES), HORIZON)
    prediction = prediction.reshape(shape)
    target = target.reshape(shape)
    context = context.reshape(shape[0], shape[1], len(PHASES), CONTEXT)
    cells = []
    for i, band in enumerate(BANDS):
        for j, delta in enumerate(DELTAS):
            pred = prediction[i, j]
            truth = target[i, j]
            error = np.mean((pred - truth) ** 2, axis=-1) / np.mean(truth**2, axis=-1)
            copy = context[i, j, :, -HORIZON:]
            copy_error = np.mean((copy - truth) ** 2, axis=-1) / np.mean(
                truth**2, axis=-1
            )
            parts = [decompose(pred[k], truth[k], band) for k in range(len(PHASES))]
            ratio = np.asarray([part["z_hat"] / part["z"] for part in parts])
            cells.append(
                {
                    "b": float(band),
                    "delta": float(delta),
                    "mse_mean": float(error.mean()),
                    "mse_sd": float(error.std()),
                    "copy_mse_mean": float(copy_error.mean()),
                    "e_in_mean": float(np.mean([part["e_in"] for part in parts])),
                    "e_out_mean": float(np.mean([part["e_out"] for part in parts])),
                    "e_gain_mean": float(np.mean([part["e_gain"] for part in parts])),
                    "e_phase_mean": float(np.mean([part["e_phase"] for part in parts])),
                    "e_aniso_mean": float(np.mean([part["e_aniso"] for part in parts])),
                    "khat_real": float(ratio.real.mean()),
                    "khat_imag": float(ratio.imag.mean()),
                    "phase_error_mean": float(np.abs(np.angle(ratio)).mean()),
                    "natural": bool(np.isclose(delta, data.natural_delta(band))),
                    "copy": bool(float(band).is_integer() and delta == 0),
                }
            )
    return cells


def examples(
    prediction: np.ndarray, target: np.ndarray, context: np.ndarray
) -> dict[str, dict]:
    prediction = prediction.reshape(len(BANDS), len(DELTAS), len(PHASES), HORIZON)
    target = target.reshape(prediction.shape)
    context = context.reshape(len(BANDS), len(DELTAS), len(PHASES), CONTEXT)
    output = {}
    for band in (5.0, 5.25, 7.0, 8.0):
        i = int(np.flatnonzero(band == BANDS)[0])
        j = int(np.flatnonzero(np.isclose(DELTAS, data.natural_delta(band)))[0])
        output[f"{band:g}"] = {
            "context": context[i, j, 0].tolist(),
            "target": target[i, j, 0].tolist(),
            "prediction": prediction[i, j, 0].tolist(),
        }
    return output


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/sweep.json"
    )
    args = parser.parse_args(argv)

    x, y, _, _ = data.phase_advance_contexts(
        BANDS, DELTAS, PHASES, context=CONTEXT, horizon=HORIZON
    )
    output = {
        "design": {
            "bands": BANDS.tolist(),
            "deltas": DELTAS.tolist(),
            "n_phase": len(PHASES),
            "context": CONTEXT,
            "horizon": HORIZON,
            "batch": args.batch,
            "band_convention": "b cycles per 32 samples",
            "metric": "NMSE = mean((prediction-target)^2) / mean(target^2)",
        },
        "models": {},
    }
    for name in args.models.split(","):
        print(f"{name}: {len(x)} contexts", flush=True)
        started = time.time()
        model = backends.load_model(name, CONTEXT, args.batch)
        prediction = backends.forecast(
            name, model, x, batch=args.batch, horizon=HORIZON
        )
        cells = score(prediction, y, x)
        output["models"][name] = {
            "id": backends.MODEL_IDS[name],
            "context": CONTEXT,
            "cells": cells,
            "examples": examples(prediction, y, x),
            "seconds": time.time() - started,
        }
        print(
            f"{name}: mean NMSE {np.mean([cell['mse_mean'] for cell in cells]):.4f} "
            f"({time.time() - started:.1f}s)",
            flush=True,
        )
        del model, prediction
        gc.collect()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
