"""Dense per-patch phase-advance sweep on TimesFM 2.5."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gap import backends, data, probe  # noqa: E402

CONTEXT = 512
HORIZON = 32
N_PHASE = 16
SEED = 0
BANDS = np.round(np.arange(1.0, 15.01, 0.1), 1)
DELTAS = np.arange(20) * np.pi / 10


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/advance.json"
    )
    args = parser.parse_args(argv)

    phases = data.phase_grid(N_PHASE)
    x, y, keys, _ = data.phase_advance_contexts(
        BANDS, DELTAS, phases, context=CONTEXT, horizon=HORIZON
    )
    model = backends.load_model("timesfm", CONTEXT, args.batch)
    prediction = backends.forecast(
        "timesfm", model, x, batch=args.batch, horizon=HORIZON
    )

    samples = []
    for (band, delta, phi), pred, target in zip(keys, prediction, y, strict=True):
        ratio = probe.khat(pred, target, band)
        samples.append(
            {
                "b": band,
                "delta": delta,
                "phi": phi,
                "r": probe.retention(pred, target, band),
                "dk": abs(ratio - 1),
                "khat": ratio,
                "phase_error": abs(np.angle(ratio)),
                "mse": float(np.mean((pred - target) ** 2) / np.mean(target**2)),
            }
        )

    cells = []
    for band in BANDS:
        for delta in DELTAS:
            rows = [
                row
                for row in samples
                if row["b"] == band and np.isclose(row["delta"], delta)
            ]
            retention = np.asarray([row["r"] for row in rows])
            delta_k = np.asarray([row["dk"] for row in rows])
            mse = np.asarray([row["mse"] for row in rows])
            ratios = np.asarray([row["khat"] for row in rows])
            errors = np.asarray([row["phase_error"] for row in rows])
            mean_ratio = ratios.mean()
            resultant = np.abs(np.exp(1j * np.angle(ratios)).mean())
            cells.append(
                {
                    "b": float(band),
                    "delta": float(delta),
                    "n_phase": len(rows),
                    "r_mean": float(retention.mean()),
                    "r_std": float(retention.std()),
                    "dk_mean": float(delta_k.mean()),
                    "dk_std": float(delta_k.std()),
                    "khat_mean_real": float(mean_ratio.real),
                    "khat_mean_imag": float(mean_ratio.imag),
                    "phase_error_mean": float(errors.mean()),
                    "phase_scatter": float(np.sqrt(-2 * np.log(resultant + 1e-30))),
                    "waveform_mse_mean": float(mse.mean()),
                    "waveform_mse_std": float(mse.std()),
                    "natural": bool(np.isclose(delta, data.natural_delta(band))),
                    "copy": bool(np.isclose(delta, 0.0)),
                    "copy_r": 1.0,
                    "copy_dk": float(abs(np.exp(1j * delta) - 1)),
                }
            )
        print(f"b={band:.1f} complete", flush=True)

    output = {
        "design": {
            "model": backends.TIMESFM_ID,
            "context": CONTEXT,
            "horizon": HORIZON,
            "bands": BANDS.tolist(),
            "deltas": DELTAS.tolist(),
            "n_phase": N_PHASE,
            "seed": SEED,
            "amplitude": float(np.sqrt(2.0)),
            "delta_convention": (
                "total per-patch advance; natural=2*pi*b mod 2*pi; "
                "delta=0 is repeated-patch copy"
            ),
            "waveform_mse": "mean((prediction-target)^2) / mean(target^2)",
            "phase_scatter": "circular standard deviation of arg(khat) across phases",
        },
        "cells": cells,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
