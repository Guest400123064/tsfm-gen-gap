"""Broad per-patch phase-advance sweep on TimesFM."""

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
INTEGER = list(range(1, 16))
HALF = [value + 0.5 for value in range(16)]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-phase", type=int, default=8)
    parser.add_argument("--n-delta", type=int, default=12)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/advance.json"
    )
    args = parser.parse_args(argv)

    bands = INTEGER + HALF
    deltas = np.linspace(0, 2 * np.pi, args.n_delta, endpoint=False)
    phases = data.phase_grid(args.n_phase)
    x, y, keys, _ = data.phase_advance_contexts(
        bands, deltas, phases, context=CONTEXT, horizon=HORIZON
    )
    model = backends.load_model("timesfm", CONTEXT, args.batch)
    prediction = backends.forecast(
        "timesfm", model, x, batch=args.batch, horizon=HORIZON
    )

    cells = []
    for (band, delta, phi), pred, target in zip(keys, prediction, y, strict=True):
        cells.append(
            {
                "b": band,
                "delta": float(delta),
                "phi": float(phi),
                "r": probe.retention(pred, target, band),
                "dk": probe.delta_k(pred, target, band),
            }
        )

    records = {}
    for band in bands:
        for delta in deltas:
            rows = [
                cell
                for cell in cells
                if cell["b"] == band and abs(cell["delta"] - delta) < 1e-9
            ]
            retention = np.array([cell["r"] for cell in rows])
            delta_k = np.array([cell["dk"] for cell in rows])
            records[f"{band:g}|{delta:.6f}"] = {
                "b": band,
                "delta": float(delta),
                "r_mean": float(retention.mean()),
                "r_sd": float(retention.std()),
                "dk_mean": float(delta_k.mean()),
            }

    output = {
        "design": {
            "model": backends.TIMESFM_ID,
            "context": CONTEXT,
            "horizon": HORIZON,
            "bands": bands,
            "n_phase": args.n_phase,
            "n_delta": args.n_delta,
            "note": "non-zero delta is a phase jump at patch boundaries",
        },
        "cells": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
