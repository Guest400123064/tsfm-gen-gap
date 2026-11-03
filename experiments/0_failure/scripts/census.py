"""Pure-tone failure census on pretrained forecasters."""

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

DEFAULT_BANDS = "1,2,3,4,4.5,5,5.3,6,6.5,7,8,9,10,10.3,11,12,13,14,15"
DEFAULT_MODELS = "timesfm,bolt,timestral"
CONTEXTS = {"timesfm": 512, "bolt": 512, "timestral": 8192}


def parse_bands(text: str) -> list[float]:
    """Parse ``"1-15"`` or ``"1,3,5.3"`` into a sorted list of bands."""
    if "-" in text:
        lo, hi = text.split("-")
        return list(range(int(lo), int(hi) + 1))
    return [
        int(float(item)) if float(item).is_integer() else float(item)
        for item in text.split(",")
    ]


def score_cells(
    prediction: np.ndarray,
    truth: np.ndarray,
    keys: list[tuple[float, float]],
) -> list[dict]:
    """Per-(band, phase) retention and complex amplitude ratio."""
    cells = []
    for (band, phi), pred, target in zip(keys, prediction, truth, strict=True):
        ratio = probe.khat(pred, target, band)
        cells.append(
            {
                "b": band,
                "phi": phi,
                "r": probe.retention(pred, target, band),
                "khat_real": ratio.real,
                "khat_imag": ratio.imag,
                "dk": probe.delta_k(pred, target, band),
            }
        )
    return cells


def summarize(cells: list[dict]) -> dict:
    """Aggregate cells by band."""
    bands = sorted({cell["b"] for cell in cells})
    output = {}
    for band in bands:
        rows = [cell for cell in cells if cell["b"] == band]
        retention = np.array([cell["r"] for cell in rows])
        ratio = np.array(
            [complex(cell["khat_real"], cell["khat_imag"]) for cell in rows]
        )
        delta = np.array([cell["dk"] for cell in rows])
        output[f"{band:g}"] = {
            "r_mean": float(retention.mean()),
            "r_sd": float(retention.std()),
            "khat_abs_mean": float(np.abs(ratio).mean()),
            "dk_mean": float(delta.mean()),
            "dk_sd": float(delta.std()),
        }
    return output


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default=DEFAULT_MODELS)
    parser.add_argument("--bands", default=DEFAULT_BANDS)
    parser.add_argument("--n-phase", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=32)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/census.json"
    )
    args = parser.parse_args(argv)

    bands = parse_bands(args.bands)
    phases = data.phase_grid(args.n_phase)
    output = {
        "design": {
            "bands": bands,
            "n_phase": args.n_phase,
            "horizon": args.horizon,
            "amplitude": math.sqrt(2.0),
            "band_convention": "b cycles per 32 samples",
            "metric": "r = |z(pred)|^2/|z(truth)|^2; khat = z(pred)/z(truth)",
        },
        "models": {},
    }

    for name in [item.strip() for item in args.models.split(",") if item.strip()]:
        context = CONTEXTS[name]
        x, y, keys, _ = data.pure_tone_contexts(
            bands, phases, context=context, horizon=args.horizon
        )
        model = backends.load_model(name, context, args.batch)
        prediction = backends.forecast(
            name, model, x, batch=args.batch, horizon=args.horizon
        )
        cells = score_cells(prediction, y, keys)
        summary = summarize(cells)
        output["models"][name] = {
            "id": backends.MODEL_IDS[name],
            "context": context,
            "bands": summary,
            "cells": cells,
        }
        print(
            f"{name}: "
            + " ".join(
                f"b{band:g}:{summary[f'{band:g}']['r_mean']:.3f}" for band in bands
            )
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
