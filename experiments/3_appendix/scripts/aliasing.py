"""Patch-aliasing prediction versus the observed lattice pattern."""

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

from gap.data import DEFAULT_PERIOD, tone  # noqa: E402

BANDS = [4, 5, 5.3, 6, 7, 8, 10.3, 15]


def leakage(band: float) -> float:
    """Fraction of patch energy outside the nearest integer DFT bin."""
    signal = tone(DEFAULT_PERIOD, band, a=math.sqrt(2))
    spectrum = np.abs(np.fft.rfft(signal, norm="ortho")) ** 2
    nearest = round(band)
    return float(1 - spectrum[nearest] / (spectrum.sum() + 1e-30))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/aliasing.json"
    )
    args = parser.parse_args(argv)

    records = {}
    for band in BANDS:
        frac = abs(band - round(band))
        records[f"{band:g}"] = {
            "b": band,
            "fractional_part": frac,
            "leakage": leakage(band),
            "predicted_failure": leakage(band) > 0.01,
        }
    output = {
        "design": {
            "patch": DEFAULT_PERIOD,
            "note": "rectangular-window DFT leakage; a naive aliasing predictor",
            "bands": BANDS,
        },
        "bands": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(records, indent=2))
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
