"""Patched pure tones in the integer DFT basis."""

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

from gap.data import tone  # noqa: E402
from gap.probe import project  # noqa: E402

K = 32
CONTEXT = 8192
PHI = 0.7
BANDS = [4.0, 5.0, 5.3, 6.0, 8.0]


def circular_mean(angles: np.ndarray) -> float:
    """Mean angle on the unit circle."""
    return float(np.angle(np.mean(np.exp(1j * angles))))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/spectral.json"
    )
    args = parser.parse_args(argv)

    records = {}
    for band in BANDS:
        signal = tone(CONTEXT, band, a=math.sqrt(2), phi=PHI, k=K)
        patches = signal.reshape(-1, K)
        spectra = np.fft.rfft(patches, axis=1, norm="ortho")
        magnitude = np.abs(spectra)
        coefficient = np.asarray([project(row, band, K) for row in patches])
        advance = np.angle(coefficient[1:] / coefficient[:-1])
        records[f"{band:g}"] = {
            "b": band,
            "magnitude": magnitude.mean(axis=0).tolist(),
            "coefficient_advance": circular_mean(advance),
            "bin5_magnitude": magnitude[:, 5].tolist()[:64],
            "bin6_magnitude": magnitude[:, 6].tolist()[:64],
            "bin5_phase": np.unwrap(np.angle(spectra[:, 5])).tolist()[:64],
            "bin6_phase": np.unwrap(np.angle(spectra[:, 6])).tolist()[:64],
            "coefficient_phase": np.unwrap(np.angle(coefficient)).tolist()[:64],
        }
        print(
            f"b={band:g}: coefficient advance="
            f"{records[f'{band:g}']['coefficient_advance']:+.3f} "
            f"(2*pi*frac={2 * math.pi * (band % 1):+.3f})"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
