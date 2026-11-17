"""Per-band complex calibration error on stored natural forecasts."""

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


def coefficients(waveform: np.ndarray, band: float) -> tuple[np.ndarray, np.ndarray]:
    basis = probe.band_basis(HORIZON, band)
    gram = basis.T @ basis
    inverse = np.linalg.inv(gram)
    coefficient = inverse @ basis.T @ waveform
    return coefficient, gram


def in_band_error(
    coefficient_hat: np.ndarray, coefficient: np.ndarray, gram: np.ndarray
) -> float:
    residual = coefficient_hat - coefficient
    numerator = (residual.conj() @ gram @ residual).real
    denominator = (coefficient.conj() @ gram @ coefficient).real
    return float(numerator / denominator)


def corrected_coefficient(z_hat: complex, kappa: complex) -> np.ndarray:
    z = z_hat / kappa
    return np.asarray([z.real, -z.imag])


def out_of_band_error(
    waveform: np.ndarray, target: np.ndarray, coefficient: np.ndarray, band: float
) -> float:
    basis = probe.band_basis(HORIZON, band)
    residual = waveform - basis @ coefficient
    return float(np.mean(residual**2) / np.mean(target**2))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--forecasts",
        type=Path,
        default=HERE.parent.parent / "0_failure/outputs/forecasts.npz",
    )
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/kappa.json"
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args(argv)

    cache = np.load(args.forecasts)
    bands = cache["bands"]
    deltas = cache["deltas"]
    phases = data.phase_grid(data.N_PHASE)
    target = cache["target"].reshape(len(bands), len(deltas), len(phases), HORIZON)
    prediction = cache["timesfm"].reshape(len(bands), len(deltas), len(phases), HORIZON)
    cells = []
    for index, band in enumerate(bands):
        delta_index = int(
            np.flatnonzero(np.isclose(deltas, data.natural_delta(band)))[0]
        )
        forecasts = prediction[index, delta_index]
        targets = target[index, delta_index]
        coefficient = np.asarray([coefficients(wave, band)[0] for wave in targets])
        coefficient_hat = np.asarray(
            [coefficients(wave, band)[0] for wave in forecasts]
        )
        gram = coefficients(targets[0], band)[1]
        z = coefficient[:, 0] - 1j * coefficient[:, 1]
        z_hat = coefficient_hat[:, 0] - 1j * coefficient_hat[:, 1]
        nmse = float(
            np.mean(
                [
                    np.mean((forecast - truth) ** 2) / np.mean(truth**2)
                    for forecast, truth in zip(forecasts, targets, strict=True)
                ]
            )
        )
        if nmse <= args.threshold:
            cells.append(
                {
                    "b": float(band),
                    "nmse": nmse,
                    "e_in_before": float(
                        np.mean(
                            [
                                in_band_error(coefficient_hat[k], coefficient[k], gram)
                                for k in range(len(phases))
                            ]
                        )
                    ),
                    "e_out": float(
                        np.mean(
                            [
                                out_of_band_error(
                                    forecasts[k], targets[k], coefficient_hat[k], band
                                )
                                for k in range(len(phases))
                            ]
                        )
                    ),
                    "classification": "working",
                }
            )
            continue

        even = np.arange(0, len(phases), 2)
        odd = np.arange(1, len(phases), 2)
        kappa = np.sum(np.conj(z[even]) * z_hat[even]) / np.sum(np.abs(z[even]) ** 2)
        after = float(
            np.mean(
                [
                    in_band_error(
                        corrected_coefficient(z_hat[k], kappa), coefficient[k], gram
                    )
                    for k in odd
                ]
            )
        )
        before = float(
            np.mean(
                [in_band_error(coefficient_hat[k], coefficient[k], gram) for k in odd]
            )
        )
        spread = float(np.std(np.angle(z_hat[even] / z[even], deg=True)))
        if after < 0.3 and spread < 15:
            classification = "calibration"
        elif after < 0.3:
            classification = "partial"
        else:
            classification = "collapse"
        cells.append(
            {
                "b": float(band),
                "nmse": nmse,
                "e_in_before": before,
                "e_in_after": after,
                "e_out": float(
                    np.mean(
                        [
                            out_of_band_error(
                                forecasts[k], targets[k], coefficient_hat[k], band
                            )
                            for k in range(len(phases))
                        ]
                    )
                ),
                "reduction": float(1 - after / (before + 1e-30)),
                "abs_kappa": float(abs(kappa)),
                "arg_kappa_deg": float(np.angle(kappa, deg=True)),
                "phase_spread_deg": spread,
                "classification": classification,
            }
        )
    failing = [cell for cell in cells if cell["classification"] != "working"]
    summary = {
        "failing_n": len(failing),
        "calibration_n": sum(
            cell["classification"] == "calibration" for cell in failing
        ),
        "partial_n": sum(cell["classification"] == "partial" for cell in failing),
        "collapse_n": sum(cell["classification"] == "collapse" for cell in failing),
        "median_reduction": float(
            np.median(
                [
                    cell["reduction"]
                    for cell in failing
                    if cell["classification"] in {"calibration", "partial"}
                ]
            )
        ),
    }
    output = {
        "design": {
            "model": "google/timesfm-2.5-200m-pytorch",
            "source": str(args.forecasts),
            "threshold": args.threshold,
            "fit": "complex least squares on even phases",
            "evaluate": "odd phases",
            "classification": (
                "calibration if after<0.3 and spread<15 degrees; partial if "
                "after<0.3; otherwise collapse"
            ),
        },
        "summary": summary,
        "failing": failing,
        "working": [cell for cell in cells if cell["classification"] == "working"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
