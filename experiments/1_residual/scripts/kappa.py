"""Per-model complex frequency response on stored natural forecasts."""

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
MODELS = ("timesfm", "bolt", "timestral")


def coefficients(waveform: np.ndarray, band: float) -> tuple[np.ndarray, np.ndarray]:
    basis = probe.band_basis(HORIZON, band)
    gram = basis.T @ basis
    inverse = np.linalg.inv(gram)
    return inverse @ basis.T @ waveform, gram


def in_band_error(
    coefficient_hat: np.ndarray, coefficient: np.ndarray, gram: np.ndarray
) -> float:
    residual = coefficient_hat - coefficient
    numerator = (residual.conj() @ gram @ residual).real
    denominator = (coefficient.conj() @ gram @ coefficient).real
    return float(numerator / denominator)


def out_of_band_error(
    waveform: np.ndarray, target: np.ndarray, coefficient: np.ndarray, band: float
) -> float:
    basis = probe.band_basis(HORIZON, band)
    residual = waveform - basis @ coefficient
    return float(np.mean(residual**2) / np.mean(target**2))


def corrected_coefficient(z_hat: complex, kappa: complex) -> np.ndarray:
    z = z_hat / kappa
    return np.asarray([z.real, -z.imag])


def classify(after: float, spread: float) -> str:
    if after < 0.3 and spread < 15:
        return "calibration"
    if after < 0.3:
        return "partial"
    return "collapse"


def one_model(
    target: np.ndarray,
    prediction: np.ndarray,
    bands: np.ndarray,
    deltas: np.ndarray,
    threshold: float,
) -> dict:
    phases = data.phase_grid(data.N_PHASE)
    cells = []
    for index, band in enumerate(bands):
        delta_index = int(
            np.flatnonzero(np.isclose(deltas, data.natural_delta(band)))[0]
        )
        forecasts = prediction[index, delta_index]
        targets = target[index, delta_index]
        coefficient = np.asarray([coefficients(w, band)[0] for w in targets])
        coefficient_hat = np.asarray([coefficients(w, band)[0] for w in forecasts])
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
        e_out = float(
            np.mean(
                [
                    out_of_band_error(
                        forecasts[k], targets[k], coefficient_hat[k], band
                    )
                    for k in range(len(phases))
                ]
            )
        )
        cell = {"b": float(band), "nmse": nmse, "e_out": e_out}
        even = np.arange(0, len(phases), 2)
        odd = np.arange(1, len(phases), 2)
        kappa = np.sum(np.conj(z[even]) * z_hat[even]) / np.sum(np.abs(z[even]) ** 2)
        before = float(
            np.mean(
                [in_band_error(coefficient_hat[k], coefficient[k], gram) for k in odd]
            )
        )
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
        spread = float(np.std(np.angle(z_hat[even] / z[even], deg=True)))
        cell.update(
            {
                "e_in_before": before,
                "e_in_after": after,
                "reduction": float(1 - after / (before + 1e-30)),
                "abs_kappa": float(abs(kappa)),
                "arg_kappa_deg": float(np.angle(kappa, deg=True)),
                "phase_spread_deg": spread,
                "classification": (
                    "working" if nmse <= threshold else classify(after, spread)
                ),
            }
        )
        cells.append(cell)
    failing = [cell for cell in cells if cell["classification"] != "working"]
    summary = {
        "failing_n": len(failing),
        "calibration_n": sum(
            cell["classification"] == "calibration" for cell in failing
        ),
        "partial_n": sum(cell["classification"] == "partial" for cell in failing),
        "collapse_n": sum(cell["classification"] == "collapse" for cell in failing),
        "nmse_mean": float(np.mean([cell["nmse"] for cell in cells])),
        "e_in_after_mean": float(
            np.mean([cell.get("e_in_after", 0.0) for cell in cells])
        ),
        "e_out_mean": float(np.mean([cell["e_out"] for cell in cells])),
    }
    summary["explained_share"] = float(
        1 - (summary["e_in_after_mean"] + summary["e_out_mean"]) / summary["nmse_mean"]
    )
    return {"summary": summary, "bands": cells, "failing": failing}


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
    models = {}
    for name in MODELS:
        prediction = cache[name].reshape(len(bands), len(deltas), len(phases), HORIZON)
        models[name] = one_model(target, prediction, bands, deltas, args.threshold)
        print(name, json.dumps(models[name]["summary"]))
    output = {
        "design": {
            "source": str(args.forecasts),
            "threshold": args.threshold,
            "fit": "complex least squares on even phases",
            "evaluate": "odd phases",
            "classification": (
                "calibration if after<0.3 and spread<15 degrees; partial if "
                "after<0.3; otherwise collapse"
            ),
        },
        "models": models,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
