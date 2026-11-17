"""Two-tone superposition test for the fitted complex frequency response."""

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
N_PHASE = data.N_PHASE
PAIRS = [
    (0.25, 4.0),
    (0.25, 8.0),
    (1.0, 8.0),
    (4.0, 7.0),
    (4.0, 10.0),
    (4.0, 15.0),
    (5.0, 8.0),
    (5.0, 10.0),
    (6.0, 7.0),
    (6.0, 15.0),
    (7.0, 8.0),
    (7.0, 10.0),
    (8.0, 10.0),
    (8.0, 15.0),
    (9.0, 15.0),
]
RATIOS = ((1.0, 1.0), (1.0, 0.5))
SEED = 0


def joint_coefficients(
    waveform: np.ndarray, bands: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    basis = np.column_stack(
        [
            probe.band_basis(HORIZON, bands[0]),
            probe.band_basis(HORIZON, bands[1]),
        ]
    )
    gram = basis.T @ basis
    inverse = np.linalg.inv(gram)
    return inverse @ basis.T @ waveform, gram


def kappa_lookup(cell: dict) -> complex:
    return complex(
        cell["abs_kappa"] * np.cos(np.deg2rad(cell["arg_kappa_deg"])),
        cell["abs_kappa"] * np.sin(np.deg2rad(cell["arg_kappa_deg"])),
    )


def target_coefficient(amplitude: float, band: float, phase: float) -> complex:
    return amplitude * np.exp(1j * (phase + 2 * np.pi * band * 16))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--kappa", type=Path, default=HERE.parent / "outputs/kappa.json"
    )
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/superposition.json"
    )
    args = parser.parse_args(argv)

    kappa = json.loads(args.kappa.read_text())
    rng = np.random.default_rng(SEED)
    phases = rng.uniform(0, 2 * np.pi, size=(len(PAIRS), len(RATIOS), N_PHASE, 2))
    t = np.arange(CONTEXT + HORIZON)
    contexts, targets, index = [], [], []
    for pair_index, (b1, b2) in enumerate(PAIRS):
        for ratio_index, (a1, a2) in enumerate(RATIOS):
            for phase_index in range(N_PHASE):
                p1, p2 = phases[pair_index, ratio_index, phase_index]
                signal = np.sqrt(2) * (
                    a1 * np.cos(2 * np.pi * b1 * t / 32 + p1)
                    + a2 * np.cos(2 * np.pi * b2 * t / 32 + p2)
                )
                contexts.append(signal[:CONTEXT])
                targets.append(signal[CONTEXT:])
                index.append((b1, b2, a1, a2, p1, p2))
    contexts = np.asarray(contexts, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.float32)
    model_results = {}
    for name in ("timesfm", "bolt", "timestral"):
        model = backends.load_model(name, CONTEXT, args.batch)
        forecast = backends.forecast(
            name, model, contexts, batch=args.batch, horizon=HORIZON
        )
        rows = []
        band_map = {cell["b"]: cell for cell in kappa["models"][name]["bands"]}
        band_values = list(band_map)
        for row, (b1, b2, a1, a2, p1, p2) in enumerate(index):
            c_actual, gram = joint_coefficients(forecast[row], (b1, b2))
            z1 = target_coefficient(np.sqrt(2) * a1, b1, p1)
            z2 = target_coefficient(np.sqrt(2) * a2, b2, p2)
            c_target = np.asarray([z1.real, -z1.imag, z2.real, -z2.imag])
            # Kappa lookup by band.
            k1 = complex(
                band_map[b1]["abs_kappa"]
                * np.cos(np.deg2rad(band_map[b1]["arg_kappa_deg"])),
                band_map[b1]["abs_kappa"]
                * np.sin(np.deg2rad(band_map[b1]["arg_kappa_deg"])),
            )
            k2 = complex(
                band_map[b2]["abs_kappa"]
                * np.cos(np.deg2rad(band_map[b2]["arg_kappa_deg"])),
                band_map[b2]["abs_kappa"]
                * np.sin(np.deg2rad(band_map[b2]["arg_kappa_deg"])),
            )
            c_pred = np.asarray(
                [
                    (k1 * z1).real,
                    -(k1 * z1).imag,
                    (k2 * z2).real,
                    -(k2 * z2).imag,
                ]
            )
            residual = c_actual - c_pred
            target_energy = float(c_target @ gram @ c_target)
            e_super = float(residual @ gram @ residual / target_energy)
            residual_target = c_actual - c_target
            e_joint = float(residual_target @ gram @ residual_target / target_energy)
            # Random-band kappa control.
            choices = [band for band in band_values if band not in {b1, b2}]
            shuffle_b1, shuffle_b2 = rng.choice(choices, size=2, replace=False)

            k1s = kappa_lookup(band_map[shuffle_b1])
            k2s = kappa_lookup(band_map[shuffle_b2])
            c_shuffle = np.asarray(
                [
                    (k1s * z1).real,
                    -(k1s * z1).imag,
                    (k2s * z2).real,
                    -(k2s * z2).imag,
                ]
            )
            residual_shuffle = c_actual - c_shuffle
            e_shuffle = float(
                residual_shuffle @ gram @ residual_shuffle / target_energy
            )
            # Per-band inverse of the fitted kappa applied to the actual forecast.
            c_inverse = np.asarray(
                [
                    (c_actual[0] - 1j * c_actual[1]) / k1,
                    (c_actual[2] - 1j * c_actual[3]) / k2,
                ]
            )
            c_inverse = np.asarray(
                [
                    c_inverse[0].real,
                    -c_inverse[0].imag,
                    c_inverse[1].real,
                    -c_inverse[1].imag,
                ]
            )
            residual_inverse = c_inverse - c_target
            e_inverse = float(
                residual_inverse @ gram @ residual_inverse / target_energy
            )
            rows.append(
                {
                    "b1": b1,
                    "b2": b2,
                    "a1": a1,
                    "a2": a2,
                    "e_super": e_super,
                    "e_shuffle": e_shuffle,
                    "e_joint": e_joint,
                    "e_inverse": e_inverse,
                }
            )
        model_results[name] = {
            "summary": {
                "mean_e_super": float(np.mean([row["e_super"] for row in rows])),
                "median_e_super": float(np.median([row["e_super"] for row in rows])),
                "mean_e_joint": float(np.mean([row["e_joint"] for row in rows])),
                "median_e_joint": float(np.median([row["e_joint"] for row in rows])),
                "mean_e_shuffle": float(np.mean([row["e_shuffle"] for row in rows])),
                "mean_e_inverse": float(np.mean([row["e_inverse"] for row in rows])),
                "n": len(rows),
            },
            "rows": rows,
        }
        print(name, json.dumps(model_results[name]["summary"]))
    output = {
        "design": {
            "pairs": PAIRS,
            "ratios": RATIOS,
            "n_phase": N_PHASE,
            "seed": SEED,
            "context": CONTEXT,
            "horizon": HORIZON,
            "prediction": (
                "sum of per-band kappa*z_component; compare with actual "
                "joint in-band coefficients"
            ),
        },
        "models": model_results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
