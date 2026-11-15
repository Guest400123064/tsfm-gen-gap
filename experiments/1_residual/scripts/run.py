"""Full-waveform residual decomposition for natural and controlled advances."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gap import backends, data, residual  # noqa: E402

BANDS = data.BANDS
DELTAS = data.DELTAS
N_PHASE = data.N_PHASE
CONTEXT = 512
HORIZON = 32
SEED = 0
METRICS = [
    "r",
    "dk",
    "g",
    "psi",
    "E_total",
    "E_in",
    "E_out",
    "E_gain",
    "E_phase",
    "E_aniso",
]
TOLERANCE = 1e-5


def summarize(rows: list[dict[str, float | complex]]) -> dict[str, float]:
    """Aggregate per-window metrics, with circular statistics for phase."""
    result = {}
    for name in METRICS:
        values = np.asarray([row[name] for row in rows])
        if np.iscomplexobj(values):
            for part in ["real", "imag"]:
                component = getattr(values, part)
                result[f"{name}_{part}_mean"] = float(component.mean())
                result[f"{name}_{part}_std"] = float(component.std())
        elif name == "psi":
            resultant = min(float(np.abs(np.exp(1j * values).mean())), 1.0)
            result["psi_mean"] = float(np.angle(np.exp(1j * values).mean()))
            result["psi_std"] = float(np.sqrt(-2 * np.log(resultant + 1e-30)))
        else:
            result[f"{name}_mean"] = float(values.mean())
            result[f"{name}_std"] = float(values.std())
    return result


def behavior_cell(cells: list[dict], band: float, delta: float) -> dict:
    matches = [
        cell
        for cell in cells
        if np.isclose(cell["b"], band) and np.isclose(cell["delta"], delta)
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one Sec 1 cell for b={band}, delta={delta}")
    return matches[0]


def consistency(summary: dict[str, float], cell: dict) -> dict[str, float]:
    return {
        "waveform_mse_mean_abs": abs(
            summary["E_total_mean"] - cell["waveform_mse_mean"]
        ),
        "waveform_mse_std_abs": abs(summary["E_total_std"] - cell["waveform_mse_std"]),
        "r_mean_abs": abs(summary["r_mean"] - cell["r_mean"]),
        "dk_mean_abs": abs(summary["dk_mean"] - cell["dk_mean"]),
    }


def capacity_join(record: dict) -> dict[str, float]:
    p20 = record["p20"]
    return {
        "p20_harmonic_r2": p20["harmonic_r2"],
        "p20_landmark_r2": p20["landmark"]["r2"],
        "p20_pca2_r2": p20["pca2"]["r2"],
        "p20_pca4_r2": p20["pca4"]["r2"],
        "capacity_model_r_median": record["model_r"],
    }


def decoding_join(record: dict) -> dict[str, float]:
    result = {}
    for family in ["phase", "delta", "target"]:
        for kind in ["linear", "quadratic"]:
            result[f"p20_{family}_{kind}_r2"] = record[family]["p20"][kind]["score"][
                "r2"
            ]
    return result


def ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    result = np.empty(len(values), dtype=float)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        result[order[start:stop]] = (start + stop - 1) / 2
        start = stop
    return result


def spearman(x: list[float], y: list[float]) -> float:
    x_rank = ranks(np.asarray(x, dtype=float))
    y_rank = ranks(np.asarray(y, dtype=float))
    if x_rank.std() == 0 or y_rank.std() == 0:
        raise ValueError("Spearman correlation is undefined for a constant input")
    return float(np.corrcoef(x_rank, y_rank)[0, 1])


def association_set(
    records: list[dict], predictors: list[str], outcomes: list[str]
) -> list[dict]:
    result = []
    for predictor in predictors:
        for outcome in outcomes:
            x = [record["joins"][predictor] for record in records]
            y = [record["metrics"][f"{outcome}_mean"] for record in records]
            result.append(
                {
                    "predictor": predictor,
                    "outcome": outcome,
                    "n": len(records),
                    "spearman_rho": spearman(x, y),
                }
            )
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "outputs")
    args = parser.parse_args(argv)

    advance_path = ROOT / "experiments/0_failure/outputs/advance.json"
    capacity_path = ROOT / "experiments/2_representation/outputs/capacity.json"
    decoding_path = ROOT / "experiments/2_representation/outputs/decoding.json"
    advance_source = json.loads(advance_path.read_text())
    capacity_source = json.loads(capacity_path.read_text())
    decoding_source = json.loads(decoding_path.read_text())
    if advance_source["design"]["n_phase"] != N_PHASE:
        raise ValueError("behavior artifact must use the shared phase grid")
    if capacity_source["design"]["bands"] != BANDS:
        raise ValueError("capacity bands differ from the shared design")
    if decoding_source["design"]["bands"] != BANDS:
        raise ValueError("decoding bands differ from the shared design")

    phases = data.phase_grid(N_PHASE)
    x_natural, y_natural, _, _ = data.pure_tone_contexts(
        BANDS, phases, context=CONTEXT, horizon=HORIZON
    )
    x_advance, y_advance, _, _ = data.phase_advance_contexts(
        BANDS, DELTAS, phases, context=CONTEXT, horizon=HORIZON
    )

    model = backends.load_model("timesfm", CONTEXT, args.batch)
    print(f"TimesFM loaded; Pass A: {len(BANDS)} bands x {N_PHASE} phases", flush=True)
    natural_prediction = backends.forecast(
        "timesfm", model, x_natural, batch=args.batch, horizon=HORIZON
    )
    print(
        f"Pass A complete; Pass B: {len(BANDS)} bands x {len(DELTAS)} advances "
        f"x {N_PHASE} phases",
        flush=True,
    )
    advance_prediction = backends.forecast(
        "timesfm", model, x_advance, batch=args.batch, horizon=HORIZON
    )
    print("Pass B inference complete", flush=True)

    natural_records = []
    natural_differences = []
    for band_index, band in enumerate(BANDS):
        sl = slice(band_index * N_PHASE, (band_index + 1) * N_PHASE)
        rows = [
            residual.decompose(pred, target, band)
            for pred, target in zip(natural_prediction[sl], y_natural[sl], strict=True)
        ]
        delta = data.natural_delta(band)
        cell = behavior_cell(advance_source["cells"], band, delta)
        summary = summarize(rows)
        difference = consistency(summary, cell)
        natural_differences.append(difference)
        natural_records.append(
            {
                "b": float(band),
                "delta": delta,
                "n_phase": N_PHASE,
                "natural": True,
                "copy": bool(np.isclose(delta, 0.0)),
                "metrics": summary,
                "behavior_abs_difference": difference,
                "joins": capacity_join(capacity_source["bands"][f"{band:g}"]),
                "sec1_behavior": cell,
            }
        )
        print(
            f"natural b={band:g} E={summary['E_total_mean']:.5f} "
            f"gain={summary['E_gain_mean']:.5f} phase={summary['E_phase_mean']:.5f} "
            f"aniso={summary['E_aniso_mean']:.5f} out={summary['E_out_mean']:.5f}",
            flush=True,
        )

    advance_records = []
    advance_differences = []
    row_index = 0
    for band in BANDS:
        for delta in DELTAS:
            sl = slice(row_index, row_index + N_PHASE)
            row_index += N_PHASE
            contexts = x_advance[sl]
            targets = y_advance[sl]
            predictions = advance_prediction[sl]
            rows = [
                residual.decompose(pred, target, band)
                for pred, target in zip(predictions, targets, strict=True)
            ]
            copy_rows = [
                residual.decompose(context[-32:], target, band)
                for context, target in zip(contexts, targets, strict=True)
            ]
            cell = behavior_cell(advance_source["cells"], band, delta)
            summary = summarize(rows)
            difference = consistency(summary, cell)
            advance_differences.append(difference)
            advance_records.append(
                {
                    "b": float(band),
                    "delta": float(delta),
                    "n_phase": N_PHASE,
                    "natural": bool(np.isclose(delta, data.natural_delta(band))),
                    "copy": bool(np.isclose(delta, 0.0)),
                    "metrics": summary,
                    "copy_reference": summarize(copy_rows),
                    "joins": decoding_join(decoding_source["bands"][f"{band:g}"]),
                    "sec1_behavior": cell,
                }
            )
        print(f"advance b={band:g} decomposition complete", flush=True)

    max_advance = max(
        value for difference in advance_differences for value in difference.values()
    )
    max_natural = max(
        value for difference in natural_differences for value in difference.values()
    )
    checks = {
        "tolerance": TOLERANCE,
        "advance_cells": len(advance_records),
        "advance_max_abs_difference": max_advance,
        "advance_pass": bool(max_advance <= TOLERANCE),
        "natural_cells": len(natural_records),
        "natural_max_abs_difference": max_natural,
        "natural_pass": bool(max_natural <= TOLERANCE),
    }
    if not checks["advance_pass"] or not checks["natural_pass"]:
        raise RuntimeError(f"behavior consistency check failed: {checks}")

    natural_predictors = [
        "p20_harmonic_r2",
        "p20_landmark_r2",
        "p20_pca2_r2",
        "p20_pca4_r2",
    ]
    residual_outcomes = ["E_total", "E_gain", "E_phase", "E_aniso", "E_out"]
    natural_associations = association_set(
        natural_records, natural_predictors, [*residual_outcomes, "r", "dk"]
    )
    for record in natural_records:
        record["joins"].update(
            decoding_join(decoding_source["bands"][f"{record['b']:g}"])
        )
    decoding_predictors = [
        f"p20_{family}_{kind}_r2"
        for family in ["delta", "target"]
        for kind in ["linear", "quadratic"]
    ]
    decoding_associations = association_set(
        natural_records, decoding_predictors, residual_outcomes
    )
    associations = {
        "design": {
            "method": "Spearman correlation of per-band aggregate metrics",
            "sample": "same 19 bands and 16 phases for all joins",
            "interpretation": "descriptive association only; no causal inference",
        },
        "natural_19": natural_associations,
        "decoding_19": decoding_associations,
    }

    output = {
        "design": {
            "model": backends.TIMESFM_ID,
            "context": CONTEXT,
            "horizon": HORIZON,
            "seed": SEED,
            "batch": args.batch,
            "natural_bands": BANDS,
            "natural_n_phase": N_PHASE,
            "advance_bands": BANDS,
            "deltas": DELTAS.tolist(),
            "advance_n_phase": N_PHASE,
            "sources": {
                "behavior": str(advance_path.relative_to(ROOT)),
                "capacity": str(capacity_path.relative_to(ROOT)),
                "decoding": str(decoding_path.relative_to(ROOT)),
            },
        },
        "conventions": {
            "projection": "least-squares cos/sin basis; never a DFT bin",
            "normalization": "per-window ||y||^2, then mean/std across phases",
            "ratio": "khat=z(y_hat)/z(y); g=abs(khat); psi=wrapped angle(khat)",
            "phase_aggregation": "circular mean and circular population std of psi",
            "decomposition": (
                "E_total=E_in+E_out; E_in=E_gain+E_phase+E_aniso; "
                "E_gain=(g-1)^2; E_phase=2g(1-cos(psi))"
            ),
            "copy": "last input patch predictor, decomposed through the same projector",
            "scope": (
                "descriptive waveform residuals; no intervention or sufficiency claim"
            ),
        },
        "natural": natural_records,
        "advance": advance_records,
        "consistency": checks,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "decomposition.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )
    (args.output_dir / "associations.json").write_text(
        json.dumps(associations, indent=2, allow_nan=False) + "\n"
    )
    print(f"wrote {args.output_dir / 'decomposition.json'}")
    print(f"wrote {args.output_dir / 'associations.json'}")
    print(f"consistency: {checks}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
