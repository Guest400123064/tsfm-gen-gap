"""Even-phase ring fits and their association with natural NMSE."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

LAYERS = (0, 5, 10, 15, 20)
BLOCK = 5
N_BOOT = 2000
SEED = 0


def fit_even(h: np.ndarray, phases: np.ndarray) -> dict:
    even = np.arange(0, len(phases), 2)
    odd = np.arange(1, len(phases), 2)
    design = np.column_stack(
        [np.ones(len(even)), np.cos(phases[even]), np.sin(phases[even])]
    )
    center, a, b = np.linalg.lstsq(design, h[even], rcond=None)[0]
    train_prediction = (
        center + np.cos(phases[even])[:, None] * a + np.sin(phases[even])[:, None] * b
    )
    test_prediction = (
        center + np.cos(phases[odd])[:, None] * a + np.sin(phases[odd])[:, None] * b
    )
    train_residual = np.sum((h[even] - train_prediction) ** 2)
    test_residual = np.sum((h[odd] - test_prediction) ** 2)
    train_variation = np.sum((h[even] - h[even].mean(axis=0)) ** 2)
    test_variation = np.sum((h[odd] - h[odd].mean(axis=0)) ** 2)
    coefficients = np.column_stack([a, b])
    singular = np.linalg.svd(coefficients, compute_uv=False)
    landmark = even[[0, 2, 4]]
    landmark_design = np.column_stack(
        [np.ones(3), np.cos(phases[landmark]), np.sin(phases[landmark])]
    )
    landmark_center, landmark_a, landmark_b = np.linalg.lstsq(
        landmark_design, h[landmark], rcond=None
    )[0]
    landmark_prediction = (
        landmark_center
        + np.cos(phases[odd])[:, None] * landmark_a
        + np.sin(phases[odd])[:, None] * landmark_b
    )
    landmark_residual = np.sum((h[odd] - landmark_prediction) ** 2)
    centered = h - h.mean(axis=0)
    total_singular = np.linalg.svd(centered, compute_uv=False)
    return {
        "harmonic_r2": float(1 - test_residual / (test_variation + 1e-30)),
        "train_r2": float(1 - train_residual / (train_variation + 1e-30)),
        "landmark_r2": float(1 - landmark_residual / (test_variation + 1e-30)),
        "radius": float(np.sqrt((np.linalg.norm(a) ** 2 + np.linalg.norm(b) ** 2) / 2)),
        "condition": float(singular[1] / (singular[0] + 1e-30)),
        "top2_share": float(
            np.sum(total_singular[:2] ** 2) / (np.sum(total_singular**2) + 1e-30)
        ),
    }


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


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    xr = ranks(np.asarray(x, dtype=float))
    yr = ranks(np.asarray(y, dtype=float))
    if xr.std() == 0 or yr.std() == 0:
        return float("nan")
    return float(np.corrcoef(xr, yr)[0, 1])


def block_ci(
    x: np.ndarray, y: np.ndarray, rng: np.random.Generator
) -> tuple[float, float]:
    n = len(x)
    n_block = int(np.ceil(n / BLOCK))
    samples = []
    for _ in range(N_BOOT):
        starts = rng.integers(0, n - BLOCK + 1, size=n_block)
        index = np.concatenate([np.arange(start, start + BLOCK) for start in starts])[
            :n
        ]
        samples.append(spearman(x[index], y[index]))
    samples = np.asarray(samples)
    return float(np.nanquantile(samples, 0.025)), float(np.nanquantile(samples, 0.975))


def natural_model_metrics(sweep: dict, residual: dict) -> dict[float, dict]:
    cells = sweep["models"]["timesfm"]["cells"]
    residual_cells = residual["models"]["timesfm"]["cells"]
    result = {}
    for cell, residual_cell in zip(cells, residual_cells, strict=True):
        if not cell["natural"]:
            continue
        result[float(cell["b"])] = {
            "nmse": float(cell["mse_mean"]),
            "e_in": float(residual_cell["e_in_mean"]),
            "e_out": float(residual_cell["e_out_mean"]),
        }
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--states", type=Path, default=HERE.parent / "outputs/states.npz"
    )
    parser.add_argument(
        "--sweep", type=Path, default=ROOT / "experiments/0_failure/outputs/sweep.json"
    )
    parser.add_argument(
        "--residual",
        type=Path,
        default=ROOT / "experiments/1_residual/outputs/decomposition.json",
    )
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/geometry.json"
    )
    args = parser.parse_args(argv)

    cache = np.load(args.states)
    bands = cache["bands"]
    phases = cache["phases"]
    sweep = json.loads(args.sweep.read_text())
    residual = json.loads(args.residual.read_text())
    metrics = natural_model_metrics(sweep, residual)
    records = []
    for index, band in enumerate(bands):
        record = {"b": float(band)}
        for layer in LAYERS:
            states = cache[f"p{layer}"].reshape(len(bands), len(phases), -1)[index]
            record[f"p{layer}"] = fit_even(states, phases)
        record.update(metrics[float(band)])
        records.append(record)
        print(
            f"b={band:g} p0={record['p0']['harmonic_r2']:.3f} "
            f"p20={record['p20']['harmonic_r2']:.3f}"
        )

    correlations = []
    rng = np.random.default_rng(SEED)
    groups = {
        "pooled": np.ones(len(records), dtype=bool),
        "integer": np.isclose(bands % 1, 0),
        "fractional": ~np.isclose(bands % 1, 0),
    }
    for layer in LAYERS:
        for group, mask in groups.items():
            x = np.asarray([record[f"p{layer}"]["harmonic_r2"] for record in records])[
                mask
            ]
            y = np.asarray([record["nmse"] for record in records])[mask]
            low, high = block_ci(x, y, rng)
            correlations.append(
                {
                    "layer": layer,
                    "group": group,
                    "rho": spearman(x, y),
                    "ci_low": low,
                    "ci_high": high,
                    "n": int(mask.sum()),
                }
            )
    output = {
        "design": {
            "model": "google/timesfm-2.5-200m-pytorch",
            "bands": bands.tolist(),
            "n_phase": len(phases),
            "layers": list(LAYERS),
            "fit": "harmonic c + a cos + b sin on even phases; R2 on odd phases",
            "landmark": "indices 0,2,4 of even phases",
            "bootstrap": {"block": BLOCK, "n": N_BOOT, "seed": SEED},
            "context_sha256": cache["context_sha256"].item(),
        },
        "correlations": correlations,
        "bands": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
