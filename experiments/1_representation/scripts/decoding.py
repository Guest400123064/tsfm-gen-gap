"""Linear and quadratic decoding of phase, advance, target, and frequency."""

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

BANDS = [4.0, 5.0, 5.3, 6.0, 7.0, 8.0, 10.0, 10.3, 15.0]
DELTAS = np.arange(20) * np.pi / 10
CONTEXT = 512
HORIZON = 32
N_PHASE = 16
PHASES = data.phase_grid(N_PHASE)
SEED = 0
FAMILY_SEEDS = {"phase": 1, "delta": 2, "target": 3, "frequency": 4}


def shuffled(target: np.ndarray, family: str) -> np.ndarray:
    rng = np.random.default_rng(SEED + FAMILY_SEEDS[family])
    return target[rng.permutation(len(target))]


def evaluate(
    states: np.ndarray,
    target: np.ndarray,
    folds: np.ndarray,
    family: str,
) -> dict:
    """Linear/quadratic scores with matched mean and shuffled-target controls."""
    random_target = shuffled(target, family)
    result = {"mean": probe.cv_probe(states, target, folds, kind="mean")}
    for kind in ["linear", "quadratic"]:
        result[kind] = {
            "score": probe.cv_probe(states, target, folds, kind=kind),
            "shuffle": probe.cv_probe(states, random_target, folds, kind=kind),
        }
    return result


def evaluate_frequency(
    states: np.ndarray,
    target: np.ndarray,
    folds: np.ndarray,
) -> dict:
    """Shared PCA-16 linear frequency probe and its two controls."""
    random_target = shuffled(target, "frequency")
    return {
        "mean_r2": probe.cv_probe(states, target, folds, kind="mean")["r2"],
        "linear_r2": probe.cv_probe(states, target, folds, pca_k=16)["r2"],
        "shuffle_r2": probe.cv_probe(states, random_target, folds, pca_k=16)["r2"],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/decoding.json"
    )
    args = parser.parse_args(argv)

    x, y, keys, last_phases = data.phase_advance_contexts(
        BANDS, DELTAS, PHASES, context=CONTEXT, horizon=HORIZON
    )
    model = backends.load_model("timesfm", CONTEXT, args.batch)
    p0_tokens, p20_tokens = backends.capture_timesfm(
        model,
        x,
        horizon=HORIZON,
        batch=args.batch,
        revin=True,
        all_tokens=True,
    )
    states = {
        "p0": p0_tokens[:, -1],
        "p20": p20_tokens[:, -1],
        "p0_diff": p0_tokens[:, -1] - p0_tokens[:, -2],
        "p20_diff": p20_tokens[:, -1] - p20_tokens[:, -2],
    }
    del p0_tokens, p20_tokens

    delta_folds = np.repeat(np.arange(len(DELTAS)), N_PHASE)
    phase_folds = np.tile(np.arange(N_PHASE), len(DELTAS))
    delta_target = np.repeat(
        np.column_stack([np.cos(DELTAS), np.sin(DELTAS)]), N_PHASE, axis=0
    )
    records = {}
    for band in BANDS:
        index = np.asarray([key[0] == band for key in keys])
        phase_target = np.column_stack(
            [np.cos(last_phases[index]), np.sin(last_phases[index])]
        )
        coefficients = np.asarray([probe.project(row, band) for row in y[index]])
        target = np.column_stack([coefficients.real, coefficients.imag])
        record = {"phase": {}, "delta": {}, "target": {}}
        for name in ["p0", "p20"]:
            print(f"b={band:g} phase {name}", flush=True)
            record["phase"][name] = evaluate(
                states[name][index], phase_target, phase_folds, "phase"
            )
            print(f"b={band:g} target {name}", flush=True)
            record["target"][name] = evaluate(
                states[name][index], target, delta_folds, "target"
            )
        for name in states:
            print(f"b={band:g} delta {name}", flush=True)
            record["delta"][name] = evaluate(
                states[name][index], delta_target, delta_folds, "delta"
            )
        records[f"{band:g}"] = record

    all_phase_folds = np.tile(np.arange(N_PHASE), len(BANDS) * len(DELTAS))
    all_band_folds = np.repeat(np.arange(len(BANDS)), len(DELTAS) * N_PHASE)
    band_values = np.asarray([key[0] for key in keys])
    frequency_target = np.column_stack([band_values, np.zeros(len(keys))])
    frequency = {}
    for name in ["p0", "p20"]:
        for split, folds in [
            ("held_out_phase", all_phase_folds),
            ("leave_one_band_out", all_band_folds),
        ]:
            print(f"frequency {name} {split}", flush=True)
            frequency.setdefault(name, {})[split] = evaluate_frequency(
                states[name], frequency_target, folds
            )

    output = {
        "design": {
            "model": backends.TIMESFM_ID,
            "bands": BANDS,
            "deltas": DELTAS.tolist(),
            "n_phase": N_PHASE,
            "context": CONTEXT,
            "horizon": HORIZON,
            "seed": SEED,
            "revin": True,
            "phase_target": "last input patch phase",
            "target": "true next-window complex coefficient",
            "phase_split": "leave-one-phase-out within band",
            "delta_target_split": "leave-one-delta-out within band",
            "frequency_split": (
                "shared held-out-phase decodability and leave-one-band-out "
                "generalization; PCA-16 linear probes"
            ),
            "alpha_selection": "grouped inner CV matching the outer fold unit",
            "quadratic": "degree-2 features after train-fold PCA, maximum rank 16",
            "controls": "training-fold mean and one fixed-seed target shuffle",
        },
        "bands": records,
        "frequency": frequency,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
