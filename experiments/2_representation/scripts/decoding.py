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
LAYERS = (5, 10, 15, 20)
FAMILY_SEEDS = {
    "phase": 1,
    "delta": 2,
    "target": 3,
    "frequency": 4,
    "target_non_natural": 5,
}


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


def evaluate_linear(
    states: np.ndarray,
    target: np.ndarray,
    folds: np.ndarray,
    family: str,
) -> dict:
    """Linear score with matched mean and shuffled-target controls."""
    random_target = shuffled(target, family)
    return {
        "mean": probe.cv_probe(states, target, folds, kind="mean"),
        "linear": {
            "score": probe.cv_probe(states, target, folds, kind="linear"),
            "shuffle": probe.cv_probe(states, random_target, folds, kind="linear"),
        },
    }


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


def band_rows(keys: list[tuple], band: float) -> np.ndarray:
    """Boolean rows for one band, asserting a contiguous full design block."""
    index = np.asarray([key[0] == band for key in keys], dtype=bool)
    positions = np.flatnonzero(index)
    expected = len(DELTAS) * N_PHASE
    if len(positions) != expected:
        raise ValueError(f"b={band:g} has {len(positions)} rows, expected {expected}")
    if positions[-1] - positions[0] + 1 != expected:
        raise ValueError(f"b={band:g} rows are not contiguous in the corpus")
    expected_keys = [
        (band, float(delta), float(phase)) for delta in DELTAS for phase in PHASES
    ]
    if [keys[i] for i in positions] != expected_keys:
        raise ValueError(f"b={band:g} rows are not in delta-major, phase-minor order")
    return index


def check_alignment(
    n_rows: int,
    keys: list[tuple],
    last_phases: np.ndarray,
    states: dict[str, np.ndarray],
    p0_tokens: np.ndarray,
    p20_tokens: np.ndarray,
) -> None:
    """Fail fast on any row-count, token-count, or fold-unit mismatch."""
    if len(keys) != n_rows or len(last_phases) != n_rows:
        raise ValueError(
            f"corpus has {len(keys)} keys and {len(last_phases)} phases, "
            f"expected {n_rows}"
        )
    n_token = CONTEXT // backends.PATCH
    for name, tokens in [("p0", p0_tokens), ("p20", p20_tokens)]:
        if tokens.ndim != 3 or tokens.shape[:2] != (n_rows, n_token):
            raise ValueError(
                f"{name} tokens have shape {tokens.shape}, "
                f"expected ({n_rows}, {n_token}, hidden)"
            )
    for name, state in states.items():
        if state.ndim != 2 or len(state) != n_rows:
            raise ValueError(
                f"{name} state has shape {state.shape}, expected ({n_rows}, hidden)"
            )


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
    n_rows = len(BANDS) * len(DELTAS) * N_PHASE
    if len(y) != n_rows:
        raise ValueError(f"targets have {len(y)} rows, expected {n_rows}")

    model = backends.load_model("timesfm", CONTEXT, args.batch)
    captured = backends.capture_timesfm_layers(
        model,
        x,
        layers=(0, *LAYERS),
        horizon=HORIZON,
        batch=args.batch,
        revin=True,
        full_layers=(0, 20),
    )
    p0_tokens, p20_tokens = captured[0], captured[20]
    layer_names = ["p0", *(f"p{p}" for p in LAYERS)]
    states = {
        "p0": p0_tokens[:, -1],
        "p20": p20_tokens[:, -1],
        "p0_diff": p0_tokens[:, -1] - p0_tokens[:, -2],
        "p20_diff": p20_tokens[:, -1] - p20_tokens[:, -2],
    }
    for p in LAYERS:
        states[f"p{p}"] = captured[p][:, -1] if captured[p].ndim == 3 else captured[p]
    check_alignment(n_rows, keys, last_phases, states, p0_tokens, p20_tokens)
    del p0_tokens, p20_tokens

    delta_folds = np.repeat(np.arange(len(DELTAS)), N_PHASE)
    phase_folds = np.tile(np.arange(N_PHASE), len(DELTAS))
    if len(delta_folds) != len(DELTAS) * N_PHASE:
        raise ValueError("delta fold template does not match the per-band block")
    if len(phase_folds) != len(DELTAS) * N_PHASE:
        raise ValueError("phase fold template does not match the per-band block")
    delta_target = np.repeat(
        np.column_stack([np.cos(DELTAS), np.sin(DELTAS)]), N_PHASE, axis=0
    )
    records = {}
    non_natural = {}
    for band in BANDS:
        index = band_rows(keys, band)
        phase_target = np.column_stack(
            [np.cos(last_phases[index]), np.sin(last_phases[index])]
        )
        coefficients = np.asarray([probe.project(row, band) for row in y[index]])
        target = np.column_stack([coefficients.real, coefficients.imag])
        if len(target) != len(delta_folds):
            raise ValueError(f"b={band:g} target/fold length mismatch")
        record = {
            "phase": {},
            "delta": {},
            "target": {},
            "layers": {"delta": {}, "target": {}},
        }
        for name in ["p0", "p20"]:
            print(f"b={band:g} phase {name}", flush=True)
            record["phase"][name] = evaluate(
                states[name][index], phase_target, phase_folds, "phase"
            )
            print(f"b={band:g} target {name}", flush=True)
            record["target"][name] = evaluate(
                states[name][index], target, delta_folds, "target"
            )
        for name in ["p0", "p20", "p0_diff", "p20_diff"]:
            print(f"b={band:g} delta {name}", flush=True)
            record["delta"][name] = evaluate(
                states[name][index], delta_target, delta_folds, "delta"
            )
        for name in layer_names:
            print(f"b={band:g} layer {name}", flush=True)
            record["layers"]["delta"][name] = evaluate_linear(
                states[name][index], delta_target, delta_folds, "delta"
            )
            record["layers"]["target"][name] = evaluate_linear(
                states[name][index], target, delta_folds, "target"
            )

        if abs(data.natural_delta(band)) < 1e-12:
            keep = DELTAS[delta_folds] != 0
            if not keep.any():
                raise ValueError(f"b={band:g} has only the copy advance")
            record["target_non_natural"] = {}
            summary = {}
            for name in layer_names:
                result = evaluate_linear(
                    states[name][index][keep],
                    target[keep],
                    delta_folds[keep],
                    "target_non_natural",
                )
                record["target_non_natural"][name] = result
                summary[name] = {
                    "n_rows": int(keep.sum()),
                    "n_excluded_delta0": int((~keep).sum()),
                    "linear_r2": result["linear"]["score"]["r2"],
                    "shuffle_r2": result["linear"]["shuffle"]["r2"],
                }
            non_natural[f"{band:g}"] = summary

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

    non_natural_aggregate = {
        name: float(
            np.mean(
                [
                    band_summary[name]["linear_r2"]
                    for band_summary in non_natural.values()
                ]
            )
        )
        for name in layer_names
    }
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
            "layers": list(LAYERS),
            "layer_convention": (
                "p0 tokenizer output; pN output of 1-indexed block N; "
                "p20 final block; last token on the deployed revin path"
            ),
            "phase_target": "last input patch phase",
            "target": "true next-window complex coefficient",
            "phase_split": "leave-one-phase-out within band",
            "delta_target_split": "leave-one-delta-out within band",
            "layer_probes": (
                "linear advance and true-target probes at p0/p5/p10/p15/p20 "
                "with the same folds, scaling, ridge, and inner alpha selection"
            ),
            "non_natural_target": (
                "integer bands, all advances except Delta=0 (copy), same "
                "leave-one-delta-out protocol"
            ),
            "frequency_split": (
                "shared held-out-phase decodability and leave-one-band-out "
                "generalization; PCA-16 linear probes"
            ),
            "alpha_selection": "grouped inner CV matching the outer fold unit",
            "quadratic": "degree-2 features after train-fold PCA, maximum rank 16",
            "controls": "training-fold mean and one fixed-seed target shuffle",
        },
        "bands": records,
        "non_natural_target": {
            "definition": (
                "integer bands only; Delta=0 is excluded because it is repeated-"
                "patch copy and the natural continuation for those bands"
            ),
            "aggregate_linear_r2": non_natural_aggregate,
            "bands": non_natural,
        },
        "frequency": frequency,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
