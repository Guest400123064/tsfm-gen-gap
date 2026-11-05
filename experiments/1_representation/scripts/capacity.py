"""Landmark 2-D ring probe versus fold-safe PCA capacity."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gap import backends, data, geometry, probe  # noqa: E402

BANDS = [1, 2, 3, 4, 4.5, 5, 5.3, 6, 6.5, 7, 8, 9, 10, 10.3, 11, 12, 13, 14, 15]
CONTEXT = 512
HORIZON = 32
N_PHASE = 32
PHASES = data.phase_grid(N_PHASE)
LANDMARKS = (0, N_PHASE // 4, N_PHASE // 2)
TEST = np.asarray([i for i in range(N_PHASE) if i not in LANDMARKS])


def score_state(
    hidden: np.ndarray,
    target: np.ndarray,
    phases: np.ndarray,
    ks: tuple[int, ...] = (2, 4),
) -> dict:
    """Landmark probe, PCA probes, and plane agreement for one state."""
    geom = geometry.harmonic_geometry(hidden, phases, LANDMARKS)
    landmark = probe.probe_score(geom["coordinates"], target, TEST)
    record = {
        "landmark": landmark,
        "harmonic_r2": geom["harmonic_r2"],
        "condition": geom["condition"],
        "plane_angle": geometry.plane_angles(geom["plane"], geometry.pca_plane(hidden)),
    }
    for k in ks:
        record[f"pca{k}"] = probe.pca_probe(hidden, target, k, TEST)
    return record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/capacity.json"
    )
    args = parser.parse_args(argv)

    model = backends.load_model("timesfm", CONTEXT, args.batch)
    records = {}
    for band in BANDS:
        x, y, _keys, phases = data.pure_tone_contexts(
            [band], PHASES, context=CONTEXT, horizon=HORIZON
        )
        coefficients = np.asarray([probe.project(row, band) for row in y])
        target = np.column_stack([coefficients.real, coefficients.imag])
        p0, p20 = backends.capture_timesfm(
            model, x, horizon=HORIZON, batch=args.batch, revin=True
        )
        prediction = backends.forecast(
            "timesfm", model, x, batch=args.batch, horizon=HORIZON
        )
        model_r = float(
            np.median(
                [probe.retention(prediction[i], y[i], band) for i in range(len(x))]
            )
        )
        record = {
            "b": band,
            "model_r": model_r,
            "p0": score_state(p0, target, phases),
            "p20": score_state(p20, target, phases),
        }
        records[f"{band:g}"] = record
        print(
            f"b={band:g} r={model_r:.3f} | "
            f"L={record['p20']['landmark']['r2']:.3f} "
            f"P2={record['p20']['pca2']['r2']:.3f} "
            f"P4={record['p20']['pca4']['r2']:.3f} "
            f"angle={record['p20']['plane_angle'][1]:.2f}"
        )

    output = {
        "design": {
            "model": backends.TIMESFM_ID,
            "bands": BANDS,
            "n_phase": N_PHASE,
            "landmarks": list(LANDMARKS),
            "test_phases": TEST.tolist(),
            "context": CONTEXT,
            "horizon": HORIZON,
            "probe": "landmark 2-D plane vs fold-safe PCA2/PCA4",
        },
        "bands": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
