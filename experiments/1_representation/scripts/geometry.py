"""Tokenizer versus last-layer harmonic ring geometry."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gap import backends, data, geometry  # noqa: E402

CONTEXT = 512
HORIZON = 32
N_PHASE = data.N_PHASE
PHASES = data.phase_grid(N_PHASE)


def top2_share(states: np.ndarray) -> float:
    """Fraction of centered variance in the top two principal components."""
    centered = states - states.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    return float(np.sum(singular[:2] ** 2) / (np.sum(singular**2) + 1e-30))


def summarize(hidden: np.ndarray, phases: np.ndarray) -> dict:
    """Ring geometry for one state matrix."""
    result = geometry.harmonic_geometry(hidden, phases)
    return {
        "harmonic_r2": result["harmonic_r2"],
        "top2_share": top2_share(hidden),
        "radius": result["radius"],
        "condition": result["condition"],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lo", type=float, default=0.1)
    parser.add_argument("--hi", type=float, default=15.0)
    parser.add_argument("--step", type=float, default=0.1)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/geometry.json"
    )
    args = parser.parse_args(argv)

    bands = np.round(np.arange(args.lo, args.hi + args.step / 2, args.step), 6)
    model = backends.load_model("timesfm", CONTEXT, args.batch)
    records = []
    p0_planes, p20_planes = [], []
    for band in bands:
        x, _y, _keys, phases = data.pure_tone_contexts(
            [float(band)], PHASES, context=CONTEXT, horizon=HORIZON
        )
        p0, p20 = backends.capture_timesfm(
            model, x, horizon=HORIZON, batch=args.batch, revin=True
        )
        p0_plane = geometry.harmonic_geometry(p0, phases)["plane"]
        p20_plane = geometry.harmonic_geometry(p20, phases)["plane"]
        p0_planes.append(p0_plane)
        p20_planes.append(p20_plane)
        records.append(
            {
                "b": float(band),
                "p0": summarize(p0, phases),
                "p20": summarize(p20, phases),
            }
        )
        print(
            f"b={band:g} p0={records[-1]['p0']['harmonic_r2']:.3f} "
            f"p20={records[-1]['p20']['harmonic_r2']:.3f}"
        )

    for index in range(1, len(records)):
        records[index]["p20_plane_angle_prev"] = geometry.plane_angles(
            p20_planes[index - 1], p20_planes[index]
        )[1]
        records[index]["p0_plane_angle_prev"] = geometry.plane_angles(
            p0_planes[index - 1], p0_planes[index]
        )[1]

    p0_r2 = np.array([record["p0"]["harmonic_r2"] for record in records])
    p20_r2 = np.array([record["p20"]["harmonic_r2"] for record in records])
    p20_angle = np.array(
        [record.get("p20_plane_angle_prev", np.nan) for record in records]
    )
    summary = {
        "p0_harmonic_r2_median": float(np.median(p0_r2)),
        "p0_harmonic_r2_min": float(np.min(p0_r2)),
        "p20_harmonic_r2_median": float(np.median(p20_r2)),
        "p20_harmonic_r2_min": float(np.min(p20_r2)),
        "p20_plane_angle_median": float(np.nanmedian(p20_angle)),
        "p20_plane_angle_q10": float(np.nanquantile(p20_angle, 0.1)),
    }
    output = {
        "design": {
            "model": backends.TIMESFM_ID,
            "lo": args.lo,
            "hi": args.hi,
            "step": args.step,
            "n_phase": N_PHASE,
            "context": CONTEXT,
            "probe": "harmonic geometry from three landmarks, held-out phases",
        },
        "summary": summary,
        "bands": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
