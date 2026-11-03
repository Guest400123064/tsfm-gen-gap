"""Head readout subspace and its alignment with the last-layer ring."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gap import backends, data, geometry  # noqa: E402

BANDS = [4, 5, 6, 7, 8, 15]
CONTEXT = 512
HORIZON = 32
N_PHASE = 16
PHASES = data.phase_grid(N_PHASE)


def band_basis(band: float, length: int) -> tuple[np.ndarray, np.ndarray]:
    """Cos/sin design and its pseudo-inverse for one band."""
    tau = np.arange(length)
    basis = np.stack(
        [np.cos(2 * np.pi * band * tau / 32), np.sin(2 * np.pi * band * tau / 32)],
        axis=1,
    )
    return basis, np.linalg.pinv(basis)


def median_select(model) -> np.ndarray:
    """Matrix selecting the median quantile from the head output."""
    rows = np.arange(model.o)
    cols = rows * model.q + int(model.aridx)
    matrix = np.zeros((model.o, model.o * model.q), dtype=np.float64)
    matrix[rows, cols] = 1.0
    return matrix


def readout_basis(model, band: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the coefficient map and the head readout plane ``R_b``."""
    _, coefficients = band_basis(band, int(model.o))
    weight = (
        model.output_projection_point.residual_layer.weight.detach()
        .float()
        .cpu()
        .numpy()
        .astype(np.float64)
    )
    matrix = coefficients @ median_select(model) @ weight
    return coefficients, np.linalg.svd(matrix, full_matrices=False)[2][:2]


def jacobian(model, hidden: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """Jacobian of the two band coefficients with respect to the state."""
    tensor = torch.from_numpy(hidden).float().to(next(model.parameters()).device)
    tensor.requires_grad_(True)
    output = model.output_projection_point(tensor).reshape(model.o, model.q)[
        :, model.aridx
    ]
    coefficient = torch.from_numpy(coefficients).float().to(tensor.device) @ output
    rows = []
    for index in range(2):
        (gradient,) = torch.autograd.grad(coefficient[index], tensor, retain_graph=True)
        rows.append(gradient.detach().cpu().numpy())
    return np.stack(rows)


def energy_fraction(states: np.ndarray, basis: np.ndarray) -> float:
    """Fraction of centered state energy inside ``basis``."""
    centered = states - states.mean(axis=0)
    projected = centered @ basis.T
    return float(np.sum(projected**2) / (np.sum(centered**2) + 1e-30))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "outputs/readout.json"
    )
    args = parser.parse_args(argv)

    model = backends.load_model("timesfm", CONTEXT, args.batch)
    mm = model.model
    records = {}
    for band in BANDS:
        x, _y, _keys, _phases = data.pure_tone_contexts(
            [band], PHASES, context=CONTEXT, horizon=HORIZON
        )
        _p0, p20 = backends.capture_timesfm(
            model, x, horizon=HORIZON, batch=args.batch, revin=True
        )
        coefficients, readout = readout_basis(mm, band)
        p20_plane = geometry.pca_plane(p20)
        cosine = np.linalg.svd(p20_plane @ readout.T, compute_uv=False)
        ring_energy = energy_fraction(p20, readout)
        pca4 = np.linalg.svd(p20 - p20.mean(axis=0), full_matrices=False)[2][:4]
        pca4_energy = float(
            np.sum(np.linalg.svd(pca4 @ readout.T, compute_uv=False) ** 2) / 4
        )

        local_cos = []
        for hidden in p20:
            row = np.linalg.svd(
                jacobian(mm, hidden, coefficients), full_matrices=False
            )[2][:2]
            local_cos.append(
                float(np.mean(np.linalg.svd(row @ p20_plane.T, compute_uv=False)))
            )
        records[f"{band:g}"] = {
            "b": band,
            "principal_cos": cosine.tolist(),
            "ring_energy_in_Rb": ring_energy,
            "pca4_energy_in_Rb": pca4_energy,
            "local_row_cos_median": float(np.median(local_cos)),
            "local_row_cos_iqr": float(
                np.quantile(local_cos, 0.75) - np.quantile(local_cos, 0.25)
            ),
        }
        local = records[f"{band:g}"]["local_row_cos_median"]
        print(
            f"b={band:g} cos={cosine[0]:.3f}/{cosine[1]:.3f} "
            f"energy={ring_energy:.3f} local={local:.3f}"
        )

    output = {
        "design": {
            "model": backends.TIMESFM_ID,
            "bands": BANDS,
            "n_phase": N_PHASE,
            "context": CONTEXT,
            "readout": "C_b * median_select * head residual weight",
        },
        "bands": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
