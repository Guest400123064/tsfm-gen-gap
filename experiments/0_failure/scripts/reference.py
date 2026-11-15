"""Task-aware analytical reference for the pure-tone sweep."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from sweep import BANDS, CONTEXT, DELTAS, HORIZON, PHASES  # noqa: E402

from gap import data  # noqa: E402


def fit_band(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    patches = x.reshape(len(x), CONTEXT // HORIZON, HORIZON)
    t = np.arange(HORIZON)
    best = np.full(len(x), np.inf)
    band = np.full(len(x), np.nan)
    for value in BANDS:
        basis = np.column_stack(
            [
                np.cos(2 * np.pi * value * t / HORIZON),
                np.sin(2 * np.pi * value * t / HORIZON),
            ]
        )
        gram = np.linalg.inv(basis.T @ basis)
        projected = patches @ basis
        coef = projected @ gram
        residual = np.sum(patches**2, axis=(1, 2)) - np.sum(
            coef * projected, axis=(1, 2)
        )
        select = residual < best
        best[select] = residual[select]
        band[select] = value
    return band, patches


def forecast(x: np.ndarray) -> np.ndarray:
    band, patches = fit_band(x)
    t = np.arange(HORIZON)
    basis = np.stack(
        [
            np.cos(2 * np.pi * band[:, None] * t[None, :] / HORIZON),
            np.sin(2 * np.pi * band[:, None] * t[None, :] / HORIZON),
        ],
        axis=-1,
    )
    gram = np.linalg.inv(np.einsum("ntk,ntl->nkl", basis, basis))
    projected = np.einsum("npt,ntk->npk", patches, basis)
    coef = np.einsum("npk,nkl->npl", projected, gram)
    z = coef[..., 0] - 1j * coef[..., 1]
    ratio = z[:, 1:] / z[:, :-1]
    advance = np.angle(np.exp(1j * np.angle(ratio)).mean(axis=1))
    z_next = z[:, -1] * np.exp(1j * advance)
    return np.real(
        z_next[:, None] * np.exp(1j * 2 * np.pi * band[:, None] * t / HORIZON)
    )


def main() -> int:
    x, y, _, _ = data.phase_advance_contexts(
        BANDS, DELTAS, PHASES, context=CONTEXT, horizon=HORIZON
    )
    prediction = forecast(x)
    mse = (np.mean((prediction - y) ** 2, axis=1) / np.mean(y**2, axis=1)).reshape(
        len(BANDS), len(DELTAS), len(PHASES)
    )
    cells = []
    for i, band in enumerate(BANDS):
        for j, delta in enumerate(DELTAS):
            cells.append(
                {
                    "b": float(band),
                    "delta": float(delta),
                    "mse_mean": float(mse[i, j].mean()),
                    "mse_sd": float(mse[i, j].std()),
                    "natural": bool(np.isclose(delta, data.natural_delta(band))),
                    "copy": bool(float(band).is_integer() and delta == 0),
                }
            )
    output = {
        "design": {
            "method": "task-aware analytical reference",
            "bands": BANDS.tolist(),
            "deltas": DELTAS.tolist(),
            "n_phase": len(PHASES),
            "context": CONTEXT,
            "horizon": HORIZON,
            "band_convention": "b cycles per 32 samples",
        },
        "cells": cells,
    }
    path = HERE.parent / "outputs/reference.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(f"mean NMSE {np.mean([cell['mse_mean'] for cell in cells]):.6f}")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
