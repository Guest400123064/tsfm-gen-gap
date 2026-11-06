"""Exact full-waveform residual decomposition at one target band."""

from __future__ import annotations

import numpy as np

from .data import DEFAULT_PERIOD
from .probe import band_basis, project

__all__ = ["decompose"]


def decompose(
    y_hat: np.ndarray, y: np.ndarray, b: float, k: int = DEFAULT_PERIOD
) -> dict[str, float | complex]:
    r"""Decompose one forecast residual into target-band and orthogonal parts.

    Energies are normalized by ``||y||^2``. Gain and phase describe the complex
    ratio ``z(y_hat) / z(y)``; anisotropy is the remaining in-band energy after
    those polar terms. All arrays use the least-squares band convention from
    :mod:`gap.probe`.
    """
    y_hat = np.asarray(y_hat, dtype=float)
    y = np.asarray(y, dtype=float)
    if y_hat.ndim != 1 or y.ndim != 1:
        raise ValueError("y_hat and y must be one-dimensional")
    if y_hat.shape != y.shape:
        raise ValueError("y_hat and y must have the same shape")
    if y_hat.size == 0:
        raise ValueError("y_hat and y must be non-empty")
    target_energy = float(y @ y)
    if target_energy <= 0:
        raise ValueError("target energy must be positive")

    basis = band_basis(y.size, b, k)
    error = y_hat - y
    in_band = basis @ np.linalg.lstsq(basis, error, rcond=None)[0]
    z_y = project(y, b, k)
    if abs(z_y) < 1e-15:
        raise ValueError("zero target coefficient; residual ratio is undefined")
    ratio = project(y_hat, b, k) / z_y
    gain = abs(ratio)
    phase = float(np.angle(ratio))
    e_total = float(error @ error / target_energy)
    e_in = float(in_band @ in_band / target_energy)
    e_gain = float((gain - 1) ** 2)
    e_phase = float(2 * gain * (1 - np.cos(phase)))
    return {
        "khat": ratio,
        "r": gain**2,
        "dk": abs(ratio - 1),
        "g": gain,
        "psi": phase,
        "E_total": e_total,
        "E_in": e_in,
        "E_out": float((error - in_band) @ (error - in_band) / target_energy),
        "E_gain": e_gain,
        "E_phase": e_phase,
        "E_aniso": e_in - e_gain - e_phase,
    }
