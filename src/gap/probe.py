"""Band projection and retention metrics for pure-tone probes.

Conventions (shared across the project):

- A band ``b`` means ``b`` cycles per ``k`` samples (``k = 32`` by default).
- A tone reads ``x(t) = a·cos(2π·b·t/k + φ)``; unit power means ``a = √2``.
- ``project`` returns the complex coefficient ``z`` such that the band-``b``
  projection of ``x`` is ``Re[z·e^{i·2π·b·t/k}]``; a tone at band ``b`` with
  phase ``φ`` reads ``z = a·e^{iφ}``.
- ``r`` (energy retention) is phase-blind: ``r = 1`` for a perfect continuation,
  ``0`` for a blank. ``k̂`` (complex amplitude ratio) is phase-aligned;
  ``Δk = |k̂ − 1|`` carries the phase error too (``Δk = 1`` for a zero output,
  ``Δk = 2`` for an exact sign flip).
"""

from __future__ import annotations

import numpy as np

K = 32


def tone(n: int, b: float, a: float = 1.0, phi: float = 0.0, k: int = K) -> np.ndarray:
    """A pure tone ``x(t) = a·cos(2π·b·t/k + φ)`` over ``t = 0 … n−1``."""
    t = np.arange(n)
    return a * np.cos(2 * np.pi * b * t / k + phi)


def project(x: np.ndarray, b: float, k: int = K) -> complex:
    """Least-squares complex coefficient of ``x`` at band ``b``.

    Solves the 2×2 normal equations over the exact ``cos/sin`` basis, so it is
    exact for integer bands and the correct projection for fractional bands.
    """
    x = np.asarray(x, dtype=float)
    t = np.arange(len(x))
    c = np.cos(2 * np.pi * b * t / k)
    s = np.sin(2 * np.pi * b * t / k)
    gram = np.array([[c @ c, c @ s], [s @ c, s @ s]])
    rhs = np.array([x @ c, x @ s])
    coef = np.linalg.solve(gram, rhs)
    return complex(coef[0], -coef[1])


def retention(y_hat: np.ndarray, y: np.ndarray, b: float, k: int = K) -> float:
    """``r = |z(ŷ)|² / |z(y)|²`` — energy retention at band ``b`` (phase-blind)."""
    zy = project(y, b, k)
    if abs(zy) == 0:
        raise ValueError("zero target coefficient; retention is undefined")
    return abs(project(y_hat, b, k)) ** 2 / abs(zy) ** 2


def khat(y_hat: np.ndarray, y: np.ndarray, b: float, k: int = K) -> complex:
    """``k̂ = z(ŷ) / z(y)`` — phase-aligned complex amplitude ratio."""
    zy = project(y, b, k)
    if abs(zy) == 0:
        raise ValueError("zero target coefficient; k̂ is undefined")
    return project(y_hat, b, k) / zy


def delta_k(y_hat: np.ndarray, y: np.ndarray, b: float, k: int = K) -> float:
    """``Δk = |k̂ − 1|`` — relative error carrying the phase error (0 = perfect)."""
    return abs(khat(y_hat, y, b, k) - 1.0)


def spectrum(x: np.ndarray, b_grid: np.ndarray, k: int = K) -> np.ndarray:
    """Power per frequency over a grid: ``S(b) = |z_b|² / 2``.

    Normalization: a unit-power tone (amplitude √2) reads 1.0 at its own band.
    """
    return np.array([abs(project(x, b, k)) ** 2 / 2.0 for b in b_grid])
