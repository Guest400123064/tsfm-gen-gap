"""Band projection and retention metrics for pure-tone probes.

Conventions
-----------
- A band ``b`` means ``b`` cycles per ``k`` samples (``k = 32`` by default).
- A tone reads ``x(t) = a*cos(2*pi*b*t/k + phi)``; unit power means
  ``a = sqrt(2)``.
- ``project`` returns the complex coefficient ``z`` such that the band-``b``
  projection of ``x`` is ``Re[z * exp(i*2*pi*b*t/k)]``; a tone at band ``b``
  with phase ``phi`` reads ``z = a * exp(i*phi)``.
- ``retention`` is phase-blind: 1 for a perfect continuation, 0 for a blank.
- ``khat`` is the complex amplitude ratio; ``delta_k = |khat - 1|`` includes
  the phase error (0 = perfect, 1 = zero output, 2 = sign flip).
- For fractional bands the projection is a least-squares fit, not an
  orthogonal DFT bin; it is exact for a tone at ``b`` but neighboring
  frequencies can leak.
"""

from __future__ import annotations

import numpy as np

from .data import DEFAULT_PERIOD, tone

__all__ = [
    "DEFAULT_PERIOD",
    "delta_k",
    "khat",
    "project",
    "retention",
    "spectrum",
    "tone",
]


def _as_1d(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 1:
        raise ValueError("x must be one-dimensional")
    if arr.size == 0:
        raise ValueError("x must be non-empty")
    return arr


def project(x: np.ndarray, b: float, k: int = DEFAULT_PERIOD) -> complex:
    r"""Least-squares complex coefficient of ``x`` at band ``b``.

    Projects onto the exact ``cos/sin`` basis. The fit is exact for a tone at
    ``b`` and is the correct least-squares projection for fractional bands.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if not np.isfinite(b):
        raise ValueError("b must be finite")
    x = _as_1d(x)
    t = np.arange(x.size)
    basis = np.column_stack(
        [np.cos(2 * np.pi * b * t / k), np.sin(2 * np.pi * b * t / k)]
    )
    coef = np.linalg.lstsq(basis, x, rcond=None)[0]
    return complex(coef[0], -coef[1])


def _check_pair(y_hat: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_hat = _as_1d(y_hat)
    y = _as_1d(y)
    if y_hat.shape != y.shape:
        raise ValueError("y_hat and y must have the same shape")
    return y_hat, y


def retention(
    y_hat: np.ndarray, y: np.ndarray, b: float, k: int = DEFAULT_PERIOD
) -> float:
    r"""``r = |z(y_hat)|^2 / |z(y)|^2`` at band ``b`` (phase-blind)."""
    y_hat, y = _check_pair(y_hat, y)
    zy = project(y, b, k)
    if abs(zy) < 1e-15:
        raise ValueError("zero target coefficient; retention is undefined")
    return abs(project(y_hat, b, k)) ** 2 / abs(zy) ** 2


def khat(
    y_hat: np.ndarray, y: np.ndarray, b: float, k: int = DEFAULT_PERIOD
) -> complex:
    r"""``khat = z(y_hat) / z(y)`` -- phase-aligned complex amplitude ratio."""
    y_hat, y = _check_pair(y_hat, y)
    zy = project(y, b, k)
    if abs(zy) < 1e-15:
        raise ValueError("zero target coefficient; khat is undefined")
    return project(y_hat, b, k) / zy


def delta_k(
    y_hat: np.ndarray, y: np.ndarray, b: float, k: int = DEFAULT_PERIOD
) -> float:
    r"""``|khat - 1|`` -- relative error carrying the phase error (0 = perfect)."""
    return abs(khat(y_hat, y, b, k) - 1.0)


def spectrum(x: np.ndarray, b_grid: np.ndarray, k: int = DEFAULT_PERIOD) -> np.ndarray:
    r"""Power per frequency over a grid: ``S(b) = |z_b|^2 / 2``.

    A unit-power tone (amplitude ``sqrt(2)``) reads 1.0 at its own band.
    """
    grid = np.asarray(b_grid, dtype=float).reshape(-1)
    if grid.size == 0:
        raise ValueError("b_grid must be non-empty")
    return np.array([abs(project(x, b, k)) ** 2 / 2.0 for b in grid])
