"""Pure-tone generators and the phase-advance corpus."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

DEFAULT_PERIOD = 32


def tone(
    n: int,
    b: float,
    a: float = 1.0,
    phi: float = 0.0,
    k: int = DEFAULT_PERIOD,
) -> np.ndarray:
    r"""A pure tone :math:`x(t) = a\cos(2\pi b t/k + \phi)`.

    Parameters
    ----------
    n : int
        Number of samples.
    b : float
        Band in cycles per ``k`` samples.
    a : float, optional
        Amplitude. Unit power means ``a = sqrt(2)``.
    phi : float, optional
        Phase in radians.
    k : int, optional
        Samples per band period.

    Returns
    -------
    numpy.ndarray
        Samples of shape ``(n,)``.
    """
    if n < 0:
        raise ValueError("n must be non-negative")
    if k <= 0:
        raise ValueError("k must be positive")
    t = np.arange(n)
    return a * np.cos(2 * np.pi * b * t / k + phi)


def circle_rule(omega: float, gamma: float) -> Callable[[np.ndarray], np.ndarray]:
    r"""The circle map on complex coefficients.

    The map is :math:`z \mapsto z e^{i(\Omega + \gamma \sin \arg z)}`.
    ``gamma = 0`` is a pure rotation; ``omega = gamma = 0`` is the copy task.
    The modulus is preserved, so the per-band power is fixed by construction.
    """

    def rule(z: np.ndarray) -> np.ndarray:
        return z * np.exp(1j * (omega + gamma * np.sin(np.angle(z))))

    return rule


def make_coeff_recurrence(
    bands: Sequence[float],
    rule: Callable[[np.ndarray], np.ndarray],
    powers: Sequence[float],
    n_per: int,
    ctx: int,
    k: int = DEFAULT_PERIOD,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Build a graft corpus from per-patch complex coefficients.

    Each patch is a sum of pure tones,
    :math:`x(j, u) = \sum_i \Re[z_j(i) e^{i 2\pi b_i u/k}]`. The initial
    coefficients ``z[:, 0, :]`` have random phases and amplitudes
    ``sqrt(2 * powers_i)``; subsequent patches follow ``rule``.

    Parameters
    ----------
    bands : sequence of float
        Bands in cycles per ``k`` samples. Each must lie in ``(0, k/2)``.
    rule : callable
        Map from the current complex coefficients to the next ones.
    powers : sequence of float
        Per-band power. Must have the same length as ``bands``.
    n_per : int
        Number of independent sequences.
    ctx : int
        Context length in samples; must be a multiple of ``k``.
    k : int, optional
        Samples per band period.
    seed : int, optional
        Random seed for the initial phases.

    Returns
    -------
    x : numpy.ndarray
        Signal of shape ``(n_per, ctx + k)``.
    z : numpy.ndarray
        Complex coefficients of shape ``(n_per, ctx // k + 1, len(bands))``.

    Notes
    -----
    For distinct integer bands the per-patch ``cos/sin`` bases are orthogonal,
    so the requested powers add exactly. Fractional bands can leak into each
    other, so the total patch power is not the sum of ``powers`` in general.
    """
    bands = list(bands)
    powers = list(powers)
    if k <= 0:
        raise ValueError("k must be positive")
    if not bands:
        raise ValueError("at least one band is required")
    if len(bands) != len(powers):
        raise ValueError("bands and powers must have the same length")
    if len(set(bands)) != len(bands):
        raise ValueError("bands must be unique")
    if any(not (0 < b < k / 2) for b in bands):
        raise ValueError("bands must lie strictly inside (0, k/2)")
    if any(not np.isfinite(p) or p < 0 for p in powers):
        raise ValueError("powers must be finite and non-negative")
    if n_per <= 0:
        raise ValueError("n_per must be positive")
    if ctx <= 0 or ctx % k:
        raise ValueError("ctx must be a positive multiple of k")

    rng = np.random.default_rng(seed)
    n_patch = ctx // k + 1
    n_band = len(bands)
    z = np.zeros((n_per, n_patch, n_band), dtype=complex)
    amp = np.sqrt(2 * np.asarray(powers, dtype=float))
    z[:, 0, :] = amp * np.exp(1j * rng.uniform(0, 2 * np.pi, (n_per, n_band)))
    for j in range(n_patch - 1):
        z[:, j + 1, :] = rule(z[:, j, :])

    u = np.arange(k)
    x = np.zeros((n_per, n_patch, k))
    for i, b in enumerate(bands):
        x += np.real(z[:, :, i, None] * np.exp(2j * np.pi * b * u[None, None, :] / k))
    return x.reshape(n_per, -1), z
