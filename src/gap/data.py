"""Deterministic probe generators.

- ``tone`` — a pure tone at band ``b`` with phase ``φ``.
- ``make_coeff_recurrence`` + ``circle_rule`` — the PM-graft corpus: each patch
  is a pure tone at a carrier band whose per-patch phase follows the circle map
  ``m_{j+1} = m_j + Ω + γ·sin(m_j)``. The envelope ``|z_j|`` is constant, so the
  per-band power is fixed by construction: ``(Ω, γ)`` move only the target map,
  never the signal power.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

K = 32


def tone(n: int, b: float, a: float = 1.0, phi: float = 0.0, k: int = K) -> np.ndarray:
    """A pure tone ``x(t) = a·cos(2π·b·t/k + φ)`` over ``t = 0 … n−1``."""
    t = np.arange(n)
    return a * np.cos(2 * np.pi * b * t / k + phi)


def circle_rule(omega: float, gamma: float) -> Callable[[np.ndarray], np.ndarray]:
    """The circle map on complex coefficients: ``z → z·e^{i(Ω + γ·sin arg z)}``.

    ``γ = 0`` is a pure rotation (the Δφ instrument); ``Ω = γ = 0`` is the copy
    task; ``γ → 1`` approaches the chaos edge while keeping the 1-step map
    deterministic.
    """

    def rule(z: np.ndarray) -> np.ndarray:
        return z * np.exp(1j * (omega + gamma * np.sin(np.angle(z))))

    return rule


def make_coeff_recurrence(
    bands: list[int],
    rule: Callable[[np.ndarray], np.ndarray],
    powers: list[float],
    n_per: int,
    ctx: int,
    k: int = K,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """A graft corpus: ``x(j, u) = Σ_i Re[z_j(i)·e^{i·2π·b_i·u/k}]``.

    ``z[:, 0, :]`` are random phases with per-band amplitude ``√(2·powers_i)``;
    ``z[:, j+1, :] = rule(z[:, j, :])``. Returns ``(x, z)`` with ``x`` of shape
    ``(n_per, ctx + k)`` and ``z`` of shape ``(n_per, ctx//k + 1, len(bands))``.
    Bands must satisfy ``0 < b < k/2`` (Nyquist excluded).
    """
    if any(not (0 < b < k / 2) for b in bands):
        raise ValueError("bands must lie strictly inside (0, k/2); Nyquist is excluded")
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
        x += np.real(
            z[:, :, i, None] * np.exp(2j * np.pi * b * u[None, None, :] / k)
        )
    return x.reshape(n_per, -1), z
