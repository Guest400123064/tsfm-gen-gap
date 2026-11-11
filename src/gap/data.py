"""Pure-tone generators and the phase-advance corpus."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

DEFAULT_PERIOD = 32
BANDS = [1, 2, 3, 4, 4.5, 5, 5.3, 6, 6.5, 7, 8, 9, 10, 10.3, 11, 12, 13, 14, 15]
DISPLAY_BANDS = [4, 5, 5.3, 7, 8, 10.3]
N_PHASE = 16
DELTAS = np.arange(20) * np.pi / 10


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


def phase_grid(n_phase: int) -> np.ndarray:
    """Uniform phases on ``[0, 2*pi)``."""
    if n_phase <= 0:
        raise ValueError("n_phase must be positive")
    return 2 * np.pi * np.arange(n_phase) / n_phase


def natural_delta(b: float, k: int = DEFAULT_PERIOD) -> float:
    """Total per-patch phase advance of a continuous tone, modulo ``2*pi``."""
    if not np.isfinite(b):
        raise ValueError("b must be finite")
    if k <= 0:
        raise ValueError("k must be positive")
    delta = float(np.mod(2 * np.pi * b, 2 * np.pi))
    return 0.0 if min(delta, 2 * np.pi - delta) < 1e-12 else delta


def pure_tone_contexts(
    bands: Sequence[float],
    phases: np.ndarray,
    context: int = 512,
    horizon: int = 32,
    k: int = DEFAULT_PERIOD,
    amplitude: float = np.sqrt(2.0),
) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float]], np.ndarray]:
    """Build pure-tone contexts and the next ``horizon`` samples.

    The last input-patch phase is returned for landmark geometry. For an
    integer ``b`` it equals ``phi``; for a fractional band it is shifted by
    ``2*pi*b*(context-k)/k``.
    """
    if context <= 0 or context % k:
        raise ValueError("context must be a positive multiple of k")
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    phases = np.asarray(phases, dtype=float)
    u = np.arange(context + horizon)
    x, y, keys, last_phases = [], [], [], []
    for b in bands:
        full = amplitude * np.cos(2 * np.pi * b * u[None, :] / k + phases[:, None])
        x.append(full[:, :context])
        y.append(full[:, context:])
        keys.extend((float(b), float(phi)) for phi in phases)
        last_phases.append(phases + 2 * np.pi * b * (context - k) / k)
    return (
        np.concatenate(x).astype(np.float32),
        np.concatenate(y).astype(np.float32),
        keys,
        np.concatenate(last_phases),
    )


def phase_advance_contexts(
    bands: Sequence[float],
    deltas: Sequence[float],
    phases: np.ndarray,
    context: int = 512,
    horizon: int = 32,
    k: int = DEFAULT_PERIOD,
    amplitude: float = np.sqrt(2.0),
) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float, float]], np.ndarray]:
    """Build contexts with total per-patch advance ``delta`` and their targets.

    The input is ``cos(2*pi*b*tau/k + phi + j*delta)`` in patch ``j``. Target
    sample ``tau`` belongs to target patch ``tau//k`` and has phase
    ``phi + (context//k + tau//k)*delta``. Natural continuation uses
    ``delta = natural_delta(b)``; ``delta = 0`` repeats the last patch.
    """
    if context <= 0 or context % k:
        raise ValueError("context must be a positive multiple of k")
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    phases = np.asarray(phases, dtype=float)
    n_patch = context // k
    tau = np.arange(horizon)
    x, y, keys, last_phases = [], [], [], []
    for b in bands:
        for delta in deltas:
            patch_index = np.arange(n_patch)[:, None]
            signal = amplitude * np.cos(
                2 * np.pi * b * np.arange(k)[None, :] / k
                + phases[:, None, None]
                + patch_index[None, :, :] * delta
            )
            x.append(signal.reshape(len(phases), -1))
            target = amplitude * np.cos(
                2 * np.pi * b * (tau % k)[None, :] / k
                + phases[:, None]
                + (n_patch + tau // k)[None, :] * delta
            )
            y.append(target)
            keys.extend((float(b), float(delta), float(phi)) for phi in phases)
            last_phases.append(phases + (n_patch - 1) * delta)
    return (
        np.concatenate(x).astype(np.float32),
        np.concatenate(y).astype(np.float32),
        keys,
        np.concatenate(last_phases),
    )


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
