"""Harmonic ring geometry and subspace comparisons."""

from __future__ import annotations

import numpy as np

__all__ = ["harmonic_geometry", "pca_plane", "plane_angles", "ring_directions"]


def harmonic_geometry(
    h: np.ndarray,
    phases: np.ndarray,
    landmarks: tuple[int, int, int] | None = None,
) -> dict[str, np.ndarray | float]:
    r"""Fit ``h(phi) = c + a cos(phi) + b sin(phi)`` from three landmarks.

    Parameters
    ----------
    h : numpy.ndarray
        State matrix of shape ``(n_phase, dim)`` in phase order.
    phases : numpy.ndarray
        Phase labels of shape ``(n_phase,)``. They need not start at zero.
    landmarks : tuple of int, optional
        Three indices used to solve ``c, a, b``. Defaults to ``0, n//4, n//2``.

    Returns
    -------
    dict
        ``center``, ``a``, ``b``, ``plane`` ``(2, dim)``, ``coordinates``
        ``(n_phase, 2)``, ``harmonic_r2``, ``condition``, ``radius``.
    """
    h = np.asarray(h, dtype=float)
    phases = np.asarray(phases, dtype=float)
    if h.ndim != 2 or len(h) != len(phases):
        raise ValueError("h must be (n_phase, dim) and match phases")
    n_phase = len(phases)
    if n_phase < 8 or n_phase % 4:
        raise ValueError("n_phase must be divisible by 4 and at least 8")
    if landmarks is None:
        landmarks = (0, n_phase // 4, n_phase // 2)
    landmark = np.asarray(landmarks, dtype=int)
    if landmark.shape != (3,) or np.any(landmark < 0) or np.any(landmark >= n_phase):
        raise ValueError("landmarks must be three valid indices")

    design = np.column_stack(
        [
            np.ones(3),
            np.cos(phases[landmark]),
            np.sin(phases[landmark]),
        ]
    )
    center, a, b = np.linalg.lstsq(design, h[landmark], rcond=None)[0]
    coefficients = np.column_stack([a, b])
    u, singular, _ = np.linalg.svd(coefficients, full_matrices=False)
    plane = u.T

    prediction = center + np.cos(phases)[:, None] * a + np.sin(phases)[:, None] * b
    held_out = np.ones(n_phase, dtype=bool)
    held_out[landmark] = False
    residual = np.sum((h[held_out] - prediction[held_out]) ** 2)
    variation = np.sum((h[held_out] - center) ** 2)
    return {
        "center": center,
        "a": a,
        "b": b,
        "plane": plane,
        "coordinates": (h - center) @ plane.T,
        "harmonic_r2": float(1 - residual / (variation + 1e-30)),
        "condition": float(singular[1] / (singular[0] + 1e-30)),
        "radius": float(np.sqrt((np.linalg.norm(a) ** 2 + np.linalg.norm(b) ** 2) / 2)),
    }


def ring_directions(
    a: np.ndarray, b: np.ndarray, phases: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Local radial and tangential directions of a fitted harmonic ring.

    Parameters
    ----------
    a, b : numpy.ndarray
        Harmonic coefficients from :func:`harmonic_geometry`, shape ``(dim,)``.
    phases : numpy.ndarray
        Phase labels of shape ``(n_phase,)``.

    Returns
    -------
    radial, tangent : tuple of numpy.ndarray
        Unit directions of shape ``(n_phase, dim)``. ``radial`` points away from
        the ring center; ``tangent`` is orthogonalized against ``radial`` and
        follows increasing phase.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    phases = np.asarray(phases, dtype=float)
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
        raise ValueError("a and b must be matching one-dimensional arrays")
    if phases.ndim != 1:
        raise ValueError("phases must be one-dimensional")

    cos = np.cos(phases)[:, None]
    sin = np.sin(phases)[:, None]
    radial = cos * a + sin * b
    tangent = -sin * a + cos * b
    radial_norm = np.linalg.norm(radial, axis=1, keepdims=True)
    if np.any(radial_norm < 1e-12):
        raise ValueError("ring has a zero radial direction")
    radial = radial / radial_norm
    tangent = tangent - np.sum(tangent * radial, axis=1, keepdims=True) * radial
    tangent_norm = np.linalg.norm(tangent, axis=1, keepdims=True)
    if np.any(tangent_norm < 1e-12):
        raise ValueError("ring has a zero tangential direction")
    return radial, tangent / tangent_norm


def pca_plane(h: np.ndarray, k: int = 2) -> np.ndarray:
    """Top-``k`` PCA plane of a state matrix, shape ``(k, dim)``."""
    h = np.asarray(h, dtype=float)
    if h.ndim != 2:
        raise ValueError("h must be a 2-D array")
    _, _, vt = np.linalg.svd(h - h.mean(axis=0), full_matrices=False)
    return vt[:k]


def plane_angles(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Mean and maximum principal angle between two subspaces."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape[1] != b.shape[1]:
        raise ValueError("subspaces must have the same ambient dimension")
    singular = np.linalg.svd(a @ b.T, compute_uv=False)
    angles = np.arccos(np.clip(singular, -1.0, 1.0))
    return float(np.mean(angles)), float(np.max(angles))
