"""Small numerical helpers."""

from __future__ import annotations

import numpy as np


def carrier(states: np.ndarray) -> np.ndarray:
    r"""The shared carrier direction of a stack of states.

    The uncentred first principal component is the dominant common component.
    Its sign is fixed so that it has a positive projection onto the states'
    mean.
    """
    states = np.asarray(states, dtype=float)
    if states.ndim != 2 or states.shape[0] == 0:
        raise ValueError("states must be a non-empty 2-D array")
    _, _, vt = np.linalg.svd(states, full_matrices=False)
    direction = vt[0].copy()
    if direction @ states.mean(axis=0) < 0:
        direction = -direction
    return direction


def cos(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two vectors."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("a and b must have the same shape")
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        raise ValueError("cosine is undefined for a zero vector")
    return float(a @ b / (na * nb))
