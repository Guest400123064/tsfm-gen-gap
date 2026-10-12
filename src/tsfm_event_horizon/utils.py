"""Small numerical helpers."""

from __future__ import annotations

import numpy as np


def carrier(states: np.ndarray) -> np.ndarray:
    """The shared "carrier" direction of a stack of states.

    Uncentered PC1 (the dominant common component); the sign is fixed so that
    the direction has a positive projection onto the states' mean.
    """
    states = np.asarray(states, dtype=float)
    _, _, vt = np.linalg.svd(states, full_matrices=False)
    n = vt[0].copy()
    if n @ states.mean(axis=0) < 0:
        n = -n
    return n


def cos(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two vectors."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
