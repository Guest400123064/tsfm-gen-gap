import runpy
from pathlib import Path

import numpy as np


def test_harmonic_geometry_exact_recovery():
    script = (
        Path(__file__).parents[1]
        / "experiments/1_patch_embedding_geometry/scripts/run.py"
    )
    geometry = runpy.run_path(str(script))["geometry"]
    phases = 2 * np.pi * np.arange(32) / 32
    center = np.array([1.0, -2.0, 0.5])
    a = np.array([3.0, 0.0, 1.0])
    b = np.array([0.0, 2.0, -1.0])
    h = center + np.cos(phases)[:, None] * a + np.sin(phases)[:, None] * b

    result = geometry(h, phases)

    np.testing.assert_allclose(result["centers"], center)
    np.testing.assert_allclose(result["harmonic_r2"], 1.0)
    expected = (result["ellipse"] @ np.vstack([np.cos(phases), np.sin(phases)])).T
    np.testing.assert_allclose(result["coordinates"], expected, atol=1e-10)
