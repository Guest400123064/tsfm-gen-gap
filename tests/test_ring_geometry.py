import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = (
    Path(__file__).parents[1] / "experiments/2_representation/scripts/ring_geometry.py"
)


def module():
    spec = importlib.util.spec_from_file_location("ring_geometry", SCRIPT)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def test_even_phases_recover_a_ring():
    geometry = module()
    phases = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    states = np.column_stack([np.cos(phases), np.sin(phases)]).astype(float)
    result = geometry.fit_even(states, phases)
    assert result["harmonic_r2"] == pytest.approx(1.0)
    assert result["landmark_r2"] == pytest.approx(1.0)
    assert result["radius"] == pytest.approx(1.0)
