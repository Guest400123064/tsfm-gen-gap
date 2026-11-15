import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = (
    Path(__file__).parents[1]
    / "experiments/2_representation/scripts/phase_advance_geometry.py"
)


def module():
    spec = importlib.util.spec_from_file_location("phase_advance_geometry", SCRIPT)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def test_metrics_recover_synthetic_rings():
    phase_geometry = module()
    angles = np.tile(phase_geometry.PHASES, len(phase_geometry.DELTAS))
    states = np.column_stack(
        [np.cos(angles), np.sin(angles), np.zeros_like(angles), np.zeros_like(angles)]
    )
    records = phase_geometry.metrics(states, angles, "target", 0)
    assert len(records) == len(phase_geometry.DELTAS)
    assert all(record["harmonic_r2"] == pytest.approx(1.0) for record in records)
    assert all(
        record["plane_angle_max"] == pytest.approx(0.0, abs=1e-12) for record in records
    )
