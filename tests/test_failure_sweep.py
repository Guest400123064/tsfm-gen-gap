import importlib.util
from pathlib import Path

import numpy as np
import pytest

from gap import data

SCRIPT = Path(__file__).parents[1] / "experiments/0_failure/scripts/sweep.py"


def sweep_module():
    spec = importlib.util.spec_from_file_location("failure_sweep", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_grid_and_perfect_score():
    sweep = sweep_module()
    assert len(sweep.BANDS) == 60
    assert sweep.BANDS[0] == 0.25 and sweep.BANDS[-1] == 15.0
    x, y, _, _ = data.phase_advance_contexts(
        sweep.BANDS, sweep.DELTAS, sweep.PHASES, context=512, horizon=32
    )
    cells = sweep.score(y, y, x)
    assert len(cells) == 60 * 20
    assert np.mean([cell["mse_mean"] for cell in cells]) == pytest.approx(0)
    assert sum(cell["natural"] for cell in cells) == 60
    assert sum(cell["copy"] for cell in cells) == 15
    prediction = y + 0.1 * np.sin(np.arange(32))
    cells = sweep.score(prediction, y, x)
    assert all(
        cell["mse_mean"]
        == pytest.approx(
            cell["e_out_mean"]
            + cell["e_gain_mean"]
            + cell["e_phase_mean"]
            + cell["e_aniso_mean"]
        )
        for cell in cells
    )


def test_reference_recovers_a_tone():
    import sys

    scripts = str(SCRIPT.parent)
    sys.path.insert(0, scripts)
    spec = importlib.util.spec_from_file_location(
        "failure_reference", SCRIPT.with_name("reference.py")
    )
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    x, y, _, _ = data.phase_advance_contexts(
        [5.0], [data.natural_delta(5.0)], data.phase_grid(1), context=512, horizon=32
    )
    prediction = reference.forecast(x)
    assert np.mean((prediction - y) ** 2) < 1e-10
