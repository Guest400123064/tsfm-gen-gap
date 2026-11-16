import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).parents[1] / "experiments/1_residual/scripts/run.py"


def module():
    spec = importlib.util.spec_from_file_location("residual_decomposition", SCRIPT)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def test_decomposition_identity():
    residual = module()
    target = np.sqrt(2) * np.cos(2 * np.pi * 5.3 * np.arange(32) / 32 + 0.4)
    prediction = target + 0.1 * np.sin(np.arange(32))
    result = residual.decompose(prediction, target, 5.3)
    assert result["e_total"] == pytest.approx(
        result["e_out"] + result["e_gain"] + result["e_phase"] + result["e_aniso"]
    )


def test_perfect_forecast_has_zero_error():
    residual = module()
    target = np.sqrt(2) * np.cos(2 * np.pi * 5.3 * np.arange(32) / 32 + 0.4)
    result = residual.decompose(target, target, 5.3)
    assert result["e_total"] == pytest.approx(0, abs=1e-12)
    assert result["e_aniso"] == pytest.approx(0, abs=1e-12)
