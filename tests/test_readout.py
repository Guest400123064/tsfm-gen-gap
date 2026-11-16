import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).parents[1] / "experiments/2_representation/scripts/readout.py"


def module():
    spec = importlib.util.spec_from_file_location("readout", SCRIPT)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def test_waveform_and_nmse_are_consistent():
    readout = module()
    target = np.sqrt(2) * np.cos(2 * np.pi * 5.3 * np.arange(32) / 32)
    prediction = readout.waveform(np.asarray([readout.probe.project(target, 5.3)]), 5.3)
    assert prediction[0] == pytest.approx(target, abs=1e-12)
    assert readout.nmse(prediction[0], target) == pytest.approx(0.0, abs=1e-12)
