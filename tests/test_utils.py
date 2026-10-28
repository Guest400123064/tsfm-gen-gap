import numpy as np
import pytest

from gap import utils


def test_carrier_is_signed_toward_mean():
    rng = np.random.default_rng(0)
    mean = np.ones(8)
    states = mean + 0.01 * rng.normal(size=(16, 8))
    direction = utils.carrier(states)
    assert direction @ states.mean(axis=0) > 0
    assert np.linalg.norm(direction) == pytest.approx(1.0, abs=1e-12)


def test_carrier_rejects_bad_shape():
    with pytest.raises(ValueError):
        utils.carrier(np.zeros(8))
    with pytest.raises(ValueError):
        utils.carrier(np.zeros((0, 8)))


def test_cos_identical_and_orthogonal():
    a = np.array([1.0, 0.0])
    assert utils.cos(a, a) == pytest.approx(1.0)
    assert utils.cos(a, np.array([0.0, 1.0])) == pytest.approx(0.0)


def test_cos_rejects_zero_or_mismatch():
    with pytest.raises(ValueError):
        utils.cos(np.zeros(2), np.ones(2))
    with pytest.raises(ValueError):
        utils.cos(np.ones(2), np.ones(3))
