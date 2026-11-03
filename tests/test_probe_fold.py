import numpy as np

from gap import probe


def _linear_data(n=32, dim=6, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, dim))
    y = x[:, :2] @ np.array([[1.0, 0.2], [-0.3, 0.7]])
    return x, y


def test_ridge_fit_recovers_linear_map():
    x, y = _linear_data()
    prediction = probe.ridge_fit_predict(x[:24], y[:24], x[24:])
    np.testing.assert_allclose(prediction, y[24:], atol=1e-3)


def test_probe_score_is_perfect_on_linear_data():
    x, y = _linear_data()
    result = probe.probe_score(x, y, np.arange(32))
    assert result["r2"] > 0.99
    assert result["phase_error_median"] < 0.05


def test_pca_probe_needs_two_components_for_ring():
    phases = 2 * np.pi * np.arange(32) / 32
    hidden = np.column_stack([np.cos(phases), np.sin(phases), np.zeros(32)])
    target = np.column_stack([np.cos(phases), np.sin(phases)])
    assert probe.pca_probe(hidden, target, 1, np.arange(32))["r2"] < 0.9
    assert probe.pca_probe(hidden, target, 2, np.arange(32))["r2"] > 0.99
