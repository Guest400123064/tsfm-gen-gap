from types import SimpleNamespace

import numpy as np
import torch

from gap import backends, probe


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


def test_quadratic_probe_recovers_phase_advance_product():
    n_phase, n_delta = 12, 8
    phases = 2 * np.pi * np.arange(n_phase) / n_phase
    deltas = 2 * np.pi * np.arange(n_delta) / n_delta
    phase_grid, delta_grid = np.meshgrid(phases, deltas, indexing="xy")
    phase_grid = phase_grid.ravel()
    delta_grid = delta_grid.ravel()
    coordinates = np.column_stack(
        [
            np.cos(phase_grid),
            np.sin(phase_grid),
            np.cos(delta_grid),
            np.sin(delta_grid),
        ]
    )
    target = np.column_stack(
        [np.cos(phase_grid + delta_grid), np.sin(phase_grid + delta_grid)]
    )
    groups = np.repeat(np.arange(n_delta), n_phase)
    linear = probe.cv_probe(coordinates, target, groups, pca_k=4)
    quadratic = probe.cv_probe(coordinates, target, groups, kind="quadratic", pca_k=4)
    assert linear["r2"] < 0.5
    assert quadratic["r2"] > 0.99


def test_cv_probe_uses_disjoint_outer_and_inner_folds(monkeypatch):
    x, y = _linear_data(n=12, dim=3)
    groups = np.repeat(np.arange(3), 4)
    seen = []
    original = probe.ridge_fit_predict

    def wrapped(x_train, y_train, x_test, **kwargs):
        seen.append(set(kwargs["groups"]))
        return original(x_train, y_train, x_test, **kwargs)

    monkeypatch.setattr(probe, "ridge_fit_predict", wrapped)
    probe.cv_probe(x, y, groups)
    assert seen == [{1, 2}, {0, 2}, {0, 1}]


def test_quadratic_pca_excludes_test_fold(monkeypatch):
    x, y = _linear_data(n=12, dim=3)
    groups = np.repeat(np.arange(3), 4)
    sizes = []
    original = np.linalg.svd

    def wrapped(a, *args, **kwargs):
        sizes.append(len(a))
        return original(a, *args, **kwargs)

    monkeypatch.setattr(probe.np.linalg, "svd", wrapped)
    probe.cv_probe(x, y, groups, kind="quadratic", pca_k=2)
    assert sizes == [8, 8, 8]


class _FakeModule:
    def __init__(self):
        self.hooks = []

    def register_forward_hook(self, hook):
        self.hooks.append(hook)
        return SimpleNamespace(remove=lambda: self.hooks.remove(hook))


class _FakeBackbone:
    def __init__(self):
        self.tokenizer = _FakeModule()
        self.stacked_xf = [_FakeModule()]

    def decode(self, _horizon, chunk, _masks):
        token = torch.arange(4).reshape(1, 4, 1)
        channel = torch.arange(3).reshape(1, 1, 3)
        state = chunk.sum(dim=1).reshape(-1, 1, 1) + token + channel
        for hook in self.tokenizer.hooks:
            hook(self.tokenizer, (), state)
        for hook in self.stacked_xf[0].hooks:
            hook(self.stacked_xf[0], (), (2 * state,))


def test_all_token_capture_preserves_last_token():
    model = SimpleNamespace(model=_FakeBackbone())
    x = np.arange(3 * 64, dtype=np.float32).reshape(3, 64)
    old = backends.capture_timesfm(model, x, batch=2)
    complete = backends.capture_timesfm(model, x, batch=2, all_tokens=True)
    assert complete[0].shape == (3, 4, 3)
    assert complete[1].shape == (3, 4, 3)
    np.testing.assert_array_equal(complete[0][:, -1], old[0])
    np.testing.assert_array_equal(complete[1][:, -1], old[1])
