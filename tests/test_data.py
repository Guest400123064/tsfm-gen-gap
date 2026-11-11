import importlib.util
from pathlib import Path

import numpy as np
import pytest

from gap import data, probe

PERIOD = data.DEFAULT_PERIOD
TOY_SCRIPT = (
    Path(__file__).resolve().parents[1] / "experiments/3_appendix/scripts/toy.py"
)


def test_tone_matches_cosine():
    n, b, a, phi = 65, 5.3, 2.0, 0.7
    t = np.arange(n)
    expected = a * np.cos(2 * np.pi * b * t / PERIOD + phi)
    np.testing.assert_allclose(data.tone(n, b, a, phi), expected, atol=1e-12)


def test_tone_power():
    n = 10 * PERIOD
    for b in [2.0, 4.0, 5.3]:
        x = data.tone(n, b, a=np.sqrt(2))
        assert np.mean(x**2) == pytest.approx(1.0, abs=1e-9)


def test_tone_rejects_bad_shape():
    with pytest.raises(ValueError):
        data.tone(-1, 2.0)
    with pytest.raises(ValueError):
        data.tone(8, 2.0, k=0)


def test_circle_rule_preserves_modulus():
    rng = np.random.default_rng(0)
    z = rng.normal(size=32) + 1j * rng.normal(size=32)
    out = data.circle_rule(0.3, 0.7)(z)
    np.testing.assert_allclose(np.abs(out), np.abs(z), atol=1e-12)


def test_circle_rule_zero_is_identity():
    z = np.array([1.0 + 2.0j, -0.5 + 0.1j])
    np.testing.assert_allclose(data.circle_rule(0.0, 0.0)(z), z, atol=1e-12)


def test_circle_rule_phase():
    z = np.array([1.0 + 2.0j, -0.5 + 0.1j])
    omega, gamma = 0.3, 0.4
    expected = z * np.exp(1j * (omega + gamma * np.sin(np.angle(z))))
    np.testing.assert_allclose(data.circle_rule(omega, gamma)(z), expected, atol=1e-12)


def test_make_coeff_recurrence_shapes():
    bands = [4.0, 5.3]
    powers = [1.0, 0.5]
    x, z = data.make_coeff_recurrence(
        bands, data.circle_rule(0.0, 0.0), powers, n_per=3, ctx=64, seed=1
    )
    assert x.shape == (3, 96)
    assert z.shape == (3, 3, 2)


def test_make_coeff_recurrence_power():
    x, _ = data.make_coeff_recurrence(
        [4.0], data.circle_rule(0.0, 0.0), [1.0], n_per=3, ctx=64, seed=1
    )
    xp = x.reshape(3, -1, PERIOD)
    np.testing.assert_allclose(np.mean(xp[0, 0] ** 2), 1.0, atol=1e-12)


def test_make_coeff_recurrence_multi_band_power():
    x, _ = data.make_coeff_recurrence(
        [4.0, 8.0], data.circle_rule(0.0, 0.0), [1.0, 0.5], n_per=3, ctx=64, seed=1
    )
    xp = x.reshape(3, -1, PERIOD)
    np.testing.assert_allclose(np.mean(xp[0, 0] ** 2), 1.5, atol=1e-12)


def test_make_coeff_recurrence_roundtrip():
    bands = [4.0, 8.0]
    x, z = data.make_coeff_recurrence(
        bands, data.circle_rule(0.2, 0.1), [1.0, 0.25], n_per=2, ctx=64, seed=2
    )
    xp = x.reshape(2, -1, PERIOD)
    for i, b in enumerate(bands):
        for j in range(xp.shape[1]):
            assert abs(probe.project(xp[0, j], b) - z[0, j, i]) < 1e-6


def test_make_coeff_recurrence_is_deterministic():
    args = ([4.0], data.circle_rule(0.3, 0.2), [1.0], 4, 64)
    x1, z1 = data.make_coeff_recurrence(*args, seed=3)
    x2, z2 = data.make_coeff_recurrence(*args, seed=3)
    x3, _z3 = data.make_coeff_recurrence(*args, seed=4)
    np.testing.assert_array_equal(x1, x2)
    np.testing.assert_array_equal(z1, z2)
    assert not np.array_equal(x1, x3)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bands": [16.0], "powers": [1.0], "ctx": 64},
        {"bands": [4.0], "powers": [1.0], "ctx": 65},
        {"bands": [4.0, 5.0], "powers": [1.0], "ctx": 64},
        {"bands": [4.0, 4.0], "powers": [1.0, 1.0], "ctx": 64},
        {"bands": [4.0], "powers": [-1.0], "ctx": 64},
    ],
)
def test_make_coeff_recurrence_rejects_invalid_input(kwargs):
    with pytest.raises(ValueError):
        data.make_coeff_recurrence(
            kwargs["bands"], data.circle_rule(0, 0), kwargs["powers"], 2, kwargs["ctx"]
        )


def test_pure_tone_contexts_shapes_and_phase():
    phases = data.phase_grid(8)
    x, y, keys, last_phases = data.pure_tone_contexts(
        [4.0, 5.0], phases, context=64, horizon=32
    )
    assert x.shape == (16, 64)
    assert y.shape == (16, 32)
    assert len(keys) == len(last_phases) == 16
    np.testing.assert_allclose(
        np.exp(1j * last_phases[:8]), np.exp(1j * phases), atol=1e-12
    )
    tau = np.arange(32)
    expected = np.sqrt(2) * np.cos(
        2 * np.pi * 4.0 * tau[None, :] / 32 + phases[:, None]
    )
    np.testing.assert_allclose(y[:8], expected, atol=1e-12)


def test_phase_advance_contexts_are_continuous_at_patch_boundaries():
    phases = np.array([0.0])
    x, y, keys, last_phases = data.phase_advance_contexts(
        [4.0], [0.0], phases, context=64, horizon=32
    )
    assert x.shape == (1, 64)
    assert y.shape == (1, 32)
    assert keys == [(4.0, 0.0, 0.0)]
    np.testing.assert_allclose(last_phases, [0.0], atol=1e-12)
    np.testing.assert_allclose(x[0], data.tone(64, 4.0, np.sqrt(2)), atol=1e-12)


@pytest.mark.parametrize("b", range(1, 16))
def test_integer_natural_advance_is_zero(b):
    assert data.natural_delta(b) == 0.0


@pytest.mark.parametrize("b", [4.5, 5.3])
def test_natural_advance_matches_pure_tone(b):
    phases = data.phase_grid(4)
    delta = data.natural_delta(b)
    controlled = data.phase_advance_contexts(
        [b], [delta], phases, context=64, horizon=64
    )
    pure = data.pure_tone_contexts([b], phases, context=64, horizon=64)
    np.testing.assert_allclose(controlled[0], pure[0], atol=1e-6)
    np.testing.assert_allclose(controlled[1], pure[1], atol=1e-6)
    np.testing.assert_allclose(
        np.exp(1j * controlled[3]), np.exp(1j * pure[3]), atol=1e-12
    )
    assert not np.isclose(data.natural_delta(b), 0.0)


@pytest.mark.parametrize("b", [4.5, 5.3])
def test_zero_advance_is_repeated_patch_not_natural(b):
    phases = np.array([0.3])
    x, y, _, _ = data.phase_advance_contexts([b], [0.0], phases, context=64, horizon=64)
    patches = x.reshape(1, 2, PERIOD)
    np.testing.assert_allclose(patches[:, 0], patches[:, 1], atol=1e-7)
    np.testing.assert_allclose(y[:, :PERIOD], patches[:, -1], atol=1e-6)
    np.testing.assert_allclose(y[:, PERIOD:], patches[:, -1], atol=1e-6)
    natural_x, _, _, _ = data.phase_advance_contexts(
        [b], [data.natural_delta(b)], phases, context=64, horizon=32
    )
    assert not np.allclose(x, natural_x, atol=1e-4)


def test_phase_advance_honors_two_target_patches():
    phases = np.array([0.2, 1.1])
    b, delta = 5.3, 0.6 * np.pi
    _x, y, _, _ = data.phase_advance_contexts(
        [b], [delta], phases, context=64, horizon=64
    )
    tau = np.arange(64)
    expected = np.sqrt(2) * np.cos(
        2 * np.pi * b * (tau % PERIOD)[None, :] / PERIOD
        + phases[:, None]
        + (2 + tau // PERIOD)[None, :] * delta
    )
    np.testing.assert_allclose(y, expected, atol=1e-6)
    np.testing.assert_allclose(
        probe.project(y[0, PERIOD:], b),
        np.sqrt(2) * np.exp(1j * (phases[0] + 3 * delta)),
        atol=1e-6,
    )


def test_projection_phase_conventions():
    phases = np.array([0.4])
    b = 5.3
    _x, natural_y, _, natural_last = data.pure_tone_contexts(
        [b], phases, context=64, horizon=32
    )
    assert probe.project(natural_y[0], b) == pytest.approx(
        np.sqrt(2) * np.exp(1j * (natural_last[0] + 2 * np.pi * b)), abs=1e-6
    )
    delta = 0.7
    _x, controlled_y, _, controlled_last = data.phase_advance_contexts(
        [b], [delta], phases, context=64, horizon=32
    )
    assert probe.project(controlled_y[0], b) == pytest.approx(
        np.sqrt(2) * np.exp(1j * (controlled_last[0] + delta)), abs=1e-6
    )


def test_toy_natural_metrics_align_band_rows(monkeypatch):
    spec = importlib.util.spec_from_file_location("appendix_toy", TOY_SCRIPT)
    assert spec is not None and spec.loader is not None
    toy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(toy)

    _x, y, _, _ = data.pure_tone_contexts(
        toy.NATURAL_BANDS, toy.PHASES, context=toy.CONTEXT, horizon=toy.HORIZON
    )
    hidden = np.zeros((len(y), toy.HIDDEN))
    monkeypatch.setattr(
        toy, "_forward", lambda model, inputs, batch: (y.copy(), hidden)
    )
    monkeypatch.setattr(
        toy,
        "_decode",
        lambda *_: {"linear_r2": 0.0, "mean_r2": 0.0, "shuffle_r2": 0.0},
    )

    records = toy.evaluate_natural(None, 64)
    for band in toy.NATURAL_BANDS:
        assert records[f"{band:g}"]["r"] == pytest.approx(1.0)
        assert records[f"{band:g}"]["dk"] == pytest.approx(0.0)
