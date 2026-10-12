import numpy as np
import pytest

from tsfm_event_horizon import probe

K = 32


def test_tone_projection_roundtrip():
    rng = np.random.default_rng(0)
    for b in [1.0, 2.0, 5.0, 5.3, 8.0]:
        for phi in rng.uniform(0, 2 * np.pi, 3):
            x = probe.tone(K, b, a=np.sqrt(2), phi=phi)
            assert abs(probe.project(x, b) - np.sqrt(2) * np.exp(1j * phi)) < 1e-9


def test_retention_perfect_copy():
    x = probe.tone(K, 5.0, a=np.sqrt(2), phi=0.7)
    assert probe.retention(x, x, 5.0) == pytest.approx(1.0, abs=1e-9)
    assert probe.delta_k(x, x, 5.0) == pytest.approx(0.0, abs=1e-9)


def test_delta_k_zero_prediction_is_one():
    x = probe.tone(K, 5.0, a=np.sqrt(2), phi=0.7)
    assert probe.delta_k(np.zeros(K), x, 5.0) == pytest.approx(1.0, abs=1e-9)


def test_delta_k_sign_flip_is_two():
    x = probe.tone(K, 5.0, a=np.sqrt(2), phi=0.7)
    assert probe.delta_k(-x, x, 5.0) == pytest.approx(2.0, abs=1e-9)


def test_spectrum_unit_tone_reads_one():
    x = probe.tone(K, 8.0, a=np.sqrt(2), phi=0.3)
    s = probe.spectrum(x, np.array([7.0, 7.5, 8.0, 8.5, 9.0]))
    assert s[2] == pytest.approx(1.0, abs=1e-9)


def test_retention_undefined_on_zero_target():
    with pytest.raises(ValueError):
        probe.retention(np.ones(K), np.zeros(K), 5.0)


def test_graft_constant_envelope_and_roundtrip():
    from tsfm_event_horizon import data

    bands, omega, gamma = [4], np.pi / 3, 0.6
    x, z = data.make_coeff_recurrence(
        bands, data.circle_rule(omega, gamma), [1.0], n_per=8, ctx=64, seed=1
    )
    # constant envelope: |z| fixed across patches, per band
    assert np.allclose(np.abs(z[:, 1:]), np.abs(z[:, :1]), atol=1e-12)
    # per-patch roundtrip: each patch is a pure tone at its carrier band
    xp = x.reshape(8, -1, K)
    for j in range(3):
        assert abs(probe.project(xp[0, j], bands[0]) - z[0, j, 0]) < 1e-6


def test_graft_rejects_nyquist():
    from tsfm_event_horizon import data

    with pytest.raises(ValueError):
        data.make_coeff_recurrence([16], data.circle_rule(0, 0), [1.0], 4, 64)
