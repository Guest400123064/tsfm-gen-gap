import numpy as np
import pytest

from gap import probe

PERIOD = probe.DEFAULT_PERIOD


@pytest.mark.parametrize("b", [1.0, 2.0, 5.0, 5.3, 8.0, 15.0])
def test_project_recovers_phase_and_amplitude(b):
    n = 10 * PERIOD
    a, phi = 1.7, 0.9
    x = probe.tone(n, b, a=a, phi=phi)
    z = probe.project(x, b)
    assert abs(z - a * np.exp(1j * phi)) < 1e-9


def test_project_matches_dft_for_integer_band():
    n, b, a, phi = 10 * PERIOD, 5.0, np.sqrt(2), 0.3
    x = probe.tone(n, b, a=a, phi=phi)
    t = np.arange(n)
    expected = (2.0 / n) * np.sum(x * np.exp(-2j * np.pi * b * t / PERIOD))
    assert probe.project(x, b) == pytest.approx(expected, abs=1e-9)


def test_project_accepts_column_vector():
    x = probe.tone(PERIOD, 5.0, a=np.sqrt(2), phi=0.3)
    assert abs(probe.project(x[:, None], 5.0) - np.sqrt(2) * np.exp(0.3j)) < 1e-9


def test_project_rejects_non_1d():
    with pytest.raises(ValueError):
        probe.project(np.zeros((PERIOD, 2)), 5.0)


def test_retention_perfect_copy_is_one():
    x = probe.tone(PERIOD, 5.0, a=np.sqrt(2), phi=0.7)
    assert probe.retention(x, x, 5.0) == pytest.approx(1.0, abs=1e-9)


def test_retention_is_phase_blind():
    y = probe.tone(PERIOD, 5.0, a=np.sqrt(2), phi=0.7)
    y_hat = probe.tone(PERIOD, 5.0, a=np.sqrt(2), phi=1.4)
    assert probe.retention(y_hat, y, 5.0) == pytest.approx(1.0, abs=1e-9)


def test_retention_scales_quadratically():
    y = probe.tone(PERIOD, 5.0, a=np.sqrt(2), phi=0.7)
    assert probe.retention(2 * y, y, 5.0) == pytest.approx(4.0, abs=1e-9)


def test_retention_wrong_integer_band_is_zero():
    y = probe.tone(10 * PERIOD, 5.0, a=np.sqrt(2))
    y_hat = probe.tone(10 * PERIOD, 8.0, a=np.sqrt(2))
    assert probe.retention(y_hat, y, 5.0) == pytest.approx(0.0, abs=1e-9)


def test_retention_offgrid_copy_is_one():
    y = probe.tone(10 * PERIOD, 5.3, a=np.sqrt(2), phi=0.4)
    assert probe.retention(y.copy(), y, 5.3) == pytest.approx(1.0, abs=1e-9)


def test_khat_and_delta_k_phase():
    y = probe.tone(PERIOD, 5.0, a=np.sqrt(2), phi=0.2)
    delta = 0.6
    y_hat = probe.tone(PERIOD, 5.0, a=np.sqrt(2), phi=0.2 + delta)
    assert probe.khat(y_hat, y, 5.0) == pytest.approx(np.exp(1j * delta), abs=1e-9)
    assert probe.delta_k(y_hat, y, 5.0) == pytest.approx(
        abs(np.exp(1j * delta) - 1), abs=1e-9
    )


def test_khat_zero_prediction():
    y = probe.tone(PERIOD, 5.0, a=np.sqrt(2), phi=0.7)
    assert probe.khat(np.zeros(PERIOD), y, 5.0) == 0
    assert probe.delta_k(np.zeros(PERIOD), y, 5.0) == pytest.approx(1.0, abs=1e-9)


def test_delta_k_sign_flip_is_two():
    y = probe.tone(PERIOD, 5.0, a=np.sqrt(2), phi=0.7)
    assert probe.delta_k(-y, y, 5.0) == pytest.approx(2.0, abs=1e-9)


def test_retention_undefined_on_zero_target():
    with pytest.raises(ValueError):
        probe.retention(np.ones(PERIOD), np.zeros(PERIOD), 5.0)


def test_retention_shape_mismatch():
    with pytest.raises(ValueError):
        probe.retention(np.ones(PERIOD), np.ones(PERIOD + 1), 5.0)


def test_spectrum_unit_tone_reads_one():
    x = probe.tone(10 * PERIOD, 8.0, a=np.sqrt(2), phi=0.3)
    s = probe.spectrum(x, np.array([7.0, 7.5, 8.0, 8.5, 9.0]))
    assert s[2] == pytest.approx(1.0, abs=1e-9)
    np.testing.assert_allclose(s[[0, 1, 3, 4]], 0.0, atol=1e-9)


def test_spectrum_handles_edge_bands():
    x = probe.tone(10 * PERIOD, 1.0, a=np.sqrt(2))
    s = probe.spectrum(x, np.array([0.0, 1.0, 16.0]))
    assert s[0] == pytest.approx(0.0, abs=1e-9)
    assert s[1] == pytest.approx(1.0, abs=1e-9)
    assert s[2] == pytest.approx(0.0, abs=1e-9)
