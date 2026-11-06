import numpy as np
import pytest

from gap import data, probe, residual


@pytest.mark.parametrize("b", [4.0, 5.3, 10.3, 15.0])
def test_total_is_in_band_plus_out_of_band(b):
    rng = np.random.default_rng(0)
    y = data.tone(32, b, a=np.sqrt(2), phi=0.4)
    y_hat = y + rng.normal(size=32)
    result = residual.decompose(y_hat, y, b)
    assert result["E_in"] + result["E_out"] == pytest.approx(result["E_total"])
    assert np.isfinite(result["E_aniso"])


def test_perfect_forecast_has_zero_error():
    y = data.tone(32, 5.3, a=np.sqrt(2), phi=0.4)
    result = residual.decompose(y.copy(), y, 5.3)
    for name in ["E_total", "E_in", "E_out", "E_gain", "E_phase", "E_aniso"]:
        assert result[name] == pytest.approx(0.0, abs=1e-12)
    assert result["khat"] == pytest.approx(1.0)
    assert result["r"] == pytest.approx(1.0)
    assert result["dk"] == pytest.approx(0.0)


@pytest.mark.parametrize("b", [4.0, 5.3, 10.3])
def test_target_tone_has_no_out_of_band_error(b):
    y = data.tone(32, b, a=np.sqrt(2), phi=0.4)
    y_hat = data.tone(32, b, a=1.3, phi=-0.7)
    result = residual.decompose(y_hat, y, b)
    assert result["E_out"] == pytest.approx(0.0, abs=1e-12)
    assert result["E_total"] == pytest.approx(result["E_in"], abs=1e-12)


@pytest.mark.parametrize("b", [4.0, 5.3, 10.3])
def test_ratios_agree_with_probe(b):
    rng = np.random.default_rng(2)
    y = data.tone(32, b, a=np.sqrt(2), phi=0.4)
    y_hat = y + rng.normal(size=32)
    result = residual.decompose(y_hat, y, b)
    assert result["khat"] == pytest.approx(probe.khat(y_hat, y, b))
    assert result["r"] == pytest.approx(probe.retention(y_hat, y, b))
    assert result["dk"] == pytest.approx(probe.delta_k(y_hat, y, b))


@pytest.mark.parametrize("b", [4.0, 5.0, 8.0, 15.0])
def test_integer_band_polar_identity(b):
    rng = np.random.default_rng(3)
    y = data.tone(32, b, a=np.sqrt(2), phi=0.4)
    y_hat = y + rng.normal(size=32)
    result = residual.decompose(y_hat, y, b)
    assert result["E_gain"] + result["E_phase"] == pytest.approx(
        result["E_in"], abs=1e-12
    )
    assert result["E_aniso"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("b,delta", [(4.0, 0.7), (5.3, 1.9), (10.3, 0.6)])
def test_copy_baseline_uses_same_projection(b, delta):
    phases = data.phase_grid(4)
    x, y, _, _ = data.phase_advance_contexts([b], [delta], phases)
    for context, target in zip(x, y, strict=True):
        result = residual.decompose(context[-32:], target, b)
        assert result["g"] == pytest.approx(1.0, abs=1e-7)
        assert result["psi"] == pytest.approx(-delta, abs=1e-7)
        assert result["E_out"] == pytest.approx(0.0, abs=1e-12)
        assert result["E_in"] == pytest.approx(result["E_total"], abs=1e-12)
        assert result["E_gain"] + result["E_phase"] + result["E_aniso"] == (
            pytest.approx(result["E_in"], abs=1e-12)
        )


def test_mean_total_matches_mean_waveform_mse():
    rng = np.random.default_rng(4)
    bands = [4.0, 5.3, 7.0]
    phases = data.phase_grid(5)
    _, y, _, _ = data.pure_tone_contexts(bands, phases)
    predictions = y + rng.normal(scale=0.1, size=y.shape)
    totals = []
    mses = []
    for band, (prediction, target) in zip(
        np.repeat(bands, len(phases)), zip(predictions, y, strict=True), strict=True
    ):
        totals.append(residual.decompose(prediction, target, band)["E_total"])
        mses.append(np.mean((prediction - target) ** 2) / np.mean(target**2))
    assert np.mean(totals) == pytest.approx(np.mean(mses))
