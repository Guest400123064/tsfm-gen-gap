import numpy as np
import pytest

from gap import geometry


def _ring(phases: np.ndarray) -> np.ndarray:
    center = np.array([0.3, -0.2, 0.1, 0.0])
    a = np.array([1.0, 0.0, 0.0, 0.0])
    b = np.array([0.0, 0.5, 0.5, 0.0])
    return center + np.cos(phases)[:, None] * a + np.sin(phases)[:, None] * b


def test_harmonic_geometry_recovers_shifted_ring():
    phases = 2 * np.pi * np.arange(32) / 32 + 0.7
    result = geometry.harmonic_geometry(_ring(phases), phases)
    assert result["harmonic_r2"] > 0.99
    assert result["condition"] < 0.8
    assert np.asarray(result["coordinates"]).shape == (32, 2)


def test_plane_angles_zero_for_same_plane():
    phases = 2 * np.pi * np.arange(32) / 32
    hidden = _ring(phases)
    a = np.asarray(geometry.harmonic_geometry(hidden, phases)["plane"])
    b = geometry.pca_plane(hidden)
    mean_angle, max_angle = geometry.plane_angles(a, b)
    assert mean_angle < 1e-6
    assert max_angle < 1e-6


def test_harmonic_geometry_rejects_bad_phase_count():
    phases = np.arange(30.0)
    with pytest.raises(ValueError):
        geometry.harmonic_geometry(np.zeros((30, 4)), phases)


def test_ring_directions_are_orthonormal():
    phases = 2 * np.pi * np.arange(32) / 32 + 0.3
    center = np.array([0.2, -0.1, 0.4, 0.0])
    a = np.array([1.0, 0.0, 0.0, 0.0])
    b = np.array([0.0, 0.5, 0.5, 0.0])
    radial, tangent = geometry.ring_directions(a, b, phases)
    assert radial.shape == tangent.shape == (32, 4)
    np.testing.assert_allclose(np.linalg.norm(radial, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(tangent, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.sum(radial * tangent, axis=1), 0.0, atol=1e-12)
    hidden = center + np.cos(phases)[:, None] * a + np.sin(phases)[:, None] * b
    expected = hidden - center
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(radial, expected, atol=1e-12)


def test_ring_directions_reject_degenerate_ring():
    with pytest.raises(ValueError):
        geometry.ring_directions(np.zeros(4), np.zeros(4), np.array([0.0, 1.0]))
