"""Tests for Range Cell Migration Correction module."""

import numpy as np
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import SARConfig
from src.rcmc import compute_migration_amount, sinc_interp


@pytest.fixture
def config():
    return SARConfig(
        name="Test Config",
        f_c=5.405e9,
        bandwidth=50e6,
        pulse_duration=10e-6,
        prf=500.0,
        sampling_rate=60e6,
        v_platform=7500.0,
        altitude=800_000.0,
    )


def test_migration_zero_at_zero_doppler(config):
    """Migration should be zero at zero Doppler frequency."""
    f_eta = np.array([0.0])
    R0 = config.slant_range_center
    delta_R = compute_migration_amount(config, f_eta, R0)
    assert abs(delta_R[0]) < 1e-10


def test_migration_increases_with_doppler(config):
    """Migration should increase with Doppler frequency magnitude."""
    R0 = config.slant_range_center
    f_eta = np.array([0.0, 50.0, 100.0, 200.0])
    delta_R = compute_migration_amount(config, f_eta, R0)

    # Should be monotonically increasing for positive freqs
    assert all(delta_R[i] <= delta_R[i+1] for i in range(len(delta_R)-1))


def test_migration_symmetric(config):
    """Migration should be symmetric around zero Doppler."""
    R0 = config.slant_range_center
    f_pos = np.array([100.0])
    f_neg = np.array([-100.0])

    delta_pos = compute_migration_amount(config, f_pos, R0)
    delta_neg = compute_migration_amount(config, f_neg, R0)

    np.testing.assert_allclose(delta_pos, delta_neg, rtol=1e-10)


def test_sinc_interp_integer_shift():
    """Integer shift should effectively shift the signal by whole samples."""
    n = 128
    signal = np.zeros(n, dtype=np.complex128)
    signal[64] = 1.0  # delta function

    shifted = sinc_interp(signal, shift_samples=3.0, kernel_size=8)

    # Peak should move by ~3 samples
    peak_orig = 64
    peak_shifted = np.argmax(np.abs(shifted))
    assert abs(peak_shifted - (peak_orig + 3)) <= 1


def test_sinc_interp_preserves_energy():
    """Sinc interpolation should approximately preserve signal energy."""
    rng = np.random.default_rng(42)
    n = 256
    signal = rng.standard_normal(n) + 1j * rng.standard_normal(n)

    shifted = sinc_interp(signal, shift_samples=2.5, kernel_size=8)

    # Energy should be preserved within ~10% (edge effects)
    energy_orig = np.sum(np.abs(signal)**2)
    energy_shifted = np.sum(np.abs(shifted)**2)
    assert abs(energy_shifted - energy_orig) / energy_orig < 0.15


def test_sinc_interp_zero_shift():
    """Zero shift should return approximately the same signal."""
    rng = np.random.default_rng(42)
    n = 128
    signal = rng.standard_normal(n) + 1j * rng.standard_normal(n)

    shifted = sinc_interp(signal, shift_samples=0.0, kernel_size=8)

    np.testing.assert_allclose(shifted, signal, atol=1e-10)
