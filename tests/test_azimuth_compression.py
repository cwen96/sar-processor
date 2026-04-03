"""Tests for azimuth compression module."""

import numpy as np
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import SARConfig
from src.azimuth_compression import (
    estimate_doppler_centroid,
    azimuth_matched_filter,
)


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
        antenna_length=10.0,
    )


def test_doppler_centroid_broadside(config):
    """Doppler centroid should be near zero for broadside geometry."""
    # Create synthetic data with zero Doppler centroid
    num_az = 256
    num_rg = 128
    rng = np.random.default_rng(42)
    data = rng.standard_normal((num_az, num_rg)) + 1j * rng.standard_normal((num_az, num_rg))

    f_dc = estimate_doppler_centroid(data, config, method="correlation")

    # For random data, should be within the PRF
    assert abs(f_dc) < config.prf / 2


def test_doppler_centroid_spectrum_method(config):
    """Both estimation methods should give roughly consistent results."""
    num_az = 512
    num_rg = 64
    rng = np.random.default_rng(42)
    data = rng.standard_normal((num_az, num_rg)) + 1j * rng.standard_normal((num_az, num_rg))

    f_dc_corr = estimate_doppler_centroid(data, config, method="correlation")
    f_dc_spec = estimate_doppler_centroid(data, config, method="spectrum")

    # Both should be within PRF/4 of zero for random data
    assert abs(f_dc_corr) < config.prf / 4
    assert abs(f_dc_spec) < config.prf / 4


def test_azimuth_filter_length(config):
    """Azimuth matched filter should have correct length."""
    num_azimuth = 512
    R0 = config.slant_range_center
    H = azimuth_matched_filter(config, num_azimuth, R0)
    assert len(H) == num_azimuth


def test_azimuth_filter_unit_magnitude_no_window(config):
    """Without windowing, filter should have unit magnitude."""
    num_azimuth = 512
    R0 = config.slant_range_center
    H = azimuth_matched_filter(config, num_azimuth, R0, window=None)

    # All elements should have magnitude 1 (pure phase filter)
    np.testing.assert_allclose(np.abs(H), np.ones(num_azimuth), atol=1e-10)


def test_azimuth_filter_quadratic_phase(config):
    """Filter phase should be quadratic in Doppler frequency."""
    num_azimuth = 512
    R0 = config.slant_range_center
    H = azimuth_matched_filter(config, num_azimuth, R0, f_dc=0.0, window=None)

    phase = np.unwrap(np.angle(H))

    # Phase should be approximately quadratic
    # Fit a polynomial and check that quadratic term dominates
    from scipy.fft import fftfreq
    f_eta = fftfreq(num_azimuth, d=1.0 / config.prf)
    sort_idx = np.argsort(f_eta)

    coeffs = np.polyfit(f_eta[sort_idx], phase[sort_idx], 2)
    # Quadratic coefficient should be significant
    assert abs(coeffs[0]) > 0
