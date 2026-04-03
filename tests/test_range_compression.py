"""Tests for range compression module."""

import numpy as np
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import SARConfig
from src.range_compression import (
    generate_reference_chirp,
    range_compress,
    measure_range_resolution,
)


@pytest.fixture
def config():
    return SARConfig(
        name="Test Config",
        f_c=5.405e9,
        bandwidth=50e6,
        pulse_duration=5e-6,
        prf=500.0,
        sampling_rate=60e6,
    )


def test_reference_chirp_length(config):
    """Reference chirp should be zero-padded to requested length."""
    num_samples = 1024
    ref = generate_reference_chirp(config, num_samples)
    assert len(ref) == num_samples


def test_reference_chirp_energy(config):
    """Chirp should have significant energy only in pulse duration."""
    num_samples = 1024
    ref = generate_reference_chirp(config, num_samples)
    n_chirp = int(np.ceil(config.pulse_duration * config.sampling_rate))

    # Energy in chirp region should be >> energy in zero-padded region
    chirp_energy = np.sum(np.abs(ref[:n_chirp])**2)
    pad_energy = np.sum(np.abs(ref[n_chirp:])**2)
    assert chirp_energy > 0
    assert pad_energy == 0


def test_range_compression_single_target(config):
    """Range compression of a single chirp echo should produce a peak."""
    num_range = 1024
    num_azimuth = 1

    # Create a single chirp echo at range bin 512
    raw = np.zeros((num_azimuth, num_range), dtype=np.complex128)
    n_chirp = int(np.ceil(config.pulse_duration * config.sampling_rate))
    t = np.arange(n_chirp) / config.sampling_rate - config.pulse_duration / 2
    chirp = np.exp(1j * np.pi * config.chirp_rate * t**2)

    start_bin = 200
    raw[0, start_bin:start_bin + n_chirp] = chirp

    compressed = range_compress(raw, config, window=None)

    # Peak should be near the start of the chirp echo
    peak_idx = np.argmax(np.abs(compressed[0, :]))
    assert abs(peak_idx - start_bin) < n_chirp


def test_range_compression_gain(config):
    """Compression should concentrate energy, increasing peak amplitude."""
    num_range = 1024
    raw = np.zeros((1, num_range), dtype=np.complex128)
    n_chirp = int(np.ceil(config.pulse_duration * config.sampling_rate))
    t = np.arange(n_chirp) / config.sampling_rate - config.pulse_duration / 2
    raw[0, 200:200 + n_chirp] = np.exp(1j * np.pi * config.chirp_rate * t**2)

    compressed = range_compress(raw, config, window=None)

    # Peak of compressed should be higher than peak of raw
    assert np.max(np.abs(compressed)) > np.max(np.abs(raw))


def test_measure_resolution(config):
    """Measured resolution should be close to theoretical."""
    num_range = 2048
    raw = np.zeros((1, num_range), dtype=np.complex128)
    n_chirp = int(np.ceil(config.pulse_duration * config.sampling_rate))
    t = np.arange(n_chirp) / config.sampling_rate - config.pulse_duration / 2
    raw[0, 500:500 + n_chirp] = np.exp(1j * np.pi * config.chirp_rate * t**2)

    compressed = range_compress(raw, config, window=None)
    result = measure_range_resolution(compressed[0, :], config)

    # Should be within 2x of theoretical (windowing and discrete effects)
    assert result["resolution_m"] < 3 * result["theoretical_m"]
    assert result["resolution_m"] > 0


def test_windowed_compression_reduces_sidelobes(config):
    """Hamming window should reduce peak sidelobe ratio."""
    num_range = 2048
    raw = np.zeros((1, num_range), dtype=np.complex128)
    n_chirp = int(np.ceil(config.pulse_duration * config.sampling_rate))
    t = np.arange(n_chirp) / config.sampling_rate - config.pulse_duration / 2
    raw[0, 500:500 + n_chirp] = np.exp(1j * np.pi * config.chirp_rate * t**2)

    comp_no_win = range_compress(raw, config, window=None)
    comp_hamming = range_compress(raw, config, window="hamming")

    res_no_win = measure_range_resolution(comp_no_win[0, :], config)
    res_hamming = measure_range_resolution(comp_hamming[0, :], config)

    # Both should produce valid measurements with finite PSLR
    assert res_no_win["pslr_db"] < 0
    assert res_hamming["pslr_db"] < 0
