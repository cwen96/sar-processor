"""Tests for the end-to-end Range-Doppler processing pipeline."""

import numpy as np
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import SARConfig
from src.simulator import SARSimulator
from src.pipeline import RangeDopplerProcessor, ProcessingResult


@pytest.fixture
def config():
    """A fast-to-process SAR configuration for testing."""
    return SARConfig(
        name="Pipeline Test",
        f_c=5.405e9,
        bandwidth=50e6,
        pulse_duration=3e-6,
        prf=500.0,
        sampling_rate=60e6,
        v_platform=7500.0,
        altitude=800_000.0,
        antenna_length=10.0,
        antenna_width=1.0,
        look_angle=30.0,
    )


@pytest.fixture
def single_target_data(config):
    """Simulate raw data for a single center target."""
    sim = SARSimulator(config, num_range_samples=256, num_azimuth_samples=256)
    targets = sim.create_point_targets([(0, 0)], [1.0])
    raw = sim.simulate(targets)
    return raw, sim


def test_pipeline_returns_result(config, single_target_data):
    """Pipeline should return a ProcessingResult with all stages."""
    raw, sim = single_target_data
    processor = RangeDopplerProcessor(config, rcmc_method="sinc")
    result = processor.process(raw, sim.range_axis)

    assert isinstance(result, ProcessingResult)
    assert result.raw.shape == raw.shape
    assert result.range_compressed.shape == raw.shape
    assert result.focused.shape == raw.shape
    assert result.config is config


def test_pipeline_focus_concentrates_energy(config, single_target_data):
    """Focusing should concentrate energy into a sharper peak."""
    raw, sim = single_target_data
    processor = RangeDopplerProcessor(config, rcmc_method="sinc")
    result = processor.process(raw, sim.range_axis)

    # Peak of focused image should be much higher than peak of raw
    raw_peak = np.max(np.abs(result.raw))
    focused_peak = np.max(np.abs(result.focused))
    assert focused_peak > raw_peak


def test_pipeline_no_intermediates(config, single_target_data):
    """With store_intermediates=False, should return just the focused image."""
    raw, sim = single_target_data
    processor = RangeDopplerProcessor(config, rcmc_method="sinc")
    result = processor.process(raw, sim.range_axis, store_intermediates=False)

    assert isinstance(result, np.ndarray)
    assert result.shape == raw.shape


def test_pipeline_metrics(config, single_target_data):
    """compute_metrics should return valid quality metrics."""
    raw, sim = single_target_data
    processor = RangeDopplerProcessor(config, rcmc_method="sinc")
    result = processor.process(raw, sim.range_axis)
    metrics = processor.compute_metrics(result)

    assert "dynamic_range_db" in metrics
    assert "peak_to_mean_db" in metrics
    assert "islr_db" in metrics
    assert metrics["dynamic_range_db"] > 0
    assert metrics["peak_to_mean_db"] > 0


def test_pipeline_frequency_rcmc(config, single_target_data):
    """Pipeline should also work with frequency-domain RCMC."""
    raw, sim = single_target_data
    processor = RangeDopplerProcessor(config, rcmc_method="frequency")
    result = processor.process(raw, sim.range_axis)

    assert isinstance(result, ProcessingResult)
    focused_peak = np.max(np.abs(result.focused))
    assert focused_peak > 0


def test_pipeline_multiple_targets(config):
    """Pipeline should resolve multiple separated targets."""
    sim = SARSimulator(config, num_range_samples=512, num_azimuth_samples=512)
    targets = sim.create_point_targets(
        [(0, 0), (200, 0), (-200, 0)],
        [1.0, 0.8, 0.8],
    )
    raw = sim.simulate(targets)

    processor = RangeDopplerProcessor(config, rcmc_method="sinc")
    result = processor.process(raw, sim.range_axis)

    # Focused image should have higher peak-to-mean than raw
    raw_ptm = np.max(np.abs(raw)**2) / np.mean(np.abs(raw)**2)
    foc_ptm = np.max(np.abs(result.focused)**2) / np.mean(np.abs(result.focused)**2)
    assert foc_ptm > raw_ptm
