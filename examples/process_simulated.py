"""Demo: Simulate SAR raw data and focus with Range-Doppler Algorithm.

Creates a scene with several point targets at known positions, generates
raw echo data, and processes through the full RDA pipeline. Displays
the processing stages and impulse response quality.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from src.config import SARConfig
from src.simulator import SARSimulator
from src.pipeline import RangeDopplerProcessor
from src.visualization import (
    plot_sar_image,
    plot_impulse_response,
    plot_processing_stages,
    plot_2d_spectrum,
)


def main():
    # Define a simplified SAR configuration for quick simulation
    # (smaller data size than real Sentinel-1 for tractable runtime)
    config = SARConfig(
        name="Simulation Demo",
        f_c=5.405e9,
        bandwidth=50e6,
        pulse_duration=10e-6,
        prf=500.0,
        sampling_rate=60e6,
        v_platform=7500.0,
        altitude=800_000.0,
        antenna_length=10.0,
        antenna_width=1.0,
        look_angle=30.0,
    )

    print(config.summary())
    print()

    # Set up the simulator
    num_range = 1024
    num_azimuth = 1024
    sim = SARSimulator(config, num_range, num_azimuth)

    # Create a cross pattern of point targets
    targets = sim.create_point_targets(
        positions=[
            (0, 0),         # center
            (-200, 0),      # left in range
            (200, 0),       # right in range
            (0, -300),      # up in azimuth
            (0, 300),       # down in azimuth
            (-200, -300),   # diagonal
            (200, 300),     # diagonal
        ],
        amplitudes=[1.0, 0.8, 0.8, 0.7, 0.7, 0.5, 0.5],
    )

    print(f"Simulating raw data for {len(targets)} point targets...")
    print(f"Data size: {num_azimuth} x {num_range} complex samples")
    raw_data = sim.simulate(targets, noise_level=0.01)
    print(f"Raw data shape: {raw_data.shape}")
    print(f"Raw data power: {10*np.log10(np.mean(np.abs(raw_data)**2)):.1f} dB")
    print()

    # Process with Range-Doppler Algorithm
    print("Processing with Range-Doppler Algorithm...")
    processor = RangeDopplerProcessor(
        config,
        range_window="hamming",
        azimuth_window="hamming",
        rcmc_method="sinc",
    )

    result = processor.process(raw_data, sim.range_axis)
    print(f"Doppler centroid estimate: {result.doppler_centroid:.2f} Hz")

    # Compute quality metrics
    metrics = processor.compute_metrics(result)
    print(f"\nImage Quality Metrics:")
    print(f"  Dynamic range:    {metrics['dynamic_range_db']:.1f} dB")
    print(f"  Peak/mean ratio:  {metrics['peak_to_mean_db']:.1f} dB")
    print(f"  ISLR:             {metrics['islr_db']:.1f} dB")
    print(f"  Peak location:    {metrics['peak_location']}")

    # Generate plots
    print("\nGenerating plots...")

    # Full processing pipeline stages
    fig1 = plot_processing_stages(result)
    fig1.savefig("output_pipeline_stages.png", dpi=150, bbox_inches="tight")
    print("  Saved: output_pipeline_stages.png")

    # Focused image
    fig2 = plot_sar_image(
        result.focused,
        title="Focused SAR Image (Simulated Point Targets)",
        db_range=40,
        range_axis=sim.range_axis,
        azimuth_axis=sim.azimuth_axis,
    )
    fig2.savefig("output_focused_image.png", dpi=150, bbox_inches="tight")
    print("  Saved: output_focused_image.png")

    # Impulse response of center target
    fig3 = plot_impulse_response(result.focused, config=config, window=80)
    fig3.savefig("output_impulse_response.png", dpi=150, bbox_inches="tight")
    print("  Saved: output_impulse_response.png")

    # 2D spectrum
    fig4 = plot_2d_spectrum(raw_data, config=config, title="Raw Data 2D Spectrum")
    fig4.savefig("output_2d_spectrum.png", dpi=150, bbox_inches="tight")
    print("  Saved: output_2d_spectrum.png")

    print("\nDone!")


if __name__ == "__main__":
    main()
