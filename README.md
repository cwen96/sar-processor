# SAR Image Processor

A from-scratch Synthetic Aperture Radar (SAR) image processor implementing the Range-Doppler Algorithm (RDA) in Python. This project demonstrates the full SAR signal processing pipeline from raw echo simulation to focused imagery.

## Overview

This project implements:
- **SAR Raw Signal Simulator** — Generates realistic synthetic SAR echo data from configurable point-target scenes
- **Range-Doppler Algorithm** — Full implementation of the standard SAR focusing pipeline:
  - Range compression via matched filtering
  - Range Cell Migration Correction (RCMC) using sinc interpolation
  - Azimuth compression with Doppler centroid estimation
- **Sentinel-1 SLC Analyzer** — Tools for loading, visualizing, and analyzing real ESA Sentinel-1 Single Look Complex data
- **Parametric Trade Studies** — Resolution vs. bandwidth, swath width vs. PRF, SNR analysis

## Project Structure

```
sar-processor/
├── src/
│   ├── __init__.py
│   ├── config.py              # SAR system parameter definitions
│   ├── simulator.py           # Raw SAR echo data simulator
│   ├── range_compression.py   # Matched filter range compression
│   ├── rcmc.py                # Range Cell Migration Correction
│   ├── azimuth_compression.py # Doppler processing and azimuth focusing
│   ├── pipeline.py            # End-to-end RDA processing pipeline
│   ├── sentinel1.py           # Sentinel-1 SLC data reader/analyzer
│   └── visualization.py       # SAR image display utilities
├── examples/
│   ├── process_simulated.py   # Demo: simulate and focus point targets
│   ├── trade_studies.py       # Demo: parametric trade-off analyses
│   └── analyze_sentinel1.py   # Demo: real Sentinel-1 SLC analysis
├── tests/
│   ├── test_range_compression.py
│   ├── test_rcmc.py
│   ├── test_azimuth_compression.py
│   └── test_pipeline.py
├── docs/
│   ├── algorithm_overview.md
│   └── figures/
├── requirements.txt
└── setup.py
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run simulated SAR processing demo
python examples/process_simulated.py

# Run parametric trade studies
python examples/trade_studies.py
```

## Algorithm Details

### Range-Doppler Algorithm

The RDA processes SAR raw data in four stages:

1. **Range Compression**: Each range line is convolved with the matched filter (conjugate of the transmitted chirp), collapsing the dispersed chirp energy into a narrow peak.

2. **Azimuth FFT**: Data is transformed to the range-Doppler domain via FFT along azimuth.

3. **Range Cell Migration Correction**: In the range-Doppler domain, range migration curves are straightened using sinc interpolation, correcting the range walk and curvature introduced by platform motion.

4. **Azimuth Compression**: A matched filter in the Doppler domain compresses the synthetic aperture, achieving fine azimuth resolution.

### Key Parameters

| Parameter | Description | Typical Value (Sentinel-1) |
|-----------|-------------|---------------------------|
| Carrier Frequency | Radar center frequency | 5.405 GHz (C-band) |
| Bandwidth | Chirp bandwidth | 56.5 MHz |
| PRF | Pulse Repetition Frequency | ~1700 Hz |
| Pulse Duration | Chirp pulse length | 41.75 μs |
| Platform Velocity | Effective ground velocity | ~7500 m/s |

## Trade Studies

The `trade_studies.py` example generates analysis plots showing:
- Range resolution as a function of chirp bandwidth
- Azimuth resolution vs. antenna length
- Swath width vs. PRF constraints (ambiguity analysis)
- Signal-to-noise ratio vs. slant range

## Dependencies

- NumPy — Array operations and FFT
- SciPy — Signal processing and interpolation
- Matplotlib — Visualization
- Rasterio — GeoTIFF reading (for Sentinel-1 data)

## Data Sources

- **Simulated data**: Generated internally, no downloads required
- **Sentinel-1 SLC**: Available free from [Copernicus Data Space](https://dataspace.copernicus.eu/) or [ASF DAAC](https://asf.alaska.edu/)

## References

- Cumming, I.G. and Wong, F.H., "Digital Processing of Synthetic Aperture Radar Data," Artech House, 2005
- ESA Sentinel-1 Technical Guide: https://sentiwiki.copernicus.eu/web/s1-processing
- Soumekh, M., "Synthetic Aperture Radar Signal Processing," Wiley, 1999
