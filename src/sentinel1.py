"""Sentinel-1 SLC data reader and analyzer.

Tools for loading, inspecting, and analyzing real ESA Sentinel-1 Single Look
Complex (SLC) data products. Supports GeoTIFF formatted SLC data as available
from Copernicus Data Space or ASF DAAC.

Note: This module works with already-focused SLC data (Level-1), not raw
Level-0 data. It is used for validating processing results against real
satellite imagery and for educational analysis of SAR phenomenology.
"""

import numpy as np
from pathlib import Path

try:
    import rasterio
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False


class Sentinel1SLC:
    """Reader for Sentinel-1 SLC GeoTIFF products.

    Provides methods to load, subset, and analyze Sentinel-1 SLC imagery.
    The SLC data is complex-valued, stored as two-band GeoTIFF (I and Q
    components) or as a single-band complex GeoTIFF.

    Args:
        filepath: Path to the SLC GeoTIFF file.
    """

    def __init__(self, filepath: str | Path):
        if not HAS_RASTERIO:
            raise ImportError(
                "rasterio is required for Sentinel-1 data. "
                "Install with: pip install rasterio"
            )

        self.filepath = Path(filepath)
        if not self.filepath.exists():
            raise FileNotFoundError(f"SLC file not found: {self.filepath}")

        with rasterio.open(self.filepath) as src:
            self.width = src.width
            self.height = src.height
            self.num_bands = src.count
            self.crs = src.crs
            self.transform = src.transform
            self.dtype = src.dtypes[0]
            self.bounds = src.bounds

    def info(self) -> str:
        """Return a formatted string with file metadata."""
        lines = [
            f"Sentinel-1 SLC: {self.filepath.name}",
            f"{'='*50}",
            f"Dimensions:   {self.width} x {self.height}",
            f"Bands:        {self.num_bands}",
            f"Data type:    {self.dtype}",
            f"CRS:          {self.crs}",
            f"Bounds:       {self.bounds}",
        ]
        return "\n".join(lines)

    def read(
        self,
        row_start: int = 0,
        col_start: int = 0,
        height: int | None = None,
        width: int | None = None,
    ) -> np.ndarray:
        """Read SLC data as a complex array.

        For two-band files (I, Q), combines into complex. For single-band
        complex files, reads directly.

        Args:
            row_start: Starting row (azimuth).
            col_start: Starting column (range).
            height: Number of rows to read. None for all.
            width: Number of columns to read. None for all.

        Returns:
            2D complex64 array.
        """
        if height is None:
            height = self.height - row_start
        if width is None:
            width = self.width - col_start

        window = rasterio.windows.Window(col_start, row_start, width, height)

        with rasterio.open(self.filepath) as src:
            if self.num_bands >= 2:
                # I and Q bands
                i_band = src.read(1, window=window).astype(np.float32)
                q_band = src.read(2, window=window).astype(np.float32)
                return i_band + 1j * q_band
            else:
                # Single complex band
                data = src.read(1, window=window)
                if np.iscomplex(data).any():
                    return data.astype(np.complex64)
                else:
                    return data.astype(np.float32)

    def amplitude(self, **kwargs) -> np.ndarray:
        """Read and return amplitude (magnitude) image."""
        return np.abs(self.read(**kwargs))

    def intensity(self, **kwargs) -> np.ndarray:
        """Read and return intensity (power) image."""
        data = self.read(**kwargs)
        return np.real(data * np.conj(data))

    def phase(self, **kwargs) -> np.ndarray:
        """Read and return phase image."""
        return np.angle(self.read(**kwargs))


def calibrate_sigma0(
    intensity: np.ndarray,
    calibration_lut: np.ndarray | None = None,
) -> np.ndarray:
    """Apply radiometric calibration to convert to sigma-nought.

    If a calibration LUT is provided, divides by it. Otherwise applies
    a simple log scaling for visualization.

    Args:
        intensity: 2D intensity (power) image.
        calibration_lut: Optional calibration look-up table from the
                        Sentinel-1 annotation XML.

    Returns:
        Calibrated sigma-nought image in linear scale.
    """
    if calibration_lut is not None:
        sigma0 = intensity / calibration_lut**2
    else:
        # Without proper LUT, return uncalibrated intensity
        sigma0 = intensity.copy()

    return sigma0


def compute_statistics(data: np.ndarray) -> dict:
    """Compute basic statistics on SAR image data.

    Args:
        data: 2D complex or real array.

    Returns:
        Dictionary of statistics.
    """
    amplitude = np.abs(data)
    intensity = amplitude**2

    return {
        "mean_amplitude": float(np.mean(amplitude)),
        "std_amplitude": float(np.std(amplitude)),
        "mean_intensity_db": float(10 * np.log10(np.mean(intensity) + 1e-20)),
        "max_amplitude": float(np.max(amplitude)),
        "dynamic_range_db": float(
            20 * np.log10(np.max(amplitude) / (np.min(amplitude[amplitude > 0]) + 1e-20))
        ),
        "equivalent_num_looks": float(
            np.mean(intensity)**2 / np.var(intensity)
        ) if np.var(intensity) > 0 else 0.0,
    }


def multilook(
    slc_data: np.ndarray,
    range_looks: int = 1,
    azimuth_looks: int = 4,
) -> np.ndarray:
    """Apply multi-looking to reduce speckle noise.

    Averages intensity over non-overlapping windows to trade resolution
    for reduced speckle variance.

    Args:
        slc_data: 2D complex SLC data.
        range_looks: Number of looks in range.
        azimuth_looks: Number of looks in azimuth.

    Returns:
        2D real-valued multi-looked intensity image.
    """
    intensity = np.abs(slc_data)**2

    # Trim to exact multiple of look window
    naz = (intensity.shape[0] // azimuth_looks) * azimuth_looks
    nrg = (intensity.shape[1] // range_looks) * range_looks
    intensity = intensity[:naz, :nrg]

    # Reshape and average
    new_az = naz // azimuth_looks
    new_rg = nrg // range_looks
    reshaped = intensity.reshape(new_az, azimuth_looks, new_rg, range_looks)
    multilooked = reshaped.mean(axis=(1, 3))

    return multilooked
