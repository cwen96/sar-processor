"""End-to-end Range-Doppler Algorithm processing pipeline.

Orchestrates the full SAR focusing pipeline:
    raw data -> range compression -> azimuth FFT -> RCMC -> azimuth compression

Provides a clean interface for processing both simulated and real SAR data.
"""

import numpy as np
from scipy.fft import fft, ifft, fftshift
from dataclasses import dataclass

from .config import SARConfig
from .range_compression import range_compress, measure_range_resolution
from .rcmc import rcmc_sinc, rcmc_frequency_domain
from .azimuth_compression import azimuth_compress, estimate_doppler_centroid


@dataclass
class ProcessingResult:
    """Container for SAR processing results at each stage.

    Attributes:
        raw: Original raw data.
        range_compressed: Data after range compression.
        rcmc_corrected: Data after RCMC (in range-Doppler domain).
        focused: Final focused SAR image.
        config: SAR configuration used.
        doppler_centroid: Estimated Doppler centroid (Hz).
    """
    raw: np.ndarray
    range_compressed: np.ndarray
    rcmc_corrected: np.ndarray
    focused: np.ndarray
    config: SARConfig
    doppler_centroid: float
    range_axis: np.ndarray


class RangeDopplerProcessor:
    """SAR image processor using the Range-Doppler Algorithm.

    Processes raw SAR echo data through the complete RDA pipeline to produce
    a focused complex image.

    Args:
        config: SAR system configuration.
        range_window: Window for range compression sidelobe control.
        azimuth_window: Window for azimuth compression sidelobe control.
        rcmc_method: RCMC method — 'sinc' (accurate) or 'frequency' (fast).
        range_varying_az: Whether to use range-varying azimuth filters.
    """

    def __init__(
        self,
        config: SARConfig,
        range_window: str | None = "hamming",
        azimuth_window: str | None = "hamming",
        rcmc_method: str = "sinc",
        range_varying_az: bool = True,
    ):
        self.config = config
        self.range_window = range_window
        self.azimuth_window = azimuth_window
        self.rcmc_method = rcmc_method
        self.range_varying_az = range_varying_az

    def process(
        self,
        raw_data: np.ndarray,
        range_axis: np.ndarray,
        store_intermediates: bool = True,
    ) -> ProcessingResult | np.ndarray:
        """Run the full Range-Doppler Algorithm pipeline.

        Args:
            raw_data: 2D complex array (azimuth x range) of raw echo data.
            range_axis: 1D array of slant range values per range bin.
            store_intermediates: If True, return ProcessingResult with all
                                intermediate stages. If False, return only
                                the final focused image.

        Returns:
            ProcessingResult or focused image array.
        """
        # Step 1: Range compression
        rc_data = range_compress(
            raw_data, self.config, window=self.range_window
        )

        # Step 2: Estimate Doppler centroid
        f_dc = estimate_doppler_centroid(rc_data, self.config, method="correlation")

        # Step 3: Azimuth FFT -> range-Doppler domain
        rd_data = fft(rc_data, axis=0)

        # Step 4: Range Cell Migration Correction
        if self.rcmc_method == "sinc":
            rcmc_data = rcmc_sinc(rd_data, self.config, range_axis)
        elif self.rcmc_method == "frequency":
            rcmc_data = rcmc_frequency_domain(rd_data, self.config, range_axis)
        else:
            raise ValueError(f"Unknown RCMC method: {self.rcmc_method}")

        # Step 5: Azimuth compression (still in range-Doppler domain)
        focused = azimuth_compress(
            rcmc_data,
            self.config,
            range_axis,
            f_dc=f_dc,
            window=self.azimuth_window,
            range_varying=self.range_varying_az,
        )

        if store_intermediates:
            return ProcessingResult(
                raw=raw_data,
                range_compressed=rc_data,
                rcmc_corrected=rcmc_data,
                focused=focused,
                config=self.config,
                doppler_centroid=f_dc,
                range_axis=range_axis,
            )
        return focused

    def compute_metrics(self, result: ProcessingResult) -> dict:
        """Compute quality metrics on the focused image.

        Args:
            result: ProcessingResult from process().

        Returns:
            Dictionary with image quality metrics.
        """
        image = np.abs(result.focused)
        power = image**2

        # Dynamic range
        valid = power[power > 0]
        if len(valid) > 0:
            dynamic_range_db = 10 * np.log10(np.max(valid) / np.min(valid))
        else:
            dynamic_range_db = 0.0

        # Peak to mean ratio
        mean_power = np.mean(power)
        if mean_power > 0:
            peak_to_mean_db = 10 * np.log10(np.max(power) / mean_power)
        else:
            peak_to_mean_db = 0.0

        # Integrated sidelobe ratio (ISLR) — approximate from peak region
        peak_idx = np.unravel_index(np.argmax(image), image.shape)
        main_lobe_width = 5  # samples around peak
        az_start = max(0, peak_idx[0] - main_lobe_width)
        az_end = min(image.shape[0], peak_idx[0] + main_lobe_width)
        rg_start = max(0, peak_idx[1] - main_lobe_width)
        rg_end = min(image.shape[1], peak_idx[1] + main_lobe_width)

        main_lobe_energy = np.sum(power[az_start:az_end, rg_start:rg_end])
        total_energy = np.sum(power)
        sidelobe_energy = total_energy - main_lobe_energy

        if main_lobe_energy > 0 and sidelobe_energy > 0:
            islr_db = 10 * np.log10(sidelobe_energy / main_lobe_energy)
        else:
            islr_db = -np.inf

        return {
            "dynamic_range_db": dynamic_range_db,
            "peak_to_mean_db": peak_to_mean_db,
            "islr_db": islr_db,
            "doppler_centroid_hz": result.doppler_centroid,
            "peak_location": peak_idx,
        }
