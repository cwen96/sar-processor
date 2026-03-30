"""Range compression via matched filtering.

Implements frequency-domain matched filtering to compress the dispersed LFM
chirp echoes into narrow range peaks. Each azimuth line is independently
convolved with the conjugate of the reference chirp.
"""

import numpy as np
from scipy.fft import fft, ifft
from .config import SARConfig


def generate_reference_chirp(config: SARConfig, num_samples: int) -> np.ndarray:
    """Generate the reference chirp for matched filtering.

    Creates a zero-padded chirp signal matching the transmitted waveform,
    for use as a matched filter reference.

    Args:
        config: SAR system configuration.
        num_samples: Total number of samples (should match range line length
                     for proper FFT correlation).

    Returns:
        1D complex array of the reference chirp, zero-padded to num_samples.
    """
    n_chirp = int(np.ceil(config.pulse_duration * config.sampling_rate))
    t = np.arange(n_chirp) / config.sampling_rate - config.pulse_duration / 2.0

    chirp = np.exp(1j * np.pi * config.chirp_rate * t**2)

    # Zero-pad to match FFT size
    ref = np.zeros(num_samples, dtype=np.complex128)
    ref[:n_chirp] = chirp

    return ref


def range_compress(
    raw_data: np.ndarray,
    config: SARConfig,
    window: str | None = "hamming",
) -> np.ndarray:
    """Apply range compression to raw SAR data.

    Performs matched filtering in the frequency domain: each range line is
    transformed to frequency domain, multiplied by the conjugate spectrum
    of the reference chirp, and transformed back.

    Args:
        raw_data: 2D complex array of shape (num_azimuth, num_range).
        config: SAR system configuration.
        window: Window function to apply in frequency domain for sidelobe
                control. Options: 'hamming', 'hanning', 'kaiser', or None
                for no windowing.

    Returns:
        2D complex array of range-compressed data, same shape as input.
    """
    num_azimuth, num_range = raw_data.shape

    # Generate and transform reference chirp
    ref_chirp = generate_reference_chirp(config, num_range)
    ref_spectrum = fft(ref_chirp)

    # Matched filter = conjugate of reference spectrum
    matched_filter = np.conj(ref_spectrum)

    # Apply window for sidelobe reduction
    if window is not None:
        if window == "hamming":
            win = np.hamming(num_range)
        elif window == "hanning":
            win = np.hanning(num_range)
        elif window == "kaiser":
            win = np.kaiser(num_range, beta=3.0)
        else:
            raise ValueError(f"Unknown window type: {window}")
        matched_filter *= win

    # Apply matched filter to each azimuth line
    compressed = np.zeros_like(raw_data)
    for i in range(num_azimuth):
        range_spectrum = fft(raw_data[i, :])
        compressed[i, :] = ifft(range_spectrum * matched_filter)

    return compressed


def measure_range_resolution(
    compressed_line: np.ndarray,
    config: SARConfig,
    peak_idx: int | None = None,
) -> dict:
    """Measure the range resolution from a compressed range line.

    Finds the -3 dB width of the main lobe in the compressed impulse response,
    which corresponds to the achieved range resolution.

    Args:
        compressed_line: 1D complex array of a single range-compressed line.
        config: SAR system configuration.
        peak_idx: Index of the peak to measure. If None, uses the global max.

    Returns:
        Dictionary with keys:
            'resolution_m': Measured -3 dB resolution in meters
            'theoretical_m': Theoretical resolution in meters
            'peak_idx': Index of the measured peak
            'pslr_db': Peak sidelobe ratio in dB
    """
    magnitude = np.abs(compressed_line)

    if peak_idx is None:
        peak_idx = np.argmax(magnitude)

    peak_val = magnitude[peak_idx]
    threshold = peak_val / np.sqrt(2)  # -3 dB

    # Find -3 dB crossing points
    left = peak_idx
    while left > 0 and magnitude[left] > threshold:
        left -= 1

    right = peak_idx
    while right < len(magnitude) - 1 and magnitude[right] > threshold:
        right += 1

    width_samples = right - left
    resolution_m = width_samples * config.range_sample_spacing

    # Peak sidelobe ratio
    # Null out the main lobe region and find highest sidelobe
    main_lobe_half = max(width_samples, 5)
    sidelobe_region = magnitude.copy()
    sl_start = max(0, peak_idx - 3 * main_lobe_half)
    sl_end = min(len(magnitude), peak_idx + 3 * main_lobe_half)
    sidelobe_region[max(0, peak_idx - main_lobe_half):
                    min(len(magnitude), peak_idx + main_lobe_half)] = 0

    if np.max(sidelobe_region[sl_start:sl_end]) > 0:
        pslr_db = 20 * np.log10(
            np.max(sidelobe_region[sl_start:sl_end]) / peak_val
        )
    else:
        pslr_db = -np.inf

    return {
        "resolution_m": resolution_m,
        "theoretical_m": config.range_resolution,
        "peak_idx": peak_idx,
        "pslr_db": pslr_db,
    }
