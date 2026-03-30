"""Range Cell Migration Correction (RCMC).

Corrects the range migration that occurs because the slant range to a target
changes during the synthetic aperture. In the range-Doppler domain, each
target's energy traces a curved path across range cells. RCMC straightens
these paths using sinc interpolation.
"""

import numpy as np
from scipy.fft import fft, ifft, fftfreq
from .config import SARConfig, SPEED_OF_LIGHT


def compute_migration_amount(
    config: SARConfig,
    doppler_freq: np.ndarray,
    R0: float,
) -> np.ndarray:
    """Compute the range migration as a function of Doppler frequency.

    The range cell migration for a point target at closest approach range R0
    is given by:
        delta_R(f_eta) = R0 * (1/D(f_eta) - 1)

    where D(f_eta) = sqrt(1 - (lambda * f_eta / (2 * v))^2) is the
    migration factor.

    Args:
        config: SAR system configuration.
        doppler_freq: Array of Doppler frequencies (Hz).
        R0: Closest approach slant range (meters).

    Returns:
        Array of range shifts in meters, same shape as doppler_freq.
    """
    ratio = config.wavelength * doppler_freq / (2.0 * config.v_platform)

    # Clip to avoid sqrt of negative (for Doppler freqs beyond antenna beam)
    ratio_sq = np.clip(ratio**2, 0, 0.99)
    D = np.sqrt(1.0 - ratio_sq)

    delta_R = R0 * (1.0 / D - 1.0)
    return delta_R


def sinc_interp(signal: np.ndarray, shift_samples: float, kernel_size: int = 8) -> np.ndarray:
    """Shift a signal by a fractional number of samples using sinc interpolation.

    Uses a windowed sinc kernel (Hamming window) for high-quality interpolation.
    This is the standard approach for sub-sample shifts in SAR processing.

    Args:
        signal: 1D complex input signal.
        shift_samples: Amount to shift in samples (can be fractional).
        kernel_size: Half-width of the sinc interpolation kernel.

    Returns:
        Shifted signal, same length as input.
    """
    n = len(signal)
    output = np.zeros(n, dtype=np.complex128)

    int_shift = int(np.floor(shift_samples))
    frac_shift = shift_samples - int_shift

    # Build sinc kernel
    k = np.arange(-kernel_size, kernel_size + 1)
    sinc_kernel = np.sinc(k - frac_shift)
    sinc_kernel *= np.hamming(len(k))
    sinc_kernel /= np.sum(sinc_kernel)  # normalize

    for i in range(n):
        for j, kk in enumerate(k):
            src_idx = i - int_shift - kk
            if 0 <= src_idx < n:
                output[i] += signal[src_idx] * sinc_kernel[j]

    return output


def rcmc_sinc(
    range_doppler_data: np.ndarray,
    config: SARConfig,
    range_axis: np.ndarray,
    kernel_size: int = 8,
) -> np.ndarray:
    """Apply Range Cell Migration Correction in the range-Doppler domain.

    The input data should already be range-compressed and transformed to the
    range-Doppler domain (FFT along azimuth). For each Doppler frequency bin,
    the range migration amount is computed and corrected via sinc interpolation.

    Args:
        range_doppler_data: 2D complex array (azimuth_freq x range) in the
                           range-Doppler domain.
        config: SAR system configuration.
        range_axis: 1D array of slant range values for each range bin.
        kernel_size: Sinc interpolation kernel half-width.

    Returns:
        RCMC-corrected data in the range-Doppler domain, same shape as input.
    """
    num_azimuth, num_range = range_doppler_data.shape

    # Doppler frequency axis
    doppler_freq = fftfreq(num_azimuth, d=1.0 / config.prf)

    # Reference range (scene center)
    R0 = np.mean(range_axis)

    corrected = np.zeros_like(range_doppler_data)

    for i in range(num_azimuth):
        f_eta = doppler_freq[i]
        delta_R = compute_migration_amount(config, np.array([f_eta]), R0)[0]

        # Convert range shift to samples
        shift_samples = delta_R / config.range_sample_spacing

        if np.abs(shift_samples) < 0.01:
            # Negligible shift, just copy
            corrected[i, :] = range_doppler_data[i, :]
        else:
            corrected[i, :] = sinc_interp(
                range_doppler_data[i, :], shift_samples, kernel_size
            )

    return corrected


def rcmc_frequency_domain(
    range_doppler_data: np.ndarray,
    config: SARConfig,
    range_axis: np.ndarray,
) -> np.ndarray:
    """Apply RCMC using a frequency-domain phase ramp (bulk shift).

    This is a faster but less accurate alternative to sinc interpolation RCMC.
    Applies a linear phase ramp in the range-frequency domain to shift each
    Doppler bin by the appropriate amount. Works well for small, uniform shifts
    but less accurate for large differential migration.

    Args:
        range_doppler_data: 2D complex array in range-Doppler domain.
        config: SAR system configuration.
        range_axis: 1D array of slant range values.

    Returns:
        RCMC-corrected data.
    """
    num_azimuth, num_range = range_doppler_data.shape
    doppler_freq = fftfreq(num_azimuth, d=1.0 / config.prf)
    range_freq = fftfreq(num_range, d=1.0 / config.sampling_rate)

    R0 = np.mean(range_axis)
    corrected = np.zeros_like(range_doppler_data)

    for i in range(num_azimuth):
        f_eta = doppler_freq[i]
        delta_R = compute_migration_amount(config, np.array([f_eta]), R0)[0]

        # Time shift in range
        delta_tau = 2.0 * delta_R / SPEED_OF_LIGHT

        # Apply phase ramp in range-frequency domain
        range_spectrum = fft(range_doppler_data[i, :])
        phase_correction = np.exp(1j * 2.0 * np.pi * range_freq * delta_tau)
        corrected[i, :] = ifft(range_spectrum * phase_correction)

    return corrected
