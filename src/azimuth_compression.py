"""Azimuth compression and Doppler processing.

Implements the azimuth focusing stage of the Range-Doppler Algorithm. After
range compression and RCMC, the data is in the range-Doppler domain. Azimuth
compression applies a matched filter along the Doppler dimension to collapse
the synthetic aperture energy into focused azimuth peaks.
"""

import numpy as np
from scipy.fft import fft, ifft, fftfreq
from .config import SARConfig


def estimate_doppler_centroid(
    data: np.ndarray,
    config: SARConfig,
    method: str = "correlation",
) -> float:
    """Estimate the Doppler centroid frequency from the data.

    The Doppler centroid is the center frequency of the azimuth spectrum,
    which deviates from zero in squinted geometries. Accurate estimation
    is critical for proper azimuth focusing.

    Args:
        data: 2D complex array (azimuth x range), range-compressed.
        config: SAR system configuration.
        method: Estimation method.
            'correlation': Average cross-correlation between adjacent pulses.
            'spectrum': Peak of the average azimuth power spectrum.

    Returns:
        Estimated Doppler centroid frequency in Hz.
    """
    num_azimuth, num_range = data.shape

    if method == "correlation":
        # Cross-correlation estimator (Madsen, 1989)
        # f_dc = PRF / (2*pi) * angle(mean(conj(s_i) * s_{i+1}))
        cross_corr = np.mean(
            np.conj(data[:-1, :]) * data[1:, :],
            axis=(0, 1),
        )
        f_dc = config.prf / (2.0 * np.pi) * np.angle(cross_corr)
        return float(f_dc)

    elif method == "spectrum":
        # Average azimuth power spectrum, find peak
        az_spectrum = np.mean(np.abs(fft(data, axis=0))**2, axis=1)
        freqs = fftfreq(num_azimuth, d=1.0 / config.prf)
        f_dc = freqs[np.argmax(az_spectrum)]
        return float(f_dc)

    else:
        raise ValueError(f"Unknown method: {method}. Use 'correlation' or 'spectrum'.")


def azimuth_matched_filter(
    config: SARConfig,
    num_azimuth: int,
    R0: float,
    f_dc: float = 0.0,
    window: str | None = "hamming",
) -> np.ndarray:
    """Generate the azimuth matched filter in the Doppler frequency domain.

    The azimuth matched filter is the conjugate of the azimuth chirp spectrum.
    In the Doppler domain, the azimuth signal has a quadratic phase:

        H_az(f_eta) = exp(j * pi * f_eta^2 / K_a)

    where K_a is the azimuth FM rate:
        K_a = -2 * v^2 / (lambda * R0)

    Args:
        config: SAR system configuration.
        num_azimuth: Number of azimuth samples.
        R0: Closest approach slant range (meters).
        f_dc: Doppler centroid frequency (Hz).
        window: Window function for sidelobe control.

    Returns:
        1D complex array of the azimuth matched filter in frequency domain.
    """
    # Azimuth FM rate
    K_a = -2.0 * config.v_platform**2 / (config.wavelength * R0)

    # Doppler frequencies
    f_eta = fftfreq(num_azimuth, d=1.0 / config.prf)

    # Matched filter: conjugate of the azimuth chirp phase
    # Phase is: pi * (f_eta - f_dc)^2 / K_a
    H_az = np.exp(1j * np.pi * (f_eta - f_dc)**2 / K_a)

    # Apply window
    if window is not None:
        # Window centered on the Doppler bandwidth
        bw = config.doppler_bandwidth
        doppler_mask = np.abs(f_eta - f_dc) <= bw / 2.0

        if window == "hamming":
            win_func = np.hamming
        elif window == "hanning":
            win_func = np.hanning
        elif window == "kaiser":
            win_func = lambda n: np.kaiser(n, beta=2.5)
        else:
            raise ValueError(f"Unknown window: {window}")

        n_pass = int(np.sum(doppler_mask))
        if n_pass > 0:
            win = np.zeros(num_azimuth)
            win[doppler_mask] = win_func(n_pass)
            H_az *= win
        else:
            # Fallback: apply window across full spectrum
            H_az *= win_func(num_azimuth)

    return H_az


def azimuth_compress(
    range_doppler_data: np.ndarray,
    config: SARConfig,
    range_axis: np.ndarray,
    f_dc: float = 0.0,
    window: str | None = "hamming",
    range_varying: bool = True,
) -> np.ndarray:
    """Apply azimuth compression in the range-Doppler domain.

    Multiplies each range bin by the appropriate azimuth matched filter
    and transforms back to the time domain via inverse FFT.

    The azimuth FM rate depends on range, so by default a range-varying
    filter is applied. Setting range_varying=False uses the scene center
    range for all bins (faster but less accurate for wide swaths).

    Args:
        range_doppler_data: 2D complex array in range-Doppler domain
                           (after RCMC).
        config: SAR system configuration.
        range_axis: 1D array of slant range values for each range bin.
        f_dc: Doppler centroid frequency (Hz).
        window: Window function name, or None.
        range_varying: If True, compute a separate matched filter for each
                      range bin. If False, use scene center range only.

    Returns:
        2D complex array of focused SAR image (azimuth x range).
    """
    num_azimuth, num_range = range_doppler_data.shape
    focused = np.zeros_like(range_doppler_data)

    if range_varying:
        for j in range(num_range):
            R0 = range_axis[j]
            H_az = azimuth_matched_filter(config, num_azimuth, R0, f_dc, window)
            focused[:, j] = ifft(range_doppler_data[:, j] * np.conj(H_az))
    else:
        R0 = np.mean(range_axis)
        H_az = azimuth_matched_filter(config, num_azimuth, R0, f_dc, window)
        H_conj = np.conj(H_az)
        for j in range(num_range):
            focused[:, j] = ifft(range_doppler_data[:, j] * H_conj)

    return focused
