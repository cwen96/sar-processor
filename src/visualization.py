"""Visualization utilities for SAR data and processing results.

Provides display functions for raw data, focused images, impulse responses,
and 2D spectra. All functions return matplotlib figure objects for further
customization or saving.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


def to_db(data: np.ndarray, floor: float = -60.0) -> np.ndarray:
    """Convert complex or magnitude data to dB scale.

    Args:
        data: Complex or real-valued array.
        floor: Minimum dB value (clips below this).

    Returns:
        Array in dB scale, clipped to floor.
    """
    magnitude = np.abs(data)
    magnitude[magnitude == 0] = np.finfo(float).tiny
    db = 20.0 * np.log10(magnitude / np.max(magnitude))
    return np.clip(db, floor, 0.0)


def plot_sar_image(
    image: np.ndarray,
    title: str = "SAR Image",
    db_range: float = 40.0,
    range_axis: np.ndarray | None = None,
    azimuth_axis: np.ndarray | None = None,
    cmap: str = "gray",
    figsize: tuple = (10, 8),
) -> plt.Figure:
    """Display a focused SAR image in dB scale.

    Args:
        image: 2D complex or real array.
        title: Plot title.
        db_range: Dynamic range to display (dB below peak).
        range_axis: Optional range axis values (meters).
        azimuth_axis: Optional azimuth axis values (meters).
        cmap: Matplotlib colormap.
        figsize: Figure size in inches.

    Returns:
        Matplotlib Figure object.
    """
    db = to_db(image, floor=-db_range)

    fig, ax = plt.subplots(figsize=figsize)

    if range_axis is not None and azimuth_axis is not None:
        extent = [
            range_axis[0], range_axis[-1],
            azimuth_axis[-1], azimuth_axis[0],
        ]
        im = ax.imshow(db, cmap=cmap, aspect="auto", extent=extent,
                       vmin=-db_range, vmax=0)
        ax.set_xlabel("Slant Range (m)")
        ax.set_ylabel("Azimuth (m)")
    else:
        im = ax.imshow(db, cmap=cmap, aspect="auto",
                       vmin=-db_range, vmax=0)
        ax.set_xlabel("Range Sample")
        ax.set_ylabel("Azimuth Sample")

    ax.set_title(title)
    plt.colorbar(im, ax=ax, label="Amplitude (dB)")
    fig.tight_layout()
    return fig


def plot_impulse_response(
    image: np.ndarray,
    peak_idx: tuple[int, int] | None = None,
    window: int = 50,
    config=None,
    figsize: tuple = (14, 5),
) -> plt.Figure:
    """Plot the 2D impulse response (range and azimuth cuts) of a point target.

    Args:
        image: 2D complex focused image.
        peak_idx: (azimuth, range) index of the target peak. If None,
                 uses the global maximum.
        window: Number of samples to show around the peak.
        config: Optional SARConfig for axis scaling.
        figsize: Figure size.

    Returns:
        Figure with range cut and azimuth cut subplots.
    """
    magnitude = np.abs(image)
    if peak_idx is None:
        peak_idx = np.unravel_index(np.argmax(magnitude), magnitude.shape)

    az_idx, rg_idx = peak_idx
    peak_val = magnitude[az_idx, rg_idx]

    # Extract cuts
    rg_start = max(0, rg_idx - window)
    rg_end = min(image.shape[1], rg_idx + window)
    az_start = max(0, az_idx - window)
    az_end = min(image.shape[0], az_idx + window)

    range_cut = magnitude[az_idx, rg_start:rg_end]
    azimuth_cut = magnitude[az_start:az_end, rg_idx]

    # Normalize to peak
    range_cut_db = 20 * np.log10(range_cut / peak_val + 1e-20)
    azimuth_cut_db = 20 * np.log10(azimuth_cut / peak_val + 1e-20)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # Range cut
    if config is not None:
        rg_x = (np.arange(rg_start, rg_end) - rg_idx) * config.range_sample_spacing
        ax1.plot(rg_x, range_cut_db)
        ax1.set_xlabel("Range (m)")
    else:
        ax1.plot(np.arange(rg_start, rg_end) - rg_idx, range_cut_db)
        ax1.set_xlabel("Range (samples)")

    ax1.set_ylabel("Amplitude (dB)")
    ax1.set_title("Range Impulse Response")
    ax1.axhline(-3, color="r", linestyle="--", alpha=0.7, label="-3 dB")
    ax1.set_ylim([-50, 2])
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Azimuth cut
    if config is not None:
        az_x = (np.arange(az_start, az_end) - az_idx) * config.azimuth_sample_spacing
        ax2.plot(az_x, azimuth_cut_db)
        ax2.set_xlabel("Azimuth (m)")
    else:
        ax2.plot(np.arange(az_start, az_end) - az_idx, azimuth_cut_db)
        ax2.set_xlabel("Azimuth (samples)")

    ax2.set_ylabel("Amplitude (dB)")
    ax2.set_title("Azimuth Impulse Response")
    ax2.axhline(-3, color="r", linestyle="--", alpha=0.7, label="-3 dB")
    ax2.set_ylim([-50, 2])
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle("Point Target Impulse Response", fontsize=13, y=1.02)
    fig.tight_layout()
    return fig


def plot_2d_spectrum(
    data: np.ndarray,
    config=None,
    title: str = "2D Spectrum",
    db_range: float = 40.0,
    figsize: tuple = (10, 8),
) -> plt.Figure:
    """Plot the 2D frequency spectrum of the SAR data.

    Args:
        data: 2D complex array (azimuth x range).
        config: Optional SARConfig for frequency axis labels.
        title: Plot title.
        db_range: Dynamic range in dB.
        figsize: Figure size.

    Returns:
        Figure with 2D spectrum plot.
    """
    from scipy.fft import fft2, fftshift

    spectrum = fftshift(fft2(data))
    spectrum_db = to_db(spectrum, floor=-db_range)

    fig, ax = plt.subplots(figsize=figsize)

    if config is not None:
        num_az, num_rg = data.shape
        rg_freq = np.linspace(
            -config.sampling_rate / 2, config.sampling_rate / 2, num_rg
        ) / 1e6
        az_freq = np.linspace(-config.prf / 2, config.prf / 2, num_az)
        extent = [rg_freq[0], rg_freq[-1], az_freq[-1], az_freq[0]]
        im = ax.imshow(spectrum_db, cmap="viridis", aspect="auto", extent=extent,
                       vmin=-db_range, vmax=0)
        ax.set_xlabel("Range Frequency (MHz)")
        ax.set_ylabel("Doppler Frequency (Hz)")
    else:
        im = ax.imshow(spectrum_db, cmap="viridis", aspect="auto",
                       vmin=-db_range, vmax=0)
        ax.set_xlabel("Range Frequency Bin")
        ax.set_ylabel("Azimuth Frequency Bin")

    ax.set_title(title)
    plt.colorbar(im, ax=ax, label="Power (dB)")
    fig.tight_layout()
    return fig


def plot_processing_stages(result, figsize: tuple = (16, 12)) -> plt.Figure:
    """Plot all processing stages side by side.

    Shows raw data, range-compressed, RCMC, and focused images.

    Args:
        result: ProcessingResult from RangeDopplerProcessor.
        figsize: Figure size.

    Returns:
        Figure with 2x2 subplot grid.
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    stages = [
        (result.raw, "Raw Echo Data"),
        (result.range_compressed, "Range Compressed"),
        (result.rcmc_corrected, "After RCMC (Range-Doppler)"),
        (result.focused, "Focused Image"),
    ]

    for ax, (data, title) in zip(axes.flat, stages):
        db = to_db(data, floor=-40.0)
        im = ax.imshow(db, cmap="gray", aspect="auto", vmin=-40, vmax=0)
        ax.set_title(title)
        ax.set_xlabel("Range")
        ax.set_ylabel("Azimuth")
        plt.colorbar(im, ax=ax, label="dB")

    fig.suptitle("SAR Processing Pipeline Stages", fontsize=14, y=1.02)
    fig.tight_layout()
    return fig
