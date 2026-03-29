"""SAR Image Processor — Range-Doppler Algorithm implementation."""

from .config import SARConfig, sentinel1_config
from .simulator import SARSimulator
from .range_compression import range_compress
from .rcmc import rcmc_sinc
from .azimuth_compression import azimuth_compress, estimate_doppler_centroid
from .pipeline import RangeDopplerProcessor
from .visualization import plot_sar_image, plot_impulse_response, plot_2d_spectrum

__all__ = [
    "SARConfig",
    "sentinel1_config",
    "SARSimulator",
    "range_compress",
    "rcmc_sinc",
    "azimuth_compress",
    "estimate_doppler_centroid",
    "RangeDopplerProcessor",
    "plot_sar_image",
    "plot_impulse_response",
    "plot_2d_spectrum",
]
