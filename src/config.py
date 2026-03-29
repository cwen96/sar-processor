"""SAR system configuration and parameter definitions.

Stores all radar and platform parameters needed by the processing pipeline.
Parameters are grouped into radar, platform, and geometry categories.
"""

from dataclasses import dataclass, field
import numpy as np


SPEED_OF_LIGHT = 299_792_458.0  # m/s


@dataclass
class SARConfig:
    """Configuration for a SAR system.

    Attributes:
        name: Human-readable identifier for this configuration.

        # Radar parameters
        f_c: Carrier (center) frequency in Hz.
        bandwidth: Chirp bandwidth in Hz.
        pulse_duration: Chirp pulse duration in seconds.
        prf: Pulse repetition frequency in Hz.
        sampling_rate: Range sampling rate in Hz (ADC rate).

        # Platform parameters
        v_platform: Platform velocity in m/s.
        altitude: Platform altitude in meters above the surface.

        # Antenna parameters
        antenna_length: Physical antenna length in azimuth (meters).
        antenna_width: Physical antenna width in elevation (meters).

        # Geometry
        look_angle: Off-nadir look angle in degrees.
        squint_angle: Squint angle in degrees (0 for broadside).
    """

    name: str = "default"

    # Radar parameters
    f_c: float = 5.405e9          # 5.405 GHz C-band
    bandwidth: float = 56.5e6     # 56.5 MHz
    pulse_duration: float = 41.75e-6  # 41.75 us
    prf: float = 1700.0           # 1700 Hz
    sampling_rate: float = 64.35e6    # 64.35 MHz

    # Platform parameters
    v_platform: float = 7500.0    # m/s (LEO satellite ground velocity)
    altitude: float = 693_000.0   # 693 km

    # Antenna
    antenna_length: float = 12.3  # m (azimuth)
    antenna_width: float = 0.821  # m (elevation)

    # Geometry
    look_angle: float = 33.0      # degrees
    squint_angle: float = 0.0     # degrees (broadside)

    @property
    def wavelength(self) -> float:
        """Radar wavelength in meters."""
        return SPEED_OF_LIGHT / self.f_c

    @property
    def chirp_rate(self) -> float:
        """Linear FM chirp rate (Hz/s)."""
        return self.bandwidth / self.pulse_duration

    @property
    def slant_range_center(self) -> float:
        """Slant range to scene center (meters)."""
        return self.altitude / np.cos(np.radians(self.look_angle))

    @property
    def range_resolution(self) -> float:
        """Theoretical range resolution in slant range (meters)."""
        return SPEED_OF_LIGHT / (2.0 * self.bandwidth)

    @property
    def azimuth_resolution(self) -> float:
        """Theoretical azimuth resolution (meters).

        For stripmap SAR, best achievable is antenna_length / 2.
        """
        return self.antenna_length / 2.0

    @property
    def ground_range_resolution(self) -> float:
        """Range resolution projected onto ground plane (meters)."""
        return self.range_resolution / np.sin(np.radians(self.look_angle))

    @property
    def range_sample_spacing(self) -> float:
        """Spacing between range samples in meters."""
        return SPEED_OF_LIGHT / (2.0 * self.sampling_rate)

    @property
    def azimuth_sample_spacing(self) -> float:
        """Spacing between azimuth samples in meters."""
        return self.v_platform / self.prf

    @property
    def doppler_bandwidth(self) -> float:
        """Doppler bandwidth of the SAR signal (Hz).

        Determined by the antenna beamwidth in azimuth.
        """
        beamwidth_az = self.wavelength / self.antenna_length  # radians
        return 2.0 * self.v_platform * beamwidth_az / self.wavelength

    @property
    def synthetic_aperture_time(self) -> float:
        """Time to traverse the synthetic aperture (seconds)."""
        return self.wavelength * self.slant_range_center / (
            2.0 * self.v_platform * self.azimuth_resolution
        )

    @property
    def num_range_samples(self) -> int:
        """Number of range samples per pulse (based on pulse duration and sample rate)."""
        return int(np.ceil(self.pulse_duration * self.sampling_rate))

    def summary(self) -> str:
        """Print a formatted summary of key parameters and derived quantities."""
        lines = [
            f"SAR Configuration: {self.name}",
            f"{'='*50}",
            f"Carrier frequency:       {self.f_c/1e9:.3f} GHz",
            f"Wavelength:              {self.wavelength*100:.2f} cm",
            f"Bandwidth:               {self.bandwidth/1e6:.1f} MHz",
            f"Pulse duration:          {self.pulse_duration*1e6:.2f} us",
            f"Chirp rate:              {self.chirp_rate/1e12:.3f} THz/s",
            f"PRF:                     {self.prf:.0f} Hz",
            f"Sampling rate:           {self.sampling_rate/1e6:.2f} MHz",
            f"",
            f"Platform velocity:       {self.v_platform:.0f} m/s",
            f"Altitude:                {self.altitude/1e3:.1f} km",
            f"Slant range (center):    {self.slant_range_center/1e3:.1f} km",
            f"Look angle:              {self.look_angle:.1f} deg",
            f"",
            f"Antenna length (az):     {self.antenna_length:.2f} m",
            f"Range resolution:        {self.range_resolution:.2f} m",
            f"Ground range resolution: {self.ground_range_resolution:.2f} m",
            f"Azimuth resolution:      {self.azimuth_resolution:.2f} m",
            f"Doppler bandwidth:       {self.doppler_bandwidth:.1f} Hz",
            f"Synthetic aperture time: {self.synthetic_aperture_time:.3f} s",
        ]
        return "\n".join(lines)


def sentinel1_config(mode: str = "IW") -> SARConfig:
    """Return a SARConfig matching Sentinel-1 parameters.

    Args:
        mode: Sentinel-1 imaging mode. Currently supports 'IW' (Interferometric
              Wide Swath) and 'SM' (Stripmap).

    Returns:
        SARConfig with Sentinel-1 parameters.
    """
    if mode == "IW":
        return SARConfig(
            name="Sentinel-1 IW",
            f_c=5.405e9,
            bandwidth=56.5e6,
            pulse_duration=41.75e-6,
            prf=1717.0,
            sampling_rate=64.35e6,
            v_platform=7500.0,
            altitude=693_000.0,
            antenna_length=12.3,
            antenna_width=0.821,
            look_angle=33.0,
            squint_angle=0.0,
        )
    elif mode == "SM":
        return SARConfig(
            name="Sentinel-1 Stripmap",
            f_c=5.405e9,
            bandwidth=42.79e6,
            pulse_duration=52.4e-6,
            prf=1920.0,
            sampling_rate=56.59e6,
            v_platform=7500.0,
            altitude=693_000.0,
            antenna_length=12.3,
            antenna_width=0.821,
            look_angle=29.1,
            squint_angle=0.0,
        )
    else:
        raise ValueError(f"Unknown Sentinel-1 mode: {mode}. Use 'IW' or 'SM'.")
