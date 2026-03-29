"""SAR raw echo data simulator.

Generates synthetic SAR raw data for point-target scenes. Models the transmitted
chirp signal, two-way propagation delay, and Doppler modulation from platform
motion. The output is a 2D complex array (azimuth x range) representing the
raw received echoes before any focusing.
"""

import numpy as np
from .config import SARConfig, SPEED_OF_LIGHT


class SARSimulator:
    """Simulates SAR raw echo data for a scene of point targets.

    The simulator generates the 2D raw data matrix by computing, for each
    azimuth position, the superposition of chirp echoes from all targets
    with appropriate time delay and Doppler phase.

    Args:
        config: SAR system configuration.
        num_range_samples: Number of range samples per echo. Defaults to 2048.
        num_azimuth_samples: Number of azimuth pulses. Defaults to 2048.
        range_swath: Swath width in slant range (meters). If None, computed
                     from num_range_samples and sampling rate.
    """

    def __init__(
        self,
        config: SARConfig,
        num_range_samples: int = 2048,
        num_azimuth_samples: int = 2048,
        range_swath: float | None = None,
    ):
        self.config = config
        self.num_range = num_range_samples
        self.num_azimuth = num_azimuth_samples

        # Compute swath extent
        if range_swath is not None:
            self.range_swath = range_swath
        else:
            self.range_swath = self.num_range * config.range_sample_spacing

        # Time axes
        self.fast_time = np.arange(self.num_range) / config.sampling_rate
        self.slow_time = np.arange(self.num_azimuth) / config.prf

        # Range axis: slant range values for each range sample
        r0 = config.slant_range_center - self.range_swath / 2.0
        self.range_axis = r0 + self.fast_time * SPEED_OF_LIGHT / 2.0

        # Azimuth axis: along-track positions
        self.azimuth_axis = (
            self.slow_time - self.slow_time[self.num_azimuth // 2]
        ) * config.v_platform

    def generate_chirp(self) -> np.ndarray:
        """Generate the transmitted LFM (Linear Frequency Modulated) chirp.

        Returns:
            1D complex array of the chirp signal sampled at the system
            sampling rate.
        """
        cfg = self.config
        n_chirp = int(np.ceil(cfg.pulse_duration * cfg.sampling_rate))
        t = np.arange(n_chirp) / cfg.sampling_rate - cfg.pulse_duration / 2.0

        # LFM chirp: s(t) = exp(j*pi*Kr*t^2)
        chirp = np.exp(1j * np.pi * cfg.chirp_rate * t**2)
        return chirp

    def create_point_targets(
        self,
        positions: list[tuple[float, float]],
        amplitudes: list[float] | None = None,
    ) -> list[dict]:
        """Define a scene of point targets.

        Args:
            positions: List of (range_offset, azimuth_offset) tuples in meters,
                       relative to scene center.
            amplitudes: Optional list of complex amplitudes. Defaults to 1.0
                       for all targets.

        Returns:
            List of target dictionaries with keys 'range', 'azimuth', 'amplitude'.
        """
        if amplitudes is None:
            amplitudes = [1.0] * len(positions)

        targets = []
        for (r_off, az_off), amp in zip(positions, amplitudes):
            targets.append({
                "range": self.config.slant_range_center + r_off,
                "azimuth": az_off,
                "amplitude": amp,
            })
        return targets

    def simulate(self, targets: list[dict], noise_level: float = 0.0) -> np.ndarray:
        """Generate raw SAR echo data for the given targets.

        For each azimuth pulse and each target, computes:
        - Instantaneous slant range R(eta) = sqrt(R0^2 + (v*eta - x_t)^2)
        - Two-way delay tau = 2*R(eta)/c
        - Received chirp with delay and Doppler phase

        Args:
            targets: List of target dicts from create_point_targets().
            noise_level: Standard deviation of additive complex Gaussian noise.
                        0.0 means no noise.

        Returns:
            2D complex array of shape (num_azimuth, num_range) containing
            the raw echo data.
        """
        cfg = self.config
        raw_data = np.zeros((self.num_azimuth, self.num_range), dtype=np.complex128)

        for target in targets:
            r0 = target["range"]
            x_t = target["azimuth"]
            amp = target["amplitude"]

            for i, eta in enumerate(self.slow_time):
                # Instantaneous slant range (hyperbolic)
                x_platform = (eta - self.slow_time[self.num_azimuth // 2]) * cfg.v_platform
                R_inst = np.sqrt(r0**2 + (x_platform - x_t)**2)

                # Two-way delay
                tau_delay = 2.0 * R_inst / SPEED_OF_LIGHT

                # Received signal: chirp centered at the two-way delay
                # In fast time, the echo from this target arrives at tau_delay
                tau = self.fast_time + 2.0 * self.range_axis[0] / SPEED_OF_LIGHT
                dt = tau - tau_delay

                # Only include samples within the chirp duration
                mask = np.abs(dt) <= cfg.pulse_duration / 2.0

                if np.any(mask):
                    # Chirp echo with range phase
                    echo = np.zeros(self.num_range, dtype=np.complex128)
                    echo[mask] = amp * np.exp(
                        1j * np.pi * cfg.chirp_rate * dt[mask]**2
                    )

                    # Doppler phase from two-way path
                    doppler_phase = np.exp(
                        -1j * 4.0 * np.pi * R_inst / cfg.wavelength
                    )
                    echo *= doppler_phase

                    raw_data[i, :] += echo

        # Add noise if requested
        if noise_level > 0:
            noise = noise_level * (
                np.random.randn(self.num_azimuth, self.num_range)
                + 1j * np.random.randn(self.num_azimuth, self.num_range)
            ) / np.sqrt(2)
            raw_data += noise

        return raw_data

    def simulate_distributed(
        self,
        num_scatterers: int = 5000,
        extent_range: float = 2000.0,
        extent_azimuth: float = 2000.0,
        noise_level: float = 0.01,
        rng_seed: int | None = None,
    ) -> np.ndarray:
        """Generate raw data for a distributed (clutter-like) scene.

        Creates randomly placed scatterers with Rayleigh-distributed amplitudes
        to simulate a natural scene. Useful for testing the full pipeline on
        realistic-looking data.

        Args:
            num_scatterers: Number of random point scatterers.
            extent_range: Range extent of the scatterer field (meters).
            extent_azimuth: Azimuth extent of the scatterer field (meters).
            noise_level: Additive noise level.
            rng_seed: Random seed for reproducibility.

        Returns:
            2D complex raw data array.
        """
        rng = np.random.default_rng(rng_seed)

        r_offsets = rng.uniform(-extent_range / 2, extent_range / 2, num_scatterers)
        az_offsets = rng.uniform(-extent_azimuth / 2, extent_azimuth / 2, num_scatterers)
        amplitudes = rng.rayleigh(scale=1.0, size=num_scatterers)

        positions = list(zip(r_offsets, az_offsets))
        targets = self.create_point_targets(positions, amplitudes.tolist())

        return self.simulate(targets, noise_level=noise_level)
