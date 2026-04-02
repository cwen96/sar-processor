"""Demo: SAR parametric trade studies.

Generates analysis plots showing how key SAR performance parameters
vary with system design choices. These are the kinds of trade-off
analyses performed during SAR mission design.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt
from src.config import SARConfig, SPEED_OF_LIGHT


def range_resolution_vs_bandwidth():
    """Plot range resolution as a function of chirp bandwidth."""
    bandwidths = np.linspace(5e6, 200e6, 100)
    resolutions = SPEED_OF_LIGHT / (2.0 * bandwidths)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(bandwidths / 1e6, resolutions, "b-", linewidth=2)

    # Mark some real systems
    systems = {
        "Sentinel-1 SM": (42.79e6, SPEED_OF_LIGHT / (2 * 42.79e6)),
        "Sentinel-1 IW": (56.5e6, SPEED_OF_LIGHT / (2 * 56.5e6)),
        "TerraSAR-X HR": (150e6, SPEED_OF_LIGHT / (2 * 150e6)),
        "RADARSAT-2 UF": (100e6, SPEED_OF_LIGHT / (2 * 100e6)),
    }
    for name, (bw, res) in systems.items():
        ax.plot(bw / 1e6, res, "ro", markersize=8)
        ax.annotate(name, (bw / 1e6, res), textcoords="offset points",
                    xytext=(10, 5), fontsize=9)

    ax.set_xlabel("Chirp Bandwidth (MHz)")
    ax.set_ylabel("Slant Range Resolution (m)")
    ax.set_title("Range Resolution vs. Chirp Bandwidth")
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 210])
    fig.tight_layout()
    return fig


def azimuth_resolution_vs_antenna():
    """Plot azimuth resolution as a function of antenna length."""
    antenna_lengths = np.linspace(1, 20, 100)
    resolutions = antenna_lengths / 2.0

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(antenna_lengths, resolutions, "b-", linewidth=2)

    systems = {
        "Sentinel-1": (12.3, 12.3 / 2),
        "TerraSAR-X": (4.8, 4.8 / 2),
        "RADARSAT-2": (15.0, 15.0 / 2),
        "ALOS-2 PALSAR": (9.9, 9.9 / 2),
    }
    for name, (L, res) in systems.items():
        ax.plot(L, res, "ro", markersize=8)
        ax.annotate(name, (L, res), textcoords="offset points",
                    xytext=(10, 5), fontsize=9)

    ax.set_xlabel("Antenna Length (m)")
    ax.set_ylabel("Azimuth Resolution (m)")
    ax.set_title("Azimuth Resolution vs. Antenna Length (Stripmap)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def prf_ambiguity_diagram():
    """Plot the PRF ambiguity diagram (timing diagram).

    Shows the constraints on PRF from range and azimuth ambiguities,
    nadir returns, and transmit eclipsing.
    """
    config = SARConfig(name="Design Study")

    look_angles = np.linspace(20, 50, 200)
    look_angles_rad = np.radians(look_angles)

    fig, ax = plt.subplots(figsize=(10, 7))

    # Minimum PRF from azimuth ambiguity (Nyquist on Doppler)
    beamwidth_az = config.wavelength / config.antenna_length
    doppler_bw = 2.0 * config.v_platform * np.sin(beamwidth_az / 2) / config.wavelength
    prf_min_az = 1.2 * doppler_bw * np.ones_like(look_angles)  # 20% oversampling

    ax.fill_between(look_angles, 0, prf_min_az, alpha=0.2, color="red",
                    label="Azimuth ambiguity zone")
    ax.plot(look_angles, prf_min_az, "r--", linewidth=1.5)

    # Maximum PRF from range ambiguity
    slant_ranges = config.altitude / np.cos(look_angles_rad)
    swath_width = 100e3  # 100 km swath
    near_range = slant_ranges - swath_width / (2 * np.sin(look_angles_rad))
    far_range = slant_ranges + swath_width / (2 * np.sin(look_angles_rad))

    prf_max_range = SPEED_OF_LIGHT / (2.0 * (far_range - near_range + 50e3))

    ax.fill_between(look_angles, prf_max_range, 5000, alpha=0.2, color="blue",
                    label="Range ambiguity zone")
    ax.plot(look_angles, prf_max_range, "b--", linewidth=1.5)

    # Nadir return interference bands
    for n in range(3, 8):
        prf_nadir = SPEED_OF_LIGHT / (2.0 * config.altitude / n)
        prf_nadir_upper = prf_nadir * 1.02
        prf_nadir_lower = prf_nadir * 0.98
        if 500 < prf_nadir < 5000:
            ax.axhspan(prf_nadir_lower, prf_nadir_upper, alpha=0.15,
                       color="green")
            ax.text(51, prf_nadir, f"Nadir n={n}", fontsize=8,
                    color="green", va="center")

    ax.set_xlabel("Look Angle (degrees)")
    ax.set_ylabel("PRF (Hz)")
    ax.set_title("PRF Ambiguity Diagram — SAR Timing Constraints")
    ax.set_ylim([500, 4500])
    ax.set_xlim([20, 50])
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def snr_vs_range():
    """Plot SNR as a function of slant range for different bandwidths."""
    config = SARConfig(name="SNR Study")

    ranges = np.linspace(600e3, 1200e3, 200)

    # SAR radar equation (simplified):
    # SNR = (Pt * G^2 * lambda^2 * sigma0 * delta_r * delta_az) /
    #       ((4*pi)^3 * R^3 * sin(theta) * k * T * Bn * F * L)

    Pt = 5000.0        # Peak transmit power (W)
    G = 10**(34/10)    # Antenna gain (linear)
    sigma0 = 10**(-15/10)  # sigma-nought (-15 dB)
    k_boltz = 1.38e-23
    T = 290.0           # System temperature (K)
    F = 10**(3/10)      # Noise figure (3 dB)
    L = 10**(3/10)      # System losses (3 dB)
    theta = np.radians(33)

    bandwidths = [20e6, 50e6, 100e6, 150e6]

    fig, ax = plt.subplots(figsize=(9, 6))

    for bw in bandwidths:
        delta_r = SPEED_OF_LIGHT / (2 * bw)
        delta_az = config.antenna_length / 2.0
        Bn = bw  # Noise bandwidth ~ signal bandwidth

        snr = (Pt * G**2 * config.wavelength**2 * sigma0 * delta_r * delta_az) / (
            (4 * np.pi)**3 * ranges**3 * np.sin(theta) * k_boltz * T * Bn * F * L
        )
        snr_db = 10 * np.log10(snr)

        ax.plot(ranges / 1e3, snr_db, linewidth=2,
                label=f"BW = {bw/1e6:.0f} MHz (δr = {delta_r:.1f} m)")

    ax.set_xlabel("Slant Range (km)")
    ax.set_ylabel("SNR (dB)")
    ax.set_title("Single-Look SNR vs. Slant Range")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axhline(10, color="k", linestyle=":", alpha=0.5, label="10 dB threshold")
    fig.tight_layout()
    return fig


def nesz_vs_look_angle():
    """Plot Noise Equivalent Sigma Zero (NESZ) vs look angle."""
    config = SARConfig(name="NESZ Study")

    look_angles = np.linspace(20, 50, 200)
    look_rad = np.radians(look_angles)

    Pt = 5000.0
    G = 10**(34/10)
    k_boltz = 1.38e-23
    T = 290.0
    F = 10**(3/10)
    L = 10**(3/10)
    duty_cycle = config.pulse_duration * config.prf

    ranges = config.altitude / np.cos(look_rad)
    delta_r = config.range_resolution
    delta_az = config.azimuth_resolution

    # NESZ = ((4*pi)^3 * R^3 * sin(theta) * k*T*F*L) /
    #        (Pt * G^2 * lambda^2 * delta_r * delta_az * duty_cycle * N_az)
    N_az = config.prf * config.synthetic_aperture_time

    nesz = ((4 * np.pi)**3 * ranges**3 * np.sin(look_rad) * k_boltz * T * F * L) / (
        Pt * G**2 * config.wavelength**2 * delta_r * delta_az * duty_cycle * N_az
    )
    nesz_db = 10 * np.log10(nesz)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(look_angles, nesz_db, "b-", linewidth=2)
    ax.set_xlabel("Look Angle (degrees)")
    ax.set_ylabel("NESZ (dB)")
    ax.set_title("Noise Equivalent Sigma Zero vs. Look Angle")
    ax.grid(True, alpha=0.3)

    # Mark typical requirement
    ax.axhline(-22, color="r", linestyle="--", alpha=0.7, label="Typical requirement (-22 dB)")
    ax.legend()
    fig.tight_layout()
    return fig


def main():
    print("Generating SAR trade study plots...\n")

    os.makedirs("trade_study_output", exist_ok=True)

    studies = [
        ("Range Resolution vs Bandwidth", range_resolution_vs_bandwidth,
         "trade_study_output/range_resolution.png"),
        ("Azimuth Resolution vs Antenna", azimuth_resolution_vs_antenna,
         "trade_study_output/azimuth_resolution.png"),
        ("PRF Ambiguity Diagram", prf_ambiguity_diagram,
         "trade_study_output/prf_ambiguity.png"),
        ("SNR vs Range", snr_vs_range,
         "trade_study_output/snr_vs_range.png"),
        ("NESZ vs Look Angle", nesz_vs_look_angle,
         "trade_study_output/nesz_vs_look_angle.png"),
    ]

    for name, func, path in studies:
        print(f"  {name}...")
        fig = func()
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"    Saved: {path}")

    print("\nAll trade studies complete!")


if __name__ == "__main__":
    main()
