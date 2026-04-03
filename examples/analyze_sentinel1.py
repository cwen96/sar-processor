"""Demo: Analyze real Sentinel-1 SLC data.

Shows how to load Sentinel-1 SLC products, compute statistics,
apply multi-looking, and visualize the results.

To use this example, download a Sentinel-1 SLC product from:
  - Copernicus Data Space: https://dataspace.copernicus.eu/
  - ASF DAAC: https://search.asf.alaska.edu/

Extract the .SAFE directory and point this script to a measurement
GeoTIFF file (e.g., s1a-iw1-slc-vv-*.tiff).
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
import numpy as np
import matplotlib.pyplot as plt
from src.sentinel1 import Sentinel1SLC, compute_statistics, multilook
from src.visualization import to_db


def main():
    parser = argparse.ArgumentParser(
        description="Analyze Sentinel-1 SLC data"
    )
    parser.add_argument(
        "filepath",
        help="Path to Sentinel-1 SLC GeoTIFF file",
    )
    parser.add_argument(
        "--subset-size", type=int, default=2048,
        help="Size of subset to analyze (default: 2048)",
    )
    parser.add_argument(
        "--azimuth-looks", type=int, default=4,
        help="Number of azimuth looks for multi-looking (default: 4)",
    )
    parser.add_argument(
        "--range-looks", type=int, default=1,
        help="Number of range looks for multi-looking (default: 1)",
    )
    args = parser.parse_args()

    # Load data
    print(f"Loading: {args.filepath}")
    slc = Sentinel1SLC(args.filepath)
    print(slc.info())
    print()

    # Read a subset from the center
    row_start = max(0, slc.height // 2 - args.subset_size // 2)
    col_start = max(0, slc.width // 2 - args.subset_size // 2)
    height = min(args.subset_size, slc.height - row_start)
    width = min(args.subset_size, slc.width - col_start)

    print(f"Reading subset: rows [{row_start}:{row_start+height}], "
          f"cols [{col_start}:{col_start+width}]")
    data = slc.read(row_start, col_start, height, width)
    print(f"Data shape: {data.shape}, dtype: {data.dtype}")
    print()

    # Statistics
    stats = compute_statistics(data)
    print("Image Statistics:")
    for key, val in stats.items():
        print(f"  {key}: {val:.3f}")
    print()

    # Multi-look
    print(f"Applying multi-looking ({args.azimuth_looks} az x {args.range_looks} rg)...")
    ml_data = multilook(data, args.range_looks, args.azimuth_looks)
    ml_stats = compute_statistics(ml_data)
    print(f"Multi-looked shape: {ml_data.shape}")
    print(f"Multi-looked ENL: {ml_stats['equivalent_num_looks']:.2f}")
    print()

    # Plot results
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # SLC amplitude
    amp_db = to_db(data, floor=-30)
    axes[0, 0].imshow(amp_db, cmap="gray", aspect="auto", vmin=-30, vmax=0)
    axes[0, 0].set_title("SLC Amplitude")
    axes[0, 0].set_xlabel("Range")
    axes[0, 0].set_ylabel("Azimuth")

    # SLC phase
    axes[0, 1].imshow(np.angle(data), cmap="hsv", aspect="auto")
    axes[0, 1].set_title("SLC Phase")
    axes[0, 1].set_xlabel("Range")
    axes[0, 1].set_ylabel("Azimuth")

    # Multi-looked intensity
    ml_db = 10 * np.log10(ml_data + 1e-20)
    ml_db -= np.max(ml_db)
    axes[1, 0].imshow(ml_db, cmap="gray", aspect="auto", vmin=-30, vmax=0)
    axes[1, 0].set_title(
        f"Multi-looked ({args.azimuth_looks}x{args.range_looks})"
    )
    axes[1, 0].set_xlabel("Range")
    axes[1, 0].set_ylabel("Azimuth")

    # Histogram of amplitude
    amp = np.abs(data).flatten()
    amp = amp[amp > 0]
    axes[1, 1].hist(amp, bins=200, density=True, alpha=0.7, color="steelblue")
    axes[1, 1].set_title("Amplitude Distribution")
    axes[1, 1].set_xlabel("Amplitude")
    axes[1, 1].set_ylabel("Density")
    axes[1, 1].set_xlim([0, np.percentile(amp, 99)])

    # Overlay Rayleigh fit
    from scipy.stats import rayleigh
    x = np.linspace(0, np.percentile(amp, 99), 200)
    scale = np.sqrt(np.mean(amp**2) / 2)
    axes[1, 1].plot(x, rayleigh.pdf(x, scale=scale), "r-", linewidth=2,
                    label=f"Rayleigh fit (σ={scale:.1f})")
    axes[1, 1].legend()

    fig.suptitle(f"Sentinel-1 SLC Analysis", fontsize=14)
    fig.tight_layout()

    output_path = "sentinel1_analysis.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
