from setuptools import setup, find_packages

setup(
    name="sar-processor",
    version="0.1.0",
    description="Synthetic Aperture Radar image processor implementing the Range-Doppler Algorithm",
    author="Chris",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "matplotlib>=3.7.0",
        "rasterio>=1.3.0",
    ],
)
