# Range-Doppler Algorithm — Technical Overview

## Introduction

The Range-Doppler Algorithm (RDA) is the most widely used SAR focusing algorithm due to its computational efficiency and conceptual clarity. It processes raw SAR echo data through a sequence of 1D operations to produce a focused 2D image.

This document describes the algorithm as implemented in this project, following the formulation in Cumming & Wong (2005).

## Signal Model

A SAR system transmits linear FM (chirp) pulses at a rate PRF as the platform moves along the flight path. For a point target at closest-approach range R₀ and azimuth position x_t, the received signal is:

```
s(τ, η) = σ · rect((τ - 2R(η)/c) / T_p) · exp(jπK_r(τ - 2R(η)/c)²) · exp(-j4πR(η)/λ)
```

where:
- τ is fast time (range)
- η is slow time (azimuth)
- R(η) = √(R₀² + v²(η - η_c)²) is the instantaneous slant range
- K_r = B/T_p is the chirp rate
- σ is the target reflectivity

## Processing Steps

### 1. Range Compression

Each range line is compressed independently by convolving with the matched filter — the conjugate of the transmitted chirp:

```
s_rc(τ, η) = IFFT{ FFT{s(τ,η)} · conj(FFT{s_ref(τ)}) }
```

This collapses the dispersed chirp energy into a sinc-like peak at the target's range position.

**Implementation notes:**
- Performed in frequency domain for efficiency
- Optional window (Hamming, Hanning) applied for sidelobe control
- Processing gain = time-bandwidth product (BT_p)

### 2. Azimuth FFT

Transform the range-compressed data along azimuth to reach the range-Doppler domain:

```
S_rc(τ, f_η) = FFT_azimuth{ s_rc(τ, η) }
```

In this domain, each target's energy lies along a curved trajectory in range vs. Doppler frequency — the range cell migration curve.

### 3. Range Cell Migration Correction (RCMC)

The range migration for a target is:

```
ΔR(f_η) = R₀(1/D(f_η) - 1)
```

where D(f_η) = √(1 - (λf_η / 2v)²)

This migration is corrected by shifting each Doppler bin's range profile by the appropriate amount using sinc interpolation:

```
S_corrected(τ, f_η) = interp{S_rc(τ + 2ΔR(f_η)/c, f_η)}
```

### 4. Azimuth Compression

Apply matched filtering along Doppler frequency. The azimuth FM rate is:

```
K_a = -2v² / (λR₀)
```

The matched filter in the Doppler domain is:

```
H_az(f_η) = exp(jπf_η² / K_a)
```

The focused image is obtained by:

```
s_focused(τ, η) = IFFT_azimuth{ S_corrected(τ, f_η) · conj(H_az(f_η)) }
```

## Resolution

The theoretical resolution limits for stripmap SAR are:

- **Range resolution:** δ_r = c / (2B)
- **Azimuth resolution:** δ_a = L / 2 (antenna length / 2)

These are achieved when the full bandwidth and Doppler bandwidth are processed without windowing. Window functions improve sidelobe levels at the cost of ~30-50% resolution broadening.

## Computational Complexity

The RDA is efficient because it decouples range and azimuth processing:
- Range compression: O(N_r · log(N_r)) per azimuth line
- Azimuth FFT: O(N_a · log(N_a)) per range bin
- RCMC: O(N_a · N_r · K) where K is the interpolation kernel size
- Azimuth compression: O(N_a · log(N_a)) per range bin

Total: approximately O(N_a · N_r · log(max(N_a, N_r)))

## Limitations

The RDA assumes:
1. Constant velocity (no acceleration or attitude variations)
2. Range-invariant RCMC (only exact for one reference range)
3. Linear range cell migration (higher-order terms neglected for large squint)

For wide-swath or high-squint geometries, more advanced algorithms (Chirp Scaling, ω-k) provide better accuracy.

## References

1. Cumming, I.G. and Wong, F.H., *Digital Processing of Synthetic Aperture Radar Data*, Artech House, 2005.
2. Soumekh, M., *Synthetic Aperture Radar Signal Processing*, Wiley, 1999.
3. Curlander, J.C. and McDonough, R.N., *Synthetic Aperture Radar: Systems and Signal Processing*, Wiley, 1991.
