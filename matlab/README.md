# ADCToolbox (MATLAB)

[中文文档](README.zh-CN.md) | [Repository README](../README.md) | [Changelog](../CHANGELOG.md)

MATLAB implementation of ADCToolbox for ADC spectral analysis, time-domain error diagnostics, digital bit-weight calibration, and oversampling / CDAC analysis.

**Requirements:** MATLAB R2020a or later. Core routines use base MATLAB (built-in `'hann'`/`'rect'` windows); optional custom window handles use Signal Processing Toolbox, and `ntfperf` uses Control System Toolbox.

## Quick Start

```matlab
% Add matlab/src (and shortcuts) to your MATLAB path once
run('setupLib.m');

% 1. Single-tone spectrum analysis
[enob, sndr, sfdr, snr, thd] = plotspec(sig, Fs);

% 2. Foreground bit-weight calibration and residue check
[weight, offset, postcal] = wcalsin(bits, 'order', 5);
plotwgt(weight);
bitchk(bits, weight);
```

Run `help <function_name>` in MATLAB for full syntax, parameters, and worked examples for every function below.

## Function Reference

### Spectrum & Signal Characterization
| Function | Purpose |
|---|---|
| `plotspec` | FFT spectrum plot and ENOB / SNDR / SFDR / SNR / THD / NSD metrics |
| `plotphase` | Polar harmonic phase spectrum |
| `sinfit` | 4-parameter least-squares sine fit (`freq`, `mag`, `dc`, `phi`) |
| `findfreq` | Automatic normalized fundamental frequency estimation |
| `findbin` | Coherent-sampling bin calculator |
| `alias` | Nyquist-zone frequency aliasing calculator |

### Error Analysis & Linearity
| Function | Purpose |
|---|---|
| `tomdec` | Thompson harmonic / non-harmonic residual decomposition |
| `errsin` | Sine-wave error histogram by phase or value (AM/PM/noise diagnostics) |
| `inlsin` | Sine-wave histogram DNL / INL estimation |
| `adcpanel` | Multi-panel AOUT / DOUT diagnostic summary dashboard |
| `shortcut/errsinv` | Convenience wrapper calling `errsin(..., 'xaxis', 'value')` |

### Digital Calibration & Bit-Level Diagnostics
| Function | Purpose |
|---|---|
| `wcalsin` | Sine-wave foreground bit-weight calibration |
| `wcalrescale` | Rescale calibrated bit weights to nominal / target scale |
| `cdacwgt` | Analytical bit weights and total capacitance for segmented CDACs |
| `plotwgt` | Bit-weight radix plot and effective-resolution summary |
| `bitchk` | Sub-radix residue distribution and overflow root-cause check (`chkpos`) |
| `plotres` | Partial-sum bit-pair residual scatter plot |
| `shortcut/plotressin` | Run `wcalsin` and forward calibrated weights directly to `plotres` |
| `bitact` | Per-bit 1/0 switching activity check |
| `bitsweep` | Cumulative MSB-to-LSB ENOB sweep |

### Oversampling & Noise Shaping
| Function | Purpose |
|---|---|
| `ntfperf` | Theoretical in-band noise-suppression gain of a Delta-Sigma NTF |
| `perfosr` | Measured SNDR / SFDR / ENOB sweep versus OSR |
| `ifilter` | Ideal FFT brickwall passband filter |
| `noiseshape` | Behavioral noise-shaping quantizer helper |

## Directory Layout

- `src/` — Active MATLAB library functions (`src/shortcut/` holds convenience wrappers).
- `data_generation/` — Synthetic sinewave, SAR, and pipeline ADC dataset generators.
- `tests/` — Verification suites (`common`, `aout`, `dout`, `oversampling`); historical reference scripts live in `tests/legacy_ref/` (not added to user paths by `setupLib.m`).

## Running Tests

From the repository root (see [MATLAB_TESTS_OVERVIEW.md](MATLAB_TESTS_OVERVIEW.md) for options and exit codes):

```bash
python matlab/tests/run_matlab_tests.py all
```

Or inside MATLAB:

```matlab
cd matlab/tests
run_all
```
