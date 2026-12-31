# ADCToolbox

[![CI](https://github.com/Arcadia-1/ADCToolbox/actions/workflows/ci.yml/badge.svg)](https://github.com/Arcadia-1/ADCToolbox/actions/workflows/ci.yml)
[![Interactive Classroom](https://img.shields.io/badge/Interactive-Classroom-2e7d32)](https://circuits-and-systems.tokenzhang.com/)
[![PyPI version](https://badge.fury.io/py/adctoolbox.svg)](https://badge.fury.io/py/adctoolbox)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/adctoolbox?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/adctoolbox)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **ADC characterization, digital calibration, behavioral modeling, and multi-dimensional error diagnostics for Python and MATLAB.**

<div align="center">
  <img src="docs/images/exp_t02_dashboard_10_RA_Dynamic_Gain.png" alt="ADCToolbox Dashboard" width="100%">
</div>

## Capabilities

- **Spectrum Analysis**: Single-tone and polar FFT analysis (`ENOB`, `SNDR`, `SNR`, `SFDR`, `THD`, `NSD`, noise floor), eight windows, coherent & power averaging, OSR, and high-pass `cutoff_freq` passband noise estimation (via `compute_spectrum` / `analyze_spectrum_polar`).
- **Analog Error Diagnostics**: 4-parameter IEEE 1057 sine fitting, harmonic decomposition (time & polar), phase/value residual binning, error PDF, autocorrelation, envelope spectrum, phase plane, static nonlinearity fitting, and sine/ramp INL & DNL.
- **Digital Calibration & Diagnostics**: Foreground sine bit-weight calibration (`calibrate_weight_sine`, including oversampled `osr > 1` with configurable `filter_stopband_db` and in-band conditioning diagnostics), zero-reference histogram INL-LUT calibration (`fit_inl_lut` / `apply_inl_lut`), blind Split-ADC background bit-weight calibration (`SplitADCCalibrator` / `calibrate_weight_split_adc`), supervised polynomial/MLP foreground calibration, dither/HDC trackers, bit activity, overflow, weight radix, and ENOB sweeps.
- **Behavioral Models, DEM & Signal Generation**: Vectorized binary/redundant SAR forward model with Pelgrom unit-cap mismatch (`sar_convert`, `sar_apply_cap_mismatch`), multi-bit DAC DEM / DWA mismatch shaping (`dem_select`, `dwa_select`, `dac_mismatch_output`), impairment signal generator (noise, jitter, settling, memory, nonlinearity, interference), foreground and background time-interleaved ADC calibration (`calibrate_foreground`, `TIBackgroundCalibrator`, `estimate_skew_msd`, `estimate_skew_direction_mad`), and oversampling (`ifilter`, `perfosr`, `ntfperf`).

## Installation

```bash
pip install adctoolbox
```

Requires Python >= 3.10 (`numpy`, `scipy`, `matplotlib`). Install `pip install "adctoolbox[accel]"` for optional Numba acceleration of the HDC tracker. For MATLAB, see [`matlab/README.md`](matlab/README.md).

## Quick Start

```python
import numpy as np
from adctoolbox import analyze_spectrum, find_coherent_frequency

fs, n_fft = 800e6, 2**13
fin, _ = find_coherent_frequency(fs=fs, fin_target=80e6, n_fft=n_fft)
t = np.arange(n_fft) / fs
signal = 0.49 * np.sin(2 * np.pi * fin * t) + np.random.default_rng(0).normal(0, 100e-6, n_fft)

res = analyze_spectrum(signal, fs=fs, max_scale_range=(-0.5, 0.5), create_plot=True)
print(f"ENOB: {res['enob']:.2f} bits, SNDR: {res['sndr_dbc']:.2f} dBc")
```

Copy all runnable example scripts into your workspace:

```bash
adctoolbox-get-examples
cd adctoolbox_examples
python 02_spectrum/exp_s01_analyze_spectrum_simplest.py
```

## Common Recipes

<details>
<summary><b>Analog Error & INL/DNL Diagnostics</b></summary>

```python
from adctoolbox import (
    fit_sine_4param,
    analyze_decomposition_time,
    analyze_error_pdf,
    analyze_error_by_phase,
    analyze_inl_from_sine,
)

fit = fit_sine_4param(signal)
decomp = analyze_decomposition_time(signal, harmonic=5, create_plot=False)
pdf = analyze_error_pdf(signal, resolution=12, create_plot=False)
phase = analyze_error_by_phase(signal, create_plot=False)
inl = analyze_inl_from_sine(signal, num_bits=12, create_plot=False)
# Pass create_plot=True (with an optional ax/axes) on any individual call to plot.
```
</details>

<details>
<summary><b>Digital & Oversampled Bit-Weight Calibration</b></summary>

```python
from adctoolbox import calibrate_weight_sine, analyze_spectrum

# Nyquist ADC: bits has shape (N, B) of {0, 1}; freq is normalized Fin / Fs (omit for auto)
cal = calibrate_weight_sine(bits, freq=fin / fs, harmonic_order=5)

# Oversampled / DSM ADC: pass osr > 1 (and filter_stopband_db=140 for high-order NTFs)
cal_osr = calibrate_weight_sine(bits, osr=16, filter_stopband_db=140)
metrics = analyze_spectrum(cal_osr["calibrated_signal"][0], fs=fs, osr=16, create_plot=False)
```
</details>

<details>
<summary><b>SAR Behavioral Modeling</b></summary>

```python
import numpy as np
from adctoolbox import sar_ideal_weights, sar_apply_cap_mismatch, sar_convert, sar_reconstruct

rng = np.random.default_rng(0)
w_nom = sar_ideal_weights(12, redundant_bit=4)
w_act = sar_apply_cap_mismatch(w_nom, sigma=0.02, rng=rng)
codes = sar_convert(vin, w_act, quant_range=(0.0, 1.0))
aout = sar_reconstruct(codes, w_nom, quant_range=(0.0, 1.0))
```
</details>

## Bundled Codex Skill

ADCToolbox ships a user-facing Codex skill for API routing and workflows:

```bash
adctoolbox-install-skill --dest ~/.codex/skills
```

## Resources

- **Interactive Illustrations**: https://circuits-and-systems.tokenzhang.com/ — browser-native lessons porting ADCToolbox models
- **Runnable Examples & Guides**: [`python/src/adctoolbox/examples/README.md`](python/src/adctoolbox/examples/README.md) (including `10_oversampling/`, `11_calibration/`, and `12_foreground/`)
- **Changelog**: [`CHANGELOG.md`](CHANGELOG.md)
- **MATLAB Toolbox**: [`matlab/README.md`](matlab/README.md)

## Citation

```bibtex
@software{adctoolbox2025,
  author = {Zhang, Zhishuai and Lu, Jie},
  title = {ADCToolbox: Comprehensive ADC Characterization and Analysis Toolkit},
  year = {2025},
  url = {https://github.com/Arcadia-1/ADCToolbox}
}
```

## License

MIT License — Zhishuai Zhang & Lu Jie.
