# ADCToolbox

A Python toolbox for ADC characterization, digital calibration, behavioral
modeling, and multi-dimensional error diagnostics.

## Capabilities

- **Spectrum Analysis**: Single-tone and polar FFT metrics (`ENOB`, `SNDR`, `SNR`, `SFDR`, `THD`, `NSD`, noise floor), eight windows, averaging, OSR, and `cutoff_freq` passband noise estimation (via `compute_spectrum` / `analyze_spectrum_polar`).
- **Analog Error Diagnostics**: IEEE 1057 4-parameter sine fitting, harmonic decomposition, phase/value residual binning, error PDF, autocorrelation, envelope spectrum, phase plane, static nonlinearity, and sine/ramp INL/DNL.
- **Digital & Oversampled Calibration**: Foreground sine bit-weight calibration (`calibrate_weight_sine`, including `osr > 1` with `filter_stopband_db` and in-band conditioning diagnostics), zero-reference histogram INL-LUT calibration (`fit_inl_lut`, `apply_inl_lut`), blind Split-ADC background bit-weight calibration (`SplitADCCalibrator`, `calibrate_weight_split_adc`), polynomial/MLP foreground correction, dither/HDC trackers, bit activity, overflow, weight radix, and ENOB sweeps.
- **Behavioral Models, DEM & Signal Generation**: Vectorized binary/redundant SAR model with Pelgrom unit-cap mismatch (`sar_convert`, `sar_apply_cap_mismatch`), multi-bit DAC DEM / DWA mismatch shaping (`dem_select`, `dwa_select`, `dac_mismatch_output`), impairment signal generator, foreground and background time-interleaved ADC calibration (`calibrate_foreground`, `TIBackgroundCalibrator`, `estimate_skew_msd`, `estimate_skew_direction_mad`), and oversampling helpers (`ifilter`, `perfosr`, `ntfperf`).

## Installation

```bash
pip install adctoolbox
```

Optional Numba acceleration for the fixed-point HDC tracker:

```bash
pip install "adctoolbox[accel]"
```

## Quick Start

```python
import numpy as np
from adctoolbox import analyze_spectrum, find_coherent_frequency

fs, n_fft = 800e6, 2**13
fin, _ = find_coherent_frequency(fs=fs, fin_target=80e6, n_fft=n_fft)
t = np.arange(n_fft) / fs
signal = 0.49 * np.sin(2 * np.pi * fin * t) + np.random.default_rng(0).normal(0, 100e-6, n_fft)

result = analyze_spectrum(signal, fs=fs, max_scale_range=(-0.5, 0.5))
print(f"ENOB: {result['enob']:.2f} bits, SNDR: {result['sndr_dbc']:.2f} dBc")
```

## Examples & Codex Skill

Copy all runnable examples (spectrum, signal generation, analog/digital debug,
toolset dashboards, conversions, time-interleaving, oversampling, dither/HDC,
and supervised foreground calibration) into your workspace:

```bash
adctoolbox-get-examples
cd adctoolbox_examples
python 02_spectrum/exp_s01_analyze_spectrum_simplest.py
```

Install the bundled Codex user-guide skill into an explicit destination:

```bash
adctoolbox-install-skill --dest ~/.codex/skills
```

## Links

- Interactive Illustrations: https://circuits-and-systems.tokenzhang.com/
- GitHub: https://github.com/Arcadia-1/ADCToolbox
- Changelog: https://github.com/Arcadia-1/ADCToolbox/blob/main/CHANGELOG.md
- PyPI: https://pypi.org/project/adctoolbox/

## Citation & License

MIT License.

```bibtex
@software{adctoolbox2025,
  author = {Zhang, Zhishuai and Lu, Jie},
  title = {ADCToolbox: Comprehensive ADC Characterization and Analysis Toolkit},
  year = {2025},
  url = {https://github.com/Arcadia-1/ADCToolbox}
}
```
