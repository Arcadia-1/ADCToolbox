# ADCToolbox API Quick Reference

Use this file for import routing and return-shape reminders. If you need a
runnable pattern, open `example-map.md` instead.

## Basic

Spectrum / coherent-sampling / SAR-weight-cal / synthetic-stim /
buffer-validation tier — what `SKILL.md` builds the basic workflow on.

### Flat Imports

```python
from adctoolbox import (
    analyze_spectrum,
    analyze_spectrum_polar,
    sweep_performance_vs_osr,
    find_coherent_frequency,
    fit_sine_4param,
    calibrate_weight_sine,
)
```

### Submodule Imports

```python
from adctoolbox.siggen import ADC_Signal_Generator
from adctoolbox.calibration import calibrate_weight_sine_lite, scale_calibration_output
from adctoolbox.fundamentals import validate_aout_data, validate_dout_data
from adctoolbox.spectrum import compute_spectrum, quick_sndr, analyze_spectrum_virtuoso
```

### Default Entry Points

- Dynamic FFT metrics:
  `analyze_spectrum`, `analyze_spectrum_polar`, `compute_spectrum`
- Digital calibration:
  `calibrate_weight_sine`, `calibrate_weight_sine_lite`,
  `scale_calibration_output`
- Synthetic signals:
  `ADC_Signal_Generator`
- Pre-flight checks / coherent setup:
  `validate_aout_data`, `validate_dout_data`, `find_coherent_frequency`,
  `fit_sine_4param`

## Dither calibration

Public imports: `from adctoolbox import DitherGainTracker, DitherHDCTracker`
and `from adctoolbox.calibration import apply_dither_gain` (all three also live
in `adctoolbox.calibration`).

- Gain-only: construct with the stage's facts, `DitherGainTracker(
  probe_amplitude=..., initial_gain=..., backend_bits=..., gain_bounds=(lo, hi))`;
  `gain_bounds` must contain the true gain. Per block,
  `tracker.process(coarse, backend, pn, backend_code)` corrects with the active
  gain, then updates; `learn=False` freezes. PN is in {-1, 0, 1}, its known
  amplitude is referred to the residue input, and backend codes supply the
  rail guard.
- Three-PN HDC: `tracker.process(backend, pn_signs, stage_code, selection,
  backend_rails, learn=True)["calibrated_signal"]`. Backend is normalized to
  [-1, 1]; signs have shape (N, 3); signed stage codes are {-1, 0, 1}; rails
  are Boolean. This model has nominal gain 2. `selection` must be balanced
  random DAC role tags; for a stage without role swapping construct
  `DitherHDCTracker(estimate_dac_mismatch=False)` and pass `selection=None`.
  Defaults are floating arithmetic and 2^24-sample windows; each update uses
  one window, so shorter windows are noisier. `learn=False` freezes active
  coefficients and cancels pending updates; retain the tracker across
  contiguous blocks, `reset()` for a new capture. Install
  `adctoolbox[accel]` (Numba) for long captures.

Use existing `11_calibration/exp_cal01_dither_background.py` and
`exp_cal08_hdc_fixed.py` for complete simulations; see `11_calibration/README.md`
and `docs/experiments/` for physical assumptions and derivations. Other
architecture experiments are not interchangeable estimators.

## Histogram INL-LUT, Split-ADC, DEM/DWA & TI Background Calibration

- **Zero-reference INL-LUT foreground calibration**:
  `from adctoolbox import fit_inl_lut, apply_inl_lut`
  Fits full-code (`mode="full"`) or least-squares piecewise-linear
  (`mode="piecewise", n_segments=32`) LUT models directly from sine/ramp
  captures (`stimulus="sine" | "ramp"`) or precomputed `(inl, code[, dnl])`.
  See `12_foreground/exp_cal12_inl_lut_calibration.py`.
- **Blind Split-ADC background bit-weight calibration**:
  `from adctoolbox import calibrate_weight_split_adc, SplitADCCalibrator`
  Identifies both channels' weights and differential offset from paired raw bit
  matrices `(bits_a, bits_b)` under arbitrary wideband signals (no sine
  required), via batch KKT (`calibrate_weight_split_adc`) or causal online
  `SplitADCCalibrator(w_nom, method="rls" | "nlms")`.
  See `11_calibration/exp_cal13_split_adc_background.py`.
- **Multi-bit DAC DEM / DWA mismatch shaping**:
  `from adctoolbox.oversampling import dem_select, dwa_select, dac_mismatch_output`
  (with `dem_select` also re-exported at top-level `adctoolbox`).
  Produces `(N, M)` binary selection matrices (`thermometer`, `random`, `dwa`,
  `bidwa`, `filo_dwa`, `rdwa`, `vq1`, `vq2`) directly compatible with
  `selection @ unit_weights` and `calibrate_weight_sine(selection, osr=...)`.
  See `10_oversampling/exp_o06_dwa_dem_vs_calibration.py`.
- **TI-ADC background calibration**:
  `from adctoolbox.timeinterleave import estimate_skew_direction_mad, estimate_skew_msd, TIBackgroundCalibrator`
  Blind skew polarity (`estimate_skew_direction_mad`) for VDL steering,
  quantitative MSD + Parseval-slope skew estimation (`estimate_skew_msd`), and
  block-causal closed-loop offset/gain/skew tracking (`TIBackgroundCalibrator`).
  See `08_time_interleave/exp_ti02_autocorr_background_skew_calibration.py` and
  `08_time_interleave/exp_ti03_background_ti_calibration.py`.

## Advanced

Open `advanced-debug.md` first when working on these — it has
worked snippets organized by question.

### Flat Imports

```python
from adctoolbox import (
    analyze_error_by_value,
    analyze_error_by_phase,
    analyze_error_pdf,
    analyze_error_spectrum,
    analyze_error_autocorr,
    analyze_error_envelope_spectrum,
    analyze_inl_from_sine,
    analyze_inl_from_ramp,
    analyze_decomposition_time,
    analyze_decomposition_polar,
    fit_static_nonlin,
    analyze_bit_activity,
    analyze_overflow,
    analyze_weight_radix,
    analyze_enob_sweep,
    ifilter,
    ntf_analyzer,
    dem_select,
)
```

### Submodule Imports

```python
from adctoolbox.toolset import generate_aout_dashboard, generate_dout_dashboard
from adctoolbox.fundamentals import (
    convert_cap_to_weight,
    calculate_walden_fom, calculate_schreier_fom,
    calculate_thermal_noise_limit, calculate_jitter_limit,
    db_to_mag, mag_to_db, db_to_power, power_to_db,
    snr_to_enob, enob_to_snr, snr_to_nsd, nsd_to_snr,
    bin_to_freq, freq_to_bin, fold_frequency_to_nyquist,
    vpp_for_target_dbfs,
)
from adctoolbox.models import (
    sar_ideal_weights, sar_apply_cap_mismatch, sar_convert, sar_reconstruct,
)
from adctoolbox.dout import plot_residual_scatter
from adctoolbox.aout import (
    analyze_phase_plane, analyze_error_phase_plane, decompose_harmonic_error,
    compute_inl_from_ramp,
)
```

For uniform per-weight mismatch instead of Pelgrom unit-cap scaling, pass
`cap_units=np.ones_like(weights)` to `sar_apply_cap_mismatch`.

### Default Entry Points

- Analog error debug:
  `analyze_error_*` helpers, `decompose_harmonic_error`
- Dashboards:
  `generate_aout_dashboard`, `generate_dout_dashboard`
- Phase-plane:
  `analyze_phase_plane`, `analyze_error_phase_plane`
- Bit-level / per-code:
  `analyze_bit_activity`, `analyze_overflow`, `analyze_weight_radix`,
  `analyze_enob_sweep`
- Static nonlinearity:
  `fit_static_nonlin`, `analyze_inl_from_sine`, `analyze_inl_from_ramp`
- Cap-to-weight:
  `convert_cap_to_weight`

## CLI

```bash
adctoolbox-get-examples
adctoolbox-get-examples my_examples_dir
adctoolbox-install-skill --dest ~/.codex/skills
adctoolbox-install-skill --status --dest ~/.codex/skills
adctoolbox-install-skill --dev --editable --force --dest ~/.codex/skills
```

## Key Conventions

### Frequency

- `fit_sine_4param(...)["frequency"]` is normalized `Fin/Fs` (range 0–0.5),
  not Hz.
- `calibrate_weight_sine(bits, freq=...)` and `calibrate_weight_sine_lite(bits,
  freq)` expect normalized `freq = Fin/Fs` in `(0, 0.5)`. The `_lite` variant
  requires a known `freq` (no auto-search) and performs no rank/observability
  patching.
- Both sine-weight APIs accept keyword-only `osr=1` and optional
  `filter_stopband_db=None` (40–200 dB, requires `osr > 1`). Values `osr > 1`
  fit through a linear-phase Kaiser lowpass FIR applied to bit and reference
  columns together. The cutoff is `0.5/osr` in Fin/Fs units; the tone must be
  below it (prefer `<= 0.1/osr` so mismatch harmonics stay in-band). Raw
  reconstructed waveforms keep their length/rate. Full calibration adds
  `inband_snr_db`, `inband_enob`, and `calibration_filter` (`kind`, `osr`,
  `cutoff_normalized`, `numtaps`, `valid_samples`, `kaiser_beta`, measured
  `stopband_db`, `requested_stopband_db`, `inband_unobservable_bits`, plus
  `inband_condition_number`, `inband_min_retention_ratio`, and
  `inband_rank_deficient` on the remaining observable columns); the original
  residual metrics stay full-band. This is distinct from setting OSR only during
  spectrum analysis.
- If `freq` is omitted, `calibrate_weight_sine` estimates the tone frequency
  and fine-searches it against the calibration residual. The default
  `frequency_policy="python"` preserves the historical Python coarse estimator;
  `frequency_policy="matlab"` uses the MATLAB `wcalsin(freq=0)` compatible
  coarse estimator. A provided nonzero `freq` remains fixed unless
  `force_search=True`.
- `analyze_enob_sweep(bits, freq=...)` and `generate_dout_dashboard(bits,
  freq=...)` also expect normalized `freq`.
- `generate_aout_dashboard(aout, fs=..., freq=...)` takes `freq` in Hz (it
  normalizes internally).
- `find_coherent_frequency(fs, fin_target, n_fft)` returns a tuple
  `(fin_actual_hz, best_bin)`. Argument order matters: `fs` first, then
  `fin_target`, then `n_fft`.
- `analyze_spectrum` does NOT take `Fin` — the fundamental is auto-detected.
- `analyze_spectrum(..., create_plot=True, ax=ax)` plots directly onto a
  Matplotlib subplot. Use `compute_spectrum` only when you need raw plot data
  for custom rendering.

### Return shapes

- Spectrum metrics dicts (`analyze_spectrum`, `analyze_spectrum_polar`,
  `compute_spectrum["metrics"]`) use lowercase `_dbc` keys: `enob`,
  `sndr_dbc`, `sfdr_dbc`, `snr_dbc`, `thd_dbc`, `sig_pwr_dbfs`,
  `noise_floor_dbfs`, `nsd_dbfs_hz`, `harmonics_dbc` — **not**
  uppercase `SNDR` / `SFDR` / `ENOB`.
- `compute_spectrum(...)` returns a dict with top-level keys `metrics` and
  `plot_data` (the latter has `freq`, `power_spectrum_db_plot`,
  `complex_spectrum`, `fundamental_bin`, …).
- `calibrate_weight_sine(...)` returns a dict: `weight`, `offset`,
  `calibrated_signal`, `ideal`, `error`, `refined_frequency`,
  `initial_frequency`, `frequency_policy`, `scale_convention`.
  With a list of bit matrices, `offset` has one entry per dataset (a scalar
  for one dataset), the first dataset sets the unit-sine scale, and
  `error[k] = calibrated_signal[k] - offset[k] - ideal[k]`.
  `calibrate_weight_sine_lite(...)` returns just the weights ndarray.
  Calibration waveform fields are solver-unit-sine scaled by default; use
  `scale_calibration_output(...)` before comparing calibrated dBFS, noise
  floor, or NSD against a physical ADC/code full-scale. `max_scale_range=None`
  is self-referenced; explicit ranges are required for physical dBFS and can
  warn when data exceeds the declared full-scale.
- `analyze_bit_activity(bits)` returns an ndarray (% of 1's per bit).
- `analyze_overflow(bits, weight)` returns a 4-tuple of ndarrays
  `(range_min, range_max, ovf_pct_zero, ovf_pct_one)`. The second argument
  is the calibrated weights vector — not optional.
- `analyze_enob_sweep(bits, freq=...)` returns `(enob_sweep, n_bits_vec)`.
  By default it calibrates all bits once, then evaluates prefixes of the
  full-bit weight solution. Pass
  `calibration_mode="recalibrate_each_subset"` only when intentionally testing
  each bit-prefix subset as a separately calibrated ADC.
- `analyze_weight_radix(weights)` returns a dict (`radix`, `wgtsca`, `effres`).
  `effres` is the significant-weight span:
  `log2(sum(abs_w_sig) / min(abs_w_sig) + 1)`, with the sorted absolute-weight
  tail dropped after the first adjacent ratio `>= 3`. Treat it as a theoretical
  SAR/DAC weight-list resolution estimate, not a missing-code, DNL/INL, or
  SAR-reachability check.
- `analyze_error_envelope_spectrum(signal, input_kind="signal")` fits and
  subtracts a sine internally. Pass `input_kind="error"` when the input is
  already a residual/error waveform, matching MATLAB `errevspec`.
- `fit_static_nonlin(sig_distorted, order)` returns
  `(k2, k3, fitted_sine, fitted_transfer)`. Input is a distorted signal,
  not INL/DNL data; `order >= 2`.
- `convert_cap_to_weight(caps_bit, caps_bridge, caps_parasitic)` takes
  three same-length arrays (LSB→MSB; pass zeros where there is no
  bridge / parasitic) and returns `(weights, c_total)`.
- `analyze_phase_plane(aout, fs=...)` and `analyze_error_phase_plane(aout,
  fs=...)` do NOT take `Fin` — they self-fit the fundamental.

If unsure which file to copy from, open `example-map.md`.
