# Changelog

All notable changes to ADCToolbox will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **TI-ADC background calibration** (`adctoolbox.timeinterleave`):
  `estimate_skew_direction_mad` (blind cumulative-MAD skew polarity detector),
  `estimate_skew_msd` (quantitative MSD + Parseval spectral-slope timing-skew
  estimator across the first Nyquist zone), and `TIBackgroundCalibrator`
  (causal closed-loop tracker for per-channel offset, gain, and timing skew
  under arbitrary wideband inputs), plus
  `08_time_interleave/exp_ti03_background_ti_calibration.py` and refactored
  `exp_ti02` reusing the public API.
- **Histogram INL-LUT foreground calibration** (`adctoolbox.calibration` &
  top-level): `fit_inl_lut` and `apply_inl_lut` supporting zero-reference sine
  and ramp histograms (or precomputed INL/DNL arrays) in both full-code and
  least-squares piecewise-linear compressed LUT modes, plus
  `12_foreground/exp_cal12_inl_lut_calibration.py`.
- **Multi-bit DAC DEM / DWA mismatch shaping** (`adctoolbox.oversampling`;
  `dem_select` also exported at top-level): `dem_select` (`thermometer`,
  `random`, `dwa`, `bidwa`, `filo_dwa`, `rdwa`, `vq1`, `vq2`), `dwa_select`,
  and `dac_mismatch_output` using ADCToolbox's standard `(N, M)` matrix layout,
  plus `10_oversampling/exp_o06_dwa_dem_vs_calibration.py` comparing DEM shaping
  against oversampled digital weight calibration in a closed-loop 2nd-order DSM.
- **Split-ADC blind background bit-weight calibration** (`adctoolbox.calibration`
  & top-level): `calibrate_weight_split_adc` (batch constrained KKT solver with
  exact 1-DOF joint full-scale pinning and observability diagnostics) and
  `SplitADCCalibrator` (causal block-RLS and per-sample NLMS online trackers),
  plus `11_calibration/exp_cal13_split_adc_background.py`.

### Changed
- **Breaking (top-level export surface)**: Streamlined `adctoolbox.__all__`
  from 95 symbols (8 submodules + 87 functions/classes) to 41 symbols (all 10
  submodules plus 31 core everyday workflow entrypoints) and bumped package
  version to `0.10.0`. Specialized,
  low-level, and unit-conversion symbols remain exported from their canonical
  submodules (`adctoolbox.fundamentals`, `adctoolbox.spectrum`,
  `adctoolbox.aout`, `adctoolbox.dout`, `adctoolbox.calibration`,
  `adctoolbox.oversampling`, `adctoolbox.timeinterleave`, `adctoolbox.models`).
- `sweep_performance_vs_osr`: changed `mask_leakage` default to `False`
  (strictly matching MATLAB `perfosr.m` so real low-frequency `1/f` noise,
  drift, and in-band spurs are never masked; pass `mask_leakage=True`
  explicitly for high-order delta-sigma modulators with strong out-of-band
  noise-induced sine-fit leakage).
- `analyze_overflow`: aligned zero-weight suffix handling (`sum(weight[ii:]) == 0`)
  with MATLAB `bitchk.m` (setting residue and min/max envelope to `0.0` with
  `100%` underflow / `0%` overflow instead of silent `NaN`s and `0% / 0%`).
- **Supervised foreground MLP optimization & hardening**
  (`adctoolbox.calibration.foreground`): upgraded `fit_calibration_mlp` from
  coupled L-BFGS-B to Golub-Pereyra Variable Projection + L-BFGS-B (closed-form
  ridge solve for linear output weights per iterate with exact envelope-theorem
  gradients, keeping the identical JSON model schema and zero extra
  dependencies), delivering +7 to +50 dB SNDR gains on non-polynomial and
  memory plants and >100x tighter multi-seed stability; eliminated redundant
  training forward passes inside `observe()`, switched tall-matrix polynomial
  SVD diagnostics to thin QR-SVD, and tightened `bool`/`complex`/`np.integer`
  and feature-layout validation across `foreground.py`.
- Made all `exp_*.py` examples across the repository (74 packaged scripts)
  self-contained and runnable out of the box with zero CLI arguments.
- Consolidated `vpp_for_target_dbfs` from the single-file `adctoolbox.utils`
  package into `adctoolbox.fundamentals`.
- Consolidated 10 sprawling experiment prose logs under `examples/11_calibration/`
  and `examples/12_foreground/` into concise per-directory `README.md` guides,
  slimmed `matlab/README.md` and `matlab/README.zh-CN.md` to concise function
  indexes, streamlined root `README.md` and `python/README.md`, and updated
  `adctoolbox-get-examples` to skip generated `output/` directories.

### Removed
- Slimmed `examples/11_calibration/` and `docs/experiments/` by removing 15
  research-sweep CLI harnesses and example-private simulation engines
  (`exp_cal02`/`06`/`07`/`09`, `exp_cal08_hdc_fixed`, `dither_mechanisms`,
  `dither_gain`, `pipeline_dither_model`, `joint_dither_*`, `hdc_*`,
  `pn_architectures`), 3 archived experiment prose logs under
  `docs/experiments/`, and 11 associated example/CLI test files (consolidating
  public `DitherGainTracker`, `apply_dither_gain`, and `DitherHDCTracker`
  coverage into `tests/unit/calibration/test_dither.py`, rewriting
  `exp_cal01_dither_background.py` and adding `exp_cal08_hdc_background.py` as
  concise zero-arg scripts alongside `exp_cal13`). Also moved
  `tests/unit/test_cap2weight.py` into `tests/unit/fundamentals/`.
- Slimmed `examples/12_foreground/` by removing 12 research-paper audit,
  source-snapshot, and multi-stage sweep scripts (`audit_*.py`,
  `_source_snapshot.py`, `foreground_benchmark.py`, `foreground_metrics.py`,
  and legacy `exp_cal03`/`05`/`10`/`11`) plus the wheel/venv snapshot replay
  test (`test_copied_foreground_examples.py`), replacing them with two concise
  zero-argument engineering examples (`exp_cal03_foreground_poly_vs_mlp.py` and
  `exp_cal11_combined_bitweight_and_nonlin.py`) alongside `exp_cal12`, and
  consolidating unit tests into `tests/unit/calibration/test_foreground.py`.
- **Breaking**: Deleted Python thin MATLAB-alias shells
  `adctoolbox.ntfperf` / `adctoolbox.oversampling.ntfperf` and
  `adctoolbox.perfosr` / `adctoolbox.oversampling.perfosr` (use
  `adctoolbox.ntf_analyzer(..., grid_policy='matlab')` and
  `adctoolbox.sweep_performance_vs_osr(...)`; MATLAB `matlab/src/ntfperf.m` and
  `matlab/src/perfosr.m` remain intact). Renamed
  `10_oversampling/exp_o03_ntfperf_perfosr.py` to
  `10_oversampling/exp_o03_ntf_and_osr_sweep.py`.
- **Breaking**: Removed 16 deprecated MATLAB wrapper scripts in
  `matlab/src/legacy/` (promoting active `bitact.m` and `bitsweep.m` to
  `matlab/src/`) and quarantined `matlab/src/dumped/` to
  `matlab/tests/legacy_ref/` so `setupLib.m` keeps user MATLAB paths clean.
- **Breaking**: Deleted legacy pre-0.8 backward-compatibility shims so every
  analysis has a single canonical modern API:
  - `adctoolbox.common` module (`fit_sine` and `signal_pwr_dbfs` aliases), plus
    the direct `signal_pwr_dbfs` alias parameter on `snr_to_nsd` / `nsd_to_snr`
    and the legacy re-export in `adctoolbox.fundamentals.units` (use
    `adctoolbox.fundamentals` and `psignal_dbfs`).
  - Pre-0.8 `*_db` alias keys (`sndr_db`, `sfdr_db`, `snr_db`, `thd_db`,
    `noise_floor_db`) on `analyze_spectrum` and `analyze_spectrum_virtuoso`
    (use canonical `*_dbc` and `noise_floor_dbfs`).
  - `adctoolbox.aout` legacy wrappers (`aout.analyze_spectrum`,
    `decompose_harmonics`, `plot_error_pdf`, `plot_error_autocorr`,
    `plot_envelope_spectrum`, `plot_error_hist_phase`, `plot_error_hist_code`,
    `errsin_compat`, and `_errsin_compat.py`).
  - `adctoolbox.dout` legacy wrappers (`check_bit_activity`, `check_overflow`,
    `plot_weight_radix`, and tuple-returning `dout.calibrate_weight_sine`).
  - `nf_method=4` (`legacy_wide_exclude`) and `spectrum/_exclude_bins.py`
    (`nf_method` now accepts `0–3`), plus internal legacy helpers/parameters
    (`_build_harmonic_basis_matrix`, `_get_default_side_bin(..., is_coherent=)`,
    and unused `_calculate_noise_metrics`, `_calculate_harmonic_power_plotspec`,
    `_integer_shift_zero_pad`).
  - `sar_apply_mismatch` legacy helper (use `sar_apply_cap_mismatch`, passing
    `cap_units=np.ones_like(weights)` for uniform per-weight variance).
  - `adctoolbox.utils` single-file package (moved to `adctoolbox.fundamentals`).
- Removed tracked `.pyc` bytecode artifacts, 4 unreferenced images in
  `docs/images/`, 9 superseded `.mltbx` archives and `deploymentLog.html` in
  `matlab/toolbox/`, empty root `ADCToolbox.prj`, `CD_SETUP_GUIDE.md`,
  `docs/superpowers/`, and superseded PR validation logs
  (`docs/experiments/2026-11-02-foreground-pr.md`, `dither-validation.md`).
- Excluded `.DS_Store` and Numba cache files from packaged sdist/wheel trees
  and `adctoolbox-get-examples`.
- Removed standalone dated HDC audit scripts (`docs/experiments/check_hdc_*_20261102.py`)
  and stale `*-audit-20261102.json` snapshots.

## [0.9.4] - 2026-12-31

**Oversampled Calibration Hardening, Passband Noise Estimation, and Comprehensive
Algorithm Audit** - upgrades oversampled sine weight calibration with deep
configurable stopbands, in-band conditioning diagnostics, and robust auto-frequency
estimation; fixes passband noise/NSD scaling with `cutoff_freq` across Python and
MATLAB; and lands full-repository numerical accuracy fixes.

### Added
- Configurable Kaiser stopband attenuation `filter_stopband_db` (`40–200 dB`) for
  oversampled `calibrate_weight_sine` and `calibrate_weight_sine_lite` (`osr > 1`),
  keeping default `beta=8.6` / `16*ceil(osr)+1` exact while enabling >40 dB
  held-out SNDR recovery on high-order DSMs under near-band-edge blockers (#132).
- Post-filter in-band observability and conditioning diagnostics in
  `calibration_filter` (`inband_condition_number`, `inband_min_retention_ratio`,
  `inband_unobservable_bits`, `inband_rank_deficient`) with Parseval passband-power
  filtering and bit-subspace nullspace projection that drops purely out-of-band
  columns (excluded by `scale_calibration_output`) and stabilizes collinear modes
  without harming MASH 2-0 stage-2 bits or DWA elements (#132).
- Visual study example `10_oversampling/exp_o05_oversampling_calibration_limits_and_diagnostics.py`,
  123 correctness/limit/red-team regression tests, and updated bundled
  `adctoolbox-user-guide` skills (#132).
- `build_calibration_features` returns a `layout` entry (channel count and
  history). `fit_calibration_polynomial`, `fit_calibration_mlp` and
  `apply_calibration` accept that dict in place of the bare matrix, store the
  layout in the model and reject features built with another layout. Two
  channels with history 1 and one channel with history 3 both have four
  columns, and a model for one was applied to the other without an error.
  Bare matrices and models saved earlier keep working unchanged (#130).

### Changed
- Oversampled `calibrate_weight_sine` / `calibrate_weight_sine_lite` pre-filter
  static bit and offset matrices once per call and reuse them across coarse
  auto-frequency estimation, all Gauss-Newton search iterations, and dual-gauge
  solves. Auto-frequency estimation now uses Slepian-Pollak passband-dimension
  capping, monotonic local variable-projection refinement, full-band periodicity
  verification, and 2D subspace-variance out-of-band tone guarding; Gauss-Newton
  frequency search uses a centered derivative time grid (`t - (N-1)/2`) and
  locks the augmented step to the static solve gauge (#132).
- Explicit passband noise estimation and passband-width NSD scaling when
  `cutoff_freq` (`cutoff` in MATLAB `plotspec`) is set: methods 0–3 (and 4)
  operate on explicit passband bin indices rather than sentinel values;
  `nf_method=3` / `NFMethod='exclude'` fills passband harmonic lobes at the
  mean power of remaining passband bins (`exclude_direct` / `exclude_extrapolated`
  in `noise_parts`), returns `NaN` with a warning when no remaining bins exist,
  and default `nf_method=0` remains bit-identical without a cutoff (#127).
- `fit_sine_4param` and every analysis that calls it (`analyze_error_pdf`,
  `analyze_error_spectrum`, `analyze_error_autocorr`,
  `analyze_error_envelope_spectrum`, `analyze_error_by_phase`,
  `analyze_error_by_value`, the harmonic decompositions, `fit_static_nonlin`,
  `estimate_frequency`, `sweep_performance_vs_osr`) now refine the frequency
  until it converges: `max_iterations` defaults to 100 instead of 1, as in
  MATLAB `sinfit`. Typical fits stop after 2 to 5 iterations. The default call
  no longer raises "did not converge in 1 iterations".
- `estimate_frequency(..., frequency_estimate=...)` takes the estimate in the
  units of `fs` (Hz when `fs` is in Hz). It was read as cycles per sample
  whatever `fs` was, so a value in Hz returned a frequency of about 1e17 Hz.
- `sweep_performance_vs_osr` raises `ValueError` for several records instead
  of concatenating them (four 60 dB records read as -2 dB SNDR).

### Removed
- Retired the standalone Sphinx documentation site (`python/docs/`,
  `.github/workflows/docs.yml`, GitHub Pages redirects, and the `[docs]`
  optional dependency group) in favor of the GitHub README, packaged examples
  and docstrings, bundled Codex skills, and interactive illustrations at
  `https://circuits-and-systems.tokenzhang.com/`.

### Fixed
- `compute_spectrum`, `plot_spectrum`, `plot_spectrum_virtuoso`, and MATLAB
  `plotspec.m` no longer overestimate passband noise floor (`+1.25 dB` at 25%
  cutoff) or underestimate NSD and per-bin noise-floor plot lines (`-1.25 dB`)
  when `cutoff_freq` / `cutoff` is active; empty passbands cleanly return `NaN`
  for `sndr_dbc`, `enob`, `snr_dbc`, `noise_floor_dbfs`, `nsd_dbfs_hz`, and
  `noise_bandwidth_bins` (#127).
- `fit_sine_4param` returned the amplitude and phase of the linearized step at
  the previous frequency. With the old single-step default a clean
  non-coherent tone kept a residual of up to -29 dBc (N=256) or -75 dBc
  (N=1024), which the error analyses reported as ADC error: the error PDF of
  an ideal 14-bit tone with 12.6 cycles read 1.43 LSB rms instead of 0.29.
  A, B and C are now the least-squares solution at the returned frequency.
- `fit_sine_4param` no longer returns a fit that is worse than its starting
  point (chirps, noise) or runs to the frequency limit with an amplitude of
  several hundred thousand (odd-length records with the tone in the top bin,
  less than one cycle in the record). It falls back to the initial estimate,
  sets `converged=False` and warns. The FFT start now includes the top bin.
- `fit_static_nonlin` returned `k2/g` and `k3/g^2`, with
  `g = 1 + 0.75*k3*A^2` the gain of the cubic term on the fundamental
  (true 0.10/-0.30 at A=1 read 0.129/-0.499), and was biased on records with a
  non-integer number of cycles (k2 12 % high at 7.4 cycles).
- `calibrate_weight_sine_lite` returned near-zero weights for an input sine
  starting at zero phase, and 110 LSB of error at phase pi. It now solves both
  quadrature gauges like `calibrate_weight_sine`.
- `calibrate_weight_sine` with a per-record `freq` array that mixes known
  values and 0 placeholders returned all-zero weights with `snr_db` of 200.
  Placeholders are now estimated. A 0-d array `freq` no longer raises, and the
  residual SNR is NaN, not 200 dB, when there is no reconstructed signal.
- In-band weight calibration (`osr > 1`) with an automatic frequency started
  the tone search up to 0.93 bin away when the tone sat just below the cutoff.
- `analyze_overflow` missed all-ones codes at some bit positions with
  non-integer weights (0 % instead of 1.19 %), because of an exact float
  comparison.
- `scale_calibration_output(target_weights=...)` doubled the scale when a bit
  never toggled in the capture.
- Coherent averaging with any window other than rectangular lost the window's
  side bins across runs: signal power read 1.7 dB low with Hann (the default),
  3 dB with Blackman-Harris and 5 dB with Kaiser, and SNR dropped with it.
  MATLAB `plotspec` has the same alignment and is not changed here.
- Auto `side_bin` was cut to the distance from DC or from the band edge, so
  part of the tone's own lobe counted as distortion (Blackman-Harris tone at
  bin 2: SNDR 38.9 dB for a 60 dB capture; OSR 16 near the band edge: 16.9 dB).
- `compute_spectrum` on integer codes with no declared range overflowed in
  the input dtype (int16 codes: signal at +20.7 dBFS). `max_scale_range` now
  also accepts a NumPy array, and power averaging skips all-zero records as
  coherent averaging already did.
- `ADC_Signal_Generator.apply_jitter(input_signal=...)` under-applied jitter
  near and above Nyquist (SNR 10 dB too high at fin/fs = 0.45, 19 dB at 0.9).
- `analyze_error_by_value` without `value_range` dropped or collapsed signals
  outside [0, 1], [-0.5, 0.5] and [-1, 1] (1.2 +/- 0.7 V lost 40 % of its
  samples; a +/-5 mV signal filled 2 of 100 bins).
- `analyze_error_by_phase` and `analyze_error_by_value` report the fitted
  frequency in `norm_freq`, not the caller's estimate.
- `validate_dout_data` accepts a boolean bit matrix; `predict_spurs` raises
  the intended `ValueError` when `fin` is missing.
- `calibrate_foreground` (time-interleaved) corrected skew with a delay at
  each sub-ADC's own rate `fs/M`. An input above `fs/(2M)` is aliased inside
  one channel, so the correction did almost nothing there: 58 to 75 dB of SFDR
  for 1 ps of skew. Skew is now corrected on the full-rate stream; the FFT
  method exceeds 200 dB anywhere below `fs/2`, and a warning is raised for a
  tone above `fs/2`.
- In-band weight calibration (`osr > 1`) with an automatic frequency fitted
  whatever was left in band when the training tone was outside it, returning
  weights hundreds of times too large. It now raises `ValueError`, as an
  explicit out-of-band `freq` already did.
- `fit_calibration_mlp(seed=None)` failed with `TypeError` after the whole
  fit had run; the seed is now resolved first and reported as `None`.
- The `calibrate_weight_sine` docstring said the waveform fields are single
  arrays for one dataset. They are lists with one array per dataset.
- `calibrate_weight_sine` / `_lstsq_solver` now restores the signed frequency
  step across quadrature gauge flips, uses a gauge-invariant convergence
  metric, clamps frequencies to `(eps, 0.5 - eps)`, runs a final static refit
  without derivative columns, excludes stopband harmonics when `osr > 1`, and
  patches multi-dataset piecewise-constant or complementary rank-deficient bits
  before coarse frequency estimation. MATLAB `wcalsin.m` received the matching
  `b1`/`b2`, gauge-flip, `relerr`, and static-refit fixes.
- `dither` / `DitherHDCTracker` commits immediately when
  `controller_latency == 0` and flushes matured updates before freezing
  (`learn=False`).
- `analyze_overflow`, `analyze_enob_sweep`, `analyze_weight_radix`,
  `plot_residual_scatter`, and `analyze_bit_activity` (and MATLAB `bitchk.m` /
  `plotres.m`) handle negative/zero weights, non-finite ENOB values, `osr`
  forwarding, high-bitweight `O(2^B)` stalls, and non-integer Diophantine
  scale distortion.
- `sweep_performance_vs_osr` / `perfosr` mask DC and fundamental Hann leakage
  bins, apply 3-bin Hann SFDR lobe compensation, accept scalar `osr`, and use
  prefix accumulation so single-point and multi-point OSR sweeps agree bit for
  bit.
- Spectrum analysis (`compute_spectrum`, `quick_sndr`, `_align_spectrum_phase`,
  `_locate_fundamental`, `_harmonics`, `_estimate_noise_power`, `_window`,
  `_side_bin_auto`, `_prepare_fft_input`, `plot_spectrum_polar`, `ntf_analyzer`,
  and MATLAB `plotspec.m` / `findbin.m` / `noiseshape.m` / `ntfperf.m`) fixed
  coherent-average Nyquist folding and harmonic lobe ownership, skipped
  parabolic interpolation against DC/halved Nyquist bins, lowered the power
  floor from `1e-15` to `1e-30`, fixed `cutoff_freq` masking, updated Kaiser
  window widths and `rect` alias, removed per-row DC before auto-range
  detection, and switched `ntf_analyzer` to trapezoidal band quadrature.
- `fit_sine_4param` (and MATLAB `sinfit.m`) normalizes the frequency-derivative
  column to avoid SVD truncation at large `A * N^2` and resolves near-Nyquist
  convergence deadlocks. `fold_bin_to_nyquist` is vectorized; `snr_to_nsd` /
  `nsd_to_snr` are unified across `snr_nsd` and `units`; `vpp_for_target_dbfs`
  broken import is fixed.
- Analog error analyses (`decompose_harmonic_error`, `_fit_sine_harmonics`,
  `rearrange_error_by_phase`, `rearrange_error_by_value`, `_errsin_compat`,
  `compute_inl_from_sine`, `analyze_error_pdf`, `analyze_error_phase_plane`,
  `analyze_phase_plane`, `analyze_error_autocorr`, `fit_static_nonlin`, and
  MATLAB `errsin.m`) fixed harmonic phase sign and true `residual_rms`,
  subtracted per-bin deterministic means before random noise / AM-PM fitting,
  corrected cosine rising/falling edge masks, added bipolar INL range support,
  ensured non-negative KL divergence, eliminated EIV cubic bias and duplicate
  glitch indices, and avoided double sine fitting in `plot_error_autocorr`.
- `siggen.nonidealities` fixed fine-stage quantization resolution
  (`2**(msb_bits + lsb_bits)`) and reference-droop IIR gain/polarity;
  `models.sar` validates `redundant_bit`.
- Time-interleaved utilities (`extract_mismatch_sine`, `calibrate_foreground`,
  `predict_spurs`, `fractional_delay`) switched mismatch extraction to exact
  per-channel 3-parameter least squares, replaced iterative FFT skew inversion
  with exact frequency-domain block linear solves, guarded Farrow divergence
  and `fin > fs / 2`, corrected fundamental gain scaling and Nyquist offset
  spur power (+3.01 dB), and applied Lagrange convolution before integer shift.
- Dashboard generators (`generate_aout_dashboard`, `generate_aout_dashboard_3x4`)
  forward `norm_freq` and `fit_kwargs` consistently; comparison harness
  (`tests/compare`) and unit tests were repaired and expanded with audit
  regression suites.

### Removed
- 16 test functions (23 collected cases) that duplicated another test or
  asserted nothing a stricter test does not already check, and three test
  scripts that pytest never collected
  (`tests/run_full_test_suite.py`, `tests/compare/run_analog_comparisons.py`,
  `tests/compare/run_digital_comparisons.py`).

## [0.9.3] - 2026-11-10

**In-Band Calibration and Algorithm Fixes** - adds filtered weight fitting
for oversampled ADCs and corrects linearity, spectrum and calibration results.

### Added
- Python `calibrate_weight_sine(..., osr=...)` and
  `calibrate_weight_sine_lite(..., osr=...)` fit a lowpass-filtered residual for
  oversampled/noise-shaping ADCs. The same FIR filters bit, reference, DC and
  frequency-derivative columns independently per capture. The default `osr=1`
  keeps the existing full-band path; output waveforms keep their original
  length and sample rate. Full calibration adds `inband_snr_db`, `inband_enob`
  and `calibration_filter` metadata (#128).
- A held-out noise-shaping SAR calibration example, with spectra, weight
  comparisons and JSON metrics, in `10_oversampling/exp_o04_inband_weight_calibration.py`.

### Fixed
- Sine-histogram DNL/INL code labels and width normalization. Missing codes
  are reported at the correct code with DNL exactly -1; clipping no longer
  causes artificial INL drift. Python and MATLAB are aligned (#118).
- Multi-record sine calibration reconstructs each record's reference and
  frequency derivative correctly and retains its own DC offset. Multi-record
  `offset` is now an array; single-record behavior is preserved (#119).
- Explicit `full_scale` takes precedence over the voltage/code span heuristic
  for floating-point sine-linearity input (#120).
- SFDR selects the strongest integrated spur lobe rather than the largest
  individual peak bin (#121).
- Median noise estimation uses the correct statistics for power versus
  coherent averaging and the effective number of accepted records. Plot
  labels also use the accepted-record count (#122).
- Static nonlinearity generation meets the requested harmonic levels and
  preserves the input DC operating point (#123).
- Odd-length FFT boundary handling no longer halves the highest-bin filtered
  tone or produces invalid harmonic indices (#117).
- Copied foreground-calibration examples run outside the installed package
  while retaining their source snapshots; wheel integration tests also work
  in uv/macOS environments (#117).
- Farrow fractional delay preserves short input lengths; error-spectrum
  calls with `create_plot=False` preserve existing figures; low-frequency
  spectrum labels use the correct Hz units (#117).
- MATLAB rectangular-window coherent tones no longer trigger spurious peak
  interpolation and overly wide automatic signal masks (#125).

## [0.9.2] - 2026-11-03

**Calibration and SFDR Release** - adds Dither and supervised foreground
calibration APIs, fixes optimistic SFDR at masked spectrum boundaries, and
warns when the auto signal window hides a spur.

### Added
- Dither calibration (#102): public `DitherGainTracker`, `apply_dither_gain` and
  `DitherHDCTracker` in `adctoolbox` and `adctoolbox.calibration`, the
  `11_calibration/` examples (PN gain tracking, joint identification,
  fixed-point three-PN HDC, architecture controls) and an optional `accel`
  extra (`pip install "adctoolbox[accel]"`) that uses Numba for the HDC loop.
- Supervised foreground calibration (#103): `build_calibration_features`,
  `fit_calibration_polynomial`, `fit_calibration_mlp` and `apply_calibration`,
  with the `12_foreground/` examples.
- `analyze_error_envelope_spectrum(..., input_kind="residual")` analyzes an
  already computed error signal without refitting a sine, matching MATLAB
  `errevspec` (#90).
- `convert_cap_to_weight(..., input_order=..., output_order=...)` makes the
  LSB/MSB ordering explicit; `"msb_to_lsb"` matches MATLAB `cdacwgt` (#95).
- `ntfperf(..., n_grid=...)`; the default grid now matches MATLAB `ntfperf.m` (#92).
- `compute_spectrum` and `analyze_spectrum` accept `side_bin="auto"` as an alias
  for `None`, as `quick_sndr` already did. Numeric `side_bin` values are
  truncated to a non-negative integer, as in `quick_sndr`; other strings raise
  `TypeError`.
- Auto `side_bin` (the `compute_spectrum` default and `quick_sndr(side_bin="auto")`)
  raises a `UserWarning` when the detected signal window contains a spur or
  second tone that is at least 10 dB above the fundamental's leakage. With
  non-coherent sampling and a Hann window the window can span tens of bins, and
  such a component is counted as signal power, so SFDR and SNDR read
  optimistic. Metrics are unchanged.

### Changed
- `analyze_enob_sweep` gains `calibration_mode`. The default,
  `"prefix_of_full_calibration"`, calibrates all bits once and sweeps prefixes
  of that solution; `"recalibrate_each_subset"` refits each prefix (#89, #96).
  MATLAB `bitsweep` now also calibrates once with all bits instead of refitting
  each prefix.
- The errsin compatibility wrappers in `adctoolbox.aout` use the new
  MATLAB-compatible `errsin_compat` residual binning (#94).
- Documentation moved to <https://adctoolbox.tokenzhang.com/doc/>.

### Fixed
- SFDR read up to 1.8 dB optimistic when the spur's lobe touched the masked
  signal or DC bins or the band edge; the hidden part of the lobe is now
  restored from the fundamental's lobe-to-peak ratio. MATLAB `plotspec`
  `sideBin='auto'` no longer collapses to 0 on a noise-free record (#100, #101).
- `predict_spurs` reported every offset tone except the one at fs/2 twice, as the
  DFT coefficients k and M-k, each at half the tone's amplitude, so offset spurs
  read 6.02 dB low. It now reports each offset tone once (k = 1 ... M/2) at its
  full amplitude, and the integration test checks every predicted spur against
  the measured spectrum rather than the three largest.
- The MATLAB test runner now runs from the right working directory.
- Packaged `11_calibration` guides gave commands that only worked in the
  contributor's checkout; they now run from a copied examples workspace.

## [0.9.1] - 2026-07-06

**Contract Clarification Patch** - resolves coherent-bin selection and weight
radix output-shape ambiguities between Python and MATLAB.

### Added
- `find_coherent_frequency(..., policy="matlab_findbin")` for explicit parity
  with MATLAB `findbin` bin selection.

### Changed
- MATLAB `plotwgt` and legacy `weightScaling` now return radix vectors aligned
  to bit indices: `radix(1) = NaN`, `radix(i) = |weight(i-1)/weight(i)|`.

## [0.9.0] - 2026-06-11

**Oversampling Parity Release** — adds MATLAB-compatible oversampling entry
points, noise-shaping examples, and a MATLAB `noiseshape` helper.

### Added
- Python MATLAB-compatible oversampling APIs:
  - `adctoolbox.ifilter` / `adctoolbox.oversampling.ifilter`
  - `adctoolbox.perfosr` / `adctoolbox.oversampling.perfosr`
  - `adctoolbox.ntfperf` / `adctoolbox.oversampling.ntfperf`
- New `10_oversampling/` Python example group:
  - noise-shaped quantization spectrum analysis
  - in-band extraction with `ifilter`
  - NTF theory plus performance-vs-OSR sweep
- MATLAB `matlab/src/noiseshape.m` for lightweight noise-shaped quantization
  signal generation, with `matlab/tests/common/test_noiseshape.m`.
- Unit tests for MATLAB-compatible oversampling APIs and oversampling examples.

### Changed
- `ADC_Signal_Generator.apply_noise_shaping()` now accepts custom NTF
  coefficients.
- `sweep_performance_vs_osr()` supports MATLAB-style `logscale` and `smooth`
  options.
- `extract_freq_components()` now validates real-valued inputs and normalized
  passbands in `[0, 0.5]`.
- CI now runs oversampling unit tests and the `10_oversampling/` example
  scripts.

## [0.8.3] - 2026-05-26

**Example Output Cleanup Release** — keeps SAR calibration examples focused on
figures and avoids writing CSV side artifacts.

### Changed
- SAR digital-debug examples now save PNG figures only; intermediate Monte
  Carlo and sweep statistics remain in memory for plotting instead of being
  written to CSV files.
- Example console messages no longer advertise CSV side outputs.

## [0.8.2] - 2026-05-25

**SAR Calibration Examples Release** — adds focused SAR mismatch and
foreground-calibration examples, and refines SAR mismatch modeling.

### Added
- New SAR digital-debug examples:
  - `exp_d15_sar_unit_cap_mismatch_uncal_spectra.py`
  - `exp_d16_sar_unit_cap_mismatch_mc.py`
  - `exp_d17_sar_msb_error_binary_vs_repeat_calibration.py`
  - `exp_d18_sar_redundant_mismatch_training_length_sweep.py`
- `sar_apply_cap_mismatch`, a Pelgrom/unit-cap-scaled SAR CDAC mismatch helper
  with optional explicit capacitor unit counts.
- Spectrum plot regression coverage for stable annotation placement after
  caller-side axis-limit changes.

### Changed
- SAR examples and bundled skill docs now use the explicit
  `sar_apply_cap_mismatch` name.
- Standard and Virtuoso spectrum plots keep metric annotations fixed in axes
  coordinates, making subplot and post-plot y-limit changes more robust.

### Fixed
- `sar_apply_mismatch` remains available with its legacy per-weight gaussian
  perturbation semantics for backward compatibility.

## [0.8.1] - 2026-05-24

**Spectrum Plot Calibration Patch** — aligns Python windowed spectrum bin
heights with MATLAB `plotspec.m`.

### Fixed
- Python spectrum plotting now uses MATLAB-style RMS window power scaling, so
  coherent Hann full-scale tones report the center bin below 0 dBFS while the
  full main-lobe sum remains 0 dBFS.
- `compute_spectrum` no longer applies an extra ENBW division to the integrated
  signal power after window RMS scaling.
- Virtuoso-style spectrum plots use the same raw dBFS noise-line convention as
  the standard plotter.

## [0.8.0] - 2026-05-18

**SAR + Spectrum Robustness Release** — behavior-model API cleanup, stronger FFT side-bin handling, and MATLAB data-generation parity updates.

### Added
- **ADC behavioral models submodule** (`adctoolbox.models`):
  - `sar_convert`, `sar_reconstruct`, `sar_ideal_weights`, `sar_apply_mismatch`:
    binary / sub-radix-2 SAR forward model with explicit CDAC weights,
    `quant_range=(v_min, v_max)`, sampling noise, comparator noise, and cap mismatch support.
  - Convention: input is interpreted relative to `quant_range`; SAR weights are
    normalized by `sum(bit_weights) + 1 LSB`. A non-redundant 4-bit ADC uses
    `[8, 4, 2, 1] / 16`; a redundant `[8, 4, 4, 2, 1]` array uses `/20`.
  - 16 pytest cases including ENoB=N validation at 4, 8, 12, 16, 20 bit
    (passes to within FFT-noise-floor tolerance, ±0.05 b for N ≥ 12).
- **Spectrum side-bin regression coverage**:
  - Added near-Nyquist SAR FFT-length example.
  - Added tests for finite axis handling and side-bin defaults.
- **MATLAB data generation scripts**:
  - Added data-generation scripts for sinewave non-idealities, SAR dout, pipeline dout, jitter sweeps, and batch generation.
- **Codex skill installer status / editable modes**:
  - `adctoolbox-install-skill --status --dest <skills-dir>` reports whether
    bundled skills are missing, copied, symlinked, and in sync.
  - `adctoolbox-install-skill --editable --dest <skills-dir>` installs
    symlinks for local skill development.

### Changed
- Spectrum helpers now use safer automatic side-bin defaults and more robust noise-floor display handling near edge cases.
- `matlab/src/plotspec.m` now handles Nyquist-bin cases more robustly.
- `adctoolbox-install-skill` now requires an explicit `--dest`; it no longer
  writes to `~/.codex/skills` or `$CODEX_HOME/skills` implicitly.

## [0.7.0] - 2026-04-29

**Time-Interleave + Skill Overhaul Release** — new TI-ADC submodule and a fully revamped `adctoolbox-user-guide` skill.

### Added
- **Time-Interleave (TI-ADC) submodule** (`adctoolbox.timeinterleave`):
  - `deinterleave` / `interleave`: stream <-> per-channel sub-streams
  - `extract_mismatch_sine`: extract gain/offset/timing mismatch from sine input
  - `predict_spurs`: predict TI mismatch spur locations and amplitudes
  - `fractional_delay_fft` / `fractional_delay_farrow`: fractional-delay primitives
  - `calibrate_foreground`: foreground timing-skew calibration built on the FD primitives
  - 3 examples (`08_timeinterleave/`) covering deinterleave/interleave, foreground calibration, and autocorrelation-based background skew calibration (aligned with MATLAB + reference paper)
- **`exp_s00_fft_fundamentals.py`** example: pedagogical N=15 vs N=16 FFT comparison

### Changed
- **`adctoolbox-user-guide` skill rewritten** with progressive disclosure:
  - SKILL.md slimmed; advanced debug content moved to `references/`
  - `api-quickref` partitioned into Basic / Advanced sections
  - `example-map` extended with an advanced examples section
  - Added executable smoke tests; aligned skill + README to the real public API
  - Eval prompt suite locked with baseline + post-revamp run

### Fixed
- Stale docstring examples corrected
- Skill / README API drift: docs now match the current public API surface

### Removed
- **Two-tone spectrum analysis** (carried over from Unreleased): removed `analyze_two_tone_spectrum`, `compute_two_tone_spectrum`, `plot_two_tone_spectrum` and the 3 two-tone example scripts (`exp_s21`–`exp_s23`); no MATLAB counterpart existed

## [0.4.0] - 2025-12-18

**Documentation Release** - Complete Sphinx documentation overhaul with algorithm guides.

### Added
- **Complete Documentation Overhaul**:
  - 15 detailed algorithm documentation pages with Python API
  - Updated installation guide emphasizing `adctoolbox-get-examples`
  - Enhanced quickstart guide with learning path
  - All API reference docs updated to Python snake_case naming

### Changed
- **Documentation Structure**:
  - Installation guide shortened, git clone moved to bottom
  - Quickstart restructured to start with basic examples (exp_b01, exp_b02, then exp_s01)
  - Used actual code from examples instead of synthetic snippets
  - Emphasized "Learning with Examples" throughout documentation

### Removed
- Deleted 13 obsolete MATLAB-named algorithm documentation files
- Removed obsolete `src/__init__.py` file

### Fixed
- Version number synchronization across all files
- Dynamic versioning in `pyproject.toml`
- Documentation links and references updated to v0.4.0

## [0.3.0] - 2025-12-18

**Major Refactoring Release** - Complete Python architecture modernization with 45 examples.

### Breaking Changes
- **API Naming Convention**: All functions converted from MATLAB camelCase to Python snake_case
  - `sineFit` → `fit_sine_4param`
  - `INLsine` → `analyze_inl_from_sine`
  - `specPlot` → `analyze_spectrum`
  - `specPlotPhase` → `analyze_spectrum_polar`
  - `spec_plot_2tone` → `analyze_two_tone_spectrum`
  - `errPDF` → `analyze_error_pdf`
  - `errHistSine` → `analyze_error_by_value` / `analyze_error_by_phase`
  - `errAutoCorrelation` → `analyze_error_autocorr`
  - `errEnvelopeSpectrum` → `analyze_error_envelope_spectrum`
  - `tomDecomp` → `analyze_decomposition_time` / `analyze_decomposition_polar`
  - `FGCalSine` → `calibrate_weight_sine`
  - And 20+ more function renamings

- **Module Structure**: Consolidated and reorganized for better maintainability
  - `fundamentals`: Sine fitting, frequency utils, unit conversions, FOM metrics, validation
  - `spectrum`: Single-tone, two-tone, polar analysis (extracted from aout)
  - `aout`: Analog error analysis (10+ functions)
  - `dout`: Digital calibration (3 functions)
  - `siggen`: Signal generator with non-idealities
  - `oversampling`: NTF analysis

- **Return Values**: All functions now return dictionaries instead of tuples
  - Old: `enob, sndr, sfdr, ... = analyze_spectrum(...)`
  - New: `result = analyze_spectrum(...); enob = result['enob']`

### Added
- **45 Ready-to-Run Examples** (up from 21) across 6 categories:
  - `01_basic/` - Fundamentals (2 examples)
  - `02_spectrum/` - FFT-Based Analysis (14 examples)
  - `03_generate_signals/` - Non-Ideality Modeling (6 examples)
  - `04_debug_analog/` - Error Characterization (13 examples)
  - `05_debug_digital/` - Calibration & Redundancy (5 examples)
  - `06_calculate_metric/` - Utility Functions (5 examples)

- **Enhanced Error Analysis Functions**:
  - `analyze_error_by_phase`: AM/PM decomposition
  - `analyze_error_spectrum`: Error frequency analysis
  - `analyze_decomposition_polar`: Polar harmonic visualization
  - `fit_static_nonlin`: Extract k2/k3 nonlinearity coefficients

- **Expanded Fundamentals Module**:
  - Comprehensive unit conversions (dB, power, voltage, frequency, NSD)
  - FOM calculations (Walden, Schreier)
  - Noise/jitter limit calculations
  - Data validation utilities (validate_aout_data, validate_dout_data)

- **Complete Documentation Overhaul**:
  - 15 detailed algorithm documentation pages (fit_sine_4param, analyze_spectrum, etc.)
  - Updated installation guide emphasizing examples
  - Enhanced quickstart guide with learning path
  - Updated API reference docs

- **CLI Improvements**:
  - `adctoolbox-get-examples`: One-command example deployment
  - Organized output directory structure

### Fixed
- **CRITICAL**: Full-scale range calculation - DC offset no longer affects signal power measurements
  - Changed `max_scale_range` from `np.max(np.abs(data))` to `np.max(data) - np.min(data)`
  - File: `_prepare_fft_input.py:51-52`
  - Impact: Signals with DC offset now show correct power (was off by up to 27 dB!)

- **CRITICAL**: Power correction factor - Signal power was 6 dB too low
  - Changed `power_correction` from `4.0` to `16.0`
  - File: `compute_spectrum.py:67`
  - Impact: All power-related metrics (signal power, NSD) now correct

- **CRITICAL**: In-band SFDR search - SFDR now respects OSR parameter for oversampled ADCs
  - Implemented search limitation to in-band range `[0, Fs/2/OSR]`
  - File: `compute_spectrum.py:311-327`
  - Impact: Proper Delta-Sigma ADC analysis with OSR > 1

- **CRITICAL**: Spectrum normalization - Fundamental peak now shows at 0 dBFS instead of -1.76 dB
  - Added spectrum normalization: `spec_normalized_db = spec_mag_db - spec_mag_db[bin_idx]`
  - File: `compute_spectrum.py:211-213, 391`
  - Impact: Clear, correct spectrum visualization aligned with MATLAB

### Changed
- Enhanced `compute_spectrum()` with `coherent_averaging` parameter
- Enhanced `plot_spectrum()` with `plot_harmonics_up_to` parameter (default: 3)
- Updated `plot_spectrum()`, `plot_spectrum_polar()`, and `plot_two_tone_spectrum()` parameter names for consistency
- All aout functions now use absolute imports (`from adctoolbox.common.*` instead of `from ..common.*`)
- All aout functions now include MATLAB counterpart documentation in module docstrings

---

## [0.2.1] - 2025-12-06

### Added
- 21 ready-to-run examples organized in 3 categories:
  - Basic (b01-b04): Foundation functions
  - Analog Analysis (a01-a14): Processing recovered signal
  - Digital Analysis (d01-d05): Processing digital codes
- `adctoolbox-get-examples` CLI command to copy examples to workspace
- CI workflow testing basic examples (b01-b04)
- Comprehensive examples README with 3-step Quick Start
- Examples organized in `python/src/adctoolbox/examples/`

### Fixed
- `spec_plot` return value mismatch in `exp_b02_spectrum.py` (was expecting 9 values, returns 8)
- `inl_dnl_from_sine` now clips data before histogram (matches MATLAB implementation)
- `inl_dnl_from_sine` gives correct tiny INL/DNL (±0.2 LSB) for ideal signals

### Changed
- CI now tests example execution instead of pytest
- `err_pdf` function now does sine fitting internally
- `extract_static_nonlin` returns only k2, k3 (k1 removed)
- Updated README.md with Python-first Quick Start
- Examples use standard parameters for consistency (N=2^13, Fs=800MHz, etc.)

## [0.2.0] - 2025-12-04

### Added
- Restructured test suite into `integration/`, `unit/`, and `compare/` directories
- Added hamming window support to `spec_plot.py`
- Enhanced comparison logging with relative error tracking
- Converted verify scripts to proper pytest format

### Fixed
- Window function mismatch in `enob_bit_sweep` (was using boxcar, should use hamming)
  - Error reduced from 5.73e-03 to 2.22e-07 (25,000× improvement!)
- Critical bug fixes in MATLAB code identified

### Changed
- Pythonic API for window types (string-based: 'hann', 'hamming', 'boxcar')
- Test organization now matches MATLAB structure (run_* vs verify_*)

## [0.1.0] - 2025-11-28

### Added
- Initial GitHub Actions CI setup with smoke tests
- Complete Python-MATLAB validation (100% pass rate)
- Toolset functions: `toolset_aout.py`, `toolset_dout.py`
- Validation functions: `validate_aout_data.py`, `validate_dout_data.py`
- Analysis functions: `bit_activity.py`, `weight_scaling.py`, `enob_bit_sweep.py`

### Fixed
- CSV format handler for MATLAB-Python compatibility
- Import system cleanup (removed complex path manipulation)

### Changed
- Moved tests from `python/src/adctoolbox/test/` to `python/tests/`
- Package size reduced from ~50 MB to ~2-5 MB
- Standardized MATLAB test suite with uniform patterns

## [0.0.1] - 2025-01-28

### Added
- Initial Python package structure
- Core analysis functions ported from MATLAB:
  - `spec_plot`, `spec_plot_phase`, `tom_decomp`
  - `err_hist_sine`, `err_pdf`, `err_auto_correlation`, `err_envelope_spectrum`
  - `sine_fit`, `find_bin`, `find_fin`, `alias`
  - `fg_cal_sine`, `inl_sine`, `overflow_chk`
- MATLAB implementation with 17 core functions
- Test dataset with 40+ CSV files
- Basic documentation

---

## Version Format

- **MAJOR.MINOR.PATCH** (Semantic Versioning)
- **MAJOR**: Breaking API changes
- **MINOR**: New features, backwards compatible
- **PATCH**: Bug fixes, backwards compatible

## Links

- PyPI: https://pypi.org/project/adctoolbox/
- GitHub: https://github.com/Arcadia-1/ADCToolbox
- Documentation: https://github.com/Arcadia-1/ADCToolbox/blob/main/README.md
