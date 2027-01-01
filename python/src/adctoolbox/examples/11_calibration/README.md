# Background Calibration Examples

Runnable behavioral examples covering PN-dither background calibration
(`exp_cal01`–`exp_cal09`) and blind Split-ADC background bit-weight calibration
(`exp_cal13`). Detailed mathematical derivations and archived measurement tables
live in [`docs/experiments/`](https://github.com/Arcadia-1/ADCToolbox/tree/main/docs/experiments).

## Scripts

| Script | Topic |
|---|---|
| `exp_cal01_dither_background.py` | Binary-PN interstage gain tracking (`DitherGainTracker`) vs. frozen sine-fit baseline |
| `exp_cal02_dither_coverage.py` | Subtractive randomization, gain, memory, capacitor mismatch, and nonlinear moment identification |
| `exp_cal06_joint_dither.py` | Joint gain/memory/capacitor/nonlinearity identification, ablations, and headroom checks |
| `exp_cal07_joint_convergence.py` | Fixed-amplitude sample-budget, finite-correlation variance, and estimator coupling diagnostics |
| `exp_cal08_hdc_fixed.py` | Three-PN HDC (`DitherHDCTracker`), fixed-point arithmetic, and memory/DAC extensions |
| `exp_cal09_pn_architectures.py` | Common three-PN probe across Pipeline, redundant SAR, TI timing, and Delta-Sigma controls |
| `exp_cal13_split_adc_background.py` | Blind Split-ADC background bit-weight calibration (`SplitADCCalibrator`, RLS vs. NLMS) under wideband input |

Helper modules (`hdc_small_signal.py`, `hdc_correlation.py`, `dither_gain.py`,
`pipeline_dither_model.py`, `dither_mechanisms.py`, `joint_dither_model.py`,
`hdc_fixed.py`, `pn_architectures.py`) are example-local behavioral plants and
diagnostics; public APIs live in `adctoolbox.calibration`.

## Running

Every `exp_cal*.py` script runs directly with zero arguments:

```bash
python 11_calibration/exp_cal01_dither_background.py
python 11_calibration/exp_cal13_split_adc_background.py
```

- `exp_cal01`–`exp_cal09` use a fast single-seed default (refreshing
  `output/<name>/`) and accept `--full` for multi-seed sweeps and
  `--output DIR` for immutable archival directories.
- `exp_cal13_split_adc_background.py` saves directly to
  `output/exp_cal13_split_adc_background.png`.

## Key Model Assumptions & Limits

- **Injection point matters**: PN must enter *before* the error mechanism being
  identified (e.g., after coarse quantization and before the residue amplifier)
  so correlation sees the physical gain/nonlinearity error without affecting
  the coarse decision.
- **Scale identifiability**: Correlation identifies `G * a` (product of gain
  and probe amplitude), so unknown probe-amplitude error biases recovered gain.
- **Causal operation & rail holds**: Trackers consume only observable outputs,
  codes, and known PN signs (never true input or gain), and freeze updates on
  rail clipping or out-of-range estimates rather than selecting unclipped
  subsets.
- **HDC window & inverse limits**: `DitherHDCTracker` updates from single
  non-averaged windows (default `2^24` samples); its cubic approximate inverse
  caps SNDR when `|k/g|` is large even with exact parameters. See
  [`docs/experiments/dither-results.md`](https://github.com/Arcadia-1/ADCToolbox/blob/main/docs/experiments/dither-results.md),
  [`hdc-model-basis.md`](https://github.com/Arcadia-1/ADCToolbox/blob/main/docs/experiments/hdc-model-basis.md),
  and [`hdc-physical-state-and-phases.md`](https://github.com/Arcadia-1/ADCToolbox/blob/main/docs/experiments/hdc-physical-state-and-phases.md)
  for full derivations and resource accounting.
