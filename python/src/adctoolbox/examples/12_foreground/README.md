# Foreground Calibration Examples

Runnable examples covering zero-reference histogram INL-LUT calibration
(`exp_cal12`) and supervised foreground correction (`exp_cal03`–`exp_cal11`,
fitting digital polynomial or residual-MLP maps to supplied references and
freezing them for normal operation). Public APIs live in
`adctoolbox.calibration` (`fit_inl_lut`, `apply_inl_lut`,
`build_calibration_features`, `fit_calibration_polynomial`,
`fit_calibration_mlp`, `apply_calibration`).

## Scripts

| Script | Topic |
|---|---|
| `exp_cal03_foreground_nonlinear.py` | Repository static nonlinearity and memory models with polynomial/MLP correction |
| `exp_cal05_foreground_excitation.py` | Matched-budget single-tone vs. mixed-excitation comparison (pass `--retrain-mlp` to retrain MLP) |
| `exp_cal10_foreground_bitweights.py` | Matched-reference bit-weight fitting vs. sine calibration (`SNDR`/`SFDR` on binary & redundant SAR) |
| `exp_cal11_combined_foreground.py` | Combined capacitor mismatch and front-end nonlinearity, standalone vs. cascaded correction |
| `exp_cal12_inl_lut_calibration.py` | Zero-reference histogram INL-LUT calibration (full & compressed PWL LUT vs. polynomial fit) |

Independent frozen replay checks (`audit_foreground_transfer.py`,
`audit_repository_foreground.py`, `audit_foreground_bitweights.py`,
`audit_combined_foreground.py`) verify saved manifests, split separation, and
frozen-model inference metrics from run outputs.

## Running

Every `exp_cal*.py` script runs directly with zero arguments:

```bash
python 12_foreground/exp_cal12_inl_lut_calibration.py
python 12_foreground/exp_cal03_foreground_nonlinear.py
```

- `exp_cal03`–`exp_cal11` use fast defaults (refreshing `output/<name>/`, with
  `exp_cal05` auto-generating its default baseline when needed) and accept
  `--full` for full multi-seed sweeps and `--output DIR` for immutable archival
  runs.
- `exp_cal12_inl_lut_calibration.py` is a fast standalone script saving to
  `output/exp_cal12_inl_lut_calibration.png`.

## Protocol Scope & Assumptions

- **Supplied aligned references**: Supervised foreground fits require explicit,
  aligned training/validation references; reference error maps directly into
  calibration error. Normal operation evaluates the frozen digital map without
  references or online adaptation.
- **Digital parameters, not physical estimates**: Polynomial and MLP weights
  are digital inverse-correction parameters, not identified capacitor weights
  or amplifier gains.
- **Coverage & extrapolation**: Multi-tone and off-grid generalization depend
  on training excitation coverage; `outside_training_range` flags per-feature
  marginal excursion, not full joint coverage.
- **Stream state**: Pass the returned `state` across contiguous blocks of one
  capture and reset `state=None` for independent records; never concatenate
  unrelated records before building history features.
