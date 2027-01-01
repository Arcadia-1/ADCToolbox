# Foreground Calibration Examples

Runnable zero-argument examples covering zero-reference histogram INL-LUT
calibration (`exp_cal12`) and supervised foreground correction (`exp_cal03`,
`exp_cal11`). Public APIs live in `adctoolbox.calibration` (`fit_inl_lut`,
`apply_inl_lut`, `build_calibration_features`, `fit_calibration_polynomial`,
`fit_calibration_mlp`, `apply_calibration`).

## Scripts

| Script | Topic |
|---|---|
| `exp_cal03_foreground_poly_vs_mlp.py` | Volterra polynomial vs. VarPro residual MLP across dynamic settling and non-polynomial soft-clipping memory |
| `exp_cal11_combined_bitweight_and_nonlin.py` | Cascaded redundant-SAR bit-weight calibration (`calibrate_weight_sine`) + downstream polynomial/MLP nonlinear inverse |
| `exp_cal12_inl_lut_calibration.py` | Zero-reference histogram INL-LUT calibration (full & compressed PWL LUT vs. polynomial fit) |

## Running

Every script runs directly with zero arguments and saves its figure into
`output/`:

```bash
python 12_foreground/exp_cal12_inl_lut_calibration.py
python 12_foreground/exp_cal03_foreground_poly_vs_mlp.py
python 12_foreground/exp_cal11_combined_bitweight_and_nonlin.py
```

## Protocol Scope & Assumptions

- **Zero-reference vs. supervised**: `fit_inl_lut` and `calibrate_weight_sine`
  require no external reference channel. `fit_calibration_polynomial` and
  `fit_calibration_mlp` require aligned training (and for MLP, validation)
  references; reference error maps directly into calibration error. Normal
  operation evaluates the frozen digital map without references or adaptation.
- **Choosing polynomial vs. MLP**: Use `fit_calibration_polynomial` (truncated
  Volterra series) first for low-dimensional smooth static or dynamic
  nonlinearity (fast, convex, deterministic). Use `fit_calibration_mlp`
  (Variable-Projection tanh residual MLP) when distortion is strongly
  non-polynomial (soft saturation) or higher-dimensional memory causes the
  total-degree polynomial basis $\binom{D+d}{d}$ to explode.
- **Stream state & layout safety**: Pass the dict returned by
  `build_calibration_features` directly to the fitters and `apply_calibration`
  so `(channels, history)` layout mismatches are rejected automatically. Pass
  returned `state` across contiguous blocks of one capture and reset
  `state=None` for independent records.
