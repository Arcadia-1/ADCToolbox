# Supervised foreground correction

Read packaged `12_foreground/README.md` for protocol assumptions, zero-reference
vs. supervised choices, and example scripts. Learned polynomial/MLP weights are
digital inverse-correction parameters, not physical ADC capacitor weights or
amplifier gains. Training requires explicit aligned references (reference error
maps directly into calibration error); normal operation evaluates the frozen map
with no references and no online adaptation.

- **Low-dimensional smooth static or dynamic nonlinearity**: start with
  `fit_calibration_polynomial` (truncated Volterra series when paired with
  `build_calibration_features(..., history=H)`) — fast, convex, deterministic.
- **Strong non-polynomial saturation or higher-dimensional memory**: use
  `fit_calibration_mlp` (one-hidden-layer `tanh` residual MLP solved with
  Golub-Pereyra Variable Projection + L-BFGS-B; pure NumPy/SciPy, JSON-serializable).
- **Zero-reference static/segmented nonlinearity**: prefer `fit_inl_lut` /
  `apply_inl_lut` (`12_foreground/exp_cal12_inl_lut_calibration.py`).
- **Examples**:
  - `12_foreground/exp_cal03_foreground_poly_vs_mlp.py` — Volterra polynomial vs.
    VarPro MLP on dynamic settling (`apply_incomplete_sampling`) and soft-clipping
    memory.
  - `12_foreground/exp_cal11_combined_bitweight_and_nonlin.py` — cascaded
    redundant-SAR bit-weight calibration (`calibrate_weight_sine`) followed by
    polynomial/MLP nonlinear inverse.

`fit_static_nonlin` characterizes forward distortion; use
`fit_calibration_polynomial` or `fit_calibration_mlp` for a trained direct
inverse. Pass the dict returned by `build_calibration_features` directly to both
the fitters and `apply_calibration` so `(channels, history)` layout mismatches
are caught automatically:

```python
from adctoolbox.calibration import (
    build_calibration_features, fit_calibration_polynomial,
    fit_calibration_mlp, apply_calibration,
)

train = build_calibration_features(training_output, history=3)
valid = build_calibration_features(validation_output, history=3)
test = build_calibration_features(test_output, history=3)
train_reference = training_reference[train["sample_indices"]]
valid_reference = validation_reference[valid["sample_indices"]]

poly = fit_calibration_polynomial(train, train_reference, degree=3)
mlp = fit_calibration_mlp(
    train, train_reference,
    validation_features=valid, validation_reference=valid_reference,
    hidden_units=16, max_iterations=200, seed=11,
)
corrected = apply_calibration(test, poly["model"])
corrected_mlp = apply_calibration(test, mlp["model"])
```

`corrected["calibrated_signal"]` is in the reference's units and aligns with
`test["sample_indices"]`. Model dicts are directly JSON-serializable.
`outside_training_range` flags marginal per-feature excursions without clipping.
Features are ordered current-first, then lag-1, lag-2, etc. For contiguous
stream blocks, pass the returned `state` to the next call; reset `state=None`
for every independent waveform and never concatenate unrelated records before
building history features.

The supervised snippet is exercised by `tests/integration/test_user_guide_skill_examples.py`.
