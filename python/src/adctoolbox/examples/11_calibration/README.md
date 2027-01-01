# Background Calibration Examples

Runnable zero-argument examples covering PN-dither background calibration
(`exp_cal01`, `exp_cal08`) and blind Split-ADC background bit-weight calibration
(`exp_cal13`). Public APIs live in `adctoolbox.calibration` (and top-level
`adctoolbox`): `DitherGainTracker`, `DitherHDCTracker`, `apply_dither_gain`,
`calibrate_weight_split_adc`, and `SplitADCCalibrator`.

## Scripts

| Script | Topic |
|---|---|
| `exp_cal01_dither_background.py` | Binary-PN interstage gain tracking (`DitherGainTracker`) under gain drift and transient rail overload |
| `exp_cal08_hdc_background.py` | Three-PN pipeline HDC (`DitherHDCTracker`) — floating-point vs. 28-bit fixed-point with gain, cubic, memory, and DAC mismatch |
| `exp_cal13_split_adc_background.py` | Blind Split-ADC background bit-weight calibration (`SplitADCCalibrator`, RLS vs. NLMS) under wideband input |

## Running

Every script runs directly with zero arguments and saves its figure into
`output/`:

```bash
python 11_calibration/exp_cal01_dither_background.py
python 11_calibration/exp_cal08_hdc_background.py
python 11_calibration/exp_cal13_split_adc_background.py
```

## Key Model Assumptions & Limits

- **Injection point matters**: PN must enter *after* the coarse decision and
  *before* the residue amplifier so correlation sees the analog gain and
  nonlinearity without perturbing the coarse code.
- **Scale identifiability**: Correlation identifies `G * a` (product of gain
  and probe amplitude); unknown probe-amplitude error biases recovered gain.
- **Causal rail holds**: Trackers consume only observable outputs, codes, and
  known PN signs, freezing updates on backend rail clipping or out-of-range
  estimates rather than selecting unclipped subsets.
- **HDC window & inverse limits**: `DitherHDCTracker` updates from single
  non-averaged windows (default `2^24` samples; `exp_cal08` sweeps two-window
  updates across `2^14`–`2^17` for fast pure-Python runtime—install
  `adctoolbox[accel]` for Numba speedups on `2^20`–`2^24` windows where
  3rd-order moment noise drops further). Its cubic approximate inverse caps
  SNDR when `|cubic / gain|` is large even with exact parameters.
