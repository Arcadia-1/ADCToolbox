# Oversampling Examples

These examples demonstrate oversampling workflows. Examples 01–03 use
MATLAB-compatible analysis helpers; examples 04–05 demonstrate Python
oversampled weight calibration, diagnostics, and physical boundaries; example
06 compares multi-bit Delta-Sigma DEM / DWA mismatch shaping against
oversampled digital weight calibration.

- `exp_o01_noise_shaping_spectrum.py` - Generate a noise-shaped signal and analyze it with OSR.
- `exp_o02_ifilter_band_analysis.py` - Use `ifilter` to isolate the signal band.
- `exp_o03_ntf_and_osr_sweep.py` - Compare theoretical NTF gain (`ntf_analyzer`) with a measured performance-vs-OSR sweep (`sweep_performance_vs_osr`).
- `exp_o04_inband_weight_calibration.py` - Compare full-band and in-band weight
  fitting on a 6-bit SAR with ideal second-order residue feedback and mismatched
  DAC weights. Freeze weights and evaluate a different capture. Saves full-band
  and zoomed spectra, weight errors, and JSON metrics. Use `--output DIR` to
  choose an output directory.
- `exp_o05_oversampling_calibration_limits_and_diagnostics.py` - Probe four
  practical oversampled calibration regimes: configurable stopband attenuation
  under a near-band-edge out-of-band blocker (`filter_stopband_db`), single-tone
  frequency placement identifiability across `(0, 0.5/osr)`, post-filter in-band
  conditioning diagnostics (normal NS-SAR, DWA thermometer, out-of-band Nyquist
  column, in-band collinearity), and automatic frequency estimation under
  reversed/scrambled bit order and weak signals.
- `exp_o06_dwa_dem_vs_calibration.py` - Compare multi-bit Delta-Sigma feedback
  DAC mismatch mitigation strategies (static thermometer, Random DEM, DWA,
  Bi-DWA, FILO-DWA, and oversampled digital weight calibration via
  `calibrate_weight_sine(..., osr=32)`) on a closed-loop 2nd-order 16-element
  modulator with 1% unit-element mismatch, reporting SNDR, SFDR, and switching
  activity side by side.

