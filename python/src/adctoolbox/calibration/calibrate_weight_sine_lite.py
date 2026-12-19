"""Minimal ADC calibration using sinewave input at known frequency."""

import numpy as np
from scipy.linalg import lstsq
from adctoolbox.calibration._calibration_filter import (
    _make_calibration_filter,
    _validate_real_scalar,
)

def calibrate_weight_sine_lite(
    bits: np.ndarray,
    freq: float,
    *,
    osr: float = 1,
    filter_stopband_db: float | None = None,
) -> np.ndarray:
    """
    Minimal calibration at known frequency. Returns normalized weights.
    Expects well-conditioned binary data (N samples x M bits).

    The returned weights are in the same solver-unit-sine convention as
    ``calibrate_weight_sine``: the fitted fundamental sine magnitude is fixed
    to one for identifiability. Apply an explicit scale factor before using
    the reconstructed waveform for physical dBFS or NSD interpretation.

    ``osr > 1`` fits a lowpass-filtered residual, using the same finite-record
    FIR as ``calibrate_weight_sine``. Filter both the bit columns and the
    sine/DC reference; returned weights still apply to the original bits.
    The default ``osr=1`` preserves the unfiltered solve. Use
    ``filter_stopband_db`` (40–200 dB, requires ``osr > 1``) when deeper
    stopband attenuation than the default beta=8.6 (~88 dB at 1.5*fc, ~92 dB
    peak sidelobes >= 1.7*fc) Kaiser FIR is needed. Unlike
    ``calibrate_weight_sine``, this minimal solver performs no rank-deficiency
    or in-band observability patching and expects bit columns to be well-
    conditioned both full-band and in-band.
    """
    if freq is None:
        raise ValueError(
            "freq must be normalized Fin/Fs in (0, 0.5); got None. "
            "If you have Fin in Hz, pass freq=Fin/Fs instead."
        )
    freq_val = _validate_real_scalar(freq, "freq")
    if freq_val <= 0.0 or freq_val >= 0.5:
        raise ValueError(
            f"freq must be normalized Fin/Fs in (0, 0.5); got {freq}. "
            f"If you have Fin in Hz, pass freq=Fin/Fs instead."
        )
    freq = freq_val
    bits_arr = np.asarray(bits, dtype=float)
    if bits_arr.ndim != 2 or bits_arr.shape[0] == 0 or bits_arr.shape[1] == 0:
        raise ValueError(
            f"bits must be a non-empty 2D array (n_samples, n_bits); got shape {bits_arr.shape}."
        )
    if not np.all(np.isfinite(bits_arr)):
        raise ValueError("bits must contain only finite values (no NaN or Inf).")
    n_samples, bit_width = bits_arr.shape
    fit_filter = _make_calibration_filter(
        osr, [n_samples], stopband_db=filter_stopband_db
    )
    if fit_filter is not None:
        fit_filter.validate_frequencies(freq)

    # Build fundamental basis
    t = np.arange(n_samples)
    phase = 2.0 * np.pi * freq * t
    cos_basis = np.cos(phase)
    sin_basis = np.sin(phase)

    # The fundamental's overall scale is not identifiable, so one of its two
    # coefficients is fixed to one. Fixing the cosine fails when the input has
    # (almost) no cosine component, e.g. a sine starting at zero phase, and
    # fixing the sine fails for a pure cosine. Solve both and keep the
    # better-conditioned one, as calibrate_weight_sine does.
    offset_col = np.ones((n_samples, 1))
    bits_block = bits_arr
    if fit_filter is not None:
        # Filter the static and trigonometric columns once and reuse across
        # both quadrature gauges.
        bits_block = fit_filter.apply(bits_block)
        offset_col = fit_filter.apply(offset_col)
        cos_basis = fit_filter.apply(cos_basis)
        sin_basis = fit_filter.apply(sin_basis)

    def solve(unity_basis, other_basis):
        A = np.column_stack([bits_block, offset_col, other_basis])
        b = -unity_basis
        if fit_filter is not None and len(b) <= A.shape[1]:
            raise ValueError("Too few samples remain after calibration filtering for the fit.")
        solution, _, _, _ = lstsq(A, b)
        return solution, np.linalg.norm(A @ solution - b)

    coeffs, residual = solve(cos_basis, sin_basis)
    coeffs_sin, residual_sin = solve(sin_basis, cos_basis)
    if residual_sin < residual:
        coeffs = coeffs_sin

    # Extract weights and normalization
    weights_raw = coeffs[:bit_width]
    other_coeff = coeffs[-1]
    norm_factor = np.sqrt(1.0 + other_coeff**2)
    weights = weights_raw / norm_factor

    # Polarity correction (ensure positive sum)
    if np.sum(weights) < 0:
        weights = -weights

    return weights
