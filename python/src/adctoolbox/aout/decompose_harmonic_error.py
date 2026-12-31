"""Decompose ADC error into harmonic distortion and other errors.

This module provides pure computation functionality for extracting harmonic
components using least-squares fitting (LMS), strictly adhering to the
Single Responsibility Principle. No visualization is performed.
"""

import numpy as np
from typing import Any
from adctoolbox.aout._fit_sine_harmonics import _fit_sine_harmonics
from adctoolbox.fundamentals.fit_sine_4param import fit_sine_4param

def _contains_bool_or_complex(value) -> bool:
    """Return True if value (or any nested element) is boolean or complex."""
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_ or np.iscomplexobj(value):
            return True
        if value.dtype == object:
            return any(_contains_bool_or_complex(v) for v in value.ravel())
        return False
    if isinstance(value, (bool, np.bool_, complex, np.complexfloating)):
        return True
    if isinstance(value, (tuple, list)):
        return any(_contains_bool_or_complex(v) for v in value)
    raw = np.asarray(value)
    return raw.dtype == np.bool_ or np.iscomplexobj(raw)


def _resolve_scale_range(
    sig_avg: np.ndarray,
    max_scale_range: float | tuple[float, float] | list[float] | None,
) -> float:
    """Resolve full-scale peak-to-peak span matching ``compute_spectrum`` conventions.

    - ``None``: record peak-to-peak ``max(sig_avg) - min(sig_avg)`` (record-relative).
    - scalar: peak amplitude (half of full-scale span), so span = ``2 * max_scale_range``.
    - 2-sequence ``(min, max)``: full-scale span = ``max - min``.
    """
    if max_scale_range is None:
        return float(np.max(sig_avg) - np.min(sig_avg))

    if _contains_bool_or_complex(max_scale_range):
        raise ValueError(
            f"max_scale_range must be a real positive scalar or (min, max) pair, got {max_scale_range!r}"
        )

    if np.ndim(max_scale_range) > 0:
        arr = np.asarray(max_scale_range, dtype=float)
        if arr.ndim != 1 or arr.size != 2:
            raise ValueError(
                f"max_scale_range sequence must have 2 elements (min, max), got shape {arr.shape}"
            )
        lo, hi = float(arr[0]), float(arr[1])
        if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
            raise ValueError(f"max_scale_range (min, max) must be finite with max > min, got ({lo}, {hi})")
        return hi - lo

    peak = float(max_scale_range)
    if not np.isfinite(peak) or peak <= 0.0:
        raise ValueError(f"max_scale_range scalar peak must be finite and > 0, got {max_scale_range!r}")
    return 2.0 * peak


def decompose_harmonic_error(
    signal: np.ndarray,
    n_harmonics: int = 5,
    frequency: float = None,
    max_iterations: int = 100,
    tolerance: float = 1e-9,
    max_scale_range: float | tuple[float, float] | list[float] | None = None,
) -> dict[str, Any]:
    """Decompose ADC error into harmonic distortion and other errors using least-squares fitting.

    This is a pure calculation function that extracts harmonic components
    from ADC signal using least-squares fitting. Works directly in the signal's
    original units without normalization.

    Parameters
    ----------
    signal : np.ndarray
        Input ADC signal, shape (N,) for single run or (M, N) for M runs
        For multi-run data, runs are averaged before decomposition
    n_harmonics : int, optional
        Number of harmonics to extract (default: 5)
    frequency : float, optional
        Normalized fundamental frequency (0 to 0.5). If None, auto-detected.
    max_iterations : int, default=100
        Maximum frequency-refinement iterations passed to fit_sine_4param;
        refinement stops early once it converges.
    tolerance : float, default=1e-9
        Frequency-refinement convergence threshold passed to fit_sine_4param.
    max_scale_range : float or tuple[float, float], optional
        Full-scale reference used as the 0 dB denominator for ``magnitudes_db``
        and ``noise_db`` (matching ``compute_spectrum`` conventions):
        - scalar: peak amplitude (half of full-scale span, e.g. ``1.0`` for ``[-1, 1]``).
        - ``(min, max)`` pair: explicit full-scale limits (span ``max - min``).
        - ``None`` (default): uses the record's own peak-to-peak span
          ``max(sig_avg) - min(sig_avg)``, making ``magnitudes_db`` and
          ``noise_db`` relative to the record peak-to-peak rather than a fixed
          converter full scale.

    Returns
    -------
    dict
        Dictionary containing decomposition results:

        - 'magnitudes': np.ndarray, shape (n_harmonics,)
            Peak-to-peak magnitude (2*A) of each harmonic (1 to n_harmonics)
        - 'phases': np.ndarray, shape (n_harmonics,)
            Phase of each harmonic in radians (relative to fundamental)
        - 'magnitudes_db': np.ndarray, shape (n_harmonics,)
            Magnitude in dB relative to ``reference_scale_range`` (dBFS when
            ``max_scale_range`` is provided; relative to record peak-to-peak
            when ``max_scale_range`` is None)
        - 'residual_rms': float
            RMS power of residual noise
        - 'noise_db': float
            Residual noise floor in dB relative to ``reference_scale_range``
        - 'reference_scale_range': float
            Full-scale peak-to-peak denominator used for ``magnitudes_db`` and ``noise_db``
        - 'fundamental_freq': float
            Fundamental frequency used for decomposition (normalized, 0 to 0.5)
        - 'noise_residual': np.ndarray, shape (N,)
            Residual signal after removing all harmonics (centered at 0, no DC)
        - 'reconstructed_signal': np.ndarray, shape (N,)
            Reconstructed signal with all harmonics (includes DC offset)
        - 'fundamental_signal': np.ndarray, shape (N,)
            Reconstructed fundamental component only (includes DC offset)
        - 'harmonic_signal': np.ndarray, shape (N,)
            Reconstructed harmonic components 2nd to nth (centered at 0, no DC)

    Notes
    -----
    Algorithm:
    1. Average multiple runs if provided
    2. Normalize signal to full scale
    3. Find or use the provided fundamental frequency via 4-parameter sine fit
    4. Build sine/cosine basis for harmonics: cos(k*ω*t), sin(k*ω*t)
    5. Solve least squares: W = (A^T A)^(-1) A^T * signal
    6. Extract magnitude and phase for each harmonic (vectorized)
    7. Rotate phases relative to fundamental (vectorized)
    8. Calculate residual and noise floor

    Phase Convention:
    - Phases are relative to fundamental
    - Each harmonic phase = phase_of_harmonic - (phase_of_fundamental * harmonic_order)
    - Wrapped to [-π, π]
    """

    # Convert to numpy array and ensure 2D shape (M runs x N samples)
    signal = np.atleast_2d(signal)
    if signal.shape[1] == 1:  # Handle (N, 1) shape
        signal = signal.T

    # Average all runs
    sig_avg = np.mean(signal, axis=0)

    # Remove DC component
    dc_offset = np.mean(sig_avg)
    sig_zero_mean = sig_avg - dc_offset

    # Find or refine the fundamental frequency using fit_sine_4param
    fit_result = fit_sine_4param(
        sig_zero_mean,
        frequency_estimate=frequency,
        max_iterations=max_iterations,
        tolerance=tolerance,
    )
    fundamental_freq = fit_result['frequency']

    # Use fit_sine_harmonics as the core math kernel for least-squares fitting
    # Include DC term to capture any residual numerical bias and avoid offset in residual
    include_dc = True
    W, signal_reconstructed, basis_matrix, phase = _fit_sine_harmonics(
        sig_zero_mean,
        freq=fundamental_freq,
        order=n_harmonics,
        include_dc=include_dc
    )

    # Reconstruct fundamental only (1st harmonic)
    # Handle both include_dc=True and include_dc=False cases
    if include_dc:
        # W layout: [DC, cos(H1), sin(H1), cos(H2), sin(H2), ..., cos(Hn), sin(Hn)]
        fundamental_signal = basis_matrix[:, 0] * W[0] + basis_matrix[:, 1] * W[1] + basis_matrix[:, 2] * W[2]
    else:
        # W layout: [cos(H1), sin(H1), cos(H2), sin(H2), ..., cos(Hn), sin(Hn)]
        fundamental_signal = basis_matrix[:, 0] * W[0] + basis_matrix[:, 1] * W[1]

    # Reconstruct harmonics by difference
    # This ensures: signal = fundamental + harmonic + residual exactly
    harmonic_signal = signal_reconstructed - fundamental_signal

    # Calculate residual (noise)
    noise_residual = sig_zero_mean - signal_reconstructed

    # Add DC back to reconstructed signals to match original signal scale
    fundamental_signal = fundamental_signal + dc_offset
    reconstructed_signal = signal_reconstructed + dc_offset
    # Note: harmonic_signal and noise_residual remain centered at 0 (no DC added)

    # Calculate noise metrics in original signal units
    residual_rms = float(np.sqrt(np.mean(noise_residual**2)))
    reference_scale_range = _resolve_scale_range(sig_avg, max_scale_range)
    denom = max(reference_scale_range, 1e-30)
    # Equivalent sine peak-to-peak for RMS noise is 2*sqrt(2)*rms, matching
    # magnitudes = 2*A (peak-to-peak) relative to reference_scale_range.
    noise_db = float(20 * np.log10(max(residual_rms * 2 * np.sqrt(2), 1e-30) / denom))

    # Extract magnitude and phase for each harmonic from coefficients (vectorized).
    # Since a*cos(h*wt) + b*sin(h*wt) = R*cos(h*wt + phi) with phi = atan2(-b, a),
    # the complex phasor with angle phi is a - 1j*b.
    if include_dc:
        # W layout: [DC, cos(H1), sin(H1), cos(H2), sin(H2), ..., cos(Hn), sin(Hn)]
        # Coefficients are interleaved: cos at odd indices, sin at even indices (after DC)
        cos_coeffs = W[1:2*n_harmonics:2]  # W[1], W[3], W[5], ..., W[2*n_harmonics-1]
        sin_coeffs = W[2:2*n_harmonics+1:2]  # W[2], W[4], W[6], ..., W[2*n_harmonics]
    else:
        # W layout: [cos(H1), sin(H1), cos(H2), sin(H2), ..., cos(Hn), sin(Hn)]
        # Coefficients are interleaved: cos at even indices, sin at odd indices
        cos_coeffs = W[0:2*n_harmonics:2]  # W[0], W[2], W[4], ..., W[2*n_harmonics-2]
        sin_coeffs = W[1:2*n_harmonics:2]  # W[1], W[3], W[5], ..., W[2*n_harmonics-1]

    coeffs = cos_coeffs - 1j * sin_coeffs
    magnitudes = np.abs(coeffs) * 2
    phases = np.angle(coeffs)

    # Phase rotation: make phases relative to fundamental (vectorized)
    # Each harmonic's phase = phase_of_harmonic - (phase_of_fundamental * harmonic_order)
    fundamental_phase = phases[0]
    harmonic_order = np.arange(1, n_harmonics + 1)
    phases = phases - fundamental_phase * harmonic_order

    # Wrap phases to [-pi, pi]
    phases = (phases + np.pi) % (2 * np.pi) - np.pi

    # Convert to dB relative to reference_scale_range
    magnitudes_db = 20 * np.log10(magnitudes / denom + 1e-20)

    return {
        'magnitudes': magnitudes,
        'phases': phases,
        'magnitudes_db': magnitudes_db,
        'residual_rms': residual_rms,
        'noise_db': noise_db,
        'reference_scale_range': float(reference_scale_range),
        'fundamental_freq': fundamental_freq,
        'noise_residual': noise_residual,
        'reconstructed_signal': reconstructed_signal,
        'fundamental_signal': fundamental_signal,
        'harmonic_signal': harmonic_signal,
    }
