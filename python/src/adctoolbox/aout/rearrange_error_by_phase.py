"""Rearrange error by phase using AM/PM separation (driver layer).

Dual-track parallel design:
- Path A (Raw): Fit all N samples → highest precision AM/PM values + r_squared_raw
- Path B (Binned): Compute binned statistics → visualization
- Cross-validation: Use Path A coeffs to predict Path B trend → r_squared_binned
"""

import warnings
import numpy as np

from adctoolbox.fundamentals.fit_sine_4param import fit_sine_4param
from adctoolbox.aout._fit_diagnostics import extract_fit_diagnostics
from adctoolbox.aout._fit_error_phase import _fit_error_phase

def rearrange_error_by_phase(
    signal: np.ndarray,
    norm_freq: float = None,
    n_bins: int = 100,
    include_base_noise: bool = True,
    max_iterations: int = 100,
    tolerance: float = 1e-9,
    return_fit: bool = False,
    known_base_noise_rms_v: float | None = None,
) -> dict[str, np.ndarray]:
    """Rearrange error by phase using dual-track AM/PM separation.

    Parameters
    ----------
    signal : np.ndarray
        Input signal, 1D numpy array.
    norm_freq : float, optional
        Normalized frequency (f/fs), range 0-0.5. If None, auto-detected via FFT.
    n_bins : int, default=100
        Number of phase bins for visualization.
    include_base_noise : bool, default=True
        Include base noise floor in fitting model.
        Note on identifiability: from a single sine capture,
        ``e_rand²(φ) = a² cos²φ + p² sin²φ + n² = A cos(2φ) + B`` determines only
        two observables, ``A = (a² - p²)/2`` and ``B = (a² + p²)/2 + n²``.
        When ``include_base_noise=True`` and ``known_base_noise_rms_v`` is None,
        any equal AM/PM overlap ``min(a², p²)`` is mathematically
        indistinguishable from isotropic base noise ``n²``; the decomposition
        therefore reports net excess AM/PM above the flat floor
        ``sqrt(min(a², p²) + n²)`` together with exact identifiable observables
        and tight lower/upper bounds on true AM, PM, and base noise. Supply
        ``known_base_noise_rms_v`` (from an independent measurement) or set
        ``include_base_noise=False`` to uniquely close the 3-parameter model.
    max_iterations : int, default=100
        Maximum frequency-refinement iterations passed to fit_sine_4param;
        refinement stops early once it converges.
    tolerance : float, default=1e-9
        Frequency-refinement convergence threshold passed to fit_sine_4param.
    return_fit : bool, default=False
        If True, include scalar sine-fit diagnostics under result['fit'].
    known_base_noise_rms_v : float, optional
        Independently measured isotropic base noise RMS (in signal units, >= 0).
        When provided, closes the 3-parameter model so AM and PM are uniquely
        identified as ``sqrt(max(0, (B ± A) - n²))``.

    Returns
    -------
    dict
        Numerics (from raw fitting):
            total_rms_v: Full sine-fit residual RMS ``sqrt(mean(error²))``
                (includes both deterministic phase-locked distortion and random noise).
            deterministic_rms_v: Phase-locked deterministic error RMS
                (orthogonal complement of ``random_noise_rms_v``).
            random_noise_rms_v: Phase-centered random residual RMS
                ``sqrt(mean(random_error²))``.
            am_noise_rms_v, am_relative, pm_noise_rms_v, pm_noise_rms_rad,
            base_noise_rms_v: Component estimates under ``identifiable_assumption``
                (excess AM/PM and flat floor when ``include_base_noise=True``
                without ``known_base_noise_rms_v``; exact closed estimates when
                ``known_base_noise_rms_v`` is supplied or ``include_base_noise=False``).
        Identifiable observables and bounds:
            cos2phi_coeff_v2: ``A = (a² - p²)/2``.
            mean_random_var_v2: ``B = (a² + p²)/2 + n²``.
            excess_am_rms_v, excess_pm_rms_v, excess_pm_rms_rad, flat_floor_rms_v.
            am_noise_rms_bounds_v, pm_noise_rms_bounds_v, base_noise_rms_bounds_v:
                ``(lower, upper)`` tuples giving tight feasible intervals.
            identifiable_assumption: ``'excess_over_flat_floor'``,
                ``'known_base_noise'``, or ``'zero_base_noise'``.
        Validation (dual R²):
            r_squared_raw: AM/PM energy ratio in total noise (typically low, ~0.05)
            r_squared_binned: Model fit quality on binned trend (typically high, ~0.95)
        Visualization (binned):
            bin_error_rms_v, bin_error_mean_v, phase_bin_centers_rad, bin_counts
        Metadata:
            amplitude, dc_offset, norm_freq, fitted_signal, error, phase,
            optional fit diagnostics
    """
    if known_base_noise_rms_v is not None:
        raw_known = np.asarray(known_base_noise_rms_v)
        if (
            isinstance(known_base_noise_rms_v, (bool, np.bool_, complex, np.complexfloating))
            or raw_known.dtype == np.bool_
            or np.iscomplexobj(raw_known)
            or raw_known.ndim > 0
        ):
            raise ValueError(
                f"known_base_noise_rms_v must be a non-negative real scalar float, got {known_base_noise_rms_v!r}"
            )
        known_base_noise_rms_v = float(known_base_noise_rms_v)
        if not np.isfinite(known_base_noise_rms_v) or known_base_noise_rms_v < 0.0:
            raise ValueError(
                f"known_base_noise_rms_v must be finite and >= 0, got {known_base_noise_rms_v!r}"
            )
        if not include_base_noise and known_base_noise_rms_v > 0.0:
            raise ValueError(
                "Cannot specify positive known_base_noise_rms_v when include_base_noise=False"
            )

    signal = np.asarray(signal).flatten()
    n_samples = len(signal)

    # ===== Step 1: Fit fundamental sinewave (Cosine basis) =====
    # fit_sine_4param: y = A*cos(wt) + B*sin(wt) + C
    # phase = atan2(-B, A), so fitted = amplitude * cos(wt + phase)
    fit_result = fit_sine_4param(
        signal,
        frequency_estimate=norm_freq,
        max_iterations=max_iterations,
        tolerance=tolerance,
    )
    fitted_signal = fit_result['fitted_signal']
    amplitude = fit_result['amplitude']
    dc_offset = fit_result['dc_offset']

    # Compute phase for each sample: phase = 2*pi*f*t + phase_offset
    t = np.arange(n_samples)
    freq = fit_result['frequency']
    phase_offset = fit_result['phase']
    phase = 2 * np.pi * freq * t + phase_offset

    # Report the frequency the fit ended on, which is what the phase axis
    # uses, not the caller's initial estimate.
    norm_freq = freq

    error = signal - fitted_signal
    phase_wrapped = np.mod(phase, 2 * np.pi)

    # ===== Step 2: Binned deterministic mean & random-error separation =====
    bin_width = 2 * np.pi / n_bins
    bin_indices = np.floor(phase_wrapped / bin_width).astype(int)
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    bin_counts = np.bincount(bin_indices, minlength=n_bins).astype(float)
    bin_sum = np.bincount(bin_indices, weights=error, minlength=n_bins)

    with np.errstate(divide='ignore', invalid='ignore'):
        bin_error_mean_v = np.where(bin_counts > 0, bin_sum / bin_counts, np.nan)

    # Remove the deterministic phase-locked error (harmonics / static NL) before
    # estimating random AM/PM/base noise variance (matches MATLAB errsin.m).
    det_error = np.where(np.isfinite(bin_error_mean_v[bin_indices]), bin_error_mean_v[bin_indices], 0.0)
    random_error = error - det_error
    error_sq = random_error ** 2
    bin_sum_sq = np.bincount(bin_indices, weights=error_sq, minlength=n_bins)
    with np.errstate(divide='ignore', invalid='ignore'):
        bin_error_rms_v = np.where(bin_counts > 0, np.sqrt(bin_sum_sq / bin_counts), np.nan)

    # Phase bin centers: use geometric center (not left edge) for accurate alignment
    phase_bin_centers_rad = np.linspace(0, 2 * np.pi, n_bins, endpoint=False) + bin_width / 2

    # ===== Step 3: Raw AM/PM/base-noise fitting on centered random error =====
    raw_result = _fit_error_phase(error_sq, phase_wrapped, include_base_noise)
    r_squared_raw = raw_result['r_squared']  # Energy ratio (typically low)
    coeffs = raw_result['coeffs']  # [am², pm², base_noise]

    # --- Use full-rank orthogonal cos(2φ) basis for the two identifiable moments ---
    # e_rand²(φ) = a²·cos²(φ) + p²·sin²(φ) + n² = A·cos(2φ) + B
    #   A = (a² - p²) / 2           (identifiable modulation between peaks and zero crossings)
    #   B = (a² + p²) / 2 + n²      (identifiable mean random variance)
    #   peak_var = B + A = a² + n²  (variance at cos²φ = 1)
    #   zero_var = B - A = p² + n²  (variance at sin²φ = 1)
    cos2phi = np.cos(2 * phase_wrapped)
    X = np.column_stack([cos2phi, np.ones_like(cos2phi)])
    coeffs_2param, _, _, _ = np.linalg.lstsq(X, error_sq, rcond=None)
    A = float(coeffs_2param[0])
    B = float(coeffs_2param[1])

    peak_var = max(0.0, B + A)
    zero_var = max(0.0, B - A)
    excess_am_var = max(0.0, peak_var - zero_var)
    excess_pm_var = max(0.0, zero_var - peak_var)
    flat_floor_var = min(peak_var, zero_var)

    excess_am_v = float(np.sqrt(excess_am_var))
    excess_pm_v = float(np.sqrt(excess_pm_var))
    excess_pm_rad = excess_pm_v / amplitude if amplitude > 1e-10 else 0.0
    flat_floor_v = float(np.sqrt(flat_floor_var))

    if known_base_noise_rms_v is not None and (include_base_noise or known_base_noise_rms_v > 0.0):
        # Independently supplied isotropic base noise uniquely closes the 3-parameter model.
        base_noise_var = known_base_noise_rms_v ** 2
        if known_base_noise_rms_v > flat_floor_v * (1.0 + 1e-9):
            warnings.warn(
                f"known_base_noise_rms_v ({known_base_noise_rms_v:.3e}) exceeds observed "
                f"flat floor ({flat_floor_v:.3e}); excess AM/PM variances are clamped to zero.",
                RuntimeWarning,
                stacklevel=2,
            )
        am_var_final = max(0.0, peak_var - base_noise_var)
        pm_var_final = max(0.0, zero_var - base_noise_var)
        identifiable_assumption = 'known_base_noise'
        am_v = float(np.sqrt(am_var_final))
        pm_v = float(np.sqrt(pm_var_final))
        base_v = float(known_base_noise_rms_v)
        am_bounds = (am_v, am_v)
        pm_bounds = (pm_v, pm_v)
        base_bounds = (base_v, base_v)
        # Recompute r_squared_raw under the constrained model so it stays consistent with r_squared_binned
        y_pred_raw = (
            am_var_final * (np.cos(phase_wrapped) ** 2)
            + pm_var_final * (np.sin(phase_wrapped) ** 2)
            + base_noise_var
        )
        ss_tot_raw = float(np.sum((error_sq - np.mean(error_sq)) ** 2))
        ss_res_raw = float(np.sum((error_sq - y_pred_raw) ** 2))
        r_squared_raw = 1.0 - ss_res_raw / ss_tot_raw if ss_tot_raw > 1e-30 else 0.0
    elif include_base_noise:
        # Unconstrained 3-parameter model has 1 unidentifiable degree of freedom:
        # min(a², p²) is indistinguishable from isotropic base noise n².
        # Report net excess AM/PM over the flat floor plus exact tight bounds.
        am_var_final = excess_am_var
        pm_var_final = excess_pm_var
        base_noise_var = flat_floor_var
        identifiable_assumption = 'excess_over_flat_floor'
        am_v = excess_am_v
        pm_v = excess_pm_v
        base_v = flat_floor_v
        am_bounds = (excess_am_v, float(np.sqrt(peak_var)))
        pm_bounds = (excess_pm_v, float(np.sqrt(zero_var)))
        base_bounds = (0.0, flat_floor_v)
    else:
        # Closed 2-parameter model assuming n² = 0 (matches MATLAB errsin.m).
        am_var_final = peak_var
        pm_var_final = zero_var
        base_noise_var = 0.0
        identifiable_assumption = 'zero_base_noise'
        am_v = float(np.sqrt(am_var_final))
        pm_v = float(np.sqrt(pm_var_final))
        base_v = 0.0
        am_bounds = (am_v, am_v)
        pm_bounds = (pm_v, pm_v)
        base_bounds = (0.0, 0.0)

    # Convert PM to radians
    pm_rad = pm_v / amplitude if amplitude > 1e-10 else 0.0

    # ===== Step 4: Cross-validation (Final coeffs → Path B trend) =====
    # Use final coefficients to measure fit quality (R²)
    valid_mask = bin_counts > 0
    if np.sum(valid_mask) > 2:
        phi_valid = phase_bin_centers_rad[valid_mask]
        rms_sq_actual = bin_error_rms_v[valid_mask] ** 2

        # Predict using final coefficients (Cosine basis)
        am_sen = np.cos(phi_valid) ** 2
        pm_sen = np.sin(phi_valid) ** 2
        rms_sq_pred = am_var_final * am_sen + pm_var_final * pm_sen + base_noise_var

        # Compute R² for binned trend (model confidence)
        ss_res = np.sum((rms_sq_actual - rms_sq_pred) ** 2)
        ss_tot = np.sum((rms_sq_actual - np.mean(rms_sq_actual)) ** 2)

        # For flat data (base_noise-dominated), use normalized RMSE instead
        mean_actual = np.mean(rms_sq_actual)
        if ss_tot > 1e-20 and ss_tot > 0.01 * mean_actual ** 2 * len(rms_sq_actual):
            r_squared_binned = 1.0 - ss_res / ss_tot
        else:
            relative_rmse = np.sqrt(ss_res / len(rms_sq_actual)) / mean_actual if mean_actual > 1e-20 else 1.0
            r_squared_binned = max(0.0, 1.0 - relative_rmse ** 2)
    else:
        r_squared_binned = 0.0

    # ===== Build results =====
    total_rms_v = float(np.sqrt(np.mean(error ** 2)))
    random_noise_rms_v = float(np.sqrt(np.mean(error_sq)))
    deterministic_rms_v = float(np.sqrt(np.mean(det_error ** 2)))

    result = {
        # Numerics (from raw fitting - highest precision)
        'am_noise_rms_v': float(am_v),
        'am_relative': float(am_v / amplitude) if amplitude > 1e-10 else 0.0,
        'pm_noise_rms_v': float(pm_v),
        'pm_noise_rms_rad': float(pm_rad),
        'base_noise_rms_v': float(base_v),
        'total_rms_v': total_rms_v,
        'deterministic_rms_v': deterministic_rms_v,
        'random_noise_rms_v': random_noise_rms_v,

        # Identifiable 2-parameter observables and tight feasible bounds
        'cos2phi_coeff_v2': A,
        'mean_random_var_v2': B,
        'excess_am_rms_v': excess_am_v,
        'excess_pm_rms_v': excess_pm_v,
        'excess_pm_rms_rad': float(excess_pm_rad),
        'flat_floor_rms_v': flat_floor_v,
        'am_noise_rms_bounds_v': am_bounds,
        'pm_noise_rms_bounds_v': pm_bounds,
        'base_noise_rms_bounds_v': base_bounds,
        'identifiable_assumption': identifiable_assumption,

        # Validation (dual R²)
        'r_squared_raw': float(r_squared_raw),      # Energy ratio (typically low, ~0.05)
        'r_squared_binned': float(r_squared_binned),  # Model confidence (typically high, ~0.95)

        # Visualization (binned)
        'bin_error_rms_v': bin_error_rms_v,
        'bin_error_mean_v': bin_error_mean_v,
        'phase_bin_centers_rad': phase_bin_centers_rad,
        'bin_counts': bin_counts,

        # Metadata
        'amplitude': float(amplitude),
        'dc_offset': float(dc_offset),
        'norm_freq': float(norm_freq),
        'fitted_signal': fitted_signal,
        'error': error,
        'phase': phase,

        # Coefficients for plotting (after smart base_noise detection)
        '_coeffs_raw': coeffs,
        '_coeffs_plot': [am_var_final, pm_var_final, base_noise_var],
        '_include_base_noise': include_base_noise,
    }
    if return_fit:
        result['fit'] = extract_fit_diagnostics(fit_result)

    return result
