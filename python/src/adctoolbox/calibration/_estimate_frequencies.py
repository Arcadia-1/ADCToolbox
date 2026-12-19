"""
Helper functions for initial frequency estimation in ADC calibration.

Known Bugs:
- For very short N (sample size) or certain frequency points, the coarse estimation will fail.
- Known phenomenon:
  - Frequency 0.2 may be detected as 0.4 (2nd harmonic)
"""

from collections import Counter

import numpy as np
from scipy.optimize import minimize_scalar

from adctoolbox.fundamentals.frequency import estimate_frequency
from adctoolbox.spectrum.compute_spectrum import compute_spectrum

# A tone outside the calibration band must exceed both the strongest in-band bin
# (outside the OOB tone's own Hann mainlobe) by 20 dB (10x amplitude) AND its
# local out-of-band spectral median by ~18 dB (8x amplitude) before the capture
# is rejected. Broadband shaped quantization noise stays around 3-4x its local
# median, while genuine out-of-band tones exceed it by 20-100000x.
_OUT_OF_BAND_TONE_RATIO = 10.0
_OUT_OF_BAND_NARROWBAND_RATIO = 8.0


def _interpolate_hann_peak(magnitude: np.ndarray, peak: int) -> float:
    """Fractional bin of a Hann-windowed tone from its peak and larger neighbour.

    For a single tone the two largest Hann bins satisfy
    ``offset = (2*ratio - 1) / (ratio + 1)`` with
    ``ratio = |X[neighbour]| / |X[peak]|``. ``peak`` need not be the global
    maximum: when the search is restricted to a band the neighbour can be the
    larger bin, and the offset then lies between 0.5 and 1.

    Bin 0 is DC (not a tone frequency), so ``peak == 1`` never interpolates
    leftward into bin 0.
    """
    last = len(magnitude) - 1
    left = magnitude[peak - 1] if peak > 1 else -np.inf
    right = magnitude[peak + 1] if peak < last else -np.inf
    if not np.isfinite(max(left, right)) or magnitude[peak] <= 0:
        return float(peak)
    direction = 1 if right >= left else -1
    ratio = max(left, right) / magnitude[peak]
    offset = np.clip((2.0 * ratio - 1.0) / (ratio + 1.0), 0.0, 1.0)
    return float(peak + direction * offset)


def _local_spectral_median(
    magnitude: np.ndarray,
    region_indices: np.ndarray,
    peak_index: int,
    guard_bins: int = 4,
    half_window: int = 64,
) -> float | None:
    """Median background magnitude around ``peak_index`` within ``region_indices``."""
    lo = max(int(region_indices[0]), peak_index - half_window)
    hi = min(int(region_indices[-1]) + 1, peak_index + half_window + 1)
    for guard, min_bins in ((guard_bins, 8), (2, 4)):
        left = np.arange(lo, max(lo, peak_index - guard))
        right = np.arange(min(hi, peak_index + guard + 1), hi)
        local_bins = np.concatenate([left, right])
        if local_bins.size >= min_bins:
            return float(np.median(magnitude[local_bins]))
    return None


def _dominant_svd_waveform(
    matrix: np.ndarray,
    scale_reference: np.ndarray | None = None,
) -> np.ndarray:
    """Extract the dominant AC linear combination via scale-invariant SVD."""
    centered = matrix - np.mean(matrix, axis=0, keepdims=True)
    ref = (
        centered
        if scale_reference is None
        else (scale_reference - np.mean(scale_reference, axis=0, keepdims=True))
    )
    col_rms = np.sqrt(np.mean(ref**2, axis=0))
    active = col_rms > 1e-15
    if not np.any(active):
        return np.zeros(matrix.shape[0], dtype=float)
    normalized = centered[:, active] / col_rms[active]
    u, _, _ = np.linalg.svd(normalized, full_matrices=False)
    return u[:, 0]


def _fullband_tone_sndr(signal: np.ndarray) -> tuple[float, int, np.ndarray]:
    """Return full-band (SNDR ratio, peak bin, magnitude spectrum) of a signal."""
    sig = np.asarray(signal, dtype=float)
    centered = sig - np.mean(sig)
    magnitude = np.abs(np.fft.rfft(centered * np.hanning(len(centered))))
    pos = np.arange(1, len(magnitude))
    if pos.size == 0 or np.allclose(centered, 0.0):
        return 0.0, 0, magnitude
    peak = int(pos[np.argmax(magnitude[pos])])
    p2 = magnitude[pos] ** 2
    sig_mask = np.abs(pos - peak) <= 2
    sig_power = float(np.sum(p2[sig_mask]))
    rest_power = float(np.sum(p2[~sig_mask]))
    sndr = sig_power / max(rest_power, 1e-30) if sig_power > 0.0 else 0.0
    return sndr, peak, magnitude


def _inband_peak_frequency(signal: np.ndarray, cutoff: float) -> tuple[float, int, np.ndarray]:
    """Return Hann-interpolated in-band peak frequency (cycles/sample) for a filtered signal."""
    sig = np.asarray(signal, dtype=float)
    sig = sig - np.mean(sig)
    power = np.abs(np.fft.rfft(sig * np.hanning(len(sig))))
    frequencies = np.fft.rfftfreq(len(sig))
    inband = np.flatnonzero((frequencies > 0.0) & (frequencies < cutoff))
    if not len(inband):
        raise ValueError("Capture is too short to resolve an in-band calibration tone.")
    peak = int(inband[np.argmax(power[inband])])
    frac_bin = _interpolate_hann_peak(power, peak)
    f_est = max(frac_bin / len(sig), 0.5 / len(sig))
    return f_est, peak, power


def _span_explained_metrics(
    u_filt: np.ndarray,
    freq: float,
    n_valid: int,
) -> tuple[float, float, np.ndarray]:
    """Return ``(snr, residual_energy, aligned_waveform)`` for ``freq`` in ``u_filt``."""
    if u_filt.shape[1] == 0 or not (0.0 < freq < 0.5):
        return 0.0, 1.0, np.zeros(n_valid, dtype=float)
    phase = 2.0 * np.pi * freq * np.arange(n_valid)
    sine_mat = np.column_stack([np.cos(phase), np.sin(phase)])
    sine_mat -= np.mean(sine_mat, axis=0, keepdims=True)
    q_sine, r_sine = np.linalg.qr(sine_mat, mode="reduced")
    if np.min(np.abs(np.diag(r_sine))) <= 1e-12:
        return 0.0, 1.0, np.zeros(n_valid, dtype=float)
    proj = u_filt.T @ q_sine  # shape (r, 2)
    u_p, s_p, vt_p = np.linalg.svd(proj, full_matrices=False)
    aligned = u_filt @ (u_p[:, 0] * s_p[0])
    # Compute residual directly to avoid 1 - s2 catastrophic cancellation above 120 dB.
    resid = q_sine @ vt_p[0] - aligned
    err_sq = float(np.dot(resid, resid))
    s2 = float(np.clip(s_p[0] ** 2, 0.0, 1.0))
    snr = s2 / max(err_sq, 1e-15)
    return snr, err_sq, aligned


def _span_explained_snr(
    u_filt: np.ndarray,
    freq: float,
    n_valid: int,
) -> tuple[float, np.ndarray]:
    """Score how cleanly the filtered bit-column span explains a sine at ``freq``.

    Because sinusoids are eigenfunctions of the LTI calibration FIR,
    ``span{h * cos(2*pi*f*n), h * sin(2*pi*f*n)} == span{cos(2*pi*f*n), sin(2*pi*f*n)}``
    on the valid-sample grid. Projecting an orthonormal basis of that 2D sine
    subspace onto ``u_filt`` evaluates the exact best-possible in-band linear
    fit SNR in O(N_valid * M), invariant to column order, polarity, radix, and
    thermometer/DWA encoding.
    """
    snr, _, aligned = _span_explained_metrics(u_filt, freq, n_valid)
    return snr, aligned


def _refine_span_frequency(
    u_filt: np.ndarray,
    freq_init: float,
    n_valid: int,
) -> tuple[float, float, np.ndarray]:
    """Refine ``freq_init`` by minimizing variable-projection residual in ``u_filt``.

    Probes a 7-point local grid within ``±1.0/N_valid`` (including ``freq_init``
    itself) so the narrow unimodal Brent bracket ``±0.35/N_valid`` stays inside
    the true mainlobe valley, and guarantees monotonic non-worsening relative
    to ``freq_init`` (never escaping an already-exact frequency).
    """
    if u_filt.shape[1] == 0:
        return freq_init, 0.0, np.zeros(n_valid, dtype=float)
    f_min = 0.5 / n_valid
    f_max = 0.5 - 0.5 / n_valid
    f0 = float(np.clip(freq_init, f_min, f_max))

    best_f = f0
    best_snr, best_err, best_aligned = _span_explained_metrics(u_filt, f0, n_valid)
    for step in (-1.0, -0.5, -0.25, 0.25, 0.5, 1.0):
        f_try = float(np.clip(f0 + step / n_valid, f_min, f_max))
        snr_try, err_try, aligned_try = _span_explained_metrics(u_filt, f_try, n_valid)
        if err_try < best_err:
            best_f, best_snr, best_err, best_aligned = f_try, snr_try, err_try, aligned_try

    half_width = 0.35 / n_valid
    lo = max(f_min, best_f - half_width)
    hi = min(f_max, best_f + half_width)
    if hi > lo:
        opt = minimize_scalar(
            lambda f: _span_explained_metrics(u_filt, float(f), n_valid)[1],
            bounds=(lo, hi),
            method="bounded",
            options={"xatol": 1e-8 / n_valid, "maxiter": 40},
        )
        f_opt = float(opt.x)
        snr_opt, err_opt, aligned_opt = _span_explained_metrics(u_filt, f_opt, n_valid)
        if err_opt < best_err:
            best_f, best_snr, best_aligned = f_opt, snr_opt, aligned_opt
    return best_f, best_snr, best_aligned


def _require_inband_tone(signal: np.ndarray, cutoff: float) -> None:
    """Reject a capture whose dominant tone lies outside the calibration band.

    The in-band search would otherwise lock onto whatever small component is
    left below the cutoff and return weights fitted to noise. Excludes the
    ±3-bin Hann mainlobe around the out-of-band peak when measuring in-band
    power (so tones at 1.001–1.10*fc cannot hide behind their own leakage),
    and verifies narrowband prominence against local spectral median so
    broadband shaped quantization noise does not falsely reject weak tones.
    """
    signal = np.asarray(signal, dtype=float)
    magnitude = np.abs(np.fft.rfft((signal - np.mean(signal)) * np.hanning(len(signal))))
    frequencies = np.fft.rfftfreq(len(signal))
    inband = (frequencies > 0.0) & (frequencies < cutoff)
    outside = frequencies >= cutoff
    if not np.any(inband) or not np.any(outside):
        return
    outside_indices = np.flatnonzero(outside)
    strongest_outside = int(outside_indices[np.argmax(magnitude[outside_indices])])
    # A valid in-band tone within 0.5 bins below cutoff (e.g. 0.999 * fc) has
    # its nearest FFT bin at or just above cutoff. Check the Hann-interpolated
    # peak frequency so true near-edge in-band tones are not falsely rejected
    # while true out-of-band tones (e.g. 1.001 * fc) still are.
    f_outside_interp = _interpolate_hann_peak(magnitude, strongest_outside) / len(signal)
    if f_outside_interp < cutoff:
        return
    peak_outside = float(magnitude[strongest_outside])

    bin_idx = np.arange(len(magnitude))
    inband_clean = inband & (np.abs(bin_idx - strongest_outside) > 3)
    if np.any(inband_clean):
        peak_inband = float(np.max(magnitude[inband_clean]))
    else:
        inband_fallback = inband & (np.abs(bin_idx - strongest_outside) > 1)
        peak_inband = (
            float(np.max(magnitude[inband_fallback])) if np.any(inband_fallback) else 0.0
        )

    if peak_outside <= _OUT_OF_BAND_TONE_RATIO * peak_inband:
        return
    local_bg = _local_spectral_median(magnitude, outside_indices, strongest_outside)
    if local_bg is not None and peak_outside <= _OUT_OF_BAND_NARROWBAND_RATIO * local_bg:
        # Broadband shaped quantization noise rather than a narrowband tone.
        return
    raise ValueError(
        "The capture's strongest tone is at about "
        f"{frequencies[strongest_outside]:.6g} cycles/sample, outside the "
        f"calibration band 0 < freq < 0.5/osr ({cutoff:g}). Use a lower osr "
        "or an in-band training tone."
    )


def _tone_subspace_var_frac(
    u_mat: np.ndarray,
    s_vec: np.ndarray,
    freq: float,
    n_samples: int,
) -> float:
    """Fraction of ``U @ diag(S)`` Frobenius energy in ``span{cos(2*pi*f*t), sin(2*pi*f*t)}``.

    Using the full 2D quadrature subspace ``Q(f)`` instead of a single SVD
    direction makes the variance share invariant to 2D degenerate singular
    values (e.g. exact rational frequencies where both cos and sin lie in the
    bit span).
    """
    if u_mat.shape[1] == 0 or s_vec.size == 0 or not (0.0 < freq < 0.5):
        return 0.0
    total_var = float(np.sum(s_vec**2))
    if total_var <= 0.0:
        return 0.0
    phase = 2.0 * np.pi * freq * np.arange(n_samples)
    sine_mat = np.column_stack([np.cos(phase), np.sin(phase)])
    sine_mat -= np.mean(sine_mat, axis=0, keepdims=True)
    q_sine, r_sine = np.linalg.qr(sine_mat, mode="reduced")
    if np.min(np.abs(np.diag(r_sine))) <= 1e-12:
        return 0.0
    proj = (u_mat.T @ q_sine) * s_vec[:, None]
    return float(np.sum(proj**2)) / total_var


def _check_svd_oob_projection(
    mat: np.ndarray,
    cutoff: float,
    best_inband_span_snr: float,
    obs_col_indices: np.ndarray | None = None,
    inband_full_sndr: float = 0.0,
    inband_var_frac: float = 0.0,
) -> None:
    """Check top-6 full-band SVD directions for a narrowband OOB tone.

    Uses phase-invariant variable-projection alignment (``_refine_span_frequency``)
    onto the full-band bit span around each OOB SVD peak, recovering the true
    full-band SNDR regardless of bit permutation, polarity, or phase.
    When ``obs_col_indices`` is provided (full raw bit matrix prior to dropping
    individually unobservable columns), a candidate OOB reconstruction is
    rejected only when the observable columns themselves carry >5% of its RMS
    norm (so an extraneous uncoupled OOB column never falsely rejects a valid
    in-band capture, while a pure OOB capture whose MSBs happened to fall into
    ``unobservable_cols`` is still caught).
    """
    b_ac = mat - np.mean(mat, axis=0, keepdims=True)
    col_rms = np.sqrt(np.mean(b_ac**2, axis=0))
    active_idx = np.flatnonzero(col_rms > 1e-15)
    if active_idx.size == 0:
        return
    b_norm = b_ac[:, active_idx] / col_rms[active_idx]
    u_full, s_full, vt_full = np.linalg.svd(b_norm, full_matrices=False)
    keep = s_full > max(b_norm.shape) * np.finfo(float).eps * s_full[0]
    u_keep = u_full[:, keep]
    s_keep = s_full[keep]
    vt_keep = vt_full[keep, :]
    if u_keep.shape[1] == 0:
        return

    n_samples = len(mat)
    freqs = np.fft.rfftfreq(n_samples)
    outside_idx = np.flatnonzero(freqs >= cutoff)
    if outside_idx.size == 0:
        return

    n_check = min(6, u_keep.shape[1])
    checked_oob_freqs: list[float] = []
    min_oob_sep = 0.5 / n_samples
    for k in range(n_check):
        uk = u_keep[:, k]
        _, uk_pk, mag_uk = _fullband_tone_sndr(uk)
        if uk_pk <= 0 or freqs[uk_pk] < cutoff:
            continue
        f_pk = _interpolate_hann_peak(mag_uk, uk_pk) / n_samples
        if any(abs(f_pk - prev) < min_oob_sep for prev in checked_oob_freqs):
            continue
        checked_oob_freqs.append(f_pk)
        f_oob_ref, _, recon = _refine_span_frequency(u_keep, f_pk, n_samples)

        recon_norm = float(np.linalg.norm(recon))
        if recon_norm <= 1e-15:
            continue
        alpha = u_keep.T @ recon
        if obs_col_indices is not None:
            w_norm = vt_keep.T @ (alpha / s_keep)
            obs_mask = np.isin(active_idx, obs_col_indices)
            if not np.any(obs_mask):
                continue
            obs_contrib = b_norm[:, obs_mask] @ w_norm[obs_mask]
            if float(np.linalg.norm(obs_contrib)) <= 0.05 * recon_norm:
                continue

        recon_sndr, _, _ = _fullband_tone_sndr(recon)
        # Skip OOB harmonic artifacts synthesized from a genuinely stronger
        # full-band in-band tone (e.g. 3*f on valid 0.9995*fc captures), while
        # still rejecting true OOB tones that dominate bit-matrix variance
        # (e.g. exact period-16 f_oob=3/16 whose bit span also contains 1/16).
        oob_var_frac = _tone_subspace_var_frac(u_keep, s_keep, f_oob_ref, n_samples)
        if (
            inband_full_sndr >= 10.0
            and inband_var_frac > oob_var_frac
            and recon_sndr < inband_full_sndr
        ):
            continue

        if recon_sndr > 100.0 or (obs_col_indices is None and best_inband_span_snr < 10.0):
            _require_inband_tone(recon, cutoff)


def _require_inband_tone_for_segment(
    segment: np.ndarray,
    nominal_weights: np.ndarray,
    cutoff: float,
    best_inband_span_snr: float = 0.0,
    full_segment: np.ndarray | None = None,
    observable_cols: np.ndarray | None = None,
    candidate_inband_freq: float | None = None,
    u_raw: np.ndarray | None = None,
    s_raw: np.ndarray | None = None,
) -> None:
    """Reject a capture whose dominant tone lies outside the calibration band.

    Evaluates honest non-fitted full-band reconstructions first, then measures
    the candidate in-band tone's full-band SNDR and bit-matrix variance share
    so ``_check_svd_oob_projection`` can separate true OOB tones (including
    exact period-16 rational tones) from synthesized harmonics of valid
    near-edge captures.
    """
    sig_nom = segment @ nominal_weights
    n_bits = segment.shape[1]
    n_samples = len(segment)
    # 1-bit captures have no bit-weighting/scrambling distortion, so check
    # directly against the OOB-tone guard unconditionally.
    if n_bits == 1:
        _require_inband_tone(sig_nom, cutoff)
        return

    candidates = [sig_nom]
    toggles = np.sum(np.diff(segment, axis=0) != 0, axis=0)
    sorted_idx = np.argsort(toggles)
    n_use = min(6, n_bits)
    bin_w = 2.0 ** np.arange(n_use - 1, -1, -1)
    candidates.append(segment[:, sorted_idx[:n_use]] @ bin_w)
    candidates.append(np.sum(segment, axis=1))
    u0 = _dominant_svd_waveform(segment)
    candidates.append(u0)

    scored = [_fullband_tone_sndr(cand) for cand in candidates]
    best_idx = int(np.argmax([item[0] for item in scored]))
    best_sndr, best_pk, best_mag = scored[best_idx]
    freqs = np.fft.rfftfreq(n_samples)

    # Clean, unmistakable linear full-band reconstruction (>=20 dB SNDR):
    # decide directly when its peak is cleanly in-band (refining near-edge
    # peaks within 0.5 bins of cutoff so 6-bit Hann bias cannot hide 1.002*fc).
    # Requiring >=20 dB (100x power) prevents a lucky scrambled probe on an exact
    # rational OOB capture (e.g. f_oob=3/16) from short-circuiting via an
    # aliased 1/16 harmonic. When its peak is >= cutoff, check
    # _require_inband_tone AND still fall through to _check_svd_oob_projection.
    probe_is_oob = False
    if best_sndr >= 100.0 and best_pk > 0:
        f_best_interp = _interpolate_hann_peak(best_mag, best_pk) / n_samples
        if f_best_interp < cutoff:
            if f_best_interp < cutoff - 0.5 / n_samples:
                return
            f_best_ref = float(
                estimate_frequency(
                    candidates[best_idx] - np.mean(candidates[best_idx]),
                    frequency_estimate=f_best_interp,
                )
            )
            if f_best_ref < cutoff:
                return
        probe_is_oob = True
        _require_inband_tone(candidates[best_idx], cutoff)

    # Measure the candidate in-band tone's full-band SNDR and variance share in
    # the raw bit span (never returning early before checking OOB candidates, so
    # a stronger pure OOB tone at e.g. 3/16 still beats a synthesized 1/16).
    inband_full_sndr = 0.0
    inband_var_frac = 0.0
    if (
        not probe_is_oob
        and candidate_inband_freq is not None
        and 0.0 < candidate_inband_freq < cutoff
        and u_raw is not None
        and u_raw.shape[1] > 0
    ):
        f_in_raw, _, aligned_inband = _refine_span_frequency(
            u_raw, candidate_inband_freq, n_samples
        )
        if f_in_raw < cutoff - 1e-4 / n_samples:
            aligned_norm = float(np.linalg.norm(aligned_inband))
            if aligned_norm > 1e-15:
                inband_full_sndr, _, _ = _fullband_tone_sndr(aligned_inband)
                if s_raw is not None and s_raw.size == u_raw.shape[1]:
                    inband_var_frac = _tone_subspace_var_frac(
                        u_raw, s_raw, f_in_raw, n_samples
                    )

    # Low-SNDR fixed probes (noise-shaped or scrambled/mixed-polarity bits):
    # only trust raw probe OOB ratios when the filtered bit span has no strong
    # in-band tone (<20 dB = 100x power). Checking the equal-weight sum
    # (candidates[2]) as well catches pure OOB tones on multi-element DWA DSMs
    # whose filtered span fits in-band noise to ~10-15 dB, without firing on
    # DWA rotation spurs in secondary SVD nullspace vectors or on moderate
    # blockers (>45 dB filtered span SNR).
    if best_inband_span_snr < 100.0:
        _require_inband_tone(candidates[best_idx], cutoff)
        _, pk_nom, _ = scored[0]
        if pk_nom > 0 and freqs[pk_nom] >= cutoff:
            _require_inband_tone(sig_nom, cutoff)
        _require_inband_tone(candidates[2], cutoff)

    # Reversed/scrambled/mixed-polarity & noise-shaped pure OOB tone check.
    _check_svd_oob_projection(
        segment,
        cutoff,
        best_inband_span_snr,
        inband_full_sndr=inband_full_sndr,
        inband_var_frac=inband_var_frac,
    )

    # If some columns were pre-dropped as individually unobservable (e.g. MSBs
    # on a rational OOB frequency whose harmonics all miss the passband), also
    # check the full bit matrix while requiring the observable bits to
    # contribute to the OOB reconstruction (preventing an extraneous uncoupled
    # OOB column from rejecting a valid in-band capture).
    if full_segment is not None and observable_cols is not None:
        _check_svd_oob_projection(
            full_segment,
            cutoff,
            best_inband_span_snr,
            obs_col_indices=observable_cols,
            inband_full_sndr=inband_full_sndr,
            inband_var_frac=inband_var_frac,
        )


def _estimate_oversampled_segment_python(
    segment: np.ndarray,
    filtered_segment: np.ndarray,
    seg_nominal: np.ndarray,
    cutoff: float,
    full_segment: np.ndarray | None = None,
    observable_cols: np.ndarray | None = None,
) -> float:
    """Estimate in-band frequency for one capture under ``frequency_policy='python'``."""
    n_valid = filtered_segment.shape[0]
    n_raw = len(segment)
    raw_ac = segment - np.mean(segment, axis=0, keepdims=True)
    raw_rms = np.sqrt(np.mean(raw_ac**2, axis=0))
    filt_ac = filtered_segment - np.mean(filtered_segment, axis=0, keepdims=True)
    active = raw_rms > 1e-15
    if np.any(active):
        filt_norm = filt_ac[:, active] / raw_rms[active]
        u_f, s_f, _ = np.linalg.svd(filt_norm, full_matrices=False)
        keep = s_f > max(filt_norm.shape) * np.finfo(float).eps * s_f[0]
        u_filt_full = u_f[:, keep]
        # Cap the filtered span dimension strictly below the Slepian-Pollak
        # passband DOF (~2 * n_valid * cutoff = n_valid / osr) so short/high-OSR
        # multi-bit captures cannot saturate the passband and assign ~1e14 SNR
        # to arbitrary sub-harmonics or noise frequencies.
        passband_dof = n_valid * (2.0 * cutoff)
        max_span_dim = max(1, int(np.floor(0.45 * passband_dof)))
        u_filt = (
            u_filt_full[:, :max_span_dim]
            if u_filt_full.shape[1] > max_span_dim
            else u_filt_full
        )

        raw_norm = raw_ac[:, active] / raw_rms[active]
        u_r, s_r, _ = np.linalg.svd(raw_norm, full_matrices=False)
        keep_r = s_r > max(raw_norm.shape) * np.finfo(float).eps * s_r[0]
        u_raw = u_r[:, keep_r]
        s_raw = s_r[keep_r]
    else:
        u_filt = np.zeros((n_valid, 0), dtype=float)
        u_raw = np.zeros((n_raw, 0), dtype=float)
        s_raw = np.zeros(0, dtype=float)

    # Gather diverse candidate waveforms covering normal binary, reversed/scrambled
    # binary, thermometer/DWA, and mixed-polarity bit columns.
    cand_waveforms = [filtered_segment @ seg_nominal]
    if segment.shape[1] > 1:
        toggles = np.sum(np.diff(segment, axis=0) != 0, axis=0)
        sorted_idx = np.argsort(toggles)
        n_use = min(6, segment.shape[1])
        bin_w = 2.0 ** np.arange(n_use - 1, -1, -1)
        cand_waveforms.append(filtered_segment[:, sorted_idx[:n_use]] @ bin_w)
        cand_waveforms.append(np.sum(filtered_segment, axis=1))
        for k in range(min(3, u_filt.shape[1])):
            cand_waveforms.append(u_filt[:, k])
        col_filt_rms = np.sqrt(np.mean(filt_ac**2, axis=0))
        best_col = int(np.argmax(col_filt_rms))
        cand_waveforms.append(filtered_segment[:, best_col])

    # Deduplicate candidate frequencies tightly (0.05 bin) so a slightly biased
    # fixed-weight peak never shadows a sharper SVD peak, and include f/2, f/3
    # sub-harmonics so mixed-polarity / sub-radix / thermometer harmonic traps
    # are escaped.
    raw_freqs = []
    for wf in cand_waveforms:
        f_c, _, _ = _inband_peak_frequency(wf, cutoff)
        raw_freqs.append(f_c)
        for div in (2.0, 3.0):
            f_sub = f_c / div
            if f_sub >= 0.5 / n_valid:
                raw_freqs.append(f_sub)

    dedup_freqs = []
    min_sep = 0.05 / n_valid
    for f_c in raw_freqs:
        if all(abs(f_c - prev) >= min_sep for prev in dedup_freqs):
            dedup_freqs.append(f_c)

    # Score every coarse candidate on the exact filtered bit-column span, then
    # refine the top distinct candidates via 1D variable projection so neither
    # coarse off-bin dips nor fixed-combination projection bias can mislead us.
    scored_coarse = []
    for f_c in dedup_freqs:
        snr, _ = _span_explained_snr(u_filt, f_c, n_valid)
        scored_coarse.append((snr, f_c))
    scored_coarse.sort(key=lambda item: item[0], reverse=True)

    refine_seeds = []
    for _, f_c in scored_coarse:
        if all(abs(f_c - prev) >= 1.0 / n_valid for prev in refine_seeds):
            refine_seeds.append(f_c)
        if len(refine_seeds) >= 3:
            break

    if u_filt.shape[1] > 0:
        best_snr = -1.0
        f_est = refine_seeds[0]
        for f_seed in refine_seeds:
            f_ref, snr_ref, _ = _refine_span_frequency(u_filt, f_seed, n_valid)
            if snr_ref > best_snr:
                best_snr = snr_ref
                f_est = f_ref

        # Periodicity safeguard: a static thermometer/mixed-polarity quantizer
        # driven at fundamental f can synthesize 2*f (e.g. |sin| or cos(2*phi))
        # with equally high SNR, whereas a true 2*f capture has zero sub-harmonic
        # energy at f. Prefer a sub-harmonic f_est/2 or f_est/3 whenever it also
        # achieves a clean (>20 dB) filtered fit AND genuinely explains energy
        # in the non-saturated full-band bit span u_raw.
        for div in (3.0, 2.0):
            f_sub_seed = f_est / div
            if f_sub_seed < 0.5 / n_valid:
                continue
            f_sub_ref, snr_sub, _ = _refine_span_frequency(u_filt, f_sub_seed, n_valid)
            if snr_sub >= 100.0 and (snr_sub >= 0.01 * best_snr or snr_sub >= 1e4):
                if u_raw.shape[1] > 0 and u_raw.shape[1] < 0.25 * n_raw:
                    _, snr_sub_raw, _ = _refine_span_frequency(u_raw, f_sub_ref, n_raw)
                    if snr_sub_raw < 10.0:
                        continue
                f_est = f_sub_ref
                best_snr = snr_sub
                break
    else:
        best_snr = 0.0
        sig_fallback = cand_waveforms[0] - np.mean(cand_waveforms[0])
        f_est = float(estimate_frequency(sig_fallback, frequency_estimate=dedup_freqs[0]))

    # Band-edge disambiguation: when f_est lands within 2 bins above cutoff, a
    # valid near-edge tone (e.g. 0.999*fc on an integer OSR) can have its
    # filtered MSB alone look like an exact period-(2*osr) square wave at fc.
    # On the unfiltered full-band bit span u_raw, a genuine near-edge in-band
    # tone resolves strictly below cutoff (by >1e-4 bins), whereas a rational
    # staircase lock at fc ± 1e-10 (from 1.0005..1.001*fc OOB tones) does not.
    if cutoff <= f_est < cutoff + 2.0 / n_valid and u_raw.shape[1] > 0:
        f_raw_ref, snr_raw_ref, _ = _refine_span_frequency(u_raw, f_est, n_raw)
        if snr_raw_ref >= 100.0 and f_raw_ref < cutoff - 1e-4 / n_raw:
            f_est = f_raw_ref

    _require_inband_tone_for_segment(
        segment,
        seg_nominal,
        cutoff,
        best_inband_span_snr=best_snr,
        full_segment=full_segment,
        observable_cols=observable_cols,
        candidate_inband_freq=f_est if f_est < cutoff else None,
        u_raw=u_raw,
        s_raw=s_raw,
    )

    if f_est >= cutoff:
        raise ValueError(
            "The capture's strongest tone is at about "
            f"{f_est:.6g} cycles/sample, outside the "
            f"calibration band 0 < freq < 0.5/osr ({cutoff:g}). Use a lower osr "
            "or an in-band training tone."
        )
    return f_est


def _estimate_frequencies(
    bits_stacked: np.ndarray,
    segment_lengths: np.ndarray,
    freq_init: float | np.ndarray | None = 0,
    verbose: int = 0,
    frequency_policy: str = "python",
    nominal_weights: np.ndarray | None = None,
    fit_filter=None,
    *,
    bits_filtered: np.ndarray | None = None,
    full_bits_stacked: np.ndarray | None = None,
    observable_cols: np.ndarray | None = None,
) -> np.ndarray:
    """
    Standardize or estimate the starting frequency for each dataset segment.

    ``frequency_policy="python"`` preserves the historical Python coarse
    estimator based on bit-toggle ordering and spectral quality (and for
    ``osr > 1``, bit-span-scored filtered candidates). ``frequency_policy="matlab"``
    emulates MATLAB ``wcalsin(freq=0)``: estimate candidate frequencies from
    nominally reconstructed prefixes of the rank-patched bit matrix, then take
    their median. Explicit nonzero frequencies are never re-estimated.
    """
    num_datasets = len(segment_lengths)
    if frequency_policy not in {"python", "matlab"}:
        raise ValueError(
            "frequency_policy must be 'python' or 'matlab'; "
            f"got {frequency_policy!r}."
        )

    # --- Part 1: Handle User-Provided Frequencies ---
    if freq_init is not None and not np.all(np.asarray(freq_init) == 0):
        freq_array = np.asarray(freq_init, dtype=float)
        if freq_array.ndim == 0:
            return np.full(num_datasets, float(freq_array))

        if len(freq_array) != num_datasets:
            raise ValueError(
                f"Frequency array length ({len(freq_array)}) must match "
                f"number of datasets ({num_datasets})."
            )
        if np.all(freq_array != 0):
            return freq_array

        # Estimate ONLY the 0-placeholder captures so already-known captures
        # are never passed through auto-estimation or out-of-band rejection.
        zero_idx = np.flatnonzero(freq_array == 0)
        offsets = np.insert(np.cumsum(segment_lengths), 0, 0)
        zero_bits = np.vstack([
            bits_stacked[offsets[k] : offsets[k + 1]] for k in zero_idx
        ])
        zero_lengths = segment_lengths[zero_idx]
        zero_filter = fit_filter.subset(zero_idx) if fit_filter is not None else None
        zero_bits_filt = None
        if bits_filtered is not None and fit_filter is not None:
            v_offsets = np.insert(np.cumsum(fit_filter.valid_lengths), 0, 0)
            zero_bits_filt = np.vstack([
                bits_filtered[v_offsets[k] : v_offsets[k + 1]] for k in zero_idx
            ])
        zero_full_bits = None
        if full_bits_stacked is not None:
            zero_full_bits = np.vstack([
                full_bits_stacked[offsets[k] : offsets[k + 1]] for k in zero_idx
            ])
        estimated = _estimate_frequencies(
            zero_bits,
            zero_lengths,
            freq_init=0,
            verbose=verbose,
            frequency_policy=frequency_policy,
            nominal_weights=nominal_weights,
            fit_filter=zero_filter,
            bits_filtered=zero_bits_filt,
            full_bits_stacked=zero_full_bits,
            observable_cols=observable_cols,
        )
        result = freq_array.copy()
        result[zero_idx] = estimated
        return result

    if fit_filter is not None:
        offsets = np.insert(np.cumsum(segment_lengths), 0, 0)
        v_offsets = np.insert(np.cumsum(fit_filter.valid_lengths), 0, 0)
        estimates = []
        for idx, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
            segment = bits_stacked[start:end]
            full_segment = (
                full_bits_stacked[start:end] if full_bits_stacked is not None else None
            )
            seg_nominal = (
                nominal_weights
                if nominal_weights is not None
                else 2.0 ** np.arange(segment.shape[1] - 1, -1, -1)
            )
            filtered_segment = (
                bits_filtered[v_offsets[idx] : v_offsets[idx + 1]]
                if bits_filtered is not None
                else fit_filter.apply_record(segment)
            )
            if frequency_policy == "matlab":
                _require_inband_tone(segment @ seg_nominal, fit_filter.cutoff)
                prefixes = range(1, min(segment.shape[1], 5) + 1)
                candidates = []
                for count in prefixes:
                    signal = filtered_segment[:, :count] @ seg_nominal[:count]
                    signal = signal - np.mean(signal)
                    start_frequency, _, _ = _inband_peak_frequency(
                        signal, fit_filter.cutoff
                    )
                    candidates.append(
                        estimate_frequency(signal, frequency_estimate=start_frequency)
                    )
                f_med = float(np.median(candidates))
                if f_med >= fit_filter.cutoff:
                    raise ValueError(
                        "The capture's strongest tone is at about "
                        f"{f_med:.6g} cycles/sample, outside the "
                        f"calibration band 0 < freq < 0.5/osr ({fit_filter.cutoff:g}). "
                        "Use a lower osr or an in-band training tone."
                    )
                estimates.append(f_med)
            else:
                estimates.append(
                    _estimate_oversampled_segment_python(
                        segment,
                        filtered_segment,
                        seg_nominal,
                        fit_filter.cutoff,
                        full_segment=full_segment,
                        observable_cols=observable_cols,
                    )
                )
        return fit_filter.bound_frequencies(np.asarray(estimates))

    if frequency_policy == "matlab":
        return _estimate_frequencies_matlab(
            bits_stacked=bits_stacked,
            segment_lengths=segment_lengths,
            nominal_weights=nominal_weights,
            verbose=verbose,
        )

    freq_array = np.zeros(num_datasets)
    row_offsets = np.insert(np.cumsum(segment_lengths), 0, 0)

    for k in range(num_datasets):
        start, end = row_offsets[k], row_offsets[k + 1]
        current_segment = bits_stacked[start:end, :]

        toggles = np.sum(np.diff(current_segment, axis=0) != 0, axis=0)
        sorted_indices = np.argsort(toggles)

        n_use = min(6, current_segment.shape[1])
        assumed_weights = 2 ** np.arange(n_use - 1, -1, -1)

        if verbose == 2:
            print(f"\n[current dataset {k+1}/{num_datasets}] Samples: {segment_lengths[k]}")
            print(f"  - Bit toggle counts: {toggles}")
            print(f"  - Sorted bit indices (low to high toggles): {sorted_indices}")

        indices_A = sorted_indices[:n_use]
        sig_A = (current_segment[:, indices_A] @ assumed_weights).astype(float)

        indices_B = sorted_indices[::-1][:n_use]
        sig_B = (current_segment[:, indices_B] @ assumed_weights).astype(float)

        result_A = compute_spectrum(sig_A)
        result_B = compute_spectrum(sig_B)

        bit_bins = []
        for iter_bit in range(current_segment.shape[1]):
            spec = np.abs(np.fft.rfft(current_segment[:, iter_bit].astype(float) - 0.5))
            bit_bins.append(np.argmax(spec))

        most_common_bin = Counter(bit_bins).most_common(1)[0][0]
        f_anchor = most_common_bin / segment_lengths[k]

        if verbose == 2:
            print(f"  - Bit {iter_bit}: Most common bin: {most_common_bin}, Anchor freq: {f_anchor:.6f}")

        if result_A["metrics"]["sndr_dbc"] >= result_B["metrics"]["sndr_dbc"]:
            winner_sig = sig_A
            mode_str = "A"
        else:
            winner_sig = sig_B
            mode_str = "B"

        f_est = estimate_frequency(winner_sig)

        freq_array[k] = f_est
        if verbose == 2:
            SNDR_A = result_A["metrics"]["sndr_dbc"]
            SNDR_B = result_B["metrics"]["sndr_dbc"]
            Sig_power_A = result_A["metrics"]["sig_pwr_dbfs"]
            Sig_power_B = result_B["metrics"]["sig_pwr_dbfs"]

            print(f"  - Dataset [{k+1}/{num_datasets}]: Mode={mode_str}, SNDR_A={SNDR_A:.1f}, SNDR_B={SNDR_B:.1f}, Freq={f_est:.6f}")
            print(f"  - Dataset [{k+1}/{num_datasets}]: Mode={mode_str}, Sig_Power_A={Sig_power_A:.1f}, Sig_Power_B={Sig_power_B:.1f}, Freq={f_est:.6f}")

    return freq_array


def _estimate_frequencies_matlab(
    bits_stacked: np.ndarray,
    segment_lengths: np.ndarray,
    nominal_weights: np.ndarray | None,
    verbose: int = 0,
) -> np.ndarray:
    """
    MATLAB-compatible coarse frequency estimator for ``wcalsin(freq=0)``.

    MATLAB estimates several candidate frequencies from the first
    ``min(bit_width, 5)`` nominally reconstructed column prefixes and uses
    their median as the starting point for fine search.
    """
    if nominal_weights is None:
        raise ValueError(
            "nominal_weights are required when frequency_policy='matlab'."
        )

    nominal_weights = np.asarray(nominal_weights, dtype=float)
    if nominal_weights.ndim != 1:
        raise ValueError("nominal_weights must be a one-dimensional array.")
    if nominal_weights.size != bits_stacked.shape[1]:
        raise ValueError(
            "nominal_weights length must match the bit matrix column count "
            f"for frequency_policy='matlab'; got {nominal_weights.size} "
            f"weights for {bits_stacked.shape[1]} columns."
        )

    num_datasets = len(segment_lengths)
    freq_array = np.zeros(num_datasets)
    row_offsets = np.insert(np.cumsum(segment_lengths), 0, 0)

    for k in range(num_datasets):
        start, end = row_offsets[k], row_offsets[k + 1]
        current_segment = bits_stacked[start:end, :]
        n_use = min(current_segment.shape[1], 5)

        candidates = np.zeros(n_use)
        for i in range(1, n_use + 1):
            reconstructed = current_segment[:, :i] @ nominal_weights[:i]
            candidates[i - 1] = estimate_frequency(reconstructed)

        freq_array[k] = float(np.median(candidates))

        if verbose == 2:
            print(
                f"\n[current dataset {k + 1}/{num_datasets}] "
                f"Samples: {segment_lengths[k]}"
            )
            print(f"  - MATLAB policy candidate frequencies: {candidates}")
            print(f"  - MATLAB policy median frequency: {freq_array[k]:.12f}")

    return freq_array
