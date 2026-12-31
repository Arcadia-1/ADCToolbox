"""Phase plane analysis: visualize ADC data in phase space to detect anomalies."""

import numpy as np
import matplotlib.pyplot as plt

def _estimate_circle_center(data: np.ndarray, lag: int, s_primary: float) -> float:
    """Estimate robust phase-plane circle center immune to sparkles and partial cycles."""
    d_med = float(np.median(data))
    d_mad = max(float(np.median(np.abs(data - d_med))) * 1.4826, 1e-12)
    keep_1d = np.abs(data - d_med) <= 2.2 * d_mad
    c_fallback = float(np.mean(data[keep_1d])) if np.sum(keep_1d) >= 4 else d_med
    if s_primary < 0.95:
        return c_fallback

    u = data[:-lag] - d_med
    v = data[lag:] - d_med

    def _fit_center(mask: np.ndarray) -> float | None:
        if np.sum(mask) < 4:
            return None
        s = u[mask] + v[mask]
        if float(np.std(s)) < 1e-12:
            return None
        w, _, rank, _ = np.linalg.lstsq(
            np.column_stack([s, np.ones(len(s))]), u[mask] ** 2 + v[mask] ** 2, rcond=None
        )
        if rank < 2:
            return None
        dc = 0.5 * float(w[0])
        return d_med + dc if abs(dc) <= 2.0 * d_mad else None

    # Pass 1: exclude sparkles beyond clean-sine envelope before quadratic OLS
    keep1 = (np.abs(u) <= 2.2 * d_mad) & (np.abs(v) <= 2.2 * d_mad)
    if np.sum(keep1) < 4:
        keep1 = (np.abs(u) <= 3.5 * d_mad) & (np.abs(v) <= 3.5 * d_mad)
    c1 = _fit_center(keep1)
    if c1 is None:
        c1 = c_fallback

    # Pass 2: trim radially around Pass-1 center to remove any in-envelope sparkles
    r = np.sqrt((data[:-lag] - c1) ** 2 + (data[lag:] - c1) ** 2)
    r_med = float(np.median(r))
    dev = np.abs(r - r_med)
    r_sig = max(float(np.median(dev)) * 1.4826, 1e-12)
    keep2 = dev <= max(3.0 * r_sig, 0.05 * max(r_med, 1e-12))
    c2 = _fit_center(keep2)
    return c1 if c2 is None else c2


def _estimate_dominant_freq(data: np.ndarray) -> tuple[float, int]:
    """Estimate dominant normalized frequency from a sparkle-clipped Hann FFT."""
    N = len(data)
    d_med = float(np.median(data))
    d_mad = max(float(np.median(np.abs(data - d_med))) * 1.4826, 1e-12)
    d_clip = np.clip(data - d_med, -5.0 * d_mad, 5.0 * d_mad)
    fft_mag = np.abs(np.fft.rfft(d_clip * np.hanning(N)))
    fft_mag[0] = 0.0
    peak_idx = int(np.argmax(fft_mag))
    if 0 < peak_idx < len(fft_mag) - 1:
        L, C, R = fft_mag[peak_idx - 1], fft_mag[peak_idx], fft_mag[peak_idx + 1]
        if R >= L:
            delta = (2.0 * R - C) / max(C + R, 1e-30)
        else:
            delta = -(2.0 * L - C) / max(C + L, 1e-30)
        f_dom = (peak_idx + float(np.clip(delta, -0.5, 0.5))) / N
    else:
        f_dom = peak_idx / N
    return f_dom, peak_idx


def _circular_pair_mask(
    data_centered: np.ndarray,
    lag: int,
    threshold: float,
) -> tuple[np.ndarray, float, float]:
    """Flag outlier pairs (x[n], x[n+lag]) on the circular phase-plane ring."""
    u = data_centered[:-lag]
    v = data_centered[lag:]
    r = np.sqrt(u * u + v * v)
    r_med = float(np.median(r))
    dev = np.abs(r - r_med)
    r_sig = max(float(np.median(dev)) * 1.4826, 1e-12)
    return dev > (threshold * r_sig), r_med, r_sig


def _attribute_sample_outliers(
    data: np.ndarray,
    primary_lag: int,
    threshold: float,
) -> np.ndarray:
    """Return sample_outlier_mask via multi-lag circular phase-plane consensus.

    Evaluates the circular phase-plane radius at ``primary_lag`` and up to 4
    additional quadrature-equivalent lags (sharing the same ring radius and
    thickness, so smooth HD2/clipping/AM/jitter trajectories never trigger
    elliptical false positives). Taking a strict majority vote over all
    in-bounds partners of each sample eliminates ghost midpoints (glitches
    spaced by 2*lag) and boundary dropouts while remaining exact for isolated
    glitches, lag-spaced pairs, bursts, and endpoint glitches.
    """
    N = len(data)
    f_dom, _ = _estimate_dominant_freq(data)
    s_primary = abs(float(np.sin(2.0 * np.pi * f_dom * primary_lag))) if f_dom > 0.0 else 0.0

    c0 = _estimate_circle_center(data, primary_lag, s_primary)
    d0 = data - c0

    m_k, r_med_k, r_sig_k = _circular_pair_mask(d0, primary_lag, threshold)
    if not np.any(m_k):
        return np.zeros(N, dtype=bool)

    s_thresh = min(0.98, 0.95 * s_primary) if s_primary >= 0.5 else 0.98
    aux_cands: list[tuple[float, int]] = []
    max_d = min(N - 1, max(12 * primary_lag, 256))
    if f_dom > 0.0:
        for d in range(1, max_d + 1):
            if d == primary_lag:
                continue
            s_val = abs(float(np.sin(2.0 * np.pi * f_dom * d)))
            if s_val >= s_thresh:
                aux_cands.append((s_val, d))
    aux_cands.sort(key=lambda item: (-round(item[0], 3), item[1]))

    chosen: list[tuple[int, np.ndarray]] = [(primary_lag, m_k)]
    for _, d in aux_cands:
        if len(chosen) >= 5:
            break
        m_d, rm_d, rs_d = _circular_pair_mask(d0, d, threshold)
        # Accept only lags sharing the same circular phase-plane geometry
        if (
            abs(rm_d - r_med_k) <= 0.05 * max(r_med_k, 1e-12)
            and rs_d <= max(1.5 * r_sig_k, 1e-6 * max(r_med_k, 1.0))
        ):
            chosen.append((d, m_d))

    votes = np.zeros(N, dtype=int)
    trials = np.zeros(N, dtype=int)
    for d, mask_d in chosen:
        n_p = len(mask_d)
        m_int = mask_d.astype(int)
        votes[:n_p] += m_int
        trials[:n_p] += 1
        votes[d:] += m_int
        trials[d:] += 1

    return (trials > 0) & (votes * 2 > trials)


def analyze_phase_plane(data, lag='auto', fs=1.0, detect_outliers=True, threshold=4.0, ax=None, title=None, create_plot: bool = True):
    """
    PhaseScope: Visualize ADC data in phase space to detect anomalies.

    Plots x[n] vs x[n+k] to reveal hysteresis, sparkle codes, and quantization issues.

    Parameters
    ----------
    data : array_like
        1D array of ADC codes or voltage data.
    lag : int or 'auto'
        Delay samples (k).
        - 'auto': Calculates optimal k for a circular plot (approx 90 deg phase shift).
        - int: Manual delay (e.g., 1 for adjacent code check).
    fs : float
        Sampling frequency (only used for 'auto' lag calculation text).
    detect_outliers : bool
        If True, highlights points that deviate significantly from the main trajectory.
    threshold : float
        Sigma threshold for outlier detection (default 4.0).
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, creates new figure.
    title : str, optional
        Custom title for the plot.
    create_plot : bool
        Whether to render the plot immediately.

    Returns
    -------
    dict
        'lag': The integer lag used.
        'outliers': Indices of detected outlier points.
    """
    data = np.asarray(data)
    N = len(data)
    
    # --- 1. Auto-Lag Calculation (Deep Search Mode) ---
    if lag == 'auto':
        # Clip extreme sparkle codes before dominant-frequency FFT so massive
        # outliers cannot distort auto-lag selection.
        _, peak_idx = _estimate_dominant_freq(data)
        norm_freq = peak_idx / N  # fin / fs

        if norm_freq <= 0:
            k = 1
        else:
            # Deep Search for Near-Nyquist Sampling:
            # For signals close to Fs/2, adjacent samples have ~180° phase difference.
            # The small phase slip accumulates - e.g., 7.6° slip → 90° after ~12 samples.
            #
            # Dynamic search limit based on signal frequency:
            # - For low-frequency oversampled signals, we need to search further
            # - Target is ~1/4 period (90 degrees), with margin for estimation error
            # - Prevent excessive search that could pick up jitter/drift artifacts

            # For tones near DC or near Nyquist, the phase slip per sample is
            # min(f, 0.5 - f); reaching 90 deg requires k ≈ 0.25 / slip.
            phase_slip = min(norm_freq, abs(0.5 - norm_freq))
            estimated_period = 1.0 / max(phase_slip, 1e-6)
            search_limit = min(N // 2, max(int(estimated_period * 0.6) + 20, 20))
            best_k = 1
            best_metric = -1

            for candidate_k in range(1, search_limit):
                phase_shift = 2 * np.pi * norm_freq * candidate_k
                # We want sin(phase) close to 1 or -1 (i.e., 90 or 270 degrees)
                metric = np.abs(np.sin(phase_shift))

                # Very small distance penalty: only prefer smaller k if circularity is equal
                # Reduced from 0.01 to 0.0001 to allow algorithm to confidently choose k=12
                # when it's actually optimal (rather than settling for k=1 with worse circularity)
                score = metric - (candidate_k * 0.0001)

                if score > best_metric:
                    best_metric = score
                    best_k = candidate_k

            k = best_k
    else:
        k = int(lag)

    if k <= 0 or k >= N:
        raise ValueError(f"Lag {k} must be in [1, {N - 1}] for data length {N}.")

    if isinstance(threshold, (bool, np.bool_)) or (
        isinstance(threshold, np.ndarray) and threshold.dtype == np.bool_
    ):
        raise ValueError(f"threshold must be finite and positive, got {threshold!r}")
    threshold_f = float(threshold)
    if not np.isfinite(threshold_f) or threshold_f <= 0.0:
        raise ValueError(f"threshold must be finite and positive, got {threshold!r}")

    # --- 2. Construct Phase Space Vectors ---
    # x axis: current sample, y axis: delayed sample
    x_vec = data[:-k]
    y_vec = data[k:]

    # --- 3. Outlier Detection (Sparkle Hunter) ---
    outlier_mask = np.zeros_like(x_vec, dtype=bool)
    sample_outlier_mask = np.zeros(N, dtype=bool)

    if detect_outliers:
        sample_outlier_mask = _attribute_sample_outliers(
            data, primary_lag=k, threshold=threshold_f
        )
        # Keep plotted anomalous pairs strictly synchronized with confirmed outlier samples
        outlier_mask = sample_outlier_mask[:-k] | sample_outlier_mask[k:]

    outlier_indices = np.flatnonzero(sample_outlier_mask)

    # --- 4. Visualization ---
    if create_plot:
        # Use current axes if available, otherwise use pyplot's implicit axes
        if ax is None:
            ax = plt.gca()

        # Plot Main Trajectory (Normal points)
        # For large datasets (>20k points), use hexbin for performance and density visualization
        # For small datasets, use scatter for clarity
        if len(x_vec) > 20000:
            ax.hexbin(x_vec[~outlier_mask], y_vec[~outlier_mask],
                      gridsize=80, cmap='Blues', mincnt=1, alpha=0.6, linewidths=0.2)
        else:
            ax.scatter(x_vec[~outlier_mask], y_vec[~outlier_mask],
                       s=2, c='blue', alpha=0.3, label='Trajectory', edgecolors='none')

        # Plot Outliers (Red markers) - always show these regardless of data size
        if np.any(outlier_mask):
            ax.scatter(x_vec[outlier_mask], y_vec[outlier_mask],
                       s=20, c='red', marker='x', label='Anomalies', linewidth=1.5, zorder=10)

            # Annotate up to 3 confirmed outlier samples that belong to at least one plotted pair
            n_pairs = len(x_vec)
            annotated = 0
            for idx in outlier_indices:
                if annotated >= 3:
                    break
                if idx < n_pairs:
                    pair_idx = int(idx)
                elif idx >= k and (idx - k) < n_pairs:
                    pair_idx = int(idx - k)
                else:
                    # When k > N // 2, interior samples in [N - k, k) are not in any plotted pair
                    continue
                ax.annotate(f'idx:{idx}', (x_vec[pair_idx], y_vec[pair_idx]),
                            fontsize=8, xytext=(5, 5), textcoords='offset points')
                annotated += 1

        # Formatting
        if title is not None:
            ax.set_title(title, fontsize=12, fontweight='bold')
        else:
            ax.set_title(f"Phase Plane Analysis (Lag k={k})", fontsize=12, fontweight='bold')

        ax.set_xlabel("x[n]", fontsize=10)
        ax.set_ylabel(f"x[n+{k}]", fontsize=10)
        ax.grid(True, which='both', alpha=0.3)
        ax.axis('equal')  # Critical for circular geometry

        # Add stats text box - compact version for all cases
        stats_text = f'Lag: {k}\nOutliers: {len(outlier_indices)}'
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                 verticalalignment='top', fontsize=8,
                 bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8, edgecolor='gray'))

    return {
        "lag": k,
        "outliers": outlier_indices
    }
