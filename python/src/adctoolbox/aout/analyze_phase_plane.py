"""Phase plane analysis: visualize ADC data in phase space to detect anomalies."""

import numpy as np
import matplotlib.pyplot as plt

def _pair_outlier_mask_for_lag(
    data_centered: np.ndarray,
    lag: int,
    threshold: float,
) -> tuple[np.ndarray | None, float]:
    """Flag outlier pairs (x[n], x[n+lag]) using an invariant shifted-ellipse model.

    For any sinusoidal trajectory x[n] = A*cos(w*n + phi) + dc and any non-degenerate
    lag d (sin(w*d) != 0), rotated coordinates p = (u + v)/2 and q = (u - v)/2 satisfy
    (p - dc_res)^2 / ra^2 + q^2 / rb^2 = 1 identically, regardless of lag angle or
    unknown DC offset. Returns (mask, relative_thickness) or (None, inf) if degenerate.
    """
    u = data_centered[:-lag]
    v = data_centered[lag:]
    n_p = len(u)
    if n_p < 5:
        return None, float("inf")

    p = 0.5 * (u + v)
    q = 0.5 * (u - v)
    p2 = p * p
    q2 = q * q

    mad_p2 = float(np.median(np.abs(p2 - np.median(p2))))
    mad_q2 = float(np.median(np.abs(q2 - np.median(q2))))
    discrete_degenerate = (
        mad_p2 <= 1e-10 * max(float(np.median(p2)), 1e-12)
        or mad_q2 <= 1e-10 * max(float(np.median(q2)), 1e-12)
    )

    fitted = False
    r = None
    if not discrete_degenerate:
        scale_p = max(float(np.median(np.abs(p))) * 1.4826, 1e-12)
        scale_q = max(float(np.median(np.abs(q))) * 1.4826, 1e-12)
        d_raw = (p / scale_p) ** 2 + (q / scale_q) ** 2
        keep = d_raw <= np.percentile(d_raw, 85.0) * 1.2 + 1e-12
        if np.sum(keep) < 4:
            keep = np.ones(n_p, dtype=bool)

        # Solve p^2 = (2*dc)*p + (-ra^2/rb^2)*q^2 + (ra^2 - dc^2)*1 via 2-pass trimmed LS
        X = np.column_stack([p, q2, np.ones(n_p)])
        for _ in range(2):
            w, _, rank, _ = np.linalg.lstsq(X[keep], p2[keep], rcond=None)
            if rank < 3 or w[1] >= 0.0:
                fitted = False
                break
            dc = 0.5 * w[0]
            ra2 = w[2] + dc * dc
            rb2 = ra2 / (-w[1])
            if ra2 <= 1e-24 or rb2 <= 1e-24:
                fitted = False
                break
            if min(ra2, rb2) / max(ra2, rb2) < 0.04:
                fitted = False
                break
            r = np.sqrt((p - dc) ** 2 / ra2 + q2 / rb2)
            r_med = float(np.median(r))
            dev = np.abs(r - r_med)
            keep = dev <= np.percentile(dev, 85.0) * 1.2 + 1e-12
            fitted = True
            if np.sum(keep) < 4:
                break

    if not fitted:
        # Fallback for discrete-phase circles (e.g. exact f = 0.25 where p^2, q^2
        # are constant on clean points) or non-elliptical constant-radius rings.
        r = np.sqrt(u * u + v * v)
        r_med = float(np.median(r))
        if r_med <= 1e-12:
            return None, float("inf")
        dev = np.abs(r - r_med)
        r_sig = max(float(np.median(dev)) * 1.4826, 1e-12)
        if r_sig / r_med > 0.2:
            return None, float("inf")
        return dev > (threshold * r_sig), float(r_sig / r_med)

    r_med = float(np.median(r))
    dev = np.abs(r - r_med)
    r_sig = max(float(np.median(dev)) * 1.4826, 1e-12)
    return dev > (threshold * r_sig), float(r_sig / max(r_med, 1e-12))


def _attribute_sample_outliers(
    data: np.ndarray,
    primary_lag: int,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (primary_pair_mask, sample_outlier_mask) via multi-lag consensus.

    A single lag k cannot uniquely distinguish a true glitch at sample m from
    two glitches spaced by 2k (whose pair flags overlap at the clean midpoint
    m) or boundary glitches suppressed by a glitch at distance 2k. Evaluating
    up to 5 well-conditioned lags and taking a strict majority vote across all
    in-bounds partners of each sample m eliminates midpoint ghosts and boundary
    dropouts while remaining exact for isolated glitches and closely spaced
    bursts (spacing 1, k, 2k, endpoints).
    """
    N = len(data)
    data_centered = data - float(np.median(data))

    cand_lags = [primary_lag]
    for step in (1, 2, 3, -1, -2, 2 * primary_lag - 1, 2 * primary_lag + 1,
                 3 * primary_lag, 5 * primary_lag, 7 * primary_lag):
        d = primary_lag + step if abs(step) <= 3 else step
        if 1 <= d < N and d not in cand_lags:
            cand_lags.append(d)
    for d in range(1, min(N, 64)):
        if d not in cand_lags:
            cand_lags.append(d)

    scored: list[tuple[float, int, np.ndarray]] = []
    primary_mask: np.ndarray | None = None
    for d in cand_lags:
        mask_d, rel_sig = _pair_outlier_mask_for_lag(data_centered, d, threshold)
        if d == primary_lag and mask_d is not None:
            primary_mask = mask_d
        if mask_d is not None:
            scored.append((rel_sig, d, mask_d))
        if len(scored) >= 12:
            break

    if primary_mask is None:
        xc = data[:-primary_lag] - np.mean(data[:-primary_lag])
        yc = data[primary_lag:] - np.mean(data[primary_lag:])
        radius = np.sqrt(xc**2 + yc**2)
        dev = np.abs(radius - np.median(radius))
        r_sig = max(float(np.median(dev)) * 1.4826, 1e-12)
        primary_mask = dev > (threshold * r_sig)

    if not scored:
        return primary_mask, np.zeros(N, dtype=bool)

    scored.sort(key=lambda item: (round(item[0], 4), item[1]))
    chosen = scored[:5]

    votes = np.zeros(N, dtype=int)
    trials = np.zeros(N, dtype=int)
    for _, d, mask_d in chosen:
        n_p = len(mask_d)
        m_int = mask_d.astype(int)
        votes[:n_p] += m_int
        trials[:n_p] += 1
        votes[d:] += m_int
        trials[d:] += 1

    sample_mask = (trials > 0) & (votes * 2 > trials)
    return primary_mask, sample_mask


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
        # Remove DC
        data_ac = data - np.mean(data)

        # FFT to find dominant frequency
        # Hanning window helps with spectral leakage for non-coherent sampling
        fft_mag = np.abs(np.fft.rfft(data_ac * np.hanning(N)))
        peak_idx = np.argmax(fft_mag[1:]) + 1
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

    # --- 2. Construct Phase Space Vectors ---
    # x axis: current sample, y axis: delayed sample
    x_vec = data[:-k]
    y_vec = data[k:]

    # --- 3. Outlier Detection (Sparkle Hunter) ---
    outlier_mask = np.zeros_like(x_vec, dtype=bool)
    sample_outlier_mask = np.zeros(N, dtype=bool)

    if detect_outliers:
        outlier_mask, sample_outlier_mask = _attribute_sample_outliers(
            data, primary_lag=k, threshold=threshold
        )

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

            # Annotate the first few detected outlier samples at their actual pair point
            n_pairs = len(x_vec)
            for idx in outlier_indices[:3]:
                if idx < n_pairs and outlier_mask[idx]:
                    pair_idx = int(idx)
                elif idx >= k and (idx - k) < n_pairs and outlier_mask[idx - k]:
                    pair_idx = int(idx - k)
                else:
                    pair_idx = int(min(idx, n_pairs - 1))
                ax.annotate(f'idx:{idx}', (x_vec[pair_idx], y_vec[pair_idx]),
                            fontsize=8, xytext=(5, 5), textcoords='offset points')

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
