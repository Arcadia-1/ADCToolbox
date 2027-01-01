"""Overflow detection for sub-radix SAR ADC via residue distribution analysis.

Analyzes residue distribution at each bit position to detect overflow conditions.
This is useful for sub-radix-2 SAR ADC calibration and redundancy analysis.

Ported from MATLAB: bitchk.m (legacy overflowChk.m)
"""

import numpy as np
import matplotlib.pyplot as plt

def analyze_overflow(
    raw_code: np.ndarray,
    weight: np.ndarray,
    ofb: int | None = None,
    create_plot: bool = True,
    ax=None,
    title: str | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Analyze residue distribution at each bit position for overflow detection.

    Calculates normalized residue (remaining bits weighted sum) and detects
    overflow conditions where residue exceeds [0, 1] range.

    Parameters
    ----------
    raw_code : np.ndarray
        Digital codes array, shape (N, M) where N=samples, M=bits (MSB first)
    weight : np.ndarray
        Weight array for each bit, shape (M,)
    ofb : int, optional
        Overflow bit position whose overflow/underflow samples are traced across
        earlier (more-significant) bit columns in the scatter plot (MATLAB
        ``bitchk.m`` ``chkpos`` convention: ``1`` = LSB, ``M`` = MSB; default
        ``M``). Returned ``ovf_percent_zero`` / ``ovf_percent_one`` are always
        computed independently per bit column; ``ofb`` only controls which bit's
        saturated samples are highlighted in red/yellow across columns from MSB
        down to bit ``ofb`` (``ii <= M - ofb``) for root-cause redundancy
        tracing.
    create_plot : bool, default=True
        If True, generate residue distribution visualization
    ax : plt.Axes, optional
        Axes to plot on. If None, uses current axes (plt.gca())
    title : str, optional
        Title for the plot. If None, no title is set

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        - range_min: Minimum normalized residue per bit (shape M,)
        - range_max: Maximum normalized residue per bit (shape M,)
        - ovf_percent_zero: Underflow percentage per bit (shape M,)
        - ovf_percent_one: Overflow percentage per bit (shape M,)

    Notes
    -----
    - A bit segment is the sub-code formed from one bit to the LSB.
    - Residue is normalized by dividing by the sum of weights in the segment.
    - In the scatter plot, samples that saturate at bit ``ofb`` (column index
      ``chkpos_idx = M - ofb``) are intentionally highlighted with the same
      sample mask on columns ``0 .. chkpos_idx`` so you can inspect where
      bit-``ofb`` overflows originated in preceding MSB residue distributions
      (matching MATLAB ``bitchk.m``). Columns strictly below bit ``ofb``
      (``ii > chkpos_idx``) only display non-overflow samples.
    """
    raw_code = np.asarray(raw_code)
    weight = np.asarray(weight)

    if raw_code.ndim == 1:
        raw_code = raw_code.reshape(-1, 1)

    N, M = raw_code.shape

    if len(weight) != M:
        raise ValueError(f"Weight length ({len(weight)}) must match number of bits ({M})")

    # Default ofb is M (MSB, MATLAB convention: 1=LSB, M=MSB)
    if ofb is None:
        ofb = M
    else:
        if not isinstance(ofb, (int, np.integer)) or isinstance(ofb, bool):
            raise ValueError(f"ofb must be an integer in [1, {M}], got {ofb!r}")
        ofb = int(ofb)
        if ofb < 1 or ofb > M:
            raise ValueError(f"ofb must be in [1, {M}], got {ofb}")

    data_decom = np.full((N, M), np.nan, dtype=float)
    range_min = np.full(M, np.nan, dtype=float)
    range_max = np.full(M, np.nan, dtype=float)
    ovf_percent_zero = np.zeros(M)
    ovf_percent_one = np.zeros(M)

    # An all-ones tail gives tmp == sum_weight mathematically, but the dot
    # product and np.sum add the same weights in different orders, so the
    # normalized residue can land one rounding step below 1. Compare with a
    # tolerance of a few ulp per summed term.
    overflow_tolerance = 8 * np.finfo(float).eps * M

    # Calculate normalized residue at each bit position (matching MATLAB bitchk.m)
    for ii in range(M):
        # Weighted sum of remaining bits (from current bit to LSB)
        tmp = raw_code[:, ii:] @ weight[ii:]

        # Normalize by sum of remaining weights; when the suffix weight sum is 0,
        # match MATLAB bitchk.m by setting the normalized residue and envelope to 0
        # so overflow percentage reports 100% underflow (0% overflow) and ofb/plot
        # behavior stays well-defined instead of leaving silent NaNs.
        sum_weight = float(np.sum(weight[ii:]))
        if sum_weight == 0.0:
            decom = np.zeros(N, dtype=float)
            data_decom[:, ii] = 0.0
            range_min[ii] = 0.0
            range_max[ii] = 0.0
        else:
            decom = tmp / sum_weight
            data_decom[:, ii] = decom
            range_min[ii] = float(np.min(decom))
            range_max[ii] = float(np.max(decom))

        # Calculate overflow percentages
        ovf_percent_zero[ii] = np.sum(decom <= overflow_tolerance) / N * 100
        ovf_percent_one[ii] = np.sum(decom >= 1 - overflow_tolerance) / N * 100

    # Detect overflow at specified bit position (used to trace those samples
    # across earlier MSB columns 0..chkpos_idx, matching MATLAB bitchk.m).
    # MATLAB: chkpos_idx = M - chkpos + 1 -> Python 0-indexed: M - ofb
    chkpos_idx = M - ofb
    ovf_zero = data_decom[:, chkpos_idx] <= overflow_tolerance
    ovf_one = data_decom[:, chkpos_idx] >= 1 - overflow_tolerance
    non_ovf = ~(ovf_zero | ovf_one)

    # Only plot if display requested
    if create_plot:
        if ax is None:
            ax = plt.gca()

        # Reference lines at 0 and 1 (matching MATLAB)
        ax.plot([0, M + 1], [1, 1], '-k', linewidth=0.5)
        ax.plot([0, M + 1], [0, 0], '-k', linewidth=0.5)

        # Plot min/max range envelope (matching MATLAB)
        bit_positions = np.arange(1, M + 1)
        ax.plot(bit_positions, range_min, '-r', linewidth=1.5)
        ax.plot(bit_positions, range_max, '-r', linewidth=1.5)

        # Scatter plot for each bit position (matching MATLAB bitchk.m style)
        n_non_ovf = int(np.sum(non_ovf))
        n_ovf_one = int(np.sum(ovf_one))
        n_ovf_zero = int(np.sum(ovf_zero))
        alpha_normal = min(max(10 / N, 0.01), 1)
        alpha_one = min(max(10 / n_ovf_one, 0.01), 1) if n_ovf_one > 0 else 1.0
        alpha_zero = min(max(10 / n_ovf_zero, 0.01), 1) if n_ovf_zero > 0 else 1.0

        for ii in range(M):
            # Normal samples (blue)
            if n_non_ovf > 0:
                ax.scatter(
                    np.ones(n_non_ovf) * (ii + 1),
                    data_decom[non_ovf, ii],
                    s=36,
                    facecolors='b',
                    edgecolors='b',
                    alpha=alpha_normal,
                    linewidths=0.5
                )

            # Trace bit-ofb overflow/underflow samples only up to chkpos_idx
            # (MSB..ofb), matching MATLAB bitchk.m; columns below ofb are omitted.
            if ii <= chkpos_idx:
                if n_ovf_one > 0:
                    ax.scatter(
                        np.ones(n_ovf_one) * (ii + 1) - 0.2,
                        data_decom[ovf_one, ii],
                        s=36,
                        facecolors='r',
                        edgecolors='r',
                        alpha=alpha_one,
                        linewidths=0.5
                    )

                if n_ovf_zero > 0:
                    ax.scatter(
                        np.ones(n_ovf_zero) * (ii + 1) + 0.2,
                        data_decom[ovf_zero, ii],
                        s=36,
                        facecolors='y',
                        edgecolors='y',
                        alpha=alpha_zero,
                        linewidths=0.5
                    )

            # Percentage labels (bold/colored at checked bit ofb when non-zero)
            zero_kw = {'color': 'olive', 'fontweight': 'bold'} if (ii == chkpos_idx and ovf_percent_zero[ii] > 0) else {}
            one_kw = {'color': 'r', 'fontweight': 'bold'} if (ii == chkpos_idx and ovf_percent_one[ii] > 0) else {}
            ax.text(ii + 1, -0.05, f'{ovf_percent_zero[ii]:.1f}%', ha='center', va='top', fontsize=10, **zero_kw)
            ax.text(ii + 1, 1.05, f'{ovf_percent_one[ii]:.1f}%', ha='center', va='bottom', fontsize=10, **one_kw)

        # Set axis limits and labels (matching MATLAB)
        ax.set_xlim([0, M + 1])
        ax.set_ylim([-0.1, 1.1])

        # X-axis ticks: bit positions from MSB to LSB
        ax.set_xticks(bit_positions)
        ax.set_xticklabels([str(M - i) for i in range(M)])

        ax.set_xlabel('bit')
        ax.set_ylabel('Residue Distribution')

        # Set title if provided
        if title is not None:
            ax.set_title(title)

    return range_min, range_max, ovf_percent_zero, ovf_percent_one
