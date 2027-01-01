"""Generate AOUT analysis dashboard with 8 analysis plots in a 2x4 panel."""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from adctoolbox.spectrum import analyze_spectrum
from adctoolbox.spectrum import analyze_spectrum_polar
from adctoolbox.aout import analyze_error_by_value
from adctoolbox.aout import analyze_error_by_phase
from adctoolbox.aout import analyze_decomposition_time
from adctoolbox.aout import analyze_decomposition_polar
from adctoolbox.aout import analyze_error_pdf
from adctoolbox.aout import analyze_error_autocorr

def _populate_core_aout_panels(
    fig,
    axes,
    nrows: int,
    ncols: int,
    signal: np.ndarray,
    fs: float,
    norm_freq,
    resolution: int,
    fit_kwargs: dict,
    *,
    bold_titles: bool = False,
    short_decomp_titles: bool = False,
) -> None:
    """Populate the shared first 8 AOUT diagnostic panels on ``axes[0..7]``."""
    fig.delaxes(axes[1])
    axes[1] = fig.add_subplot(nrows, ncols, 2, projection='polar')
    fig.delaxes(axes[5])
    axes[5] = fig.add_subplot(nrows, ncols, 6, projection='polar')

    title_kw = {'fontsize': 12, 'fontweight': 'bold'} if bold_titles else {'fontsize': 12}

    plt.sca(axes[0])
    analyze_spectrum(signal, fs=fs)
    axes[0].set_title('(1) Spectrum', **title_kw)

    plt.sca(axes[1])
    analyze_spectrum_polar(signal, fs=fs)
    axes[1].set_title('(2) Spectrum Polar', pad=20, **title_kw)

    analyze_error_by_value(
        signal, norm_freq=norm_freq, ax=axes[2], title='(3) Error by Value', **fit_kwargs
    )
    analyze_error_by_phase(
        signal, norm_freq=norm_freq, ax=axes[3], title='(4) Error by Phase', **fit_kwargs
    )
    analyze_decomposition_time(
        signal,
        frequency=norm_freq,
        ax=axes[4],
        title='(5) Decomposition Time' if short_decomp_titles else '(5) Time Domain Error Decomposition',
        **fit_kwargs,
    )
    analyze_decomposition_polar(
        signal,
        frequency=norm_freq,
        ax=axes[5],
        title='(6) Decomposition Polar' if short_decomp_titles else '(6) Polar Plot of Error Decomposition',
        **fit_kwargs,
    )
    analyze_error_pdf(
        signal, resolution=resolution, frequency=norm_freq, ax=axes[6], title='(7) Error PDF', **fit_kwargs
    )
    analyze_error_autocorr(
        signal, frequency=norm_freq, ax=axes[7], title='(8) Error Autocorrelation', **fit_kwargs
    )


def generate_aout_dashboard(signal, fs=1.0, freq=None, output_path=None, resolution=12):
    """
    Generate comprehensive analysis dashboard with 8 subplots in a 2x4 panel.

    Parameters
    ----------
    signal : array_like
        Input signal (ADC output or analog signal)
    fs : float, optional
        Sampling frequency (default: 1.0 for normalized frequency)
    freq : float, optional
        Signal frequency in Hz (default: None, auto-estimate)
        Will be converted to normalized frequency where needed
    output_path : str or Path, optional
        Path to save figure (default: None, don't save)
    resolution : int, optional
        ADC resolution in bits (default: 12)

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object containing the dashboard
    axes : ndarray
        Array of axes objects (2x4 grid, flattened)
    """

    signal = np.asarray(signal).flatten()
    norm_freq = freq / fs if freq is not None else None
    fit_kwargs = {"max_iterations": 0} if norm_freq is not None else {}

    fig, axes = plt.subplots(2, 4, figsize=(26, 12))
    axes = axes.flatten()
    _populate_core_aout_panels(
        fig, axes, 2, 4, signal, fs, norm_freq, resolution, fit_kwargs,
        bold_titles=False, short_decomp_titles=False,
    )

    plt.tight_layout()
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"[Dashboard saved] -> {output_path}")
        plt.close(fig)

    return fig, axes
