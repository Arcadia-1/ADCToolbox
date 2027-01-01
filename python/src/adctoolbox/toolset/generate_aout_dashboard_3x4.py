"""Generate AOUT analysis dashboard with 12 analysis plots in a 3x4 panel."""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from adctoolbox.aout import analyze_error_spectrum
from adctoolbox.aout import analyze_error_envelope_spectrum
from adctoolbox.aout import analyze_phase_plane
from adctoolbox.aout import analyze_error_phase_plane
from adctoolbox.toolset.generate_aout_dashboard import _populate_core_aout_panels

def generate_aout_dashboard(signal, fs=1.0, freq=None, output_path=None, resolution=12, show=False):
    """
    Generate comprehensive analysis dashboard with 12 subplots in a 3x4 panel.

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
    show : bool, optional
        Whether to display figure (default: False)

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object containing the dashboard
    axes : ndarray
        Array of axes objects (3x4 grid, flattened)
    """

    signal = np.asarray(signal).flatten()
    norm_freq = freq / fs if freq is not None else None
    fit_kwargs = {"max_iterations": 0} if norm_freq is not None else {}

    fig, axes = plt.subplots(3, 4, figsize=(32, 18))
    axes = axes.flatten()
    _populate_core_aout_panels(
        fig, axes, 3, 4, signal, fs, norm_freq, resolution, fit_kwargs,
        bold_titles=True, short_decomp_titles=True,
    )

    # Plot 9: analyze_error_spectrum
    analyze_error_spectrum(
        signal,
        fs=fs,
        frequency=norm_freq,
        ax=axes[8],
        title='(9) Error Spectrum',
        **fit_kwargs,
    )

    # Plot 10: analyze_error_envelope_spectrum
    analyze_error_envelope_spectrum(
        signal,
        fs=fs,
        frequency=norm_freq,
        ax=axes[9],
        title='(10) Error Envelope Spectrum',
        **fit_kwargs,
    )

    # Plot 11: analyze_phase_plane
    plt.sca(axes[10])
    analyze_phase_plane(signal, fs=fs, ax=axes[10], title='(11) Phase Plane')

    # Plot 12: analyze_error_phase_plane
    plt.sca(axes[11])
    analyze_error_phase_plane(
        signal,
        fs=fs,
        ax=axes[11],
        title='(12) Error Phase Plane',
    )

    # Overall title
    fig.suptitle('Comprehensive ADC Analysis Dashboard (12 Tools)',
                 fontsize=16, fontweight='bold', y=0.995)

    plt.tight_layout()

    # Save if requested
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"[Dashboard saved] -> {output_path}")

    if show:
        plt.show()
    elif output_path is not None:
        plt.close(fig)

    return fig, axes
