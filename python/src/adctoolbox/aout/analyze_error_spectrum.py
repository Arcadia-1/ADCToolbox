"""Error spectrum analysis.

Analyzes the spectrum of the fitting error signal directly to reveal
frequency components and error characteristics.
"""

import numpy as np
import matplotlib.pyplot as plt

from adctoolbox.spectrum import analyze_spectrum
from adctoolbox.fundamentals.fit_sine_4param import fit_sine_4param
from adctoolbox.aout._fit_diagnostics import extract_fit_diagnostics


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


def _resolve_residual_max_scale_range(max_scale_range):
    """Convert an ADC full-scale declaration into a centered peak amplitude for residuals.

    Because ``error_signal = signal - sig_ideal`` is zero-centered, passing a
    unipolar ADC tuple like ``(0, 1)`` directly to ``analyze_spectrum`` triggers
    false raw-range overrange warnings whenever residuals go negative. Converting
    ``(lo, hi)`` to its equivalent centered peak ``0.5 * (hi - lo)`` preserves
    exact dBFS scaling (matching ``_prepare_fft_input``) while checking overrange
    against ``±0.5 * (hi - lo)``.
    """
    if max_scale_range is None:
        return None
    if _contains_bool_or_complex(max_scale_range):
        raise ValueError(
            f"max_scale_range must be a real positive scalar peak or (min, max) pair, got {max_scale_range!r}"
        )
    if np.ndim(max_scale_range) > 0:
        arr = np.asarray(max_scale_range, dtype=float)
        if arr.ndim != 1 or arr.size != 2:
            raise ValueError(
                f"max_scale_range sequence must have 2 elements (min, max), got shape {arr.shape}"
            )
        lo, hi = float(arr[0]), float(arr[1])
        if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
            raise ValueError(
                f"max_scale_range (min, max) must be finite with max > min, got ({lo}, {hi})"
            )
        return 0.5 * (hi - lo)

    peak = float(max_scale_range)
    if not np.isfinite(peak) or peak <= 0.0:
        raise ValueError(f"max_scale_range scalar peak must be finite and > 0, got {max_scale_range!r}")
    return peak

def analyze_error_spectrum(signal, fs=1, frequency=None, create_plot: bool = True,
                           ax=None, title: str = None, max_iterations: int = 100,
                           tolerance: float = 1e-9, return_fit: bool = False,
                           max_scale_range=None):
    """
    Compute error spectrum directly from the error signal.

    This function fits an ideal sine to the signal, computes the error,
    and analyzes the spectrum of the error signal (not envelope).

    Parameters
    ----------
    signal : np.ndarray
        ADC output signal (1D array)
    fs : float, default=1
        Sampling frequency in Hz
    frequency : float, optional
        Normalized frequency (0-0.5). If None, auto-detected
    create_plot : bool, default=True
        If True, plot the error spectrum on current axes
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, uses current axes (plt.gca())
    title : str, optional
        Title for the plot. If None, no title is set
    max_iterations : int, default=100
        Maximum frequency-refinement iterations passed to fit_sine_4param;
        refinement stops early once it converges.
    tolerance : float, default=1e-9
        Frequency-refinement convergence threshold passed to fit_sine_4param.
    return_fit : bool, default=False
        If True, include scalar sine-fit diagnostics under result['fit'].
    max_scale_range : float or tuple/list, optional
        Full-scale reference for residual dBFS scaling (matching
        ``analyze_spectrum`` conventions):

        - ``None`` (default): residual is self-normalized to its own peak range.
        - ``(min, max)`` pair (e.g. ``(0, 1)`` or ``(-1, 1)``): ADC full-scale
          span ``max - min``; converted internally to centered peak amplitude
          ``0.5 * (max - min)`` for the zero-centered residual so unipolar ADC
          ranges do not emit spurious below-min overrange warnings.
        - scalar float: centered peak amplitude (half of full-scale span, e.g.
          ``0.5`` is equivalent to ``(0, 1)`` and ``1.0`` to ``(-1, 1)``).

    Returns
    -------
    result : dict
        Dictionary containing spectrum analysis results:

        - 'enob': Effective Number of Bits
        - 'sndr_dbc': Signal-to-Noise and Distortion Ratio (dBc)
        - 'sfdr_dbc': Spurious-Free Dynamic Range (dBc)
        - 'snr_dbc': Signal-to-Noise Ratio (dBc)
        - 'thd_dbc': Total Harmonic Distortion (dBc)
        - 'sig_pwr_dbfs': Signal power (dBFS)
        - 'noise_floor_dbfs': Noise floor (dBFS)
        - 'error_signal': Error signal (signal - fitted sine)
        - 'error_spectrum_scale': 'residual' when max_scale_range is None,
          otherwise 'adc_full_scale'
        - 'error_spectrum_max_scale_range': Full-scale reference used for
          residual spectrum analysis
        - 'fit': Optional sine-fit diagnostics when return_fit=True

    Notes
    -----
    - Error = signal - ideal_sine (fitted using fit_sine_4param)
    - Analyzes spectrum of error directly (no envelope extraction)
    - Reveals frequency components in the error signal
    - With max_scale_range=None, the residual is normalized to its own peak
      range. Pass an ADC full-scale range when dBFS, noise floor, or NSD
      should retain engineering full-scale meaning.
    """

    # Fit ideal sine to extract reference
    fit_kwargs = {"max_iterations": max_iterations, "tolerance": tolerance}
    if frequency is None:
        fit_result = fit_sine_4param(signal, **fit_kwargs)
    else:
        fit_result = fit_sine_4param(signal, frequency_estimate=frequency, **fit_kwargs)

    sig_ideal = fit_result['fitted_signal']

    # Compute error
    error_signal = signal - sig_ideal
    residual_scale_range = _resolve_residual_max_scale_range(max_scale_range)
    error_scale = "residual" if max_scale_range is None else "adc_full_scale"
    ylabel = "Error Spectrum (dB, residual FS)" if max_scale_range is None else "Error Spectrum (dBFS)"

    # Analyze error spectrum directly (not envelope)
    if create_plot:
        # Use provided axes or set current axes
        if ax is not None:
            plt.sca(ax)

        result = analyze_spectrum(
            error_signal,
            fs=fs,
            max_scale_range=residual_scale_range,
            show_label=False,
            max_harmonic=5,
        )
        plt.xlabel("Frequency (Hz)")
        plt.ylabel(ylabel)
        plt.grid(True, alpha=0.3)

        # Set title if provided
        if title is not None:
            plt.gca().set_title(title, fontsize=10, fontweight='bold')
    else:
        result = analyze_spectrum(
            error_signal,
            fs=fs,
            max_scale_range=residual_scale_range,
            show_label=False,
            max_harmonic=5,
            create_plot=False,
        )

    # Add error signal to results
    result['error_signal'] = error_signal
    result['error_spectrum_scale'] = error_scale
    result['error_spectrum_max_scale_range'] = max_scale_range
    if return_fit:
        result['fit'] = extract_fit_diagnostics(fit_result)

    return result
