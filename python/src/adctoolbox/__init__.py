"""
ADCToolbox: A comprehensive toolbox for ADC testing and characterization.

Quick Start — Spectrum Analysis:
---------------------------------
    >>> import numpy as np
    >>> from adctoolbox import analyze_spectrum, find_coherent_frequency
    >>>
    >>> Fs, N = 100e6, 2**13
    >>> Fin, _ = find_coherent_frequency(fs=Fs, fin_target=12e6, n_fft=N)
    >>> t = np.arange(N) / Fs
    >>> signal = 0.5 * np.sin(2 * np.pi * Fin * t) + np.random.randn(N) * 200e-6
    >>> result = analyze_spectrum(signal, fs=Fs, max_scale_range=[-0.5, 0.5])
    >>> print(result['snr_dbc'], result['enob'], result['nsd_dbfs_hz'])

Submodules (for specialized, low-level, and conversion utilities):
------------------------------------------------------------------
- ``adctoolbox.fundamentals``: unit conversions, FOMs, noise limits, frequency math, validators
- ``adctoolbox.spectrum``: FFT metrics, ``compute_spectrum``, ``quick_sndr``, polar & OSR sweeps
- ``adctoolbox.aout``: analog error decomposition, INL/DNL, phase-plane, PDF, autocorrelation
- ``adctoolbox.dout``: digital bit activity, overflow check, weight radix, residual scatter
- ``adctoolbox.calibration``: sine/Split-ADC bit weights, INL-LUT, PN-dither/HDC, supervised foreground
- ``adctoolbox.oversampling``: NTF analysis, brickwall ``ifilter``, multi-bit DAC DEM / DWA
- ``adctoolbox.timeinterleave``: TI-ADC mismatch extraction, spur prediction, foreground/background cal
- ``adctoolbox.models``: vectorized binary/redundant SAR behavioral forward models
- ``adctoolbox.siggen``: synthetic ADC signal generator with non-idealities
- ``adctoolbox.toolset``: multi-panel AOUT / DOUT diagnostic dashboards
"""

__version__ = '0.10.0'

# Submodules
from . import (
    aout,
    calibration,
    dout,
    fundamentals,
    models,
    oversampling,
    siggen,
    spectrum,
    timeinterleave,
    toolset,
)

# Core everyday entrypoints
from .fundamentals import (
    estimate_frequency,
    find_coherent_frequency,
    fit_sine_4param,
)
from .spectrum import (
    analyze_spectrum,
    analyze_spectrum_polar,
    sweep_performance_vs_osr,
)
from .aout import (
    analyze_decomposition_polar,
    analyze_decomposition_time,
    analyze_error_autocorr,
    analyze_error_by_phase,
    analyze_error_by_value,
    analyze_error_envelope_spectrum,
    analyze_error_pdf,
    analyze_error_spectrum,
    analyze_inl_from_ramp,
    analyze_inl_from_sine,
    fit_static_nonlin,
)
from .dout import (
    analyze_bit_activity,
    analyze_enob_sweep,
    analyze_overflow,
    analyze_weight_radix,
)
from .calibration import (
    DitherGainTracker,
    DitherHDCTracker,
    SplitADCCalibrator,
    apply_inl_lut,
    calibrate_weight_sine,
    calibrate_weight_split_adc,
    fit_inl_lut,
)
from .oversampling import (
    dem_select,
    ifilter,
    ntf_analyzer,
)

__all__ = [
    # Submodules (10)
    'fundamentals',
    'spectrum',
    'aout',
    'dout',
    'calibration',
    'oversampling',
    'timeinterleave',
    'models',
    'siggen',
    'toolset',
    # Fundamentals (3)
    'find_coherent_frequency',
    'estimate_frequency',
    'fit_sine_4param',
    # Spectrum (3)
    'analyze_spectrum',
    'analyze_spectrum_polar',
    'sweep_performance_vs_osr',
    # AOUT (11)
    'analyze_inl_from_sine',
    'analyze_inl_from_ramp',
    'analyze_decomposition_time',
    'analyze_decomposition_polar',
    'analyze_error_by_value',
    'analyze_error_by_phase',
    'analyze_error_pdf',
    'analyze_error_spectrum',
    'analyze_error_autocorr',
    'analyze_error_envelope_spectrum',
    'fit_static_nonlin',
    # DOUT (4)
    'analyze_bit_activity',
    'analyze_overflow',
    'analyze_weight_radix',
    'analyze_enob_sweep',
    # Calibration (7)
    'calibrate_weight_sine',
    'calibrate_weight_split_adc',
    'SplitADCCalibrator',
    'fit_inl_lut',
    'apply_inl_lut',
    'DitherGainTracker',
    'DitherHDCTracker',
    # Oversampling (3)
    'ifilter',
    'ntf_analyzer',
    'dem_select',
]
