"""
ADCToolbox: A comprehensive toolbox for ADC testing and characterization.

This package provides tools for analyzing both analog and digital aspects of
Analog-to-Digital Converters, including spectrum analysis, error characterization,
calibration algorithms, and more.

Quick Start — Spectrum Analysis:
---------------------------------
The most commonly used entry point is ``analyze_spectrum``, which performs a
full single-tone FFT analysis and returns SNR, SNDR, SFDR, ENoB, NSD, and more:

    >>> import numpy as np
    >>> from adctoolbox import analyze_spectrum, find_coherent_frequency
    >>>
    >>> Fs, N = 100e6, 2**13
    >>> Fin, _ = find_coherent_frequency(fs=Fs, fin_target=12e6, n_fft=N)
    >>> t = np.arange(N) / Fs
    >>> signal = 0.5 * np.sin(2 * np.pi * Fin * t) + np.random.randn(N) * 200e-6
    >>> result = analyze_spectrum(signal, fs=Fs, max_scale_range=[-0.5, 0.5])
    >>> print(result['snr_dbc'], result['enob'], result['nsd_dbfs_hz'])

``analyze_spectrum`` returns a dict with keys:
    snr_dbc, sndr_dbc, sfdr_dbc, enob, thd_dbc,
    nsd_dbfs_hz, sig_pwr_dbfs, noise_floor_dbfs, ...

Runnable example scripts are located in the ``examples/`` folder of this
package (e.g. ``examples/02_spectrum/exp_s03_analyze_spectrum_savefig.py``).
Use them as ready-made templates to get started quickly.

Modules:
--------
- fundamentals: Core utilities (sine fitting, frequency utils, unit conversions, FOM metrics)
- spectrum: FFT-based analysis (single-tone, polar visualization)
- aout: Analog output error analysis (decomposition, INL/DNL, PDF, autocorrelation, etc.)
- calibration: Bit-weight (sine & Split-ADC), INL-LUT, dither/HDC, and supervised correction
- dout: Digital output diagnostics (bit activity, overflow, weight radix)
- models: Vectorized SAR ADC behavioral models
- siggen: Signal generation with non-idealities
- oversampling: Noise transfer function analysis and multi-bit DAC DEM / DWA mismatch shaping
- timeinterleave: TI-ADC foreground & background offset/gain/skew analysis and calibration

Other Common Functions:
-----------------------
>>> from adctoolbox import fit_sine_4param, calibrate_weight_sine, analyze_error_by_phase
>>> from adctoolbox.spectrum import compute_spectrum
"""

__version__ = '0.9.4'

# ======================================================================
# Public API Registry
# ======================================================================

__all__ = []

def _export(name, obj):
    """
    Register a public API symbol.

    Guarantees:
    1. The symbol exists in the module namespace
    2. The symbol is listed in __all__
    """
    globals()[name] = obj
    __all__.append(name)

# ======================================================================
# Core Fundamental Functions (Essential Utilities)
# ======================================================================

from .fundamentals import (
    find_coherent_frequency,
    estimate_frequency,
    fold_bin_to_nyquist,
    fold_frequency_to_nyquist,
    bin_to_freq,
    freq_to_bin,
    amplitudes_to_snr,
    db_to_mag,
    mag_to_db,
    db_to_power,
    power_to_db,
    snr_to_enob,
    enob_to_snr,
    snr_to_nsd,
    nsd_to_snr,
    lsb_to_volts,
    volts_to_lsb,
    dbm_to_vrms,
    vrms_to_dbm,
    dbm_to_mw,
    mw_to_dbm,
    sine_amplitude_to_power,
    vpp_for_target_dbfs,
    fit_sine_4param,
    calculate_walden_fom,
    calculate_schreier_fom,
    calculate_thermal_noise_limit,
    calculate_jitter_limit,
)

_export('find_coherent_frequency', find_coherent_frequency)
_export('estimate_frequency', estimate_frequency)
_export('fold_bin_to_nyquist', fold_bin_to_nyquist)
_export('fold_frequency_to_nyquist', fold_frequency_to_nyquist)
_export('bin_to_freq', bin_to_freq)
_export('freq_to_bin', freq_to_bin)
_export('amplitudes_to_snr', amplitudes_to_snr)
_export('db_to_mag', db_to_mag)
_export('mag_to_db', mag_to_db)
_export('db_to_power', db_to_power)
_export('power_to_db', power_to_db)
_export('snr_to_enob', snr_to_enob)
_export('enob_to_snr', enob_to_snr)
_export('snr_to_nsd', snr_to_nsd)
_export('nsd_to_snr', nsd_to_snr)
_export('fit_sine_4param', fit_sine_4param)
_export('lsb_to_volts', lsb_to_volts)
_export('volts_to_lsb', volts_to_lsb)
_export('dbm_to_vrms', dbm_to_vrms)
_export('vrms_to_dbm', vrms_to_dbm)
_export('dbm_to_mw', dbm_to_mw)
_export('mw_to_dbm', mw_to_dbm)
_export('sine_amplitude_to_power', sine_amplitude_to_power)
_export('vpp_for_target_dbfs', vpp_for_target_dbfs)
_export('calculate_walden_fom', calculate_walden_fom)
_export('calculate_schreier_fom', calculate_schreier_fom)
_export('calculate_thermal_noise_limit', calculate_thermal_noise_limit)
_export('calculate_jitter_limit', calculate_jitter_limit)

# ======================================================================
# Spectrum Analysis Functions
# ======================================================================

from .spectrum import (
    analyze_spectrum,
    analyze_spectrum_polar,
    analyze_spectrum_virtuoso,
    extract_freq_components,
    quick_sndr,
    sweep_performance_vs_osr,
)

_export('analyze_spectrum', analyze_spectrum)
_export('analyze_spectrum_polar', analyze_spectrum_polar)
_export('analyze_spectrum_virtuoso', analyze_spectrum_virtuoso)
_export('extract_freq_components', extract_freq_components)
_export('quick_sndr', quick_sndr)
_export('sweep_performance_vs_osr', sweep_performance_vs_osr)

# ======================================================================
# Analog Output (AOUT) Analysis Functions
# ======================================================================

from .aout import (
    analyze_inl_from_sine,
    analyze_inl_from_ramp,
    compute_inl_from_sine,
    compute_inl_from_ramp,
    analyze_decomposition_time,
    analyze_decomposition_polar,
    analyze_error_by_value,
    analyze_error_by_phase,
    analyze_error_pdf,
    analyze_error_spectrum,
    analyze_error_autocorr,
    analyze_error_envelope_spectrum,
    fit_static_nonlin
)

_export('analyze_inl_from_sine', analyze_inl_from_sine)
_export('analyze_inl_from_ramp', analyze_inl_from_ramp)
_export('compute_inl_from_sine', compute_inl_from_sine)
_export('compute_inl_from_ramp', compute_inl_from_ramp)
_export('analyze_decomposition_time', analyze_decomposition_time)
_export('analyze_decomposition_polar', analyze_decomposition_polar)
_export('analyze_error_by_value', analyze_error_by_value)
_export('analyze_error_by_phase', analyze_error_by_phase)
_export('analyze_error_pdf', analyze_error_pdf)
_export('analyze_error_spectrum', analyze_error_spectrum)
_export('analyze_error_autocorr', analyze_error_autocorr)
_export('analyze_error_envelope_spectrum', analyze_error_envelope_spectrum)
_export('fit_static_nonlin', fit_static_nonlin)

# ======================================================================
# Calibration Functions
# ======================================================================

from .calibration import (
    DitherGainTracker,
    DitherHDCTracker,
    apply_dither_gain,
    calibrate_weight_sine,
    scale_calibration_output,
    diagnose_calibration_matrix,
    build_calibration_features,
    fit_calibration_polynomial,
    fit_calibration_mlp,
    apply_calibration,
    fit_inl_lut,
    apply_inl_lut,
    calibrate_weight_split_adc,
    SplitADCCalibrator,
)

_export('DitherGainTracker', DitherGainTracker)
_export('DitherHDCTracker', DitherHDCTracker)
_export('apply_dither_gain', apply_dither_gain)
_export('calibrate_weight_sine', calibrate_weight_sine)
_export('scale_calibration_output', scale_calibration_output)
_export('diagnose_calibration_matrix', diagnose_calibration_matrix)
_export('build_calibration_features', build_calibration_features)
_export('fit_calibration_polynomial', fit_calibration_polynomial)
_export('fit_calibration_mlp', fit_calibration_mlp)
_export('apply_calibration', apply_calibration)
_export('fit_inl_lut', fit_inl_lut)
_export('apply_inl_lut', apply_inl_lut)
_export('calibrate_weight_split_adc', calibrate_weight_split_adc)
_export('SplitADCCalibrator', SplitADCCalibrator)

# ======================================================================
# Digital Output (DOUT) Analysis Functions
# ======================================================================

from .dout import (
    analyze_bit_activity,
    analyze_overflow,
    analyze_weight_radix,
    analyze_enob_sweep,
    plot_residual_scatter,
)

_export('analyze_bit_activity', analyze_bit_activity)
_export('analyze_overflow', analyze_overflow)
_export('analyze_weight_radix', analyze_weight_radix)
_export('analyze_enob_sweep', analyze_enob_sweep)
_export('plot_residual_scatter', plot_residual_scatter)

# ======================================================================
# Oversampling Analysis Functions
# ======================================================================

from .oversampling import (
    ifilter,
    ntf_analyzer,
    ntfperf,
    perfosr,
    dem_select,
    dwa_select,
    dac_mismatch_output,
)

_export('ifilter', ifilter)
_export('ntf_analyzer', ntf_analyzer)
_export('ntfperf', ntfperf)
_export('perfosr', perfosr)
_export('dem_select', dem_select)
_export('dwa_select', dwa_select)
_export('dac_mismatch_output', dac_mismatch_output)

# ======================================================================
# Time-Interleave (TI-ADC) Analysis Functions
# ======================================================================

from .timeinterleave import (
    deinterleave,
    interleave,
    extract_mismatch_sine,
    predict_spurs,
    fractional_delay_fft,
    fractional_delay_farrow,
    calibrate_foreground,
    estimate_skew_direction_mad,
    estimate_skew_msd,
    TIBackgroundCalibrator,
)

_export('deinterleave', deinterleave)
_export('interleave', interleave)
_export('extract_mismatch_sine', extract_mismatch_sine)
_export('predict_spurs', predict_spurs)
_export('fractional_delay_fft', fractional_delay_fft)
_export('fractional_delay_farrow', fractional_delay_farrow)
_export('calibrate_foreground', calibrate_foreground)
_export('estimate_skew_direction_mad', estimate_skew_direction_mad)
_export('estimate_skew_msd', estimate_skew_msd)
_export('TIBackgroundCalibrator', TIBackgroundCalibrator)

# ======================================================================
# ADC Behavioral Models (vin -> codes forward operators)
# ======================================================================

from .models import (
    sar_convert,
    sar_reconstruct,
    sar_ideal_weights,
    sar_apply_cap_mismatch,
)

_export('sar_convert', sar_convert)
_export('sar_reconstruct', sar_reconstruct)
_export('sar_ideal_weights', sar_ideal_weights)
_export('sar_apply_cap_mismatch', sar_apply_cap_mismatch)

# ======================================================================
# Submodules (for explicit imports like: from adctoolbox.aout import ...)
# ======================================================================

from . import fundamentals
from . import aout
from . import calibration
from . import dout
from . import models
from . import oversampling
from . import spectrum
from . import timeinterleave

_export('fundamentals', fundamentals)
_export('aout', aout)
_export('calibration', calibration)
_export('dout', dout)
_export('models', models)
_export('oversampling', oversampling)
_export('spectrum', spectrum)
_export('timeinterleave', timeinterleave)
