"""ADC calibration algorithms and helper functions."""

from adctoolbox.calibration.dither import DitherGainTracker, DitherHDCTracker, apply_dither_gain
from adctoolbox.calibration.calibrate_weight_sine import calibrate_weight_sine
from adctoolbox.calibration.calibrate_weight_sine_lite import calibrate_weight_sine_lite
from adctoolbox.calibration.scale_calibration_output import scale_calibration_output
from adctoolbox.calibration.diagnose_calibration_matrix import diagnose_calibration_matrix
from adctoolbox.calibration.foreground import (
    build_calibration_features, fit_calibration_polynomial,
    fit_calibration_mlp, apply_calibration,
)
from adctoolbox.calibration.inl_lut import fit_inl_lut, apply_inl_lut
from adctoolbox.calibration.split_adc import (
    calibrate_weight_split_adc,
    SplitADCCalibrator,
)

__all__ = [
    'DitherGainTracker', 'DitherHDCTracker', 'apply_dither_gain',
    'calibrate_weight_sine',
    'calibrate_weight_sine_lite',
    'scale_calibration_output',
    'diagnose_calibration_matrix',
    'build_calibration_features', 'fit_calibration_polynomial',
    'fit_calibration_mlp', 'apply_calibration',
    'fit_inl_lut', 'apply_inl_lut',
    'calibrate_weight_split_adc', 'SplitADCCalibrator',
]
