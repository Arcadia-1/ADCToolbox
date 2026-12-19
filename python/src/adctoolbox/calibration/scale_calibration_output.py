"""Scale sine-calibration results from solver units to an ADC reference."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np


_SCALED_FIELDS = ("weight", "offset", "calibrated_signal", "ideal", "error")


def scale_calibration_output(
    result: dict[str, Any],
    *,
    scale: float | None = None,
    target_weights: np.ndarray | list[float] | tuple[float, ...] | None = None,
    target_sine_peak: float | None = None,
    inplace: bool = False,
) -> dict[str, Any]:
    """Scale ``calibrate_weight_sine`` output to a chosen ADC convention.

    ``calibrate_weight_sine`` fixes the fitted fundamental sine magnitude to
    one so that the least-squares problem is identifiable. The returned
    ``weight``, ``calibrated_signal``, ``ideal``, and ``error`` are therefore
    in solver-unit-sine scale by default, not automatically in an ADC voltage
    or code full-scale convention.

    This helper applies a single linear scale factor after calibration. Ratio
    metrics such as ``snr_db`` and ``enob`` are intentionally left unchanged.

    Exactly one scale source must be supplied:

    - ``scale``: direct linear factor.
    - ``target_weights``: use ``sum(target_weights) / sum(result["weight"])``,
      summed over the bits the capture observed (bits listed in
      ``result["rank_patch"]["unmapped_bits"]`` and
      ``result["calibration_filter"]["inband_unobservable_bits"]`` are left out
      of both sums).
    - ``target_sine_peak``: map the solver unit sine peak to this peak value.
    """
    if not isinstance(result, dict):
        raise TypeError("result must be the dict returned by calibrate_weight_sine")

    scale_factor = _resolve_scale_factor(
        result,
        scale=scale,
        target_weights=target_weights,
        target_sine_peak=target_sine_peak,
    )

    output = result if inplace else deepcopy(result)
    for field in _SCALED_FIELDS:
        if field in output:
            output[field] = _scale_value(output[field], scale_factor)

    output["source_scale_convention"] = result.get(
        "scale_convention", "solver_unit_sine"
    )
    output["scale_convention"] = "adc_reference_scale"
    output["scale_factor"] = scale_factor
    return output


def _resolve_scale_factor(
    result: dict[str, Any],
    *,
    scale: float | None,
    target_weights: np.ndarray | list[float] | tuple[float, ...] | None,
    target_sine_peak: float | None,
) -> float:
    supplied = [
        scale is not None,
        target_weights is not None,
        target_sine_peak is not None,
    ]
    if sum(supplied) != 1:
        raise ValueError(
            "provide exactly one of scale, target_weights, or target_sine_peak"
        )

    if scale is not None:
        return _validate_scale(scale, "scale")

    if target_sine_peak is not None:
        return _validate_scale(target_sine_peak, "target_sine_peak")

    if "weight" not in result:
        raise KeyError('result must contain "weight" when target_weights is used')

    source_weights = np.asarray(result["weight"], dtype=float).ravel()
    target_weights_arr = np.asarray(target_weights, dtype=float).ravel()
    if source_weights.size == 0:
        raise ValueError('result["weight"] must not be empty')
    if target_weights_arr.size == 0:
        raise ValueError("target_weights must not be empty")
    if target_weights_arr.shape != source_weights.shape:
        raise ValueError(
            f"target_weights length ({target_weights_arr.size}) must match "
            f'result["weight"] length ({source_weights.size})'
        )
    if not np.all(np.isfinite(source_weights)):
        raise ValueError('result["weight"] must contain only finite values')
    if not np.all(np.isfinite(target_weights_arr)):
        raise ValueError("target_weights must contain only finite values")

    # Bits the capture never exercised (or that retained no recoverable in-band
    # AC energy when osr > 1) have their solved weight forced to zero. Leave
    # them out of both sums: counting them only on the target side would
    # inflate the scale by their share of the total weight.
    rank_patch = result.get("rank_patch") or {}
    cal_filter = result.get("calibration_filter") or {}
    unmapped_bits = np.asarray(rank_patch.get("unmapped_bits", []), dtype=int)
    inband_unobservable = np.asarray(
        cal_filter.get("inband_unobservable_bits", []),
        dtype=int,
    )
    excluded_bits = (
        np.union1d(unmapped_bits, inband_unobservable)
        if (unmapped_bits.size or inband_unobservable.size)
        else np.array([], dtype=int)
    )
    if excluded_bits.size:
        observed = np.ones(source_weights.shape, dtype=bool)
        observed[excluded_bits] = False
        source_weights = source_weights[observed]
        target_weights_arr = target_weights_arr[observed]

    source_sum = float(np.sum(source_weights))
    target_sum = float(np.sum(target_weights_arr))
    if not np.isfinite(source_sum) or source_sum == 0.0:
        raise ValueError('sum(result["weight"]) must be finite and non-zero')
    if not np.isfinite(target_sum) or target_sum == 0.0:
        raise ValueError("sum(target_weights) must be finite and non-zero")
    return target_sum / source_sum


def _validate_scale(value: float, name: str) -> float:
    scale = float(value)
    if not np.isfinite(scale) or scale == 0.0:
        raise ValueError(f"{name} must be finite and non-zero")
    return scale


def _scale_value(value: Any, scale: float) -> Any:
    if isinstance(value, list):
        return [_scale_value(item, scale) for item in value]
    if isinstance(value, tuple):
        return tuple(_scale_value(item, scale) for item in value)
    return np.asarray(value) * scale
