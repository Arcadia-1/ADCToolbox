"""Histogram-based INL lookup-table (LUT) foreground calibration.

Provides a zero-reference foreground calibration workflow that pairs directly
with ADCToolbox's sine- and ramp-histogram INL analyzers:

- :func:`fit_inl_lut` — build a JSON-serializable full-code or compressed
  piecewise-linear INL correction LUT either directly from calibration capture
  codes (sine or ramp histogram) or from precomputed ``(inl, code[, dnl])``.
- :func:`apply_inl_lut` — apply a frozen LUT to integer or floating-point ADC
  codes and flag any samples outside the calibrated code range.

Physics & Sign Convention
-------------------------
In IEEE 1241 and ADCToolbox's histogram analyzers, a code ``k`` with lower
transition :math:`T[k]` and upper transition :math:`T[k+1]` has transition
integral nonlinearity :math:`\\mathrm{INL}_{\\text{trans}}[k] = T[k] - T_{\\text{ideal}}[k]`
in LSB. Its true bin midpoint in ideal-LSB coordinates is

.. math::

    \\hat{c}(k) = k + \\frac{\\mathrm{INL}_{\\text{trans}}[k] + \\mathrm{INL}_{\\text{trans}}[k+1]}{2}
                = k + \\mathrm{INL}_{\\text{upper}}[k] - \\frac{\\mathrm{DNL}[k]}{2}.

Adding this code-center INL correction linearizes both smooth transfer
curvature and sharp, non-smooth MSB/segmented-DAC discontinuities where
low-order polynomials struggle.
"""
from __future__ import annotations

import numpy as np

from adctoolbox.aout.compute_inl_from_ramp import compute_inl_from_ramp
from adctoolbox.aout.compute_inl_from_sine import compute_inl_from_sine


def _validate_optional_int(value, name: str) -> int | None:
    if value is None:
        return None
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def _fit_piecewise_linear_knots(
    codes: np.ndarray,
    values: np.ndarray,
    n_segments: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a continuous piecewise-linear LUT on ``n_segments + 1`` uniform knots."""
    c_lo = float(codes[0])
    c_hi = float(codes[-1])
    if c_hi <= c_lo:
        knots = np.array([c_lo], dtype=float)
        return knots, np.array([float(np.mean(values))], dtype=float)

    n_seg = int(min(n_segments, max(1, codes.size - 1)))
    knots = np.linspace(c_lo, c_hi, n_seg + 1, dtype=float)

    step = (c_hi - c_lo) / n_seg
    pos = np.clip((codes - c_lo) / step, 0.0, float(n_seg))
    idx = np.minimum(np.floor(pos).astype(int), n_seg - 1)
    frac = pos - idx

    H = np.zeros((codes.size, n_seg + 1), dtype=float)
    row_idx = np.arange(codes.size)
    H[row_idx, idx] = 1.0 - frac
    H[row_idx, idx + 1] = frac

    gram = H.T @ H
    rhs = H.T @ values
    if n_seg >= 2:
        D2 = np.diff(np.eye(n_seg + 1), n=2, axis=0)
        pen = D2.T @ D2
    else:
        pen = np.zeros_like(gram)

    diag_min = float(np.min(np.diag(gram)))
    reg = 1e-12 * max(float(np.max(np.diag(gram))), 1.0)
    if diag_min < 1e-12:
        reg = max(reg, 1e-6)
    knot_values = np.linalg.lstsq(
        gram + reg * (pen + np.eye(n_seg + 1) * 1e-6), rhs, rcond=None
    )[0]
    return knots, knot_values


def fit_inl_lut(
    codes: np.ndarray | None = None,
    *,
    stimulus: str = "sine",
    num_bits: int | None = None,
    clip_percent: float = 0.01,
    endpoint: str = "endpoints",
    exclude_endpoints: bool = True,
    code_min: int | None = None,
    code_max: int | None = None,
    inl: np.ndarray | None = None,
    code: np.ndarray | None = None,
    dnl: np.ndarray | None = None,
    inl_convention: str = "auto",
    mode: str = "full",
    n_segments: int = 32,
) -> dict:
    """Fit a foreground INL lookup-table (LUT) calibration model.

    Supply **either** raw calibration capture ``codes`` (analyzed internally
    via :func:`compute_inl_from_sine` or :func:`compute_inl_from_ramp`) **or**
    precomputed ``inl`` and ``code`` arrays.

    Parameters
    ----------
    codes : array_like, optional
        Raw calibration capture (ADC codes; or normalized voltages for
        ``stimulus='sine'``). Mutually exclusive with ``inl`` / ``code``.
    stimulus : {'sine', 'ramp'}, default 'sine'
        Histogram method used when ``codes`` is provided.
    num_bits : int, optional
        ADC resolution in bits. Used to size full-range LUT bounds
        (``[0, 2**num_bits - 1]`` for unipolar codes, or
        ``[-2**(num_bits - 1), 2**(num_bits - 1) - 1]`` for bipolar signed
        codes) when ``code_min`` / ``code_max`` are omitted, and forwarded to
        histogram analysis.
    clip_percent : float, default 0.01
        Edge-clipping fraction forwarded to :func:`compute_inl_from_sine`.
    endpoint : {'endpoints', 'fit', 'none'}, default 'endpoints'
        Baseline correction forwarded to :func:`compute_inl_from_ramp`.
    exclude_endpoints : bool, default True
        Forwarded to :func:`compute_inl_from_ramp`.
    code_min : int, optional
        Minimum output code stored in a ``'full'`` LUT.
    code_max : int, optional
        Maximum output code stored in a ``'full'`` LUT.
    inl : array_like, optional
        Precomputed INL array in LSB (mutually exclusive with ``codes``).
    code : array_like, optional
        Code axis corresponding to precomputed ``inl``.
    dnl : array_like, optional
        Precomputed DNL array in LSB (used with upper-transition INL from
        :func:`compute_inl_from_sine` to compute exact code-center INL).
    inl_convention : {'auto', 'code_center', 'upper_transition', 'transition'}, default 'auto'
        How to interpret precomputed ``inl``.
    mode : {'full', 'piecewise'}, default 'full'
        LUT storage format (``'full'`` dense table or ``'piecewise'`` linear).
    n_segments : int, default 32
        Number of linear segments when ``mode == 'piecewise'`` (``>= 1``).

    Returns
    -------
    dict
        Dictionary with ``'model'`` (JSON-serializable dict passed to
        :func:`apply_inl_lut`) and ``'diagnostics'``.
    """
    if mode not in ("full", "piecewise"):
        raise ValueError(f"mode must be 'full' or 'piecewise', got {mode!r}")
    if (
        not isinstance(n_segments, (int, np.integer))
        or isinstance(n_segments, bool)
        or n_segments < 1
    ):
        raise ValueError(f"n_segments must be a positive integer, got {n_segments!r}")
    num_bits = _validate_optional_int(num_bits, "num_bits")
    if num_bits is not None and num_bits <= 0:
        raise ValueError(f"num_bits must be a positive integer, got {num_bits!r}")

    code_min_i = _validate_optional_int(code_min, "code_min")
    code_max_i = _validate_optional_int(code_max, "code_max")
    if code_min_i is not None and code_max_i is not None and code_max_i < code_min_i:
        raise ValueError(f"code_max={code_max_i} must be >= code_min={code_min_i}")

    using_codes = codes is not None
    using_precomputed = (inl is not None) or (code is not None) or (dnl is not None)
    if using_codes == using_precomputed:
        raise ValueError(
            "Provide either calibration capture `codes` OR precomputed `inl`/`code`, not both."
        )

    if using_codes:
        codes_raw = np.asarray(codes)
        if codes_raw.size == 0:
            raise ValueError("`codes` must not be empty")
        if codes_raw.dtype == np.bool_:
            raise ValueError("`codes` must be numeric, not boolean")
        if not np.all(np.isfinite(codes_raw)):
            raise ValueError("`codes` must contain only finite values")

        if stimulus == "sine":
            inl_u, dnl_arr, valid_codes = compute_inl_from_sine(
                codes_raw, num_bits=num_bits, clip_percent=clip_percent
            )
            meas_codes = np.asarray(valid_codes, dtype=np.int64)
            inl_center = np.asarray(inl_u, dtype=float) - 0.5 * np.asarray(dnl_arr, dtype=float)
            source = "sine_histogram"
        elif stimulus == "ramp":
            ramp_code_min = 0 if code_min_i is None else code_min_i
            res = compute_inl_from_ramp(
                codes_raw,
                num_bits=num_bits,
                code_min=ramp_code_min,
                code_max=code_max_i,
                endpoint=endpoint,
                exclude_endpoints=exclude_endpoints,
            )
            meas_codes = np.asarray(res["code"], dtype=np.int64)
            inl_trans = np.asarray(res["inl"], dtype=float)
            inl_center = 0.5 * (inl_trans[:-1] + inl_trans[1:])
            source = "ramp_histogram"
        else:
            raise ValueError(f"stimulus must be 'sine' or 'ramp', got {stimulus!r}")
    else:
        if inl is None or code is None:
            raise ValueError("Precomputed mode requires both `inl` and `code`.")
        inl_arr = np.asarray(inl, dtype=float).reshape(-1)
        code_raw = np.asarray(code)
        if code_raw.dtype == np.bool_:
            raise ValueError("`code` must contain integer ADC codes, not booleans")
        code_arr = code_raw.astype(float).reshape(-1)
        if inl_arr.size == 0 or code_arr.size == 0:
            raise ValueError("`inl` and `code` must be non-empty")
        if not (np.all(np.isfinite(inl_arr)) and np.all(np.isfinite(code_arr))):
            raise ValueError("`inl` and `code` must contain only finite values")
        if not np.all(code_arr == np.rint(code_arr)):
            raise ValueError("`code` must contain integer ADC codes")
        meas_codes = code_arr.astype(np.int64)
        if np.any(np.diff(meas_codes) <= 0):
            raise ValueError("`code` must be strictly increasing")

        if inl_convention == "auto":
            if inl_arr.size == meas_codes.size + 1:
                conv = "transition"
            elif inl_arr.size == meas_codes.size and dnl is not None:
                conv = "upper_transition"
            elif inl_arr.size == meas_codes.size:
                conv = "code_center"
            else:
                raise ValueError(
                    f"len(inl)={inl_arr.size} incompatible with len(code)={meas_codes.size}"
                )
        elif inl_convention in ("code_center", "upper_transition", "transition"):
            conv = inl_convention
        else:
            raise ValueError(
                "inl_convention must be 'auto', 'code_center', 'upper_transition', or 'transition'"
            )

        if conv == "transition":
            if inl_arr.size != meas_codes.size + 1:
                raise ValueError("transition INL must have length len(code) + 1")
            inl_center = 0.5 * (inl_arr[:-1] + inl_arr[1:])
        elif conv == "upper_transition":
            if dnl is None:
                raise ValueError("upper_transition INL requires `dnl` to compute code centers")
            dnl_arr = np.asarray(dnl, dtype=float).reshape(-1)
            if dnl_arr.size != meas_codes.size or not np.all(np.isfinite(dnl_arr)):
                raise ValueError("`dnl` must be finite and match length of `code`")
            if inl_arr.size != meas_codes.size:
                raise ValueError("upper_transition INL must match length of `code`")
            inl_center = inl_arr - 0.5 * dnl_arr
        else:
            if inl_arr.size != meas_codes.size:
                raise ValueError("code_center INL must match length of `code`")
            inl_center = inl_arr.copy()
        source = f"precomputed_{conv}"

    if meas_codes.size == 0:
        raise ValueError("No valid codes available to fit INL LUT")

    cal_min = int(meas_codes[0])
    cal_max = int(meas_codes[-1])

    if mode == "full":
        if code_min_i is None and code_max_i is None and num_bits is not None:
            if cal_min < 0:
                # Bipolar two's-complement range: [-2^(B-1), 2^(B-1) - 1]
                tbl_min = -(2 ** (num_bits - 1))
                tbl_max = 2 ** (num_bits - 1) - 1
            else:
                tbl_min = 0
                tbl_max = 2**num_bits - 1
        else:
            if code_min_i is not None:
                tbl_min = code_min_i
            elif num_bits is not None:
                tbl_min = -(2 ** (num_bits - 1)) if cal_min < 0 else 0
            else:
                tbl_min = cal_min

            if code_max_i is not None:
                tbl_max = code_max_i
            elif num_bits is not None:
                tbl_max = tbl_min + 2**num_bits - 1
            else:
                tbl_max = cal_max

        if tbl_max < tbl_min:
            raise ValueError(f"code_max={tbl_max} must be >= code_min={tbl_min}")
        tbl_min = min(tbl_min, cal_min)
        tbl_max = max(tbl_max, cal_max)

        full_axis = np.arange(tbl_min, tbl_max + 1, dtype=float)
        table_corr = np.interp(full_axis, meas_codes.astype(float), inl_center)
        fitted_on_meas = table_corr[meas_codes - tbl_min]

        model = {
            "model_type": "inl_lut",
            "mode": "full",
            "source": source,
            "code_min": int(tbl_min),
            "code_max": int(tbl_max),
            "calibrated_code_min": cal_min,
            "calibrated_code_max": cal_max,
            "correction_lsb": table_corr.tolist(),
        }
        entries = int(table_corr.size)
    else:
        knots, knot_values = _fit_piecewise_linear_knots(
            meas_codes.astype(float), inl_center, int(n_segments)
        )
        fitted_on_meas = np.interp(meas_codes.astype(float), knots, knot_values)
        model = {
            "model_type": "inl_lut",
            "mode": "piecewise",
            "source": source,
            "n_segments": int(knots.size - 1),
            "calibrated_code_min": cal_min,
            "calibrated_code_max": cal_max,
            "knot_codes": knots.tolist(),
            "correction_lsb": knot_values.tolist(),
        }
        entries = int(knots.size)

    residual = fitted_on_meas - inl_center
    diagnostics = {
        "mode": mode,
        "entries": entries,
        "measured_codes": int(meas_codes.size),
        "calibrated_code_min": cal_min,
        "calibrated_code_max": cal_max,
        "inl_min_lsb": float(np.min(inl_center)),
        "inl_max_lsb": float(np.max(inl_center)),
        "inl_pp_lsb": float(np.max(inl_center) - np.min(inl_center)),
        "fit_rmse_lsb": float(np.sqrt(np.mean(residual**2))),
        "max_fit_error_lsb": float(np.max(np.abs(residual))),
    }
    return {"model": model, "diagnostics": diagnostics}


def _validate_lut_model(model: dict) -> tuple[str, np.ndarray, float, float, int | None, int | None, np.ndarray | None]:
    if not isinstance(model, dict):
        raise ValueError("model must be a dict returned by fit_inl_lut")
    lut = model["model"] if ("model" in model and isinstance(model["model"], dict)) else model
    if lut.get("model_type") != "inl_lut":
        raise ValueError(f"Expected model_type='inl_lut', got {lut.get('model_type')!r}")

    mode = lut.get("mode")
    if mode not in ("full", "piecewise"):
        raise ValueError(f"Unknown or missing INL-LUT mode {mode!r}")

    if "correction_lsb" not in lut:
        raise ValueError("LUT model is missing 'correction_lsb'")
    corr_table = np.asarray(lut["correction_lsb"], dtype=float)
    if corr_table.ndim != 1 or corr_table.size == 0 or not np.all(np.isfinite(corr_table)):
        raise ValueError("LUT correction_lsb must be a finite non-empty 1D array")

    for bound_key in ("calibrated_code_min", "calibrated_code_max"):
        if bound_key not in lut:
            raise ValueError(f"LUT model is missing '{bound_key}'")
        val = lut[bound_key]
        if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
            raise ValueError(f"LUT {bound_key} must be numeric, got {val!r}")
    cal_min = float(lut["calibrated_code_min"])
    cal_max = float(lut["calibrated_code_max"])
    if not (np.isfinite(cal_min) and np.isfinite(cal_max)) or cal_max < cal_min:
        raise ValueError(
            f"LUT calibrated_code_min/max must be finite with min <= max, got ({cal_min}, {cal_max})"
        )

    c_min: int | None = None
    c_max: int | None = None
    knots: np.ndarray | None = None
    if mode == "full":
        if "code_min" not in lut or "code_max" not in lut:
            raise ValueError("Full LUT model requires 'code_min' and 'code_max'")
        c_min = _validate_optional_int(lut["code_min"], "code_min")
        c_max = _validate_optional_int(lut["code_max"], "code_max")
        assert c_min is not None and c_max is not None
        if c_max < c_min:
            raise ValueError(f"Full LUT code_max={c_max} must be >= code_min={c_min}")
        expected_len = c_max - c_min + 1
        if corr_table.size != expected_len:
            raise ValueError(
                f"Full LUT length ({corr_table.size}) does not match "
                f"code_max - code_min + 1 ({expected_len})"
            )
    else:
        if "knot_codes" not in lut:
            raise ValueError("Piecewise LUT model requires 'knot_codes'")
        knots = np.asarray(lut["knot_codes"], dtype=float)
        if (
            knots.ndim != 1
            or knots.size != corr_table.size
            or not np.all(np.isfinite(knots))
            or (knots.size > 1 and np.any(np.diff(knots) <= 0))
        ):
            raise ValueError("Invalid piecewise LUT knot_codes")

    return mode, corr_table, cal_min, cal_max, c_min, c_max, knots


def apply_inl_lut(codes: np.ndarray, model: dict) -> dict[str, np.ndarray]:
    """Apply a frozen INL-LUT calibration model to ADC codes.

    Parameters
    ----------
    codes : array_like
        Input ADC codes (integer or floating-point, any shape).
    model : dict
        Model dictionary returned by :func:`fit_inl_lut` (either the full
        returned dict ``{'model': ...}`` or the inner ``model`` dict directly).

    Returns
    -------
    dict
        - ``calibrated_codes`` : ndarray of float64, same shape as ``codes``
          Corrected codes ``codes + correction_lsb``.
        - ``correction_lsb`` : ndarray of float64, same shape as ``codes``
          Applied lookup-table correction in LSB.
        - ``outside_calibrated_range`` : ndarray of bool, same shape as ``codes``
          True where input codes fall outside ``[calibrated_code_min, calibrated_code_max]``.
    """
    mode, corr_table, cal_min, cal_max, c_min, c_max, knots = _validate_lut_model(model)

    raw = np.asarray(codes)
    if raw.dtype == np.bool_:
        raise ValueError("codes must be numeric, not boolean")
    arr = raw.astype(float)
    if arr.size == 0:
        empty_f = np.empty(arr.shape, dtype=float)
        empty_b = np.empty(arr.shape, dtype=bool)
        return {
            "calibrated_codes": empty_f,
            "correction_lsb": empty_f.copy(),
            "outside_calibrated_range": empty_b,
        }
    if not np.all(np.isfinite(arr)):
        raise ValueError("codes must contain only finite values")

    outside = np.asarray((arr < cal_min) | (arr > cal_max), dtype=bool)

    if mode == "full":
        assert c_min is not None and c_max is not None
        if np.all(arr == np.rint(arr)):
            # Clip in float64 BEFORE casting to int64 to avoid signed-int overflow/wraparound
            clipped = np.clip(np.rint(arr), float(c_min), float(c_max))
            idx = clipped.astype(np.int64) - c_min
            corr = np.asarray(corr_table[idx], dtype=float)
        else:
            axis = np.arange(c_min, c_max + 1, dtype=float)
            corr = np.asarray(np.interp(arr, axis, corr_table), dtype=float)
    else:
        assert knots is not None
        corr = np.asarray(np.interp(arr, knots, corr_table), dtype=float)

    return {
        "calibrated_codes": np.asarray(arr + corr, dtype=float),
        "correction_lsb": corr,
        "outside_calibrated_range": outside,
    }
