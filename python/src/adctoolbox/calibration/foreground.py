"""Supervised foreground correction with explicit, user-supplied references.

Models are JSON-compatible dictionaries. Training never constructs a reference
from simulator truth or silently aligns predictions to test data. Features may
be final codes, stage subcodes, or histories, but their meaning and units must
stay the same between fitting and application.

The learned coefficients are digital correction parameters, not identified ADC
capacitor weights or amplifier gains. Normal operation evaluates the frozen map
after the ADC; it needs no reference and performs no parameter adaptation.
"""
from itertools import combinations_with_replacement
from math import comb

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from adctoolbox.fundamentals.validate import (
    _contains_bool_or_complex,
    _validate_positive_int,
    _validate_real_scalar,
)

# Minimum output-layer ridge floor used in VarPro to keep the linear solve
# smooth and well-conditioned when l2 == 0 on near-collinear smooth bases.
_VARPRO_MIN_OUTPUT_L2 = 1e-12
_VARPRO_CHOLESKY_MIN_L2 = 1e-8


def _validate_nonnegative_int(value, name: str) -> int:
    """Validate a nonnegative integer scalar, rejecting booleans."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer, got {value!r}")
    return int(value)


def _validate_nonnegative_real(value, name: str) -> float:
    """Validate a finite nonnegative real scalar, rejecting booleans."""
    result = _validate_real_scalar(value, name)
    if result < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative, got {value!r}")
    return result


def _real_float_array(value, message: str) -> np.ndarray:
    """Convert numeric real array-like to float64, rejecting bool/complex/strings."""
    if _contains_bool_or_complex(value):
        raise ValueError(message)
    raw = np.asarray(value)
    if raw.dtype == object:
        for item in raw.ravel():
            if isinstance(item, (bool, np.bool_)) or not isinstance(
                item, (int, float, np.integer, np.floating)
            ):
                raise ValueError(message)
    elif not np.issubdtype(raw.dtype, np.number):
        raise ValueError(message)
    try:
        return np.asarray(raw, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc


def _validate_layout(layout, *, feature_count=None):
    """Validate an optional channel/history layout dict."""
    if layout is None:
        return None
    if not isinstance(layout, dict) or "channels" not in layout or "history" not in layout:
        raise ValueError('feature layout must be a dict with "channels" and "history"')
    channels = _validate_positive_int(layout["channels"], "layout['channels']")
    history = _validate_nonnegative_int(layout["history"], "layout['history']")
    if feature_count is not None and channels * (history + 1) != feature_count:
        raise ValueError(
            f"feature layout channels={channels}, history={history} implies "
            f"{channels * (history + 1)} columns, got {feature_count}"
        )
    return {"channels": channels, "history": history}


def _features(values, *, empty=False):
    msg = "features must be a finite (samples, features) matrix or 1D signal"
    x = _real_float_array(values, msg)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or x.shape[1] == 0 or (not empty and len(x) == 0) or not np.isfinite(x).all():
        raise ValueError(msg)
    return x


def _unpack_features(features, *, empty=False):
    """Return the feature matrix and, when known, its channel/history layout.

    ``features`` is either a matrix or the dict returned by
    ``build_calibration_features``. Only the dict carries the layout.
    """
    layout = None
    if isinstance(features, dict):
        if "features" not in features:
            raise ValueError('a feature dict must contain "features"')
        layout = features.get("layout")
        features = features["features"]
    x = _features(features, empty=empty)
    layout = _validate_layout(layout, feature_count=x.shape[1])
    return x, layout


def _check_layout(expected, actual, what):
    if expected is not None and actual is not None and expected != actual:
        raise ValueError(
            f"feature layout mismatch: {what} uses channels={actual['channels']}, "
            f"history={actual['history']}, but the model was built for "
            f"channels={expected['channels']}, history={expected['history']}"
        )


def _reference(values, size):
    msg = "reference must be a finite 1D array matching the sample count"
    y = _real_float_array(values, msg)
    if y.shape != (size,) or not np.isfinite(y).all():
        raise ValueError(msg)
    return y


def _safe_rms(values: np.ndarray, *, axis=None):
    """Overflow- and underflow-resistant RMS via max-abs prescaling."""
    if values.size == 0:
        return 0.0 if axis is None else np.zeros(values.shape[1:], dtype=float)
    peak = np.max(np.abs(values), axis=axis, keepdims=True)
    safe_peak = np.where(peak > 0.0, peak, 1.0)
    scaled = values / safe_peak
    rms = np.sqrt(np.mean(scaled * scaled, axis=axis)) * np.squeeze(peak, axis=axis)
    return float(rms) if axis is None else rms


def build_calibration_features(samples, *, history=0, state=None):
    """Build current-first delayed features without fabricating startup samples.

    Parameters
    ----------
    samples : array_like
        Shape (N,) or (N, C), in a fixed channel order and scale.
    history : int
        Number of preceding samples required in each feature row.
    state : array_like or None
        Previous returned ``state`` for a contiguous stream. Pass None at the
        start of every independent record; never connect unrelated waveforms.

    Returns
    -------
    dict
        ``features`` has columns [current channels, lag-1 channels, ...].
        ``sample_indices`` selects matching labels from this input block.
        ``state`` contains at most history final input rows, oldest first.
        ``layout`` records the channel count and history. Pass this dict
        itself (not only ``features``) to the fit functions and to
        ``apply_calibration`` to have the layout stored in the model and
        checked at application: two layouts with the same number of columns
        (two channels with history 1, one channel with history 3) are
        otherwise indistinguishable.
        A short startup block may return zero feature rows.
    """
    history = _validate_nonnegative_int(history, "history")
    x = _features(samples)
    previous = np.empty((0, x.shape[1])) if state is None else _features(state, empty=True)
    if previous.shape[1] != x.shape[1] or len(previous) > history:
        raise ValueError("state must have the same channel count and at most history rows")
    joined = np.vstack([previous, x])
    indices = np.arange(max(0, history - len(previous)), len(x), dtype=int)
    pos = indices + len(previous)
    features = np.concatenate([joined[pos - lag] for lag in range(history + 1)], axis=1)
    tail = joined[-history:].copy() if history else np.empty((0, x.shape[1]))
    return {
        "features": features,
        "sample_indices": indices,
        "state": tail,
        "layout": {"channels": int(x.shape[1]), "history": int(history)},
    }


def _terms(count, degree):
    # Full total-degree polynomial, including cross terms and one intercept.
    return [()] + [
        t for d in range(1, degree + 1)
        for t in combinations_with_replacement(range(count), d)
    ]


def _design(z, terms):
    with np.errstate(over="ignore"):
        return np.column_stack([np.prod(z[:, t], axis=1) if t else np.ones(len(z)) for t in terms])


def _base(x):
    mean = np.mean(x, axis=0)
    if not np.isfinite(mean).all():
        raise ValueError("features exceed representable finite mean; rescale inputs")
    centered = x - mean
    if not np.isfinite(centered).all():
        raise ValueError("features exceed representable finite range; rescale inputs")
    scale = _safe_rms(centered, axis=0)
    scale[scale < np.finfo(float).eps * np.maximum(1.0, np.abs(mean))] = 1.0
    z = centered / scale
    if not (np.isfinite(scale).all() and np.isfinite(z).all()):
        raise ValueError("features exceed representable finite scale; rescale inputs")
    model = {
        "schema_version": 1,
        "feature_count": int(x.shape[1]),
        "input_mean": mean.tolist(),
        "input_scale": scale.tolist(),
        "training_min": x.min(axis=0).tolist(),
        "training_max": x.max(axis=0).tolist(),
    }
    return model, z


def _ridge(design, y, ridge):
    if ridge == 0.0:
        return np.linalg.lstsq(design, y, rcond=None)[0]
    inv_sqrt_n = 1.0 / np.sqrt(len(y))
    penalty = np.eye(design.shape[1]) * np.sqrt(ridge)
    penalty[0, 0] = 0.0  # Do not penalize the intercept.
    augmented = np.vstack([design * inv_sqrt_n, penalty])
    target = np.r_[y * inv_sqrt_n, np.zeros(len(penalty))]
    return np.linalg.lstsq(augmented, target, rcond=None)[0]


def _design_singular_values(design):
    """Compute singular values of ``design`` using thin QR when tall."""
    if design.shape[0] > design.shape[1]:
        r_mat = np.linalg.qr(design, mode="r")
        return np.linalg.svd(r_mat, compute_uv=False)
    return np.linalg.svd(design, compute_uv=False)


def fit_calibration_polynomial(features, reference, *, degree=3, ridge=1e-8):
    """Fit a direct inverse correction to an aligned, supplied reference.

    All monomials of total degree <= degree are included (a truncated Volterra
    series when used with ``build_calibration_features(samples, history=H)``).
    Features are scaled using training data only. ``ridge`` penalizes
    coefficients in that scaled basis:
    ``mean squared reference error + ridge * sum(non-intercept weights**2)``.
    More than 4096 terms is rejected to bound memory.

    Returns a dict with a JSON-compatible ``model`` and fitting ``diagnostics``.
    Apply the model to independent data using :func:`apply_calibration`.
    No extrapolation accuracy, monotonicity or reference correctness is implied.
    ``design_condition_number`` diagnoses the standardized, unregularized design;
    it is None when numerically rank deficient, including underdetermined fits.
    Full rank and a finite condition number do not establish joint coverage.
    """
    x, layout = _unpack_features(features)
    y = _reference(reference, len(x))
    degree = _validate_positive_int(degree, "degree")
    ridge = _validate_nonnegative_real(ridge, "ridge")
    if comb(x.shape[1] + degree, degree) > 4096:
        raise ValueError("polynomial exceeds 4096 terms; reduce features or degree")
    model, z = _base(x)
    terms = _terms(x.shape[1], degree)
    design = _design(z, terms)
    if not np.isfinite(design).all():
        raise ValueError("polynomial design matrix overflowed; reduce degree or rescale features")
    coefficients = _ridge(design, y, ridge)
    residual = design @ coefficients - y
    training_rmse = _safe_rms(residual)
    if not (np.isfinite(coefficients).all() and np.isfinite(training_rmse)):
        raise ValueError("nonfinite polynomial fit; reduce degree or rescale inputs/reference")
    singular = _design_singular_values(design)
    threshold = np.finfo(float).eps * max(design.shape) * singular[0]
    rank = int(np.sum(singular > threshold))
    condition = float(singular[0] / singular[-1]) if rank == len(terms) else None
    if condition is not None and not np.isfinite(condition):
        condition = None
    model.update(kind="polynomial", degree=degree, coefficients=coefficients.tolist())
    if layout is not None:
        model["feature_layout"] = layout
    return {
        "model": model,
        "diagnostics": {
            "samples": int(len(x)),
            "parameters": int(len(terms)),
            "design_rank": rank,
            "rank_deficient": rank < len(terms),
            "ridge": ridge,
            "design_condition_number": condition,
            "training_rmse": training_rmse,
        },
    }


def fit_calibration_mlp(features, reference, *, validation_features, validation_reference,
                        hidden_units=16, max_iterations=200, l2=1e-6, seed=1):
    """Fit a small tanh residual MLP via Variable Projection + L-BFGS-B.

    A training-only affine baseline is frozen; the one-hidden-layer network
    learns its residual. At each step, the unpenalized output bias ``c`` is
    eliminated analytically by centering, and the linear output weights ``v``
    are solved in closed form for the current hidden activations (Golub-Pereyra
    variable projection), yielding exact envelope-theorem gradients with respect
    to ``(W, b)``. A tiny numerical ridge floor (``1e-12``) is applied to the
    output solve when ``l2 < 1e-12`` to prevent singular-value truncation
    discontinuities on near-collinear smooth bases.

    Normalization and residual scale are fixed from training data. The selected
    model minimizes validation reference RMSE over the initial state and
    optimizer iterates. Validation must be separate records, not test data.
    Returns ``model``, ``diagnostics`` and per-iterate ``history``. NumPy and
    SciPy suffice; no neural-network dependency is required.
    """
    x, layout = _unpack_features(features)
    y = _reference(reference, len(x))
    xv, validation_layout = _unpack_features(validation_features)
    yv = _reference(validation_reference, len(xv))
    if xv.shape[1] != x.shape[1]:
        raise ValueError("training and validation feature counts must match")
    _check_layout(layout, validation_layout, "validation_features")
    hidden = _validate_positive_int(hidden_units, "hidden_units")
    max_iter = _validate_positive_int(max_iterations, "max_iterations")
    l2 = _validate_nonnegative_real(l2, "l2")
    if seed is None:
        reported_seed = None
    elif isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer or None, got {seed!r}")
    else:
        reported_seed = int(seed)
    # Construct RNG before optimization so invalid seeds (e.g. negative) fail fast.
    rng = np.random.default_rng(reported_seed)

    model, z = _base(x)
    zv = (xv - np.asarray(model["input_mean"])) / np.asarray(model["input_scale"])
    if not np.isfinite(zv).all():
        raise ValueError("validation features exceed representable finite scale")

    affine = _ridge(np.column_stack([np.ones(len(z)), z]), y, 1e-10)
    if not np.isfinite(affine).all():
        raise ValueError("nonfinite affine baseline; rescale inputs/reference")
    residual = y - affine[0] - z @ affine[1:]
    if not np.isfinite(residual).all():
        raise ValueError("training residual exceeds finite range; rescale reference")
    residual_std = _safe_rms(residual - np.mean(residual))
    scale = max(residual_std, 1e-12)
    target = residual / scale
    val_residual = yv - affine[0] - zv @ affine[1:]
    target_v = val_residual / scale
    if not (np.isfinite(scale) and np.isfinite(target).all() and np.isfinite(target_v).all()):
        raise ValueError("training or validation residual exceeds finite scale; rescale data")

    n_samples, count = x.shape
    inv_n = 1.0 / n_samples
    inv_sqrt_n = np.sqrt(inv_n)
    target_mean = float(np.mean(target))
    target_c = target - target_mean

    # Apply tiny stabilization floor to output weights so centered solve stays
    # smooth and exact for the envelope theorem even when l2 == 0.
    output_l2 = max(l2, _VARPRO_MIN_OUTPUT_L2)
    use_cholesky = output_l2 >= _VARPRO_CHOLESKY_MIN_L2
    reg_diag = output_l2 * n_samples
    penalty_out = np.eye(hidden) * np.sqrt(output_l2) if not use_cholesky else None

    # Spread hidden biases across [-0.5, 0.5] stds so units cover curvature early.
    initial = np.r_[
        rng.normal(0.0, 0.5 / np.sqrt(count), count * hidden),
        rng.normal(0.0, 0.5, hidden),
    ]

    def unpack_hidden(theta):
        arr = np.asarray(theta, dtype=float)
        end = count * hidden
        return arr[:end].reshape(count, hidden), arr[end:]

    def solve_output(h):
        h_mean = np.mean(h, axis=0)
        h_c = h - h_mean
        if use_cholesky:
            gram = h_c.T @ h_c
            gram[np.diag_indices(hidden)] += reg_diag
            rhs = h_c.T @ target_c
            try:
                v = cho_solve(cho_factor(gram, check_finite=False), rhs, check_finite=False)
                c = float(target_mean - h_mean @ v)
                return v, c
            except np.linalg.LinAlgError:
                pass
        # Scaled SVD/QR ridge solve on centered system avoids normal-equation squaring.
        pen = np.eye(hidden) * np.sqrt(output_l2) if penalty_out is None else penalty_out
        v = np.linalg.lstsq(
            np.vstack([h_c * inv_sqrt_n, pen]),
            np.r_[target_c * inv_sqrt_n, np.zeros(hidden)],
            rcond=None,
        )[0]
        c = float(target_mean - h_mean @ v)
        return v, c

    cache = {"theta": None, "v": None, "c": 0.0, "training_rmse": 0.0}

    def evaluate_hidden(theta):
        arr = np.asarray(theta, dtype=float)
        w, b = unpack_hidden(arr)
        h = np.tanh(z @ w + b)
        v, c = solve_output(h)
        error = h @ v + c - target
        training_rmse = _safe_rms(error) * scale
        cache["theta"] = arr.copy()
        cache["v"] = v
        cache["c"] = c
        cache["training_rmse"] = training_rmse
        return w, b, h, v, c, error

    def objective(theta):
        w, _, h, v, _, error = evaluate_hidden(theta)
        derivative = (2.0 * inv_n) * error
        dh = derivative[:, None] * v * (1.0 - h * h)
        gradient = np.r_[(z.T @ dh + 2.0 * l2 * w).ravel(), dh.sum(axis=0)]
        loss = float(np.mean(error * error) + l2 * np.sum(w * w) + output_l2 * np.sum(v * v))
        return loss, gradient

    history = []
    last_observed = None
    best = {"rmse": np.inf, "w": None, "b": None, "v": None, "c": 0.0, "iteration": 0}

    def observe(theta):
        nonlocal last_observed
        arr = np.asarray(theta, dtype=float)
        if cache["theta"] is not None and np.array_equal(arr, cache["theta"]):
            w, b = unpack_hidden(arr)
            v, c, training_rmse = cache["v"], cache["c"], cache["training_rmse"]
        else:
            w, b, _, v, c, _ = evaluate_hidden(arr)
            training_rmse = cache["training_rmse"]
        val_error = np.tanh(zv @ w + b) @ v + c - target_v
        validation_rmse = _safe_rms(val_error) * scale
        training_mse = float(training_rmse * training_rmse)
        validation_mse = float(validation_rmse * validation_rmse)
        if not (
            np.isfinite(training_rmse)
            and np.isfinite(validation_rmse)
            and np.isfinite(training_mse)
            and np.isfinite(validation_mse)
        ):
            raise ValueError("nonfinite MSE during MLP fitting; rescale inputs or reference")
        history.append({
            "iteration": len(history),
            "training_mse": training_mse,
            "validation_mse": validation_mse,
        })
        last_observed = arr.copy()
        if validation_rmse < best["rmse"]:
            best.update(
                rmse=validation_rmse,
                w=w.copy(),
                b=b.copy(),
                v=v.copy(),
                c=float(c),
                iteration=len(history) - 1,
            )

    observe(initial)
    result = minimize(
        objective,
        initial,
        jac=True,
        method="L-BFGS-B",
        callback=observe,
        options={"maxiter": max_iter, "maxcor": 25, "ftol": 1e-14, "gtol": 1e-9, "maxls": 40},
    )
    if not np.array_equal(np.asarray(result.x, dtype=float), last_observed):
        # Record a final point only if the callback has not already observed it.
        observe(result.x)

    if layout is not None:
        model["feature_layout"] = layout
    model.update(
        kind="mlp",
        affine=affine.tolist(),
        residual_scale=scale,
        hidden_weights=best["w"].tolist(),
        hidden_bias=best["b"].tolist(),
        output_weights=best["v"].tolist(),
        output_bias=best["c"],
    )
    total_params = len(affine) + (count + 2) * hidden + 1
    return {
        "model": model,
        "history": history,
        "diagnostics": {
            "samples": int(n_samples),
            "validation_samples": int(len(xv)),
            "parameters": int(total_params),
            "selected_iteration": int(best["iteration"]),
            "iterations": int(result.nit),
            "optimizer_converged": bool(result.success),
            "optimizer_message": str(result.message),
            "validation_rmse": float(best["rmse"]),
            "seed": reported_seed,
            "l2": l2,
        },
    }


def apply_calibration(features, model):
    """Apply a frozen polynomial/MLP model without refitting or changing state.

    Returns ``calibrated_signal`` and a per-row ``outside_training_range`` mask.
    The mask checks marginal feature ranges, not joint coverage or reliability.
    Extrapolated values are returned without clipping. Models are ordinary
    JSON-compatible dictionaries produced by the fit functions.

    ``features`` may be a matrix or the dict from
    ``build_calibration_features``. With the dict, a model that recorded its
    feature layout rejects features built with a different channel count or
    history; a bare matrix is only checked for its number of columns.
    """
    if not isinstance(model, dict):
        raise ValueError("model must be a dictionary")
    x, layout = _unpack_features(features, empty=True)
    schema = model.get("schema_version")
    fcount = model.get("feature_count")
    if (
        isinstance(schema, (bool, np.bool_))
        or not isinstance(schema, (int, np.integer))
        or int(schema) != 1
        or isinstance(fcount, (bool, np.bool_))
        or not isinstance(fcount, (int, np.integer))
        or int(fcount) != x.shape[1]
    ):
        raise ValueError("unsupported model schema or mismatched feature count")
    model_layout = _validate_layout(model.get("feature_layout"), feature_count=x.shape[1])
    _check_layout(model_layout, layout, "features")
    try:
        mean, scale, low, high = [
            _real_float_array(model[k], "invalid model normalization or training range")
            for k in ("input_mean", "input_scale", "training_min", "training_max")
        ]
    except KeyError as exc:
        raise ValueError("invalid model normalization or training range") from exc
    if (
        any(a.shape != (x.shape[1],) or not np.isfinite(a).all() for a in (mean, scale, low, high))
        or np.any(scale <= 0.0)
        or np.any(low > high)
    ):
        raise ValueError("invalid model normalization or training range")
    z = (x - mean) / scale
    kind = model.get("kind")
    if kind == "polynomial":
        degree = model.get("degree")
        if (
            isinstance(degree, (bool, np.bool_))
            or not isinstance(degree, (int, np.integer))
            or degree < 1
            or comb(x.shape[1] + int(degree), int(degree)) > 4096
        ):
            raise ValueError("invalid polynomial degree or size")
        terms = _terms(x.shape[1], int(degree))
        if "coefficients" not in model:
            raise ValueError("invalid polynomial coefficients")
        coefficients = _real_float_array(model["coefficients"], "invalid polynomial coefficients")
        if coefficients.shape != (len(terms),) or not np.isfinite(coefficients).all():
            raise ValueError("invalid polynomial coefficients")
        prediction = _design(z, terms) @ coefficients
    elif kind == "mlp":
        try:
            affine, w, b, v = [
                _real_float_array(model[k], "invalid MLP parameters")
                for k in ("affine", "hidden_weights", "hidden_bias", "output_weights")
            ]
            s = _validate_real_scalar(model["residual_scale"], "residual_scale")
            c = _validate_real_scalar(model["output_bias"], "output_bias")
        except (KeyError, ValueError) as exc:
            raise ValueError("invalid MLP parameters") from exc
        if (
            w.ndim != 2
            or w.shape[0] != x.shape[1]
            or w.shape[1] < 1
            or b.shape != (w.shape[1],)
            or v.shape != b.shape
            or affine.shape != (x.shape[1] + 1,)
            or any(not a.size or not np.isfinite(a).all() for a in (affine, w, b, v))
            or s <= 0.0
        ):
            raise ValueError("invalid MLP parameters")
        prediction = affine[0] + z @ affine[1:] + s * (np.tanh(z @ w + b) @ v + c)
    else:
        raise ValueError("unknown calibration model kind")
    if not np.isfinite(prediction).all():
        raise ValueError("calibrated output is nonfinite; check input range and model")
    return {
        "calibrated_signal": prediction,
        "outside_training_range": np.any((x < low) | (x > high), axis=1),
    }
