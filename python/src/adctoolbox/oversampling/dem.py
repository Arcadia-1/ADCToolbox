"""Dynamic Element Matching (DEM) and Data Weighted Averaging (DWA) for multi-bit DACs.

Provides unit-element selection matrices and mismatch evaluation for multi-bit
oversampled (Delta-Sigma) and Nyquist DAC/ADC arrays:

- :func:`dem_select` — unified element-selection generator supporting static
  thermometer, random DEM, DWA, Bi-DWA, FILO-DWA, Randomized DWA (RDWA), and
  1st/2nd-order vector-quantizer (VQ) mismatch shapers.
- :func:`dwa_select` — convenience entry point for 1st-order DWA.
- :func:`dac_mismatch_output` — evaluates physical unit-element mismatch error
  and switching activity from any selection matrix.

Shape Convention
----------------
Selection matrices follow ADCToolbox's standard ``(N, M)`` layout (samples on
axis 0, physical unit elements on axis 1, ``dtype=np.int8``), matching
:func:`adctoolbox.models.sar_convert` and
:func:`adctoolbox.calibration.calibrate_weight_sine`. Thus:

- ``selection.sum(axis=1) == codes`` for every sample,
- ``dac_out = selection @ unit_weights`` reconstructs the physical DAC output,
- ``calibrate_weight_sine(selection, osr=osr)`` operates directly on
  ``selection`` without transposing.
"""
from __future__ import annotations

import numpy as np


_VALID_METHODS = (
    "thermometer",
    "random",
    "dwa",
    "bidwa",
    "filo_dwa",
    "ldwa",
    "rdwa",
    "vq1",
    "vq2",
)


def _validate_positive_int(value, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _validate_real(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    out = float(value)
    if not np.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _validate_codes(codes: np.ndarray, num_elements: int) -> np.ndarray:
    m = _validate_positive_int(num_elements, "num_elements")
    raw = np.asarray(codes)
    if raw.dtype == np.bool_:
        raise ValueError("codes must contain integer values, not booleans")
    if raw.ndim != 1:
        raw = raw.reshape(-1)
    if raw.size == 0:
        return np.empty(0, dtype=np.int64)
    raw_f = raw.astype(float, copy=False)
    if not np.all(np.isfinite(raw_f)) or not np.all(raw_f == np.rint(raw_f)):
        raise ValueError("codes must contain finite integer values")
    # Bounds check BEFORE casting to int64 prevents overflow/RuntimeWarning on huge floats
    if np.any((raw_f < 0.0) | (raw_f > float(m))):
        raise ValueError(f"codes must lie in [0, {m}]")
    return raw_f.astype(np.int64)


def _assign_circular(count: int, m: int, start: int) -> np.ndarray:
    row = np.zeros(m, dtype=np.int8)
    if count == 0:
        return row
    if count == m:
        row[:] = 1
        return row
    end = start + count
    if end <= m:
        row[start:end] = 1
    else:
        row[start:] = 1
        row[: end - m] = 1
    return row


def _sort_select(values: np.ndarray, count: int) -> np.ndarray:
    row = np.zeros(values.size, dtype=np.int8)
    if count:
        order = np.argsort(-values, kind="stable")
        row[order[:count]] = 1
    return row


def _thermometer(codes: np.ndarray, m: int) -> np.ndarray:
    return (np.arange(m)[None, :] < codes[:, None]).astype(np.int8)


def _random_dem(codes: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
    out = np.zeros((codes.size, m), dtype=np.int8)
    for n, count in enumerate(codes):
        c = int(count)
        if c == m:
            out[n, :] = 1
        elif c > 0:
            out[n, rng.choice(m, size=c, replace=False)] = 1
    return out


def _dwa(codes: np.ndarray, m: int) -> np.ndarray:
    out = np.zeros((codes.size, m), dtype=np.int8)
    pointer = 0
    for n, count in enumerate(codes):
        c = int(count)
        out[n] = _assign_circular(c, m, pointer)
        pointer = (pointer + c) % m
    return out


def _bidwa(codes: np.ndarray, m: int) -> np.ndarray:
    """Bi-directional DWA alternating forward (even n) and reverse (odd n) pointers."""
    out = np.zeros((codes.size, m), dtype=np.int8)
    forward = 0
    reverse = 0
    for n, count in enumerate(codes):
        c = int(count)
        if n % 2 == 0:
            out[n] = _assign_circular(c, m, forward)
            forward = (forward + c) % m
        else:
            out[n] = _assign_circular(c, m, reverse)[::-1]
            reverse = (reverse + c) % m
    return out


def _filo_dwa(codes: np.ndarray, m: int) -> np.ndarray:
    """First-In Last-Out DWA (pointer advance + physical chain reorder)."""
    out = np.zeros((codes.size, m), dtype=np.int8)
    if codes.size == 0:
        return out
    chain = np.arange(m, dtype=np.int64)
    pointer = 0
    c0 = int(codes[0])
    if c0:
        out[0, :c0] = 1
    for n in range(1, codes.size):
        pointer = (pointer + int(codes[n - 1])) % m
        c = int(codes[n])
        if c == 0:
            continue
        if c == m:
            out[n, :] = 1
            continue
        if pointer + c <= m:
            selected = chain[pointer : pointer + c]
            out[n, selected] = 1
            chain = np.concatenate((selected, chain[:pointer], chain[pointer + c :]))
        else:
            wrapped = pointer + c - m
            selected = np.concatenate((chain[pointer:], chain[:wrapped]))
            out[n, selected] = 1
            chain = np.concatenate((chain[:wrapped], chain[pointer:], chain[wrapped:pointer]))
    return out


def _rdwa(
    codes: np.ndarray,
    m: int,
    rng: np.random.Generator,
    period: int,
    pattern_count: int,
) -> np.ndarray:
    """Randomized DWA carrying global element usage across permutation switches.

    Maintains a global modulo-sweep usage vector ``usage`` (with spread <= 1 at
    every sample). On each sample, elements not yet selected in the current
    sweep (``usage == 0``) are chosen first in the active random permutation's
    order, followed by already-used elements (``usage == 1``) in the same
    permutation order. Switching permutations every ``period`` samples therefore
    breaks periodic DWA idle tones while strictly preserving 1st-order
    (-30 dB/dec) mismatch shaping with cumulative spread <= 1.
    """
    if codes.size == 0:
        return np.zeros((0, m), dtype=np.int8)
    patterns = np.vstack([rng.permutation(m) for _ in range(pattern_count)])
    usage = np.zeros(m, dtype=np.int64)
    pat_idx = 0
    out = np.zeros((codes.size, m), dtype=np.int8)
    for n, count in enumerate(codes):
        c = int(count)
        if c == m:
            out[n, :] = 1
        elif c > 0:
            perm = patterns[pat_idx]
            u_perm = usage[perm]
            order = np.concatenate((perm[u_perm == 0], perm[u_perm != 0]))
            sel = order[:c]
            out[n, sel] = 1
            usage[sel] += 1
            usage -= usage.min()
        if (n + 1) % period == 0:
            pat_idx = int(rng.integers(0, pattern_count))
    return out


def _vq1(codes: np.ndarray, m: int) -> np.ndarray:
    out = np.zeros((codes.size, m), dtype=np.int8)
    state = np.zeros(m, dtype=float)
    for n, count in enumerate(codes):
        if n:
            state += int(codes[n - 1]) - m * out[n - 1]
        out[n] = _sort_select(state, int(count))
    return out


def _vq2(codes: np.ndarray, m: int, gain: float) -> np.ndarray:
    out = np.zeros((codes.size, m), dtype=np.int8)
    state1 = np.zeros(m, dtype=float)
    state2 = np.zeros(m, dtype=float)
    if codes.size:
        out[0] = _sort_select(gain * state1 + state2, int(codes[0]))
    for n in range(1, codes.size):
        previous = int(codes[n - 1])
        if previous not in (0, m):
            error = previous - m * out[n - 1]
            state1 = state1 + error
            state2 = state2 + state1 + error
        else:
            state2 = state2 + state1
        out[n] = _sort_select(gain * state1 + state2, int(codes[n]))
    return out


def dem_select(
    codes: np.ndarray,
    num_elements: int,
    method: str = "dwa",
    *,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    period: int = 16,
    pattern_count: int = 8,
    gain: float = 4.0,
) -> np.ndarray:
    """Generate a unit-element DEM/DWA selection matrix for multi-bit codes.

    Parameters
    ----------
    codes : array_like, shape (N,)
        Integer DAC input codes in ``[0, num_elements]``.
    num_elements : int
        Number of physical unit elements ``M >= 1``.
    method : str, default 'dwa'
        Element-selection algorithm:

        - ``'thermometer'`` — static thermometer coding (no mismatch shaping).
        - ``'random'`` — independent random DEM (whitens mismatch noise).
        - ``'dwa'`` — 1st-order Data Weighted Averaging (circular rotation).
        - ``'bidwa'`` — Bi-directional DWA (alternating forward/reverse pointers).
        - ``'filo_dwa'`` (alias ``'ldwa'``) — First-In Last-Out DWA (chain
          reordering; reduces tones and switching energy).
        - ``'rdwa'`` — Randomized DWA (periodic switching across a bank of
          random permutations while carrying global element usage across
          switches so cumulative usage spread stays <= 1 and 1st-order
          -30 dB/dec mismatch shaping is preserved while whitening idle tones).
        - ``'vq1'`` — 1st-order vector-quantizer mismatch shaper.
        - ``'vq2'`` — 2nd-order vector-quantizer mismatch shaper.
    rng : np.random.Generator, optional
        Random generator used by randomized methods (``'random'``, ``'rdwa'``).
    seed : int, optional
        Seed used to construct a local ``Generator`` when ``rng`` is omitted.
    period : int, default 16
        Permutation-switching period for ``method='rdwa'`` (positive integer).
    pattern_count : int, default 8
        Number of random permutations in the bank for ``method='rdwa'``
        (positive integer).
    gain : float, default 4.0
        First-integrator gain for ``method='vq2'`` (positive real number).

    Returns
    -------
    selection : ndarray of shape (N, num_elements), dtype int8
        Binary ``{0, 1}`` unit-element activation matrix satisfying
        ``selection.sum(axis=1) == codes``.
    """
    codes_arr = _validate_codes(codes, num_elements)
    m = int(num_elements)
    key = method.lower() if isinstance(method, str) else ""
    if key not in _VALID_METHODS:
        raise ValueError(
            f"Unknown DEM method {method!r}; choose from {', '.join(_VALID_METHODS)}"
        )

    period_i = _validate_positive_int(period, "period")
    pat_count_i = _validate_positive_int(pattern_count, "pattern_count")
    gain_f = _validate_real(gain, "gain")
    if gain_f <= 0.0:
        raise ValueError(f"gain must be finite and positive, got {gain!r}")

    if rng is not None and seed is not None:
        raise ValueError("Pass either `rng` or `seed`, not both")
    gen = rng if rng is not None else np.random.default_rng(seed)

    if key == "thermometer":
        return _thermometer(codes_arr, m)
    if key == "random":
        return _random_dem(codes_arr, m, gen)
    if key == "dwa":
        return _dwa(codes_arr, m)
    if key == "bidwa":
        return _bidwa(codes_arr, m)
    if key in ("filo_dwa", "ldwa"):
        return _filo_dwa(codes_arr, m)
    if key == "rdwa":
        return _rdwa(codes_arr, m, gen, period_i, pat_count_i)
    if key == "vq1":
        return _vq1(codes_arr, m)
    return _vq2(codes_arr, m, gain_f)


def dwa_select(codes: np.ndarray, num_elements: int) -> np.ndarray:
    """Apply 1st-order Data Weighted Averaging (DWA) to integer DAC codes.

    Convenience wrapper for ``dem_select(codes, num_elements, method='dwa')``.
    """
    return dem_select(codes, num_elements, method="dwa")


def dac_mismatch_output(
    selection: np.ndarray,
    unit_weights: np.ndarray | None = None,
    *,
    sigma: float = 0.0,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> dict[str, np.ndarray | float]:
    """Evaluate physical DAC output, mismatch error, and switching activity.

    Parameters
    ----------
    selection : array_like, shape (N, M)
        Unit-element activation matrix from :func:`dem_select`.
    unit_weights : array_like of shape (M,), optional
        Actual physical weights of the ``M`` unit elements (1D array). If
        omitted, drawn as ``1.0 + sigma * N(0, 1)``.
    sigma : float, default 0.0
        Unit-element relative standard deviation when ``unit_weights`` is None.
    rng : np.random.Generator, optional
        RNG used when generating ``unit_weights``.
    seed : int, optional
        Seed used when ``unit_weights`` and ``rng`` are omitted.

    Returns
    -------
    dict
        - ``output`` : ndarray of shape ``(N,)`` — physical DAC output ``selection @ unit_weights``.
        - ``ideal_output`` : ndarray of shape ``(N,)`` — matched-gain ideal output ``codes * mean(unit_weights)``.
        - ``mismatch_error`` : ndarray of shape ``(N,)`` — zero-gain-error mismatch ``output - ideal_output``.
        - ``unit_weights`` : ndarray of shape ``(M,)`` — physical unit weights used.
        - ``transitions_per_sample`` : float — average number of element toggles per clock cycle.
    """
    sel = np.asarray(selection, dtype=float)
    if sel.ndim != 2 or sel.shape[1] == 0:
        raise ValueError(f"selection must be a 2D array of shape (N, M) with M >= 1, got {sel.shape}")
    if not np.all(np.isfinite(sel)):
        raise ValueError("selection must contain only finite values")
    n, m = sel.shape

    if unit_weights is not None:
        w = np.asarray(unit_weights, dtype=float)
        if w.ndim != 1 or w.size != m or not np.all(np.isfinite(w)):
            raise ValueError(f"unit_weights must be a finite 1D array of length {m}, got shape {w.shape}")
    else:
        sigma_f = _validate_real(sigma, "sigma")
        if sigma_f < 0.0:
            raise ValueError(f"sigma must be finite and >= 0, got {sigma!r}")
        if rng is not None and seed is not None:
            raise ValueError("Pass either `rng` or `seed`, not both")
        gen = rng if rng is not None else np.random.default_rng(seed)
        w = 1.0 + sigma_f * gen.standard_normal(m) if sigma_f > 0.0 else np.ones(m, dtype=float)

    output = sel @ w
    codes = np.sum(sel, axis=1)
    mean_w = float(np.mean(w))
    ideal_output = codes * mean_w
    mismatch_error = output - ideal_output
    transitions = float(np.mean(np.sum(np.abs(np.diff(sel, axis=0)), axis=1))) if n > 1 else 0.0

    return {
        "output": output,
        "ideal_output": ideal_output,
        "mismatch_error": mismatch_error,
        "unit_weights": w.copy(),
        "transitions_per_sample": transitions,
    }
