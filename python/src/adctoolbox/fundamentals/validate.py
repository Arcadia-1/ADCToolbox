"""
Data Validation Utilities.

Provides rigorous checks for ADC data integrity (NaN, Inf, dimensions, etc.).
"""

import numpy as np
import warnings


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


def _validate_positive_int(value, name: str) -> int:
    """Validate a positive integer scalar, rejecting booleans."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _validate_real_scalar(value, name: str) -> float:
    """Validate a finite real numeric scalar, rejecting booleans and strings."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _resolve_max_scale_span(max_scale_range) -> float:
    """Resolve explicit ``max_scale_range`` (scalar peak or ``(min, max)``) to full-scale span."""
    if _contains_bool_or_complex(max_scale_range):
        raise ValueError(
            f"max_scale_range must be a real positive scalar or (min, max) pair, got {max_scale_range!r}"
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
        return hi - lo

    peak = float(max_scale_range)
    if not np.isfinite(peak) or peak <= 0.0:
        raise ValueError(
            f"max_scale_range scalar peak must be finite and > 0, got {max_scale_range!r}"
        )
    return 2.0 * peak

def _validate_basic_integrity(data, name="Data"):
    """
    Internal helper: Check basic array properties (numeric, real, finite).
    
    Returns:
        np.ndarray: The array converted to numpy format.
    """
    data = np.asarray(data)

    # 1. Empty Check
    if data.size == 0:
        raise ValueError(f"{name} is empty.")

    # 2. Numeric Check
    if not np.issubdtype(data.dtype, np.number):
        raise ValueError(f"{name} must be numeric, got dtype: {data.dtype}")

    # 3. Complex Check
    if np.iscomplexobj(data):
        raise ValueError(f"{name} must be real-valued, got complex numbers.")

    # 4. NaN/Inf Check (Fastest way)
    if not np.isfinite(data).all():
        if np.any(np.isnan(data)):
            raise ValueError(f"{name} contains NaN values.")
        if np.any(np.isinf(data)):
            raise ValueError(f"{name} contains Infinite values.")

    return data

def validate_aout_data(aout_data, min_samples=100):
    """
    Validate analog output data format.

    Checks: Numeric, Real, Finite, Sufficient Length, Signal Variation.
    """
    # Step 1: Basic checks (Reused)
    data = _validate_basic_integrity(aout_data, name="Analog Data")

    # Step 2: Dimension Handling
    # Standardize to (N_samples,) or (N_samples, M_channels)
    if data.ndim > 2:
        raise ValueError(f"Analog data must be 1D or 2D, got {data.ndim}D.")
    
    # Determine sample count based on shape (N,) or (N_samples, M_channels)
    n_samples = data.shape[0]

    if n_samples < min_samples:
        raise ValueError(f"Insufficient analog samples ({n_samples}), need at least {min_samples}.")

    # Step 3: Physics/Signal Checks
    data_range = np.ptp(data) # Peak-to-peak (max - min)
    
    if data_range == 0:
        raise ValueError("Analog data is constant (flatline). Check connections.")
        
    if data_range < 1e-10:
        warnings.warn(f"Analog signal amplitude is extremely low ({data_range:.2e}). Is the input connected?")

def validate_dout_data(bits, min_samples=100):
    """
    Validate digital output (bits) data format.

    Checks: Binary (0/1), Dimensions, Stuck Bits.
    Expects: (N_samples, N_bits) matrix.
    """
    # Step 1: Basic checks (Reused)
    # A boolean bit matrix is valid digital data; count it as 0/1 integers.
    bits = np.asarray(bits)
    if bits.dtype == bool:
        bits = bits.astype(np.uint8)
    data = _validate_basic_integrity(bits, name="Digital Data")

    # Step 2: Dimension Check
    if data.ndim != 2:
        raise ValueError(f"Digital data must be 2D matrix (N samples x B bits), got {data.shape}.")

    n_samples, n_bits = data.shape

    # Heuristic: If bits > samples, user likely transposed the matrix
    if n_bits > n_samples:
        warnings.warn(
            f"More bits ({n_bits}) than samples ({n_samples}). "
            "Did you transpose the matrix? Expecting (N_samples, N_bits)."
        )

    if n_samples < min_samples:
        raise ValueError(f"Insufficient digital samples ({n_samples}), need at least {min_samples}.")

    if n_bits < 1:
        raise ValueError("No bits found (columns).")

    # Step 3: Binary Value Check (0 or 1 only)
    # Optimized check: Check if values are equal to themselves cast as bool (0 or 1)
    # Or use unique (slower but clearer error)
    unique_vals = np.unique(data)
    # Allow bool, int, or float as long as values are 0.0 or 1.0
    if not np.all(np.isin(unique_vals, [0, 1])):
        raise ValueError(f"Digital data must contain only 0 and 1. Found: {unique_vals}")

    # Step 4: Stuck Bit Check (High value warning)
    # Sum along time axis
    bit_sums = np.sum(data, axis=0)
    
    stuck_low = np.where(bit_sums == 0)[0]
    stuck_high = np.where(bit_sums == n_samples)[0]

    if len(stuck_low) > 0:
        warnings.warn(f"Bits stuck at 0 (Indices): {stuck_low}")
    
    if len(stuck_high) > 0:
        warnings.warn(f"Bits stuck at 1 (Indices): {stuck_high}")