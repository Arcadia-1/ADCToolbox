"""
Foreground Calibration using Sinewave Input

Main wrapper function that uses modular helper functions for:
- Input preparation and validation
- Rank deficiency patching
- Least-squares solving with frequency refinement
- Result assembly and normalization
"""

import warnings

import numpy as np

from adctoolbox.calibration._prepare_input import _prepare_input
from adctoolbox.calibration._calibration_filter import (
    _make_calibration_filter,
    _validate_real_scalar,
)

from adctoolbox.calibration._patch_rank_deficiency import _patch_rank_deficiency
from adctoolbox.calibration._patch_rank_deficiency import _recover_rank_deficiency

from adctoolbox.calibration._scale_columns_for_conditioning import _scale_columns_for_conditioning
from adctoolbox.calibration._scale_columns_for_conditioning import _recover_columns_for_conditioning

from adctoolbox.calibration._estimate_frequencies import _estimate_frequencies

from adctoolbox.calibration._lstsq_solver import _solve_weights_with_known_freq
from adctoolbox.calibration._lstsq_solver import _solve_weights_searching_freq
from adctoolbox.calibration._lstsq_solver import _unpack_harmonic_coefficients

from adctoolbox.calibration._post_process import _post_process

def calibrate_weight_sine(
    bits: np.ndarray | list[np.ndarray],
    freq: float | np.ndarray | None = None,
    force_search: bool | None = None,
    nominal_weights: np.ndarray | None = None,
    harmonic_order: int = 1,
    learning_rate: float = 0.5,
    reltol: float = 1e-12,
    max_iter: int = 100,
    verbose: int = 0,
    frequency_policy: str = "python",
    *,
    osr: float = 1,
    filter_stopband_db: float | None = None,
) -> dict:
    """
    FGCalSine — Foreground calibration using a sinewave input

    This function estimates per-bit weights and a DC offset for an ADC by
    fitting the weighted sum of raw bit columns to a sine series at a given
    (or estimated) normalized frequency Fin/Fs. Harmonic terms above the
    fundamental are fitted reference/nuisance terms: they can prevent source
    or test-chain harmonics from contaminating weight estimation, but they do
    not remove those harmonics from ``calibrated_signal``. It optionally
    performs a coarse and fine frequency search to refine the input tone
    frequency.

    Implementation uses a unified pipeline where single-dataset calibration
    is treated as a special case of multi-dataset calibration (N=1).

    Parameters
    ----------
    bits : ndarray or list of ndarrays
        Binary data as matrix (N rows by M cols, N is data points, M is bitwidth).
        Each row is one sample; each column is a bit/segment.
        Can also be a list of arrays for multi-dataset calibration.
    freq : float, array-like, or None, optional
        Normalized frequency Fin/Fs. Default is None (triggers auto frequency search).
        Use None for automatic frequency search, a float for one frequency
        shared by all datasets, or an array-like value for per-dataset
        frequencies in multi-dataset mode. A 0 entry in the array is a
        placeholder: that dataset's frequency is estimated automatically.
    force_search : bool or None, optional
        Frequency fine-search policy. Default is None, which runs the fine
        search when any frequency was estimated automatically and keeps
        fully specified frequencies fixed. Set True to refine provided
        frequencies too, or False to disable the fine search and use the
        provided and coarse-estimated frequencies as they are.
    frequency_policy : {"python", "matlab"}, optional
        Coarse frequency estimator used when ``freq`` is ``None`` or zero.
        ``"python"`` preserves the historical Python estimator. ``"matlab"``
        uses a MATLAB ``wcalsin(freq=0)`` compatible estimator based on
        nominally reconstructed rank-patched bit prefixes. Explicit nonzero
        frequencies are not changed by this option. Default is ``"python"``.
    nominal_weights : array-like, optional
        Nominal bit weights for rank-deficiency recovery and, with osr > 1,
        the automatic coarse frequency estimate.
        Default is 2^(M-1) down to 2^0.
    harmonic_order : int, optional
        Number of harmonic terms included in the fitted reference. Default is
        1 (fundamental only). Values greater than 1 include H2/H3/... as
        nuisance terms in ``ideal`` and exclude them from ``error``. This is
        useful for source/test-chain harmonic nuisance modeling; it should not
        be interpreted as proof that ADC harmonic distortion has been removed
        from ``calibrated_signal``.
    learning_rate : float, optional
        Adaptive learning rate for frequency updates (0..1), default is 0.5.
    reltol : float, optional
        Relative error tolerance for convergence, default is 1e-12.
    max_iter : int, optional
        Maximum iterations for fine frequency search, default is 100.
    verbose : int, optional
        Print frequency search progress (1) or not (0), default is 0.
    osr : float, optional
        Oversampling ratio, >= 1. Default 1 preserves the unfiltered solve.
        For osr > 1, minimize a lowpass-filtered residual: apply the same
        linear-phase Kaiser FIR (by default 16*ceil(osr)+1 taps, beta=8.6,
        ~88 dB at 1.5*fc and ~92 dB peak sidelobes >= 1.7*fc for osr >= 2,
        half-amplitude cutoff 0.5/osr cycles/sample) to every bit, DC,
        reference and frequency derivative column. Each capture is filtered
        separately using valid convolution; static bit/DC columns are
        pre-filtered once across frequency estimation and search iterations.
        The tone must be inside (0, 0.5/osr). For best single-tone weight
        identifiability, place the training tone well below 0.5/osr / 3
        (e.g. <= 0.1/osr) so mismatch harmonics remain in-band and avoid
        mid-band NTF amplification and filter transition roll-off above
        ~0.75*(0.5/osr). Automatic frequency estimation under ``"python"``
        policy scores filtered nominal, toggle-sorted, sum, SVD, single-bit,
        and sub-harmonic candidates against the filtered bit-column span
        (prefixes for the ``"matlab"`` policy). No decimation is performed.
    filter_stopband_db : float or None, optional
        Target stopband attenuation in dB (40 to 200) for the oversampled
        calibration FIR, designed via ``scipy.signal.kaiserord`` and verified
        against the measured stopband response. Requires ``osr > 1``. Default
        ``None`` uses the legacy 16*ceil(osr)+1 tap, beta=8.6 filter. Increase
        (e.g. 120–140 dB) for high-order, high-OSR delta-sigma captures or
        captures with strong out-of-band blockers where deeper stopband
        rejection is needed (longer captures are required because tap count
        grows with stopband attenuation).

    Returns
    -------
    dict
        Calibration result containing ``weight``, ``offset``,
        ``calibrated_signal``, ``ideal``, ``error``, and
        ``refined_frequency``. ``ideal`` includes fitted harmonics up to
        ``harmonic_order``; ``error`` is the residual after subtracting that
        fitted reference. The returned ``snr_db`` and ``enob`` are calibration
        fitted-residual metrics, not FFT dynamic SNDR/ENOB when
        ``harmonic_order`` is greater than 1. Use spectrum analysis on
        ``calibrated_signal`` for ADC dynamic SNDR/THD/HDx. The ``rank_patch``
        entry reports any dropped or merged rank-deficient bit columns.
        The waveform entries ``calibrated_signal``, ``ideal`` and ``error``
        are always lists with one array per dataset, also for a single
        dataset (use ``result["error"][0]``). Per-dataset scalars such as
        ``offset``, ``snr_db``, ``enob`` and ``refined_frequency`` are plain
        scalars for single-dataset input and arrays or lists otherwise.
        ``initial_frequency`` records the coarse frequency used before fine
        search, and ``frequency_policy`` records the coarse-estimator policy.

        The calibrated waveform fields use ``scale_convention ==
        "solver_unit_sine"``: the least-squares solve fixes the fitted
        fundamental sine magnitude to one. Before interpreting dBFS or NSD
        against a physical ADC full-scale, rescale the result with
        ``scale_calibration_output`` and pass an explicit full-scale range to
        the spectrum analyzer.

        Multi-dataset input shares ``weight`` across all datasets, while each
        dataset keeps its own fitted DC term, amplitude and phase. ``offset``
        is then a 1-D array with one DC offset per dataset (a scalar for
        single-dataset input), and ``error[k] = calibrated_signal[k] -
        offset[k] - ideal[k]``. The unit-sine scale is set by the first
        dataset's fundamental; every other dataset keeps its amplitude
        relative to the first.

        With osr > 1, ``calibration_filter`` reports the FIR specification
        (``kind``, ``osr``, ``cutoff_normalized``, ``numtaps``,
        ``valid_samples``, ``kaiser_beta``, measured ``stopband_db``, and
        ``requested_stopband_db``) and post-filter in-band conditioning
        diagnostics (``inband_unobservable_bits``, plus
        ``inband_condition_number``, ``inband_min_retention_ratio``, and
        ``inband_rank_deficient`` evaluated on the remaining observable bit
        columns after excluding ``inband_unobservable_bits``). ``inband_snr_db``
        and ``inband_enob`` describe the FIR-filtered fitted residual (not
        ideal brickwall FFT metrics). Existing waveform fields keep their
        original length and sample rate, and ``snr_db`` / ``enob`` remain
        full-band fitted-residual metrics. Digital weights optimize the
        selected band; they are not guaranteed to identify physical capacitor
        values.
    """

    # 0. Parameter & frequency-unit guards
    if frequency_policy not in {"python", "matlab"}:
        raise ValueError(
            "frequency_policy must be 'python' or 'matlab'; "
            f"got {frequency_policy!r}."
        )
    if (
        isinstance(harmonic_order, (bool, np.bool_))
        or not isinstance(harmonic_order, (int, float, np.integer, np.floating))
        or not np.isfinite(harmonic_order)
        or int(harmonic_order) != harmonic_order
        or harmonic_order < 1
    ):
        raise ValueError(f"harmonic_order must be an integer >= 1; got {harmonic_order!r}.")
    harmonic_order = int(harmonic_order)
    if (
        isinstance(max_iter, (bool, np.bool_))
        or not isinstance(max_iter, (int, float, np.integer, np.floating))
        or not np.isfinite(max_iter)
        or int(max_iter) != max_iter
        or max_iter < 0
    ):
        raise ValueError(f"max_iter must be an integer >= 0; got {max_iter!r}.")
    max_iter = int(max_iter)

    osr_val = _validate_real_scalar(osr, "osr")
    if osr_val < 1.0:
        raise ValueError("osr must be finite and >= 1")
    if osr_val == 1.0 and filter_stopband_db is not None:
        raise ValueError("filter_stopband_db requires osr > 1")

    if freq is not None:
        _freq_check = np.atleast_1d(np.asarray(freq, dtype=float))
        if osr_val > 1.0:
            cutoff = 0.5 / osr_val
            if (
                not np.all(np.isfinite(_freq_check))
                or np.any(_freq_check < 0.0)
                or np.any(_freq_check >= cutoff)
            ):
                raise ValueError(
                    "Oversampled calibration requires 0 < freq < 0.5/osr "
                    f"({cutoff:g} cycles/sample), or 0 as an auto-estimate "
                    f"placeholder; got {freq}."
                )
        else:
            if (
                not np.all(np.isfinite(_freq_check))
                or np.any(_freq_check < 0.0)
                or np.any(_freq_check >= 0.5)
            ):
                raise ValueError(
                    f"freq must be finite normalized Fin/Fs (Nyquist range [0, 0.5)); got {freq}. "
                    f"If you have Fin in Hz, pass freq=Fin/Fs instead."
                )

    # 1. Normalize input to unified format
    clean_input = _prepare_input(bits, nominal_weights, verbose)
    bits_stacked = clean_input["bits_stacked"]
    bits_segments = clean_input["bits_segments"]
    segment_lengths = clean_input["segment_lengths"]
    nominal_weights = clean_input["nominal_weights"]
    if not np.all(np.isfinite(bits_stacked)):
        raise ValueError("bits must contain only finite values (no NaN or Inf).")
    fit_filter = _make_calibration_filter(
        osr_val, segment_lengths, stopband_db=filter_stopband_db
    )

    # 2. Patch rank deficiency globally (accounting for per-dataset DC offsets)
    patched_input = _patch_rank_deficiency(
        bits_stacked, nominal_weights, verbose, segment_lengths=segment_lengths
    )
    bits_stacked_effective = patched_input["bits_effective"]
    bit_to_col_map = patched_input["bit_to_col_map"]
    bit_weight_ratios = patched_input["bit_weight_ratios"]
    bit_width_effective = patched_input["bit_width_effective"]
    rank_patch_applied = patched_input["rank_patch_applied"]
    dropped_constant_bits = patched_input["dropped_constant_bits"]
    unmapped_bits = patched_input["unmapped_bits"]

    if unmapped_bits.size > 0:
        warnings.warn(
            "Some bit columns were constant or otherwise unobservable in this "
            "capture and have no recoverable AC information. Returned weights "
            "for these bits are set to 0 for this fitted model; this does not "
            "imply their physical ADC weights are zero.",
            UserWarning,
            stacklevel=2,
        )

    # Scale columns for numerical conditioning
    bits_stacked_effective_scaled, bit_scales = _scale_columns_for_conditioning(
        bits_stacked_effective, verbose
    )

    # A 0 entry is a placeholder for "estimate this record's frequency".
    auto_frequency_requested = freq is None or np.any(np.asarray(freq) == 0)

    frequency_bits = bits_stacked_effective
    frequency_nominal_weights = _effective_nominal_weights(
        nominal_weights=nominal_weights,
        bit_to_col_map=bit_to_col_map,
        bit_width_effective=bit_width_effective,
    )

    observable_cols = np.arange(bit_width_effective, dtype=int)
    inband_cond_info = None
    inband_unobservable_bits = np.array([], dtype=int)
    bits_filtered_scaled = None
    bits_filtered_for_solve = None
    bit_projection = None

    if fit_filter is not None:
        if int(np.sum(fit_filter.valid_lengths)) <= bit_width_effective + len(segment_lengths):
            raise ValueError("Too few samples remain after calibration filtering for the fit.")
        # Pre-filter the static bit matrix ONCE and reuse across both coarse
        # frequency estimation and iterative least-squares solving.
        bits_filtered_scaled = fit_filter.apply(bits_stacked_effective_scaled)
        inband_cond_info = fit_filter.analyze_inband_conditioning(
            bits_stacked_effective_scaled, bits_filtered_scaled
        )
        observable_cols = inband_cond_info["observable_cols"]
        unobservable_cols = inband_cond_info["unobservable_cols"]
        if unobservable_cols.size > 0:
            inband_unobservable_bits = np.flatnonzero(
                np.isin(bit_to_col_map, unobservable_cols)
            )

        # Unscale the pre-filtered matrix back to physical bit units for
        # frequency estimation (0 extra FFTs!). Exclude individually
        # unobservable out-of-band columns so they cannot poison auto-frequency
        # estimation; if ALL columns look unobservable and auto-frequency was
        # requested, still run _estimate_frequencies on the full columns so a
        # pure out-of-band tone capture raises "outside the calibration band".
        bits_filtered_unscaled = bits_filtered_scaled * (10.0 ** bit_scales)
        if observable_cols.size > 0:
            freq_bits = frequency_bits[:, observable_cols]
            freq_nom = frequency_nominal_weights[observable_cols]
            freq_bits_filt = bits_filtered_unscaled[:, observable_cols]
            full_bits_for_oob = (
                frequency_bits if unobservable_cols.size > 0 else None
            )
            obs_cols_for_oob = (
                observable_cols if unobservable_cols.size > 0 else None
            )
        else:
            freq_bits = frequency_bits
            freq_nom = frequency_nominal_weights
            freq_bits_filt = bits_filtered_unscaled
            full_bits_for_oob = None
            obs_cols_for_oob = None

        freq_array = _estimate_frequencies(
            freq_bits,
            segment_lengths,
            freq,
            verbose,
            frequency_policy=frequency_policy,
            nominal_weights=freq_nom,
            fit_filter=fit_filter,
            bits_filtered=freq_bits_filt,
            full_bits_stacked=full_bits_for_oob,
            observable_cols=obs_cols_for_oob,
        )
        initial_freq_array = freq_array.copy()
        fit_filter.validate_frequencies(freq_array)

        if unobservable_cols.size > 0:
            if observable_cols.size == 0:
                raise ValueError(
                    "No bit columns retain recoverable in-band AC energy after "
                    "calibration filtering; all columns lie at or below the "
                    "filter stopband floor."
                )
            warnings.warn(
                f"Bit column(s) {inband_unobservable_bits.tolist()} retain "
                "negligible in-band AC energy after calibration filtering "
                f"(at or below filter stopband floor {fit_filter.stopband_floor_tol:.2e}) "
                "and cannot be identified in-band. Returned weights for these "
                "bits are set to 0 for this fitted model; this does not imply "
                "their physical ADC weights are zero.",
                UserWarning,
                stacklevel=2,
            )

        if inband_cond_info["rank_deficient"]:
            bit_projection = inband_cond_info["bit_projection"]
            if bit_projection is None:
                raise ValueError(
                    "No bit columns retain recoverable in-band AC energy after "
                    "calibration filtering; all linear combinations lie at or "
                    "below the filter stopband floor."
                )
            warnings.warn(
                "Filtered bit matrix is rank-deficient or near-collinear "
                "in-band "
                f"(min in-band AC retention ratio={inband_cond_info['min_retention_ratio']:.2e} "
                f"<= stopband floor {fit_filter.stopband_floor_tol:.2e}, "
                f"in-band condition number={inband_cond_info['condition_number']:.2e}). "
                "Individual weights in the out-of-band nullspace are not "
                "uniquely identifiable; projecting bit columns onto the "
                "observable in-band subspace.",
                UserWarning,
                stacklevel=2,
            )
        elif inband_cond_info["condition_number"] > 1e4:
            warnings.warn(
                "Filtered bit matrix is ill-conditioned in-band "
                f"(condition number={inband_cond_info['condition_number']:.2e}, "
                f"min in-band AC retention ratio={inband_cond_info['min_retention_ratio']:.2e}); "
                "fitted weights may amplify in-band noise.",
                UserWarning,
                stacklevel=2,
            )

        bits_obs_scaled = bits_stacked_effective_scaled[:, observable_cols]
        bits_obs_filtered = bits_filtered_scaled[:, observable_cols]
        if bit_projection is not None:
            bits_stacked_for_solve = bits_obs_scaled @ bit_projection
            bits_filtered_for_solve = bits_obs_filtered @ bit_projection
        else:
            bits_stacked_for_solve = bits_obs_scaled
            bits_filtered_for_solve = bits_obs_filtered
    else:
        freq_array = _estimate_frequencies(
            frequency_bits,
            segment_lengths,
            freq,
            verbose,
            frequency_policy=frequency_policy,
            nominal_weights=frequency_nominal_weights,
            fit_filter=None,
        )
        initial_freq_array = freq_array.copy()
        bits_stacked_for_solve = bits_stacked_effective_scaled

    bit_width_solved = int(bits_stacked_for_solve.shape[1])

    bits_segments_scaled = []
    curr = 0
    for length in segment_lengths:
        bits_segments_scaled.append(bits_stacked_for_solve[curr : curr + length])
        curr += length

    run_frequency_search = (
        (auto_frequency_requested if force_search is None else force_search)
        or np.any(freq_array == 0)
    )

    if run_frequency_search:
        # Iterative frequency search (unified for single and multi-dataset)
        freq_array, coeffs, basis_choice, cos_basis, sin_basis = _solve_weights_searching_freq(
            bits_segments_scaled, freq_array, harmonic_order,
            learning_rate, reltol, max_iter, verbose=verbose, fit_filter=fit_filter,
            bits_filtered=bits_filtered_for_solve,
        )
    else:
        # Static solve at known frequencies (unified for single and multi-dataset)
        coeffs, basis_choice, cos_basis, sin_basis = _solve_weights_with_known_freq(
            bits_segments_scaled, freq_array, harmonic_order, verbose=verbose,
            fit_filter=fit_filter, bits_filtered=bits_filtered_for_solve,
        )

    if fit_filter is not None and harmonic_order > 1:
        harmonics = np.arange(2, harmonic_order + 1)
        if np.any(np.outer(freq_array, harmonics) >= fit_filter.cutoff):
            warnings.warn(
                f"Harmonics at or above the calibration filter cutoff "
                f"0.5/osr ({fit_filter.cutoff:g}) lie in the stopband and "
                f"are excluded from the fitted reference.",
                UserWarning,
                stacklevel=2,
            )

    # Solver-unit-sine gauge: the first dataset's fitted fundamental magnitude
    # becomes one. The solver fixes one of its two quadrature coefficients to
    # one; the other is a free coefficient.
    num_datasets = len(bits_segments)
    cos_coeffs, sin_coeffs = _unpack_harmonic_coefficients(
        coeffs, bit_width_solved, num_datasets, harmonic_order, basis_choice
    )
    first_quadrature = sin_coeffs[0, 0] if basis_choice == 0 else cos_coeffs[0, 0]
    norm_factor = np.sqrt(1.0 + first_quadrature**2)

    if bit_projection is not None:
        w_obs_raw = bit_projection @ coeffs[:bit_width_solved]
        w_phys_solved = (w_obs_raw / norm_factor) * (10.0 ** (-bit_scales[observable_cols]))
    else:
        w_phys_solved = _recover_columns_for_conditioning(
            coeffs=coeffs,
            bit_width_effective=bit_width_solved,
            norm_factor=norm_factor,
            bit_scales=bit_scales[observable_cols],
        )
    w_phys_effective = np.zeros(bit_width_effective, dtype=float)
    w_phys_effective[observable_cols] = w_phys_solved

    weights_final = _recover_rank_deficiency(
        w_effective=w_phys_effective,
        bit_to_col_map=bit_to_col_map,
        bit_weight_ratios=bit_weight_ratios
    )

    # 8. Assemble results (Unified for single and multi-dataset)
    results = _post_process(
        weights_final=weights_final,
        solution_vector=coeffs,
        norm_factor=norm_factor,
        basis_choice=basis_choice,
        bit_segments=bits_segments,
        bit_width_effective=bit_width_solved,
        segment_lengths=segment_lengths,
        harmonic_order=harmonic_order,
        cos_basis=cos_basis,
        sin_basis=sin_basis,
        freq_array=freq_array
    )

    results["rank_patch"] = {
        "applied": rank_patch_applied,
        "bit_width_effective": bit_width_effective,
        "bit_to_col_map": bit_to_col_map.copy(),
        "bit_weight_ratios": bit_weight_ratios.copy(),
        "dropped_constant_bits": dropped_constant_bits.copy(),
        "unmapped_bits": unmapped_bits.copy(),
    }
    is_single = len(bits_segments) == 1
    results["frequency_policy"] = frequency_policy
    results["initial_frequency"] = (
        initial_freq_array[0] if is_single else initial_freq_array.copy()
    )

    if fit_filter is not None:
        inband_snr = []
        for reference, error in zip(results["ideal"], results["error"]):
            signal_power = float(np.mean(fit_filter.apply_record(reference) ** 2))
            noise_power = float(np.mean(fit_filter.apply_record(error) ** 2))
            if signal_power <= 0.0:
                inband_snr.append(float("nan"))
            elif noise_power > 0.0:
                inband_snr.append(float(10.0 * np.log10(signal_power / noise_power)))
            else:
                inband_snr.append(200.0)
        filter_meta = fit_filter.metadata()
        filter_meta["inband_condition_number"] = inband_cond_info["condition_number"]
        filter_meta["inband_min_retention_ratio"] = inband_cond_info["min_retention_ratio"]
        filter_meta["inband_unobservable_bits"] = inband_unobservable_bits.copy()
        filter_meta["inband_rank_deficient"] = inband_cond_info["rank_deficient"]
        results["calibration_filter"] = filter_meta
        results["inband_snr_db"] = inband_snr[0] if is_single else inband_snr
        inband_enob = [(snr - 1.76) / 6.02 for snr in inband_snr]
        results["inband_enob"] = inband_enob[0] if is_single else inband_enob

    return results


def _effective_nominal_weights(
    nominal_weights: np.ndarray,
    bit_to_col_map: np.ndarray,
    bit_width_effective: int,
) -> np.ndarray:
    """Return the representative nominal weights used by MATLAB-style search."""
    effective_nominal_weights = np.empty(bit_width_effective, dtype=float)

    for col in range(bit_width_effective):
        source_bits = np.flatnonzero(bit_to_col_map == col)
        if source_bits.size == 0:
            raise ValueError(
                f"No source bit maps to effective column {col}; cannot "
                "estimate MATLAB-compatible coarse frequency."
            )
        effective_nominal_weights[col] = nominal_weights[source_bits[0]]

    return effective_nominal_weights
