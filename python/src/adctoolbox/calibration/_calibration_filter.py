"""Finite-record lowpass objective for oversampled sine calibration."""

import numpy as np
from scipy.signal import fftconvolve, firwin, kaiserord
from scipy.signal.windows import blackmanharris, hann

_MIN_STOPBAND_DB = 40.0
_MAX_STOPBAND_DB = 200.0
_DEFAULT_KAISER_BETA = 8.6
_DEFAULT_TAPS_PER_OSR = 16
# A column or bit-subspace direction whose post-filter energy is at/below the
# stopband floor is treated as stopband leakage only when less than this
# fraction (0.2%) of its surviving filtered AC power lies inside (0, cutoff].
# Pure out-of-band columns sit at <5e-4, whereas genuine high-pass-shaped
# in-band bits (even MASH 2-0 stage-2 at OSR=128 with 40 dB stopband) sit >1e-2.
_PASSBAND_POWER_FRACTION_TOL = 0.002
_CANCELLATION_FLOOR_TOL = 1e-11


def _validate_real_scalar(value, name: str) -> float:
    """Validate a finite real numeric scalar, rejecting booleans and strings."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite real number; got {value!r}.")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite; got {value!r}.")
    return result


def _center_segments(values: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Subtract each segment's own column mean along axis 0."""
    values = np.asarray(values, dtype=float)
    if len(lengths) <= 1:
        return values - np.mean(values, axis=0, keepdims=True)
    centered = np.empty_like(values, dtype=float)
    row_start = 0
    for length in lengths:
        row_end = row_start + int(length)
        seg = values[row_start:row_end]
        centered[row_start:row_end] = seg - np.mean(seg, axis=0, keepdims=True)
        row_start = row_end
    return centered


def _scale_filtered_segments(
    values: np.ndarray,
    raw_lengths: np.ndarray,
    valid_lengths: np.ndarray,
) -> np.ndarray:
    """Scale each filtered segment by sqrt(N_raw_k / N_valid_k) for energy parity."""
    values = np.asarray(values, dtype=float)
    if len(raw_lengths) <= 1:
        return values * np.sqrt(raw_lengths[0] / valid_lengths[0])
    scaled = np.empty_like(values, dtype=float)
    row_start = 0
    for raw_len, valid_len in zip(raw_lengths, valid_lengths):
        row_end = row_start + int(valid_len)
        scaled[row_start:row_end] = values[row_start:row_end] * np.sqrt(
            raw_len / valid_len
        )
        row_start = row_end
    return scaled


def _passband_power_fraction(
    filt_ac: np.ndarray,
    valid_lengths: np.ndarray,
    cutoff: float,
) -> np.ndarray:
    """Fraction of each filtered column's AC power lying inside (0, cutoff].

    Removes the window-weighted DC mean per segment before taking the
    zero-padded FFT so non-integer-cycle high-frequency leakage cannot create a
    DC mainlobe inside ``(0, cutoff]``. Uses Blackman-Harris (~-92 dB
    sidelobes, 4-bin mainlobe) when ``n_k * cutoff >= 4``, a narrower Hann
    window (2-bin mainlobe) when ``2 <= n_k * cutoff < 4``, and returns ``0.0``
    when no segment has at least 2 cycles of ``cutoff`` (falling back cleanly
    to total retention ratio rather than failing open to ``1.0``).
    """
    arr = filt_ac[:, None] if filt_ac.ndim == 1 else filt_ac
    n_cols = arr.shape[1]
    pass_power = np.zeros(n_cols, dtype=float)
    total_power = np.zeros(n_cols, dtype=float)
    resolvable = False

    row_start = 0
    for valid_len in valid_lengths:
        n_k = int(valid_len)
        row_end = row_start + n_k
        seg = arr[row_start:row_end]
        row_start = row_end
        if n_k < 8 or n_k * cutoff < 2.0:
            continue
        resolvable = True
        n_fft = max(n_k, int(np.ceil(8.0 / cutoff)))
        win = (
            blackmanharris(n_k) if n_k * cutoff >= 4.0 else hann(n_k)
        )[:, None]
        # Subtract the window-weighted mean so sum(win * seg_zm) == 0 exactly.
        win_sum = float(np.sum(win))
        seg_zm = seg - np.sum(seg * win, axis=0, keepdims=True) / win_sum
        spec = np.abs(np.fft.rfft(seg_zm * win, n=n_fft, axis=0)) ** 2
        freqs = np.fft.rfftfreq(n_fft)
        inband = (freqs > 0.0) & (freqs <= cutoff)
        pos = freqs > 0.0
        pass_power += np.sum(spec[inband], axis=0)
        total_power += np.sum(spec[pos], axis=0)

    if not resolvable:
        return 0.0 if filt_ac.ndim == 1 else np.zeros(n_cols, dtype=float)
    frac = np.where(total_power > 0.0, pass_power / np.maximum(total_power, 1e-300), 0.0)
    return frac[0] if filt_ac.ndim == 1 else frac


class _CalibrationFilter:
    """Apply one FIR to every model column, independently for each capture.

    Valid convolution discards both edge transients of the symmetric FIR. The
    remaining samples are aligned at the FIR centers; no records are joined
    across a boundary and no periodic extension or decimation is performed.
    """

    def __init__(self, osr, segment_lengths, stopband_db=None):
        self.osr = _validate_real_scalar(osr, "osr")
        if self.osr <= 1.0:
            raise ValueError("osr must be > 1 for _CalibrationFilter")
        self.cutoff = 0.5 / self.osr
        self.segment_lengths = np.asarray(segment_lengths, dtype=int)

        if stopband_db is None:
            beta = _DEFAULT_KAISER_BETA
            numtaps = _DEFAULT_TAPS_PER_OSR * int(np.ceil(self.osr)) + 1
            self.requested_stopband_db = None
            if np.any(self.segment_lengths <= numtaps):
                raise ValueError(
                    f"osr={self.osr:g} needs more than {numtaps} samples per capture "
                    "for the calibration FIR; use longer captures, a lower osr, or "
                    "a lower filter_stopband_db."
                )
            taps = firwin(numtaps, self.cutoff, fs=1.0, window=("kaiser", beta))
            f_stop = min(1.5 * self.cutoff, self.cutoff + 0.9 * (0.5 - self.cutoff))
            stopband_gain, actual_db = self._measure_stopband(taps, f_stop)
        else:
            req_db = _validate_real_scalar(stopband_db, "filter_stopband_db")
            if not (_MIN_STOPBAND_DB <= req_db <= _MAX_STOPBAND_DB):
                raise ValueError(
                    "filter_stopband_db must be finite and between "
                    f"{_MIN_STOPBAND_DB:g} and {_MAX_STOPBAND_DB:g} dB; "
                    f"got {req_db}."
                )
            self.requested_stopband_db = req_db
            # Match the default relative transition width (~0.68 * cutoff) while
            # keeping the stopband edge strictly inside Nyquist when osr < 1.5.
            width_nyq = min(0.68 / self.osr, 3.6 * (0.5 - self.cutoff))
            f_stop = min(
                self.cutoff + 0.25 * width_nyq,
                0.499 if self.cutoff < 0.495 else 0.5,
            )
            # kaiserord is an empirical approximation and Nyquist-image folding
            # near osr < 1.6 can add a few dB; add margin and verify directly
            # against the measured stopband response so requested_stopband_db
            # is genuinely achieved.
            taps = None
            beta = 0.0
            stopband_gain = 1.0
            actual_db = 0.0
            for bump in (3.0, 7.0, 12.0, 18.0):
                n_req, beta = kaiserord(req_db + bump, width_nyq)
                numtaps = max(int(n_req), 3) | 1
                if np.any(self.segment_lengths <= numtaps):
                    raise ValueError(
                        f"osr={self.osr:g} with filter_stopband_db={req_db:g} needs "
                        f"more than {numtaps} samples per capture for the calibration "
                        "FIR; use longer captures, a lower osr, or a lower "
                        "filter_stopband_db."
                    )
                taps = firwin(numtaps, self.cutoff, fs=1.0, window=("kaiser", beta))
                stopband_gain, actual_db = self._measure_stopband(taps, f_stop)
                if actual_db >= req_db:
                    break

        self.beta = float(beta)
        self.taps = taps
        self.valid_lengths = self.segment_lengths - len(self.taps) + 1
        self.stopband_edge = float(f_stop)
        self.stopband_gain = float(stopband_gain)
        self.stopband_db = float(actual_db)
        self.stopband_floor_tol = max(2.0 * self.stopband_gain, 1e-10)

    @staticmethod
    def _measure_stopband(taps: np.ndarray, f_stop: float) -> tuple[float, float]:
        n_fft = max(32768, 32 * len(taps))
        mag = np.abs(np.fft.rfft(taps, n=n_fft))
        freqs = np.fft.rfftfreq(n_fft)
        stop_mask = freqs >= f_stop
        gain = float(np.max(mag[stop_mask])) if np.any(stop_mask) else float(mag[-1])
        stopband_db = float(-20.0 * np.log10(max(gain, 1e-18)))
        return gain, stopband_db

    def subset(self, indices) -> "_CalibrationFilter":
        """Return a filter view with identical taps for a subset of captures."""
        idx = np.asarray(indices, dtype=int)
        view = object.__new__(_CalibrationFilter)
        view.osr = self.osr
        view.cutoff = self.cutoff
        view.segment_lengths = self.segment_lengths[idx].copy()
        view.requested_stopband_db = self.requested_stopband_db
        view.beta = self.beta
        view.taps = self.taps
        view.valid_lengths = self.valid_lengths[idx].copy()
        view.stopband_edge = self.stopband_edge
        view.stopband_gain = self.stopband_gain
        view.stopband_db = self.stopband_db
        view.stopband_floor_tol = self.stopband_floor_tol
        return view

    def apply_record(self, values):
        values = np.asarray(values, dtype=float)
        kernel = self.taps if values.ndim == 1 else self.taps[:, None]
        return fftconvolve(values, kernel, mode="valid", axes=0)

    def apply(self, values):
        boundaries = np.cumsum(self.segment_lengths)[:-1]
        return np.concatenate([
            self.apply_record(record) for record in np.split(values, boundaries, axis=0)
        ], axis=0)

    def analyze_inband_conditioning(
        self,
        bits_raw: np.ndarray,
        bits_filtered: np.ndarray,
    ) -> dict:
        """Assess post-filter in-band observability and conditioning of bit columns.

        Uses both per-segment energy-normalized retention ratios and Parseval
        passband power fractions on the filtered waveforms so genuine high-pass-
        shaped in-band bits (e.g. MASH 2-0 stage-2 bits or DWA thermometer bits)
        are distinguished from pure FIR stopband leakage.
        """
        raw_ac = _center_segments(bits_raw, self.segment_lengths)
        filt_ac = _center_segments(bits_filtered, self.valid_lengths)
        filt_scaled_all = _scale_filtered_segments(
            filt_ac, self.segment_lengths, self.valid_lengths
        )

        raw_norm = np.linalg.norm(raw_ac, axis=0)
        filt_norm = np.linalg.norm(filt_scaled_all, axis=0)
        col_retention = np.where(
            raw_norm > 1e-15, filt_norm / np.maximum(raw_norm, 1e-15), 0.0
        )
        col_pass_frac = _passband_power_fraction(
            filt_ac, self.valid_lengths, self.cutoff
        )

        # A column is unobservable in-band if it cancelled to float floor OR its
        # retention is at/below the stopband floor AND >95% of its surviving
        # energy is still out-of-band stopband leakage.
        is_unobservable = (col_retention <= _CANCELLATION_FLOOR_TOL) | (
            (col_retention <= self.stopband_floor_tol)
            & (col_pass_frac < _PASSBAND_POWER_FRACTION_TOL)
        )
        unobservable_cols = np.flatnonzero(is_unobservable)
        observable_cols = np.flatnonzero(~is_unobservable)

        if observable_cols.size == 0:
            return {
                "col_retention": col_retention,
                "col_pass_frac": col_pass_frac,
                "unobservable_cols": unobservable_cols,
                "observable_cols": observable_cols,
                "min_retention_ratio": 0.0,
                "condition_number": float(np.inf),
                "rank_deficient": True,
                "bit_projection": None,
                "stopband_floor_tol": float(self.stopband_floor_tol),
            }

        raw_obs_norm = raw_norm[observable_cols]
        raw_obs_unit = raw_ac[:, observable_cols] / np.maximum(raw_obs_norm, 1e-15)
        filt_obs = filt_ac[:, observable_cols]
        filt_obs_scaled_unit = filt_scaled_all[:, observable_cols] / np.maximum(
            raw_obs_norm, 1e-15
        )

        # Scale-invariant SVD whitening of column-normalized raw_obs_unit:
        # generalized singular values measure extrema_u ||filt_scaled @ u|| / ||raw @ u||.
        _, s_raw, vt_raw = np.linalg.svd(raw_obs_unit, full_matrices=False)
        raw_tol = max(raw_obs_unit.shape) * np.finfo(float).eps * s_raw[0]
        keep_raw = s_raw > raw_tol
        if np.count_nonzero(keep_raw) < raw_obs_unit.shape[1]:
            min_retention_ratio = 0.0
            gen_rank_deficient = True
        else:
            whitening = vt_raw.T / s_raw
            gen_sv = np.linalg.svd(filt_obs_scaled_unit @ whitening, compute_uv=False)
            min_retention_ratio = float(gen_sv[-1])
            gen_rank_deficient = False

        # Compute SVD of the column-normalized filtered bit block to measure
        # conditioning AND verify whether any small right singular directions
        # are genuine stopband-only nullspace modes (not DWA / MASH).
        _, sv_filt, vt_filt = np.linalg.svd(filt_obs_scaled_unit, full_matrices=False)
        condition_number = (
            float(sv_filt[0] / sv_filt[-1]) if sv_filt[-1] > 0.0 else float(np.inf)
        )

        # Map each singular direction back into the column space of filt_obs
        # (normalized by raw_obs_norm) to test its generalized retention ratio
        # and passband power fraction. Any direction at machine-epsilon relative
        # filtered singular value (sv_filt[k] <= 1e-12 * sv_filt[0]) is a pure
        # numerical nullspace and must never be rescued by 0/0 retention or
        # floating-point roundoff spectrum.
        n_obs = observable_cols.size
        keep_dir = np.ones(n_obs, dtype=bool)
        sv_null_tol = max(1e-12, max(filt_obs_scaled_unit.shape) * np.finfo(float).eps) * sv_filt[0]
        has_sv_null = bool(np.any(sv_filt <= sv_null_tol))
        if gen_rank_deficient or has_sv_null or min_retention_ratio <= self.stopband_floor_tol:
            for k in range(n_obs):
                if sv_filt[k] <= sv_null_tol:
                    keep_dir[k] = False
                    continue
                v_unit = vt_filt[k]
                raw_dir_norm = float(np.linalg.norm(raw_obs_unit @ v_unit))
                filt_dir = filt_obs_scaled_unit @ v_unit
                filt_dir_norm = float(np.linalg.norm(filt_dir))
                dir_ret = (
                    filt_dir_norm / raw_dir_norm if raw_dir_norm > 1e-15 else 0.0
                )
                if dir_ret <= _CANCELLATION_FLOOR_TOL:
                    keep_dir[k] = False
                elif dir_ret <= self.stopband_floor_tol:
                    # Check passband power fraction on unscaled filtered direction
                    dir_filt_raw = (
                        filt_obs @ (v_unit / np.maximum(raw_obs_norm, 1e-15))
                    )
                    dir_pass = float(
                        _passband_power_fraction(
                            dir_filt_raw, self.valid_lengths, self.cutoff
                        )
                    )
                    if dir_pass < _PASSBAND_POWER_FRACTION_TOL:
                        keep_dir[k] = False

        rank_deficient = bool(not np.all(keep_dir))
        bit_projection = None
        if rank_deficient and np.any(keep_dir):
            # Project ONLY the bit columns onto the verified in-band-observable
            # subspace (leaving DC offsets, harmonics, and multi-dataset scales
            # completely untouched in lstsq).
            # Note: filt_obs_scaled_unit = filt_obs_scaled @ diag(1 / raw_obs_norm),
            # so a direction v in raw_obs_unit space corresponds to weights in
            # bits_obs space via orthonormalizing the scaled kept basis.
            raw_inv = 1.0 / np.maximum(raw_obs_norm, 1e-15)
            basis = (vt_filt[keep_dir] * raw_inv[None, :]).T
            bit_projection, _ = np.linalg.qr(basis, mode="reduced")

        return {
            "col_retention": col_retention,
            "col_pass_frac": col_pass_frac,
            "unobservable_cols": unobservable_cols,
            "observable_cols": observable_cols,
            "min_retention_ratio": min_retention_ratio,
            "condition_number": condition_number,
            "rank_deficient": rank_deficient,
            "bit_projection": bit_projection,
            "stopband_floor_tol": float(self.stopband_floor_tol),
        }

    def validate_frequencies(self, frequencies):
        frequencies = np.asarray(frequencies)
        if np.any(~np.isfinite(frequencies)) or np.any(
            (frequencies <= 0) | (frequencies >= self.cutoff)
        ):
            raise ValueError(
                "Oversampled calibration requires 0 < freq < 0.5/osr "
                f"({self.cutoff:g} cycles/sample), including frequency-search iterates."
            )

    def bound_frequencies(self, frequencies):
        """Keep estimated/search frequencies inside the requested signal band."""
        return np.clip(frequencies, np.finfo(float).eps,
                       np.nextafter(self.cutoff, 0.0))

    def metadata(self):
        return {
            "kind": "fir_lowpass",
            "osr": self.osr,
            "cutoff_normalized": self.cutoff,
            "numtaps": len(self.taps),
            "valid_samples": self.valid_lengths.copy(),
            "kaiser_beta": self.beta,
            "stopband_db": self.stopband_db,
            "requested_stopband_db": self.requested_stopband_db,
        }


def _make_calibration_filter(osr, segment_lengths, stopband_db=None):
    osr_val = _validate_real_scalar(osr, "osr")
    if osr_val < 1.0:
        raise ValueError("osr must be finite and >= 1")
    if osr_val == 1.0:
        if stopband_db is not None:
            raise ValueError("filter_stopband_db requires osr > 1")
        return None
    return _CalibrationFilter(osr_val, segment_lengths, stopband_db=stopband_db)
