"""Background calibration algorithms for Time-Interleaved ADCs (TI-ADCs).

Provides blind/observable-only background estimators and a block-causal
calibrator for per-channel offset, gain, and timing-skew mismatches without
requiring a dedicated foreground tone sweep:

- :func:`estimate_skew_direction_mad` — stateless cumulative Mean Absolute
  Difference (MAD) adjacent-channel skew sign detector (matches 1-bit hardware
  VDL trim steering across the first Nyquist zone up to ``fs / 2``).
- :func:`estimate_skew_msd` — stateless quantitative timing-skew estimator
  combining adjacent-channel Mean Squared Difference (MSD) with the exact
  Parseval spectral sensitivity slope (high SNR under arbitrary wideband or
  multitone signals up to ``fs / 2``).
- :class:`TIBackgroundCalibrator` — block-causal closed-loop background tracker for
  offset, gain, and timing skew relative to a reference channel.
"""
from __future__ import annotations

import numpy as np

from adctoolbox.timeinterleave.calibrate_foreground import calibrate_foreground
from adctoolbox.timeinterleave.deinterleave import deinterleave


def _validate_float(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real finite number, got {value!r}")
    out = float(value)
    if not np.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _validate_interleaved_args(
    x: np.ndarray,
    M: int,
    reference_channel: int,
    *,
    min_frames: int = 2,
) -> tuple[np.ndarray, int, int]:
    if not isinstance(M, (int, np.integer)) or isinstance(M, bool) or M < 2:
        raise ValueError(f"M must be an integer >= 2, got {M!r}")
    M_int = int(M)
    if (
        not isinstance(reference_channel, (int, np.integer))
        or isinstance(reference_channel, bool)
        or not (0 <= reference_channel < M_int)
    ):
        raise ValueError(
            f"reference_channel must be an integer in [0, {M_int - 1}], got {reference_channel!r}"
        )
    ref = int(reference_channel)

    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"x must be a 1D interleaved array, got shape {arr.shape}")
    min_samples = min_frames * M_int
    if arr.size < min_samples:
        raise ValueError(
            f"x must contain at least {min_frames}*M={min_samples} samples, got {arr.size}"
        )
    if arr.size % M_int != 0:
        raise ValueError(
            f"len(x)={arr.size} must be a multiple of M={M_int}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("x must contain only finite values")
    return arr, M_int, ref


def estimate_skew_direction_mad(
    x: np.ndarray,
    M: int,
    *,
    reference_channel: int = 0,
) -> dict[str, np.ndarray]:
    """Estimate per-channel timing-skew polarity using adjacent-channel MAD.

    Computes the Mean Absolute Difference between consecutive interleaved
    sub-ADC samples:

    .. math::

        \\mathrm{MAD}_i = \\frac{1}{K-1} \\sum_k |x_{i+1}[k] - x_i[k]|, \\quad i = 0, \\dots, M-1

    with wrap-around :math:`x_M[k] = x_0[k+1]`. Because :math:`\\mathrm{MAD}(\\Delta t)`
    is strictly increasing in sample spacing :math:`\\Delta t` across the first
    Nyquist zone (:math:`f < f_s / 2`), the cumulative deviation
    :math:`\\sum_{i=0}^{m-1} (\\mathrm{MAD}_i - \\overline{\\mathrm{MAD}})` has the
    same sign as the relative sampling-instant skew :math:`\\tau_m - \\tau_{\\text{ref}}`.

    Parameters
    ----------
    x : array_like, shape (N,)
        Interleaved time series with ``N >= 2 * M`` and ``N % M == 0``.
    M : int
        Number of interleaved sub-ADCs (``M >= 2``).
    reference_channel : int, default 0
        Channel index held fixed as timing reference (``skew_sign[ref] == 0``).

    Returns
    -------
    dict
        - ``skew_sign`` : ndarray of shape ``(M,)``, dtype int8
          Values in ``{-1, 0, +1}``. ``+1`` indicates channel ``m`` samples
          late relative to ``reference_channel`` (:math:`\\tau_m > \\tau_{\\text{ref}}`),
          ``-1`` indicates early, and ``0`` indicates reference or tie/idle input.
        - ``trim_step`` : ndarray of shape ``(M,)``, dtype int8
          Negative-feedback delay-line step ``-skew_sign`` suitable for
          steering a monotonic positive-slope variable delay line (VDL).
        - ``mad`` : ndarray of shape ``(M,)``, dtype float64
          Mean absolute difference per adjacent channel pair.
        - ``cumulative_residual`` : ndarray of shape ``(M,)``, dtype float64
          Cumulative deviation from the fair line relative to
          ``reference_channel`` (zero at ``reference_channel``).
    """
    arr, M_int, ref = _validate_interleaved_args(x, M, reference_channel, min_frames=2)

    ch = deinterleave(arr, M_int)
    rows = np.vstack([ch[:, :-1], ch[0:1, 1:]])
    mad = np.mean(np.abs(np.diff(rows, axis=0)), axis=1)

    mad_rot = np.roll(mad, -ref)
    mean_mad = float(np.mean(mad_rot))
    mad_cum = np.cumsum(mad_rot)
    residual_rot = np.zeros(M_int, dtype=float)
    residual_rot[1:] = mad_cum[:-1] - np.arange(1, M_int, dtype=float) * mean_mad

    residual = np.roll(residual_rot, ref)
    residual[ref] = 0.0

    skew_sign = np.zeros(M_int, dtype=np.int8)
    if mean_mad > 0.0:
        tol = 1e-15 * mean_mad
        skew_sign[residual > tol] = 1
        skew_sign[residual < -tol] = -1
    skew_sign[ref] = 0

    return {
        "skew_sign": skew_sign,
        "trim_step": (-skew_sign).astype(np.int8),
        "mad": mad,
        "cumulative_residual": residual,
    }


def estimate_skew_msd(
    x: np.ndarray,
    M: int,
    fs: float,
    *,
    reference_channel: int = 0,
) -> dict[str, np.ndarray | float | bool]:
    """Estimate per-channel timing skew in seconds using MSD and spectral slope.

    For any wide-sense stationary signal with energy in the first Nyquist zone
    :math:`(0, f_s / 2)`, the adjacent-channel Mean Squared Difference satisfies

    .. math::

        \\mathrm{MSD}_i = \\mathbb{E}\\big[(x_{i+1} - x_i)^2\\big]
                        \\approx \\overline{\\mathrm{MSD}} + S \\cdot (\\tau_{i+1} - \\tau_i),

    where the exact sensitivity slope :math:`S` is computed directly from the
    observed block spectrum via Parseval's identity:

    .. math::

        S = \\left.\\frac{d}{d\\tau}\\mathbb{E}\\big[(x(t+T_s+\\tau) - x(t))^2\\big]\\right|_{\\tau=0}
          = \\int_0^{f_s/2} 4\\pi f \\sin\\!\\left(\\frac{2\\pi f}{f_s}\\right) P_x(f)\\,df > 0.

    Dividing the cumulative MSD residual by ``S`` yields a direct quantitative
    timing-skew estimate in seconds without knowing the input frequencies or
    waveform, with dramatically lower finite-sample variance than MAD under
    multitone and wideband signals.

    Parameters
    ----------
    x : array_like, shape (N,)
        Interleaved time series with ``N >= 2 * M`` and ``N % M == 0``
        (preferably already offset- and gain-equalized).
    M : int
        Number of interleaved sub-ADCs (``M >= 2``).
    fs : float
        Aggregate sample rate in Hz (``fs > 0``).
    reference_channel : int, default 0
        Channel index held fixed at ``skew[ref] == 0.0``.

    Returns
    -------
    dict
        - ``skew`` : ndarray of shape ``(M,)``, dtype float64
          Estimated relative timing skew in seconds (``0.0`` at reference).
        - ``slope`` : float
          Estimated MSD sensitivity slope ``S`` (units: signal² / second).
        - ``msd`` : ndarray of shape ``(M,)``, dtype float64
          Adjacent-channel mean squared differences.
        - ``cumulative_residual`` : ndarray of shape ``(M,)``, dtype float64
          Cumulative MSD residual relative to ``reference_channel``.
        - ``observable`` : bool
          False if the signal lacks AC spectral slope (e.g., DC or pure Nyquist).

    Notes
    -----
    Post-sampling additive white noise contributes ``2 * fs * sigma_noise**2``
    to ``slope``, slightly attenuating single-shot estimates under low SNR; in
    closed-loop tracking (:class:`TIBackgroundCalibrator`) the loop still
    converges to zero residual skew.
    """
    arr, M_int, ref = _validate_interleaved_args(x, M, reference_channel, min_frames=2)
    fs_f = _validate_float(fs, "fs")
    if fs_f <= 0.0:
        raise ValueError(f"fs must be finite and positive, got {fs!r}")

    ch = deinterleave(arr, M_int)
    rows = np.vstack([ch[:, :-1], ch[0:1, 1:]])
    msd = np.mean(np.diff(rows, axis=0) ** 2, axis=1)

    msd_rot = np.roll(msd, -ref)
    mean_msd = float(np.mean(msd_rot))
    msd_cum = np.cumsum(msd_rot)
    residual_rot = np.zeros(M_int, dtype=float)
    residual_rot[1:] = msd_cum[:-1] - np.arange(1, M_int, dtype=float) * mean_msd

    residual = np.roll(residual_rot, ref)
    residual[ref] = 0.0

    # Exact Parseval spectral slope S = d/dtau E[(x(t+Ts+tau) - x(t))^2]|_{tau=0}
    n = arr.size
    xc = arr - float(np.mean(arr))
    var_x = float(np.mean(xc**2))
    X = np.fft.rfft(xc)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs_f)
    upper = X.size - 1 if (n % 2 == 0) else X.size
    if upper > 1:
        f_inner = freqs[1:upper]
        p_one_sided = 2.0 * (np.abs(X[1:upper]) ** 2) / (float(n) ** 2)
        slope = float(
            np.sum(4.0 * np.pi * f_inner * p_one_sided * np.sin(2.0 * np.pi * f_inner / fs_f))
        )
    else:
        slope = 0.0

    observable = (var_x > 0.0) and (slope > 1e-12 * fs_f * var_x)
    if observable:
        skew = residual / slope
        skew[ref] = 0.0
    else:
        skew = np.zeros(M_int, dtype=float)

    return {
        "skew": skew,
        "slope": slope,
        "msd": msd,
        "cumulative_residual": residual,
        "observable": bool(observable),
    }


class TIBackgroundCalibrator:
    """Block-causal closed-loop background calibrator for TI-ADC offset, gain, and skew.

    Tracks per-channel offset, gain, and timing skew relative to
    ``reference_channel`` using blind statistics on the calibrated stream:

    - **Offset**: aligns each sub-ADC sample mean to ``reference_channel``
      (preserving true signal DC).
    - **Gain**: aligns each sub-ADC AC standard deviation to
      ``reference_channel``.
    - **Timing skew**: either quantitative proportional-LMS driven by
      :func:`estimate_skew_msd` (``skew_estimator='msd'``, default — fast
      exponential convergence and low variance on wideband/multitone signals)
      or 1-bit sign-LMS driven by :func:`estimate_skew_direction_mad`
      (``skew_estimator='mad'`` — hardware VDL-style ±step steering).

    Parameter adaptation in :meth:`process` is **block-causal**: each incoming
    block is calibrated using the parameter estimates frozen at the start of
    that block, and the residual error on the calibrated block updates the
    estimates for the *next* block (no peeking at future blocks or self-fit
    leakage). Within each block, skew correction is **not** sample-by-sample
    causal:

    - ``skew_method='farrow'`` (default) uses a centered Lagrange FIR inside
      :func:`calibrate_foreground` (up to 3 passes, giving finite lookahead and
      boundary transient of ``3 * (n_taps // 2 + max(|round(skew * fs)|))``
      samples on each end with zero circular wrap-around; for the default
      ``max_skew_sec = 0.25 / fs`` this simplifies to ``3 * (n_taps // 2)``
      samples, which are trimmed before measuring update stats).
    - ``skew_method='fft'`` applies a block-periodic DFT phase rotation across
      the entire block (non-causal within the block with circular boundary
      coupling; best suited to coherent/periodic blocks or long captures with
      discarded edges).

    Parameters
    ----------
    M : int
        Number of interleaved sub-ADCs (``M >= 2``).
    fs : float
        Aggregate sample rate in Hz (``fs > 0``).
    calibrate_offset : bool, default True
        Enable background offset mismatch tracking.
    calibrate_gain : bool, default True
        Enable background gain mismatch tracking.
    calibrate_skew : bool, default True
        Enable background timing-skew tracking.
    offset_mu : float, default 0.25
        Offset adaptation step size in ``(0, 1]``.
    gain_mu : float, default 0.25
        Gain adaptation step size in ``(0, 1]``.
    skew_estimator : {'msd', 'mad'}, default 'msd'
        Blind timing-skew error estimator.
    skew_mu : float, default 0.25
        Proportional adaptation gain in ``(0, 1]`` when ``skew_estimator='msd'``.
    skew_step_sec : float, default 20e-15
        Fixed timing-skew step size per update (seconds, ``>= 0``) when
        ``skew_estimator='mad'``.
    skew_method : {'farrow', 'fft'}, default 'farrow'
        Fractional-delay filter used by :func:`calibrate_foreground`.
    n_taps : int, default 9
        Lagrange tap count when ``skew_method == 'farrow'`` (odd integer ``>= 3``).
    reference_channel : int, default 0
        Channel index held fixed at ``offset=0, gain=1, skew=0``.
    min_signal_std : float, default 1e-9
        Minimum reference-channel standard deviation required to update gain
        and skew estimates (blocks below this threshold hold gain/skew).
    max_skew_sec : float, optional
        Symmetric clamp on estimated skew magnitude (seconds). Defaults to
        ``0.25 / fs`` (one quarter aggregate sample period).
    """

    def __init__(
        self,
        M: int,
        fs: float,
        *,
        calibrate_offset: bool = True,
        calibrate_gain: bool = True,
        calibrate_skew: bool = True,
        offset_mu: float = 0.25,
        gain_mu: float = 0.25,
        skew_estimator: str = "msd",
        skew_mu: float = 0.25,
        skew_step_sec: float = 20e-15,
        skew_method: str = "farrow",
        n_taps: int = 9,
        reference_channel: int = 0,
        min_signal_std: float = 1e-9,
        max_skew_sec: float | None = None,
    ) -> None:
        if not isinstance(M, (int, np.integer)) or isinstance(M, bool) or M < 2:
            raise ValueError(f"M must be an integer >= 2, got {M!r}")
        fs_f = _validate_float(fs, "fs")
        if fs_f <= 0.0:
            raise ValueError(f"fs must be finite and positive, got {fs!r}")
        offset_mu_f = _validate_float(offset_mu, "offset_mu")
        if not (0.0 < offset_mu_f <= 1.0):
            raise ValueError(f"offset_mu must lie in (0, 1], got {offset_mu!r}")
        gain_mu_f = _validate_float(gain_mu, "gain_mu")
        if not (0.0 < gain_mu_f <= 1.0):
            raise ValueError(f"gain_mu must lie in (0, 1], got {gain_mu!r}")
        if skew_estimator not in ("msd", "mad"):
            raise ValueError(f"skew_estimator must be 'msd' or 'mad', got {skew_estimator!r}")
        skew_mu_f = _validate_float(skew_mu, "skew_mu")
        if not (0.0 < skew_mu_f <= 1.0):
            raise ValueError(f"skew_mu must lie in (0, 1], got {skew_mu!r}")
        skew_step_f = _validate_float(skew_step_sec, "skew_step_sec")
        if skew_step_f < 0.0:
            raise ValueError(f"skew_step_sec must be finite and >= 0, got {skew_step_sec!r}")
        if skew_method not in ("farrow", "fft"):
            raise ValueError(f"skew_method must be 'farrow' or 'fft', got {skew_method!r}")
        min_taps = 3 if skew_method == "farrow" else 1
        if (
            not isinstance(n_taps, (int, np.integer))
            or isinstance(n_taps, bool)
            or n_taps < min_taps
            or n_taps % 2 == 0
        ):
            raise ValueError(
                f"n_taps must be an odd integer >= {min_taps} for skew_method={skew_method!r}, "
                f"got {n_taps!r}"
            )
        if (
            not isinstance(reference_channel, (int, np.integer))
            or isinstance(reference_channel, bool)
            or not (0 <= reference_channel < M)
        ):
            raise ValueError(
                f"reference_channel must be in [0, {M - 1}], got {reference_channel!r}"
            )
        min_std_f = _validate_float(min_signal_std, "min_signal_std")
        if min_std_f < 0.0:
            raise ValueError(f"min_signal_std must be finite and >= 0, got {min_signal_std!r}")

        self.M = int(M)
        self.fs = fs_f
        self.calibrate_offset = bool(calibrate_offset)
        self.calibrate_gain = bool(calibrate_gain)
        self.calibrate_skew = bool(calibrate_skew)
        self.offset_mu = offset_mu_f
        self.gain_mu = gain_mu_f
        self.skew_estimator = skew_estimator
        self.skew_mu = skew_mu_f
        self.skew_step_sec = skew_step_f
        self.skew_method = skew_method
        self.n_taps = int(n_taps)
        self.reference_channel = int(reference_channel)
        self.min_signal_std = min_std_f
        if max_skew_sec is None:
            self.max_skew_sec = 0.25 / self.fs
        else:
            max_skew_f = _validate_float(max_skew_sec, "max_skew_sec")
            if max_skew_f < 0.0:
                raise ValueError(f"max_skew_sec must be finite and >= 0, got {max_skew_sec!r}")
            self.max_skew_sec = max_skew_f

        self.reset()

    def reset(self) -> None:
        """Reset all mismatch estimates and counters to nominal identity."""
        self.offset_estimate = np.zeros(self.M, dtype=float)
        self.gain_estimate = np.ones(self.M, dtype=float)
        self.skew_estimate = np.zeros(self.M, dtype=float)
        self.updates = 0
        self.held_updates = 0

    @property
    def params(self) -> dict[str, np.ndarray]:
        """Current mismatch estimates in :func:`calibrate_foreground` format."""
        return {
            "offset": self.offset_estimate.copy(),
            "gain": self.gain_estimate.copy(),
            "skew": self.skew_estimate.copy(),
        }

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Apply current frozen offset, gain, and skew estimates to block ``x``."""
        arr, _, _ = _validate_interleaved_args(x, self.M, self.reference_channel, min_frames=1)
        return calibrate_foreground(
            arr,
            self.M,
            self.params,
            self.fs,
            skew_method=self.skew_method,
            n_taps=self.n_taps,
        )

    def _trim_farrow_edges(self, x_cal: np.ndarray) -> np.ndarray:
        """Trim 3-pass FIR boundary frames when measuring update statistics under Farrow."""
        if self.skew_method != "farrow":
            return x_cal
        # calibrate_foreground performs up to 3 Farrow passes, spreading edge transients
        # across 3 * (n_taps // 2) samples on each end. Round up to whole M-sample frames
        # so channel alignment (n % M) stays exact.
        min_samples = 3 * (self.n_taps // 2) + 1
        pad_frames = (min_samples + self.M - 1) // self.M
        pad = pad_frames * self.M
        if x_cal.size >= 2 * pad + 2 * self.M:
            return x_cal[pad:-pad]
        return x_cal

    def _update_from_calibrated(self, x_cal: np.ndarray) -> dict:
        ref = self.reference_channel
        x_stat = self._trim_farrow_edges(x_cal)
        ch_cal = deinterleave(x_stat, self.M)
        means = np.mean(ch_cal, axis=1)
        stds = np.std(ch_cal, axis=1)

        if self.calibrate_offset:
            delta_offset = self.offset_mu * self.gain_estimate * (means - means[ref])
            self.offset_estimate = self.offset_estimate + delta_offset
            self.offset_estimate[ref] = 0.0

        skew_delta = np.zeros(self.M, dtype=float)
        skew_sign = np.zeros(self.M, dtype=np.int8)
        held = False
        if self.calibrate_gain or self.calibrate_skew:
            if not np.isfinite(stds[ref]) or stds[ref] <= self.min_signal_std:
                held = True
                self.held_updates += 1
            else:
                if self.calibrate_gain:
                    ratio = stds / stds[ref]
                    factor = np.clip(1.0 + self.gain_mu * (ratio - 1.0), 0.5, 2.0)
                    self.gain_estimate = np.clip(self.gain_estimate * factor, 1e-3, 1e3)
                    self.gain_estimate[ref] = 1.0
                if self.calibrate_skew:
                    if self.skew_estimator == "msd":
                        msd_info = estimate_skew_msd(
                            x_stat, self.M, self.fs, reference_channel=ref
                        )
                        if msd_info["observable"]:
                            raw_err = np.clip(
                                msd_info["skew"], -self.max_skew_sec, self.max_skew_sec
                            )
                            skew_delta = self.skew_mu * raw_err
                            skew_sign = np.sign(raw_err).astype(np.int8)
                            self.skew_estimate = np.clip(
                                self.skew_estimate + skew_delta,
                                -self.max_skew_sec,
                                self.max_skew_sec,
                            )
                            self.skew_estimate[ref] = 0.0
                        else:
                            held = True
                            self.held_updates += 1
                    elif self.skew_step_sec > 0.0:
                        mad_info = estimate_skew_direction_mad(
                            x_stat, self.M, reference_channel=ref
                        )
                        skew_sign = mad_info["skew_sign"]
                        skew_delta = self.skew_step_sec * skew_sign.astype(float)
                        self.skew_estimate = np.clip(
                            self.skew_estimate + skew_delta,
                            -self.max_skew_sec,
                            self.max_skew_sec,
                        )
                        self.skew_estimate[ref] = 0.0

        self.updates += 1
        return {
            "offset": self.offset_estimate.copy(),
            "gain": self.gain_estimate.copy(),
            "skew": self.skew_estimate.copy(),
            "skew_delta": skew_delta,
            "skew_sign": skew_sign,
            "held": held,
        }

    def update(self, x: np.ndarray) -> dict:
        """Update estimates from raw interleaved block ``x`` (``len(x) >= 2 * M``)."""
        arr, _, _ = _validate_interleaved_args(x, self.M, self.reference_channel, min_frames=2)
        x_cal = self.apply(arr)
        return self._update_from_calibrated(x_cal)

    def process(self, x: np.ndarray) -> dict:
        """Calibrate block ``x`` with frozen estimates, then update for the next block.

        Parameter adaptation is block-causal (``x`` is calibrated before the
        estimates are updated); see the class docstring for within-block
        lookahead (``'farrow'``) and block-circular (``'fft'``) filter semantics.
        """
        arr, _, _ = _validate_interleaved_args(x, self.M, self.reference_channel, min_frames=2)
        x_cal = self.apply(arr)
        state = self._update_from_calibrated(x_cal)
        return {
            "calibrated_signal": x_cal,
            **state,
        }
