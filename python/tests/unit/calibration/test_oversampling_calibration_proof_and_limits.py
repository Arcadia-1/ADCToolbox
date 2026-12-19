"""Correctness proofs, red-team regression fences, and documented limits for
oversampled sine weight calibration (``calibrate_weight_sine(..., osr=...)``).

Part A verifies mathematical correctness and robustness:
- Independent direct-form ``lfilter`` oracle agreement for configurable Kaiser
  stopband attenuation (``filter_stopband_db``) and independent FFT verification
  of actual stopband attenuation across dense OSR grids (including near-Nyquist
  ``1 < osr < 1.65``).
- Genuine 4th-order 8-bit delta-sigma modulator under a strong near-band-edge
  blocker (proving >25 dB held-out SNDR gain and >50x L2 weight-error reduction
  when increasing stopband attenuation beyond the default beta=8.6 FIR).
- Static pre-filtering cache equivalence and single-pass bit convolution across
  both ``force_search=True`` and ``freq=None`` (checking ``apply`` and
  ``apply_record``).
- Parseval-based post-filter in-band observability and bit-subspace projection:
  * MASH 2-0 stage-2 bits (OSR=64, 128) are NOT falsely dropped.
  * Purely out-of-band columns are cleanly zeroed and excluded by
    ``scale_calibration_output`` — both with known ``freq`` and ``freq=None``.
  * In-band collinear pairs are stabilized via bit-subspace projection with zero
    collateral truncation on multi-dataset low-amplitude captures or DWA modes.
  * Per-segment filtered DOF guard blocks fake high-SNR fits on tiny captures.
- Frequency-search & auto-frequency robustness:
  * Exact per-dataset gauge projection fixes basis-flip (0/72 phase failures)
    and multi-dataset amplitude-ratio convergence.
  * Multi-dataset ``[f_known, 0]`` placeholders never run OOB rejection on
    known-frequency captures.
  * Ideal/mismatched SARs have 0 false rejects, low-frequency ``1.5/N`` and
    ``0.5/N`` avoid DC-bin collapse, near-cutoff OOB tones ``1.001..1.10*fc``
    are rejected while ``0.999*fc`` passes, mixed-polarity/sub-radix/thermometer
    bits avoid 2x/3x harmonic locks, and 1-bit DSMs work end-to-end.

Part B explicitly tests and quantifies the physical and algorithmic boundaries:
- Single-tone frequency placement degradation across ``(0, fc)`` (mid-band
  harmonic/NTF interaction and band-edge roll-off) and multi-capture recovery.
- Exact rational-period in-band rank deficiency on noiseless periodic captures.
- Closed-loop in-band MMSE digital weights versus physical analog weights.
- FIR tap-count overhead and FIR-weighted ``inband_snr_db`` conservatism near
  the -6 dB filter cutoff compared with brickwall FFT SNDR.
"""

from math import comb
import warnings

import numpy as np
import pytest
from scipy.signal import lfilter

from adctoolbox.calibration import (
    calibrate_weight_sine,
    calibrate_weight_sine_lite,
    scale_calibration_output,
)
from adctoolbox.calibration._calibration_filter import _CalibrationFilter
from adctoolbox.models import sar_convert, sar_ideal_weights
from adctoolbox.spectrum import compute_spectrum


def _simulate_error_feedback_sar(
    inputs: np.ndarray,
    analog_weights: np.ndarray,
    order: int,
    *,
    comparator_noise_rms: float = 0.0,
    seed: int = 91,
) -> tuple[np.ndarray, int]:
    """Error-feedback noise-shaping SAR of arbitrary integer order (1..4)."""
    rng = np.random.default_rng(seed)
    inputs_2d = np.atleast_2d(inputs)
    squeeze = inputs.ndim == 1
    if squeeze:
        inputs_2d = inputs[:, None]
    coeffs = np.array(
        [((-1) ** k) * comb(order, k) for k in range(1, order + 1)],
        dtype=float,
    )
    n_samples, n_captures = inputs_2d.shape
    decisions = np.empty((n_samples, n_captures, len(analog_weights)), dtype=np.int8)
    e_hist = np.zeros((order, n_captures), dtype=float)
    lsb_half = analog_weights[-1] / 2.0
    overloads = 0
    for n in range(n_samples):
        v = inputs_2d[n] + coeffs @ e_hist
        overloads += int(np.count_nonzero((v < 0.0) | (v > 1.0)))
        d = sar_convert(
            v, analog_weights, comparator_noise_rms=comparator_noise_rms, rng=rng
        )
        decisions[n] = d
        q = d @ analog_weights + lsb_half
        e = q - v
        if order > 1:
            e_hist[1:] = e_hist[:-1]
        e_hist[0] = e
    return (decisions[:, 0, :] if squeeze else decisions), overloads


def _simulate_mash20_bits(
    inputs: np.ndarray, w1: np.ndarray, w2: np.ndarray
) -> np.ndarray:
    """MASH 2-0 delta-sigma: 2nd-order stage-1 + digitally shaped (1-z^-1)^2 stage-2."""
    n_samples = len(inputs)
    d1 = np.empty((n_samples, len(w1)), dtype=float)
    d2 = np.empty((n_samples, len(w2)), dtype=float)
    e1_1 = e1_2 = 0.0
    for n, s in enumerate(inputs):
        v1 = s - 2.0 * e1_1 + e1_2
        b1 = sar_convert(np.array([v1]), w1)[0]
        d1[n] = b1
        e1 = (b1 @ w1 + w1[-1] / 2.0) - v1
        v2 = np.clip(0.5 + e1 / w1[-1], 0.0, 1.0)
        d2[n] = sar_convert(np.array([v2]), w2)[0]
        e1_2, e1_1 = e1_1, e1
    d2_shaped = np.zeros_like(d2)
    d2_shaped[2:] = d2[2:] - 2.0 * d2[1:-1] + d2[:-2]
    return np.column_stack([d1[2:], d2_shaped[2:]])


def _quantize_weighted_sar(x: np.ndarray, n_bits: int, weights: np.ndarray | None = None) -> np.ndarray:
    w = 2.0 ** np.arange(n_bits - 1, -1, -1) if weights is None else np.asarray(weights, float)
    rem = np.clip((x + 1.0) * 0.5 * w.sum(), 0.0, w.sum())
    bits = np.zeros((len(x), n_bits), dtype=float)
    for i in range(n_bits):
        b = (rem >= w[i]).astype(float)
        bits[:, i] = b
        rem -= b * w[i]
    return bits


def _inband_sndr_db(
    signal: np.ndarray, osr: float, win_type: str = "hann", side_bin: int = 1
) -> float:
    return float(
        compute_spectrum(
            signal,
            fs=1,
            osr=osr,
            win_type=win_type,
            side_bin=side_bin,
            max_scale_range=(0, 1),
        )["metrics"]["sndr_dbc"]
    )


def _dwa_thermometer_bits(codes: np.ndarray, n_elements: int) -> np.ndarray:
    """Data Weighted Averaging (1st-order element-selection shaping)."""
    thermo = np.zeros((len(codes), n_elements), dtype=float)
    ptr = 0
    for n, code in enumerate(codes):
        c = int(code)
        for k in range(c):
            thermo[n, (ptr + k) % n_elements] = 1.0
        ptr = (ptr + c) % n_elements
    return thermo


# ======================================================================
# Part A: Correctness Proofs & Adversarial Red-Team Regression Fences
# ======================================================================


@pytest.mark.parametrize("stopband_db", [60.0, 120.0, 140.0, 160.0])
def test_configurable_stopband_matches_independent_direct_form_oracle(stopband_db):
    n_samples, osr = 4096, 8
    freq = 19 / n_samples
    w8 = sar_ideal_weights(8)
    bits = sar_convert(
        0.5 + 0.35 * np.sin(2 * np.pi * freq * np.arange(n_samples) + 1.15), w8
    )

    ff = _CalibrationFilter(osr, [n_samples], stopband_db=stopband_db)
    taps = ff.taps

    def direct_filter(values):
        return lfilter(taps, [1.0], values, axis=0)[len(taps) - 1 :]

    phase = 2 * np.pi * freq * np.arange(n_samples)
    design = np.column_stack([bits, np.ones(n_samples), np.sin(phase)])
    target = -np.cos(phase)
    coeff = np.linalg.lstsq(
        direct_filter(design), direct_filter(target), rcond=None
    )[0]
    expected = coeff[:8] / np.hypot(1.0, coeff[-1])
    expected *= np.sign(expected.sum())

    lite = calibrate_weight_sine_lite(
        bits, freq, osr=osr, filter_stopband_db=stopband_db
    )
    full = calibrate_weight_sine(
        bits, freq=freq, osr=osr, filter_stopband_db=stopband_db
    )

    np.testing.assert_allclose(lite, expected, rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(full["weight"], expected, rtol=1e-9, atol=1e-11)
    assert full["calibration_filter"]["requested_stopband_db"] == pytest.approx(stopband_db)
    assert full["calibration_filter"]["stopband_db"] >= stopband_db


@pytest.mark.parametrize("osr", [1.05, 1.2, 1.35, 1.51, 1.55, 1.6, 2.0, 16.0, 64.0])
@pytest.mark.parametrize("stopband_db", [40.0, 60.0, 120.0, 160.0])
def test_calibration_filter_independently_meets_requested_stopband_across_dense_osr(
    osr, stopband_db
):
    """Independently measure FFT response of taps (never trusting self-reported stopband_db)."""
    ff = _CalibrationFilter(osr, [65536], stopband_db=stopband_db)
    assert len(ff.taps) % 2 == 1
    n_fft = max(32768, 32 * len(ff.taps))
    mag = np.abs(np.fft.rfft(ff.taps, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft)
    actual_gain = float(np.max(mag[freqs >= ff.stopband_edge]))
    actual_db = -20.0 * np.log10(max(actual_gain, 1e-18))
    assert actual_db >= stopband_db - 0.1
    assert ff.stopband_db == pytest.approx(actual_db, abs=0.25)


def test_near_nyquist_default_filter_reports_honest_stopband_attenuation():
    """Near osr=1 (e.g. 1.05), default 33-tap FIR has ~7.6 dB at Nyquist and must report it honestly."""
    ff = _CalibrationFilter(1.05, [4096], stopband_db=None)
    assert ff.stopband_db == pytest.approx(7.60, abs=0.5)


@pytest.mark.parametrize("bad_sb", [20.0, 39.9, 200.1, -90.0, np.nan, np.inf, True, "120"])
@pytest.mark.parametrize("lite", [False, True])
def test_invalid_filter_stopband_db_is_rejected(bad_sb, lite):
    bits = sar_convert(
        0.5 + 0.35 * np.sin(2 * np.pi * (19 / 2048) * np.arange(2048)),
        sar_ideal_weights(8),
    )
    fn = calibrate_weight_sine_lite if lite else calibrate_weight_sine
    with pytest.raises(ValueError, match="filter_stopband_db"):
        fn(bits, 19 / 2048, osr=8, filter_stopband_db=bad_sb)


@pytest.mark.parametrize("bad_osr", [True, False, "1", "8"])
@pytest.mark.parametrize("lite", [False, True])
def test_non_real_osr_types_are_rejected(bad_osr, lite):
    bits = sar_convert(
        0.5 + 0.35 * np.sin(2 * np.pi * (19 / 1024) * np.arange(1024)),
        sar_ideal_weights(8),
    )
    fn = calibrate_weight_sine_lite if lite else calibrate_weight_sine
    with pytest.raises(ValueError, match="osr"):
        fn(bits, 19 / 1024, osr=bad_osr)


@pytest.mark.parametrize("lite", [False, True])
def test_filter_stopband_db_requires_osr_gt_one(lite):
    bits = sar_convert(
        0.5 + 0.35 * np.sin(2 * np.pi * (19 / 1024) * np.arange(1024)),
        sar_ideal_weights(8),
    )
    fn = calibrate_weight_sine_lite if lite else calibrate_weight_sine
    with pytest.raises(ValueError, match="requires osr > 1"):
        fn(bits, 19 / 1024, osr=1, filter_stopband_db=120.0)


@pytest.mark.parametrize("lite", [False, True])
def test_nyquist_freq_half_is_rejected_at_osr_one(lite):
    """At freq=0.5, sin(2*pi*0.5*n)==0 identically, so sine-unity gauge would return all zeros."""
    bits = sar_convert(
        0.5 + 0.35 * np.sin(2 * np.pi * 0.25 * np.arange(1024)),
        sar_ideal_weights(8),
    )
    fn = calibrate_weight_sine_lite if lite else calibrate_weight_sine
    with pytest.raises(ValueError, match="freq"):
        fn(bits, 0.5, osr=1)


def test_deeper_stopband_recovers_fourth_order_dsm_under_near_band_edge_blocker():
    """On a genuine 4th-order 8-bit DSM (OSR=64) with a 1.50*fc blocker and
    0.5-LSB shaped quantizer dither (so held-out SNDR is insensitive to 1-ULP
    libm differences across platforms), default ~88 dB stopband loses >25 dB
    held-out SNDR while filter_stopband_db=140 recovers full held-out SNDR
    and reduces L2 weight error by >100x."""
    n_samples, burn, osr = 16384, 512, 64
    t = np.arange(n_samples + burn) - burn
    fc = 0.5 / osr
    f_train, f_test = 11 / n_samples, 17 / n_samples
    f_blocker = 1.50 * fc

    nominal = sar_ideal_weights(8)
    analog = nominal * np.array([1.02, 0.985, 1.03, 0.97, 1.04, 0.95, 1.05, 0.93])
    analog_ref = analog * nominal.sum() / analog.sum()

    x_train = (
        0.5
        + 0.01 * np.sin(2 * np.pi * f_train * t + 0.3)
        + 0.30 * np.sin(2 * np.pi * f_blocker * t + 0.7)
    )
    x_test = 0.5 + 0.25 * np.sin(2 * np.pi * f_test * t + 1.1)
    b_train, ov1 = _simulate_error_feedback_sar(
        x_train, analog, order=4, comparator_noise_rms=2e-3, seed=91
    )
    b_test, ov2 = _simulate_error_feedback_sar(
        x_test, analog, order=4, comparator_noise_rms=2e-3, seed=92
    )
    assert ov1 == 0 and ov2 == 0
    b_train, b_test = b_train[burn:], b_test[burn:]

    fit_default = calibrate_weight_sine(
        b_train, freq=f_train, nominal_weights=nominal, osr=osr
    )
    fit_deep = calibrate_weight_sine(
        b_train,
        freq=f_train,
        nominal_weights=nominal,
        osr=osr,
        filter_stopband_db=140.0,
    )
    w_default = scale_calibration_output(fit_default, target_weights=nominal)["weight"]
    w_deep = scale_calibration_output(fit_deep, target_weights=nominal)["weight"]

    sndr_default = _inband_sndr_db(
        b_test @ w_default, osr, win_type="blackmanharris", side_bin=3
    )
    sndr_deep = _inband_sndr_db(
        b_test @ w_deep, osr, win_type="blackmanharris", side_bin=3
    )
    sndr_ref = _inband_sndr_db(
        b_test @ analog_ref, osr, win_type="blackmanharris", side_bin=3
    )
    l2_default = float(np.linalg.norm(w_default - analog_ref))
    l2_deep = float(np.linalg.norm(w_deep - analog_ref))

    assert sndr_deep > sndr_default + 25.0
    assert sndr_deep >= sndr_ref - 6.0
    assert l2_deep < 0.01 * l2_default
    assert fit_deep["inband_snr_db"] > fit_default["inband_snr_db"] + 50.0


@pytest.mark.parametrize("mode", ["force_search", "auto"])
def test_static_prefiltering_cache_filters_bits_once_even_with_auto_freq(monkeypatch, mode):
    """Static bit columns must be FFT-convolved only once across both auto-frequency
    estimation and multi-iteration Gauss-Newton search (spying on apply_record)."""
    n_samples, osr, n_bits = 4096, 8, 8
    freq = 23.3 / n_samples
    w8 = sar_ideal_weights(n_bits)
    bits = sar_convert(
        0.5 + 0.4 * np.sin(2 * np.pi * freq * np.arange(n_samples) + 0.4), w8
    )

    record_widths = []
    orig_apply_record = _CalibrationFilter.apply_record

    def spy_apply_record(self, values):
        arr = np.asarray(values)
        record_widths.append(1 if arr.ndim == 1 else arr.shape[1])
        return orig_apply_record(self, values)

    monkeypatch.setattr(_CalibrationFilter, "apply_record", spy_apply_record)

    if mode == "force_search":
        res = calibrate_weight_sine(
            bits, freq=freq + 0.25 / n_samples, force_search=True, osr=osr
        )
    else:
        res = calibrate_weight_sine(bits, freq=None, osr=osr)

    assert record_widths.count(n_bits) == 1
    assert abs(res["refined_frequency"] - freq) * n_samples < 1e-3

    record_widths.clear()
    w_lite = calibrate_weight_sine_lite(bits, res["refined_frequency"], osr=osr)
    assert record_widths.count(n_bits) == 1
    np.testing.assert_allclose(w_lite, res["weight"], rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("osr", [64, 128])
def test_mash20_stage2_bits_are_not_falsely_dropped_by_observability_check(osr):
    """MASH 2-0 stage-2 bits have tiny total retention (~1e-5) because of (1-z^-1)^2
    shaping, yet >80% of their filtered energy is genuinely in-band and must be kept."""
    n_samples = 16384
    f_in = 11 / n_samples
    w1, w2 = sar_ideal_weights(3), sar_ideal_weights(4)
    x = 0.5 + 0.25 * np.sin(2 * np.pi * f_in * np.arange(n_samples + 2) + 0.3)
    bits_mash = _simulate_mash20_bits(x, w1, w2)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = calibrate_weight_sine(bits_mash, freq=f_in, osr=osr)
    w_lite = calibrate_weight_sine_lite(bits_mash, f_in, osr=osr)

    assert res["calibration_filter"]["inband_unobservable_bits"].size == 0
    assert res["calibration_filter"]["inband_rank_deficient"] is False
    np.testing.assert_allclose(res["weight"], w_lite, rtol=1e-6, atol=1e-8)
    assert res["inband_snr_db"] > (108.0 if osr == 64 else 122.0)


@pytest.mark.parametrize("extra_kind", ["nyquist_clock", "oob_tone_035", "stopband_tone_2fc"])
@pytest.mark.parametrize("placement", ["end", "col0_auto_freq"])
def test_purely_out_of_band_column_is_zeroed_for_known_and_auto_freq(extra_kind, placement):
    """Extra purely out-of-band columns are cleanly zeroed both with known freq and freq=None."""
    n_samples, burn, osr = 8192, 512, 16
    t = np.arange(n_samples + burn) - burn
    f_in = 23 / n_samples
    nominal = sar_ideal_weights(6)
    analog = nominal * np.array([1.03, 0.98, 1.04, 0.94, 1.08, 0.90])
    bits, ov = _simulate_error_feedback_sar(
        0.5 + 0.30 * np.sin(2 * np.pi * f_in * t + 0.3), analog, order=2
    )
    assert ov == 0
    bits = bits[burn:].astype(float)

    n = np.arange(n_samples)
    if extra_kind == "nyquist_clock":
        extra = np.where(n % 2 == 0, 1.0, -1.0)
    elif extra_kind == "oob_tone_035":
        extra = np.cos(2 * np.pi * 0.35 * n)
    else:
        extra = np.cos(2 * np.pi * (2.0 * 0.5 / osr) * n)

    ref = calibrate_weight_sine(bits, freq=f_in, nominal_weights=nominal, osr=osr)
    if placement == "end":
        augmented = np.column_stack([bits, extra])
        oob_idx = 6
        freq_arg = f_in
        target_aug = np.append(nominal, 0.5)
    else:
        augmented = np.column_stack([extra, bits])
        oob_idx = 0
        freq_arg = None
        target_aug = np.insert(nominal, 0, 0.5)

    with pytest.warns(UserWarning, match="negligible in-band AC energy"):
        res = calibrate_weight_sine(augmented, freq=freq_arg, osr=osr)

    assert res["weight"][oob_idx] == 0.0
    keep_mask = np.arange(7) != oob_idx
    np.testing.assert_allclose(res["weight"][keep_mask], ref["weight"], rtol=1e-4, atol=1e-6)
    np.testing.assert_array_equal(
        res["calibration_filter"]["inband_unobservable_bits"], [oob_idx]
    )
    assert res["calibration_filter"]["inband_rank_deficient"] is False

    scaled_aug = scale_calibration_output(res, target_weights=target_aug)
    scaled_ref = scale_calibration_output(ref, target_weights=nominal)
    np.testing.assert_allclose(scaled_aug["weight"][keep_mask], scaled_ref["weight"], rtol=1e-4)
    assert scaled_aug["weight"][oob_idx] == 0.0


def test_all_out_of_band_bit_matrix_raises_value_error():
    n_samples, osr = 4096, 16
    n = np.arange(n_samples)
    oob_bits = np.column_stack([
        np.where(n % 2 == 0, 1.0, 0.0),
        np.cos(2 * np.pi * 0.35 * n),
    ])
    with pytest.raises(ValueError, match="No bit columns retain recoverable in-band AC energy"):
        calibrate_weight_sine(oob_bits, freq=11 / n_samples, osr=osr)


def test_inband_collinear_columns_stabilized_without_collateral_multidataset_truncation():
    """Bit-subspace nullspace projection stabilizes collinear OOB-differing columns
    without truncating legitimate multi-dataset amplitude-ratio singular values."""
    n_samples = 8192
    t = np.arange(n_samples)
    w14 = 1.85 ** np.arange(13, -1, -1)
    f0, f1 = 17 / n_samples, 29 / n_samples
    b0 = _quantize_weighted_sar(0.003 * np.sin(2 * np.pi * f0 * t + 0.3), 14, weights=w14)
    b1 = _quantize_weighted_sar(0.95 * np.sin(2 * np.pi * f1 * t + 1.1), 14, weights=w14)
    oob = 0.5 * np.sin(2 * np.pi * 0.42 * t)
    b0_aug = np.column_stack([b0, b0[:, 13] + oob])
    b1_aug = np.column_stack([b1, b1[:, 13] + oob])

    clean = calibrate_weight_sine([b0, b1], freq=[f0, f1], osr=16)
    with pytest.warns(UserWarning, match="rank-deficient or near-collinear in-band"):
        aug = calibrate_weight_sine([b0_aug, b1_aug], freq=[f0, f1], osr=16)

    assert aug["calibration_filter"]["inband_rank_deficient"] is True
    np.testing.assert_allclose(aug["inband_snr_db"], clean["inband_snr_db"], atol=0.5)
    np.testing.assert_allclose(aug["weight"][:13], clean["weight"][:13], rtol=1e-2)
    assert aug["weight"][13] + aug["weight"][14] == pytest.approx(clean["weight"][13], rel=2e-2)


def test_dwa_thermometer_bits_remain_observable_even_at_shallow_stopband():
    """Genuine 3-bit NS-SAR with 7-element DWA stays observable and non-rank-deficient
    even at filter_stopband_db=40, and auto-locks without nominal_weights."""
    n_samples, burn, osr = 8192, 512, 16
    t = np.arange(n_samples + burn) - burn
    f_in = 23.3 / n_samples
    w3 = sar_ideal_weights(3)
    bits3, ov = _simulate_error_feedback_sar(
        0.5 + 0.30 * np.sin(2 * np.pi * f_in * t + 0.3), w3, order=2
    )
    assert ov == 0
    codes = (bits3[burn:] @ np.array([4, 2, 1])).astype(int)
    thermo = _dwa_thermometer_bits(codes, n_elements=7)

    res = calibrate_weight_sine(thermo, freq=None, osr=osr)
    res_shallow = calibrate_weight_sine(thermo, freq=f_in, osr=osr, filter_stopband_db=40.0)
    for r in (res, res_shallow):
        cf = r["calibration_filter"]
        assert cf["inband_unobservable_bits"].size == 0
        assert cf["inband_rank_deficient"] is False
        assert cf["inband_condition_number"] > 100.0
        assert r["inband_snr_db"] > 60.0
    assert abs(res["refined_frequency"] - f_in) * n_samples < 5e-3


def test_frequency_search_basis_flip_and_multidataset_amplitude_ratio_converge():
    """Exact per-dataset gauge projection eliminates basis-flip divergence across all
    phases and multi-dataset amplitude-ratio overshoots."""
    t = np.arange(1024)
    f_true = 0.0312
    for deg in range(0, 360, 15):
        b = _quantize_weighted_sar(0.8 * np.sin(2 * np.pi * f_true * t + np.deg2rad(deg)), 10)
        res = calibrate_weight_sine(b, freq=f_true - 0.4 / 1024, force_search=True, osr=4.0)
        assert abs(res["refined_frequency"] - f_true) * 1024 < 5e-3
        assert res["inband_snr_db"] > 60.0

    # Multi-dataset 300:1 amplitude ratio with initial frequency offset
    n = 8192
    t2 = np.arange(n)
    w14 = 1.85 ** np.arange(13, -1, -1)
    f0, f1 = 17 / n, 29 / n
    b0 = _quantize_weighted_sar(0.003 * np.sin(2 * np.pi * f0 * t2 + 0.3), 14, weights=w14)
    b1 = _quantize_weighted_sar(0.95 * np.sin(2 * np.pi * f1 * t2 + 1.1), 14, weights=w14)
    res_md = calibrate_weight_sine(
        [b0, b1], freq=[f0 + 1e-6, f1 + 1e-6], force_search=True, osr=16
    )
    np.testing.assert_allclose(res_md["refined_frequency"], [f0, f1], atol=1e-3 / n)
    assert res_md["inband_snr_db"][0] > 35.0
    assert res_md["inband_snr_db"][1] > 85.0


def test_multidataset_per_segment_dof_guard_blocks_underdetermined_noise_capture():
    """A short random-noise second capture with <=3 valid samples must raise ValueError
    rather than reporting a fake >200 dB inband_snr_db."""
    rng = np.random.default_rng(7)
    b_ok = _quantize_weighted_sar(0.8 * np.sin(2 * np.pi * (17 / 4096) * np.arange(4096) + 0.3), 8)
    b_short_noise = rng.integers(0, 2, size=(130, 8)).astype(float)  # osr=8 -> 2 valid samples
    with pytest.raises(ValueError, match="Too few samples remain after calibration filtering"):
        calibrate_weight_sine([b_ok, b_short_noise], freq=[17 / 4096, 17 / 4096], osr=8)


def test_multidataset_known_freq_capture_with_blocker_is_not_rejected_by_placeholder():
    """freq=[f_known, 0] must run auto-estimation/OOB guard ONLY on capture 1."""
    n_samples, burn, osr = 4096, 512, 16
    t = np.arange(n_samples + burn) - burn
    nom6 = sar_ideal_weights(6)
    f0, f1 = 19 / n_samples, 29 / n_samples
    x0 = (
        0.5
        + 0.01 * np.sin(2 * np.pi * f0 * t + 0.3)
        + 0.35 * np.sin(2 * np.pi * (1.65 * 0.5 / osr) * t + 0.7)
    )
    x1 = 0.5 + 0.25 * np.sin(2 * np.pi * f1 * t + 1.1)
    b0, _ = _simulate_error_feedback_sar(x0, nom6, order=2)
    b1, _ = _simulate_error_feedback_sar(x1, nom6, order=2)
    res = calibrate_weight_sine(
        [b0[burn:], b1[burn:]], freq=[f0, 0.0], osr=osr, filter_stopband_db=140.0
    )
    np.testing.assert_allclose(res["refined_frequency"], [f0, f1], atol=1e-2 / n_samples)
    assert res["inband_snr_db"][0] > 45.0
    assert res["inband_snr_db"][1] > 70.0


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("perm", [[5, 4, 3, 2, 1, 0], [3, 0, 5, 1, 4, 2]])
def test_oversampled_auto_frequency_is_invariant_to_bit_order_without_nominal_weights(order, perm):
    n_samples, burn, osr = 8192, 512, 16
    t = np.arange(n_samples + burn) - burn
    f_in = 23.3 / n_samples
    nominal = sar_ideal_weights(6)
    analog = nominal * np.array([1.03, 0.98, 1.04, 0.94, 1.08, 0.90])
    bits, ov = _simulate_error_feedback_sar(
        0.5 + 0.25 * np.sin(2 * np.pi * f_in * t + 0.3), analog, order=order
    )
    assert ov == 0
    bits = bits[burn:]

    known = calibrate_weight_sine(bits, freq=f_in, osr=osr)
    auto_perm = calibrate_weight_sine(bits[:, perm], freq=None, osr=osr)

    assert abs(auto_perm["refined_frequency"] - f_in) * n_samples < 1e-3
    np.testing.assert_allclose(auto_perm["weight"], known["weight"][perm], rtol=1e-4)


def test_auto_frequency_handles_mixed_polarity_subradix_thermometer_and_ideal_sars():
    """Verify zero false rejects on ideal SARs and exact fundamental lock (no 2x/3x
    harmonic lock) on mixed-polarity binary, sub-radix, and half-inverted thermometer."""
    t = np.arange(4096)

    # Ideal 0%-mismatch SARs that previously tripped SVD+lstsq OOB harmonic synthesis
    for n_bits, amp, freq in [(10, 0.55, 0.03128), (14, 0.80, 0.04)]:
        b = _quantize_weighted_sar(amp * np.sin(2 * np.pi * freq * t + 0.4), n_bits)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = calibrate_weight_sine(b, freq=None, osr=8)
        assert abs(r["refined_frequency"] - freq) * 4096 < 1e-2

    # Mixed-polarity radix-2 binary (bit 1 inverted)
    b_b1 = _quantize_weighted_sar(0.65 * np.sin(2 * np.pi * 0.015 * t + 0.3), 10)
    b_b1[:, 1] = 1.0 - b_b1[:, 1]
    r_b1 = calibrate_weight_sine(b_b1, freq=None, osr=8)
    assert r_b1["refined_frequency"] == pytest.approx(0.015, abs=1e-5)
    assert r_b1["inband_snr_db"] > 75.0

    # Sub-radix 1.6x with MSB inverted
    w_sub = 1.6 ** np.arange(11, -1, -1)
    b_sub = _quantize_weighted_sar(0.5 * np.sin(2 * np.pi * 0.018 * t + 0.3), 12, weights=w_sub)
    b_sub[:, 0] = 1.0 - b_sub[:, 0]
    r_sub = calibrate_weight_sine(b_sub, freq=None, osr=8)
    assert r_sub["refined_frequency"] == pytest.approx(0.018, abs=1e-5)

    # 14-element thermometer with top 7 bits inverted
    lvl = np.clip(np.round((0.85 * np.sin(2 * np.pi * 0.020 * t + 0.3) + 1.0) * 7.0), 0, 14)
    b_th = (lvl[:, None] > np.arange(14)[None, :]).astype(float)
    b_th[:, :7] = 1.0 - b_th[:, :7]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r_th = calibrate_weight_sine(b_th, freq=None, nominal_weights=np.ones(14), osr=8)
    assert r_th["refined_frequency"] == pytest.approx(0.020, abs=1e-5)


def test_low_frequency_tones_do_not_interpolate_into_dc_bin():
    """1.5/N and 0.5/N tones must converge cleanly instead of collapsing to f~0 or crashing."""
    b1024 = _quantize_weighted_sar(
        0.8 * np.sin(2 * np.pi * (1.5 / 1024) * np.arange(1024) + 0.3), 10
    )
    r_py = calibrate_weight_sine(b1024, freq=None, osr=8)
    assert abs(r_py["refined_frequency"] - 1.5 / 1024) * 1024 < 1e-2
    assert r_py["inband_snr_db"] > 60.0
    assert np.max(np.abs(r_py["weight"])) > 0.5

    b512 = _quantize_weighted_sar(
        0.8 * np.sin(2 * np.pi * (0.5 / 512) * np.arange(512) + 0.3), 10
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r_ml = calibrate_weight_sine(b512, freq=None, osr=8, frequency_policy="matlab")
    assert abs(r_ml["refined_frequency"] - 0.5 / 512) * 512 < 1e-2
    assert r_ml["inband_snr_db"] > 60.0


def test_near_cutoff_oob_tones_rejected_while_near_cutoff_inband_tone_accepted():
    """1.001..1.10*fc OOB tones must be rejected (not leak through Hann mainlobe),
    while 0.999*fc remains accepted."""
    for n_c, osr_c, mult in [(4096, 8, 1.001), (1024, 16, 1.01), (600, 32, 1.05), (600, 32, 1.10)]:
        fc = 0.5 / osr_c
        b = _quantize_weighted_sar(0.8 * np.sin(2 * np.pi * (mult * fc) * np.arange(n_c) + 0.3), 10)
        with pytest.raises(ValueError, match="outside the calibration band"):
            calibrate_weight_sine(b, freq=None, osr=osr_c)

    b_in = _quantize_weighted_sar(0.8 * np.sin(2 * np.pi * (0.999 * 0.0625) * np.arange(512) + 0.3), 10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r_in = calibrate_weight_sine(b_in, freq=None, osr=8)
    assert abs(r_in["refined_frequency"] - 0.999 * 0.0625) * 512 < 5e-2


def test_full_rank_weak_inband_tone_and_moderate_blocker_not_falsely_rejected():
    """Full-rank weak tone under 3rd-order broadband shaped noise (out/in > 10x) AND
    a 4x (+12 dB) OOB blocker on a thermometer ADC must both pass and lock accurately."""
    n_samples, burn, osr = 8192, 512, 16
    t = np.arange(n_samples + burn) - burn
    f_in = 23.3 / n_samples
    nom4 = sar_ideal_weights(4)
    ana4 = nom4 * np.array([1.02, 0.98, 1.03, 0.96])
    bits, ov = _simulate_error_feedback_sar(
        0.56 + 0.001 * np.sin(2 * np.pi * f_in * t + 0.3),
        ana4,
        order=3,
        comparator_noise_rms=2e-3,
    )
    assert ov == 0
    bits = bits[burn:]

    sig = bits @ nom4
    mag = np.abs(np.fft.rfft((sig - sig.mean()) * np.hanning(n_samples)))
    freqs = np.fft.rfftfreq(n_samples)
    assert np.max(mag[freqs >= 0.5 / osr]) > 10.0 * np.max(mag[(freqs > 0) & (freqs < 0.5 / osr)])

    res = calibrate_weight_sine(bits, freq=None, osr=osr)
    assert res["rank_patch"]["applied"] is False
    assert abs(res["refined_frequency"] - f_in) * n_samples < 1e-2
    assert res["inband_snr_db"] > 30.0

    # 4x (+12 dB) OOB blocker on 15-element thermometer (well below 20 dB OOB threshold)
    t4 = np.arange(4096)
    f17 = 17 / 4096
    x_4x = 0.19 * np.sin(2 * np.pi * f17 * t4 + 0.3) + 0.76 * np.sin(2 * np.pi * 0.2731 * t4 + 0.7)
    lvl15 = np.clip(np.round((x_4x + 1.0) * 7.5), 0, 15)
    b15 = (lvl15[:, None] > np.arange(15)[None, :]).astype(float)
    r_4x = calibrate_weight_sine(b15, freq=None, osr=8)
    assert abs(r_4x["refined_frequency"] - f17) * 4096 < 1e-2


@pytest.mark.parametrize("tone_bin", [257.3, 513.0, 900.4, 2000.0])
@pytest.mark.parametrize("perm", [None, [7, 6, 5, 4, 3, 2, 1, 0], [5, 0, 7, 2, 4, 1, 6, 3]])
def test_out_of_band_tone_rejected_regardless_of_bit_order(tone_bin, perm):
    n_samples = 8192
    w8 = sar_ideal_weights(8)
    bits = sar_convert(
        0.5 + 0.45 * np.sin(2 * np.pi * (tone_bin / n_samples) * np.arange(n_samples) + 0.3),
        w8,
    )
    if perm is not None:
        bits = bits[:, perm]
    with pytest.raises(ValueError, match="outside the calibration band"):
        calibrate_weight_sine(bits, freq=None, osr=16)


def test_noise_shaped_oob_tone_rejected_by_python_policy():
    """3-bit 2nd-order NS-SAR driven by an OOB tone must be rejected under python policy."""
    w3 = sar_ideal_weights(3)
    b3, _ = _simulate_error_feedback_sar(
        0.5 + 0.15 * np.sin(2 * np.pi * 0.35 * np.arange(4096 + 512) + 0.37),
        w3,
        order=2,
    )
    with pytest.raises(ValueError, match="outside the calibration band"):
        calibrate_weight_sine(b3[512:], freq=None, osr=8)


def test_one_bit_dsm_and_post_search_harmonic_warning_and_scale_null_safety():
    """Verify 1-bit DSM (N x 1), post-search harmonic cutoff warning, and null-safe scaling."""
    # 1-bit 1st-order DSM
    n_samples, osr = 4096, 16
    f_in = 11 / n_samples
    x = 0.5 + 0.25 * np.sin(2 * np.pi * f_in * np.arange(n_samples) + 0.3)
    b1 = np.zeros((n_samples, 1), dtype=float)
    err = 0.0
    for n, s in enumerate(x):
        v = s - err
        q = 1.0 if v >= 0.5 else 0.0
        b1[n, 0] = q
        err = q - v
    r1 = calibrate_weight_sine(b1, freq=None, osr=osr)
    assert r1["weight"].shape == (1,)
    assert abs(r1["refined_frequency"] - f_in) * n_samples < 5e-2
    assert r1["inband_snr_db"] > 30.0

    # Harmonic crossing cutoff/2 mid-search must emit warning after refinement
    fc = 0.5 / 8
    f_true = fc / 2.0 + 3e-5
    f_init = fc / 2.0 - 1e-4
    t = np.arange(4096)
    x_h2 = 0.7 * np.sin(2 * np.pi * f_true * t + 0.3) + 0.1 * np.sin(4 * np.pi * f_true * t + 0.7)
    b_h2 = _quantize_weighted_sar(x_h2, 10)
    with pytest.warns(UserWarning, match="stopband"):
        r_h2 = calibrate_weight_sine(
            b_h2, freq=f_init, force_search=True, harmonic_order=2, osr=8
        )
    assert 2.0 * r_h2["refined_frequency"] >= fc

    # scale_calibration_output tolerates rank_patch=None / calibration_filter=None
    res_null = {**r1, "rank_patch": None, "calibration_filter": None}
    scaled = scale_calibration_output(res_null, target_weights=[1.0])
    assert scaled["weight"][0] == pytest.approx(1.0)


def test_multidataset_unequal_lengths_amplitudes_and_phases_accuracy():
    lengths = [1024, 8192]
    freqs = [3 / 1024, 23 / 8192]  # Deep in-band (~0.09*fc) for osr=16
    amps = [0.22, 0.32]
    phases = [0.2, 1.35]
    dcs = [0.46, 0.54]
    w6 = sar_ideal_weights(6)
    analog = w6 * np.array([1.03, 0.98, 1.02, 0.97, 1.04, 0.95])
    analog_ref = analog * w6.sum() / analog.sum()
    burn = 512
    bits = []
    for n, f, a, p, dc in zip(lengths, freqs, amps, phases, dcs):
        t = np.arange(n + burn) - burn
        dec, ov = _simulate_error_feedback_sar(
            dc + a * np.sin(2 * np.pi * f * t + p), analog, order=2
        )
        assert ov == 0
        bits.append(dec[burn:])
    res = calibrate_weight_sine(bits, freq=freqs, osr=16)
    cf = res["calibration_filter"]
    assert 0.05 < cf["inband_min_retention_ratio"] <= 1.01
    assert cf["inband_rank_deficient"] is False
    w_est = scale_calibration_output(res, target_weights=w6)["weight"]
    np.testing.assert_allclose(w_est, analog_ref, rtol=1e-2)
    assert min(res["inband_snr_db"]) > 65.0


# ======================================================================
# Round-2 Adversarial Regression Fences
# ======================================================================


def test_round2_oob_guard_rejects_near_cutoff_and_rational_scrambled_tones():
    """Round-2 #1: non-integer N*fc near-cutoff OOB tone (1.005*fc at N=600, osr=32)
    and rational/scrambled pure OOB tones (including cases whose MSBs fall into
    unobservable_cols) must all be rejected rather than slipping through."""
    w10 = sar_ideal_weights(10)

    # (a) Non-integer N*fc = 9.375 -> discrete bin 9 < fc, Hann-interpolated > fc.
    b_edge = sar_convert(
        0.5 + 0.4 * np.sin(2 * np.pi * (1.005 * 0.5 / 32) * np.arange(600)), w10
    )
    with pytest.raises(ValueError, match="outside the calibration band"):
        calibrate_weight_sine(b_edge, freq=None, osr=32)

    # (b) Rational & far-OOB tones across normal, reversed, and alt-inverted layouts.
    t1024 = np.arange(1024)
    for f_oob in (
        0.09373743718592965,   # ~3/32 (1.5*fc)
        2.5 * 0.5 / 8,         # 2.5*fc
        0.22225502512562814,   # ~2/9 (3.56*fc)
        0.3636243718592965,    # ~4/11 (5.82*fc, drops MSBs [0, 1] into unobs)
        0.46429648241206034,   # ~13/28 (7.43*fc)
        0.4857160804020101,    # ~17/35 (7.77*fc)
    ):
        b_base = sar_convert(0.5 + 0.4 * np.sin(2 * np.pi * f_oob * t1024 + 0.37), w10)
        b_rev = b_base[:, ::-1]
        b_alt = np.column_stack(
            [1 - b_base[:, i] if i % 2 else b_base[:, i] for i in range(10)]
        )
        for b_var in (b_base, b_rev, b_alt):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with pytest.raises(ValueError, match="outside the calibration band"):
                    calibrate_weight_sine(b_var, freq=None, osr=8)


def test_round2_centered_derivative_eliminates_phase_rotation_singularity():
    """Round-2 #2: centered derivative time grid + per-dataset gauge scale eliminates
    the inv_alpha phase-rotation singularity at ±0.65..0.70 bins (osr=1 and osr>1,
    lr=0.5 and lr=1.0) and extreme 950:1 multi-dataset amplitude ratios."""
    n_samples = 1024
    t = np.arange(n_samples)
    f_true = 0.0312
    w10 = sar_ideal_weights(10)

    for osr in (1.0, 4.0):
        for df_bins in (-0.70, +0.70):
            for deg in range(0, 360, 15):
                b = sar_convert(
                    0.5 + 0.4 * np.sin(2 * np.pi * f_true * t + np.deg2rad(deg)), w10
                )
                res = calibrate_weight_sine(
                    b, freq=f_true + df_bins / n_samples, osr=osr, force_search=True
                )
                assert abs(res["refined_frequency"] - f_true) * n_samples < 0.05

    # Full learning_rate=1.0 at +0.55 bin offset under osr=4
    for deg in range(0, 360, 30):
        b = sar_convert(
            0.5 + 0.4 * np.sin(2 * np.pi * f_true * t + np.deg2rad(deg)), w10
        )
        res = calibrate_weight_sine(
            b,
            freq=f_true + 0.55 / n_samples,
            osr=4.0,
            force_search=True,
            learning_rate=1.0,
        )
        assert abs(res["refined_frequency"] - f_true) * n_samples < 0.05

    # Extreme 950:1 amplitude ratio multi-dataset convergence without DC collapse
    n2 = 2048
    t2 = np.arange(n2)
    f0, f1 = 17 / n2, 29 / n2
    w14 = 1.85 ** np.arange(13, -1, -1)
    w14 = w14 / np.sum(w14)
    b0 = sar_convert(0.5 + 0.0005 * np.sin(2 * np.pi * f0 * t2 + 0.3), w14)
    b1 = sar_convert(0.5 + 0.475 * np.sin(2 * np.pi * f1 * t2 + 1.1), w14)
    for d0, d1 in ((0.0, 0.6), (0.4, 0.4), (-0.4, 0.4)):
        res = calibrate_weight_sine(
            [b0, b1], freq=[f0 + d0 / n2, f1 + d1 / n2], osr=1.0, force_search=True
        )
        err = np.abs(res["refined_frequency"] - np.array([f0, f1])) * n2
        assert np.max(err) < 0.05
        assert res["snr_db"][1] > 70.0


def test_round2_all_stopband_directions_raise_instead_of_unprojected_solve():
    """Round-2 #3: when observable_cols is non-empty yet every singular direction
    lies in the stopband (rank_deficient=True, bit_projection=None), raise
    ValueError instead of silently solving unprojected."""
    osr, n = 16, 4096
    fc = 0.5 / osr
    t = np.arange(n)
    ff = _CalibrationFilter(osr, [n])
    tol = ff.stopband_floor_tol
    f_hi = g_hi = None
    for f_try in np.linspace(1.25 * fc, 1.50 * fc, 300):
        s = np.cos(2 * np.pi * f_try * t)
        g = np.linalg.norm(ff.apply(s)) / np.linalg.norm(s) * np.sqrt(n / ff.valid_lengths[0])
        if 1.95 * tol < g < 2.05 * tol:
            f_hi, g_hi = f_try, g
            break
    assert f_hi is not None
    d_sh, d_df = np.cos(2 * np.pi * 0.43 * t), np.sin(2 * np.pi * 0.43 * t)
    o1, o2 = np.cos(2 * np.pi * f_hi * t), np.sin(2 * np.pi * f_hi * t)
    s_in = np.cos(2 * np.pi * (11 / n) * t)
    a0_1, a0_2, a0_in = 0.72 * tol / g_hi, 0.53 * tol / g_hi, 0.042 * tol
    a1_1, a1_2 = 0.735 * tol / g_hi, -0.705 * tol / g_hi
    r0 = np.sqrt(1.0 - a0_1**2 - a0_2**2 - a0_in**2)
    r1 = np.sqrt(1.0 - a1_1**2 - a1_2**2)
    c_sh, c_df = np.sqrt(0.61), np.sqrt(0.39)
    mat = np.column_stack([
        r0 * (c_sh * d_sh + c_df * d_df) + a0_1 * o1 + a0_2 * o2 + a0_in * s_in,
        r1 * (c_sh * d_sh - c_df * d_df) + a1_1 * o1 + a1_2 * o2,
    ])
    info = ff.analyze_inband_conditioning(mat, ff.apply(mat))
    assert info["observable_cols"].size == 2
    assert info["rank_deficient"] is True
    assert info["bit_projection"] is None
    with pytest.raises(ValueError, match="recoverable in-band AC energy"):
        calibrate_weight_sine(mat, freq=11 / n, osr=osr)


def test_round2_moderate_blocker_and_near_edge_alt_inv_auto_freq():
    """Round-2 #4: 3x and 7x OOB blockers (<10x threshold) and valid 0.999*fc tones
    on reversed and mixed-polarity SARs must succeed cleanly with freq=None."""
    w10 = sar_ideal_weights(10)
    t4 = np.arange(4096)
    f_in = 17.3 / 4096
    for mult, amp_b in ((3.0, 0.225), (7.0, 0.35)):
        x = (
            0.5
            + (amp_b / mult) * np.sin(2 * np.pi * f_in * t4 + 0.3)
            + amp_b * np.sin(2 * np.pi * 0.2731 * t4 + 0.7)
        )
        b = sar_convert(x, w10)
        variants = (
            b[:, ::-1],
            np.column_stack([1 - b[:, i] if i % 2 else b[:, i] for i in range(10)]),
            np.column_stack([1 - b[:, i] if i < 2 else b[:, i] for i in range(10)]),
        )
        for b_var in variants:
            res = calibrate_weight_sine(b_var, freq=None, osr=8)
            assert abs(res["refined_frequency"] - f_in) * 4096 < 0.05
            assert res["inband_snr_db"] > 45.0

    # Valid 0.999*fc near-edge tones on alt-inverted SARs (exact Round-2 #4 grid
    # plus odd OSR=7).
    for osr_edge, n_edge in ((8, 1000), (8, 1024), (7, 1000)):
        f_near = 0.999 * (0.5 / osr_edge)
        for deg in (0, 45, 90):
            b = sar_convert(
                0.5
                + 0.4 * np.sin(2 * np.pi * f_near * np.arange(n_edge) + np.deg2rad(deg)),
                w10,
            )
            b_alt = np.column_stack(
                [1 - b[:, i] if i % 2 else b[:, i] for i in range(10)]
            )
            res = calibrate_weight_sine(b_alt, freq=None, osr=osr_edge)
            assert abs(res["refined_frequency"] - f_near) * n_edge < 0.25


def test_round2_mash20_shallow_stopband_preserves_stage2_bits():
    """Round-2 #5: MASH 2-0 at osr=128 with shallow filter_stopband_db=40.0 keeps
    all stage-2 bits (exact match to calibrate_weight_sine_lite)."""
    n_samples = 16384
    f_in = 11 / n_samples
    w1, w2 = sar_ideal_weights(3), sar_ideal_weights(4)
    x = 0.5 + 0.25 * np.sin(2 * np.pi * f_in * np.arange(n_samples + 2) + 0.3)
    bits_mash = _simulate_mash20_bits(x, w1, w2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = calibrate_weight_sine(
            bits_mash, freq=f_in, osr=128, filter_stopband_db=40.0
        )
    w_lite = calibrate_weight_sine_lite(
        bits_mash, f_in, osr=128, filter_stopband_db=40.0
    )
    assert res["calibration_filter"]["inband_unobservable_bits"].size == 0
    np.testing.assert_allclose(res["weight"], w_lite, rtol=1e-6, atol=1e-8)


def test_round2_dof_bypasses_and_short_valid_oob_column_and_type_validation():
    """Round-2 #6, #7, #9: block dataset-0 3-sample and mid-search harmonic DOF
    bypasses, catch pure OOB columns on short valid_len=44 captures, and raise
    uniform ValueError on non-numeric/infinite scalar inputs."""
    rng = np.random.default_rng(0)
    w8 = sar_ideal_weights(8)
    b_ok = sar_convert(
        0.5 + 0.4 * np.sin(2 * np.pi * (17 / 4096) * np.arange(4096)), w8
    )

    # #6a: dataset-0 with 3 valid samples (nuisance = 3) must raise
    b_rand3 = rng.integers(0, 2, (131, 8)).astype(float)
    with pytest.raises(ValueError, match="Too few samples remain"):
        calibrate_weight_sine([b_rand3, b_ok], freq=[17 / 4096, 17 / 4096], osr=8)

    # #6b: dataset-1 with 6 valid samples whose H2 activates mid-search must raise
    rng_6b = np.random.default_rng(0)
    b_s6 = sar_convert(
        np.clip(
            0.5
            + 0.4 * np.sin(2 * np.pi * (0.45 * 0.5 / 8) * np.arange(134))
            + 0.05 * rng_6b.standard_normal(134),
            0.0,
            1.0,
        ),
        w8,
    )
    with pytest.raises(ValueError, match="Too few samples remain"):
        calibrate_weight_sine(
            [b_ok, b_s6],
            freq=[19 / 4096, 0.501 * 0.5 / 8],
            force_search=True,
            harmonic_order=3,
            osr=8,
        )

    # #7: valid_len=44 at osr=16 (44*fc = 1.375 < 2.0) still detects pure OOB col
    t7 = np.arange(300)
    b_short = np.column_stack([
        sar_convert(0.5 + 0.4 * np.sin(2 * np.pi * (1 / 300) * t7), sar_ideal_weights(6)),
        np.cos(2 * np.pi * 0.35 * t7),
    ])
    with pytest.warns(UserWarning, match="negligible in-band AC energy"):
        r7 = calibrate_weight_sine(b_short, freq=1 / 300, osr=16)
    assert r7["calibration_filter"]["inband_unobservable_bits"].tolist() == [6]
    assert r7["weight"][-1] == 0.0

    # #9: uniform ValueError across bad scalar types and infinities
    b9 = sar_convert(0.5 + 0.4 * np.sin(2 * np.pi * (17 / 1024) * np.arange(1024)), w8)
    for bad_freq in ("0.01", [0.01], 0.01 + 0j, np.array([0.01]), True):
        with pytest.raises(ValueError):
            calibrate_weight_sine_lite(b9, bad_freq, osr=4)
    with pytest.raises(ValueError):
        calibrate_weight_sine(b9, freq=17 / 1024, harmonic_order=float("inf"))
    with pytest.raises(ValueError):
        calibrate_weight_sine(b9, freq=17 / 1024, max_iter=float("inf"))


# ======================================================================
# Round-3 Adversarial Regression Fences
# ======================================================================


def test_round3_span_refinement_monotonic_and_no_passband_saturation_halving():
    """Round-3 #1 & #7: monotonic 7-point local bracket never escapes an already-exact
    valley on ideal SARs, and Slepian-Pollak passband dimension capping + u_raw
    verification prevents false halving/thirding when M >= N_valid / OSR."""
    # Round-3 #1: previously 23/140 ideal SARs escaped their exact peak
    for n_bits, osr, n_samples, f_true in (
        (12, 8, 512, 0.02625),
        (14, 16, 512, 0.013),
        (12, 8, 512, 0.015132),
        (12, 16, 512, 0.020230),
        (12, 16, 512, 0.021497),
        (12, 32, 1024, 0.001883),
    ):
        b = sar_convert(
            0.5 + 0.4 * np.sin(2 * np.pi * f_true * np.arange(n_samples) + 0.3),
            sar_ideal_weights(n_bits),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = calibrate_weight_sine(b, freq=None, osr=osr)
        assert abs(res["refined_frequency"] - f_true) * n_samples < 0.05

    # Round-3 #7: passband saturation (M >= N_valid / OSR) must not halve/third
    for n_bits, osr, n_samples, f_true in (
        (16, 16, 400, 0.013),
        (12, 16, 400, 0.013),
        (12, 64, 2048, 0.00328),
        (16, 64, 2048, 0.00328),
    ):
        b = sar_convert(
            0.5 + 0.4 * np.sin(2 * np.pi * f_true * np.arange(n_samples) + 0.3),
            sar_ideal_weights(n_bits),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = calibrate_weight_sine(b, freq=None, osr=osr)
        assert abs(res["refined_frequency"] - f_true) * n_samples < 0.05


def test_round3_oob_guard_closes_rational_dwa_short_and_staircase_bypasses():
    """Round-3 #2, #3, #4: reject scrambled rational 1.5*fc, 16-DWA DSM OOB tones,
    N=256 near-cutoff OOB tones, and staircase-locked 1.0005..1.002*fc OOB tones
    while accepting valid 0.998..0.9995*fc scrambled captures and in-band DWA."""
    w4 = sar_ideal_weights(4)
    w12 = sar_ideal_weights(12)

    # #2a: exact period-16 f_oob = 1.5*fc = 0.1875 across random perm+polarity
    b_rat = sar_convert(
        0.5 + 0.45 * np.sin(2 * np.pi * 0.1875 * np.arange(256) + 0.37), w12
    )
    for seed in (0, 6, 12):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(12)
        flips = rng.integers(0, 2, 12)
        b_scr = np.column_stack(
            [1 - b_rat[:, p] if fl else b_rat[:, p] for p, fl in zip(perm, flips)]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(ValueError, match="outside the calibration band"):
                calibrate_weight_sine(b_scr, freq=None, osr=4)

    # #2b: 2nd-order 16-element DWA DSM rejects pure OOB 2*fc and accepts in-band
    def _dsm2_16dwa(x_sig: np.ndarray) -> np.ndarray:
        n_s = len(x_sig)
        out = np.zeros((n_s, 16), dtype=float)
        s1 = s2 = 0.0
        ptr = 0
        for i in range(n_s):
            lvl = int(np.clip(np.round((s2 + 1.0) * 8.0), 0, 16))
            for k in range(lvl):
                out[i, (ptr + k) % 16] = 1.0
            ptr = (ptr + lvl) % 16
            q = lvl / 8.0 - 1.0
            s1 += x_sig[i] - q
            s2 += s1 - q
        return out

    b_dwa_oob = _dsm2_16dwa(
        0.5 * np.sin(2 * np.pi * (2.0 * 0.5 / 16) * np.arange(1024) + 0.2)
    )
    with pytest.raises(ValueError, match="outside the calibration band"):
        calibrate_weight_sine(b_dwa_oob, freq=None, osr=16)

    b_dwa_in = _dsm2_16dwa(
        0.5 * np.sin(2 * np.pi * (11 / 4096) * np.arange(4096) + 0.2)
    )
    res_dwa = calibrate_weight_sine(b_dwa_in, freq=None, osr=16)
    assert abs(res_dwa["refined_frequency"] - 11 / 4096) * 4096 < 0.05
    assert res_dwa["inband_snr_db"] > 60.0

    # #3a: N=256 near-cutoff OOB tones on reversed/alt_inv 12-bit SAR
    for mult in (1.005, 1.02, 1.05):
        b_s = sar_convert(
            0.5 + 0.45 * np.sin(2 * np.pi * (mult * 0.5 / 4) * np.arange(256)), w12
        )
        for bv in (
            b_s[:, ::-1],
            np.column_stack([1 - b_s[:, i] if i % 2 else b_s[:, i] for i in range(12)]),
        ):
            with pytest.raises(ValueError, match="outside the calibration band"):
                calibrate_weight_sine(bv, freq=None, osr=4)

    # #3b: valid 0.998..0.9995*fc on reversed/alt_inv/scrambled must NOT false-reject
    rng_3b = np.random.default_rng(42)
    perm_3b = rng_3b.permutation(12)
    for mult in (0.998, 0.9995):
        b_ok = sar_convert(
            0.5 + 0.45 * np.sin(2 * np.pi * (mult * 0.5 / 4) * np.arange(512) + 0.3),
            w12,
        )
        for bv in (
            b_ok[:, ::-1],
            np.column_stack([1 - b_ok[:, i] if i % 2 else b_ok[:, i] for i in range(12)]),
            b_ok[:, perm_3b],
        ):
            res_ok = calibrate_weight_sine(bv, freq=None, osr=4)
            assert abs(res_ok["refined_frequency"] - mult * 0.5 / 4) * 512 < 0.25

    # #4: staircase-lock OOB tones (1.0005..1.002*fc) must stay rejected
    for osr_s, n_s, w_s, mult_s in (
        (4, 256, w4, 1.001),
        (4, 512, w4, 1.0005),
        (8, 512, w4, 1.0005),
        (16, 512, w12, 1.002),
    ):
        b_st = sar_convert(
            0.5 + 0.45 * np.sin(2 * np.pi * (mult_s * 0.5 / osr_s) * np.arange(n_s)),
            w_s,
        )[:, ::-1]
        with pytest.raises(ValueError, match="outside the calibration band"):
            calibrate_weight_sine(b_st, freq=None, osr=osr_s)


def test_round3_short_oob_col_nullspace_eps_and_locked_gauss_newton_gauge():
    """Round-3 #5, #6, #8, #9b: short-capture Nyquist/2*fc OOB columns are dropped,
    machine-epsilon nullspace directions are projected (no 1e10 weight explosion),
    locking Gauss-Newton gauge fixes the H=3 period-3 limit cycle, and per-dataset
    relerr prevents 1e4:1 secondary datasets from freezing early."""
    w6 = sar_ideal_weights(6)
    w12 = sar_ideal_weights(12)
    w16 = sar_ideal_weights(16)

    # #5: short valid_len=36 capture with pure Nyquist or 2*fc OOB column
    t36 = np.arange(128 + 36)
    b6_36 = sar_convert(0.5 + 0.4 * np.sin(2 * np.pi * (3 / len(t36)) * t36), w6)
    for f_col in (0.49, 2.0 * 0.5 / 8):
        b_col = np.column_stack([b6_36, np.cos(2 * np.pi * f_col * t36 + 0.4)])
        with pytest.warns(UserWarning, match="negligible in-band AC energy"):
            r_col = calibrate_weight_sine(b_col, freq=3 / len(t36), osr=8)
        assert r_col["calibration_filter"]["inband_unobservable_bits"].tolist() == [6]
        assert r_col["weight"][-1] == 0.0

    # #6: machine-epsilon nullspace mode (cond ~ 1e15) must be projected cleanly
    t1k = np.arange(1024)
    b6 = sar_convert(0.5 + 0.4 * np.sin(2 * np.pi * 0.021 * t1k), w6)
    b_eps = np.column_stack([b6, b6[:, 0] + 1e-9 * np.cos(2 * np.pi * 0.37 * t1k)])
    with pytest.warns(UserWarning, match="rank-deficient or near-collinear in-band"):
        r_eps = calibrate_weight_sine(b_eps, freq=0.021, osr=8)
    assert r_eps["calibration_filter"]["inband_rank_deficient"] is True
    assert np.max(np.abs(r_eps["weight"])) < 10.0

    # #8: H=3 df=+0.50 period-3 limit cycle eliminated across all 12 phases
    for deg in range(0, 360, 30):
        b_h3 = sar_convert(
            0.5 + 0.4 * np.sin(2 * np.pi * 0.031234 * t1k + np.deg2rad(deg)), w12
        )
        r_h3 = calibrate_weight_sine(
            b_h3,
            freq=0.031234 + 0.50 / 1024,
            osr=4,
            harmonic_order=3,
            force_search=True,
            learning_rate=0.5,
        )
        assert abs(r_h3["refined_frequency"] - 0.031234) * 1024 < 0.05

    # #9b: 1e4:1 secondary-dataset stopping criterion converges tightly
    t2k = np.arange(2048)
    b_big = sar_convert(0.5 + 0.4 * np.sin(2 * np.pi * (17 / 2048) * t2k + 0.2), w16)
    b_sml = sar_convert(0.5 + 4e-5 * np.sin(2 * np.pi * (29 / 2048) * t2k + 0.9), w16)
    r_1e4 = calibrate_weight_sine(
        [b_big, b_sml],
        freq=[17 / 2048 + 0.3 / 2048, 29 / 2048 + 0.3 / 2048],
        osr=1.0,
        force_search=True,
    )
    err_1e4 = np.abs(r_1e4["refined_frequency"] - np.array([17 / 2048, 29 / 2048])) * 2048
    assert np.max(err_1e4) < 1e-2


# ======================================================================
# Part B: Documented Physical & Algorithmic Limitations
# ======================================================================


def test_limitation_single_tone_placement_midband_and_band_edge_degradation():
    """Physical boundary: on a 2nd-order NS-SAR (osr=16), single-tone training degrades
    significantly above ~fc/3 (both when H2/quantization harmonics sit in the upper
    passband where NTF rises and when mismatch harmonics exit into the stopband /
    fundamental enters the -6 dB roll-off); multi-capture training restores full SNDR."""
    n_samples, burn, osr = 8192, 512, 16
    t = np.arange(n_samples + burn) - burn
    fc = 0.5 / osr
    nominal = sar_ideal_weights(6)
    analog = nominal * np.array([1.03, 0.98, 1.04, 0.94, 1.08, 0.90])

    f_low = 23 / n_samples       # ~0.09 * fc (deep in-band)
    f_mid = 131 / n_samples      # ~0.51 * fc (H2 exits passband, strong mid-band NTF)
    f_edge = 239 / n_samples     # ~0.93 * fc (H2/H3 out-of-band + FIR roll-off)
    f_test = 31 / n_samples

    inputs = 0.5 + np.array([0.33, 0.33, 0.33, 0.28]) * np.sin(
        2 * np.pi * t[:, None] * np.array([f_low, f_mid, f_edge, f_test])
        + np.array([0.21, 0.4, 0.5, 1.3])
    )
    dec, ov = _simulate_error_feedback_sar(inputs, analog, order=2)
    assert ov == 0
    b_low, b_mid, b_edge, b_test = dec[burn:, 0], dec[burn:, 1], dec[burn:, 2], dec[burn:, 3]

    w_low = scale_calibration_output(
        calibrate_weight_sine(b_low, freq=f_low, nominal_weights=nominal, osr=osr),
        target_weights=nominal,
    )["weight"]
    w_mid = scale_calibration_output(
        calibrate_weight_sine(b_mid, freq=f_mid, nominal_weights=nominal, osr=osr),
        target_weights=nominal,
    )["weight"]
    w_edge = scale_calibration_output(
        calibrate_weight_sine(b_edge, freq=f_edge, nominal_weights=nominal, osr=osr),
        target_weights=nominal,
    )["weight"]
    w_joint = scale_calibration_output(
        calibrate_weight_sine(
            [b_edge, b_low], freq=[f_edge, f_low], nominal_weights=nominal, osr=osr
        ),
        target_weights=nominal,
    )["weight"]

    sndr_low = _inband_sndr_db(b_test @ w_low, osr)
    sndr_mid = _inband_sndr_db(b_test @ w_mid, osr)
    sndr_edge = _inband_sndr_db(b_test @ w_edge, osr)
    sndr_joint = _inband_sndr_db(b_test @ w_joint, osr)

    assert f_low < fc / 5.0
    assert sndr_low - sndr_mid > 6.0
    assert sndr_low - sndr_edge > 3.0
    assert sndr_joint >= sndr_low - 0.5


def test_limitation_short_rational_period_creates_exact_inband_rank_deficiency():
    """Physical boundary: a noiseless periodic tone f=1/100 at osr=16 (fc=0.03125)
    has only 3 harmonics (6 real Fourier modes) inside [0, fc], which cannot
    uniquely identify 8 bit weights; a coherent odd-bin tone restores full rank."""
    n_samples, osr = 4096, 16
    w8 = sar_ideal_weights(8)

    f_rational = 0.01
    b_rat = sar_convert(
        0.5 + 0.40 * np.sin(2 * np.pi * f_rational * np.arange(n_samples) + 0.3), w8
    )
    with pytest.warns(UserWarning, match="rank-deficient or near-collinear in-band"):
        res_rat = calibrate_weight_sine(b_rat, freq=f_rational, osr=osr)
    assert res_rat["calibration_filter"]["inband_rank_deficient"] is True

    f_coherent = 41 / n_samples
    b_coh = sar_convert(
        0.5 + 0.40 * np.sin(2 * np.pi * f_coherent * np.arange(n_samples) + 0.3), w8
    )
    res_coh = calibrate_weight_sine(b_coh, freq=f_coherent, osr=osr)
    assert res_coh["calibration_filter"]["inband_rank_deficient"] is False
    assert res_coh["calibration_filter"]["inband_condition_number"] < 50.0


def test_limitation_inband_mmse_weights_can_differ_slightly_from_physical_weights():
    """Semantic boundary: closed-loop in-band MMSE digital weights optimize in-band
    error rather than strictly recovering physical capacitor ratios."""
    n_samples, burn, osr = 8192, 512, 16
    t = np.arange(n_samples + burn) - burn
    nominal = sar_ideal_weights(6)
    analog = nominal * np.array([1.03, 0.98, 1.04, 0.94, 1.08, 0.90])
    analog_ref = analog * nominal.sum() / analog.sum()

    inputs = 0.5 + np.array([0.33, 0.28]) * np.sin(
        2 * np.pi * t[:, None] * np.array([23 / n_samples, 31 / n_samples])
        + np.array([0.21, 1.3])
    )
    dec, ov = _simulate_error_feedback_sar(inputs, analog, order=2)
    assert ov == 0
    b_train, b_test = dec[burn:, 0], dec[burn:, 1]

    w_fit = scale_calibration_output(
        calibrate_weight_sine(b_train, freq=23 / n_samples, nominal_weights=nominal, osr=osr),
        target_weights=nominal,
    )["weight"]
    sndr_fit = _inband_sndr_db(b_test @ w_fit, osr)
    sndr_analog = _inband_sndr_db(b_test @ analog_ref, osr)

    assert sndr_fit >= sndr_analog - 0.5
    lsb_rel_err = abs(w_fit[-1] - analog_ref[-1]) / analog_ref[-1]
    assert 5e-4 < lsb_rel_err < 2e-2


def test_limitation_deeper_stopband_increases_capture_length_and_rolloff_affects_metric():
    """Algorithmic trade-offs: deeper stopband needs longer captures, and FIR-weighted
    inband_snr_db is conservative near the -6 dB filter cutoff vs brickwall FFT SNDR."""
    osr = 16
    bits_short = sar_convert(
        0.5 + 0.4 * np.sin(2 * np.pi * (7 / 320) * np.arange(320) + 0.3),
        sar_ideal_weights(6),
    )
    res_default = calibrate_weight_sine(bits_short, freq=7 / 320, osr=osr)
    assert res_default["calibration_filter"]["numtaps"] == 257
    with pytest.raises(ValueError, match="filter_stopband_db"):
        calibrate_weight_sine(
            bits_short, freq=7 / 320, osr=osr, filter_stopband_db=140.0
        )

    n_samples = 8192
    f_edge = 253 / n_samples
    rng = np.random.default_rng(17)
    w8 = sar_ideal_weights(8)
    bits_edge = sar_convert(
        0.5 + 0.4 * np.sin(2 * np.pi * f_edge * np.arange(n_samples) + 0.3),
        w8,
        comparator_noise_rms=1e-3,
        rng=rng,
    )
    res_edge = calibrate_weight_sine(bits_edge, freq=f_edge, osr=osr)
    fft_sndr = _inband_sndr_db(
        scale_calibration_output(res_edge, target_weights=w8)["calibrated_signal"][0],
        osr,
    )
    assert fft_sndr - res_edge["inband_snr_db"] > 2.0


def test_limitation_weak_tone_1bit_dsm_idle_tones_require_explicit_freq():
    """Physical boundary (Round-2 #8): a weak-amplitude (-28 dBFS) 1st-order 1-bit
    delta-sigma modulator produces narrowband limit-cycle idle tones near Nyquist
    that are >20 dB stronger than the signal, triggering the OOB-tone guard under
    freq=None; supplying the known frequency calibrates cleanly."""
    n_samples, osr = 4096, 16
    f_in = 11 / n_samples
    x = 0.02 * np.sin(2 * np.pi * f_in * np.arange(n_samples))
    y = np.zeros(n_samples, dtype=float)
    state = 0.0
    for n in range(n_samples):
        q = 1.0 if state >= 0.0 else -1.0
        y[n] = 1.0 if q > 0.0 else 0.0
        state += x[n] - q
    bits = y[:, None]

    with pytest.raises(ValueError, match="outside the calibration band"):
        calibrate_weight_sine(bits, freq=None, osr=osr)

    res = calibrate_weight_sine(bits, freq=f_in, osr=osr)
    assert res["weight"].shape == (1,)
    # 1st-order 1-bit DSM at OSR=16 and -34 dBFS has ~1.4 dB physical SQNR.
    assert np.isfinite(res["inband_snr_db"]) and res["inband_snr_db"] > 0.0
