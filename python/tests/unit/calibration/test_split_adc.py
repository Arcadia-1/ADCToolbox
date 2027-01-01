"""Unit tests for Split-ADC blind background bit-weight calibration."""
import numpy as np
import pytest

import adctoolbox
from adctoolbox import (
    SplitADCCalibrator,
    analyze_spectrum,
    calibrate_weight_split_adc,
    find_coherent_frequency,
)
from adctoolbox.models import sar_apply_cap_mismatch, sar_convert, sar_ideal_weights


def _split_capture(vin, w_a, w_b, *, offset_split=0.02, noise_rms=0.0, rng=None):
    rng = np.random.default_rng(0) if rng is None else rng
    ba = sar_convert(vin + offset_split, w_a, quant_range=(-1.0, 1.0), sampling_noise_rms=noise_rms, rng=rng)
    bb = sar_convert(vin - offset_split, w_b, quant_range=(-1.0, 1.0), sampling_noise_rms=noise_rms, rng=rng)
    return ba, bb


def _wideband(n, rng):
    t = np.arange(n, dtype=float)
    freqs = rng.uniform(0.04, 0.43, size=5)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=5)
    sig = sum(0.15 * np.sin(2.0 * np.pi * f * t + p) for f, p in zip(freqs, phases))
    sig = sig + 0.08 * rng.standard_normal(n)
    return np.clip(sig, -0.9, 0.9)


def test_public_exports_present():
    for name in ("calibrate_weight_split_adc", "SplitADCCalibrator"):
        assert hasattr(adctoolbox, name)
        assert name in adctoolbox.__all__
        assert name in adctoolbox.calibration.__all__


def test_batch_split_adc_recovers_weights_and_relative_gain_from_wideband_input():
    w_nom = sar_ideal_weights(12, redundant_bit=3)
    rng = np.random.default_rng(21)
    w_a = sar_apply_cap_mismatch(w_nom, sigma=0.05, rng=rng)
    w_b = sar_apply_cap_mismatch(w_nom, sigma=0.05, rng=rng) * 1.012  # Explicit inter-channel gain error
    # Add prominent 1.5% MSB error so uncalibrated SNDR drops well below 12-bit ceiling
    w_a[0] *= 1.015
    w_b[0] *= 0.985

    vin_train = _wideband(24_000, rng)
    ba, bb = _split_capture(vin_train, w_a, w_b, offset_split=0.02, rng=rng)

    res = calibrate_weight_split_adc(ba, bb, w_nom, ridge=1e-10)
    assert not res["diagnostics"]["rank_deficient"]
    assert res["diagnostics"]["condition_number"] is not None

    # Exact 1-DOF joint full-scale gauge constraint must hold to machine precision
    joint_sum = 0.5 * (np.sum(res["weights_a"]) + np.sum(res["weights_b"]))
    assert joint_sum == pytest.approx(np.sum(w_nom), rel=1e-12)

    # Recovered weights must match true weights up to the single common scale factor gamma
    gamma = np.sum(w_nom) / (0.5 * (np.sum(w_a) + np.sum(w_b)))
    np.testing.assert_allclose(res["weights_a"], gamma * w_a, atol=4e-4)
    np.testing.assert_allclose(res["weights_b"], gamma * w_b, atol=4e-4)

    # Held-out sine evaluation must show dramatic SNDR & SFDR recovery
    fs = 100e6
    n_eval = 8192
    fin, _ = find_coherent_frequency(fs, 17.3e6, n_eval)
    vin_eval = 0.85 * np.sin(2.0 * np.pi * fin * np.arange(n_eval) / fs + 0.3)
    ba_e, bb_e = _split_capture(vin_eval, w_a, w_b, offset_split=0.02, rng=rng)
    y_raw = 0.5 * (ba_e.astype(float) @ w_nom + bb_e.astype(float) @ w_nom)
    y_cal = 0.5 * (ba_e.astype(float) @ res["weights_a"] + bb_e.astype(float) @ res["weights_b"] + res["offset_diff"])
    raw_spec = analyze_spectrum(y_raw, fs=fs, create_plot=False)
    cal_spec = analyze_spectrum(y_cal, fs=fs, create_plot=False)
    assert cal_spec["sndr_dbc"] > raw_spec["sndr_dbc"] + 18.0
    assert cal_spec["sfdr_dbc"] > raw_spec["sfdr_dbc"] + 25.0
    assert cal_spec["sndr_dbc"] > 74.0  # Hits 12-bit Split-SAR physical quantization ceiling (~75.8 dB)


def test_degenerate_identical_channels_pin_to_nominal_without_collapse():
    """If A and B produce identical bits, unobservable directions stay cleanly at nominal weights."""
    w_nom = sar_ideal_weights(10)
    rng = np.random.default_rng(3)
    vin = _wideband(2048, rng)
    ba = sar_convert(vin, w_nom, quant_range=(-1.0, 1.0))
    res = calibrate_weight_split_adc(ba, ba, w_nom, ridge=1e-10)
    assert res["diagnostics"]["rank_deficient"]
    np.testing.assert_allclose(res["weights_a"], w_nom, atol=1e-10)
    np.testing.assert_allclose(res["weights_b"], w_nom, atol=1e-10)
    assert res["offset_diff"] == pytest.approx(0.0, abs=1e-10)


@pytest.mark.parametrize("method", ["rls", "nlms"])
def test_split_adc_calibrator_causal_convergence_and_drift_tracking(method):
    w_nom = sar_ideal_weights(10, redundant_bit=2)
    rng = np.random.default_rng(44)
    w_a1 = sar_apply_cap_mismatch(w_nom, sigma=0.05, rng=rng)
    w_b = sar_apply_cap_mismatch(w_nom, sigma=0.05, rng=rng)
    w_a1[0] *= 1.05
    w_b[0] *= 0.96
    w_a2 = w_a1.copy()
    w_a2[0] *= 0.92  # Sharp mid-run MSB thermal drift step

    cal = SplitADCCalibrator(
        w_nom, method=method, forgetting_factor=0.78, mu=0.55, ridge=1e-10
    )

    # First call must be strictly causal (uses nominal weights before updating)
    ba0, bb0 = _split_capture(_wideband(1024, rng), w_a1, w_b, offset_split=0.025, rng=rng)
    first = cal.process(ba0, bb0)
    np.testing.assert_array_equal(first["weights_a"], w_nom)
    assert cal.updates == 1

    # Phase 1: converge on wideband input
    for _ in range(45):
        ba, bb = _split_capture(_wideband(1024, rng), w_a1, w_b, offset_split=0.025, rng=rng)
        cal.process(ba, bb)

    fs = 100e6
    n_eval = 4096
    fin, _ = find_coherent_frequency(fs, 21.1e6, n_eval)
    vin_eval = 0.85 * np.sin(2.0 * np.pi * fin * np.arange(n_eval) / fs + 0.5)

    ba_e1, bb_e1 = _split_capture(vin_eval, w_a1, w_b, offset_split=0.025, rng=rng)
    raw1 = analyze_spectrum(0.5 * (ba_e1 @ w_nom + bb_e1 @ w_nom), fs=fs, create_plot=False)["sndr_dbc"]
    cal1 = analyze_spectrum(cal.apply(ba_e1, bb_e1)["calibrated_signal"], fs=fs, create_plot=False)["sndr_dbc"]
    assert cal1 > raw1 + 12.0 and cal1 > 61.5
    # Phase 2: step drift on Channel A MSB -> re-converge
    drift_blocks = 70 if method == "rls" else 240
    for _ in range(drift_blocks):
        ba, bb = _split_capture(_wideband(1024, rng), w_a2, w_b, offset_split=0.025, rng=rng)
        cal.process(ba, bb)

    ba_e2, bb_e2 = _split_capture(vin_eval, w_a2, w_b, offset_split=0.025, rng=rng)
    raw2 = analyze_spectrum(0.5 * (ba_e2 @ w_nom + bb_e2 @ w_nom), fs=fs, create_plot=False)["sndr_dbc"]
    cal2 = analyze_spectrum(cal.apply(ba_e2, bb_e2)["calibrated_signal"], fs=fs, create_plot=False)["sndr_dbc"]
    assert cal2 > raw2 + 18.0 and cal2 > 60.0

    cal.reset()
    assert cal.updates == 0 and cal.samples_seen == 0
    np.testing.assert_array_equal(cal.weights_a, w_nom)


def test_split_adc_validation_errors():
    w = sar_ideal_weights(6)
    ba = np.zeros((16, 6))
    bb = np.zeros((16, 6))
    with pytest.raises(ValueError):
        calibrate_weight_split_adc(ba[:8], bb, w)
    with pytest.raises(ValueError):
        calibrate_weight_split_adc(ba[:, :5], bb, w)
    with pytest.raises(ValueError):
        calibrate_weight_split_adc(ba, bb, w, ridge=-1.0)
    with pytest.raises(ValueError):
        calibrate_weight_split_adc(ba, bb, w, ridge=True)
    with pytest.raises(ValueError):
        calibrate_weight_split_adc(ba, bb, w.reshape(2, 3))
    with pytest.raises(ValueError):
        SplitADCCalibrator(w, method="invalid")
    with pytest.raises(ValueError):
        SplitADCCalibrator(w, forgetting_factor=0.0)
    with pytest.raises(ValueError):
        SplitADCCalibrator(w, mu=2.0)
    with pytest.raises(ValueError):
        SplitADCCalibrator(w, mu=True)


def test_split_adc_ridge_zero_rank_deficient_and_nlms_stability_and_var_block_rls():
    # 1. ridge=0.0 on rank-deficient identical channels must NOT invert 1e-17 rounding noise
    w_nom = sar_ideal_weights(10)
    rng = np.random.default_rng(9)
    ba = sar_convert(np.clip(0.5 * rng.standard_normal(1066), -0.9, 0.9), w_nom, quant_range=(-1.0, 1.0))
    res = calibrate_weight_split_adc(ba, ba, w_nom, nominal_weights_b=w_nom * 1.01, ridge=0.0)
    assert res["diagnostics"]["rank_deficient"]
    assert np.all(res["weights_a"] > 0.0) and np.all(res["weights_b"] > 0.0)
    # Must match the exact mean weight vector (minimum-norm shift on c^T delta = 0)
    np.testing.assert_allclose(res["weights_a"], w_nom * 1.005, atol=1e-12)
    np.testing.assert_allclose(res["weights_b"], w_nom * 1.005, atol=1e-12)

    # 2. NLMS tangent projection must never sign-flip, collapse, or explode even at extreme mu
    cal_bi = SplitADCCalibrator([1.0, 1.0], method="nlms", mu=1.8, estimate_offset=False)
    cal_bi.update(np.array([[1.0, 1.0]]), np.array([[-1.0, -1.0]]))
    assert 0.5 * (cal_bi.weights_a.sum() + cal_bi.weights_b.sum()) == pytest.approx(2.0, rel=1e-14)
    assert np.all(np.isfinite(cal_bi.weights_a)) and np.max(np.abs(cal_bi.weights_a)) < 10.0

    cal_1b = SplitADCCalibrator([1.0], method="nlms", mu=1.999, estimate_offset=False)
    cal_1b.update(np.array([[1.0]]), np.array([[0.0]]))
    assert 0.5 * (cal_1b.weights_a.sum() + cal_1b.weights_b.sum()) == pytest.approx(1.0, rel=1e-14)
    assert np.max(np.abs(cal_1b.weights_a)) < 5.0 and np.max(np.abs(cal_1b.weights_b)) < 5.0

    # 3. RLS with forgetting_factor=1.0 across variable-length blocks equals exact batch LS
    w_a = sar_apply_cap_mismatch(w_nom, sigma=0.03, rng=rng)
    w_b = sar_apply_cap_mismatch(w_nom, sigma=0.03, rng=rng)
    vin = _wideband(2500, rng)
    ba_all, bb_all = _split_capture(vin, w_a, w_b, offset_split=0.02, rng=rng)
    batch = calibrate_weight_split_adc(ba_all, bb_all, w_nom, ridge=1e-10)
    rls = SplitADCCalibrator(w_nom, method="rls", forgetting_factor=1.0, ridge=1e-10)
    for lo, hi in ((0, 300), (300, 2000), (2000, 2500)):
        rls.update(ba_all[lo:hi], bb_all[lo:hi])
    np.testing.assert_allclose(rls.weights_a, batch["weights_a"], atol=1e-12)
    np.testing.assert_allclose(rls.weights_b, batch["weights_b"], atol=1e-12)
    assert rls.offset_diff == pytest.approx(batch["offset_diff"], abs=1e-12)

    # 4. Asymmetric bit counts (B_a != B_b) with estimate_offset=False
    w_b_red = sar_ideal_weights(10, redundant_bit=2)
    bb_red = sar_convert(vin - 0.02, w_b_red, quant_range=(-1.0, 1.0))
    res_asym = calibrate_weight_split_adc(
        ba_all, bb_red, w_nom, nominal_weights_b=w_b_red, estimate_offset=False
    )
    assert res_asym["weights_a"].shape == w_nom.shape
    assert res_asym["weights_b"].shape == w_b_red.shape
    assert res_asym["offset_diff"] == 0.0
