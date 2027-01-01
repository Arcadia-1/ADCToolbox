"""Unit tests for TI-ADC background calibration (MAD skew sign & causal tracker)."""
import numpy as np
import pytest

import adctoolbox
from adctoolbox import analyze_spectrum, find_coherent_frequency
from adctoolbox.timeinterleave import (
    TIBackgroundCalibrator,
    estimate_skew_direction_mad,
    estimate_skew_msd,
)
from adctoolbox.timeinterleave import calibrate_foreground


def _make_ti_signal(
    M, fs, n_samples, freqs, amps, offset, gain, skew, *, noise_rms=0.0, rng=None
):
    rng = np.random.default_rng(0) if rng is None else rng
    n = np.arange(n_samples)
    ch = n % M
    t = n / fs + np.asarray(skew, dtype=float)[ch]
    phases = rng.uniform(0.0, 2.0 * np.pi, size=len(freqs))
    x = np.zeros(n_samples, dtype=float)
    for f, a, phi in zip(freqs, amps, phases):
        x += a * np.cos(2.0 * np.pi * f * t + phi)
    x = np.asarray(gain, dtype=float)[ch] * x + np.asarray(offset, dtype=float)[ch]
    if noise_rms > 0.0:
        x += rng.standard_normal(n_samples) * noise_rms
    return x


def test_public_exports_present():
    assert "timeinterleave" in adctoolbox.__all__
    for name in ("estimate_skew_direction_mad", "estimate_skew_msd", "TIBackgroundCalibrator"):
        assert hasattr(adctoolbox.timeinterleave, name)
        assert name in adctoolbox.timeinterleave.__all__


@pytest.mark.parametrize("ref", [0, 1, 2, 3])
def test_mad_and_msd_recover_exact_skew_above_fs_over_2M(ref):
    M = 4
    fs = 1.0e9
    n_samples = 2**17
    # Coherent tone at ~310 MHz > fs / (2*M) = 125 MHz (no channel phase lock!)
    fin, _ = find_coherent_frequency(fs, 310e6, n_samples)
    skew = np.array([0.0, 2.0e-12, -2.5e-12, 1.5e-12])
    rng = np.random.default_rng(12)
    x = _make_ti_signal(
        M, fs, n_samples, [fin], [0.45],
        offset=np.zeros(M), gain=np.ones(M), skew=skew, rng=rng,
    )
    res_mad = estimate_skew_direction_mad(x, M, reference_channel=ref)
    expected_sign = np.sign(skew - skew[ref]).astype(np.int8)
    np.testing.assert_array_equal(res_mad["skew_sign"], expected_sign)
    np.testing.assert_array_equal(res_mad["trim_step"], -expected_sign)
    assert res_mad["cumulative_residual"][ref] == 0.0

    # Quantitative MSD + Parseval slope estimator recovers exact relative skew in seconds!
    res_msd = estimate_skew_msd(x, M, fs, reference_channel=ref)
    assert res_msd["observable"] is True
    np.testing.assert_allclose(res_msd["skew"], skew - skew[ref], atol=5e-14)
    assert res_msd["skew"][ref] == 0.0


def test_mad_and_msd_constant_input_holds_zero():
    x = np.full(64, 0.37)
    res_mad = estimate_skew_direction_mad(x, 4)
    np.testing.assert_array_equal(res_mad["skew_sign"], np.zeros(4, dtype=np.int8))
    np.testing.assert_array_equal(res_mad["trim_step"], np.zeros(4, dtype=np.int8))

    res_msd = estimate_skew_msd(x, 4, fs=1e9)
    assert res_msd["observable"] is False
    np.testing.assert_array_equal(res_msd["skew"], np.zeros(4))


def test_mad_validation_errors():
    with pytest.raises(ValueError, match="M must be"):
        estimate_skew_direction_mad(np.zeros(16), 1)
    with pytest.raises(ValueError, match="reference_channel"):
        estimate_skew_direction_mad(np.zeros(16), 4, reference_channel=4)
    with pytest.raises(ValueError, match="1D"):
        estimate_skew_direction_mad(np.zeros((4, 8)), 4)
    with pytest.raises(ValueError, match="2\\*M"):
        estimate_skew_direction_mad(np.zeros(6), 4)
    with pytest.raises(ValueError, match="finite"):
        estimate_skew_direction_mad(np.array([0.0, np.nan, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), 4)


def test_ti_background_calibrator_joint_convergence_causality_and_drift():
    M = 4
    fs = 1.0e9
    freqs = [73e6, 169e6, 263e6, 353e6]
    amps = [0.15, 0.13, 0.11, 0.10]

    offset_1 = np.array([0.0, 0.01, -0.008, 0.006])
    gain_1 = np.array([1.0, 1.015, 0.988, 1.009])
    skew_1 = np.array([0.0, 1.0e-12, -1.2e-12, 0.8e-12])

    offset_2 = np.array([0.0, -0.005, 0.007, 0.003])
    gain_2 = np.array([1.0, 0.992, 1.012, 1.004])
    skew_2 = np.array([0.0, 1.6e-12, -0.6e-12, 1.2e-12])

    cal = TIBackgroundCalibrator(
        M=M, fs=fs, offset_mu=0.3, gain_mu=0.3,
        skew_estimator="msd", skew_mu=0.15, skew_method="fft",
    )

    rng = np.random.default_rng(7)
    # First block must be strictly causal: apply() uses initial nominal estimates
    x0 = _make_ti_signal(M, fs, 2**15, freqs, amps, offset_1, gain_1, skew_1, rng=rng)
    out0 = cal.process(x0)
    np.testing.assert_allclose(out0["calibrated_signal"], x0, atol=1e-12)
    assert cal.updates == 1

    # Phase 1 convergence
    for _ in range(60):
        x = _make_ti_signal(M, fs, 2**15, freqs, amps, offset_1, gain_1, skew_1, rng=rng)
        cal.process(x)

    np.testing.assert_allclose(cal.offset_estimate, offset_1, atol=5e-4)
    np.testing.assert_allclose(cal.gain_estimate, gain_1, atol=5e-3)
    np.testing.assert_allclose(cal.skew_estimate, skew_1, atol=2.0e-13)

    # Evaluate held-out single tone at 280 MHz
    n_eval = 2**13
    fin, _ = find_coherent_frequency(fs, 280e6, n_eval)
    n = np.arange(n_eval)
    ch = n % M
    x_eval = gain_1[ch] * 0.45 * np.sin(2.0 * np.pi * fin * (n / fs + skew_1[ch])) + offset_1[ch]
    raw_sndr = analyze_spectrum(x_eval, fs=fs, create_plot=False)["sndr_dbc"]
    cal_sndr = analyze_spectrum(cal.apply(x_eval), fs=fs, create_plot=False)["sndr_dbc"]
    assert cal_sndr > raw_sndr + 30.0

    # params property must work directly with calibrate_foreground
    fg_out = calibrate_foreground(x_eval, M, cal.params, fs, skew_method="fft")
    np.testing.assert_array_equal(fg_out, cal.apply(x_eval))

    # Phase 2: step drift tracking
    for _ in range(60):
        x = _make_ti_signal(M, fs, 2**15, freqs, amps, offset_2, gain_2, skew_2, rng=rng)
        cal.process(x)

    np.testing.assert_allclose(cal.offset_estimate, offset_2, atol=5e-4)
    np.testing.assert_allclose(cal.gain_estimate, gain_2, atol=5e-3)
    np.testing.assert_allclose(cal.skew_estimate, skew_2, atol=2.0e-13)

    # Farrow streaming mode also achieves strong closed-loop SNDR improvement
    cal_farrow = TIBackgroundCalibrator(
        M=M, fs=fs, offset_mu=0.3, gain_mu=0.3,
        skew_estimator="msd", skew_mu=0.15, skew_method="farrow", n_taps=15,
    )
    for _ in range(50):
        x = _make_ti_signal(M, fs, 2**15, freqs, amps, offset_1, gain_1, skew_1, rng=rng)
        cal_farrow.process(x)
    farrow_sndr = analyze_spectrum(cal_farrow.apply(x_eval), fs=fs, create_plot=False)["sndr_dbc"]
    assert farrow_sndr > raw_sndr + 30.0

    # Signal DC preservation: true input DC (before per-channel gain) must be preserved
    # while per-channel offset_1 is still recovered cleanly.
    cal.reset()
    assert cal.updates == 0 and np.all(cal.offset_estimate == 0.0)
    for _ in range(35):
        x = _make_ti_signal(M, fs, 2**13, freqs, amps, offset_1 + 0.35 * gain_1, gain_1, np.zeros(M), rng=rng)
        cal.process(x)
    np.testing.assert_allclose(cal.offset_estimate, offset_1, atol=5e-4)
    assert float(np.mean(cal.apply(x))) == pytest.approx(0.35, abs=2e-3)


def test_ti_background_calibrator_mad_mode_tracks_coherent_tone():
    M, fs = 4, 1.0e9
    n_block = 2**15
    fin, _ = find_coherent_frequency(fs, 290e6, n_block)
    skew = np.array([0.0, 0.8e-12, -1.0e-12, 0.6e-12])
    cal = TIBackgroundCalibrator(
        M=M, fs=fs, calibrate_offset=False, calibrate_gain=False,
        skew_estimator="mad", skew_step_sec=50e-15, skew_method="fft",
    )
    rng = np.random.default_rng(19)
    for _ in range(40):
        x = _make_ti_signal(M, fs, n_block, [fin], [0.45], np.zeros(M), np.ones(M), skew, rng=rng)
        cal.process(x)
    np.testing.assert_allclose(cal.skew_estimate, skew, atol=1.2e-13)


def test_ti_background_calibrator_holds_gain_and_skew_on_zero_signal():
    cal = TIBackgroundCalibrator(M=4, fs=1e9)
    res = cal.process(np.full(256, 0.25))
    assert res["held"] is True
    assert cal.held_updates == 1
    np.testing.assert_array_equal(cal.gain_estimate, np.ones(4))
    np.testing.assert_array_equal(cal.skew_estimate, np.zeros(4))


def test_ti_background_calibrator_constructor_validation():
    with pytest.raises(ValueError):
        TIBackgroundCalibrator(M=1, fs=1e9)
    with pytest.raises(ValueError):
        TIBackgroundCalibrator(M=4, fs=-1.0)
    with pytest.raises(ValueError):
        TIBackgroundCalibrator(M=4, fs=1e9, offset_mu=0.0)
    with pytest.raises(ValueError):
        TIBackgroundCalibrator(M=4, fs=1e9, gain_mu=1.5)
    with pytest.raises(ValueError):
        TIBackgroundCalibrator(M=4, fs=1e9, skew_step_sec=-1e-15)
    with pytest.raises(ValueError):
        TIBackgroundCalibrator(M=4, fs=1e9, skew_method="bad")
    with pytest.raises(ValueError):
        TIBackgroundCalibrator(M=4, fs=1e9, n_taps=6)
    with pytest.raises(ValueError):
        TIBackgroundCalibrator(M=4, fs=1e9, skew_method="farrow", n_taps=1)
    with pytest.raises(ValueError):
        TIBackgroundCalibrator(M=4, fs=True)


def test_ti_background_empty_and_short_inputs_do_not_corrupt_state():
    cal = TIBackgroundCalibrator(M=4, fs=1e9, calibrate_skew=False)
    for bad in (np.array([], dtype=float), np.array([1.0, 2.0, 3.0, 4.0]), np.zeros(10)):
        with pytest.raises(ValueError):
            cal.process(bad)
        with pytest.raises(ValueError):
            cal.update(bad)
    # State must remain clean, finite, and untouched
    assert cal.updates == 0
    np.testing.assert_array_equal(cal.offset_estimate, np.zeros(4))
    np.testing.assert_array_equal(cal.gain_estimate, np.ones(4))
    np.testing.assert_array_equal(cal.skew_estimate, np.zeros(4))

    with pytest.raises(ValueError):
        cal.apply(np.array([], dtype=float))
    with pytest.raises(ValueError):
        cal.apply(np.zeros(5))
    with pytest.raises(ValueError, match="multiple"):
        estimate_skew_direction_mad(np.zeros(17), 4)
    with pytest.raises(ValueError, match="multiple"):
        estimate_skew_msd(np.zeros(17), 4, fs=1e9)


def test_mad_scale_invariance_at_tiny_amplitude_and_farrow_m2_trim():
    M, fs, n = 4, 1e9, 2**15
    fin, _ = find_coherent_frequency(fs, 290e6, n)
    skew = np.array([0.0, 2e-12, -2e-12, 1e-12])
    x_tiny = _make_ti_signal(
        M, fs, n, [fin], [1e-13], np.zeros(M), np.ones(M), skew, rng=np.random.default_rng(1)
    )
    res_mad = estimate_skew_direction_mad(x_tiny, M)
    np.testing.assert_array_equal(res_mad["skew_sign"], np.sign(skew).astype(np.int8))

    # M=2 with n_taps=15 must trim >= 3*(15//2)+1 = 22 samples per end (preserving channel alignment)
    cal_m2 = TIBackgroundCalibrator(M=2, fs=1e9, skew_method="farrow", n_taps=15)
    trimmed = cal_m2._trim_farrow_edges(np.arange(100, dtype=float))
    pad = (100 - trimmed.size) // 2
    assert pad >= 3 * (15 // 2) + 1
    assert pad % 2 == 0
    assert trimmed[0] % 2 == 0


def test_farrow_finite_lookahead_and_ti_block_causality_contract():
    # Issue #139: lock the exact lookahead/support contract of fractional_delay_farrow
    # and the block-causal vs block-circular contracts of TIBackgroundCalibrator.
    from adctoolbox.timeinterleave import fractional_delay_farrow

    n_taps = 7
    half = n_taps // 2
    x = np.zeros(64)
    x[20] = 1.0
    x_pert = x.copy()
    x_pert[20 + half + 1] = 5.0  # strictly beyond lookahead half-width from index 20

    y1 = fractional_delay_farrow(x, delay_sec=0.2, fs=1.0, n_taps=n_taps)
    y2 = fractional_delay_farrow(x_pert, delay_sec=0.2, fs=1.0, n_taps=n_taps)
    # Index 20 and all earlier samples are strictly unaffected by perturbations beyond half-width
    np.testing.assert_array_equal(y1[:21], y2[:21])
    # End-of-block perturbation must NOT wrap around to sample 0 under Farrow
    x_end = x.copy()
    x_end[-1] = 10.0
    y_end = fractional_delay_farrow(x_end, delay_sec=0.2, fs=1.0, n_taps=n_taps)
    np.testing.assert_array_equal(y1[: 64 - half - 1], y_end[: 64 - half - 1])

    # TIBackgroundCalibrator.process is block-causal: calibrated_signal matches apply()
    # computed with estimates frozen BEFORE the update on the same block.
    rng = np.random.default_rng(123)
    block = rng.standard_normal(256)
    cal = TIBackgroundCalibrator(2, fs=1.0, skew_method="farrow", n_taps=7)
    cal.skew_estimate = np.array([0.0, 0.02])
    expected_y = cal.apply(block)
    out = cal.process(block)
    np.testing.assert_array_equal(out["calibrated_signal"], expected_y)

    # Under farrow, perturbing the last sample stays confined to the 3-pass trailing window
    cal_f = TIBackgroundCalibrator(
        2, fs=1.0, calibrate_offset=False, calibrate_gain=False, calibrate_skew=False,
        skew_method="farrow", n_taps=7,
    )
    cal_f.skew_estimate = np.array([0.0, 0.02])
    b_pert = block.copy()
    b_pert[-1] += 3.0
    yf1, yf2 = cal_f.apply(block), cal_f.apply(b_pert)
    # Safe interior prefix (excluding trailing 3 * half + 1 samples) is untouched
    safe_end = block.size - (3 * half + 2)
    np.testing.assert_array_equal(yf1[:safe_end], yf2[:safe_end])
