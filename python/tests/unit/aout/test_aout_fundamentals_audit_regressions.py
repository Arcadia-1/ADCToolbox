"""Regression tests for aout, fundamentals, siggen, and models audit fixes."""

import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from adctoolbox.aout import (
    analyze_error_autocorr,
    analyze_error_pdf,
    analyze_error_phase_plane,
    analyze_phase_plane,
    compute_inl_from_sine,
    decompose_harmonic_error,
    fit_static_nonlin,
    rearrange_error_by_phase,
    rearrange_error_by_value,
)
from adctoolbox.fundamentals import (
    amplitudes_to_snr,
    fit_sine_4param,
    fold_bin_to_nyquist,
    fold_frequency_to_nyquist,
    nsd_to_snr,
    snr_to_nsd,
    vpp_for_target_dbfs,
)
from adctoolbox.fundamentals.validate import validate_aout_data
from adctoolbox.models.sar import sar_ideal_weights
from adctoolbox.siggen import ADC_Signal_Generator


def test_fit_sine_4param_large_scale_svd_and_near_nyquist():
    # Large A * N^2 previously suffered SVD truncation in lstsq
    n_big, amp_big = 2**17, float(2**20)
    f_big = 123.37 / n_big
    y_big = amp_big * np.cos(2 * np.pi * f_big * np.arange(n_big) + 0.3) + amp_big
    res_big = fit_sine_4param(y_big)
    assert res_big["converged"] is True
    assert res_big["rmse"] / amp_big < 1e-11

    # Near-Nyquist tone in (N/2 - 0.5, N/2) previously deadlocked at 0.5
    n_nq = 1024
    f_nq = 511.7 / n_nq
    y_nq = 0.9 * np.cos(2 * np.pi * f_nq * np.arange(n_nq) + 0.4) + 0.1
    res_nq = fit_sine_4param(y_nq)
    assert res_nq["converged"] is True
    assert res_nq["frequency"] == pytest.approx(f_nq, abs=1e-9)
    assert res_nq["rmse"] < 1e-11


def test_decompose_harmonic_error_phase_sign_rms_and_aliasing_collision():
    t = np.arange(4096)
    f = 37.0 / 4096

    # 1) Relative harmonic phase sign
    sig_p = 0.5 * np.cos(2 * np.pi * f * t) + 0.05 * np.cos(2 * np.pi * 2 * f * t + np.pi / 2)
    res_p = decompose_harmonic_error(sig_p, n_harmonics=3, frequency=f, max_iterations=0)
    assert res_p["phases"][1] == pytest.approx(np.pi / 2, abs=1e-9)

    # 2) residual_rms is true RMS (not inflated by 2*sqrt(2))
    noise = 1e-3 * np.random.default_rng(0).standard_normal(4096)
    res_n = decompose_harmonic_error(
        0.5 * np.cos(2 * np.pi * f * t) + noise, n_harmonics=3, frequency=f, max_iterations=0
    )
    true_rms = float(np.sqrt(np.mean(noise**2)))
    assert res_n["residual_rms"] == pytest.approx(true_rms, rel=0.05)

    # 3) Aliasing collision on pure sine at f=0.25 must not fabricate harmonics
    res_c = decompose_harmonic_error(
        0.5 * np.sin(2 * np.pi * 0.25 * t), n_harmonics=5, frequency=0.25, max_iterations=0
    )
    assert res_c["magnitudes"][0] == pytest.approx(1.0, abs=1e-9)
    np.testing.assert_allclose(res_c["magnitudes"][1:], 0.0, atol=1e-12)
    assert np.max(np.abs(res_c["harmonic_signal"])) < 1e-12


def test_compute_inl_from_sine_bipolar_voltage_and_validation():
    gen = ADC_Signal_Generator(N=2**16, Fs=float(2**16), Fin=1237.0, A=0.49, DC=0.0)
    sig_q = gen.apply_quantization_noise(n_bits=10, quant_range=(-0.5, 0.5))

    for fs_arg in (None, 1.0, (-0.5, 0.5)):
        inl, dnl, codes = compute_inl_from_sine(sig_q, num_bits=10, full_scale=fs_arg)
        assert len(codes) > 900
        assert np.max(np.abs(dnl)) < 0.05
        assert np.max(np.abs(inl)) < 0.2

    for bad_clip in (-0.01, 0.5, 0.8):
        with pytest.raises(ValueError, match="clip_percent"):
            compute_inl_from_sine(sig_q, num_bits=10, clip_percent=bad_clip)


def test_rearrange_error_by_phase_and_value_exclude_deterministic_distortion():
    t = np.arange(2**14)
    f = 137.0 / 2**14
    # Completely noiseless signal with deterministic HD2 & HD4
    sig = 0.5 * np.cos(2 * np.pi * f * t) + 0.01 * np.cos(2 * np.pi * 2 * f * t) - 0.005 * np.cos(2 * np.pi * 4 * f * t)
    rp = rearrange_error_by_phase(sig, norm_freq=f, n_bins=200, max_iterations=0)
    assert rp["pm_noise_rms_v"] < 1e-3
    assert rp["am_noise_rms_v"] < 1e-3
    assert rp["base_noise_rms_v"] < 1e-3

    # Pure static HD2 without noise: value-binned noise RMS must be ~0 (not |mean|)
    sig_hd2 = 0.5 * np.cos(2 * np.pi * f * t) + 0.02 * (0.5 * np.cos(2 * np.pi * f * t)) ** 2
    rv = rearrange_error_by_value(sig_hd2, norm_freq=f, n_bins=100, max_iterations=0)
    assert np.nanmedian(rv["error_rms"]) < 1e-3

    # Issue #140: total_rms_v must include deterministic distortion (match full error RMS),
    # while random_noise_rms_v and deterministic_rms_v decompose it orthogonally.
    full_err_rms = float(np.sqrt(np.mean(rp["error"] ** 2)))
    assert rp["total_rms_v"] == pytest.approx(full_err_rms, rel=1e-12)
    assert rp["total_rms_v"] > 0.007
    assert rp["deterministic_rms_v"] > 0.007
    assert rp["random_noise_rms_v"] < 1e-3
    assert rp["deterministic_rms_v"] ** 2 + rp["random_noise_rms_v"] ** 2 == pytest.approx(
        rp["total_rms_v"] ** 2, rel=1e-12
    )


def test_rearrange_error_by_phase_identifiability_bounds_and_known_base_noise():
    # Issue #148: equal AM=50 uV, PM=50 uV, base=0 uV produces the exact same
    # phase-variance curve as AM=0, PM=0, base=50 uV. Unconstrained fitting
    # must expose identifiable observables and feasible bounds containing truth,
    # while supplying known_base_noise_rms_v uniquely closes the 3-param model.
    N = 2**17
    f = 1001.0 / N
    A = 0.49
    n = np.arange(N)
    rng = np.random.default_rng(20261231)
    am = rng.standard_normal(N) * 50e-6
    pm = rng.standard_normal(N) * 50e-6 / A
    sig_eq = (A + am) * np.sin(2 * np.pi * f * n + pm)

    res_unc = rearrange_error_by_phase(
        sig_eq, norm_freq=f, n_bins=100, include_base_noise=True, max_iterations=0
    )
    assert res_unc["identifiable_assumption"] == "excess_over_flat_floor"
    assert res_unc["flat_floor_rms_v"] == pytest.approx(50e-6, rel=0.05)
    assert abs(res_unc["cos2phi_coeff_v2"]) < 2e-10
    assert res_unc["mean_random_var_v2"] == pytest.approx((50e-6) ** 2, rel=0.05)
    # True values (50 uV AM, 50 uV PM, 0 uV base) must lie within reported feasible bounds
    am_lo, am_hi = res_unc["am_noise_rms_bounds_v"]
    pm_lo, pm_hi = res_unc["pm_noise_rms_bounds_v"]
    bn_lo, bn_hi = res_unc["base_noise_rms_bounds_v"]
    assert am_lo <= 50e-6 <= am_hi * 1.05
    assert pm_lo <= 50e-6 <= pm_hi * 1.05
    assert bn_lo == 0.0 and bn_hi == pytest.approx(50e-6, rel=0.05)

    # Supplying known_base_noise_rms_v=0.0 uniquely identifies both AM and PM ≈ 50 uV
    res_closed0 = rearrange_error_by_phase(
        sig_eq,
        norm_freq=f,
        n_bins=100,
        include_base_noise=True,
        max_iterations=0,
        known_base_noise_rms_v=0.0,
    )
    assert res_closed0["identifiable_assumption"] == "known_base_noise"
    assert res_closed0["am_noise_rms_v"] == pytest.approx(50e-6, rel=0.05)
    assert res_closed0["pm_noise_rms_v"] == pytest.approx(50e-6, rel=0.05)
    assert res_closed0["base_noise_rms_v"] == 0.0
    assert res_closed0["am_noise_rms_bounds_v"] == (
        res_closed0["am_noise_rms_v"],
        res_closed0["am_noise_rms_v"],
    )

    # Mixed AM=50 uV + PM=50 uV + known thermal=30 uV
    th = rng.standard_normal(N) * 30e-6
    sig_mix = sig_eq + th
    res_mix = rearrange_error_by_phase(
        sig_mix,
        norm_freq=f,
        n_bins=100,
        include_base_noise=True,
        max_iterations=0,
        known_base_noise_rms_v=30e-6,
    )
    assert res_mix["am_noise_rms_v"] == pytest.approx(50e-6, rel=0.08)
    assert res_mix["pm_noise_rms_v"] == pytest.approx(50e-6, rel=0.08)
    assert res_mix["base_noise_rms_v"] == pytest.approx(30e-6)

    # Plot legend reflects excess/flat-floor assumption and Total Random
    from adctoolbox.aout.plot_rearranged_error_by_phase import plot_rearranged_error_by_phase
    fig, (ax1, ax2) = plt.subplots(2, 1)
    plot_rearranged_error_by_phase(res_unc, axes=(ax1, ax2))
    labels = [t.get_text() for t in ax2.get_legend().get_texts()]
    plt.close(fig)
    assert any("Excess AM" in lbl for lbl in labels)
    assert any("Excess PM" in lbl for lbl in labels)
    assert any("Flat Floor" in lbl for lbl in labels)
    assert any("Total Random" in lbl for lbl in labels)

    # Invalid known_base_noise_rms_v raises ValueError (including bool)
    with pytest.raises(ValueError, match="known_base_noise_rms_v"):
        rearrange_error_by_phase(sig_eq, norm_freq=f, known_base_noise_rms_v=-1e-6)
    with pytest.raises(ValueError, match="known_base_noise_rms_v"):
        rearrange_error_by_phase(sig_eq, norm_freq=f, known_base_noise_rms_v=True)
    with pytest.raises(ValueError, match="known_base_noise_rms_v"):
        rearrange_error_by_phase(sig_eq, norm_freq=f, known_base_noise_rms_v=np.array(True))
    with pytest.raises(ValueError, match="include_base_noise=False"):
        rearrange_error_by_phase(
            sig_eq, norm_freq=f, include_base_noise=False, known_base_noise_rms_v=1e-5
        )

    # Oversized known_base_noise_rms_v emits RuntimeWarning and plot y-limit stays above curve
    with pytest.warns(RuntimeWarning, match="exceeds observed flat floor"):
        res_over = rearrange_error_by_phase(
            sig_eq, norm_freq=f, n_bins=100, max_iterations=0, known_base_noise_rms_v=1e-2
        )
    assert res_over["am_noise_rms_v"] == 0.0 and res_over["pm_noise_rms_v"] == 0.0
    fig_o, (axo1, axo2) = plt.subplots(2, 1)
    plot_rearranged_error_by_phase(res_over, axes=(axo1, axo2))
    assert axo2.get_ylim()[1] >= 1e-2
    plt.close(fig_o)


def test_analyze_error_pdf_kl_divergence_is_nonnegative():
    n = 4096
    f = 137.0 / n
    sig = 0.5 + 0.49 * np.sin(2 * np.pi * f * np.arange(n)) + 1e-5 * np.random.default_rng(42).standard_normal(n)
    res = analyze_error_pdf(sig, resolution=8, full_scale=1.0, frequency=f, max_iterations=0, create_plot=False)
    assert res["kl_divergence"] >= 0.0


def test_phase_plane_fixes_eiv_lag_glitch_and_create_plot_false():
    # 1) No errors-in-variables cubic artifact on pure linear thermal noise
    n = 16384
    sig_lin = 0.5 * np.sin(2 * np.pi * (137 / n) * np.arange(n)) + 0.05 * np.random.default_rng(0).standard_normal(n)
    fig, ax = plt.subplots()
    res_epp = analyze_error_phase_plane(sig_lin, ax=ax, create_plot=False)
    assert abs(res_epp["trend_coeffs"][0]) < 0.05
    assert len(ax.lines) == 0 and len(ax.collections) == 0
    plt.close(fig)

    # 2) Near-Nyquist lag search reaches 90 deg (k=50 for f=0.495)
    res_nq = analyze_phase_plane(
        0.5 * np.sin(2 * np.pi * 0.495 * np.arange(4096)), lag="auto", create_plot=False
    )
    assert abs(res_nq["lag"] - 50) <= 1

    # 3) Single glitch reported once, create_plot=False respected, lag<=0 raises
    s_gl = 0.5 * np.sin(2 * np.pi * 0.25 * np.arange(1024))
    s_gl[500] += 0.2
    fig2, ax2 = plt.subplots()
    res_gl = analyze_phase_plane(s_gl, lag="auto", ax=ax2, create_plot=False)
    np.testing.assert_array_equal(res_gl["outliers"], [500])
    assert len(ax2.collections) == 0
    plt.close(fig2)

    with pytest.raises(ValueError, match="Lag"):
        analyze_phase_plane(s_gl, lag=0, create_plot=False)


@pytest.mark.parametrize(
    "positions,amps",
    [
        ([50], [0.5]),
        ([0], [0.5]),
        ([191], [0.5]),
        ([2, 14], [0.5, 0.5]),          # leading + 2k (previously dropped 2, invented 8)
        ([50, 62], [0.5, 0.5]),         # interior + 2k (previously invented midpoint 56)
        ([50, 56], [0.5, 0.5]),         # interior + k same sign
        ([50, 56], [0.5, -0.5]),        # interior + k opposite sign
        ([177, 189], [0.5, 0.5]),       # trailing - 2k + trailing
        ([1, 3], [0.5, 0.5]),           # both in leading boundary
        ([188, 190], [0.5, 0.5]),       # both in trailing boundary
        ([2, 189], [0.5, 0.5]),         # leading + trailing simultaneously
        ([50, 51, 52], [0.5, -0.4, 0.6]),  # adjacent glitch burst
    ],
)
def test_analyze_phase_plane_multi_glitch_attribution_no_ghosts_or_drops(positions, amps):
    # Issue #142: overlapping glitches spaced by k or 2k or near endpoints must
    # preserve every injected sample index without inventing ghost midpoints.
    N = 192
    n = np.arange(N)
    x = np.sin(2 * np.pi * n / 24)
    for p, a in zip(positions, amps):
        x[p] += a
    res = analyze_phase_plane(x, lag=6, detect_outliers=True, create_plot=False)
    np.testing.assert_array_equal(res["outliers"], positions)


def test_analyze_phase_plane_annotations_match_outlier_sample_coordinates():
    N = 192
    x = np.sin(2 * np.pi * np.arange(N) / 24)
    x[189] += 0.5  # trailing sample >= N - lag
    fig, ax = plt.subplots()
    res = analyze_phase_plane(x, lag=6, detect_outliers=True, ax=ax, create_plot=True)
    np.testing.assert_array_equal(res["outliers"], [189])
    ann = [t for t in ax.texts if t.get_text() == "idx:189"]
    assert len(ann) == 1
    assert ann[0].xy == pytest.approx((x[183], x[189]))
    plt.close(fig)


def test_analyze_phase_plane_zero_false_positives_on_hd2_clipping_and_synced_plot():
    # Red-team regressions: smooth HD2 and clipping must yield 0 false outliers,
    # plotted red markers must stay synchronized with res["outliers"], and
    # invalid threshold must raise ValueError.
    n = np.arange(512)
    s_hd2 = np.sin(2 * np.pi * 17 * n / 512) + 0.10 * np.sin(2 * np.pi * 34 * n / 512)
    fig, ax = plt.subplots()
    r_hd2 = analyze_phase_plane(s_hd2, lag="auto", ax=ax, create_plot=True)
    assert len(r_hd2["outliers"]) == 0
    assert len(ax.collections) == 1  # trajectory only, 0 red anomaly markers
    plt.close(fig)

    s_clip = np.clip(np.sin(2 * np.pi * 17 * n / 512), -0.8, 0.8)
    r_clip = analyze_phase_plane(s_clip, lag="auto", create_plot=False)
    assert len(r_clip["outliers"]) == 0

    with pytest.raises(ValueError, match="threshold"):
        analyze_phase_plane(s_hd2, lag=8, threshold=0.0, create_plot=False)
    with pytest.raises(ValueError, match="threshold"):
        analyze_phase_plane(s_hd2, lag=8, threshold=np.nan, create_plot=False)
    with pytest.raises(ValueError, match="threshold"):
        analyze_phase_plane(s_hd2, lag=8, threshold=True, create_plot=False)


def test_analyze_phase_plane_large_sparkles_and_rational_frequencies():
    # Round-2 red-team regressions (#142):
    # 1) Multi-amplitude sparkles (2.5*A..1e6*A) must not bias circle center or auto-lag.
    # 2) Rational frequencies (1/5, 2/5, 3/10, 1/3, 1/6, 1/7) with max |sin| < 0.98
    #    must still use multi-lag consensus and avoid ghost midpoints.
    rng = np.random.default_rng(123)
    n = np.arange(512)
    idx_true = [50, 120, 200, 310, 420]
    for amp in (2.5, 3.5, 4.0, 1e6):
        s = np.sin(2 * np.pi * 17 * n / 512 + 0.2) + 1e-3 * rng.standard_normal(512)
        s[idx_true] += amp
        res = analyze_phase_plane(s, lag="auto", create_plot=False)
        np.testing.assert_array_equal(res["outliers"], idx_true)
        assert res["lag"] == 8

    for f in (1 / 5, 2 / 5, 3 / 10, 1 / 3, 1 / 6, 1 / 7):
        s_clean = np.sin(2 * np.pi * f * n + 0.13)
        k0 = analyze_phase_plane(s_clean, lag="auto", create_plot=False)["lag"]
        expected = [100, 100 + 2 * k0]
        s_gl = s_clean.copy()
        s_gl[expected] += 3.0
        res = analyze_phase_plane(s_gl, lag="auto", create_plot=False)
        np.testing.assert_array_equal(res["outliers"], expected)


def test_analyze_error_autocorr_residual_mode_and_max_lag_guard():
    err = 0.01 * np.sin(2 * np.pi * 0.1 * np.arange(1024)) + 1e-3 * np.random.default_rng(0).standard_normal(1024)
    res = analyze_error_autocorr(err, max_lag=10, normalize=True, input_kind="residual", create_plot=False)
    acf, lags = res["acf"], res["lags"]
    assert acf[lags == 1][0] > 0.75

    with pytest.raises(ValueError, match="max_lag"):
        analyze_error_autocorr(np.sin(np.arange(50)), max_lag=60, create_plot=False)


def test_units_snr_nsd_validate_sar_and_list_input():
    # vpp_for_target_dbfs import and math
    assert vpp_for_target_dbfs(1.0, -6.5, -0.5) == pytest.approx(10 ** (6.0 / 20), rel=1e-12)

    # Canonical snr_to_nsd / nsd_to_snr round-trip
    ref = snr_to_nsd(80, 1e6, 256, -6)
    assert nsd_to_snr(ref, 1e6, 256, -6) == pytest.approx(80.0, abs=1e-12)

    # amplitudes_to_snr(0, 0) -> NaN, osr <= 0 -> ValueError
    assert np.isnan(amplitudes_to_snr(0.0, 0.0))
    with pytest.raises(ValueError, match="osr"):
        amplitudes_to_snr(1.0, 0.01, osr=-4)

    # fold_bin_to_nyquist accepts arrays; fold_frequency_to_nyquist checks fs > 0
    np.testing.assert_allclose(fold_bin_to_nyquist(np.array([10, 600, -10]), 1024), [10.0, 424.0, 10.0])
    with pytest.raises(ValueError, match="fs"):
        fold_frequency_to_nyquist(10.0, 0.0)

    # validate_aout_data checks axis-0 sample count
    with pytest.raises(ValueError, match="Insufficient"):
        validate_aout_data(np.random.default_rng(0).standard_normal((10, 200)), min_samples=100)

    # sar_ideal_weights rejects negative redundant_bit
    with pytest.raises(ValueError, match="redundant_bit"):
        sar_ideal_weights(4, redundant_bit=-1)

    # fit_static_nonlin accepts plain Python list
    sig_list = (0.5 * np.sin(2 * np.pi * (17 / 512) * np.arange(512))).tolist()
    k2, k3, _, _ = fit_static_nonlin(sig_list, order=3)
    assert abs(k2) < 1e-6 and abs(k3) < 1e-6
