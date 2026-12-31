"""Regression tests for timeinterleave, toolset dashboards, and compare utilities."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from adctoolbox.spectrum import compute_spectrum
from adctoolbox.timeinterleave import (
    calibrate_foreground,
    extract_mismatch_sine,
    fractional_delay_farrow,
    predict_spurs,
)
from adctoolbox.toolset.generate_aout_dashboard import generate_aout_dashboard as dash_2x4
from adctoolbox.toolset.generate_aout_dashboard_3x4 import generate_aout_dashboard as dash_3x4


def test_extract_mismatch_sine_exact_on_noncoherent_tone_and_guards_aliases():
    m, n, fs = 4, 4096, 1e9
    fin = 37.3 * fs / n  # non-coherent
    idx = np.arange(n)
    x_clean = 0.5 * np.cos(2 * np.pi * fin * idx / fs + 0.25)

    est = extract_mismatch_sine(x_clean, m, fs=fs, fin=fin)
    np.testing.assert_allclose(est["gain"], np.ones(m), atol=1e-12)
    np.testing.assert_allclose(est["offset"], np.zeros(m), atol=1e-12)
    np.testing.assert_allclose(est["skew"], np.zeros(m), atol=1e-20)

    # Non-coherent with real mismatch recovers exact parameters
    gain = np.array([1.02, 0.98, 1.01, 0.99])
    offset = np.array([0.005, -0.004, 0.002, -0.003])
    skew = np.array([3e-12, -2e-12, 1e-12, -2e-12])
    x_mis = gain[idx % m] * 0.5 * np.cos(2 * np.pi * fin * (idx / fs + skew[idx % m]) + 0.25) + offset[idx % m]
    est_mis = extract_mismatch_sine(x_mis, m, fs=fs, fin=fin)
    np.testing.assert_allclose(est_mis["gain"], gain / gain.mean(), atol=1e-12)
    np.testing.assert_allclose(est_mis["offset"], offset, atol=1e-12)
    np.testing.assert_allclose(est_mis["skew"], skew, atol=1e-20)

    # Sub-ADC alias frequencies fs/(2M), fs/M, fin<=0, N==0 raise ValueError
    for bad_fin in (fs / (2 * m), fs / m, 0.0, -1e6):
        with pytest.raises(ValueError):
            extract_mismatch_sine(x_clean, m, fs=fs, fin=bad_fin)
    with pytest.raises(ValueError, match="empty"):
        extract_mismatch_sine(np.array([]), m, fs=fs, fin=fin)


def test_predict_spurs_nyquist_offset_and_skew_carrier_attenuation():
    fs = 1e9
    n = 8192
    idx = np.arange(n)

    # 1) Nyquist offset spur (k = M/2) matches compute_spectrum dBc / dBFS to 0.01 dB
    fin_c = 37 * fs / n
    off_nyq = np.array([0.01, -0.01, 0.01, -0.01])
    x_nyq = 0.5 * np.cos(2 * np.pi * fin_c * idx / fs) + off_nyq[idx % 4]
    spurs = predict_spurs(
        {"gain": [1, 1, 1, 1], "offset": off_nyq, "skew": [0, 0, 0, 0], "fin": fin_c, "A": 0.5},
        fs=fs,
        full_scale=1.0,
    )
    nyq = [s for s in spurs if s["amp"] > 0][0]
    spec = compute_spectrum(x_nyq, fs=fs, max_scale_range=[-1, 1], win_type="boxcar")
    assert nyq["dbc"] == pytest.approx(-spec["metrics"]["sfdr_dbc"], abs=0.01)

    # 2) Large skew carrier attenuation reflected in fundamental_amp / dbc
    fin_hi = 3957 * fs / n
    skew_big = np.array([0.25 / fs, -0.25 / fs])
    x_sk = 0.5 * np.cos(2 * np.pi * fin_hi * (idx / fs + skew_big[idx % 2]))
    sp_sk = predict_spurs(
        {"gain": [1, 1], "offset": [0, 0], "skew": skew_big, "fin": fin_hi, "A": 0.5},
        fs=fs,
        full_scale=1.0,
    )
    spec_sk = compute_spectrum(x_sk, fs=fs, max_scale_range=[-1, 1], win_type="boxcar")
    assert sp_sk[0]["dbc"] == pytest.approx(-spec_sk["metrics"]["sfdr_dbc"], abs=0.02)


@pytest.mark.parametrize("phase", [0.0, -np.pi / 2, 0.37])
@pytest.mark.parametrize("fin", [1.0 / 8, 3.0 / 8, 5.0 / 8])
def test_predict_spurs_coherently_combines_folded_gain_skew_aliases(fin, phase):
    # Issue #138: at resonant fin = p * fs/(2M), direct and conjugate-reflected
    # gain/skew aliases collide in [0, fs/2] (including onto the carrier itself).
    M, fs, N = 4, 1.0, 1024
    gain = np.array([1.10, 0.90, 1.20, 0.80])
    skew = np.array([0.0, 0.01, -0.005, 0.008]) / fs
    params = {"gain": gain, "offset": np.zeros(M), "skew": skew, "A": 1.0}

    spurs = predict_spurs(params, fs=fs, fin=fin, full_scale=1.0, phase=phase)
    gs = [s for s in spurs if s["kind"] == "gain_skew"]

    # Carrier frequency must NOT appear in gain_skew spurs, and remaining folded
    # frequencies must be unique (1 combined spur at the complementary eighth).
    f_car = fin % fs
    f_car = f_car if f_car <= 0.5 * fs else fs - f_car
    assert len(gs) == 1
    assert abs(gs[0]["freq_hz"] - f_car) > 1e-9

    # Exact verification against time-domain rFFT (both spur amplitude and dBc)
    n = np.arange(N)
    x = gain[n % M] * np.cos(2 * np.pi * fin * (n / fs + skew[n % M]) + phase)
    spec = np.abs(np.fft.rfft(x)) / N
    spec[1:-1] *= 2.0

    b_car = int(round(f_car * N / fs))
    b_spur = int(round(gs[0]["freq_hz"] * N / fs))
    expected_car = spec[b_car]
    expected_spur = spec[b_spur]
    expected_dbc = 20 * np.log10(expected_spur / expected_car)

    assert gs[0]["amp"] == pytest.approx(expected_spur, abs=1e-12)
    assert gs[0]["dbc"] == pytest.approx(expected_dbc, abs=1e-10)


def test_predict_spurs_nyquist_gain_skew_and_generic_frequency():
    M, fs, N = 4, 1.0, 1024
    gain = np.array([1.05, 0.95, 1.08, 0.92])
    skew = np.array([0.0, 0.008, -0.004, 0.006]) / fs
    params = {"gain": gain, "offset": np.zeros(M), "skew": skew, "A": 0.5}

    # fin = fs/4 puts k=2 on carrier (fs/4), k=3 on DC (excluded), k=1 on Nyquist (fs/2)
    spurs_q = predict_spurs(params, fs=fs, fin=0.25, full_scale=1.0, phase=0.2)
    gs_q = [s for s in spurs_q if s["kind"] == "gain_skew"]
    assert len(gs_q) == 1
    assert gs_q[0]["freq_hz"] == pytest.approx(0.5)
    n = np.arange(N)
    x_q = 0.5 * gain[n % M] * np.cos(2 * np.pi * 0.25 * (n / fs + skew[n % M]) + 0.2)
    spec_q = np.abs(np.fft.rfft(x_q)) / N
    spec_q[1:-1] *= 2.0
    # Nyquist bin in one-sided rfft is |X[N/2]| / N (real alternating sequence amp)
    assert gs_q[0]["amp"] == pytest.approx(spec_q[N // 2], abs=1e-12)
    expected_dbc = 20 * np.log10((spec_q[N // 2] * np.sqrt(2.0)) / spec_q[N // 4])
    assert gs_q[0]["dbc"] == pytest.approx(expected_dbc, abs=1e-10)

    # Generic frequency: all M-1 gain_skew spurs distinct and phase-invariant
    fin_gen = 37.0 / N
    s0 = [s for s in predict_spurs(params, fs=fs, fin=fin_gen, phase=0.0) if s["kind"] == "gain_skew"]
    s1 = [s for s in predict_spurs(params, fs=fs, fin=fin_gen, phase=1.23) if s["kind"] == "gain_skew"]
    assert len(s0) == M - 1
    np.testing.assert_allclose([s["amp"] for s in s0], [s["amp"] for s in s1], atol=1e-14)

    # DC-aliased carrier (fin = fs): carrier has RMS power amp^2 (equiv sine amp*sqrt(2))
    spurs_dc = predict_spurs(
        {"gain": gain, "offset": np.zeros(M), "skew": skew, "A": 1.0, "phase": None},
        fs=fs,
        fin=fs,
        full_scale=1.0,
    )
    gs_dc = [s for s in spurs_dc if s["kind"] == "gain_skew"]
    x_dc = gain[n % M] * np.cos(2 * np.pi * fs * (n / fs + skew[n % M]))
    spec_dc = np.abs(np.fft.rfft(x_dc)) / N
    spec_dc[1:-1] *= 2.0
    for s in gs_dc:
        b = int(round(s["freq_hz"] * N / fs))
        assert s["amp"] == pytest.approx(spec_dc[b], abs=1e-12)
        is_nyq = (b == N // 2)
        spur_equiv = spec_dc[b] * np.sqrt(2.0) if is_nyq else spec_dc[b]
        expected_dbc_dc = 20 * np.log10(spur_equiv / (spec_dc[0] * np.sqrt(2.0)))
        assert s["dbc"] == pytest.approx(expected_dbc_dc, abs=1e-10)

    for bad_fin in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="fin"):
            predict_spurs(params, fs=fs, fin=bad_fin)
    with pytest.raises(ValueError, match="phase"):
        predict_spurs(params, fs=fs, fin=0.1, phase=np.nan)


def test_calibrate_foreground_exact_fft_at_large_skew_and_validates_gain():
    # Large skew (0.55 samples) previously caused Richardson iteration to diverge
    n = 1024
    idx = np.arange(n)
    sk = np.array([0.55, -0.55])
    x = 0.5 * np.cos(2 * np.pi * (461 / n) * (idx + sk[idx % 2]))
    x_ideal = 0.5 * np.cos(2 * np.pi * (461 / n) * idx)

    y = calibrate_foreground(x, 2, {"gain": [1, 1], "offset": [0, 0], "skew": sk}, fs=1.0, skew_method="fft")
    np.testing.assert_allclose(y, x_ideal, atol=1e-10)

    # Zero or negative gain must raise ValueError rather than producing NaNs
    for bad_gain in ([1.0, 0.0], [1.0, -0.5]):
        with pytest.raises(ValueError, match="gain"):
            calibrate_foreground(
                x, 2, {"gain": bad_gain, "offset": [0, 0], "skew": [0, 0]}, fs=1.0
            )


def test_fractional_delay_farrow_preserves_boundary_samples_and_continuity():
    # Linear ramp shifted by +0.6: y[17] = x(16.4) uses x[13..19], all in-bounds
    x = np.arange(1.0, 21.0)
    y = fractional_delay_farrow(x, delay_sec=0.6, fs=1.0, n_taps=7)
    assert y[17] == pytest.approx(17.4, abs=1e-12)

    # Continuous across |D| = N - 0.5 (no snap to all zeros at D = 9.6 on len 10)
    x10 = np.arange(1.0, 11.0)
    y94 = fractional_delay_farrow(x10, delay_sec=9.4, fs=1.0, n_taps=7)
    y96 = fractional_delay_farrow(x10, delay_sec=9.6, fs=1.0, n_taps=7)
    assert np.any(y96 != 0.0)
    assert np.max(np.abs(y96 - y94)) < 5.0


def test_aout_dashboards_pass_freq_and_respect_show(tmp_path):
    n = 1024
    fs = 100e6
    fin = 37 * fs / n
    sig = 0.5 + 0.45 * np.sin(2 * np.pi * fin * np.arange(n) / fs) + 1e-4 * np.random.default_rng(0).standard_normal(n)

    out3 = tmp_path / "dash3x4.png"
    fig3, axes3 = dash_3x4(sig, fs=fs, freq=fin, output_path=out3, show=False)
    assert out3.exists() and len(axes3) == 12

    out2 = tmp_path / "dash2x4.png"
    fig2, axes2 = dash_2x4(sig, fs=fs, freq=fin, output_path=out2)
    assert out2.exists() and len(axes2) == 8
    plt.close("all")


def test_csv_comparator_shape_mismatch_and_matching_infs(tmp_path):
    from tests.compare._csv_comparator import CSVComparator

    cmp = CSVComparator(threshold=1e-6)
    f_a = tmp_path / "a.csv"
    f_b = tmp_path / "b.csv"

    # Shape mismatch must return structured ERROR without crashing on _build_result
    np.savetxt(f_a, [1.0, 2.0, 3.0], delimiter=",")
    np.savetxt(f_b, [1.0, 2.0], delimiter=",")
    res_shape = cmp.compare_pair(f_a, f_b)
    assert res_shape["status"] == "ERROR"
    assert "Shape mismatch" in res_shape["msg"]

    # Matching +/-inf should pass as PERFECT rather than nan failure
    np.savetxt(f_a, [np.inf, -np.inf, 1.0], delimiter=",")
    np.savetxt(f_b, [np.inf, -np.inf, 1.0], delimiter=",")
    res_inf = cmp.compare_pair(f_a, f_b)
    assert res_inf["status"] == "PERFECT"
    assert res_inf["max_diff_abs"] == 0.0
