"""Unit tests for histogram-based INL-LUT foreground calibration."""
import json

import numpy as np
import pytest

import adctoolbox
from adctoolbox import (
    analyze_spectrum,
    apply_inl_lut,
    find_coherent_frequency,
    fit_inl_lut,
)
from adctoolbox.aout import compute_inl_from_ramp, compute_inl_from_sine


def _quantize(x, num_bits, *, k2=0.0, k3=0.0, seg_steps_lsb=None):
    fs_codes = 2**num_bits
    lsb = 2.0 / fs_codes
    y = x + k2 * x**2 + k3 * x**3
    if seg_steps_lsb is not None:
        n_seg = len(seg_steps_lsb)
        idx = np.clip(np.floor((x + 1.0) / 2.0 * n_seg).astype(int), 0, n_seg - 1)
        y = y + seg_steps_lsb[idx] * lsb
    return np.clip(np.floor((y + 1.0) / 2.0 * fs_codes).astype(np.int64), 0, fs_codes - 1)


def test_public_exports_present():
    for name in ("fit_inl_lut", "apply_inl_lut"):
        assert hasattr(adctoolbox, name)
        assert name in adctoolbox.__all__
        assert name in adctoolbox.calibration.__all__


def test_exact_code_center_sign_and_half_dnl_midpoint():
    """A single wide code (DNL=+1 LSB) shifts its midpoint by +0.5 LSB and higher codes by +1 LSB."""
    # 8 codes 0..7; code 3 has width 2 LSB (DNL[3]=+1), all others have width 1 LSB.
    # Actual transitions (raw): [0, 1, 2, 3, 5, 6, 7, 8, 9]
    # Ideal transitions:        [0, 1, 2, 3, 4, 5, 6, 7, 8]
    # Raw transition INL:       [0, 0, 0, 0, 1, 1, 1, 1, 1]
    codes = np.arange(8, dtype=int)
    inl_trans = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    dnl = np.diff(inl_trans)  # [0, 0, 0, +1, 0, 0, 0, 0]
    inl_upper = inl_trans[1:]  # [0, 0, 0, +1, 1, 1, 1, 1]

    lut_from_trans = fit_inl_lut(inl=inl_trans, code=codes, mode="full")
    lut_from_upper = fit_inl_lut(inl=inl_upper, code=codes, dnl=dnl, mode="full")

    expected_corr = np.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0])
    np.testing.assert_allclose(lut_from_trans["model"]["correction_lsb"], expected_corr, atol=1e-14)
    np.testing.assert_allclose(lut_from_upper["model"]["correction_lsb"], expected_corr, atol=1e-14)

    applied = apply_inl_lut(codes, lut_from_trans)
    np.testing.assert_allclose(applied["calibrated_codes"], codes + expected_corr, atol=1e-14)
    assert not np.any(applied["outside_calibrated_range"])


def test_sine_histogram_inl_lut_fixes_smooth_and_segmented_msb_jumps():
    num_bits = 11
    fs = 100e6
    n_cal = 2**18
    n_test = 2**13
    f_cal, _ = find_coherent_frequency(fs, 11.7e6, n_cal)
    f_test, _ = find_coherent_frequency(fs, 29.1e6, n_test)
    x_cal = 0.99 * np.sin(2.0 * np.pi * f_cal * np.arange(n_cal) / fs + 0.17)
    x_test = 0.85 * np.sin(2.0 * np.pi * f_test * np.arange(n_test) / fs + 0.81)

    seg_steps = np.array([0.0, 2.0, -2.5, 2.2, -3.0, 2.4, -1.8, 0.9])
    c_cal = _quantize(x_cal, num_bits, k2=0.003, k3=-0.01, seg_steps_lsb=seg_steps)
    c_test = _quantize(x_test, num_bits, k2=0.003, k3=-0.01, seg_steps_lsb=seg_steps)

    raw_spec = analyze_spectrum(c_test.astype(float), fs=fs, create_plot=False)

    # Full LUT from zero-reference sine histogram
    lut_full = fit_inl_lut(c_cal, stimulus="sine", num_bits=num_bits, mode="full")
    # JSON round-trip must preserve model identically
    model_rt = json.loads(json.dumps(lut_full["model"], allow_nan=False))
    res_full = apply_inl_lut(c_test, model_rt)
    full_spec = analyze_spectrum(res_full["calibrated_codes"], fs=fs, create_plot=False)

    assert full_spec["sndr_dbc"] > raw_spec["sndr_dbc"] + 15.0
    assert full_spec["sfdr_dbc"] > raw_spec["sfdr_dbc"] + 20.0
    assert lut_full["diagnostics"]["entries"] == 2**num_bits
    assert lut_full["diagnostics"]["fit_rmse_lsb"] == pytest.approx(0.0, abs=1e-12)

    # Precomputed compute_inl_from_sine must produce identical LUT
    inl_s, dnl_s, code_s = compute_inl_from_sine(c_cal, num_bits=num_bits)
    lut_pre = fit_inl_lut(inl=inl_s, dnl=dnl_s, code=code_s, num_bits=num_bits, mode="full")
    np.testing.assert_allclose(
        lut_pre["model"]["correction_lsb"], lut_full["model"]["correction_lsb"], atol=1e-14
    )

    # Piecewise-linear LUT on smooth nonlinearity achieves high SNDR with tiny table
    c_cal_sm = _quantize(x_cal, num_bits, k2=0.004, k3=-0.015)
    c_test_sm = _quantize(x_test, num_bits, k2=0.004, k3=-0.015)
    raw_sm = analyze_spectrum(c_test_sm.astype(float), fs=fs, create_plot=False)
    lut_pw = fit_inl_lut(c_cal_sm, stimulus="sine", num_bits=num_bits, mode="piecewise", n_segments=16)
    pw_spec = analyze_spectrum(apply_inl_lut(c_test_sm, lut_pw)["calibrated_codes"], fs=fs, create_plot=False)
    assert lut_pw["diagnostics"]["entries"] == 17
    assert pw_spec["sndr_dbc"] > raw_sm["sndr_dbc"] + 15.0
    assert pw_spec["sndr_dbc"] > 65.0  # Near 11-bit ideal quantization ceiling (~66.5 dB at 0.85 FS)


def test_ramp_histogram_inl_lut_and_out_of_range_flags():
    num_bits = 8
    x_ramp = np.linspace(-0.99, 0.99, 64 * 2**num_bits)
    c_ramp = _quantize(x_ramp, num_bits, k3=-0.03)
    lut_ramp = fit_inl_lut(c_ramp, stimulus="ramp", num_bits=num_bits, mode="full")
    ramp_res = compute_inl_from_ramp(c_ramp, num_bits=num_bits)
    lut_from_pre = fit_inl_lut(inl=ramp_res["inl"], code=ramp_res["code"], num_bits=num_bits, mode="full")
    np.testing.assert_allclose(
        lut_ramp["model"]["correction_lsb"], lut_from_pre["model"]["correction_lsb"], atol=1e-14
    )

    # Out-of-range flagging and shape preservation
    probe = np.array([[0, 128], [255, 300]])
    applied = apply_inl_lut(probe, lut_ramp)
    assert applied["calibrated_codes"].shape == (2, 2)
    assert applied["outside_calibrated_range"][0, 0]  # excluded lower endpoint
    assert not applied["outside_calibrated_range"][0, 1]
    assert applied["outside_calibrated_range"][1, 1]  # above range


def test_inl_lut_validation_errors():
    with pytest.raises(ValueError):
        fit_inl_lut()
    with pytest.raises(ValueError):
        fit_inl_lut(np.arange(10), inl=np.zeros(10), code=np.arange(10))
    with pytest.raises(ValueError):
        fit_inl_lut(np.arange(10), stimulus="chirp")
    with pytest.raises(ValueError):
        fit_inl_lut(np.arange(10), mode="spline")
    with pytest.raises(ValueError):
        fit_inl_lut(inl=np.zeros(5), code=np.array([0, 1, 1, 2, 3]))
    with pytest.raises(ValueError):
        fit_inl_lut(inl=np.zeros(4), code=np.arange(4), code_min=20, code_max=5)
    with pytest.raises(ValueError):
        fit_inl_lut(np.array([0.0, 1.0, np.nan, 2.0]), stimulus="sine")
    with pytest.raises(ValueError):
        apply_inl_lut(np.array([1, 2]), {"model_type": "wrong"})
    with pytest.raises(ValueError):
        # Empty input must STILL validate corrupt/incomplete models
        apply_inl_lut(np.array([]), {"model_type": "inl_lut"})
    with pytest.raises(ValueError):
        apply_inl_lut(
            np.array([1]),
            {"model_type": "inl_lut", "mode": "full", "correction_lsb": [0.0],
             "calibrated_code_min": np.nan, "calibrated_code_max": 1.0,
             "code_min": 0, "code_max": 0},
        )
    with pytest.raises(ValueError):
        lut = fit_inl_lut(inl=np.zeros(4), code=np.arange(4))
        apply_inl_lut(np.array([1.0, np.nan]), lut)


def test_inl_lut_extreme_out_of_range_clamping_bipolar_bounds_and_scalar():
    # Extreme float codes must clamp to the CORRECT LUT edge without int64 wraparound
    lut_neg = fit_inl_lut(inl=[1.0, 2.0, 3.0, 4.0], code=[-10, -9, -8, -7], mode="full")
    assert apply_inl_lut(np.array([1e20]), lut_neg)["correction_lsb"][0] == pytest.approx(4.0)
    assert apply_inl_lut(np.array([-1e20]), lut_neg)["correction_lsb"][0] == pytest.approx(1.0)

    lut_pos = fit_inl_lut(inl=[1.0, 2.0, 3.0, 4.0], code=[10, 11, 12, 13], mode="full")
    assert apply_inl_lut(np.array([-1e20]), lut_pos)["correction_lsb"][0] == pytest.approx(1.0)
    assert apply_inl_lut(np.array([1e20]), lut_pos)["correction_lsb"][0] == pytest.approx(4.0)

    # Bipolar two's-complement codes with num_bits=8 must cover [-128, 127], not [-123, 132]
    signed_codes = np.arange(-123, 123, dtype=int)
    lut_signed = fit_inl_lut(inl=np.zeros_like(signed_codes, dtype=float), code=signed_codes, num_bits=8, mode="full")
    assert lut_signed["model"]["code_min"] == -128
    assert lut_signed["model"]["code_max"] == 127

    # 0-D scalar input still returns 0-D ndarray values
    scalar_res = apply_inl_lut(11, lut_pos)
    assert isinstance(scalar_res["calibrated_codes"], np.ndarray)
    assert scalar_res["calibrated_codes"].ndim == 0
    assert float(scalar_res["calibrated_codes"]) == pytest.approx(13.0)
