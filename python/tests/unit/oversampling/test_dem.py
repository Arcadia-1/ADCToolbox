"""Unit tests for multi-bit DAC DEM / DWA mismatch shaping."""
import numpy as np
import pytest

import adctoolbox
from adctoolbox import dem_select, find_coherent_frequency
from adctoolbox.oversampling import dac_mismatch_output, dwa_select


ALL_METHODS = ("thermometer", "random", "dwa", "bidwa", "filo_dwa", "ldwa", "rdwa", "vq1", "vq2")


def test_public_exports_present():
    assert hasattr(adctoolbox, "dem_select")
    assert "dem_select" in adctoolbox.__all__
    for name in ("dem_select", "dwa_select", "dac_mismatch_output"):
        assert hasattr(adctoolbox.oversampling, name)
        assert name in adctoolbox.oversampling.__all__


@pytest.mark.parametrize("method", ALL_METHODS)
def test_dem_selection_invariants_and_shape(method):
    rng = np.random.default_rng(13)
    m = 16
    codes = rng.integers(0, m + 1, size=256)
    sel = dem_select(codes, m, method=method, seed=42)
    assert sel.shape == (256, m)
    assert sel.dtype == np.int8
    assert set(np.unique(sel)).issubset({0, 1})
    np.testing.assert_array_equal(sel.sum(axis=1), codes)


def test_dwa_select_matches_dem_select_and_first_order_usage_balance():
    rng = np.random.default_rng(5)
    m = 16
    codes = rng.integers(1, m, size=500)
    sel = dwa_select(codes, m)
    np.testing.assert_array_equal(sel, dem_select(codes, m, method="dwa"))
    # Fundamental 1st-order DWA invariant: cumulative usage across all elements differs by <= 1!
    cum = np.cumsum(sel, axis=0)
    max_spread = np.max(cum.max(axis=1) - cum.min(axis=1))
    assert max_spread <= 1


def test_filo_dwa_exact_sequence_and_usage_balance():
    # Verify exact pointer + chain reorder on a small hand-checkable 4-element sequence
    m = 4
    codes = np.array([2, 1, 3, 2, 0, 4, 1, 2])
    sel = dem_select(codes, m, method="filo_dwa")
    np.testing.assert_array_equal(sel.sum(axis=1), codes)
    # Sample 0: elements 0, 1 selected; chain=[0,1,2,3], ptr=0
    np.testing.assert_array_equal(sel[0], [1, 1, 0, 0])
    # Sample 1: ptr=(0+2)%4=2, count=1 -> chain[2]=2 selected; new chain=[2,0,1,3]
    np.testing.assert_array_equal(sel[1], [0, 0, 1, 0])
    # Sample 2: ptr=(2+1)%4=3, count=3 -> wraps: chain[3]=3, chain[0]=2, chain[1]=0
    np.testing.assert_array_equal(sel[2], [1, 0, 1, 1])

    # Long sequence keeps 1st-order cumulative usage bounded (max spread <= 1 on nontrivial runs)
    rng = np.random.default_rng(99)
    long_codes = rng.integers(1, 16, size=400)
    sel_long = dem_select(long_codes, 16, method="filo_dwa")
    cum = np.cumsum(sel_long, axis=0)
    assert np.max(cum.max(axis=1) - cum.min(axis=1)) <= 1
    np.testing.assert_array_equal(sel_long, dem_select(long_codes, 16, method="ldwa"))


def test_dwa_and_vq2_shape_dac_mismatch_out_of_band():
    """On a quantized oversampled sine, DWA and VQ2 push mismatch error strongly out of band."""
    m = 16
    osr = 32
    fs = 1.0
    n = 2**14
    fin, _ = find_coherent_frequency(fs, 0.3 / (2 * osr), n)
    x = 0.7 * np.sin(2.0 * np.pi * fin * np.arange(n))
    codes = np.clip(np.rint((x + 1.0) * 0.5 * m).astype(int), 0, m)

    rng = np.random.default_rng(31)
    unit_weights = 1.0 + 0.015 * rng.standard_normal(m)

    win = np.hanning(n)

    def inband_mismatch_db(method, seq=codes):
        sel = dem_select(seq, m, method=method, seed=7)
        err = dac_mismatch_output(sel, unit_weights=unit_weights)["mismatch_error"]
        # Window non-periodic mismatch sequences so OOB high-pass noise does not leak into band
        fft_pwr = np.abs(np.fft.rfft((err - err.mean()) * win)) ** 2
        bw_bin = n // (2 * osr)
        return 10.0 * np.log10(np.sum(fft_pwr[3 : bw_bin + 1]) + 1e-300)

    e_therm = inband_mismatch_db("thermometer")
    e_rand = inband_mismatch_db("random")
    e_dwa = inband_mismatch_db("dwa")
    e_bidwa = inband_mismatch_db("bidwa")
    e_filo = inband_mismatch_db("filo_dwa")
    e_vq2 = inband_mismatch_db("vq2")

    assert e_rand < e_therm - 10.0
    assert e_dwa < e_rand - 15.0
    assert e_bidwa < e_rand - 12.0
    assert e_filo < e_rand - 15.0
    assert e_vq2 < e_dwa - 3.0

    # On a dithered/DSM-like wideband code stream at OSR=64, 2nd-order VQ2 (gain=1.0)
    # achieves deeper in-band suppression than 1st-order DWA.
    rng_w = np.random.default_rng(101)
    dithered_codes = np.clip(
        np.rint((x + 0.12 * rng_w.standard_normal(n) + 1.0) * 0.5 * m).astype(int), 0, m
    )
    err_dwa_d = dac_mismatch_output(dem_select(dithered_codes, m, method="dwa"), unit_weights=unit_weights)["mismatch_error"]
    err_vq2_d = dac_mismatch_output(dem_select(dithered_codes, m, method="vq2", gain=1.0), unit_weights=unit_weights)["mismatch_error"]
    bw64 = n // (2 * 64)
    p_dwa = 10.0 * np.log10(np.sum(np.abs(np.fft.rfft((err_dwa_d - err_dwa_d.mean()) * win))[3 : bw64 + 1] ** 2) + 1e-300)
    p_vq2 = 10.0 * np.log10(np.sum(np.abs(np.fft.rfft((err_vq2_d - err_vq2_d.mean()) * win))[3 : bw64 + 1] ** 2) + 1e-300)
    assert p_vq2 < p_dwa - 10.0


def test_dac_mismatch_output_properties_and_validation():
    sel = dem_select([0, 2, 4, 2, 0], 4, method="thermometer")
    res = dac_mismatch_output(sel, unit_weights=np.array([1.02, 0.98, 1.01, 0.99]))
    assert res["output"].shape == (5,)
    assert res["transitions_per_sample"] == pytest.approx(2.0)
    # Zero mismatch at code 0 and full-scale code 4 (because mean weight == 1.0)
    assert res["mismatch_error"][0] == pytest.approx(0.0, abs=1e-15)
    assert res["mismatch_error"][2] == pytest.approx(0.0, abs=1e-15)

    with pytest.raises(ValueError):
        dem_select([0, 5], 4)
    with pytest.raises(ValueError):
        dem_select([0, 1], 0)
    with pytest.raises(ValueError):
        dem_select([0, 1], 4, method="unknown")
    with pytest.raises(ValueError):
        dem_select([0, 1.5], 4)
    with pytest.raises(ValueError):
        dem_select([True, False], 4)
    with pytest.raises(ValueError):
        dem_select(np.array([1e20]), 4)
    with pytest.raises(ValueError):
        dem_select([0, 1], 4, method="rdwa", period=1.9)
    with pytest.raises(ValueError):
        dem_select([0, 1], 4, method="rdwa", period=True)
    with pytest.raises(ValueError):
        dac_mismatch_output(sel, unit_weights=np.ones(3))
    with pytest.raises(ValueError):
        dac_mismatch_output(sel, unit_weights=np.ones((2, 2)))
    with pytest.raises(ValueError):
        dac_mismatch_output(sel, sigma=-0.01)


def test_bidwa_strict_alternation_and_rdwa_first_order_shaping():
    # Bi-DWA must alternate Forward (even n) and Reverse (odd n) from sample 0
    sel_bi = dem_select([1, 1, 1, 1], 4, method="bidwa")
    np.testing.assert_array_equal(
        sel_bi,
        np.array([
            [1, 0, 0, 0],  # n=0 forward ptr 0
            [0, 0, 0, 1],  # n=1 reverse ptr 0 -> element 3
            [0, 1, 0, 0],  # n=2 forward ptr 1
            [0, 0, 1, 0],  # n=3 reverse ptr 1 -> element 2
        ], dtype=np.int8),
    )

    # Issue #152: RDWA with default parameters (period=16, pattern_count=8) must
    # maintain global cumulative usage spread <= 1 AND preserve 1st-order
    # mismatch-shaping slope (~-30 dB/dec integrated in-band power, >= 20 dB/dec).
    n_long, m = 1 << 16, 8
    idx = np.arange(n_long)
    rng_c = np.random.default_rng(7)
    codes_sine = np.clip(
        np.rint(m / 2 * (1 + 0.8 * np.sin(2 * np.pi * 3.0 * idx / n_long)) + 0.3 * rng_c.standard_normal(n_long)),
        0,
        m,
    ).astype(int)
    w = 1.0 + 0.02 * np.random.default_rng(11).standard_normal(m)
    w = w - w.mean() + 1.0

    sel_rdwa = dem_select(codes_sine, m, method="rdwa", period=16, pattern_count=8, seed=1)
    cum = np.cumsum(sel_rdwa, axis=0)
    assert np.max(cum.max(axis=1) - cum.min(axis=1)) <= 1

    # Verify true 1st-order shaping slope between OSR=32 and OSR=512
    err_rdwa = dac_mismatch_output(sel_rdwa, w)["mismatch_error"]
    win = np.hanning(n_long)
    spec = np.abs(np.fft.rfft(err_rdwa * win)) ** 2
    total_ac = float(np.sum(spec[1:]))
    ib_32 = 10.0 * np.log10(float(np.sum(spec[1 : max(2, n_long // (2 * 32))])) / total_ac)
    ib_128 = 10.0 * np.log10(float(np.sum(spec[1 : max(2, n_long // (2 * 128))])) / total_ac)
    ib_512 = 10.0 * np.log10(float(np.sum(spec[1 : max(2, n_long // (2 * 512))])) / total_ac)
    slope_db_per_dec = (ib_32 - ib_512) / np.log10(512.0 / 32.0)
    assert slope_db_per_dec > 25.0, f"RDWA lost 1st-order shaping: slope={slope_db_per_dec:.1f} dB/dec"
    assert ib_128 < -45.0, f"RDWA OSR=128 in-band mismatch too high: {ib_128:.2f} dB"

    # pattern_count=1 reduces bit-for-bit to DWA under that single permutation
    sel_p1 = dem_select(codes_sine[:512], m, method="rdwa", period=16, pattern_count=1, seed=9)
    perm0 = np.random.default_rng(9).permutation(m)
    sel_dwa = dem_select(codes_sine[:512], m, method="dwa")
    expected_p1 = np.zeros_like(sel_dwa)
    expected_p1[:, perm0] = sel_dwa
    np.testing.assert_array_equal(sel_p1, expected_p1)

    # Empty codes in RDWA must not advance caller's RNG state
    rng_a = np.random.default_rng(123)
    rng_b = np.random.default_rng(123)
    out_empty = dem_select([], 8, method="rdwa", rng=rng_a)
    assert out_empty.shape == (0, 8)
    assert rng_a.random() == rng_b.random()
