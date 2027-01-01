"""Smoke tests that actually run every code example shown in the bundled
`adctoolbox-user-guide` skill.

Background — Issue #11 + the user-guide-skill-revamp PR (#13) shipped doc
examples that didn't match the real API (made-up params like `Fin=`,
`n_bits=`; wrong return keys like `metrics["SNDR"]` instead of
`metrics["sndr_dbc"]`). The eval used during the revamp only scored text
similarity from subagents — nothing actually imported and called the
code.

These tests are the real fence: if a future SKILL.md / advanced-debug.md
example diverges from the API again, this file fails.

Each test mirrors a code block from one of:
- `python/src/adctoolbox/_bundled_skills/skills/adctoolbox-user-guide/SKILL.md`
- `.../adctoolbox-user-guide/references/advanced-debug.md`
- `.../adctoolbox-user-guide/references/api-quickref.md`
"""

import numpy as np
import pytest


def test_skill_oversampling_calibration_options():
    """Run the OSR calls documented in SKILL.md and the API quick reference."""
    from pathlib import Path
    from adctoolbox import calibrate_weight_sine
    from adctoolbox.calibration import calibrate_weight_sine_lite, scale_calibration_output
    import adctoolbox

    n = np.arange(4096)
    freq = 31 / len(n)
    code = np.floor(256 * (0.5 + 0.35 * np.sin(2 * np.pi * freq * n + 1.2))).astype(int)
    bits = (code[:, None] >> np.arange(7, -1, -1)) & 1
    result = calibrate_weight_sine(bits, freq=freq, osr=16)
    result_deep = calibrate_weight_sine(bits, freq=freq, osr=16, filter_stopband_db=140)
    weights_fast = calibrate_weight_sine_lite(bits, freq, osr=16)
    weights_deep = calibrate_weight_sine_lite(bits, freq, osr=16, filter_stopband_db=140)
    scaled = scale_calibration_output(result, target_weights=2.0 ** np.arange(7, -1, -1))
    assert result["calibrated_signal"][0].shape == n.shape
    assert weights_fast.shape == (8,)
    assert weights_deep.shape == (8,)
    assert np.isfinite(result["inband_snr_db"])
    assert np.isfinite(result["inband_enob"])
    assert scaled["inband_snr_db"] == result["inband_snr_db"]
    cf = result["calibration_filter"]
    assert cf["osr"] == 16
    assert cf["inband_condition_number"] > 0
    assert 0.0 < cf["inband_min_retention_ratio"] <= 1.05
    assert cf["inband_unobservable_bits"].size == 0
    assert cf["inband_rank_deficient"] is False
    assert cf["requested_stopband_db"] is None
    assert result_deep["calibration_filter"]["requested_stopband_db"] == 140.0
    assert result_deep["calibration_filter"]["stopband_db"] >= 140.0
    examples_root = Path(adctoolbox.__file__).resolve().parent / "examples" / "10_oversampling"
    assert (examples_root / "exp_o04_inband_weight_calibration.py").exists()
    assert (examples_root / "exp_o05_oversampling_calibration_limits_and_diagnostics.py").exists()


def test_dither_quickref_public_calls():
    """The short Dither recipe in references/api-quickref.md."""
    from adctoolbox import DitherGainTracker, DitherHDCTracker
    from adctoolbox.calibration import apply_dither_gain

    pn = np.tile([-1., 1.], 512)
    coarse = np.zeros(len(pn))
    backend = 3.9*.0625*pn
    backend_code = np.floor((backend+1)*2048)
    tracker = DitherGainTracker(probe_amplitude=.0625, initial_gain=4.,
                                backend_bits=12, gain_bounds=(3., 5.))
    result = tracker.process(coarse, backend, pn, backend_code)
    assert result['calibrated_signal'].shape == backend.shape
    assert result['status'] == 'updated'
    np.testing.assert_allclose(apply_dither_gain(
        coarse, backend, pn, gain_estimate=3.9, probe_amplitude=.0625,
    )['calibrated_signal'], 0., atol=1e-15)

    pn_signs = np.random.default_rng(71).choice([-1, 1], (1024, 3))
    backend = 2*.2/3*pn_signs.sum(axis=1)
    stage_code = np.zeros(1024)
    selection = np.random.default_rng(72).choice([-1, 1], 1024)
    backend_rails = np.zeros(1024, dtype=bool)
    tracker = DitherHDCTracker()
    corrected = tracker.process(backend, pn_signs, stage_code, selection,
                                backend_rails, learn=True)['calibrated_signal']
    np.testing.assert_allclose(corrected, 0., atol=2e-7)
    tracker.process(backend, pn_signs, stage_code, selection, backend_rails, learn=False)
    tracker.reset()

    # A stage without DAC role swapping skips the mismatch extension.
    fixed_roles = DitherHDCTracker(estimate_dac_mismatch=False)
    fixed_roles.process(backend, pn_signs, stage_code, None, backend_rails)


def test_new_calibration_and_dem_quickref_calls():
    """Exercise the INL-LUT, Split-ADC, DEM/DWA, and TI-background quickref APIs."""
    from pathlib import Path
    import adctoolbox
    from adctoolbox import (
        SplitADCCalibrator,
        apply_inl_lut,
        calibrate_weight_split_adc,
        dem_select,
        fit_inl_lut,
    )
    from adctoolbox.models import sar_convert, sar_ideal_weights
    from adctoolbox.oversampling import dac_mismatch_output, dwa_select
    from adctoolbox.timeinterleave import (
        TIBackgroundCalibrator,
        estimate_skew_direction_mad,
        estimate_skew_msd,
    )

    # 1. INL-LUT
    lut = fit_inl_lut(inl=[0.0, 0.2, -0.1, 0.0], code=[0, 1, 2, 3], mode="full")
    applied = apply_inl_lut(np.array([0, 1, 2, 3]), lut)
    assert applied["calibrated_codes"].shape == (4,)

    # 2. Split-ADC
    w_nom = sar_ideal_weights(6, redundant_bit=1)
    rng = np.random.default_rng(7)
    x = rng.uniform(-0.8, 0.8, size=256)
    ba = sar_convert(x + 0.03, w_nom, quant_range=(-1.0, 1.0))
    bb = sar_convert(x - 0.03, w_nom, quant_range=(-1.0, 1.0))
    batch = calibrate_weight_split_adc(ba, bb, w_nom)
    assert batch["weights_a"].shape == w_nom.shape
    tracker = SplitADCCalibrator(w_nom, method="rls")
    assert tracker.process(ba, bb)["calibrated_signal"].shape == (256,)

    # 3. DEM / DWA
    codes = rng.integers(0, 9, size=64)
    sel = dwa_select(codes, 8)
    assert sel.shape == (64, 8)
    assert np.array_equal(sel, dem_select(codes, 8, method="dwa"))
    assert dac_mismatch_output(sel, sigma=0.01, seed=1)["output"].shape == (64,)

    # 4. TI background
    ti_x = 0.5 * np.sin(2.0 * np.pi * 0.13 * np.arange(256))
    assert estimate_skew_direction_mad(ti_x, 4)["skew_sign"].shape == (4,)
    assert estimate_skew_msd(ti_x, 4, fs=1e9)["skew"].shape == (4,)
    ti_cal = TIBackgroundCalibrator(M=4, fs=1e9)
    assert ti_cal.process(ti_x)["calibrated_signal"].shape == (256,)

    # Verify packaged example files referenced in example-map.md exist
    ex_root = Path(adctoolbox.__file__).resolve().parent / "examples"
    for rel in (
        "08_time_interleave/exp_ti03_background_ti_calibration.py",
        "10_oversampling/exp_o06_dwa_dem_vs_calibration.py",
        "11_calibration/exp_cal01_dither_background.py",
        "11_calibration/exp_cal08_hdc_background.py",
        "11_calibration/exp_cal13_split_adc_background.py",
        "12_foreground/exp_cal03_foreground_poly_vs_mlp.py",
        "12_foreground/exp_cal11_combined_bitweight_and_nonlin.py",
        "12_foreground/exp_cal12_inl_lut_calibration.py",
    ):
        assert (ex_root / rel).is_file()


# ----------------------------------------------------------------------
# Shared fixture — a small synthetic dout/aout pair used by most tests
# ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def synth_capture():
    """8-bit, 4096-sample coherent sine — small enough to be fast,
    large enough that all analysis APIs accept it."""
    from adctoolbox.siggen import ADC_Signal_Generator
    from adctoolbox import find_coherent_frequency

    n_samples = 4096
    fs = 100e6
    n_bits = 8
    fin_target = 5e6
    fin_actual, _ = find_coherent_frequency(fs, fin_target, n_samples)

    gen = ADC_Signal_Generator(N=n_samples, Fs=fs, Fin=fin_actual, A=0.45, DC=0.5)
    aout = gen.get_clean_signal()
    aout = gen.apply_thermal_noise(noise_rms=1e-4, input_signal=aout)
    dout_codes_signal = gen.apply_quantization_noise(
        n_bits=n_bits, quant_range=(0.0, 1.0), input_signal=aout
    )

    code_levels = np.round((dout_codes_signal - 0.0) / (1.0 / (2 ** n_bits))).astype(int)
    code_levels = np.clip(code_levels, 0, 2 ** n_bits - 1)
    bits = np.array([
        [(c >> b) & 1 for b in range(n_bits - 1, -1, -1)]
        for c in code_levels
    ])

    return {
        "aout": aout.astype(float),
        "bits": bits,
        "fs": fs,
        "fin_actual": fin_actual,
        "n_bits": n_bits,
        "n_samples": n_samples,
        "freq_norm": fin_actual / fs,
    }


# ----------------------------------------------------------------------
# SKILL.md §3 — basic spectrum workflow
# ----------------------------------------------------------------------

def test_skill_md_section_3_spectrum_workflow(synth_capture):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from adctoolbox import (
        analyze_spectrum,
        analyze_spectrum_polar,
        find_coherent_frequency,
        fit_sine_4param,
    )
    from adctoolbox.fundamentals import validate_aout_data, validate_dout_data
    from adctoolbox.spectrum import compute_spectrum

    aout = synth_capture["aout"]
    bits = synth_capture["bits"]
    fs = synth_capture["fs"]
    n_samples = synth_capture["n_samples"]

    validate_aout_data(aout)
    validate_dout_data(bits)

    fin_hz, k = find_coherent_frequency(fs, 5e6, n_samples)
    assert isinstance(k, (int, np.integer))
    assert fin_hz > 0

    metrics = analyze_spectrum(aout, fs=fs, create_plot=False)
    assert {"sndr_dbc", "sfdr_dbc", "enob"} <= set(metrics.keys())
    assert metrics["enob"] > 0

    fig, axes = plt.subplots(3, 1)
    traces = [aout, aout, aout]
    for ax, trace in zip(axes, traces):
        m_ax = analyze_spectrum(trace, fs=fs, create_plot=True, ax=ax)
        assert {"sndr_dbc", "sfdr_dbc", "enob"} <= set(m_ax.keys())
    plt.close(fig)

    polar = analyze_spectrum_polar(aout, fs=fs, create_plot=False)
    assert "sndr_dbc" in polar

    full = compute_spectrum(aout, fs=fs)
    assert {"metrics", "plot_data"} <= set(full.keys())
    assert "freq" in full["plot_data"]

    fit = fit_sine_4param(aout)
    assert 0.0 <= fit["frequency"] <= 0.5
    assert {"amplitude", "phase", "dc_offset", "rmse"} <= set(fit.keys())

    # Lean SNDR path (also documented in §3)
    from adctoolbox.spectrum import quick_sndr
    m = quick_sndr(aout, fs=fs)
    assert set(m.keys()) == {"sndr_dbc", "enob"}
    assert m["enob"] > 0
    m_auto = quick_sndr(aout, fs=fs, side_bin="auto")
    assert set(m_auto.keys()) == {"sndr_dbc", "enob"}
    assert m_auto["enob"] > 0
    m_rect = quick_sndr(aout, fs=fs, win_type='rectangular')
    assert set(m_rect.keys()) == {"sndr_dbc", "enob"}

    # Virtuoso-style entry point (also §3); no-plot path to avoid GUI in CI
    from adctoolbox.spectrum import analyze_spectrum_virtuoso
    m_v = analyze_spectrum_virtuoso(aout, fs=fs, create_plot=False)
    assert {"sndr_dbc", "sfdr_dbc", "enob"} <= set(m_v.keys())


# ----------------------------------------------------------------------
# SKILL.md §4 — basic digital calibration
# ----------------------------------------------------------------------

def test_skill_md_section_4_calibration(synth_capture):
    from adctoolbox import calibrate_weight_sine
    from adctoolbox.calibration import calibrate_weight_sine_lite, scale_calibration_output

    bits = synth_capture["bits"]
    freq_norm = synth_capture["freq_norm"]
    nominal_weights = 2.0 ** np.arange(bits.shape[1] - 1, -1, -1)

    full = calibrate_weight_sine(bits, freq=freq_norm)
    assert "weight" in full
    assert full["scale_convention"] == "solver_unit_sine"
    assert isinstance(full["weight"], np.ndarray)
    full_adc = scale_calibration_output(full, target_weights=nominal_weights)
    assert full_adc["scale_convention"] == "adc_reference_scale"
    assert np.isclose(np.sum(full_adc["weight"]), np.sum(nominal_weights))

    fast = calibrate_weight_sine_lite(bits, freq_norm)
    assert isinstance(fast, np.ndarray)
    assert fast.ndim == 1
    assert len(fast) == bits.shape[1]


# ----------------------------------------------------------------------
# advanced-debug.md — dashboards
# ----------------------------------------------------------------------

def test_advanced_dashboards(synth_capture, tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from adctoolbox.toolset import generate_aout_dashboard, generate_dout_dashboard

    aout = synth_capture["aout"]
    bits = synth_capture["bits"]
    fs = synth_capture["fs"]
    fin_actual = synth_capture["fin_actual"]
    freq_norm = synth_capture["freq_norm"]

    fig_a, axes_a = generate_aout_dashboard(
        aout, fs=fs, freq=fin_actual, output_path=str(tmp_path / "aout.png")
    )
    fig_d, axes_d = generate_dout_dashboard(
        bits, freq=freq_norm, output_path=str(tmp_path / "dout.png")
    )
    assert (tmp_path / "aout.png").exists()
    assert (tmp_path / "dout.png").exists()


# ----------------------------------------------------------------------
# advanced-debug.md — phase-plane
# ----------------------------------------------------------------------

def test_advanced_phase_plane(synth_capture):
    import matplotlib
    matplotlib.use("Agg")
    from adctoolbox.aout import analyze_phase_plane, analyze_error_phase_plane

    aout = synth_capture["aout"]
    fs = synth_capture["fs"]

    pp = analyze_phase_plane(aout, fs=fs, create_plot=False)
    assert "lag" in pp and "outliers" in pp

    epp = analyze_error_phase_plane(aout, fs=fs, create_plot=False)
    assert {"residual", "fitted_params"} <= set(epp.keys())


# ----------------------------------------------------------------------
# advanced-debug.md — bit-level / overflow / enob sweep / radix
# ----------------------------------------------------------------------

def test_advanced_bit_level(synth_capture):
    import matplotlib
    matplotlib.use("Agg")
    from adctoolbox import (
        analyze_bit_activity,
        analyze_overflow,
        analyze_enob_sweep,
        analyze_weight_radix,
        calibrate_weight_sine,
    )

    bits = synth_capture["bits"]
    freq_norm = synth_capture["freq_norm"]

    activity = analyze_bit_activity(bits, create_plot=False)
    assert isinstance(activity, np.ndarray)
    assert activity.shape == (bits.shape[1],)

    weight_dict = calibrate_weight_sine(bits, freq=freq_norm)
    weights = weight_dict["weight"]

    rmin, rmax, ovf0, ovf1 = analyze_overflow(bits, weights, create_plot=False)
    assert all(isinstance(arr, np.ndarray) for arr in (rmin, rmax, ovf0, ovf1))

    enob_sweep, n_bits_vec = analyze_enob_sweep(
        bits, freq=freq_norm, create_plot=False
    )
    assert enob_sweep.shape == n_bits_vec.shape

    radix_info = analyze_weight_radix(weights, create_plot=False)
    assert {"radix", "wgtsca", "effres"} <= set(radix_info.keys())


# ----------------------------------------------------------------------
# advanced-debug.md — static nonlinearity
# ----------------------------------------------------------------------

def test_advanced_static_nonlinearity(synth_capture):
    from adctoolbox import fit_static_nonlin

    aout = synth_capture["aout"]

    k2, k3, fitted_sine, fitted_transfer = fit_static_nonlin(aout, order=3)
    assert isinstance(fitted_sine, np.ndarray)
    assert isinstance(fitted_transfer, tuple)
    assert len(fitted_transfer) == 2


def test_advanced_ramp_inl_dnl():
    from adctoolbox import analyze_inl_from_ramp

    codes = np.repeat(np.arange(16), 8)
    result = analyze_inl_from_ramp(codes, num_bits=4, create_plot=False)

    assert {"dnl_pp", "inl_pp", "missing_codes"} <= set(result.keys())
    assert result["dnl_pp"] == pytest.approx(0.0)
    assert result["inl_pp"] == pytest.approx(0.0)
    assert result["missing_codes"].size == 0


# ----------------------------------------------------------------------
# advanced-debug.md — cap-to-weight
# ----------------------------------------------------------------------

def test_advanced_cap_to_weight():
    from adctoolbox.fundamentals import convert_cap_to_weight

    n_bits = 6
    caps_bit = np.array([2 ** i for i in range(n_bits)], dtype=float)
    caps_bridge = np.zeros(n_bits, dtype=float)
    caps_parasitic = np.zeros(n_bits, dtype=float)

    weights, c_total = convert_cap_to_weight(caps_bit, caps_bridge, caps_parasitic)
    assert isinstance(weights, np.ndarray)
    assert c_total > 0


# ----------------------------------------------------------------------
# api-quickref.md — flat-export presence (one big import sanity check)
# ----------------------------------------------------------------------

def test_api_quickref_flat_imports_resolve():
    from adctoolbox import (
        analyze_spectrum, analyze_spectrum_polar, sweep_performance_vs_osr,
        find_coherent_frequency, estimate_frequency, fit_sine_4param,
        calibrate_weight_sine, calibrate_weight_split_adc, SplitADCCalibrator,
        fit_inl_lut, apply_inl_lut, DitherGainTracker, DitherHDCTracker,
        analyze_error_by_value, analyze_error_by_phase,
        analyze_error_pdf, analyze_error_spectrum,
        analyze_error_autocorr, analyze_error_envelope_spectrum,
        analyze_inl_from_sine, analyze_inl_from_ramp,
        analyze_decomposition_time, analyze_decomposition_polar,
        fit_static_nonlin,
        analyze_bit_activity, analyze_overflow,
        analyze_weight_radix, analyze_enob_sweep,
        ifilter, ntf_analyzer, dem_select,
    )
    # Each should be a callable / class
    locals_dict = locals()
    for name, obj in locals_dict.items():
        assert callable(obj), f"{name} is not callable"


def test_api_quickref_submodule_imports_resolve():
    from adctoolbox.siggen import ADC_Signal_Generator
    from adctoolbox.calibration import calibrate_weight_sine_lite, scale_calibration_output
    from adctoolbox.fundamentals import (
        validate_aout_data, validate_dout_data, convert_cap_to_weight,
        calculate_walden_fom, calculate_schreier_fom,
        calculate_thermal_noise_limit, calculate_jitter_limit,
        db_to_mag, mag_to_db, db_to_power, power_to_db,
        snr_to_enob, enob_to_snr, snr_to_nsd, nsd_to_snr,
        bin_to_freq, freq_to_bin, fold_frequency_to_nyquist,
        vpp_for_target_dbfs,
    )
    from adctoolbox.models import (
        sar_ideal_weights, sar_apply_cap_mismatch, sar_convert, sar_reconstruct,
    )
    from adctoolbox.dout import plot_residual_scatter
    from adctoolbox.aout import (
        analyze_phase_plane, analyze_error_phase_plane, compute_inl_from_ramp
    )
    from adctoolbox.spectrum import compute_spectrum, quick_sndr, analyze_spectrum_virtuoso
    from adctoolbox.toolset import (
        generate_aout_dashboard, generate_dout_dashboard
    )
    for obj in (
        ADC_Signal_Generator, calibrate_weight_sine_lite, scale_calibration_output,
        validate_aout_data, validate_dout_data, convert_cap_to_weight,
        calculate_walden_fom, calculate_schreier_fom,
        calculate_thermal_noise_limit, calculate_jitter_limit,
        db_to_mag, mag_to_db, db_to_power, power_to_db,
        snr_to_enob, enob_to_snr, snr_to_nsd, nsd_to_snr,
        bin_to_freq, freq_to_bin, fold_frequency_to_nyquist, vpp_for_target_dbfs,
        sar_ideal_weights, sar_apply_cap_mismatch, sar_convert, sar_reconstruct,
        plot_residual_scatter,
        analyze_phase_plane, analyze_error_phase_plane, compute_inl_from_ramp,
        compute_spectrum, quick_sndr, analyze_spectrum_virtuoso,
        generate_aout_dashboard, generate_dout_dashboard,
    ):
        assert callable(obj)


def test_calibration_workflow_skill_supervised_snippet():
    from adctoolbox.calibration import (
        build_calibration_features, fit_calibration_polynomial,
        fit_calibration_mlp, apply_calibration,
    )
    rng = np.random.default_rng(11)
    training_reference, validation_reference, test_reference = [rng.uniform(-.8, .8, 256) for _ in range(3)]
    training_output, validation_output, test_output = [x+.03*x**3 for x in
        (training_reference, validation_reference, test_reference)]
    train = build_calibration_features(training_output, history=3)
    valid = build_calibration_features(validation_output, history=3)
    test = build_calibration_features(test_output, history=3)
    train_reference = training_reference[train['sample_indices']]
    valid_reference = validation_reference[valid['sample_indices']]
    poly = fit_calibration_polynomial(train, train_reference, degree=3)
    mlp = fit_calibration_mlp(train, train_reference,
        validation_features=valid, validation_reference=valid_reference,
        hidden_units=16, max_iterations=200, seed=11)
    corrected = apply_calibration(test, poly['model'])
    corrected_mlp = apply_calibration(test, mlp['model'])
    assert corrected['calibrated_signal'].shape == corrected_mlp['calibrated_signal'].shape == (253,)
    assert np.isfinite(corrected_mlp['calibrated_signal']).all()
