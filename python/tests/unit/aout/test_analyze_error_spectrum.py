"""Unit tests for error spectrum analysis with figure generation."""

import pytest
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from adctoolbox import analyze_error_spectrum, find_coherent_frequency
from adctoolbox.siggen import ADC_Signal_Generator


# Create output directory for test figures
output_dir = Path(__file__).parent / "test_output"
output_dir.mkdir(exist_ok=True)


def _assert_error_spectrum_panel(ax, result, title, n_samples, ylabel='Error Spectrum (dB, residual FS)'):
    assert ax.get_title() == title
    assert ax.get_xlabel() == 'Frequency (Hz)'
    assert ax.get_ylabel() == ylabel
    assert len(ax.lines) >= 1
    assert len(ax.lines[0].get_xdata()) > 0
    assert len(ax.lines[0].get_ydata()) > 0
    assert result['error_signal'].shape == (n_samples,)
    assert np.all(np.isfinite(result['error_signal']))
    assert result['error_spectrum_scale'] in {'residual', 'adc_full_scale'}


def test_analyze_error_spectrum_basic():
    """Test error spectrum analysis for thermal noise and nonlinearity."""
    # Setup
    N = 2**14
    Fs = 800e6
    Fin_target = 97e6
    Fin, Fin_bin = find_coherent_frequency(Fs, Fin_target, N)
    A = 0.49
    DC = 0.5

    gen = ADC_Signal_Generator(N=N, Fs=Fs, Fin=Fin, A=A, DC=DC)

    print(f"\n[Config] Fs={Fs/1e6:.0f} MHz, Fin={Fin/1e6:.1f} MHz, Bin={Fin_bin}, N={N}")
    print(f"[Config] A={A:.3f} V, DC={DC:.3f} V")

    # Create 3 test cases
    sig_thermal = gen.apply_thermal_noise(noise_rms=180e-6)
    sig_jitter = gen.apply_thermal_noise(gen.apply_jitter(None, jitter_rms=2e-12), noise_rms=10e-6)
    sig_nonlin = gen.apply_thermal_noise(gen.apply_static_nonlinearity(None, k2=0, k3=0.01), noise_rms=10e-6)

    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Analyze each case
    result1 = analyze_error_spectrum(sig_thermal, fs=Fs, ax=axes[0], title='Thermal Noise')
    result2 = analyze_error_spectrum(sig_jitter, fs=Fs, ax=axes[1], title='Jitter Noise')
    result3 = analyze_error_spectrum(sig_nonlin, fs=Fs, ax=axes[2], title='Static HD3')

    fig.suptitle(f'Error Spectrum Analysis: ADC Non-idealities (Fs={Fs/1e6:.0f} MHz, Fin={Fin/1e6:.1f} MHz)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()

    fig_path = output_dir / 'test_analyze_error_spectrum.png'
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')

    print(f"[Save fig] -> [{fig_path.resolve()}]\n")

    # Verify file was created
    assert fig_path.exists(), f"Figure file not created: {fig_path}"
    assert fig_path.stat().st_size > 0, f"Figure file is empty: {fig_path}"

    assert len(fig.axes) == 3
    for ax, result, title in [
        (axes[0], result1, 'Thermal Noise'),
        (axes[1], result2, 'Jitter Noise'),
        (axes[2], result3, 'Static HD3'),
    ]:
        _assert_error_spectrum_panel(ax, result, title, N)
    plt.close(fig)


def test_analyze_error_spectrum_adc_full_scale_reference():
    """Explicit max_scale_range keeps residual dBFS tied to ADC full scale."""
    N = 4096
    Fs = 100e6
    freq = 37 / N
    t = np.arange(N)
    signal = (
        0.49 * np.sin(2 * np.pi * freq * t)
        + 0.5
        + 1e-3 * np.sin(2 * np.pi * 2 * freq * t)
    )

    residual_ref = analyze_error_spectrum(
        signal,
        fs=Fs,
        frequency=freq,
        create_plot=False,
        max_iterations=0,
    )
    adc_ref = analyze_error_spectrum(
        signal,
        fs=Fs,
        frequency=freq,
        create_plot=False,
        max_iterations=0,
        max_scale_range=(0, 1),
    )

    assert residual_ref['error_spectrum_scale'] == 'residual'
    assert residual_ref['error_spectrum_max_scale_range'] is None
    assert adc_ref['error_spectrum_scale'] == 'adc_full_scale'
    assert adc_ref['error_spectrum_max_scale_range'] == (0, 1)
    assert adc_ref['sig_pwr_dbfs'] < residual_ref['sig_pwr_dbfs'] - 40


def test_analyze_error_spectrum_unipolar_range_no_false_warning_and_scalar_equivalence():
    # Issue #154: zero-centered residuals normalized against unipolar ADC range
    # (0, 1) must NOT trigger spurious overrange warnings, must match equivalent
    # centered scalar peak 0.5 identically, and must still warn on true overrange.
    import warnings

    N = 4096
    Fs = 100e6
    freq = 37 / N
    t = np.arange(N)
    rng = np.random.default_rng(7)
    signal = (
        0.49 * np.sin(2 * np.pi * freq * t)
        + 0.5
        + 0.02 * np.sin(2 * np.pi * 2 * freq * t)
        + 1e-4 * rng.standard_normal(N)
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r_tuple = analyze_error_spectrum(
            signal, fs=Fs, frequency=freq, max_iterations=0, create_plot=False, max_scale_range=(0, 1)
        )
        r_scalar = analyze_error_spectrum(
            signal, fs=Fs, frequency=freq, max_iterations=0, create_plot=False, max_scale_range=0.5
        )
    overrange_warns = [w for w in caught if "max_scale_range" in str(w.message)]
    assert overrange_warns == []
    assert r_tuple['error_spectrum_max_scale_range'] == (0, 1)
    assert r_tuple['sig_pwr_dbfs'] == pytest.approx(r_scalar['sig_pwr_dbfs'], abs=1e-12)
    assert r_tuple['noise_floor_dbfs'] == pytest.approx(r_scalar['noise_floor_dbfs'], abs=1e-12)

    # Truly overrange residual (exceeds ±0.5 half-FSR for (0, 1)) must still warn
    sig_huge_err = signal.copy()
    sig_huge_err[100] += 0.8
    with pytest.warns(RuntimeWarning, match="max_scale_range"):
        analyze_error_spectrum(
            sig_huge_err, fs=Fs, frequency=freq, max_iterations=0, create_plot=False, max_scale_range=(0, 1)
        )

    for bad in (
        0.0, -0.5, True, np.bool_(True), np.array(True),
        (0, True), (False, 1.0), (0j, 1 + 0j), 1 + 0j,
        (1.0, 0.0), (0.0, 0.0), (0.0, 0.5, 1.0),
    ):
        with pytest.raises(ValueError, match="max_scale_range"):
            analyze_error_spectrum(
                signal, fs=Fs, frequency=freq, max_iterations=0, create_plot=False, max_scale_range=bad
            )


def test_analyze_error_spectrum_adc_full_scale_plot_label():
    """The plotted residual spectrum label reflects the full-scale reference."""
    N = 2048
    Fs = 100e6
    freq = 23 / N
    t = np.arange(N)
    signal = (
        0.49 * np.sin(2 * np.pi * freq * t)
        + 0.5
        + 1e-4 * np.sin(2 * np.pi * 2 * freq * t)
    )

    fig, ax = plt.subplots()
    result = analyze_error_spectrum(
        signal,
        fs=Fs,
        frequency=freq,
        ax=ax,
        title='ADC-FS Error Spectrum',
        max_iterations=0,
        max_scale_range=(0, 1),
    )

    _assert_error_spectrum_panel(
        ax,
        result,
        'ADC-FS Error Spectrum',
        N,
        ylabel='Error Spectrum (dBFS)',
    )
    assert result['error_spectrum_scale'] == 'adc_full_scale'
    plt.close(fig)


if __name__ == '__main__':
    """Run analyze_error_spectrum tests standalone"""
    print('='*80)
    print('RUNNING ANALYZE_ERROR_SPECTRUM TESTS')
    print('='*80)

    test_analyze_error_spectrum_basic()

    print('\n' + '='*80)
    print(f'** All analyze_error_spectrum tests completed! **')
    print(f'** Figures saved to: {output_dir.resolve()} **')
    print('='*80)
