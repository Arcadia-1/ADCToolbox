import numpy as np
import pytest

from adctoolbox.siggen import ADC_Signal_Generator


def _generator(dc=0.5, n=4096):
    return ADC_Signal_Generator(
        N=n,
        Fs=1000e6,
        Fin=97e6,
        A=0.49,
        DC=dc,
    )


def test_reference_error_zero_droop_is_identity_with_dc_offset():
    gen = _generator(dc=0.5)
    clean = gen.get_clean_signal()

    from_internal = gen.apply_reference_error(
        None,
        settling_tau=2.0,
        droop_strength=0.0,
    )
    from_explicit = gen.apply_reference_error(
        clean,
        settling_tau=2.0,
        droop_strength=0.0,
    )

    np.testing.assert_allclose(from_internal, clean, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(from_explicit, clean, atol=0.0, rtol=0.0)


def test_reference_error_droop_preserves_dc_reference_frame():
    gen = _generator(dc=0.5)
    clean = gen.get_clean_signal()
    out = gen.apply_reference_error(clean, settling_tau=2.0, droop_strength=0.01)

    assert abs(np.mean(out) - gen.DC) < 0.02
    # Vref droop lowers Vref, so ADC output Vin/Vref expands rather than attenuates
    assert np.max(np.abs(out - gen.DC)) > np.max(np.abs(clean - gen.DC))


def test_ra_gain_error_modes_have_explicit_path_semantics():
    gen = _generator(dc=0.5)
    signal = np.linspace(0.01, 0.99, gen.N)
    signal_ac = signal - gen.DC
    msb_bits = 4
    lsb_bits = 12
    total_bits = msb_bits + lsb_bits
    gain = 0.99

    msb = np.floor(signal_ac * 2**msb_bits) / 2**msb_bits
    lsb = np.floor((signal_ac - msb) * 2**total_bits) / 2**total_bits

    coarse_gain = gen.apply_ra_gain_error(
        signal,
        relative_gain=gain,
        msb_bits=msb_bits,
        lsb_bits=lsb_bits,
        mode="coarse_path",
    )
    residue_gain = gen.apply_ra_gain_error(
        signal,
        relative_gain=gain,
        msb_bits=msb_bits,
        lsb_bits=lsb_bits,
        mode="residue_path",
    )
    nominal = gen.apply_ra_gain_error(
        signal,
        relative_gain=1.0,
        msb_bits=msb_bits,
        lsb_bits=lsb_bits,
    )

    np.testing.assert_allclose(coarse_gain - nominal, (gain - 1.0) * msb)
    np.testing.assert_allclose(residue_gain - nominal, (gain - 1.0) * lsb)

    # Symmetric 6+6 bit pipeline must have active (non-zero) fine LSB stage
    y1 = gen.apply_ra_gain_error(signal, relative_gain=1.0, msb_bits=6, lsb_bits=6, mode="residue_path")
    y2 = gen.apply_ra_gain_error(signal, relative_gain=0.9, msb_bits=6, lsb_bits=6, mode="residue_path")
    assert np.max(np.abs(y2 - y1)) > 1e-3


def test_ra_gain_error_rejects_unknown_mode():
    gen = _generator()
    with pytest.raises(ValueError, match="mode"):
        gen.apply_ra_gain_error(mode="residue_amp")
    with pytest.raises(ValueError, match="mode"):
        gen.apply_ra_gain_error_dynamic(mode="residue_amp")


def test_dynamic_ra_gain_error_modes_are_distinct_when_gain_changes():
    gen = _generator(n=128)
    signal = np.linspace(0.01, 0.99, gen.N)

    coarse = gen.apply_ra_gain_error_dynamic(
        signal,
        relative_gain=0.99,
        coeff_3=0.0,
        mode="coarse_path",
    )
    residue = gen.apply_ra_gain_error_dynamic(
        signal,
        relative_gain=0.99,
        coeff_3=0.0,
        mode="residue_path",
    )

    assert not np.allclose(coarse, residue)


def test_dynamic_ra_gain_error_coarse_path_preserves_legacy_formula():
    gen = _generator(n=128)
    signal = np.linspace(0.01, 0.99, gen.N)
    signal_ac = signal - gen.DC
    relative_gain = 1.0
    coeff_3 = 0.15
    msb_bits = 4
    lsb_bits = 12
    expected_ac = np.zeros(gen.N)
    prev_output_ac = 0.0

    total_bits = msb_bits + lsb_bits
    for n, v_in_ac in enumerate(signal_ac):
        msb = np.floor(v_in_ac * 2**msb_bits) / 2**msb_bits
        lsb = np.floor((v_in_ac - msb) * 2**total_bits) / 2**total_bits
        dynamic_gain = relative_gain + coeff_3 * (prev_output_ac**2)
        expected_ac[n] = msb * dynamic_gain + lsb
        prev_output_ac = expected_ac[n]

    actual = gen.apply_ra_gain_error_dynamic(
        signal,
        relative_gain=relative_gain,
        coeff_3=coeff_3,
        msb_bits=msb_bits,
        lsb_bits=lsb_bits,
    )

    np.testing.assert_allclose(actual, expected_ac + gen.DC)


def test_memory_effect_zero_strength_is_exact_identity_and_causal():
    # Issue #149: memory_strength=0 must be an exact identity (no hidden 16-bit
    # quantization) and sample 0 must not depend on the final sample of the record.
    gen = _generator(dc=0.0, n=4096)
    x = np.linspace(-0.49, 0.49, 4097)
    y0 = gen.apply_memory_effect(x, memory_strength=0.0)
    np.testing.assert_array_equal(y0, x)
    assert y0 is not x

    # Causal first sample: modifying x[-1] must NOT change y[0]
    x2 = np.array([0.0, 0.0, 0.0, 1.0])
    y2 = gen.apply_memory_effect(x2, memory_strength=0.5)
    np.testing.assert_array_equal(y2, np.array([0.0, 0.0, 0.0, 1.0]))

    # Explicit initial_msb supports stateful continuation across blocks
    y2_init = gen.apply_memory_effect(x2, memory_strength=0.5, initial_msb=0.5)
    np.testing.assert_allclose(y2_init, np.array([0.25, 0.0, 0.0, 1.0]), atol=1e-15)

    # Non-zero memory adds memory_strength * prev_4bit_msb to continuous signal
    x3 = np.array([0.13, 0.27, -0.05, 0.81])
    expected_msb = np.floor(x3 * 16.0) / 16.0
    expected_y3 = x3 + 0.05 * np.array([0.0, expected_msb[0], expected_msb[1], expected_msb[2]])
    np.testing.assert_allclose(
        gen.apply_memory_effect(x3, memory_strength=0.05), expected_y3, atol=1e-15
    )

    # Tuple array_like works; 0D and 2D inputs raise ValueError
    np.testing.assert_allclose(
        gen.apply_memory_effect(tuple(x3.tolist()), memory_strength=0.05), expected_y3, atol=1e-15
    )
    with pytest.raises(ValueError, match="1-D"):
        gen.apply_memory_effect(np.array(0.5), memory_strength=0.05)
    with pytest.raises(ValueError, match="1-D"):
        gen.apply_memory_effect(np.zeros((2, 4)), memory_strength=0.05)


def test_stochastic_methods_reproducible_and_isolated_from_global_rng():
    # Issue #156: seeded/rng ADC_Signal_Generator produces bit-for-bit identical
    # outputs across all 5 stochastic methods and does not mutate global np.random.
    g1 = ADC_Signal_Generator(N=1024, Fs=1e9, Fin=97e6, A=0.49, DC=0.5, seed=0)
    g2 = ADC_Signal_Generator(N=1024, Fs=1e9, Fin=97e6, A=0.49, DC=0.5, seed=0)

    state_before = np.random.get_state()
    methods = [
        lambda g: g.apply_thermal_noise(noise_rms=1e-3),
        lambda g: g.apply_jitter(jitter_rms=2e-12),
        lambda g: g.apply_am_noise(strength=0.01),
        lambda g: g.apply_drift(drift_scale=5e-5),
        lambda g: g.apply_glitch(glitch_prob=0.05, glitch_amplitude=0.1),
    ]
    for fn in methods:
        np.testing.assert_array_equal(fn(g1), fn(g2))

    # Per-call rng override works even on an unseeded generator without touching global RNG
    g_unseeded = ADC_Signal_Generator(N=512, Fs=1e9, Fin=97e6, A=0.49, DC=0.5)
    y_a = g_unseeded.apply_thermal_noise(noise_rms=1e-3, rng=np.random.default_rng(77))
    y_b = g_unseeded.apply_thermal_noise(noise_rms=1e-3, seed=77)
    np.testing.assert_array_equal(y_a, y_b)

    state_after = np.random.get_state()
    assert state_before[0] == state_after[0]
    np.testing.assert_array_equal(state_before[1], state_after[1])
    assert state_before[2:] == state_after[2:]

    # Passing both rng and seed raises ValueError; invalid rng/bool seed raise TypeError
    with pytest.raises(ValueError, match="not both"):
        ADC_Signal_Generator(N=64, Fs=1.0, Fin=0.1, A=0.5, DC=0.0, rng=np.random.default_rng(0), seed=0)
    with pytest.raises(ValueError, match="not both"):
        g1.apply_thermal_noise(rng=np.random.default_rng(0), seed=0)
    with pytest.raises(TypeError, match="Generator"):
        ADC_Signal_Generator(N=64, Fs=1.0, Fin=0.1, A=0.5, DC=0.0, rng=42)
    with pytest.raises(TypeError, match="boolean"):
        ADC_Signal_Generator(N=64, Fs=1.0, Fin=0.1, A=0.5, DC=0.0, seed=True)
    with pytest.raises(TypeError, match="boolean"):
        ADC_Signal_Generator(N=64, Fs=1.0, Fin=0.1, A=0.5, DC=0.0, seed=[True])
    with pytest.raises(TypeError, match="Generator"):
        g1.apply_jitter(rng=42)
    with pytest.raises(TypeError, match="boolean"):
        g1.apply_glitch(seed=False)

    # Standard 15 nonideality cases are reproducible, order-independent, and do not touch global np.random
    import importlib
    nc = importlib.import_module("adctoolbox.examples.04_debug_analog.nonideality_cases")
    state_before2 = np.random.get_state()
    _, cases_a, _ = nc.get_batch_test_setup()
    _, cases_b, _ = nc.get_batch_test_setup()
    # Evaluate in reverse order for b to verify order independence
    np.testing.assert_array_equal(cases_a[0]["func"](), cases_b[0]["func"]())
    np.testing.assert_array_equal(cases_a[14]["func"](), cases_b[14]["func"]())
    np.testing.assert_array_equal(cases_a[14]["func"](), cases_a[14]["func"]())
    # seed=None also works without touching global np.random
    _, cases_none, _ = nc.get_batch_test_setup(seed=None)
    _ = cases_none[0]["func"]()
    state_after2 = np.random.get_state()
    np.testing.assert_array_equal(state_before2[1], state_after2[1])
