"""Comprehensive unit tests for PN-dither and three-PN HDC calibration public APIs."""
import importlib
import itertools
import json
import subprocess
import sys

import numpy as np
import pytest

from adctoolbox import DitherGainTracker, DitherHDCTracker
from adctoolbox.calibration import apply_dither_gain
from adctoolbox.calibration import _dither_hdc as hdc_kernel


GAIN_CFG = dict(probe_amplitude=0.0625, initial_gain=4.0, backend_bits=12, gain_bounds=(2.0, 6.0))


def _simulate_hdc_capture(
    size: int = 12288,
    *,
    seed: int = 81,
    gain: float = 2.04,
    cubic: float = -0.24,
    history: float = 0.12,
    delta: float = 0.012,
    dither_peak: float = 0.2,
    backend_bits: int = 13,
    noise_rms: float = 0.0,
    amp: float = 0.4,
):
    """Self-contained 1.5-bit pipeline stage capture for testing DitherHDCTracker."""
    rng = np.random.default_rng(seed)
    x = amp * np.sin(2.0 * np.pi * (4485 / 32768) * np.arange(size) + 0.37)
    p = rng.choice((-1, 1), size=(size, 3)).astype(np.int64)
    s = rng.choice((-1, 1), size=size).astype(np.int64)
    q = np.where(x > 0.25, 1, np.where(x < -0.25, -1, 0)).astype(np.int64)
    v = x - (1.0 + delta * s) * (q / 2.0) + (dither_peak / 3.0) * p.sum(axis=1)
    v_prev = np.r_[0.0, v[:-1]]
    t = v + (history / gain) * v_prev
    analog = gain * t + 2.0 * cubic * (t**3)
    if noise_rms > 0.0:
        analog = analog + rng.normal(0.0, noise_rms, size)
    levels = 2**backend_bits
    codes = np.clip(np.floor((analog + 1.0) * levels / 2.0), 0, levels - 1).astype(np.int64)
    backend = (codes + 0.5) * 2.0 / levels - 1.0
    rails = (codes == 0) | (codes == levels - 1)
    pp = np.r_[0, p[:-1, 0]].astype(np.int64)
    kernel_cap = dict(r=backend / 2.0, p=p, pp=pp, s=s, q=q, rails=rails, dither_peak=dither_peak)
    public_args = (backend, p, q, s, rails)
    return kernel_cap, public_args


def _balanced_capture(g: float = 1.02, k: float = -0.24, size: int = 4096):
    """Exact balanced 3-PN capture for deterministic moment identities."""
    signs = np.array(list(itertools.product((-1, 1), repeat=3)), dtype=np.int64)
    p = np.tile(signs, (size // 8, 1))
    u = np.repeat(np.linspace(-0.25, 0.25, size // 8), 8)
    d = p.sum(axis=1) / 15.0
    r = g * (u + d) + k * (u + d) ** 3
    cap = dict(
        r=r, p=p, pp=np.zeros(size, dtype=np.int64), s=np.ones(size, dtype=np.int64),
        q=np.zeros(size, dtype=np.int64), rail=False,
    )
    return cap, u


# ---------------------------------------------------------------------------
# 1. Public import isolation
# ---------------------------------------------------------------------------

def test_public_imports_do_not_load_examples_or_optional_numba():
    result = subprocess.run([sys.executable, "-c", """
import sys
import adctoolbox as adc
from adctoolbox import calibration
for name in ('DitherGainTracker', 'DitherHDCTracker'):
    assert name in adc.__all__ and name in calibration.__all__
    assert getattr(adc, name) is getattr(calibration, name)
assert 'apply_dither_gain' in calibration.__all__
assert hasattr(calibration, 'apply_dither_gain')
assert not any(name.startswith('adctoolbox.examples') for name in sys.modules)
assert 'numba' not in sys.modules
"""], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


# ---------------------------------------------------------------------------
# 2. DitherGainTracker & apply_dither_gain
# ---------------------------------------------------------------------------

def test_gain_update_and_frozen_application_have_distinct_causal_roles():
    pn = np.tile([-1.0, 1.0], 64)
    signal = np.repeat(np.linspace(-0.1, 0.1, 64), 2)
    coarse = np.full(len(pn), 0.25)
    backend = 3.8 * (signal + 0.0625 * pn)
    codes = np.floor((backend + 1.0) * 2048)

    tracker = DitherGainTracker(**GAIN_CFG, learning_rate=1.0)
    before = tracker.apply(coarse, backend, pn)
    assert before["gain_used"] == 4.0
    update = tracker.update(backend, pn, codes)
    assert update["gain_next"] == pytest.approx(3.8)
    assert update["status"] == "updated"

    actual = tracker.apply(coarse, backend, pn)
    np.testing.assert_allclose(actual["calibrated_signal"], coarse + signal, atol=1e-15)
    np.testing.assert_array_equal(
        actual["calibrated_signal"],
        apply_dither_gain(
            coarse, backend, pn, gain_estimate=tracker.gain_estimate, probe_amplitude=0.0625
        )["calibrated_signal"],
    )

    saved = tracker.gain_estimate
    with pytest.raises(ValueError):
        tracker.update(backend, pn, np.full(len(pn), np.nan))
    assert tracker.gain_estimate == saved

    tracker.reset()
    assert tracker.gain_estimate == 4.0 and tracker.updates == 0


def test_gain_tracker_hold_conditions_and_process_freeze():
    pn = np.tile([-1.0, 1.0], 64)
    coarse = np.zeros(len(pn))
    backend = 3.8 * 0.0625 * pn
    codes = np.floor((backend + 1.0) * 2048)

    # Stepwise apply+update matches streaming process() and respects learn=False.
    stepwise = DitherGainTracker(**GAIN_CFG, learning_rate=0.5)
    streaming = DitherGainTracker(**GAIN_CFG, learning_rate=0.5)
    for _ in range(3):
        expected = stepwise.apply(coarse, backend, pn)
        expected.update(stepwise.update(backend, pn, codes))
        actual = streaming.process(coarse, backend, pn, codes)
        np.testing.assert_array_equal(actual.pop("calibrated_signal"), expected.pop("calibrated_signal"))
        assert actual == expected
    frozen = streaming.process(coarse, backend, pn, codes, learn=False)
    assert frozen["status"] == "frozen" and frozen["gain_next"] == streaming.gain_estimate
    assert streaming.updates == 3

    # Rail hold, probe-excitation hold, and out-of-range gain hold all preserve estimate.
    g_before = streaming.gain_estimate
    rail_codes = codes.copy()
    rail_codes[10] = 4095
    assert streaming.update(backend, pn, rail_codes)["status"] == "held_backend_rail"
    assert streaming.update(backend, np.zeros_like(pn), codes)["status"] == "held_probe_excitation"
    assert streaming.update(10.0 * 0.0625 * pn, pn, codes)["status"] == "held_gain_out_of_range"
    assert streaming.gain_estimate == g_before and streaming.updates == 3


def test_gain_tracker_validation():
    with pytest.raises(TypeError):
        DitherGainTracker()
    with pytest.raises(TypeError):
        DitherGainTracker(0.0625, 4.0, 12, (2.0, 6.0))
    assert DitherGainTracker(**{**GAIN_CFG, "backend_bits": np.int64(12)}).backend_bits == 12
    for bad in (dict(backend_bits=True), dict(backend_bits=12.0), dict(gain_bounds=(4.5, 6.0))):
        with pytest.raises(ValueError):
            DitherGainTracker(**{**GAIN_CFG, **bad})


# ---------------------------------------------------------------------------
# 3. DitherHDCTracker & fixed-point kernel contracts
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fixed", [False, True])
def test_hdc_public_matches_kernel_and_arbitrary_block_partitions(fixed):
    kernel_cap, args = _simulate_hdc_capture()
    kernel = hdc_kernel.Tracker(fixed=fixed, window_log2=10, controller_latency=17)
    expected = kernel.process(kernel_cap)

    one = DitherHDCTracker(fixed=fixed, window_log2=10, controller_latency=17)
    split = DitherHDCTracker(fixed=fixed, window_log2=10, controller_latency=17)
    actual = one.process(*args)

    edges = (0, 1, 1024, 1041, 1042, 4099, len(args[0]))
    parts = [
        split.process(*(a[start:stop] for a in args))["calibrated_signal"]
        for start, stop in zip(edges, edges[1:])
    ]
    np.testing.assert_array_equal(actual["calibrated_signal"], expected)
    np.testing.assert_array_equal(np.concatenate(parts), expected)
    assert split.coefficients == one.coefficients
    assert actual["updates"] == kernel.updates
    assert actual["held_updates"] == kernel.held


def test_frozen_hdc_matches_independent_recurrence_and_json_roundtrip():
    _, args = _simulate_hdc_capture(257)
    initial = dict(linear=1.03, cubic=-0.12, memory=0.06, dac_mismatch=0.01)
    tracker = DitherHDCTracker(fixed=False, initial_coefficients=initial)

    expected = []
    previous = 0.0
    for r, p, q, s in zip(*args[:4]):
        linear = initial["linear"] * r / 2.0
        v = linear - initial["cubic"] * linear**3 - initial["memory"] * previous
        expected.append(q / 2.0 + v - p.sum() / 15.0 + initial["dac_mismatch"] * s * q / 2.0)
        previous = v

    output = tracker.process(*args, learn=False)
    np.testing.assert_allclose(output["calibrated_signal"], expected, atol=1e-15)
    assert output["coefficients"] == initial
    assert output["updates"] == 0 and not output["pending_update"]

    restored = DitherHDCTracker(
        fixed=False, initial_coefficients=json.loads(json.dumps(tracker.coefficients))
    )
    tracker.coefficients["linear"] = 9.0  # detached dict must not mutate tracker
    tracker.reset()
    np.testing.assert_array_equal(
        tracker.process(*args, learn=False)["calibrated_signal"],
        restored.process(*args, learn=False)["calibrated_signal"],
    )


def test_freeze_cancels_pending_update_and_discards_partial_window():
    p = np.tile(list(itertools.product((-1, 1), repeat=3)), (512, 1))
    np.random.default_rng(91).shuffle(p, axis=0)
    args = (
        2.0 * 1.02 * p.sum(axis=1) / 15.0,
        p,
        np.zeros(len(p)),
        np.ones(len(p)),
        np.zeros(len(p), dtype=bool),
    )
    tracker = DitherHDCTracker(fixed=False, window_log2=12, controller_latency=17)
    learned = tracker.process(*args)
    assert learned["pending_update"] and learned["updates"] == 1
    active = tracker.coefficients

    frozen = tracker.process(*(a[:64] for a in args), learn=False)
    assert not frozen["pending_update"] and tracker.coefficients == active

    tracker.process(*(a[:100] for a in args), learn=True)
    tracker.process(*(a[:100] for a in args), learn=False)
    resumed = tracker.process(*(a[:3996] for a in args), learn=True)
    assert resumed["updates"] == 1 and tracker.coefficients == active


@pytest.mark.parametrize("fixed", [False, True])
def test_constant_selection_holds_only_dac_mismatch_and_disabled_extensions_work(fixed):
    _, args = _simulate_hdc_capture(4 << 14, seed=23, delta=0.0, amp=0.58)
    common = args[:3]
    random_tags = DitherHDCTracker(fixed=fixed, window_log2=14, controller_latency=0)
    constant_tags = DitherHDCTracker(fixed=fixed, window_log2=14, controller_latency=0)

    random_res = random_tags.process(*common, args[3], args[4])
    constant_res = constant_tags.process(*common, np.ones(len(args[0]), dtype=np.int64), args[4])

    assert constant_res["updates"] == random_res["updates"] > 0
    assert constant_res["held_dac_mismatch"] == constant_res["updates"]
    assert random_res["held_dac_mismatch"] == 0
    assert constant_res["coefficients"]["dac_mismatch"] == 0.0
    for name in ("linear", "cubic", "memory"):
        assert constant_res["coefficients"][name] == random_res["coefficients"][name]

    if not fixed:
        no_ext = DitherHDCTracker(
            window_log2=14, controller_latency=0,
            estimate_memory=False, estimate_dac_mismatch=False,
        )
        res = no_ext.process(*common, None, args[4])
        assert res["updates"] > 0 and res["held_dac_mismatch"] == 0
        assert res["coefficients"]["memory"] == 0.0 and res["coefficients"]["dac_mismatch"] == 0.0
        assert res["coefficients"]["linear"] != 1.0
        short = tuple(a[:8] for a in common)
        with pytest.raises(ValueError, match="selection"):
            DitherHDCTracker().process(*short, None, args[4][:8])
        nonzero = DitherHDCTracker(
            estimate_dac_mismatch=False,
            initial_coefficients=dict(linear=1, cubic=0, memory=0, dac_mismatch=0.01),
        )
        with pytest.raises(ValueError, match="selection"):
            nonzero.process(*short, None, args[4][:8])


def test_hdc_moment_identities_serial_divider_latency_rails_and_denominators():
    # 1. Exact 3-PN moment identity and deterministic eta bias.
    cap, u = _balanced_capture()
    a, g, k = 1.0 / 15.0, 1.02, -0.24
    ss = cap["r"] - a * cap["p"].sum(axis=1)
    assert np.mean(ss * np.prod(cap["p"], axis=1)) / (6.0 * a**3) == pytest.approx(k, abs=1e-13)
    assert np.mean(ss * cap["p"][:, 0]) / a == pytest.approx(
        g - 1.0 + (7.0 * a * a + 3.0 * np.mean(u * u)) * k, abs=1e-13
    )
    tracker = hdc_kernel.Tracker(fixed=False, window_log2=12)
    tracker.process(cap)
    est_g = 1.0 / tracker.pending[0]
    assert est_g - g == pytest.approx(3.0 * k * (np.mean(u * u) - np.mean(ss * ss)), abs=1e-13)

    # 2. Signed restoring divider matches integer reference and enforces width/zero guards.
    rng = np.random.default_rng(918)
    for width in (8, 28, 56):
        for _ in range(40):
            num = int(rng.integers(-(1 << (width - 1)), 1 << (width - 1)))
            den = int(rng.integers(1, 1 << min(width - 1, 28)))
            for d in (den, -den):
                assert hdc_kernel.serial_divide_round(num, d, width) == hdc_kernel.divide_round(num, d)
    assert hdc_kernel.serial_divide_round(-3, 2, 8) == -2
    with pytest.raises(OverflowError):
        hdc_kernel.serial_divide_round(256, 3, 8)
    with pytest.raises(ZeroDivisionError):
        hdc_kernel.serial_divide_round(1, 0, 8)

    # 3. Exact controller_latency commit timing (commits at window + latency = sample 4609).
    cap_lin, _ = _balanced_capture(k=0.0, size=4096)
    cap_long = {
        k_: (np.tile(v, (3, 1)) if isinstance(v, np.ndarray) and v.ndim == 2 else (np.tile(v, 3) if isinstance(v, np.ndarray) else v))
        for k_, v in cap_lin.items()
    }
    def _slice(c, a, b):
        return {k_: (v[a:b] if isinstance(v, np.ndarray) else v) for k_, v in c.items()}

    lat_one = hdc_kernel.Tracker(window_log2=12, controller_latency=512)
    lat_split = hdc_kernel.Tracker(window_log2=12, controller_latency=512)
    expected_out = lat_one.process(cap_long)
    p1 = lat_split.process(_slice(cap_long, 0, 4096))
    np.testing.assert_array_equal(lat_split.values(), [1, 0, 0, 0])
    assert lat_split.pending is not None
    p2 = lat_split.process(_slice(cap_long, 4096, 4608))
    np.testing.assert_array_equal(lat_split.values(), [1, 0, 0, 0])
    p3 = lat_split.process(_slice(cap_long, 4608, 4609))
    assert lat_split.values()[0] == pytest.approx(1.0 / 1.02, abs=2e-6)
    p4 = lat_split.process(_slice(cap_long, 4609, len(cap_long["r"])))
    np.testing.assert_array_equal(expected_out, np.concatenate([p1, p2, p3, p4]))

    # 4. Accumulator overflow and per-window rail hold.
    cap_two, _ = _balanced_capture(k=0.0, size=8192)
    acc_ov = hdc_kernel.Tracker(window_log2=12, accumulator_bits=16)
    acc_ov.process(_slice(cap_two, 0, 4096))
    assert acc_ov.held == 1 and acc_ov.accumulator_saturations > 0

    rails = np.zeros(8192, dtype=bool)
    rails[4000] = True
    rail_trk = hdc_kernel.Tracker(window_log2=12)
    rail_trk.process({**cap_two, "rail": True, "rails": rails})
    assert rail_trk.held == 1 and rail_trk.updates == 1

    # 5. Fixed-point moment denominator underflow and dither_peak bounds guards.
    for frac in (8, 9, 10):
        with pytest.raises(ValueError, match="moment denominator"):
            hdc_kernel.Tracker(fraction=frac, bits=frac + 4)
    with pytest.raises(ValueError, match="moment denominator"):
        hdc_kernel.Tracker(dither_peak=0.001)
    for bad_peak in (0.0, -1.0, 1.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            hdc_kernel.Tracker(dither_peak=bad_peak)
    assert hdc_kernel.Tracker(fixed=False, fraction=8, bits=12).a > 0


@pytest.mark.parametrize("index,bad", [
    (0, np.full(12, np.nan)), (0, np.ones((12, 1))), (0, np.full(12, 1.1)),
    (1, np.ones((12, 2))), (1, np.zeros((12, 3))),
    (2, np.full(12, 2)), (3, np.zeros(12)), (4, np.zeros(12)),
])
def test_bad_hdc_capture_rejected_without_state_mutation(index, bad):
    _, args = _simulate_hdc_capture(12)
    tracker = DitherHDCTracker()
    invalid = list(args)
    invalid[index] = bad
    with pytest.raises(ValueError):
        tracker.process(*invalid)
    fresh = DitherHDCTracker()
    np.testing.assert_array_equal(
        tracker.process(*args)["calibrated_signal"],
        fresh.process(*args)["calibrated_signal"],
    )


@pytest.mark.parametrize("kwargs", [
    dict(fixed="yes"), dict(window_log2=10.5), dict(accumulator_bits=0),
    dict(controller_latency=True), dict(fixed=True, fraction=8), dict(dither_peak=0),
    dict(estimate_memory="no"), dict(estimate_dac_mismatch=1),
    dict(initial_coefficients={"linear": 1}),
    dict(initial_coefficients=dict(linear=1, cubic=0, memory=1, dac_mismatch=0)),
])
def test_invalid_hdc_configuration_rejected(kwargs):
    with pytest.raises(ValueError):
        DitherHDCTracker(**kwargs)


# ---------------------------------------------------------------------------
# 4. Packaged example smoke checks (redirecting output to tmp_path)
# ---------------------------------------------------------------------------

def test_packaged_dither_examples_run_cleanly(monkeypatch, tmp_path):
    mod1 = importlib.import_module("adctoolbox.examples.11_calibration.exp_cal01_dither_background")
    monkeypatch.setattr(mod1, "__file__", str(tmp_path / "exp_cal01_dither_background.py"))
    mod1.main()
    png1 = tmp_path / "output" / "exp_cal01_dither_background.png"
    assert png1.is_file() and png1.stat().st_size > 10_000

    mod8 = importlib.import_module("adctoolbox.examples.11_calibration.exp_cal08_hdc_background")
    monkeypatch.setattr(mod8, "__file__", str(tmp_path / "exp_cal08_hdc_background.py"))
    mod8.main(window_log2_list=(14, 15))
    png8 = tmp_path / "output" / "exp_cal08_hdc_background.png"
    assert png8.is_file() and png8.stat().st_size > 10_000
