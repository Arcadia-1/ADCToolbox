"""
Cascaded foreground calibration: redundant SAR bit weights + front-end inverse.

Models a 14-bit redundant SAR ADC with BOTH capacitor mismatch (+1% MSB weight
error) AND smooth front-end nonlinearity (k2=0.015, k3=0.04):

- **Standalone code-only maps** (``Poly Only``, ``MLP Only``) cannot undo
  redundant-SAR bit collapse because distinct internal decision patterns map
  to the same raw code.
- **Bit weights alone** (``Bits Only``) identify physical SAR weights via a
  zero-reference bypass sine (``calibrate_weight_sine``, then scaled into
  monitor units with ``scale_calibration_output``) but leave front-end
  harmonics untouched.
- **Cascaded calibration** (``Bits + Poly``, ``Bits + MLP``) freezes the
  Stage-1 bit weights and applies a learned Stage-2 digital inverse (5th-order
  polynomial or VarPro residual MLP) trained against an aligned 16-bit monitor
  reference, recovering near-ideal SNDR and SFDR on strictly in-range held-out
  captures.
"""
from __future__ import annotations

from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from adctoolbox import analyze_spectrum, calibrate_weight_sine
from adctoolbox.calibration import (
    apply_calibration,
    fit_calibration_mlp,
    fit_calibration_polynomial,
    scale_calibration_output,
)
from adctoolbox.models import sar_convert, sar_ideal_weights, sar_reconstruct
from adctoolbox.siggen import ADC_Signal_Generator


def _tone_projection(observation: np.ndarray, freqs) -> np.ndarray:
    """Project noisy monitor samples onto known training tone frequencies."""
    n = np.arange(len(observation))
    cols = [np.ones(len(n))]
    for f in freqs:
        cols.append(np.sin(2.0 * np.pi * f * n))
        cols.append(np.cos(2.0 * np.pi * f * n))
    basis = np.column_stack(cols)
    return basis @ np.linalg.lstsq(basis, observation, rcond=None)[0]


def _capture(n_samples: int, freqs, amps, phases, *, nominal_w, actual_w, k2: float, k3: float, seed: int, bypass: bool = False):
    n = np.arange(n_samples)
    clean = sum(a * np.sin(2.0 * np.pi * f * n + p) for f, a, p in zip(freqs, amps, phases))
    gen = ADC_Signal_Generator(n_samples, Fs=1.0, Fin=freqs[0], A=1.0, DC=0.0)
    analog = clean if bypass else gen.apply_static_nonlinearity(input_signal=clean, k2=k2, k3=k3)

    adc_seed, mon_seed = np.random.SeedSequence(seed).spawn(2)
    sampled = analog + np.random.default_rng(adc_seed).normal(0.0, 1e-5, n_samples)
    bits = sar_convert(sampled, actual_w, quant_range=(-1.0, 1.0))
    raw = sar_reconstruct(bits, nominal_w, quant_range=(-1.0, 1.0)) + nominal_w[-1]

    # Synchronized 16-bit reference monitor with known-tone projection
    monitor = clean + np.random.default_rng(mon_seed).normal(0.0, 2e-4, n_samples)
    monitor = gen.apply_quantization_noise(monitor, n_bits=16, quant_range=(-1.0, 1.0)) + 2.0**-16
    return {
        "raw": raw,
        "bits": bits,
        "reference": _tone_projection(monitor, freqs),
        "truth": clean,
    }


def _collect_dataset(records, n_samples: int, stride: int, bit_w, bit_off, *, nominal_w, actual_w, k2: float, k3: float):
    raw_list, corr_list, ref_list = [], [], []
    for freqs, amps, phases, seed in records:
        cap = _capture(
            n_samples, freqs, amps, phases,
            nominal_w=nominal_w, actual_w=actual_w, k2=k2, k3=k3, seed=seed,
        )
        raw_list.append(cap["raw"][::stride])
        corr_list.append((cap["bits"] @ bit_w + bit_off)[::stride])
        ref_list.append(cap["reference"][::stride])
    return {
        "raw": np.concatenate(raw_list),
        "bit_corrected": np.concatenate(corr_list),
        "reference": np.concatenate(ref_list),
    }


def main() -> None:
    n_samples = 4096
    k2, k3 = 0.015, 0.04
    nominal_w = sar_ideal_weights(14, redundant_bit=2)
    actual_w = nominal_w.copy()
    actual_w[0] *= 1.01  # +1% MSB capacitor mismatch

    # Stage 1: Dedicated bypass sine directly into SAR input (zero-reference bit-weight cal,
    # scaled into monitor units via scale_calibration_output)
    f_bypass = 291 / n_samples
    bypass = _capture(
        n_samples, [f_bypass], [0.90], [0.41],
        nominal_w=nominal_w, actual_w=actual_w, k2=k2, k3=k3, seed=700, bypass=True,
    )
    sine_cal = calibrate_weight_sine(
        bypass["bits"], freq=f_bypass, force_search=False,
        nominal_weights=2.0 * nominal_w, harmonic_order=1,
    )
    ref_peak = float(np.sqrt(2.0 * np.var(bypass["reference"])))
    scaled = scale_calibration_output(sine_cal, target_sine_peak=ref_peak)
    bit_w = scaled["weight"]
    bit_off = float(bypass["reference"].mean() - scaled["offset"])

    # Stage 2: Separate training and validation captures (full combined plant).
    # Record 0 in each split is a full-swing 0.90 single tone so held-out tests
    # at 0.80 stay strictly inside the training/validation range.
    rng = np.random.default_rng(11)
    test_bin = 979  # Held-out coherent test bin (~0.239 * Fs)
    candidates = np.setdiff1d(np.arange(83, int(0.45 * n_samples), 2), [291, test_bin])
    chosen = rng.choice(candidates, 24, replace=False)

    def _make_records(bins_slice, seed_base):
        recs = [
            ([float(bins_slice[0]) / n_samples], [0.90], [float(rng.uniform(0.0, 2.0 * np.pi))], seed_base)
        ]
        idx = 1
        rec_i = 1
        while idx + 2 <= len(bins_slice):
            f_pair = bins_slice[idx : idx + 2] / n_samples
            idx += 2
            budget = float(rng.uniform(0.30, 0.88))
            split = float(rng.uniform(0.35, 0.65))
            amps = [budget * split, budget * (1.0 - split)]
            phases = rng.uniform(0.0, 2.0 * np.pi, 2).tolist()
            recs.append((f_pair.tolist(), amps, phases, seed_base + rec_i))
            rec_i += 1
        return recs

    train_recs = _make_records(chosen[:15], 1000)
    val_recs = _make_records(chosen[15:24], 2000)

    tr = _collect_dataset(train_recs, n_samples, 4, bit_w, bit_off, nominal_w=nominal_w, actual_w=actual_w, k2=k2, k3=k3)
    va = _collect_dataset(val_recs, n_samples, 4, bit_w, bit_off, nominal_w=nominal_w, actual_w=actual_w, k2=k2, k3=k3)

    t0 = time.perf_counter()
    poly_direct = fit_calibration_polynomial(tr["raw"], tr["reference"], degree=5, ridge=1e-10)["model"]
    poly_cascade = fit_calibration_polynomial(tr["bit_corrected"], tr["reference"], degree=5, ridge=1e-10)["model"]
    t_poly_ms = (time.perf_counter() - t0) * 1e3

    t0 = time.perf_counter()
    mlp_direct = fit_calibration_mlp(
        tr["raw"], tr["reference"], validation_features=va["raw"], validation_reference=va["reference"],
        hidden_units=16, max_iterations=200, l2=1e-8, seed=11,
    )["model"]
    mlp_cascade = fit_calibration_mlp(
        tr["bit_corrected"], tr["reference"], validation_features=va["bit_corrected"],
        validation_reference=va["reference"], hidden_units=16, max_iterations=200, l2=1e-8, seed=11,
    )["model"]
    t_mlp_ms = (time.perf_counter() - t0) * 1e3

    # Held-out coherent single-tone test capture (both errors active, strictly in-range)
    test_cap = _capture(
        n_samples, [test_bin / n_samples], [0.80], [0.29],
        nominal_w=nominal_w, actual_w=actual_w, k2=k2, k3=k3, seed=3000,
    )
    z_bits = test_cap["bits"] @ bit_w + bit_off

    applied_models = {
        "Poly Only": apply_calibration(test_cap["raw"], poly_direct),
        "MLP Only": apply_calibration(test_cap["raw"], mlp_direct),
        "Bits + Poly": apply_calibration(z_bits, poly_cascade),
        "Bits + MLP": apply_calibration(z_bits, mlp_cascade),
    }
    for name, applied in applied_models.items():
        assert not np.any(applied["outside_training_range"]), f"{name} extrapolated on test capture"

    signals = {
        "Raw": test_cap["raw"],
        "Bits Only": z_bits,
        **{name: applied["calibrated_signal"] for name, applied in applied_models.items()},
    }
    metrics = {
        name: analyze_spectrum(sig, win_type="boxcar", side_bin=0, create_plot=False)
        for name, sig in signals.items()
    }

    print(f"=== 14-bit Redundant SAR (+1% MSB) + Front-End Nonlinearity (k2={k2}, k3={k3}, in-range) ===")
    print(f"  Fit times: 2x Poly-5 = {t_poly_ms:.1f} ms | 2x VarPro MLP-16 = {t_mlp_ms:.1f} ms")
    for name, m in metrics.items():
        rmse = float(np.sqrt(np.mean((signals[name] - test_cap["truth"]) ** 2)))
        print(f"  {name:12s}: SNDR={m['sndr_dbc']:6.2f} dB, SFDR={m['sfdr_dbc']:6.2f} dBc, RMSE={rmse:.2e}")

    # Plot 2x2 summary figure
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.8), layout="constrained")

    analyze_spectrum(signals["Raw"], win_type="boxcar", side_bin=0, ax=axes[0, 0])
    axes[0, 0].set_title(
        f"Uncalibrated (SNDR={metrics['Raw']['sndr_dbc']:.1f} dB, SFDR={metrics['Raw']['sfdr_dbc']:.1f} dBc)"
    )

    analyze_spectrum(signals["Bits + MLP"], win_type="boxcar", side_bin=0, ax=axes[0, 1])
    axes[0, 1].set_title(
        f"Cascaded Bits + VarPro MLP (SNDR={metrics['Bits + MLP']['sndr_dbc']:.1f} dB, "
        f"SFDR={metrics['Bits + MLP']['sfdr_dbc']:.1f} dBc)"
    )

    # Bottom-left: Grouped SNDR / SFDR comparison
    ax = axes[1, 0]
    names = list(signals)
    x_pos = np.arange(len(names))
    ax.bar(x_pos - 0.18, [metrics[k]["sndr_dbc"] for k in names], 0.36, label="SNDR (dB)")
    ax.bar(x_pos + 0.18, [metrics[k]["sfdr_dbc"] for k in names], 0.36, label="SFDR (dBc)")
    ax.set_xticks(x_pos, names, rotation=20, ha="right")
    ax.set_ylabel("dB / dBc")
    ax.set_title("Standalone vs. Cascaded Calibration (Held-Out Test)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    # Bottom-right: Error vs. true input voltage (shows why bit-stage + inverse is needed)
    ax = axes[1, 1]
    order = np.argsort(test_cap["truth"])
    truth_s = test_cap["truth"][order]
    for name, color, alpha in (
        ("Bits Only", "0.55", 0.6),
        ("Poly Only", "C3", 0.65),
        ("Bits + Poly", "C0", 0.9),
        ("Bits + MLP", "C2", 0.9),
    ):
        err_mv = (signals[name][order] - truth_s) * 1e3
        ax.plot(truth_s, err_mv, ".", ms=1.4, color=color, alpha=alpha, label=name)
    ax.set_xlabel("True Input Voltage (FS normalized)")
    ax.set_ylabel("Calibration Residual (mFS)")
    ax.set_title("Residual Transfer Error Across Full Scale")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, markerscale=4)

    fig_path = output_dir / "exp_cal11_combined_bitweight_and_nonlin.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {fig_path}")


if __name__ == "__main__":
    main()
