"""
Supervised foreground calibration: Volterra polynomial vs. VarPro residual MLP.

Compares ``fit_calibration_polynomial`` (truncated Volterra series) and
``fit_calibration_mlp`` (Variable-Projection tanh residual MLP) using strictly
separated, in-range training, validation, and held-out test captures on two
distinct dynamic ADC plants:

1. **Dynamic incomplete settling** (``apply_incomplete_sampling``, history=1,
   2 features): low-dimensional smooth memory where a 5th-order Volterra
   polynomial outperforms the MLP in a few milliseconds.
2. **Soft-clipping amplifier compression + state-dependent memory** (history=2,
   3 features): strongly non-polynomial distortion where 3rd/5th-order
   polynomials stall, while the VarPro MLP delivers a clear SNDR/SFDR gain
   strictly inside the training range (zero test extrapolation).
"""
from __future__ import annotations

from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from adctoolbox import analyze_spectrum
from adctoolbox.calibration import (
    apply_calibration,
    build_calibration_features,
    fit_calibration_mlp,
    fit_calibration_polynomial,
)
from adctoolbox.siggen import ADC_Signal_Generator


def _make_multitone(n_samples: int, warmup: int, history: int, freqs, amps, rng) -> np.ndarray:
    n = np.arange(-warmup - history, n_samples)
    phases = rng.uniform(0.0, 2.0 * np.pi, len(freqs))
    return sum(a * np.sin(2.0 * np.pi * f * n + p) for f, a, p in zip(freqs, amps, phases))


def _plant_incomplete_settling(u: np.ndarray, rng) -> np.ndarray:
    gen = ADC_Signal_Generator(len(u), Fs=1e9, Fin=1e8, A=1.0, DC=0.0)
    y = gen.apply_incomplete_sampling(
        input_signal=u, T_track=0.45e-9, tau_nom=0.10e-9, coeff_k=0.35
    )
    return y + rng.normal(0.0, 1e-5, len(u))


def _plant_softclip_memory(u: np.ndarray, rng) -> np.ndarray:
    v = np.tanh(1.6 * u) / np.tanh(1.6)
    y = np.empty_like(v)
    y[0] = v[0]
    y[1:] = v[1:] + 0.06 * v[:-1] * (1.0 - 0.5 * v[1:] ** 2)
    return y + rng.normal(0.0, 1e-5, len(u))


def _collect_records(
    plant_fn,
    n_records: int,
    *,
    n_samples: int,
    warmup: int,
    history: int,
    stride: int,
    seed: int,
):
    rng = np.random.default_rng(seed)
    feat_blocks, ref_blocks = [], []
    # Record 0 is a full-swing single tone so training/validation bracket full
    # amplitude swing; remaining records are mixed two-tone excitations.
    for idx_rec in range(n_records):
        if idx_rec == 0:
            freqs = rng.uniform(0.03, 0.43, 1)
            amps = np.array([0.94])
        else:
            freqs = rng.uniform(0.025, 0.45, 2)
            raw_a = rng.uniform(0.20, 0.60, 2)
            amps = raw_a * (rng.uniform(0.45, 0.94) / raw_a.sum())
        u = _make_multitone(n_samples, warmup, history, freqs, amps, rng)
        y = plant_fn(u, rng)
        built = build_calibration_features(y[warmup:], history=history)
        sel = built["sample_indices"][::stride]
        feat_blocks.append(built["features"][::stride])
        ref_blocks.append(u[warmup:][sel])
    return np.vstack(feat_blocks), np.concatenate(ref_blocks), built["layout"]


def _evaluate_plant(
    name: str,
    plant_fn,
    *,
    history: int,
    n_samples: int,
    test_bin: int,
    test_amp: float,
    mlp_hidden: int,
    mlp_iters: int,
):
    warmup = 32
    x_tr, y_tr, layout = _collect_records(
        plant_fn, 10, n_samples=n_samples, warmup=warmup, history=history, stride=4, seed=101,
    )
    x_va, y_va, _ = _collect_records(
        plant_fn, 3, n_samples=n_samples, warmup=warmup, history=history, stride=4, seed=202,
    )
    tr_pack = {"features": x_tr, "layout": layout}
    va_pack = {"features": x_va, "layout": layout}

    # Held-out coherent single-tone test capture (exact length n_samples after history trim)
    rng_test = np.random.default_rng(303)
    n = np.arange(-warmup - history, n_samples)
    u_te = test_amp * np.sin(2.0 * np.pi * (test_bin / n_samples) * n + 0.31)
    y_te = plant_fn(u_te, rng_test)
    te_pack = build_calibration_features(y_te[warmup:], history=history)
    assert len(te_pack["features"]) == n_samples

    results = {}
    sig_raw = te_pack["features"][:, 0]
    results["Raw"] = (sig_raw, analyze_spectrum(sig_raw, win_type="boxcar", side_bin=0, create_plot=False), 0.0)

    for deg in (3, 5):
        t0 = time.perf_counter()
        fit = fit_calibration_polynomial(tr_pack, y_tr, degree=deg, ridge=1e-10)
        dt_ms = (time.perf_counter() - t0) * 1e3
        applied = apply_calibration(te_pack, fit["model"])
        assert not np.any(applied["outside_training_range"]), f"{name} Poly-{deg} extrapolated on test"
        cal = applied["calibrated_signal"]
        m = analyze_spectrum(cal, win_type="boxcar", side_bin=0, create_plot=False)
        results[f"Poly-{deg}"] = (cal, m, dt_ms)

    t0 = time.perf_counter()
    mlp_fit = fit_calibration_mlp(
        tr_pack, y_tr, validation_features=va_pack, validation_reference=y_va,
        hidden_units=mlp_hidden, max_iterations=mlp_iters, l2=1e-8, seed=11,
    )
    dt_ms = (time.perf_counter() - t0) * 1e3
    applied_mlp = apply_calibration(te_pack, mlp_fit["model"])
    assert not np.any(applied_mlp["outside_training_range"]), f"{name} MLP extrapolated on test"
    cal_mlp = applied_mlp["calibrated_signal"]
    m_mlp = analyze_spectrum(cal_mlp, win_type="boxcar", side_bin=0, create_plot=False)
    results["VarPro MLP"] = (cal_mlp, m_mlp, dt_ms)

    print(f"=== {name} (D={layout['channels'] * (layout['history'] + 1)}, history={history}, in-range) ===")
    for label, (_, m, dt_ms) in results.items():
        timing = f"{dt_ms:6.1f} ms" if dt_ms > 0 else "      ---"
        print(f"  {label:11s}: SNDR={m['sndr_dbc']:6.2f} dB, SFDR={m['sfdr_dbc']:6.2f} dBc  [{timing}]")

    return results, mlp_fit


def main() -> None:
    n_samples = 4096
    res_settle, _ = _evaluate_plant(
        "Plant A: Incomplete Settling", _plant_incomplete_settling,
        history=1, n_samples=n_samples, test_bin=1519, test_amp=0.78, mlp_hidden=16, mlp_iters=200,
    )
    res_sat, mlp_sat = _evaluate_plant(
        "Plant B: Soft-Clipping + Nonlinear Memory", _plant_softclip_memory,
        history=2, n_samples=n_samples, test_bin=979, test_amp=0.78, mlp_hidden=24, mlp_iters=250,
    )

    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.8), layout="constrained")

    # Top-left: Plant A spectra (Raw vs Poly-5 vs VarPro MLP)
    ax = axes[0, 0]
    for label, color in (("Raw", "0.55"), ("VarPro MLP", "C1"), ("Poly-5", "C0")):
        sig, m, dt_ms = res_settle[label]
        spec = np.fft.rfft(sig - sig.mean())
        p = np.abs(spec) ** 2
        p[1:-1] *= 2.0
        p_db = 10.0 * np.log10(np.maximum(p / p.max(), 1e-16))
        suffix = f", {dt_ms:.0f} ms" if dt_ms > 0 else ""
        ax.plot(np.fft.rfftfreq(n_samples), p_db, color=color, lw=0.9, alpha=0.9,
                label=f"{label} ({m['sndr_dbc']:.1f} dB{suffix})")
    ax.set_xlim(0.0, 0.5)
    ax.set_ylim(-120, 5)
    ax.set_xlabel("Normalized Frequency (f / Fs)")
    ax.set_ylabel("Magnitude (dBc)")
    ax.set_title("Plant A: Incomplete Settling (H=1) — Volterra Poly-5 Wins")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    # Top-right: Plant B spectra (Raw vs Poly-3 vs Poly-5 vs VarPro MLP)
    ax = axes[0, 1]
    for label, color in (("Raw", "0.55"), ("Poly-3", "C3"), ("Poly-5", "C0"), ("VarPro MLP", "C2")):
        sig, m, _ = res_sat[label]
        spec = np.fft.rfft(sig - sig.mean())
        p = np.abs(spec) ** 2
        p[1:-1] *= 2.0
        p_db = 10.0 * np.log10(np.maximum(p / p.max(), 1e-16))
        ax.plot(np.fft.rfftfreq(n_samples), p_db, color=color, lw=0.9, alpha=0.9,
                label=f"{label} (SNDR={m['sndr_dbc']:.1f} dB)")
    ax.set_xlim(0.0, 0.5)
    ax.set_ylim(-110, 5)
    ax.set_xlabel("Normalized Frequency (f / Fs)")
    ax.set_ylabel("Magnitude (dBc)")
    ax.set_title("Plant B: Soft-Clip + Memory (H=2) — VarPro MLP Beats Poly-5")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")

    # Bottom-left: VarPro MLP convergence (Train vs Val RMSE on Plant B)
    ax = axes[1, 0]
    hist = mlp_sat["history"]
    iters = [row["iteration"] for row in hist]
    tr_rmse = [np.sqrt(row["training_mse"]) for row in hist]
    va_rmse = [np.sqrt(row["validation_mse"]) for row in hist]
    sel = mlp_sat["diagnostics"]["selected_iteration"]
    ax.semilogy(iters, tr_rmse, lw=1.4, label="Training RMSE")
    ax.semilogy(iters, va_rmse, lw=1.4, label="Validation RMSE")
    ax.axvline(sel, color="C2", ls="--", lw=1.0, label=f"Selected iter={sel}")
    ax.set_xlabel("L-BFGS-B Iteration (VarPro)")
    ax.set_ylabel("Reference RMSE (log scale)")
    ax.set_title("Plant B: VarPro MLP Convergence & Validation Selection")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)

    # Bottom-right: Grouped SNDR/SFDR comparison across both plants
    ax = axes[1, 1]
    methods = ["Raw", "Poly-3", "Poly-5", "VarPro MLP"]
    x_pos = np.arange(len(methods))
    w = 0.20
    ax.bar(x_pos - 1.5 * w, [res_settle[k][1]["sndr_dbc"] for k in methods], w, label="Plant A SNDR", color="C0")
    ax.bar(x_pos - 0.5 * w, [res_settle[k][1]["sfdr_dbc"] for k in methods], w, label="Plant A SFDR", color="C0", alpha=0.45)
    ax.bar(x_pos + 0.5 * w, [res_sat[k][1]["sndr_dbc"] for k in methods], w, label="Plant B SNDR", color="C2")
    ax.bar(x_pos + 1.5 * w, [res_sat[k][1]["sfdr_dbc"] for k in methods], w, label="Plant B SFDR", color="C2", alpha=0.45)
    ax.set_xticks(x_pos, methods)
    ax.set_ylabel("Performance (dB / dBc)")
    ax.set_title("Held-Out Comparison (In-Range): Smooth Settling vs. Soft-Clip")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, ncol=2)

    fig_path = output_dir / "exp_cal03_foreground_poly_vs_mlp.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {fig_path}")


if __name__ == "__main__":
    main()
