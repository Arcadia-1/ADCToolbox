"""
Time-interleave demo: joint background calibration of offset, gain, and timing skew.

Demonstrates ``TIBackgroundCalibrator`` tracking all three canonical TI-ADC
mismatches simultaneously during normal operation under a wideband multitone
input — with zero foreground calibration tones — plus a mid-run thermal drift
step. Periodic held-out single-tone probe captures evaluate SNDR / SFDR without
feeding any tone information into the background tracker.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from adctoolbox import analyze_spectrum, find_coherent_frequency
from adctoolbox.timeinterleave import TIBackgroundCalibrator


def synthesize_ti_multitone(
    M: int,
    fs: float,
    n_samples: int,
    freqs: np.ndarray,
    amps: np.ndarray,
    offset: np.ndarray,
    gain: np.ndarray,
    skew: np.ndarray,
    *,
    noise_rms: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate one TI-ADC capture of a multitone signal with offset, gain, skew."""
    n = np.arange(n_samples)
    ch = n % M
    t = n / fs + skew[ch]
    phases = rng.uniform(0.0, 2.0 * np.pi, size=len(freqs))
    x = np.zeros(n_samples, dtype=float)
    for f, a, phi in zip(freqs, amps, phases):
        x += a * np.cos(2.0 * np.pi * f * t + phi)
    x = gain[ch] * x + offset[ch]
    if noise_rms > 0.0:
        x += rng.standard_normal(n_samples) * noise_rms
    return x


def synthesize_ti_sine(
    M: int,
    fs: float,
    n_samples: int,
    fin: float,
    amp: float,
    offset: np.ndarray,
    gain: np.ndarray,
    skew: np.ndarray,
    *,
    noise_rms: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate one held-out single-tone TI-ADC capture for spectral evaluation."""
    n = np.arange(n_samples)
    ch = n % M
    t = n / fs + skew[ch]
    x = gain[ch] * (amp * np.sin(2.0 * np.pi * fin * t + 0.37)) + offset[ch]
    if noise_rms > 0.0:
        x += rng.standard_normal(n_samples) * noise_rms
    return x


def main() -> None:
    M = 4
    fs = 1.0e9
    n_block = 2**15
    n_eval = 2**13
    n_blocks = 120
    drift_block = 60
    noise_rms = 5e-5

    # Multitone operating signal spanning 0.07 fs .. 0.35 fs (no single-tone assumption)
    op_freqs = fs * np.array([0.071, 0.163, 0.257, 0.349])
    op_amps = np.array([0.14, 0.12, 0.11, 0.10])

    # Held-out evaluation tone at ~290 MHz (> fs / (2*M) = 125 MHz)
    fin_eval, _ = find_coherent_frequency(fs, 290e6, n_eval)

    # True mismatches relative to ch0 (initial -> drifted)
    offset_init = np.array([0.0, 0.008, -0.006, 0.005])
    gain_init = np.array([1.0, 1.012, 0.991, 1.007])
    skew_init = np.array([0.0, 1.2e-12, -1.5e-12, 0.9e-12])

    offset_drift = np.array([0.0, 0.011, -0.004, 0.002])
    gain_drift = np.array([1.0, 1.016, 0.988, 1.011])
    skew_drift = np.array([0.0, 1.8e-12, -0.9e-12, 1.4e-12])

    cal = TIBackgroundCalibrator(
        M=M,
        fs=fs,
        offset_mu=0.25,
        gain_mu=0.25,
        skew_estimator="msd",
        skew_mu=0.20,
        skew_method="farrow",
        n_taps=15,
    )

    rng = np.random.default_rng(42)
    eval_rng = np.random.default_rng(999)

    # Evaluate before calibration
    x_eval_before = synthesize_ti_sine(
        M, fs, n_eval, fin_eval, 0.45, offset_init, gain_init, skew_init,
        noise_rms=noise_rms, rng=eval_rng,
    )
    spec_before = analyze_spectrum(x_eval_before, fs=fs, create_plot=False)

    offset_hist = np.zeros((n_blocks, M))
    gain_hist = np.zeros((n_blocks, M))
    skew_hist = np.zeros((n_blocks, M))
    true_offset_hist = np.zeros((n_blocks, M))
    true_gain_hist = np.zeros((n_blocks, M))
    true_skew_hist = np.zeros((n_blocks, M))
    sndr_hist = np.zeros(n_blocks)
    sfdr_hist = np.zeros(n_blocks)

    for b in range(n_blocks):
        if b < drift_block:
            off_t, gain_t, skew_t = offset_init, gain_init, skew_init
        else:
            off_t, gain_t, skew_t = offset_drift, gain_drift, skew_drift

        # Evaluate causal performance BEFORE updating on block b
        x_probe = synthesize_ti_sine(
            M, fs, n_eval, fin_eval, 0.45, off_t, gain_t, skew_t,
            noise_rms=noise_rms, rng=np.random.default_rng(10_000 + b),
        )
        y_probe = cal.apply(x_probe)
        m_eval = analyze_spectrum(y_probe, fs=fs, create_plot=False)
        sndr_hist[b] = m_eval["sndr_dbc"]
        sfdr_hist[b] = m_eval["sfdr_dbc"]

        # Normal multitone operation: causal apply + blind background update
        x_op = synthesize_ti_multitone(
            M, fs, n_block, op_freqs, op_amps, off_t, gain_t, skew_t,
            noise_rms=noise_rms, rng=rng,
        )
        state = cal.process(x_op)
        offset_hist[b] = state["offset"]
        gain_hist[b] = state["gain"]
        skew_hist[b] = state["skew"]
        true_offset_hist[b] = off_t
        true_gain_hist[b] = gain_t
        true_skew_hist[b] = skew_t

    # Final held-out spectrum after convergence & drift recovery
    x_eval_after = synthesize_ti_sine(
        M, fs, n_eval, fin_eval, 0.45, offset_drift, gain_drift, skew_drift,
        noise_rms=noise_rms, rng=eval_rng,
    )
    y_eval_after = cal.apply(x_eval_after)
    spec_after = analyze_spectrum(y_eval_after, fs=fs, create_plot=False)

    print(f"Before cal: SNDR={spec_before['sndr_dbc']:.2f} dB, SFDR={spec_before['sfdr_dbc']:.2f} dBc")
    print(f"After  cal: SNDR={spec_after['sndr_dbc']:.2f} dB, SFDR={spec_after['sfdr_dbc']:.2f} dBc")
    print(f"True   offset (mV): {np.round(offset_drift * 1e3, 3).tolist()}")
    print(f"Est    offset (mV): {np.round(cal.offset_estimate * 1e3, 3).tolist()}")
    print(f"True   gain       : {np.round(gain_drift, 5).tolist()}")
    print(f"Est    gain       : {np.round(cal.gain_estimate, 5).tolist()}")
    print(f"True   skew (ps)  : {np.round(skew_drift * 1e12, 3).tolist()}")
    print(f"Est    skew (ps)  : {np.round(cal.skew_estimate * 1e12, 3).tolist()}")

    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    blocks = np.arange(n_blocks)

    fig, axes = plt.subplots(3, 2, figsize=(12, 11.5), layout="constrained")

    plt.sca(axes[0, 0])
    analyze_spectrum(x_eval_before, fs=fs)
    axes[0, 0].set_title(
        f"Before Calibration (SNDR={spec_before['sndr_dbc']:.1f} dB, "
        f"SFDR={spec_before['sfdr_dbc']:.1f} dBc)"
    )

    plt.sca(axes[0, 1])
    analyze_spectrum(y_eval_after, fs=fs)
    axes[0, 1].set_title(
        f"After Background Cal + Drift (SNDR={spec_after['sndr_dbc']:.1f} dB, "
        f"SFDR={spec_after['sfdr_dbc']:.1f} dBc)"
    )

    ax_o = axes[1, 0]
    for ch in range(1, M):
        ax_o.plot(blocks, offset_hist[:, ch] * 1e3, label=f"ch{ch} est", color=f"C{ch}")
        ax_o.plot(blocks, true_offset_hist[:, ch] * 1e3, "--", alpha=0.6, color=f"C{ch}")
    ax_o.axvline(drift_block, color="k", linestyle=":", alpha=0.6, label="thermal drift step")
    ax_o.set_xlabel("Background update block")
    ax_o.set_ylabel("Relative offset (mV)")
    ax_o.set_title("Blind Offset Tracking Under Multitone Input (dashed = truth)")
    ax_o.grid(True, alpha=0.3)
    ax_o.legend(fontsize=8, loc="center right", bbox_to_anchor=(0.99, 0.32))

    ax_g = axes[1, 1]
    for ch in range(1, M):
        ax_g.plot(blocks, (gain_hist[:, ch] - 1.0) * 100.0, label=f"ch{ch} est", color=f"C{ch}")
        ax_g.plot(blocks, (true_gain_hist[:, ch] - 1.0) * 100.0, "--", alpha=0.6, color=f"C{ch}")
    ax_g.axvline(drift_block, color="k", linestyle=":", alpha=0.6, label="thermal drift step")
    ax_g.set_xlabel("Background update block")
    ax_g.set_ylabel("Relative gain mismatch (%)")
    ax_g.set_title("Blind Gain Tracking Under Multitone Input (dashed = truth)")
    ax_g.grid(True, alpha=0.3)
    ax_g.legend(fontsize=8)

    ax_s = axes[2, 0]
    for ch in range(1, M):
        ax_s.plot(blocks, skew_hist[:, ch] * 1e12, label=f"ch{ch} est", color=f"C{ch}")
        ax_s.plot(blocks, true_skew_hist[:, ch] * 1e12, "--", alpha=0.6, color=f"C{ch}")
    ax_s.axvline(drift_block, color="k", linestyle=":", alpha=0.6, label="thermal drift step")
    ax_s.set_xlabel("Background update block")
    ax_s.set_ylabel("Relative timing skew (ps)")
    ax_s.set_title("Blind Skew Tracking Under Multitone Input (dashed = truth)")
    ax_s.grid(True, alpha=0.3)
    ax_s.legend(fontsize=8)

    ax_p = axes[2, 1]
    ax_p.plot(blocks, sndr_hist, label="SNDR (dB)", color="C0")
    ax_p.plot(blocks, sfdr_hist, label="SFDR (dBc)", color="C1")
    ax_p.axvline(drift_block, color="k", linestyle=":", alpha=0.6, label="thermal drift step")
    ax_p.set_xlabel("Background update block")
    ax_p.set_ylabel("Held-out tone performance (dB)")
    ax_p.set_title("Causal Held-Out Performance Trajectory (290 MHz probe)")
    ax_p.grid(True, alpha=0.3)
    ax_p.legend(fontsize=8)

    fig_path = output_dir / "exp_ti03_background_ti_calibration.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {fig_path}")


if __name__ == "__main__":
    main()
