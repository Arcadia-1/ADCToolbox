"""
Background PN-dither interstage gain calibration (``DitherGainTracker``).

Models a 2.5-bit (7-level) coarse + 12-bit backend pipeline ADC (nominal
interstage gain 4.0) whose residue-amplifier gain drifts over time from 3.84
to 4.14. A known binary PN probe (``probe_amplitude = 0.0625``) is injected
after the coarse decision and before the residue amplifier:

    q = coarse_quantize(x)
    r = Q_backend(G * (x - q + a * p) + residue_noise)
    y = q + r / G_est - a * p

Compares three paths across 64 contiguous blocks (including an intentional
transient overload block that verifies rail-clipping hold safety):

1. **Uncalibrated**: fixed nominal gain ``G = 4.0``.
2. **Frozen foreground**: exact initial gain ``3.84`` (accurate before drift,
   degrades once temperature/supply drift moves gain to ``4.14``).
3. **Background ``DitherGainTracker``**: tracks gain causally from observable
   codes and PN signs alone, holding updates automatically on backend rails.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from adctoolbox import DitherGainTracker, analyze_spectrum
from adctoolbox.calibration import apply_dither_gain


def _convert_pipeline_block(
    signal: np.ndarray,
    gain: np.ndarray,
    rng_pn: np.random.Generator,
    rng_noise: np.random.Generator,
    *,
    probe_amplitude: float = 0.0625,
    backend_bits: int = 12,
    input_noise_rms: float = 1.2e-4,
    residue_noise_rms: float = 1.0e-4,
) -> dict[str, np.ndarray]:
    """Behavioral 7-level coarse + 12-bit backend pipeline stage."""
    pn = np.where(rng_pn.random(signal.size) < 0.5, -1.0, 1.0)
    sampled = signal + rng_noise.normal(0.0, input_noise_rms, signal.size)
    coarse_idx = np.searchsorted(np.arange(-5, 6, 2) / 8.0, sampled)
    coarse = (coarse_idx - 3.0) / 4.0
    residue_analog = gain * (sampled - coarse + probe_amplitude * pn)
    residue_analog += rng_noise.normal(0.0, residue_noise_rms, signal.size)
    levels = 2**backend_bits
    codes = np.clip(np.floor((residue_analog + 1.0) * levels / 2.0), 0, levels - 1).astype(np.int64)
    backend = (codes + 0.5) * 2.0 / levels - 1.0
    return {"coarse": coarse, "backend": backend, "backend_code": codes, "pn": pn}


def main() -> None:
    block_size = 4096
    n_blocks = 64
    probe_amp = 0.0625
    backend_bits = 12
    tone_bin = 509  # Coherent odd bin (~0.124 * Fs)
    freq = tone_bin / block_size

    # Smooth drift from G=3.84 to G=4.14 across blocks 20..44
    block_idx = np.arange(n_blocks)
    gain_profile = 3.84 + 0.30 / (1.0 + np.exp(-(block_idx - 32.0) / 3.5))

    rng_pn = np.random.default_rng(101)
    rng_noise = np.random.default_rng(202)
    tracker = DitherGainTracker(
        probe_amplitude=probe_amp,
        initial_gain=4.0,
        backend_bits=backend_bits,
        gain_bounds=(2.5, 5.5),
        learning_rate=0.18,
    )

    true_gains = np.empty(n_blocks)
    est_gains = np.empty(n_blocks)
    statuses = []
    sndr_uncal = np.empty(n_blocks)
    sndr_fg = np.empty(n_blocks)
    sndr_bg = np.empty(n_blocks)

    last_uncal = last_bg = None
    overload_block = 48  # Inject a single transient overload to demonstrate rail-hold

    for b in range(n_blocks):
        n = np.arange(b * block_size, (b + 1) * block_size)
        amp = 1.08 if b == overload_block else 0.72
        x = amp * np.sin(2.0 * np.pi * freq * n + 0.23)
        g_true = float(gain_profile[b])
        cap = _convert_pipeline_block(
            x, np.full(block_size, g_true), rng_pn, rng_noise,
            probe_amplitude=probe_amp, backend_bits=backend_bits,
        )

        # Causal processing: apply active gain first, then update for next block
        bg_res = tracker.process(cap["coarse"], cap["backend"], cap["pn"], cap["backend_code"])
        uncal_sig = apply_dither_gain(
            cap["coarse"], cap["backend"], cap["pn"], gain_estimate=4.0, probe_amplitude=probe_amp
        )["calibrated_signal"]
        fg_sig = apply_dither_gain(
            cap["coarse"], cap["backend"], cap["pn"], gain_estimate=float(gain_profile[0]), probe_amplitude=probe_amp
        )["calibrated_signal"]

        true_gains[b] = g_true
        est_gains[b] = bg_res["gain_used"]
        statuses.append(bg_res["status"])

        sndr_uncal[b] = analyze_spectrum(uncal_sig, win_type="boxcar", side_bin=0, create_plot=False)["sndr_dbc"]
        sndr_fg[b] = analyze_spectrum(fg_sig, win_type="boxcar", side_bin=0, create_plot=False)["sndr_dbc"]
        sndr_bg[b] = analyze_spectrum(bg_res["calibrated_signal"], win_type="boxcar", side_bin=0, create_plot=False)["sndr_dbc"]

        if b == n_blocks - 1:
            last_uncal = uncal_sig
            last_bg = bg_res["calibrated_signal"]

    assert statuses[overload_block] == "held_backend_rail", "Expected rail-hold on transient overload block"

    m_uncal = analyze_spectrum(last_uncal, win_type="boxcar", side_bin=0, create_plot=False)
    m_bg = analyze_spectrum(last_bg, win_type="boxcar", side_bin=0, create_plot=False)
    print(f"=== Pipeline Background PN-Dither Gain Tracking ({n_blocks} x {block_size} samples) ===")
    print(f"  True final gain : {true_gains[-1]:.4f} | Tracked gain : {est_gains[-1]:.4f} "
          f"(updates={tracker.updates}, overload status={statuses[overload_block]!r})")
    print(f"  Uncalibrated    : SNDR={m_uncal['sndr_dbc']:6.2f} dB, SFDR={m_uncal['sfdr_dbc']:6.2f} dBc")
    print(f"  Frozen FG (init): SNDR={sndr_fg[-1]:6.2f} dB")
    print(f"  Background PN   : SNDR={m_bg['sndr_dbc']:6.2f} dB, SFDR={m_bg['sfdr_dbc']:6.2f} dBc")

    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.8), layout="constrained")

    analyze_spectrum(last_uncal, win_type="boxcar", side_bin=0, ax=axes[0, 0])
    axes[0, 0].set_title(
        f"Post-Drift Uncalibrated (SNDR={m_uncal['sndr_dbc']:.1f} dB, SFDR={m_uncal['sfdr_dbc']:.1f} dBc)"
    )

    analyze_spectrum(last_bg, win_type="boxcar", side_bin=0, ax=axes[0, 1])
    axes[0, 1].set_title(
        f"Post-Drift DitherGainTracker (SNDR={m_bg['sndr_dbc']:.1f} dB, SFDR={m_bg['sfdr_dbc']:.1f} dBc)"
    )

    ax = axes[1, 0]
    ax.plot(block_idx, true_gains, "k-", lw=2.0, label="True Drifting Gain")
    ax.axhline(gain_profile[0], color="C3", ls="--", lw=1.2, label="Frozen Foreground (Initial)")
    ax.plot(block_idx, est_gains, "C0o-", ms=3.0, lw=1.3, label="DitherGainTracker Estimate")
    ax.axvline(overload_block, color="C1", ls=":", lw=1.3, label="Transient Overload (Rail Hold)")
    ax.set_xlabel("Block Index (4096 samples / block)")
    ax.set_ylabel("Residue Gain G")
    ax.set_title("Causal Interstage Gain Tracking & Rail-Hold Stability")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.plot(block_idx, sndr_uncal, "0.55", lw=1.2, label="Uncalibrated (G=4.0)")
    ax.plot(block_idx, sndr_fg, "C3--", lw=1.3, label="Frozen Foreground")
    ax.plot(block_idx, sndr_bg, "C0-", lw=1.6, label="Background DitherGainTracker")
    ax.axvline(overload_block, color="C1", ls=":", lw=1.3, label="Overload Block")
    ax.set_xlabel("Block Index")
    ax.set_ylabel("Held-Out Block SNDR (dB)")
    ax.set_title("SNDR Tracking Under Gain Drift")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")

    fig_path = output_dir / "exp_cal01_dither_background.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {fig_path}")


if __name__ == "__main__":
    main()
