"""
Background Split-ADC bit-weight calibration under wideband excitation (no sine!).

Demonstrates ``SplitADCCalibrator`` (both fast-converging block-RLS and
hardware-friendly sample-by-sample NLMS) on a 12-bit Split-SAR ADC with
independent 4% unit-capacitor mismatch and top-MSB errors on Channel A and
Channel B:

- Both sub-ADCs sample the **same unknown wideband signal** (a random-phase
  multitone + bandlimited Gaussian signal — NO sine wave, NO reference DAC!).
- An intentional opposite input offset ``±0.02 FS`` separates the two channels'
  decision trajectories so ``bits_a - bits_b`` excites every bit weight.
- At block 40, Channel A experiences a sudden thermal MSB capacitor drift step;
  both online trackers re-converge automatically.
- Held-out single-tone captures (never fed to the calibrator) evaluate causal
  SNDR and SFDR at every block.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from adctoolbox import SplitADCCalibrator, analyze_spectrum, find_coherent_frequency
from adctoolbox.models import sar_apply_cap_mismatch, sar_convert, sar_ideal_weights


def split_sar_capture(
    vin: np.ndarray,
    weights_a: np.ndarray,
    weights_b: np.ndarray,
    *,
    offset_split: float,
    noise_rms: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert the same input with two offset-split SAR sub-ADCs."""
    bits_a = sar_convert(
        vin + offset_split,
        weights_a,
        quant_range=(-1.0, 1.0),
        sampling_noise_rms=noise_rms,
        rng=rng,
    )
    bits_b = sar_convert(
        vin - offset_split,
        weights_b,
        quant_range=(-1.0, 1.0),
        sampling_noise_rms=noise_rms,
        rng=rng,
    )
    return bits_a, bits_b


def wideband_stimulus(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Arbitrary non-sinusoidal wideband signal (6 random tones + Gaussian noise)."""
    t = np.arange(n_samples, dtype=float)
    freqs = rng.uniform(0.03, 0.44, size=6)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=6)
    amps = np.array([0.16, 0.14, 0.12, 0.11, 0.09, 0.08])
    sig = sum(a * np.sin(2.0 * np.pi * f * t + p) for a, f, p in zip(amps, freqs, phases))
    sig = sig + 0.08 * rng.standard_normal(n_samples)
    return np.clip(sig, -0.92, 0.92)


def main() -> None:
    num_bits = 12
    fs = 100e6
    n_block = 2048
    n_eval = 8192
    n_blocks = 80
    drift_block = 40
    offset_split = 0.02       # Intentional ±2% FS offset split between A and B
    noise_rms = 8e-5          # ~75 dB thermal floor

    w_nom = sar_ideal_weights(num_bits, redundant_bit=3)
    rng_chip = np.random.default_rng(17)
    w_a_init = sar_apply_cap_mismatch(w_nom, sigma=0.04, rng=rng_chip)
    w_b_init = sar_apply_cap_mismatch(w_nom, sigma=0.04, rng=rng_chip)
    # Prominent top-MSB capacitor errors (~55 dB uncalibrated SNDR pre-drift,
    # dropping to ~44 dB after the block-40 Channel A drift step)
    w_a_init[0] *= 1.018
    w_a_init[1] *= 0.985
    w_b_init[0] *= 0.984
    w_b_init[1] *= 1.014

    # Mid-run thermal drift step on Channel A's top two MSB capacitors
    w_a_drift = w_a_init.copy()
    w_a_drift[0] *= 0.975
    w_a_drift[1] *= 1.020

    cal_rls = SplitADCCalibrator(w_nom, method="rls", forgetting_factor=0.88, ridge=1e-10)
    cal_nlms = SplitADCCalibrator(w_nom, method="nlms", mu=0.35)

    # Held-out evaluation sine (never seen by either calibrator)
    f_eval, _ = find_coherent_frequency(fs, 19.3e6, n_eval)
    t_eval = np.arange(n_eval) / fs
    vin_eval = 0.85 * np.sin(2.0 * np.pi * f_eval * t_eval + 0.41)

    eval_rng0 = np.random.default_rng(500)
    ba0, bb0 = split_sar_capture(
        vin_eval, w_a_init, w_b_init, offset_split=offset_split, noise_rms=noise_rms, rng=eval_rng0
    )
    y_uncal = 0.5 * (ba0.astype(float) @ w_nom + bb0.astype(float) @ w_nom)
    spec_before = analyze_spectrum(y_uncal, fs=fs, create_plot=False)

    sndr_uncal = np.zeros(n_blocks)
    sndr_rls = np.zeros(n_blocks)
    sndr_nlms = np.zeros(n_blocks)
    diff_rms_rls = np.zeros(n_blocks)
    diff_rms_nlms = np.zeros(n_blocks)

    op_rng = np.random.default_rng(123)
    for b in range(n_blocks):
        w_a = w_a_init if b < drift_block else w_a_drift
        w_b = w_b_init

        # Causal held-out evaluation BEFORE updating on block b
        ba_e, bb_e = split_sar_capture(
            vin_eval, w_a, w_b, offset_split=offset_split, noise_rms=noise_rms,
            rng=np.random.default_rng(2000 + b),
        )
        y_u = 0.5 * (ba_e.astype(float) @ w_nom + bb_e.astype(float) @ w_nom)
        sndr_uncal[b] = analyze_spectrum(y_u, fs=fs, create_plot=False)["sndr_dbc"]
        sndr_rls[b] = analyze_spectrum(
            cal_rls.apply(ba_e, bb_e)["calibrated_signal"], fs=fs, create_plot=False
        )["sndr_dbc"]
        sndr_nlms[b] = analyze_spectrum(
            cal_nlms.apply(ba_e, bb_e)["calibrated_signal"], fs=fs, create_plot=False
        )["sndr_dbc"]

        # Normal wideband operation: feed identical raw bit blocks to both trackers
        vin_op = wideband_stimulus(n_block, op_rng)
        ba_op, bb_op = split_sar_capture(
            vin_op, w_a, w_b, offset_split=offset_split, noise_rms=noise_rms, rng=op_rng
        )
        r_rls = cal_rls.process(ba_op, bb_op)
        r_nlms = cal_nlms.process(ba_op, bb_op)
        diff_rms_rls[b] = r_rls["difference_rms"]
        diff_rms_nlms[b] = r_nlms["difference_rms"]

    # Final held-out spectrum after convergence and drift recovery
    ba_f, bb_f = split_sar_capture(
        vin_eval, w_a_drift, w_b_init, offset_split=offset_split, noise_rms=noise_rms,
        rng=np.random.default_rng(9999),
    )
    y_after_rls = cal_rls.apply(ba_f, bb_f)["calibrated_signal"]
    y_after_nlms = cal_nlms.apply(ba_f, bb_f)["calibrated_signal"]
    spec_rls = analyze_spectrum(y_after_rls, fs=fs, create_plot=False)
    spec_nlms = analyze_spectrum(y_after_nlms, fs=fs, create_plot=False)

    print(f"Uncalibrated  : SNDR={spec_before['sndr_dbc']:6.2f} dB, SFDR={spec_before['sfdr_dbc']:6.2f} dBc")
    print(f"Split-ADC NLMS: SNDR={spec_nlms['sndr_dbc']:6.2f} dB, SFDR={spec_nlms['sfdr_dbc']:6.2f} dBc")
    print(f"Split-ADC RLS : SNDR={spec_rls['sndr_dbc']:6.2f} dB, SFDR={spec_rls['sfdr_dbc']:6.2f} dBc")

    # Plot 2x2 summary figure
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    blocks = np.arange(n_blocks)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), layout="constrained")

    plt.sca(axes[0, 0])
    analyze_spectrum(y_uncal, fs=fs)
    axes[0, 0].set_title(
        f"Uncalibrated Split-SAR (SNDR={spec_before['sndr_dbc']:.1f} dB, "
        f"SFDR={spec_before['sfdr_dbc']:.1f} dBc)"
    )

    plt.sca(axes[0, 1])
    analyze_spectrum(y_after_rls, fs=fs)
    axes[0, 1].set_title(
        f"After Blind Split-ADC RLS + Drift (SNDR={spec_rls['sndr_dbc']:.1f} dB, "
        f"SFDR={spec_rls['sfdr_dbc']:.1f} dBc)"
    )

    ax_sn = axes[1, 0]
    ax_sn.plot(blocks, sndr_uncal, color="#888888", linestyle="--", label="Uncalibrated")
    ax_sn.plot(blocks, sndr_nlms, color="C1", label="Split-ADC NLMS (per-sample)")
    ax_sn.plot(blocks, sndr_rls, color="C0", lw=1.8, label="Split-ADC RLS (block-EMA)")
    ax_sn.axvline(drift_block, color="k", linestyle=":", alpha=0.6, label="Ch-A MSB drift step")
    ax_sn.set_xlabel("Wideband background block (2048 samples/block)")
    ax_sn.set_ylabel("Held-out sine SNDR (dB)")
    ax_sn.set_title("Causal Convergence Under Wideband Input (No Sine Training)")
    ax_sn.grid(True, alpha=0.3)
    ax_sn.legend(fontsize=8)

    ax_d = axes[1, 1]
    ax_d.semilogy(blocks, diff_rms_nlms, color="C1", label="NLMS |y_A - y_B| RMS")
    ax_d.semilogy(blocks, diff_rms_rls, color="C0", lw=1.8, label="RLS |y_A - y_B| RMS")
    ax_d.axvline(drift_block, color="k", linestyle=":", alpha=0.6, label="Ch-A MSB drift step")
    ax_d.set_xlabel("Wideband background block")
    ax_d.set_ylabel("Observable inter-channel residual RMS")
    ax_d.set_title("Blind Inter-Channel Error Residual (Only Signal Seen by Tracker)")
    ax_d.grid(True, which="both", alpha=0.3)
    ax_d.legend(fontsize=8)

    fig_path = output_dir / "exp_cal13_split_adc_background.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {fig_path}")


if __name__ == "__main__":
    main()
