"""Oversampled weight calibration: stopband depth, tone placement, and diagnostics.

This example complements ``exp_o04_inband_weight_calibration.py`` by probing
four practical capabilities and physical boundaries of FIR-weighted oversampled
calibration (``calibrate_weight_sine(..., osr=...)``):

1. Stopband depth under a near-band-edge out-of-band blocker on a 4th-order
   8-bit noise-shaping SAR (``OSR=64``): compares shallow (45 dB), default
   beta=8.6 (~88 dB at 1.5*fc), and deep ``filter_stopband_db=120 / 140`` FIRs
   on held-out FFT SNDR and L2 weight error.
2. Single-tone frequency placement sweep across ``(0, 0.5/osr)``, showing both
   mid-band harmonic/NTF interaction (worst near 0.4–0.5*fc) and band-edge
   harmonic loss + FIR roll-off, plus MSB and L2 weight errors.
3. Post-filter in-band conditioning diagnostics across a clean 6-bit NS-SAR,
   a genuine 3-bit NS-SAR with 7-element DWA, an added out-of-band Nyquist
   column (dropped before computing observable conditioning), and an in-band
   collinear pair stabilized by bit-subspace projection.
4. Automatic frequency estimation robustness (``freq=None``, ``nominal_weights=None``)
   on reversed, scrambled, mixed-polarity (bit-1 inverted), and full-rank weak
   (-54 dBFS) captures under 3rd-order shaped quantization noise.
"""

import argparse
import json
from math import comb
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np

from adctoolbox import calibrate_weight_sine
from adctoolbox.calibration import scale_calibration_output
from adctoolbox.models import sar_convert, sar_ideal_weights
from adctoolbox.spectrum import compute_spectrum


def simulate_error_feedback_sar(inputs, analog_weights, order, comparator_noise_rms=0.0):
    """Error-feedback noise-shaping SAR of order 1..4."""
    rng = np.random.default_rng(91)
    inputs_2d = inputs[:, None] if inputs.ndim == 1 else inputs
    coeffs = np.array(
        [((-1) ** k) * comb(order, k) for k in range(1, order + 1)],
        dtype=float,
    )
    n_samples, n_cap = inputs_2d.shape
    decisions = np.empty((n_samples, n_cap, len(analog_weights)), dtype=np.int8)
    e_hist = np.zeros((order, n_cap), dtype=float)
    lsb_half = analog_weights[-1] / 2.0
    overloads = 0
    for n in range(n_samples):
        v = inputs_2d[n] + coeffs @ e_hist
        overloads += int(np.count_nonzero((v < 0.0) | (v > 1.0)))
        d = sar_convert(v, analog_weights, comparator_noise_rms=comparator_noise_rms, rng=rng)
        decisions[n] = d
        q = d @ analog_weights + lsb_half
        e = q - v
        if order > 1:
            e_hist[1:] = e_hist[:-1]
        e_hist[0] = e
    return (decisions[:, 0, :] if inputs.ndim == 1 else decisions), overloads


def held_out_sndr(test_bits, weights, osr, win_type="hann", side_bin=1):
    return float(
        compute_spectrum(
            test_bits @ weights,
            fs=1,
            osr=osr,
            win_type=win_type,
            side_bin=side_bin,
            max_scale_range=(0, 1),
        )["metrics"]["sndr_dbc"]
    )


def run_study():
    """Run all four oversampled calibration verification studies."""
    nominal6 = sar_ideal_weights(6)
    analog6 = nominal6 * np.array([1.03, 0.98, 1.04, 0.94, 1.08, 0.90])
    analog6_ref = analog6 * nominal6.sum() / analog6.sum()

    # 1. Stopband depth under a near-band-edge blocker (4th-order 8-bit DSM, OSR=64)
    n_blk, burn_blk, osr_blk = 16384, 512, 64
    fc_blk = 0.5 / osr_blk
    t_blk = np.arange(n_blk + burn_blk) - burn_blk
    f_tr_blk, f_te_blk = 11 / n_blk, 17 / n_blk
    nominal8 = sar_ideal_weights(8)
    analog8 = nominal8 * np.array([1.02, 0.985, 1.03, 0.97, 1.04, 0.95, 1.05, 0.93])
    analog8_ref = analog8 * nominal8.sum() / analog8.sum()
    x_tr_blk = (
        0.5
        + 0.01 * np.sin(2 * np.pi * f_tr_blk * t_blk + 0.3)
        + 0.30 * np.sin(2 * np.pi * (1.65 * fc_blk) * t_blk + 0.7)
    )
    x_te_blk = 0.5 + 0.25 * np.sin(2 * np.pi * f_te_blk * t_blk + 1.1)
    b_tr_blk, ov_tr = simulate_error_feedback_sar(x_tr_blk, analog8, order=4)
    b_te_blk, ov_te = simulate_error_feedback_sar(x_te_blk, analog8, order=4)
    if ov_tr or ov_te:
        raise RuntimeError(f"Blocker study overloaded: train={ov_tr}, test={ov_te}")
    b_tr_blk, b_te_blk = b_tr_blk[burn_blk:], b_te_blk[burn_blk:]

    blocker_results = {}
    for label, sb in [
        ("Shallow (45 dB)", 45.0),
        ("Default (beta=8.6)", None),
        ("Deep (120 dB)", 120.0),
        ("Deep (140 dB)", 140.0),
    ]:
        fit = calibrate_weight_sine(
            b_tr_blk,
            freq=f_tr_blk,
            nominal_weights=nominal8,
            osr=osr_blk,
            filter_stopband_db=sb,
        )
        w = scale_calibration_output(fit, target_weights=nominal8)["weight"]
        blocker_results[label] = {
            "stopband_db": float(fit["calibration_filter"]["stopband_db"]),
            "numtaps": int(fit["calibration_filter"]["numtaps"]),
            "fit_inband_snr_db": float(fit["inband_snr_db"]),
            "held_out_sndr_db": held_out_sndr(
                b_te_blk, w, osr_blk, win_type="blackmanharris", side_bin=3
            ),
            "l2_weight_err": float(np.linalg.norm(w - analog8_ref)),
            "max_rel_weight_err": float(np.max(np.abs(w - analog8_ref) / analog8_ref)),
        }
    blocker_results["Analog reference"] = {
        "held_out_sndr_db": held_out_sndr(
            b_te_blk, analog8_ref, osr_blk, win_type="blackmanharris", side_bin=3
        )
    }

    # 2. Training-tone frequency placement sweep (2nd-order 6-bit NS-SAR, OSR=16)
    n_swp, burn_swp, osr_swp = 8192, 512, 16
    fc_swp = 0.5 / osr_swp
    t_swp = np.arange(n_swp + burn_swp) - burn_swp
    f_te_swp = 31 / n_swp
    b_te_swp, _ = simulate_error_feedback_sar(
        0.5 + 0.28 * np.sin(2 * np.pi * f_te_swp * t_swp + 1.3), analog6, order=2
    )
    b_te_swp = b_te_swp[burn_swp:]

    train_bins = [23, 53, 89, 131, 179, 211, 239]
    sweep_results = []
    for k_bin in train_bins:
        f_tr = k_bin / n_swp
        b_tr, _ = simulate_error_feedback_sar(
            0.5 + 0.33 * np.sin(2 * np.pi * f_tr * t_swp + 0.21), analog6, order=2
        )
        b_tr = b_tr[burn_swp:]
        fit = calibrate_weight_sine(b_tr, freq=f_tr, nominal_weights=nominal6, osr=osr_swp)
        w = scale_calibration_output(fit, target_weights=nominal6)["weight"]
        sweep_results.append({
            "train_bin": k_bin,
            "f_over_fc": float(f_tr / fc_swp),
            "held_out_sndr_db": held_out_sndr(b_te_swp, w, osr_swp),
            "msb_rel_weight_err": float(abs(w[0] - analog6_ref[0]) / analog6_ref[0]),
            "l2_weight_err": float(np.linalg.norm(w - analog6_ref)),
        })

    # 3. Post-filter in-band conditioning diagnostics
    b_base, _ = simulate_error_feedback_sar(
        0.5 + 0.30 * np.sin(2 * np.pi * (23 / n_swp) * t_swp + 0.3), analog6, order=2
    )
    b_base = b_base[burn_swp:].astype(float)
    nyq = np.where(np.arange(n_swp) % 2 == 0, 1.0, -1.0)

    # Genuine 3-bit 2nd-order NS-SAR with 7-element DWA thermometer encoding
    w3 = sar_ideal_weights(3)
    b3_ns, ov_dwa = simulate_error_feedback_sar(
        0.5 + 0.30 * np.sin(2 * np.pi * (23 / n_swp) * t_swp + 0.3), w3, order=2
    )
    if ov_dwa:
        raise RuntimeError(f"DWA study overloaded on {ov_dwa} samples.")
    codes3 = (b3_ns[burn_swp:] @ np.array([4, 2, 1])).astype(int)
    thermo = np.zeros((n_swp, 7), dtype=float)
    ptr = 0
    for idx, c in enumerate(codes3):
        for k in range(int(c)):
            thermo[idx, (ptr + k) % 7] = 1.0
        ptr = (ptr + int(c)) % 7

    cond_cases = [
        ("6-bit NS-SAR", b_base),
        ("3-bit NS-SAR + 7-elem DWA", thermo),
        ("NS-SAR + Nyquist col", np.column_stack([b_base, nyq])),
        ("NS-SAR + (b0 + 0.5*nyq)", np.column_stack([b_base, b_base[:, 0] + 0.5 * nyq])),
    ]
    conditioning_results = {}
    for label, mat in cond_cases:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = calibrate_weight_sine(mat, freq=23 / n_swp, osr=osr_swp)
        cf = fit["calibration_filter"]
        conditioning_results[label] = {
            "inband_condition_number": float(cf["inband_condition_number"]),
            "inband_min_retention_ratio": float(cf["inband_min_retention_ratio"]),
            "inband_unobservable_bits": cf["inband_unobservable_bits"].tolist(),
            "inband_rank_deficient": bool(cf["inband_rank_deficient"]),
            "warning_count": len(caught),
            "inband_snr_db": float(fit["inband_snr_db"]),
        }

    # 4. Auto-frequency robustness (all with freq=None, nominal_weights=None)
    f_noncoh = 23.3 / n_swp
    b_rev_src, _ = simulate_error_feedback_sar(
        0.5 + 0.25 * np.sin(2 * np.pi * f_noncoh * t_swp + 0.3), analog6, order=3
    )
    b_rev_src = b_rev_src[burn_swp:]
    b_mixed = b_rev_src.copy()
    b_mixed[:, 1] = 1 - b_mixed[:, 1]

    # Full-rank weak (-54 dBFS) 4-bit 3rd-order NS-SAR (broadband OOB > 10x inband)
    nom4 = sar_ideal_weights(4)
    ana4 = nom4 * np.array([1.02, 0.98, 1.03, 0.96])
    b_weak, ov_wk = simulate_error_feedback_sar(
        0.56 + 0.001 * np.sin(2 * np.pi * f_noncoh * t_swp + 0.3),
        ana4,
        order=3,
        comparator_noise_rms=2e-3,
    )
    if ov_wk:
        raise RuntimeError(f"Weak-tone study overloaded on {ov_wk} samples.")
    b_weak = b_weak[burn_swp:]

    auto_cases = [
        ("Reversed L=3", b_rev_src[:, ::-1]),
        ("Scrambled L=3", b_rev_src[:, [3, 0, 5, 1, 4, 2]]),
        ("Bit-1 Inverted L=3", b_mixed),
        ("Weak -54 dBFS L=3", b_weak),
    ]
    auto_freq_results = {}
    for label, mat in auto_cases:
        fit = calibrate_weight_sine(mat, freq=None, osr=osr_swp)
        auto_freq_results[label] = {
            "freq_error_bins": float(abs(fit["refined_frequency"] - f_noncoh) * n_swp),
            "inband_snr_db": float(fit["inband_snr_db"]),
            "rank_patch_applied": bool(fit["rank_patch"]["applied"]),
        }

    return {
        "blocker_stopband_study": blocker_results,
        "tone_placement_sweep": sweep_results,
        "inband_conditioning": conditioning_results,
        "auto_frequency_robustness": auto_freq_results,
    }


def save_figures(report, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), layout="constrained")

    # Panel 1: 4th-order 8-bit DSM blocker study
    ax = axes[0, 0]
    blk = report["blocker_stopband_study"]
    labels = ["Shallow (45 dB)", "Default (beta=8.6)", "Deep (120 dB)", "Deep (140 dB)"]
    fit_snrs = [blk[k]["fit_inband_snr_db"] for k in labels]
    ho_sndrs = [blk[k]["held_out_sndr_db"] for k in labels]
    x = np.arange(len(labels))
    ax.bar(x - 0.18, fit_snrs, width=0.35, color="#D55E00", label="Fit inband_snr_db")
    ax.bar(x + 0.18, ho_sndrs, width=0.35, color="#0072B2", label="Held-out FFT SNDR")
    ax.axhline(
        blk["Analog reference"]["held_out_sndr_db"],
        color="#009E73",
        ls="--",
        lw=1.5,
        label="Analog reference",
    )
    ax.set_xticks(x, labels, rotation=8, ha="right")
    ax.set_ylabel("SNR / SNDR (dB)")
    ax.set_title("1. 4th-Order 8-bit DSM + Blocker @ 1.65*fc")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower right")

    # Panel 2: Tone placement identifiability sweep
    ax = axes[0, 1]
    swp = report["tone_placement_sweep"]
    f_ratio = [row["f_over_fc"] for row in swp]
    sndr_swp = [row["held_out_sndr_db"] for row in swp]
    ax.plot(f_ratio, sndr_swp, "o-", color="#0072B2", lw=2)
    ax.axvline(1 / 3, color="#E69F00", ls="--", lw=1.2, label="H3 exits fc (fc/3)")
    ax.axvline(1 / 2, color="#D55E00", ls="--", lw=1.2, label="H2 exits fc (fc/2)")
    ax.axvline(0.75, color="#CC79A7", ls=":", lw=1.2, label="FIR -0.1 dB roll-off")
    ax.set_xlabel("Training tone frequency / fc")
    ax.set_ylabel("Held-out in-band SNDR (dB)")
    ax.set_title("2. Single-Tone Placement (Harmonic/NTF & Roll-off)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower left")

    # Panel 3: Post-filter in-band conditioning diagnostics (on observable columns)
    ax = axes[1, 0]
    cond = report["inband_conditioning"]
    c_labels = list(cond.keys())
    cond_vals = [cond[k]["inband_condition_number"] for k in c_labels]
    colors = ["#009E73", "#0072B2", "#E69F00", "#D55E00"]
    bars = ax.barh(np.arange(len(c_labels)), cond_vals, color=colors)
    ax.set_xscale("log")
    ax.set_xlim(1.0, max(cond_vals) * 20.0)
    for bar, key in zip(bars, c_labels):
        info = cond[key]
        if info["inband_unobservable_bits"]:
            note = f"dropped {info['inband_unobservable_bits']} -> obs cond={info['inband_condition_number']:.1f}"
        elif info["inband_rank_deficient"]:
            note = f"rank-def -> projected (cond={info['inband_condition_number']:.1e})"
        else:
            note = f"cond={info['inband_condition_number']:.1f}, SNR={info['inband_snr_db']:.1f} dB"
        if info["inband_rank_deficient"]:
            ax.text(
                bar.get_width() * 0.7,
                bar.get_y() + bar.get_height() / 2,
                note,
                va="center",
                ha="right",
                color="white",
                fontweight="bold",
                fontsize=8.0,
            )
        else:
            ax.text(
                bar.get_width() * 1.2,
                bar.get_y() + bar.get_height() / 2,
                note,
                va="center",
                fontsize=8.0,
            )
    ax.set_yticks(np.arange(len(c_labels)), c_labels)
    ax.set_xlabel("Observable-column in-band condition number (log scale)")
    ax.set_title("3. Post-Filter In-Band Conditioning Diagnostics")
    ax.grid(axis="x", alpha=0.25)

    # Panel 4: Auto-frequency robustness (all without nominal_weights)
    ax = axes[1, 1]
    af = report["auto_frequency_robustness"]
    a_labels = list(af.keys())
    a_snrs = [af[k]["inband_snr_db"] for k in a_labels]
    a_errs = [af[k]["freq_error_bins"] for k in a_labels]
    bars = ax.bar(np.arange(len(a_labels)), a_snrs, color="#0072B2", width=0.5)
    for bar, err in zip(bars, a_errs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            f"err={err:.4f} bin",
            ha="center",
            fontsize=8.2,
        )
    ax.set_xticks(np.arange(len(a_labels)), a_labels, rotation=10, ha="right")
    ax.set_ylim(0, max(a_snrs) + 15)
    ax.set_ylabel("Calibrated inband_snr_db (dB)")
    ax.set_title("4. Auto-Freq (freq=None, nominal_weights=None)")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Oversampled Weight Calibration: Capabilities & Physical Limits", fontsize=14)
    fig.savefig(
        output_dir / "oversampling_calibration_limits_and_diagnostics.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output")
    args = parser.parse_args()
    report = run_study()
    save_figures(report, args.output)
    (args.output / "oversampling_calibration_limits_and_diagnostics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    print(f"Saved figure and JSON report to {args.output.resolve()}")


if __name__ == "__main__":
    main()
