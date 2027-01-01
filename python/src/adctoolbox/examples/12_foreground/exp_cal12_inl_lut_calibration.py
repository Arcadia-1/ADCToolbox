"""
Foreground INL-LUT calibration: smooth curvature vs. segmented MSB-jump errors.

Demonstrates ``fit_inl_lut`` and ``apply_inl_lut`` built directly from a
zero-reference sine histogram (no precision reference channel required!):

1. **Smooth nonlinearity** (2nd/3rd-order distortion): both polynomial fitting
   and INL-LUT linearize the converter cleanly.
2. **Segmented / MSB-jump nonlinearity** (sharp step discontinuities at
   segmented DAC transitions, plus curvature): low-order polynomials cannot
   represent step jumps, whereas a full INL-LUT recovers near-ideal SNDR/SFDR.
3. **Memory vs. linearity tradeoff**: sweeps compressed piecewise-linear LUT
   sizes (8..256 segments) against the full 4096-entry LUT.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from adctoolbox import (
    analyze_spectrum,
    apply_inl_lut,
    find_coherent_frequency,
    fit_inl_lut,
)
from adctoolbox.calibration import apply_calibration, fit_calibration_polynomial


def quantize_with_nonlinearity(
    x: np.ndarray,
    num_bits: int,
    *,
    k2: float = 0.0,
    k3: float = 0.0,
    segment_steps_lsb: np.ndarray | None = None,
) -> np.ndarray:
    """Quantize input in [-1, 1] with smooth distortion and optional MSB segment jumps."""
    full_scale = 2**num_bits
    lsb = 2.0 / full_scale

    # Apply smooth front-end curvature
    y = x + k2 * (x**2) + k3 * (x**3)

    # Apply non-smooth segmented-DAC transition steps (8 equal segments across [-1, 1])
    if segment_steps_lsb is not None:
        n_seg = len(segment_steps_lsb)
        seg_idx = np.clip(
            np.floor((x + 1.0) / 2.0 * n_seg).astype(int), 0, n_seg - 1
        )
        y = y + segment_steps_lsb[seg_idx] * lsb

    codes = np.floor((y + 1.0) / 2.0 * full_scale).astype(np.int64)
    return np.clip(codes, 0, full_scale - 1)


def main() -> None:
    num_bits = 12
    fs = 100e6
    n_cal = 2**18          # Histogram calibration capture (262k samples, zero reference!)
    n_test = 2**14         # Held-out test FFT capture at a different frequency & amplitude
    noise_rms = 0.15 * (2.0 / 2**num_bits)

    rng_cal = np.random.default_rng(11)
    rng_test = np.random.default_rng(22)

    # Calibration sine at 0.99 FS (clip_percent=0.01 trims outer histogram edge codes)
    f_cal, _ = find_coherent_frequency(fs, 11.3e6, n_cal)
    t_cal = np.arange(n_cal) / fs
    x_cal = 0.99 * np.sin(2.0 * np.pi * f_cal * t_cal + 0.19) + noise_rms * rng_cal.standard_normal(n_cal)

    # Held-out test sine at a distinct frequency and 0.85 FS amplitude
    f_test, _ = find_coherent_frequency(fs, 27.9e6, n_test)
    t_test = np.arange(n_test) / fs
    x_test = 0.85 * np.sin(2.0 * np.pi * f_test * t_test + 0.73) + noise_rms * rng_test.standard_normal(n_test)

    # 8-segment MSB DAC mismatch errors (in LSB) — non-smooth staircase jumps!
    seg_jumps = np.array([0.0, 1.8, -2.4, 2.1, -3.2, 2.6, -1.9, 0.8])

    plants = {
        "Smooth (k2+k3)": dict(k2=0.004, k3=-0.012, segment_steps_lsb=None),
        "Segmented MSB Jumps + Curvature": dict(k2=0.002, k3=-0.006, segment_steps_lsb=seg_jumps),
    }

    summary = {}
    seg_counts = [8, 16, 32, 64, 128, 256]
    seg_sndr = {}

    for label, params in plants.items():
        c_cal = quantize_with_nonlinearity(x_cal, num_bits, **params)
        c_test = quantize_with_nonlinearity(x_test, num_bits, **params)

        # 1. Raw uncalibrated
        m_raw = analyze_spectrum(c_test.astype(float), fs=fs, create_plot=False)

        # 2. Oracle-reference 5th-order polynomial baseline (for contrast: even WITH ideal
        #    reference labels, a smooth polynomial struggles on non-smooth MSB jumps!)
        poly_fit = fit_calibration_polynomial(c_cal.astype(float), x_cal, degree=5, ridge=1e-10)
        y_poly = apply_calibration(c_test.astype(float), poly_fit["model"])["calibrated_signal"]
        m_poly = analyze_spectrum(y_poly, fs=fs, create_plot=False)

        # 3. Zero-reference full INL-LUT from sine histogram
        lut_full = fit_inl_lut(c_cal, stimulus="sine", num_bits=num_bits, clip_percent=0.01, mode="full")
        y_full = apply_inl_lut(c_test, lut_full)["calibrated_codes"]
        m_full = analyze_spectrum(y_full, fs=fs, create_plot=False)

        # 4. Piecewise-linear LUT sweep
        pw_scores = []
        lut_pw32_model = None
        for n_seg in seg_counts:
            lut_pw = fit_inl_lut(
                c_cal, stimulus="sine", num_bits=num_bits, clip_percent=0.01,
                mode="piecewise", n_segments=n_seg,
            )
            if n_seg == 32:
                lut_pw32_model = lut_pw["model"]
            y_pw = apply_inl_lut(c_test, lut_pw)["calibrated_codes"]
            pw_scores.append(analyze_spectrum(y_pw, fs=fs, create_plot=False)["sndr_dbc"])
        seg_sndr[label] = pw_scores

        summary[label] = {
            "raw": m_raw,
            "poly5": m_poly,
            "lut_full": m_full,
            "lut_obj": lut_full,
            "lut_pw32": lut_pw32_model,
            "c_test": c_test,
            "y_full": y_full,
        }

        print(f"=== {label} ===")
        print(f"  Raw       : SNDR={m_raw['sndr_dbc']:6.2f} dB, SFDR={m_raw['sfdr_dbc']:6.2f} dBc")
        print(f"  Poly-5    : SNDR={m_poly['sndr_dbc']:6.2f} dB, SFDR={m_poly['sfdr_dbc']:6.2f} dBc")
        print(f"  INL-LUT   : SNDR={m_full['sndr_dbc']:6.2f} dB, SFDR={m_full['sfdr_dbc']:6.2f} dBc "
              f"(INL_pp={lut_full['diagnostics']['inl_pp_lsb']:.2f} LSB)")

    # Plot 2x2 summary figure
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    seg_key = "Segmented MSB Jumps + Curvature"
    seg_res = summary[seg_key]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), layout="constrained")

    plt.sca(axes[0, 0])
    analyze_spectrum(seg_res["c_test"].astype(float), fs=fs)
    axes[0, 0].set_title(
        f"Segmented ADC Before Cal (SNDR={seg_res['raw']['sndr_dbc']:.1f} dB, "
        f"SFDR={seg_res['raw']['sfdr_dbc']:.1f} dBc)"
    )

    plt.sca(axes[0, 1])
    analyze_spectrum(seg_res["y_full"], fs=fs)
    axes[0, 1].set_title(
        f"After Zero-Ref INL-LUT (SNDR={seg_res['lut_full']['sndr_dbc']:.1f} dB, "
        f"SFDR={seg_res['lut_full']['sfdr_dbc']:.1f} dBc)"
    )

    # Bottom-left: Learned INL-LUT curve for segmented ADC
    ax_lut = axes[1, 0]
    lut_m = seg_res["lut_obj"]["model"]
    code_axis = np.arange(lut_m["code_min"], lut_m["code_max"] + 1)
    n_entries = len(lut_m["correction_lsb"])
    ax_lut.plot(code_axis, lut_m["correction_lsb"], color="C0", lw=1.2,
                label=f"Full INL-LUT ({n_entries} entries)")
    lut_pw32 = seg_res["lut_pw32"]
    ax_lut.plot(lut_pw32["knot_codes"], lut_pw32["correction_lsb"], "o-", color="C1", ms=3.5, lw=1.1,
                label=f"Piecewise LUT ({len(lut_pw32['knot_codes'])} knots)")
    ax_lut.set_xlabel("ADC Code")
    ax_lut.set_ylabel("LUT Correction (LSB)")
    ax_lut.set_title("Learned Zero-Reference INL Correction Table")
    ax_lut.grid(True, alpha=0.3)
    ax_lut.legend(fontsize=8)

    # Bottom-right: Method comparison & piecewise LUT memory tradeoff
    ax_cmp = axes[1, 1]
    for color, (label, scores) in zip(("C0", "C3"), seg_sndr.items()):
        ax_cmp.plot(seg_counts, scores, "o-", color=color, label=f"{label}: Piecewise LUT")
        ax_cmp.axhline(summary[label]["lut_full"]["sndr_dbc"], color=color, linestyle="--", alpha=0.7,
                       label=f"{label}: Full LUT")
        ax_cmp.axhline(summary[label]["poly5"]["sndr_dbc"], color=color, linestyle=":", alpha=0.8,
                       label=f"{label}: Poly-5 (ref)")
    ax_cmp.set_xscale("log", base=2)
    ax_cmp.set_xticks(seg_counts, [str(s) for s in seg_counts])
    ax_cmp.set_xlabel("Piecewise LUT segments (log2 scale)")
    ax_cmp.set_ylabel("Held-out SNDR (dB)")
    ax_cmp.set_title("Memory vs. Linearity: Piecewise LUT vs. Full LUT vs. Poly-5")
    ax_cmp.grid(True, alpha=0.3)
    ax_cmp.legend(fontsize=7.5, loc="lower right")

    fig_path = output_dir / "exp_cal12_inl_lut_calibration.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {fig_path}")


if __name__ == "__main__":
    main()
