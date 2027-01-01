"""
Oversampling demo: Multi-bit Delta-Sigma DAC mismatch — DWA/DEM vs. Weight Calibration.

Compares mismatch-shaping DEM algorithms (Thermometer, Random DEM, DWA, Bi-DWA,
FILO-DWA) against oversampled digital bit-weight calibration
(``calibrate_weight_sine(..., osr=OSR, filter_stopband_db=140)``) on a
closed-loop 2nd-order 16-element (4-bit) Delta-Sigma modulator with 1% unit-DAC
capacitor mismatch (``sigma = 0.01``).

Key engineering takeaway:
- **DWA / Bi-DWA / FILO-DWA** require no calibration capture and push feedback
  DAC mismatch out of band with 1st-order shaping (+20+ dB in-band SNDR), at
  the cost of higher unit-element switching activity.
- **Oversampled digital weight calibration** applied directly to the static
  thermometer selection matrix cancels feedback-DAC mismatch digitally with
  zero extra DAC switching (lowest switching energy) and generalizes cleanly to
  a held-out frequency and amplitude once all 16 unit elements are excited.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from adctoolbox import (
    analyze_spectrum,
    calibrate_weight_sine,
    dem_select,
    find_coherent_frequency,
)
from adctoolbox.oversampling import dac_mismatch_output


_SUPPORTED_LOOP_DEM = ("thermometer", "random", "dwa", "bidwa", "filo_dwa")


def simulate_dsm2_with_dac_mismatch(
    x: np.ndarray,
    unit_weights: np.ndarray,
    dem_method: str,
    *,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a 2nd-order CIFB multi-bit Delta-Sigma ADC with feedback DAC mismatch.

    Loop equations (standard NTF = (1 - z^-1)^2):
        v1[n+1] = v1[n] + x[n] - y_fb[n]
        v2[n+1] = v2[n] + v1[n+1] - y_fb[n]
        code[n] = clip(round((v2[n] + 1) * M / 2), 0, M)
        y_fb[n] = 2 * (sel[n] @ unit_weights) / M - 1

    Returns
    -------
    codes : ndarray of shape (N,), int64
        Quantizer integer output codes in ``[0, M]``.
    selection : ndarray of shape (N, M), int8
        Feedback DAC unit-element selection matrix actually driven in the loop.
    """
    if dem_method not in _SUPPORTED_LOOP_DEM:
        raise ValueError(
            f"Unsupported dem_method {dem_method!r}; choose from {', '.join(_SUPPORTED_LOOP_DEM)}"
        )

    m = len(unit_weights)
    n = len(x)
    rng = np.random.default_rng(seed)
    codes = np.empty(n, dtype=np.int64)
    selection = np.zeros((n, m), dtype=np.int8)

    # Online element-selection states matching dem_select() bit-for-bit
    ptr = 0
    fwd_ptr = 0
    rev_ptr = 0
    chain = np.arange(m, dtype=np.int64)
    prev_c = 0

    v1 = 0.0
    v2 = 0.0
    half_m = 0.5 * m
    scale = 2.0 / m

    for i in range(n):
        c = int(np.clip(np.rint((v2 + 1.0) * half_m), 0, m))
        codes[i] = c

        # Advance FILO-DWA pointer unconditionally for i > 0 (even when c is 0 or m),
        # matching dem_select(..., method='filo_dwa') identically.
        if dem_method == "filo_dwa" and i > 0:
            ptr = (ptr + prev_c) % m

        row = selection[i]
        if c == m:
            row[:] = 1
        elif c > 0:
            if dem_method == "thermometer":
                row[:c] = 1
            elif dem_method == "random":
                row[rng.choice(m, size=c, replace=False)] = 1
            elif dem_method == "dwa":
                end = ptr + c
                if end <= m:
                    row[ptr:end] = 1
                else:
                    row[ptr:] = 1
                    row[: end - m] = 1
            elif dem_method == "bidwa":
                if i % 2 == 0:
                    end = fwd_ptr + c
                    if end <= m:
                        row[fwd_ptr:end] = 1
                    else:
                        row[fwd_ptr:] = 1
                        row[: end - m] = 1
                else:
                    end = rev_ptr + c
                    if end <= m:
                        row[m - end : m - rev_ptr] = 1
                    else:
                        row[: m - rev_ptr] = 1
                        row[m - (end - m) :] = 1
            elif dem_method == "filo_dwa":
                if i == 0:
                    row[:c] = 1
                elif ptr + c <= m:
                    sel_idx = chain[ptr : ptr + c]
                    row[sel_idx] = 1
                    chain = np.concatenate((sel_idx, chain[:ptr], chain[ptr + c :]))
                else:
                    wrapped = ptr + c - m
                    sel_idx = np.concatenate((chain[ptr:], chain[:wrapped]))
                    row[sel_idx] = 1
                    chain = np.concatenate(
                        (chain[:wrapped], chain[ptr:], chain[wrapped:ptr])
                    )

        # Advance pointers for methods that update after selection
        if dem_method == "dwa":
            ptr = (ptr + c) % m
        elif dem_method == "bidwa":
            if i % 2 == 0:
                fwd_ptr = (fwd_ptr + c) % m
            else:
                rev_ptr = (rev_ptr + c) % m
        prev_c = c

        y_fb = scale * float(row @ unit_weights) - 1.0
        v1 = v1 + x[i] - y_fb
        v2 = v2 + v1 - y_fb

    return codes, selection


def main() -> None:
    M = 16
    osr = 32
    fs = 100e6
    n_fft = 2**15
    n_warmup = 256
    n_total = n_fft + n_warmup
    sigma = 0.01  # 1% unit-DAC capacitor mismatch

    rng = np.random.default_rng(7)
    unit_weights = 1.0 + sigma * rng.standard_normal(M)
    unit_weights /= np.mean(unit_weights)  # Isolate pure mismatch (zero overall gain error)

    # Calibration tone at 0.78 FS exercises all 16 thermometer elements (codes 0..16),
    # while held-out evaluation tone uses a distinct frequency and 0.55 FS amplitude.
    f_cal, _ = find_coherent_frequency(fs, fs / (2 * osr) * 0.27, n_fft)
    f_test, _ = find_coherent_frequency(fs, fs / (2 * osr) * 0.41, n_fft)
    t = np.arange(n_total) / fs
    x_cal = 0.78 * np.sin(2.0 * np.pi * f_cal * t + 0.23)
    x_test = 0.55 * np.sin(2.0 * np.pi * f_test * t + 0.89)

    methods = [
        ("Thermometer (raw)", "thermometer"),
        ("Random DEM", "random"),
        ("DWA", "dwa"),
        ("Bi-DWA", "bidwa"),
        ("FILO-DWA", "filo_dwa"),
    ]

    results = {}
    signals = {}
    saved_selections = {}

    # 0. Ideal matched-DAC reference
    codes_ideal, _ = simulate_dsm2_with_dac_mismatch(x_test, np.ones(M), "thermometer")
    y_ideal = 2.0 * codes_ideal[n_warmup:] / M - 1.0
    m_ideal = analyze_spectrum(y_ideal, fs=fs, osr=osr, create_plot=False)

    # 1. Run each DEM scheme in the closed-loop DSM
    for label, key in methods:
        codes, sel = simulate_dsm2_with_dac_mismatch(x_test, unit_weights, key, seed=101)
        if key != "random":
            # Verify exact bit-for-bit parity between the online DSM loop and public dem_select()
            assert np.array_equal(dem_select(codes, M, method=key), sel), f"{key} loop mismatch"
        codes_eval = codes[n_warmup:]
        sel_eval = sel[n_warmup:]
        saved_selections[key] = sel_eval
        dac_info = dac_mismatch_output(sel_eval, unit_weights=unit_weights)
        y = 2.0 * codes_eval / M - 1.0
        spec = analyze_spectrum(y, fs=fs, osr=osr, create_plot=False)
        results[label] = {
            "sndr_dbc": spec["sndr_dbc"],
            "sfdr_dbc": spec["sfdr_dbc"],
            "transitions": dac_info["transitions_per_sample"],
        }
        signals[label] = y

    # 2. Digital oversampled weight calibration on static thermometer DAC:
    #    Fit weights on full-swing x_cal (0.78 FS), evaluate frozen weights on held-out x_test (0.55 FS).
    _, sel_cal = simulate_dsm2_with_dac_mismatch(x_cal, unit_weights, "thermometer")
    sel_cal_eval = sel_cal[n_warmup:]
    sel_test_eval = saved_selections["thermometer"]

    cal = calibrate_weight_sine(
        sel_cal_eval,
        freq=f_cal / fs,
        osr=osr,
        filter_stopband_db=140.0,
        harmonic_order=1,
    )
    y_cal_heldout = sel_test_eval.astype(float) @ cal["weight"]
    spec_cal = analyze_spectrum(y_cal_heldout, fs=fs, osr=osr, create_plot=False)
    trans_therm = results["Thermometer (raw)"]["transitions"]
    results["Therm + Cal (OSR)"] = {
        "sndr_dbc": spec_cal["sndr_dbc"],
        "sfdr_dbc": spec_cal["sfdr_dbc"],
        "transitions": trans_therm,
    }
    signals["Therm + Cal (OSR)"] = y_cal_heldout

    print(f"Ideal matched DAC (OSR={osr}): SNDR={m_ideal['sndr_dbc']:.2f} dB, SFDR={m_ideal['sfdr_dbc']:.2f} dBc")
    print("-" * 74)
    print(f"{'Method':<22} | {'SNDR (dB)':>10} | {'SFDR (dBc)':>10} | {'Toggles/clk':>12}")
    print("-" * 74)
    for label, r in results.items():
        print(f"{label:<22} | {r['sndr_dbc']:10.2f} | {r['sfdr_dbc']:10.2f} | {r['transitions']:12.2f}")

    # Plot 2x2 comparison figure
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), layout="constrained")

    plt.sca(axes[0, 0])
    analyze_spectrum(signals["Thermometer (raw)"], fs=fs, osr=osr)
    axes[0, 0].set_title(
        f"Thermometer Raw (SNDR={results['Thermometer (raw)']['sndr_dbc']:.1f} dB)"
    )

    plt.sca(axes[0, 1])
    analyze_spectrum(signals["DWA"], fs=fs, osr=osr)
    axes[0, 1].set_title(
        f"DWA 1st-Order Shaping (SNDR={results['DWA']['sndr_dbc']:.1f} dB)"
    )

    plt.sca(axes[1, 0])
    analyze_spectrum(signals["Therm + Cal (OSR)"], fs=fs, osr=osr)
    axes[1, 0].set_title(
        f"Thermometer + Digital Cal (Held-Out SNDR={results['Therm + Cal (OSR)']['sndr_dbc']:.1f} dB)"
    )

    ax_bar = axes[1, 1]
    labels = list(results.keys())
    x_pos = np.arange(len(labels))
    sndrs = [results[k]["sndr_dbc"] for k in labels]
    sfdrs = [results[k]["sfdr_dbc"] for k in labels]
    toggles = [results[k]["transitions"] for k in labels]

    ax_bar.bar(x_pos - 0.18, sndrs, width=0.36, label="In-band SNDR (dB)", color="C0")
    ax_bar.bar(x_pos + 0.18, sfdrs, width=0.36, label="In-band SFDR (dBc)", color="C1")
    ax_bar.axhline(m_ideal["sndr_dbc"], color="k", linestyle="--", alpha=0.6,
                   label=f"Ideal DAC SNDR ({m_ideal['sndr_dbc']:.1f} dB)")
    for i, tog in enumerate(toggles):
        ax_bar.text(i, max(sndrs[i], sfdrs[i]) + 1.5, f"{tog:.1f}/clk",
                    ha="center", va="bottom", fontsize=7.5, color="#333333")
    ax_bar.set_xticks(x_pos, labels, rotation=22, ha="right", fontsize=8.5)
    ax_bar.set_ylabel("dB (annotated with toggles/sample)")
    ax_bar.set_title("16-Unit 2nd-Order DSM (1% Mismatch, OSR=32)")
    ax_bar.set_ylim(0, max(sfdrs) + 15)
    ax_bar.grid(axis="y", alpha=0.3)
    ax_bar.legend(fontsize=8, loc="lower right")

    fig_path = output_dir / "exp_o06_dwa_dem_vs_calibration.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {fig_path}")


if __name__ == "__main__":
    main()
