"""
Background three-PN HDC calibration: window scaling & float vs. fixed-point.

Models a 1.5-bit pipeline stage (signed coarse codes ``{-1, 0, 1}``, nominal
gain 2, 13-bit backend) with four simultaneous analog impairments:

- Interstage gain error (``gain = 2.04`` vs. nominal ``2.00``)
- Cubic residue-amplifier distortion (``cubic = -0.24``)
- One-tap residue memory (``history = 0.12``)
- Two-element DAC capacitor mismatch (``delta = 0.012``) with balanced random
  role swapping (``selection`` in ``{-1, +1}``)

Three independent binary PN streams inject ``dither_peak / 3 * sum(pn_signs)``
before the amplifier (``dither_peak = 0.24``, within backend headroom with zero
rail clipping). Sweeps two consecutive correlation windows across window
lengths ``2^14``–``2^17`` (two windows let window 2 estimate memory and DAC
mismatch after window 1 linearizes the amplifier) for both floating-point
(``fixed=False``) and bit-accurate 28-bit fixed-point (``fixed=True``)
``DitherHDCTracker``, illustrating float/fixed parity, finite-record 3rd-order
moment variance, and the oracle cubic-inverse ceiling on a held-out sine test.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from adctoolbox import DitherHDCTracker, analyze_spectrum


def _simulate_hdc_stage(
    x: np.ndarray,
    rng: np.random.Generator,
    *,
    gain: float = 2.04,
    cubic: float = -0.24,
    history: float = 0.12,
    delta: float = 0.012,
    dither_peak: float = 0.24,
    backend_bits: int = 13,
    noise_rms: float = 2e-4,
) -> dict[str, np.ndarray]:
    """Behavioral 1.5-bit stage with 3-PN dither, cubic distortion, memory, and DAC mismatch."""
    n = len(x)
    pn_signs = rng.choice((-1, 1), size=(n, 3)).astype(np.int64)
    selection = rng.choice((-1, 1), size=n).astype(np.int64)
    stage_code = np.where(x > 0.25, 1, np.where(x < -0.25, -1, 0)).astype(np.int64)

    probe = (dither_peak / 3.0) * pn_signs.sum(axis=1)
    v = x - (1.0 + delta * selection) * (stage_code / 2.0) + probe
    v_prev = np.empty_like(v)
    v_prev[0] = 0.0
    v_prev[1:] = v[:-1]

    t = v + (history / gain) * v_prev
    analog = gain * t + 2.0 * cubic * (t**3) + rng.normal(0.0, noise_rms, n)

    levels = 2**backend_bits
    codes = np.clip(np.floor((analog + 1.0) * levels / 2.0), 0, levels - 1).astype(np.int64)
    backend = (codes + 0.5) * 2.0 / levels - 1.0
    rails = (codes == 0) | (codes == levels - 1)
    return {
        "backend": backend,
        "pn_signs": pn_signs,
        "stage_code": stage_code,
        "selection": selection,
        "rails": rails,
    }


def main(*, window_log2_list: tuple[int, ...] = (14, 15, 16, 17)) -> None:
    n_windows = 2
    max_len = n_windows * (1 << window_log2_list[-1])
    n_test = 16384
    dither_peak = 0.24
    gain, cubic, history, delta = 2.04, -0.24, 0.12, 0.012
    target_coeff = {
        "linear": 2.0 / gain,
        "cubic": 2.0 * cubic / gain,
        "memory": history / gain,
        "dac_mismatch": delta,
    }

    # Single contiguous multi-tone training stream (zero backend rails)
    n_tr = np.arange(max_len)
    x_tr = (
        0.24 * np.sin(2.0 * np.pi * (4485 / 32768) * n_tr + 0.37)
        + 0.14 * np.sin(2.0 * np.pi * (10211 / 32768) * n_tr + 1.19)
    )
    cap_tr = _simulate_hdc_stage(
        x_tr, np.random.default_rng(71), gain=gain, cubic=cubic,
        history=history, delta=delta, dither_peak=dither_peak,
    )
    assert not np.any(cap_tr["rails"]), "Expected zero backend rails in training stream"

    # Held-out coherent single-tone test capture (learn=False frozen evaluation)
    n_t = np.arange(n_test + 64)
    x_test = 0.54 * np.sin(2.0 * np.pi * (2243 / n_test) * n_t + 0.51)
    cap_test = _simulate_hdc_stage(
        x_test, np.random.default_rng(303), gain=gain, cubic=cubic,
        history=history, delta=delta, dither_peak=dither_peak,
    )
    assert not np.any(cap_test["rails"]), "Expected zero backend rails in test capture"

    test_args = (
        cap_test["backend"], cap_test["pn_signs"], cap_test["stage_code"],
        cap_test["selection"], cap_test["rails"],
    )
    y_uncal = DitherHDCTracker(fixed=False, dither_peak=dither_peak).process(
        *test_args, learn=False
    )["calibrated_signal"][64:]
    y_oracle = DitherHDCTracker(
        fixed=False, dither_peak=dither_peak, initial_coefficients=target_coeff
    ).process(*test_args, learn=False)["calibrated_signal"][64:]
    m_uncal = analyze_spectrum(y_uncal, win_type="boxcar", side_bin=0, create_plot=False)
    m_oracle = analyze_spectrum(y_oracle, win_type="boxcar", side_bin=0, create_plot=False)

    sndr_flt, sfdr_flt, sndr_fix, sfdr_fix = [], [], [], []
    coeffs_flt, coeffs_fix = [], []
    y_fix_last = None

    print(f"=== Three-PN Pipeline HDC Calibration (dither_peak={dither_peak}, {n_windows} windows/point) ===")
    print(f"  Uncalibrated         : SNDR={m_uncal['sndr_dbc']:6.2f} dB, SFDR={m_uncal['sfdr_dbc']:6.2f} dBc")
    print(f"  Oracle cubic inverse : SNDR={m_oracle['sndr_dbc']:6.2f} dB, SFDR={m_oracle['sfdr_dbc']:6.2f} dBc")

    for wlog in window_log2_list:
        total = n_windows * (1 << wlog)
        tr_args = (
            cap_tr["backend"][:total], cap_tr["pn_signs"][:total],
            cap_tr["stage_code"][:total], cap_tr["selection"][:total], cap_tr["rails"][:total],
        )
        t_flt = DitherHDCTracker(fixed=False, window_log2=wlog, dither_peak=dither_peak, controller_latency=0)
        t_fix = DitherHDCTracker(fixed=True, window_log2=wlog, dither_peak=dither_peak, controller_latency=0)
        r_flt = t_flt.process(*tr_args)
        r_fix = t_fix.process(*tr_args)
        assert r_flt["updates"] == n_windows and r_fix["updates"] == n_windows

        y_flt = t_flt.process(*test_args, learn=False)["calibrated_signal"][64:]
        y_fix = t_fix.process(*test_args, learn=False)["calibrated_signal"][64:]
        m_flt = analyze_spectrum(y_flt, win_type="boxcar", side_bin=0, create_plot=False)
        m_fix = analyze_spectrum(y_fix, win_type="boxcar", side_bin=0, create_plot=False)

        sndr_flt.append(m_flt["sndr_dbc"])
        sfdr_flt.append(m_flt["sfdr_dbc"])
        sndr_fix.append(m_fix["sndr_dbc"])
        sfdr_fix.append(m_fix["sfdr_dbc"])
        coeffs_flt.append(t_flt.coefficients)
        coeffs_fix.append(t_fix.coefficients)
        y_fix_last = y_fix
        print(
            f"  {n_windows}x2^{wlog:<2d} ({total:6d} samp): "
            f"float={m_flt['sndr_dbc']:5.2f}/{m_flt['sfdr_dbc']:5.2f} dB | "
            f"fixed28={m_fix['sndr_dbc']:5.2f}/{m_fix['sfdr_dbc']:5.2f} dB"
        )

    last_wlog = window_log2_list[-1]
    print(f"  Final {n_windows}x2^{last_wlog} coefficients (fixed28 vs. analytic target):")
    for k in ("linear", "cubic", "memory", "dac_mismatch"):
        print(f"    {k:13s}: est={coeffs_fix[-1][k]:+.5f}  target={target_coeff[k]:+.5f}")

    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.8), layout="constrained")

    analyze_spectrum(y_uncal, win_type="boxcar", side_bin=0, ax=axes[0, 0])
    axes[0, 0].set_title(
        f"Uncalibrated Stage (SNDR={m_uncal['sndr_dbc']:.1f} dB, SFDR={m_uncal['sfdr_dbc']:.1f} dBc)"
    )

    analyze_spectrum(y_fix_last, win_type="boxcar", side_bin=0, ax=axes[0, 1])
    axes[0, 1].set_title(
        f"28-bit Fixed-Point HDC ({n_windows}x2^{last_wlog}: SNDR={sndr_fix[-1]:.1f} dB, SFDR={sfdr_fix[-1]:.1f} dBc)"
    )

    # Bottom-left: Coefficient estimates vs. window length (Float lines vs Fixed28 dots vs Targets)
    ax = axes[1, 0]
    w_arr = np.array(window_log2_list)
    for key, color, label in (
        ("linear", "C0", "c1 (linear)"),
        ("cubic", "C1", "k3 (cubic)"),
        ("memory", "C2", "h (memory)"),
        ("dac_mismatch", "C3", "delta (DAC)"),
    ):
        ax.plot(w_arr, [c[key] for c in coeffs_flt], color=color, ls="-", lw=1.5, label=label)
        ax.plot(w_arr, [c[key] for c in coeffs_fix], color=color, ls="", marker="o", ms=5.0)
        ax.axhline(target_coeff[key], color=color, ls=":", lw=1.0, alpha=0.75)
    ax.set_xticks(w_arr, [f"2^{w}" for w in window_log2_list])
    ax.set_xlabel("Window Length (2 windows/point; lines=float, dots=fixed28, dotted=target)")
    ax.set_ylabel("Digital Inverse Coefficient")
    ax.set_title("HDC Coefficients (2-Window Updates): Float vs. Fixed-28")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, ncol=2)

    # Bottom-right: Held-out SNDR / SFDR vs. window length + oracle ceiling
    ax = axes[1, 1]
    ax.plot(w_arr, sndr_flt, "C0-", lw=1.6, label="SNDR (float)")
    ax.plot(w_arr, sndr_fix, "C0o", ms=5.5, label="SNDR (fixed28)")
    ax.plot(w_arr, sfdr_flt, "C1-", lw=1.6, label="SFDR (float)")
    ax.plot(w_arr, sfdr_fix, "C1s", ms=5.0, label="SFDR (fixed28)")
    ax.axhline(m_oracle["sndr_dbc"], color="C2", ls="-.", lw=1.1, label=f"Oracle SNDR ({m_oracle['sndr_dbc']:.1f} dB)")
    ax.axhline(m_uncal["sndr_dbc"], color="0.5", ls="--", lw=1.1, label=f"Uncal SNDR ({m_uncal['sndr_dbc']:.1f} dB)")
    ax.set_xticks(w_arr, [f"2^{w}" for w in window_log2_list])
    ax.set_xlabel("Single Estimation Window Length (samples)")
    ax.set_ylabel("Held-Out Performance (dB / dBc)")
    ax.set_title("Window-Length Scaling vs. Oracle Cubic-Inverse Ceiling")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, ncol=2)

    fig_path = output_dir / "exp_cal08_hdc_background.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {fig_path}")


if __name__ == "__main__":
    main()
