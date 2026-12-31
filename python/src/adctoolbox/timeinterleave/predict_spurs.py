"""Predict TI-ADC spur locations and magnitudes from per-channel mismatch.

Uses an exact single-tone complex-gain model:

- **Offset mismatch**  ->  spurs at ``k * fs / M`` (``k = 1..M//2``)
- **Gain + skew mismatch**  ->  spurs at ``fin + k * fs / M`` (``k = 0..M-1``)

For each, spur components follow from the M-point DFT of the per-channel
mismatch sequence, divided by M. An offset pattern is real, so its coefficients
k and M-k are one tone at the same frequency, reported once at twice the size.

Skew is folded into the complex per-channel gain
``alpha_m = gain_m · e^{j 2π fin · t_m}``. For generic ``fin`` (not an integer
multiple of ``fs / (2M)``), all M folded gain/skew frequencies are distinct.
When ``fin`` is a resonant multiple of ``fs / (2M)``, ``gain_skew`` components
folding onto the same frequency in ``[0, fs/2]`` (including onto the carrier
itself) are coherently combined with conjugate reflection and input carrier
``phase`` (for ``x(t) = A cos(2π fin t + phase)``).

``'offset'`` and ``'gain_skew'`` spurs are returned as separate attribution
categories (each coherently combined within its own category). If ``fin`` is an
exact integer multiple of ``fs / M`` where an offset spur coincides with a
gain/skew spur or the carrier, the total observed FFT bin is the coherent
complex sum of both categories.
"""
from __future__ import annotations

import numpy as np

from adctoolbox.fundamentals.frequency import fold_frequency_to_nyquist


def predict_spurs(
    params: dict,
    fs: float,
    fin: float | None = None,
    full_scale: float = 1.0,
    phase: float | None = None,
) -> list[dict]:
    """
    Predict TI-ADC spur frequencies and magnitudes.

    Parameters
    ----------
    params : dict
        Output of :func:`extract_mismatch_sine`. Must contain ``gain``, ``offset``,
        ``skew``, and at least one of ``fin`` / ``A``; ``fin`` can also be supplied
        via the argument below.
    fs : float
        Aggregate sample rate (Hz).
    fin : float, optional
        Input-tone frequency. Defaults to ``params['fin']`` if present.
    full_scale : float, default 1.0
        Signal full-scale (peak) used as the dBFS reference. If your ``x`` was
        scaled so the ideal sine has peak amplitude ``A``, set
        ``full_scale = A_full_scale`` — usually the converter's peak code.
    phase : float, optional
        Input tone initial phase in radians for ``A * cos(2*pi*fin*t + phase)``.
        Defaults to ``params['phase']`` if present, else ``0.0``. Has no effect
        on generic frequencies where all M folded tones are distinct, and
        determines exact coherent interference when ``fin`` is an integer
        multiple of ``fs / (2M)`` where direct and reflected aliases coincide.

    Returns
    -------
    spurs : list of dict
        One dict per predicted spur with keys:

        - ``freq_hz`` : spur frequency folded to ``[0, fs/2]``
        - ``kind``    : ``'offset'`` or ``'gain_skew'``
        - ``k``       : spur index in the M-point DFT (offset: 1..M//2,
          gain_skew: smallest contributing index in 1..M-1)
        - ``amp``     : spur amplitude in the same units as ``x``
        - ``dbfs``    : spur magnitude in dBFS (relative to ``full_scale``)
        - ``dbc``     : spur magnitude in dBc (relative to fundamental)
    """
    gain = np.asarray(params["gain"], dtype=float)
    offset = np.asarray(params["offset"], dtype=float)
    skew = np.asarray(params["skew"], dtype=float)
    A_in = float(params.get("A", 1.0))

    if fin is None:
        fin = params.get("fin")
        if fin is None:
            raise ValueError("fin must be provided via argument or params['fin']")
    fin = float(fin)
    fs = float(fs)
    full_scale = float(full_scale)
    if not np.isfinite(fin):
        raise ValueError(f"fin must be finite, got {fin!r}")
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError(f"fs must be finite and positive, got {fs!r}")
    if not np.isfinite(full_scale) or full_scale <= 0.0:
        raise ValueError(f"full_scale must be finite and positive, got {full_scale!r}")

    if phase is None:
        raw_phase = params.get("phase", 0.0)
        phase = 0.0 if raw_phase is None else float(raw_phase)
    else:
        phase = float(phase)
    if not np.isfinite(phase):
        raise ValueError(f"phase must be finite, got {phase!r}")

    M = gain.size
    if M == 0:
        raise ValueError("gain / offset / skew must be non-empty")
    if not (offset.size == M and skew.size == M):
        raise ValueError("gain / offset / skew must all have length M")

    # Exact complex Fourier coefficients of the periodic per-channel response:
    #   alpha[n mod M] = sum_{k=0}^{M-1} c[k] * exp(j * 2*pi * k * n / M)
    # For x(t) = A_in * cos(2*pi*fin*t + phase), the real output contains:
    #   (A_in/2) * sum_k [ c[k]*e^{j*phase} * e^{j*2*pi*(fin + k*fs/M)*n/fs}
    #                    + conj(c[k])*e^{-j*phase} * e^{-j*2*pi*(fin + k*fs/M)*n/fs} ]
    alpha = gain * np.exp(1j * 2 * np.pi * fin * skew)
    c = np.fft.fft(alpha) / M
    exp_p = np.exp(1j * phase)
    exp_m = np.conj(exp_p)

    freq_tol = 1e-12 * fs
    half_fs = 0.5 * fs

    # Group gain/skew DFT terms by their folded frequency in [0, fs/2] so
    # direct and conjugate-reflected aliases combine coherently.
    gs_groups: list[dict] = []
    for k in range(M):
        f_mod = float((fin + k * fs / M) % fs)
        if f_mod <= freq_tol or (fs - f_mod) <= freq_tol:
            f_fold = 0.0
            is_dc = True
            is_nyq = False
            # Real DC contribution: (A_in/2) * (c[k]*e^{j*p} + conj(c[k])*e^{-j*p})
            contrib = complex(A_in * np.real(c[k] * exp_p), 0.0)
        elif abs(f_mod - half_fs) <= freq_tol:
            f_fold = half_fs
            is_dc = False
            is_nyq = True
            # Real Nyquist tone (-1)^n: (A_in/2) * (c[k]*e^{j*p} + conj(c[k])*e^{-j*p})
            contrib = complex(A_in * np.real(c[k] * exp_p), 0.0)
        elif f_mod < half_fs:
            f_fold = f_mod
            is_dc = False
            is_nyq = False
            contrib = A_in * c[k] * exp_p
        else:
            f_fold = fs - f_mod
            is_dc = False
            is_nyq = False
            contrib = A_in * np.conj(c[k]) * exp_m

        matched = None
        for grp in gs_groups:
            if abs(grp["freq_hz"] - f_fold) <= freq_tol:
                matched = grp
                break
        if matched is None:
            gs_groups.append(
                {
                    "freq_hz": f_fold,
                    "phasor": contrib,
                    "ks": [k],
                    "is_dc": is_dc,
                    "is_nyq": is_nyq,
                }
            )
        else:
            matched["phasor"] += contrib
            matched["ks"].append(k)

    # Identify carrier group (the folded frequency containing k = 0). Any other
    # DFT index folding onto the carrier coherently modifies the carrier itself
    # rather than creating a separate spur at the carrier frequency.
    carrier_group = next(grp for grp in gs_groups if 0 in grp["ks"])
    fundamental_amp = float(np.abs(carrier_group["phasor"]))
    # Both real DC (amp * 1) and real Nyquist (amp * (-1)^n) carry RMS power amp^2
    # vs a sinusoid's amp^2 / 2, so their equivalent sine amplitude is amp * sqrt(2).
    fund_equiv = (
        fundamental_amp * np.sqrt(2.0)
        if (carrier_group["is_nyq"] or carrier_group["is_dc"])
        else fundamental_amp
    )
    fund_dbfs = 20 * np.log10(max(fund_equiv / full_scale, 1e-300))

    def _to_db(amp: float, is_nyquist_real: bool = False) -> tuple[float, float]:
        if amp <= 0:
            return (-np.inf, -np.inf)
        # A real Nyquist tone amp * (-1)^n has RMS power amp^2 (twice a sinusoid's
        # amp^2 / 2), so its equivalent sine amplitude for dBFS/dBc is amp * sqrt(2).
        equiv_amp = amp * np.sqrt(2.0) if is_nyquist_real else amp
        dbfs = 20 * np.log10(equiv_amp / full_scale)
        dbc = dbfs - fund_dbfs
        return dbfs, dbc

    spurs: list[dict] = []

    # ---- offset spurs: DFT of offset sequence ----
    # A real offset pattern puts O[k] and O[M-k] = conj(O[k]) on the same folded
    # frequency: together they are one tone of amplitude 2|O[k]|/M. Only k = M/2
    # is its own mirror (alternating Nyquist sequence).
    O = np.fft.fft(offset)
    for k in range(1, M // 2 + 1):
        f = float(fold_frequency_to_nyquist(k * fs / M, fs))
        is_nyq = (2 * k == M)
        amp = np.abs(O[k]) / M * (1 if is_nyq else 2)
        dbfs, dbc = _to_db(amp, is_nyquist_real=is_nyq)
        spurs.append(
            {"freq_hz": f, "kind": "offset", "k": int(k),
             "amp": float(amp), "dbfs": float(dbfs), "dbc": float(dbc)}
        )

    # ---- gain + skew spurs: coherently combined folded DFT components ----
    for grp in gs_groups:
        if grp is carrier_group or grp["is_dc"]:
            continue
        amp = float(np.abs(grp["phasor"]))
        dbfs, dbc = _to_db(amp, is_nyquist_real=grp["is_nyq"])
        spurs.append(
            {"freq_hz": float(grp["freq_hz"]), "kind": "gain_skew",
             "k": int(min(grp["ks"])),
             "amp": amp, "dbfs": float(dbfs), "dbc": float(dbc)}
        )

    spurs.sort(key=lambda s: s["freq_hz"])
    return spurs
