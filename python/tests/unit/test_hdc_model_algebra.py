"""Exact rational-algebra verification of the HDC switched-cap model basis and phase equations.

Replaces the standalone dated audit scripts under docs/experiments/ while
preserving every algebraic identity check documented in
docs/experiments/hdc-model-basis.md and
docs/experiments/hdc-physical-state-and-phases.md.
"""
from fractions import Fraction as F
import math
from random import Random

import pytest


def test_hdc_charge_and_inversion_identities():
    """Exact rational checks over all 216 mismatch/selection/code/PN combinations."""
    checks = 0
    for delta in (F(-3, 100), F(0), F(3, 250)):
        for s in (-1, 1):
            for q in (-1, 0, 1):
                for x in (F(-4, 5), F(137, 1000), F(4, 5)):
                    cf, cs = 1 - delta * s, 1 + delta * s
                    residue = ((cf + cs) * x - cs * q) / cf
                    y = (q + residue) / 2
                    assert y + delta * s * (q - y) == x
                    delta_ratio = cs / cf - 1
                    assert delta_ratio == 2 * delta * s / (1 - delta * s)
                    for psum in (-3, -1, 1, 3):
                        fixed_charge = (30 * x - 15 * (1 + delta * s) * q + 2 * psum) / 15
                        d = F(psum, 15)
                        assert fixed_charge == 2 * (x - (1 + delta * s) * q / 2 + d)
                        yy = F(q, 2) + fixed_charge / 2 - d
                        assert yy + delta * s * q / 2 == x
                        checks += 1
    assert checks == 216

    # Analytic one-pole to one-tap FIR truncation bounds on |z| = 1.
    for gain, history, expected_tail in [
        (F(194, 100), F(6, 100), 0.0009870585654748849),
        (F(204, 100), F(12, 100), 0.003676470588235294),
    ]:
        h = history / gain
        worst_tail = h * h / (1 - abs(h))
        assert float(worst_tail) == pytest.approx(expected_tail, rel=1e-12)


def test_hdc_phase_table_state_and_finite_gain_identities():
    """Exact rational charge-conservation and state-recursion checks for the phase table."""
    rng = Random(20261102)
    cf, cx = F(15), F(30)
    cp = [F(2)] * 3
    delta = F(3, 250)
    cd = [15 * (1 + delta), 15 * (1 - delta)]
    caps = [cx, cf, *cd, *cp]
    ct = sum(caps)
    assert ct == 81
    assert cf / ct == F(15, 81)

    samples = []
    for _ in range(128):
        x = F(rng.randrange(-70, 71), 100)
        q = 1 if x > F(1, 4) else -1 if x < -F(1, 4) else 0
        selected = rng.randrange(2)
        p = [rng.choice((-1, 1)) for _ in range(3)]
        u = [F(q if j == selected else 0) for j in range(2)]
        samples.append((x, u, p))

    settings = {
        "ideal": [F(0)] * 7,
        "feedback_only": [F(0), F(1, 17), F(0), F(0), F(0), F(0), F(0)],
        "equal_reset": [F(1, 50)] * 7,
        "unequal_reset": [F(1, 100), F(1, 17), F(1, 80), F(1, 60), F(1, 90), F(1, 70), F(1, 50)],
    }

    ideal_state_cases = 0
    equal_reset_cases = 0
    static_finite_gain_cases = 0
    for name, rho in settings.items():
        previous_voltage = [F(0)] * 7  # plate alpha minus plate beta at end of phase A
        previous_b = F(0)
        previous_u = [F(0), F(0)]
        previous_p = [F(0)] * 3
        input_filter = F(0)
        for x, u, p in samples:
            target = [-x, F(0), F(0), F(0), F(0), F(0), F(0)]
            reset_voltage = [t + r * (w - t) for t, r, w in zip(target, rho, previous_voltage)]
            q_initial = sum(c * w for c, w in zip(caps, reset_voltage))
            dac = sum(c * w for c, w in zip(cd, u))
            pn = sum(c * w for c, w in zip(cp, p))
            b_from_charge = (-q_initial - dac + pn) / cf
            b_from_state = (
                cx / cf * (1 - rho[0]) * x
                - dac / cf
                + pn / cf
                + rho[1] * previous_b
                + sum(c * r * w for c, r, w in zip(cd, rho[2:4], previous_u)) / cf
                - sum(c * r * w for c, r, w in zip(cp, rho[4:], previous_p)) / cf
            )
            assert b_from_charge == b_from_state
            if name == "equal_reset":
                rr = rho[0]
                input_filter = cx / cf * (1 - rr) * x + rr * input_filter
                assert b_from_charge == input_filter - dac / cf + pn / cf
                equal_reset_cases += 1
            if name == "ideal":
                for aol in (F(20), F(100), F(1000)):
                    b_finite = (-q_initial - dac + pn) / (cf + ct / aol)
                    m = -b_finite / aol
                    assert ct * m - cf * b_finite - dac + pn == q_initial
                    static_finite_gain_cases += 1
            previous_voltage = [F(0), -b_from_charge, *[-z for z in u], *[F(z) for z in p]]
            previous_b, previous_u, previous_p = b_from_charge, u, p
            ideal_state_cases += 1

    assert ideal_state_cases == 512
    assert equal_reset_cases == 128
    assert static_finite_gain_cases == 384

    finite_state_cases = 0
    for aol in (F(20), F(100), F(1000)):
        den = cf + ct / aol
        for name, rho in settings.items():
            previous_voltage = [F(0)] * 7
            previous_b = F(0)
            previous_u = [F(0)] * 2
            previous_p = [F(0)] * 3
            rho_weight = sum(c * r for c, r in zip(caps, rho))
            input_filter = F(0)
            for x, u, p in samples:
                target = [-x, F(0), F(0), F(0), F(0), F(0), F(0)]
                reset_voltage = [t + r * (w - t) for t, r, w in zip(target, rho, previous_voltage)]
                qi = sum(c * w for c, w in zip(caps, reset_voltage))
                dac = sum(c * w for c, w in zip(cd, u))
                pn = sum(c * w for c, w in zip(cp, p))
                bb = (-qi - dac + pn) / den
                expected = (
                    cx * (1 - rho[0]) * x
                    - dac
                    + pn
                    + (cf * rho[1] + rho_weight / aol) * previous_b
                    + sum(c * r * w for c, r, w in zip(cd, rho[2:4], previous_u))
                    - sum(c * r * w for c, r, w in zip(cp, rho[4:], previous_p))
                ) / den
                assert bb == expected
                m = -bb / aol
                assert ct * m - cf * bb - dac + pn == qi
                if name == "equal_reset":
                    rr = rho[0]
                    input_filter = cx / den * (1 - rr) * x + rr * input_filter
                    assert bb == input_filter - dac / den + pn / den
                previous_voltage = [m, m - bb, *[m - z for z in u], *[m + z for z in p]]
                previous_b, previous_u, previous_p = bb, u, p
                finite_state_cases += 1

    assert finite_state_cases == 1536

    # Conditional one-tap memory mapping bounds documented in Section 6 (6.1 & 6.2).
    for gain, history, expected_rho, expected_residual in [
        (F(194, 100), F(6, 100), 0.03188436603252205, 0.0009574468085106382),
        (F(204, 100), F(12, 100), 0.05767012687427912, 0.003472222222222222),
    ]:
        h = history / gain
        rho = 2 * h / gain
        assert float(rho) == pytest.approx(expected_rho, rel=1e-12)
        assert -math.log(float(rho)) > 2.5
        assert float(h * h / (1 - h * h)) == pytest.approx(expected_residual, rel=1e-12)
        assert float(h * h / (1 - h * h)) < float(h * h / (1 - h))
