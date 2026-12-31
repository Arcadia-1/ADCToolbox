"""Split-ADC blind background bit-weight calibration (no sine or reference input).

Models the classic Split-ADC calibration architecture (e.g., McNeill et al.,
JSSC 2005): two parallel sub-ADCs (Channel A and Channel B) sample the same
unknown input simultaneously along distinct decision trajectories (for example,
separated by an intentional opposite comparator/input offset or distinct
sub-radix thresholds). Minimizing the observable inter-channel output
difference ``y_A[n] - y_B[n]`` identifies both channels' bit weights and
differential offset under **arbitrary wideband inputs** without any reference
signal or sinusoidal tone assumption.

- :func:`calibrate_weight_split_adc` — batch constrained least-squares solver
  using exact 1-DOF joint full-scale pinning and observability diagnostics.
- :class:`SplitADCCalibrator` — causal streaming/block background tracker
  supporting both fast-converging block-exponential RLS (``method='rls'``) and
  hardware-friendly tangent-projected per-sample NLMS (``method='nlms'``).

Gauge / Identifiability Note
----------------------------
Because ``y_A - y_B = 0`` is homogeneous in ``(w_A, w_B, delta_offset)``, the
overall full-scale gain is unobservable from blind channel differences alone.
Both routines pin the **joint** mean full-scale sum

.. math::

    \\frac{1}{2}\\left(\\sum_j \\hat{w}_{A,j} + \\sum_j \\hat{w}_{B,j}\\right)
    = \\frac{1}{2}\\left(\\sum_j w_{\\text{nom},A,j} + \\sum_j w_{\\text{nom},B,j}\\right),

which leaves the relative inter-channel gain ratio ``sum(w_A) / sum(w_B)``
completely free to be calibrated while preventing trivial scale collapse.
"""
from __future__ import annotations

import numpy as np


def _validate_real(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    out = float(value)
    if not np.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _validate_nominal_weights(
    nominal_weights: np.ndarray,
    nominal_weights_b: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    wa = np.asarray(nominal_weights, dtype=float)
    if wa.ndim != 1 or wa.size == 0 or not np.all(np.isfinite(wa)):
        raise ValueError("nominal_weights must be a non-empty finite 1D array")
    if nominal_weights_b is None:
        wb = wa.copy()
    else:
        wb = np.asarray(nominal_weights_b, dtype=float)
        if wb.ndim != 1 or wb.size == 0 or not np.all(np.isfinite(wb)):
            raise ValueError("nominal_weights_b must be a non-empty finite 1D array")
    if 0.5 * (float(np.sum(wa)) + float(np.sum(wb))) <= 0.0:
        raise ValueError("Mean sum of nominal weights must be strictly positive")
    return wa.copy(), wb.copy()


def _validate_bits_pair(
    bits_a: np.ndarray,
    bits_b: np.ndarray,
    ba: int,
    bb: int,
) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(bits_a, dtype=float)
    b = np.asarray(bits_b, dtype=float)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"bits_a and bits_b must be 2D arrays, got shapes {a.shape} and {b.shape}")
    if a.shape[0] != b.shape[0]:
        raise ValueError(
            f"bits_a and bits_b must have the same sample count, got {a.shape[0]} vs {b.shape[0]}"
        )
    if a.shape[0] == 0:
        raise ValueError("bits_a and bits_b must contain at least 1 sample")
    if a.shape[1] != ba or b.shape[1] != bb:
        raise ValueError(
            f"Bit counts ({a.shape[1]}, {b.shape[1]}) do not match nominal weights ({ba}, {bb})"
        )
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("bits_a and bits_b must contain only finite values")
    return a, b


def _build_design(
    bits_a: np.ndarray,
    bits_b: np.ndarray,
    *,
    estimate_offset: bool,
) -> np.ndarray:
    if estimate_offset:
        return np.hstack((bits_a, -bits_b, -np.ones((bits_a.shape[0], 1), dtype=float)))
    return np.hstack((bits_a, -bits_b))


def _solve_shifted_kkt(
    gram: np.ndarray,
    theta_nom: np.ndarray,
    c: np.ndarray,
    ridge: float,
) -> tuple[np.ndarray, dict[str, float | bool | None]]:
    """Solve min_{c^T delta = 0} (theta_nom + delta)^T G (theta_nom + delta) + ridge ||delta||^2.

    Solves directly in the orthonormal eigenbasis of the tangent subspace
    ``{v : c^T v = 0}`` so that:
    - ``c^T (theta_nom + delta) == c^T theta_nom`` holds to machine precision,
    - when ``ridge == 0.0`` and ``G`` is rank-deficient, unobservable nullspace
      directions (eigenvalues ``<= tol``) are explicitly truncated to zero shift
      rather than inverting floating-point rounding noise.
    """
    p = theta_nom.size
    u = c / float(np.linalg.norm(c))

    # Build orthonormal basis Q_tangent of shape (p, p-1) for u^perp via symmetric
    # eigendecomposition of the orthogonal projector I - u u^T.
    proj = np.eye(p, dtype=float) - np.outer(u, u)
    eigvals_p, eigvecs_p = np.linalg.eigh(proj)
    q_tangent = eigvecs_p[:, eigvals_p > 0.5]

    g_tangent = q_tangent.T @ gram @ q_tangent
    g_tangent = 0.5 * (g_tangent + g_tangent.T)
    s_vals, vecs = np.linalg.eigh(g_tangent)
    s_vals = np.maximum(s_vals, 0.0)
    lam_max = float(s_vals[-1]) if s_vals.size else 0.0
    lam_min = float(s_vals[0]) if s_vals.size else 0.0

    tol = 1e-12 * max(lam_max, 1.0)
    rank = int(np.sum(s_vals > tol))
    rank_deficient = rank < (p - 1)
    cond = (
        float(np.sqrt(lam_max / lam_min))
        if (not rank_deficient and lam_min > 0.0)
        else None
    )

    # Solve (G_tangent + ridge * I) alpha = -Q_tangent^T G theta_nom in eigenbasis
    rhs_tangent = -(q_tangent.T @ (gram @ theta_nom))
    rhs_eig = vecs.T @ rhs_tangent
    if ridge > 0.0:
        sol_eig = rhs_eig / (s_vals + ridge)
    else:
        sol_eig = np.zeros_like(rhs_eig)
        active = s_vals > tol
        sol_eig[active] = rhs_eig[active] / s_vals[active]

    delta = q_tangent @ (vecs @ sol_eig)
    theta = theta_nom + delta
    diag = {
        "observable_rank": rank,
        "required_rank": p - 1,
        "rank_deficient": bool(rank_deficient),
        "condition_number": cond,
    }
    return theta, diag


def calibrate_weight_split_adc(
    bits_a: np.ndarray,
    bits_b: np.ndarray,
    nominal_weights: np.ndarray,
    *,
    nominal_weights_b: np.ndarray | None = None,
    estimate_offset: bool = True,
    ridge: float = 1e-10,
) -> dict:
    """Batch blind Split-ADC bit-weight calibration from paired raw decisions.

    Parameters
    ----------
    bits_a, bits_b : array_like of shape (N, B)
        Raw bit-decision matrices from Channel A and Channel B sampling the
        same unknown input simultaneously.
    nominal_weights : array_like of shape (B,)
        Nominal analog weights for Channel A (and Channel B if
        ``nominal_weights_b`` is omitted).
    nominal_weights_b : array_like of shape (B_b,), optional
        Nominal analog weights for Channel B when A and B use different arrays.
    estimate_offset : bool, default True
        Jointly identify the differential inter-channel offset ``delta_offset``
        (essential when an intentional comparator/input offset separates the
        two channels' decision trajectories).
    ridge : float, default 1e-10
        Small anchor regularization toward ``nominal_weights`` (``>= 0``). Keeps
        unexercised or collinear bit directions pinned to nominal values rather
        than diverging.

    Returns
    -------
    dict
        - ``weights_a`` : ndarray of shape ``(B_a,)``
        - ``weights_b`` : ndarray of shape ``(B_b,)``
        - ``offset_diff`` : float (added to ``bits_b @ weights_b`` to match Channel A)
        - ``calibrated_signal`` : ndarray of shape ``(N,)`` — average ``0.5 * (y_a + y_b)``
        - ``signal_a``, ``signal_b`` : ndarray of shape ``(N,)``
        - ``difference`` : ndarray of shape ``(N,)`` — post-calibration ``y_a - y_b``
        - ``difference_rms`` : float — RMS inter-channel residual after calibration
        - ``diagnostics`` : dict with ``observable_rank``, ``required_rank``,
          ``rank_deficient``, ``condition_number``, ``samples``.
    """
    ridge_f = _validate_real(ridge, "ridge")
    if ridge_f < 0.0:
        raise ValueError(f"ridge must be finite and >= 0, got {ridge!r}")
    wa_nom, wb_nom = _validate_nominal_weights(nominal_weights, nominal_weights_b)
    ba, bb = wa_nom.size, wb_nom.size
    a, b = _validate_bits_pair(bits_a, bits_b, ba, bb)

    A = _build_design(a, b, estimate_offset=estimate_offset)
    gram = (A.T @ A) / float(a.shape[0])

    if estimate_offset:
        theta_nom = np.concatenate((wa_nom, wb_nom, [0.0]))
        c = np.concatenate((np.full(ba, 0.5), np.full(bb, 0.5), [0.0]))
    else:
        theta_nom = np.concatenate((wa_nom, wb_nom))
        c = np.concatenate((np.full(ba, 0.5), np.full(bb, 0.5)))

    theta, diag = _solve_shifted_kkt(gram, theta_nom, c, ridge_f)
    w_a = theta[:ba]
    w_b = theta[ba : ba + bb]
    off_diff = float(theta[-1]) if estimate_offset else 0.0

    y_a = a @ w_a
    y_b = b @ w_b + off_diff
    y_cal = 0.5 * (y_a + y_b)
    diff = y_a - y_b

    diag["samples"] = int(a.shape[0])
    return {
        "weights_a": w_a,
        "weights_b": w_b,
        "offset_diff": off_diff,
        "calibrated_signal": y_cal,
        "signal_a": y_a,
        "signal_b": y_b,
        "difference": diff,
        "difference_rms": float(np.sqrt(np.mean(diff**2))),
        "diagnostics": diag,
    }


class SplitADCCalibrator:
    """Causal background bit-weight calibrator for Split-ADC architectures.

    Processes incoming blocks of paired sub-ADC bit decisions ``(bits_a, bits_b)``
    causally: :meth:`process` reconstructs the current block using the weights
    frozen at the start of the block, then updates ``weights_a``, ``weights_b``,
    and ``offset_diff`` from that block's observable difference ``y_a - y_b``.

    Supports two adaptation modes:

    - ``method='rls'`` (default): sample-weighted block-exponentially-weighted
      normal-equation RLS with forgetting factor ``forgetting_factor`` in
      ``(0, 1]`` and exact 1-DOF tangent-space scale pinning. At
      ``forgetting_factor=1.0``, matches cumulative unweighted batch least
      squares identically across arbitrary variable-length blocks.
    - ``method='nlms'``: classic McNeill-style per-sample tangent-projected
      constrained NLMS with step size ``mu`` in ``(0, 2)``. Every sample update
      lies strictly in the gauge tangent hyperplane ``c^T delta = 0``,
      guaranteeing contraction stability and exact scale preservation with
      hardware-friendly :math:`O(B)` arithmetic per sample.

    Parameters
    ----------
    nominal_weights : array_like of shape (B,)
        Nominal weights for Channel A (and Channel B if ``nominal_weights_b``
        is omitted).
    nominal_weights_b : array_like of shape (B_b,), optional
        Nominal weights for Channel B.
    method : {'rls', 'nlms'}, default 'rls'
        Online adaptation algorithm.
    forgetting_factor : float, default 0.92
        Per-block exponential forgetting factor in ``(0, 1]`` for ``method='rls'``.
        Smaller values track thermal drift faster; ``1.0`` equals cumulative
        unweighted batch least squares.
    ridge : float, default 1e-10
        Prior regularization toward ``nominal_weights`` for ``method='rls'``.
    mu : float, default 0.1
        Normalized LMS step size in ``(0, 2)`` for ``method='nlms'``.
    nlms_eps : float, default 1e-6
        Denominator stabilizer for ``method='nlms'``.
    estimate_offset : bool, default True
        Adapt differential offset ``offset_diff`` jointly with bit weights.
    """

    def __init__(
        self,
        nominal_weights: np.ndarray,
        *,
        nominal_weights_b: np.ndarray | None = None,
        method: str = "rls",
        forgetting_factor: float = 0.92,
        ridge: float = 1e-10,
        mu: float = 0.1,
        nlms_eps: float = 1e-6,
        estimate_offset: bool = True,
    ) -> None:
        if method not in ("rls", "nlms"):
            raise ValueError(f"method must be 'rls' or 'nlms', got {method!r}")
        ff_f = _validate_real(forgetting_factor, "forgetting_factor")
        if not (0.0 < ff_f <= 1.0):
            raise ValueError(f"forgetting_factor must lie in (0, 1], got {forgetting_factor!r}")
        ridge_f = _validate_real(ridge, "ridge")
        if ridge_f < 0.0:
            raise ValueError(f"ridge must be finite and >= 0, got {ridge!r}")
        mu_f = _validate_real(mu, "mu")
        if not (0.0 < mu_f < 2.0):
            raise ValueError(f"mu must lie in (0, 2), got {mu!r}")
        eps_f = _validate_real(nlms_eps, "nlms_eps")
        if eps_f <= 0.0:
            raise ValueError(f"nlms_eps must be finite and > 0, got {nlms_eps!r}")

        self.nominal_weights_a, self.nominal_weights_b = _validate_nominal_weights(
            nominal_weights, nominal_weights_b
        )
        self.method = method
        self.forgetting_factor = ff_f
        self.ridge = ridge_f
        self.mu = mu_f
        self.nlms_eps = eps_f
        self.estimate_offset = bool(estimate_offset)

        ba, bb = self.nominal_weights_a.size, self.nominal_weights_b.size
        if self.estimate_offset:
            self._theta_nom = np.concatenate((self.nominal_weights_a, self.nominal_weights_b, [0.0]))
            self._c = np.concatenate((np.full(ba, 0.5), np.full(bb, 0.5), [0.0]))
        else:
            self._theta_nom = np.concatenate((self.nominal_weights_a, self.nominal_weights_b))
            self._c = np.concatenate((np.full(ba, 0.5), np.full(bb, 0.5)))
        self._c_norm_sq = float(self._c @ self._c)
        self._target_scale = float(self._c @ self._theta_nom)
        self.reset()

    def reset(self) -> None:
        """Restore weights, offset, and accumulator state to nominal values."""
        self.weights_a = self.nominal_weights_a.copy()
        self.weights_b = self.nominal_weights_b.copy()
        self.offset_diff = 0.0
        p = self._theta_nom.size
        self._gram_acc = np.zeros((p, p), dtype=float)
        self._weight_sum = 0.0
        self.updates = 0
        self.samples_seen = 0

    def apply(self, bits_a: np.ndarray, bits_b: np.ndarray) -> dict[str, np.ndarray | float]:
        """Reconstruct paired bit blocks using the current frozen estimates."""
        a, b = _validate_bits_pair(
            bits_a, bits_b, self.nominal_weights_a.size, self.nominal_weights_b.size
        )
        y_a = a @ self.weights_a
        y_b = b @ self.weights_b + self.offset_diff
        y_cal = 0.5 * (y_a + y_b)
        diff = y_a - y_b
        return {
            "calibrated_signal": y_cal,
            "signal_a": y_a,
            "signal_b": y_b,
            "difference": diff,
            "difference_rms": float(np.sqrt(np.mean(diff**2))),
            "weights_a": self.weights_a.copy(),
            "weights_b": self.weights_b.copy(),
            "offset_diff": float(self.offset_diff),
        }

    def update(self, bits_a: np.ndarray, bits_b: np.ndarray) -> dict:
        """Update weight and offset estimates from paired bit block ``(bits_a, bits_b)``."""
        ba, bb = self.nominal_weights_a.size, self.nominal_weights_b.size
        a, b = _validate_bits_pair(bits_a, bits_b, ba, bb)
        n = a.shape[0]
        A = _build_design(a, b, estimate_offset=self.estimate_offset)

        if self.method == "rls":
            # Sample-weighted accumulation so forgetting_factor=1.0 equals exact batch LS
            # even when block sizes vary across calls.
            self._gram_acc = self.forgetting_factor * self._gram_acc + (A.T @ A)
            self._weight_sum = self.forgetting_factor * self._weight_sum + float(n)
            gram_eff = self._gram_acc / self._weight_sum
            theta, diag = _solve_shifted_kkt(gram_eff, self._theta_nom, self._c, self.ridge)
        else:
            theta = (
                np.concatenate((self.weights_a, self.weights_b, [self.offset_diff]))
                if self.estimate_offset
                else np.concatenate((self.weights_a, self.weights_b))
            )
            mu = self.mu
            eps = self.nlms_eps
            c = self._c
            c_norm_sq = self._c_norm_sq
            target = self._target_scale
            # Tangent-projected constrained NLMS: every step satisfies c^T delta = 0,
            # guaranteeing contraction stability for all 0 < mu < 2 with no 1/scale singularity.
            for i in range(n):
                phi = A[i]
                err = float(phi @ theta)
                phi_proj = phi - (float(c @ phi) / c_norm_sq) * c
                denom = float(phi_proj @ phi_proj) + eps
                theta = theta - (mu * err / denom) * phi_proj
            # Eliminate any accumulated floating-point drift off c^T theta == target
            theta = theta + ((target - float(c @ theta)) / c_norm_sq) * c
            diag = {"method": "nlms", "samples_block": int(n)}

        self.weights_a = theta[:ba].copy()
        self.weights_b = theta[ba : ba + bb].copy()
        self.offset_diff = float(theta[-1]) if self.estimate_offset else 0.0
        self.updates += 1
        self.samples_seen += int(n)
        return {
            "weights_a": self.weights_a.copy(),
            "weights_b": self.weights_b.copy(),
            "offset_diff": float(self.offset_diff),
            "updates": self.updates,
            "samples_seen": self.samples_seen,
            "diagnostics": diag,
        }

    def process(self, bits_a: np.ndarray, bits_b: np.ndarray) -> dict:
        """Causally calibrate ``(bits_a, bits_b)`` first, then update for the next block."""
        applied = self.apply(bits_a, bits_b)
        updated = self.update(bits_a, bits_b)
        return {
            **applied,
            "weights_a_next": updated["weights_a"],
            "weights_b_next": updated["weights_b"],
            "offset_diff_next": updated["offset_diff"],
            "updates": updated["updates"],
            "samples_seen": updated["samples_seen"],
            "diagnostics": updated["diagnostics"],
        }
