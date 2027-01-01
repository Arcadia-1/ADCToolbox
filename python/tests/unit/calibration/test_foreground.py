"""Comprehensive unit tests for supervised foreground calibration (Volterra & VarPro MLP)."""
import importlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from adctoolbox import analyze_spectrum
from adctoolbox.calibration import (
    apply_calibration,
    build_calibration_features,
    fit_calibration_mlp,
    fit_calibration_polynomial,
    foreground,
)


# ---------------------------------------------------------------------------
# 1. Feature builder, streaming state, and layout safety
# ---------------------------------------------------------------------------

def test_history_streaming_matches_whole_record_and_handles_empty_startup():
    x = np.arange(46.0).reshape(23, 2)
    whole = build_calibration_features(x, history=3)
    state, parts, indices, start = None, [], [], 0
    for size in (1, 1, 5, 3, 13):
        result = build_calibration_features(x[start : start + size], history=3, state=state)
        state = result["state"]
        parts.append(result["features"])
        indices.extend(result["sample_indices"] + start)
        start += size
    np.testing.assert_array_equal(np.vstack(parts), whole["features"])
    np.testing.assert_array_equal(indices, whole["sample_indices"])
    np.testing.assert_array_equal(whole["features"][0], x[[3, 2, 1, 0]].ravel())

    # Empty startup block returns 0 rows and passes cleanly through apply_calibration.
    restarted = build_calibration_features(x[:2], history=3)
    assert restarted["features"].shape == (0, 8)
    assert restarted["layout"] == {"channels": 2, "history": 3}

    y = whole["features"][:, 0] + 0.05 * whole["features"][:, 1] ** 2
    poly_model = fit_calibration_polynomial(whole, y, degree=2)["model"]
    mlp_model = fit_calibration_mlp(
        whole, y, validation_features=whole, validation_reference=y,
        hidden_units=4, max_iterations=5, seed=1,
    )["model"]
    for model in (poly_model, mlp_model):
        out = apply_calibration(restarted, model)
        assert out["calibrated_signal"].shape == (0,)
        assert out["outside_training_range"].shape == (0,)


def test_layout_tracking_mismatch_rejection_and_matrix_compat():
    rng = np.random.default_rng(0)
    two_ch = rng.standard_normal((300, 2))
    one_ch = rng.standard_normal(300)

    built_2 = build_calibration_features(two_ch, history=1)
    built_1 = build_calibration_features(one_ch, history=3)
    assert built_2["features"].shape[1] == built_1["features"].shape[1] == 4

    ref = built_2["features"] @ np.array([1.0, -0.5, 0.25, 0.1]) + 0.3
    poly_from_dict = fit_calibration_polynomial(built_2, ref, degree=1)["model"]
    poly_from_mat = fit_calibration_polynomial(built_2["features"], ref, degree=1)["model"]

    restored = json.loads(json.dumps(poly_from_dict, allow_nan=False))
    assert restored["feature_layout"] == {"channels": 2, "history": 1}
    assert "feature_layout" not in poly_from_mat
    np.testing.assert_allclose(poly_from_dict["coefficients"], poly_from_mat["coefficients"])
    np.testing.assert_allclose(apply_calibration(built_2, restored)["calibrated_signal"], ref, atol=1e-6)
    np.testing.assert_allclose(apply_calibration(built_2, poly_from_mat)["calibrated_signal"], ref, atol=1e-6)

    with pytest.raises(ValueError, match="feature layout mismatch"):
        apply_calibration(built_1, restored)

    with pytest.raises(ValueError, match="feature layout mismatch"):
        fit_calibration_mlp(
            built_2, ref, validation_features=built_1,
            validation_reference=ref[: len(built_1["features"])],
            hidden_units=2, max_iterations=2,
        )

    # Dict with inconsistent layout vs column count is rejected.
    with pytest.raises(ValueError, match="implies"):
        fit_calibration_polynomial({"features": built_2["features"], "layout": {"channels": 3, "history": 0}}, ref)


# ---------------------------------------------------------------------------
# 2. Volterra / polynomial calibration
# ---------------------------------------------------------------------------

def test_polynomial_recovers_cross_terms_and_matches_direct_svd_diagnostics():
    rng = np.random.default_rng(7)
    x = rng.uniform(-1.0, 1.0, (500, 2))
    target = 0.2 + 1.3 * x[:, 0] - 0.1 * x[:, 1] ** 2 + 0.07 * x[:, 0] * x[:, 1] ** 2
    fitted = fit_calibration_polynomial(x, target, degree=3, ridge=0.0)
    model = json.loads(json.dumps(fitted["model"], allow_nan=False))

    xt = rng.uniform(-0.9, 0.9, (100, 2))
    truth = 0.2 + 1.3 * xt[:, 0] - 0.1 * xt[:, 1] ** 2 + 0.07 * xt[:, 0] * xt[:, 1] ** 2
    np.testing.assert_allclose(apply_calibration(xt, model)["calibrated_signal"], truth, atol=2e-14)
    assert fitted["diagnostics"]["design_rank"] == 10
    assert not fitted["diagnostics"]["rank_deficient"]

    # Verify QR-SVD helper agrees with direct SVD on tall matrices.
    z = (x - np.asarray(model["input_mean"])) / np.asarray(model["input_scale"])
    design = foreground._design(z, foreground._terms(2, 3))
    direct_sv = np.linalg.svd(design, compute_uv=False)
    np.testing.assert_allclose(
        fitted["diagnostics"]["design_condition_number"],
        direct_sv[0] / direct_sv[-1],
        rtol=1e-12,
    )


def test_polynomial_rank_deficiency_and_unclipped_extrapolation():
    rng = np.random.default_rng(91)
    phase = rng.uniform(0.0, 2.0 * np.pi, (1000, 1))
    freq = rng.uniform(0.02, 0.45, (1000, 1))
    x = rng.uniform(0.05, 0.9, (1000, 1)) * np.sin(phase - 2.0 * np.pi * freq * np.arange(4))

    # Zero-DC single tones satisfy a quadratic relation across 4 consecutive lags.
    single = fit_calibration_polynomial(x, x[:, 0], degree=2)["diagnostics"]
    assert single["design_rank"] == 14 and single["parameters"] == 15
    assert single["rank_deficient"] and single["design_condition_number"] is None

    two = x + 0.2 * np.sin(
        rng.uniform(0.0, 2.0 * np.pi, (1000, 1))
        - 2.0 * np.pi * rng.uniform(0.02, 0.45, (1000, 1)) * np.arange(4)
    )
    dual = fit_calibration_polynomial(two, two[:, 0], degree=2)["diagnostics"]
    assert dual["design_rank"] == 15 and dual["design_condition_number"] < 100.0

    # Underdetermined design reports None condition number and flags extrapolation without clipping.
    under = fit_calibration_polynomial([[0.0, 0.0], [1.0, 1.0]], [0.0, 1.0], degree=2)
    assert under["diagnostics"]["design_condition_number"] is None
    applied = apply_calibration([[2.0, 2.0]], under["model"])
    assert applied["outside_training_range"][0]
    assert applied["calibrated_signal"][0] > 1.5


# ---------------------------------------------------------------------------
# 3. Variable-Projection (VarPro) MLP calibration
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("l2", [0.0, 1e-11, 1e-8, 1e-6, 3e-3])
def test_varpro_mlp_envelope_gradient_matches_finite_differences(monkeypatch, l2):
    rng = np.random.default_rng(778)
    x = rng.normal(size=(45, 3))
    y = 0.7 * x[:, 0] + 0.3 * x[:, 1] ** 2 - 0.04 * x[:, 2] ** 3 + 0.05 * np.tanh(2.0 * x[:, 0] * x[:, 1])

    def optimizer(fun, initial, **kwargs):
        # Also test near-saturated biases (b ~ 4.0) to ensure centered solve avoids
        # normal-equation squaring on saturated hidden units.
        theta = initial + rng.normal(0.0, 0.1, len(initial))
        theta[-5:] = 4.0 + rng.normal(0.0, 0.1, 5)
        _, analytic = fun(theta)
        numerical = np.empty_like(theta)
        eps = 1e-6
        for i in range(len(theta)):
            step = np.zeros_like(theta)
            step[i] = eps
            numerical[i] = (fun(theta + step)[0] - fun(theta - step)[0]) / (2.0 * eps)
        np.testing.assert_allclose(analytic, numerical, atol=1e-6, rtol=1e-5)
        return SimpleNamespace(x=initial, nit=0, success=True, message="gradient checked")

    monkeypatch.setattr(foreground, "minimize", optimizer)
    fit_calibration_mlp(
        x, y, validation_features=x + 0.01, validation_reference=y,
        hidden_units=5, l2=l2, seed=7,
    )


def test_varpro_mlp_unregularized_l2_zero_converges_on_ill_conditioned_1d_basis():
    rng = np.random.default_rng(42)
    u_tr = rng.uniform(-0.92, 0.92, 800)
    u_va = rng.uniform(-0.92, 0.92, 300)
    y_tr = np.tanh(1.6 * u_tr) / np.tanh(1.6)
    y_va = np.tanh(1.6 * u_va) / np.tanh(1.6)
    fit = fit_calibration_mlp(
        y_tr, u_tr, validation_features=y_va, validation_reference=u_va,
        hidden_units=16, max_iterations=150, l2=0.0, seed=11,
    )
    assert fit["diagnostics"]["validation_rmse"] < 1e-5


def test_extreme_scales_and_overflow_never_crash_or_emit_nonfinite_json():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(30, 2))
    y = x[:, 0] + 0.1 * x[:, 0] ** 3

    # Huge feature spread (1e200) stays finite via max-abs prescaling.
    x_huge = np.array([[0.0, 1.0], [1e200, 2.0], [-1e200, 3.0], [0.5e200, 4.0]])
    r_huge = fit_calibration_polynomial(x_huge, np.array([0.0, 1.0, -1.0, 0.5]), degree=1)
    json.dumps(r_huge, allow_nan=False)
    assert np.isfinite(apply_calibration(x_huge, r_huge["model"])["calibrated_signal"]).all()

    # Huge reference (1e160) in polynomial keeps finite training_rmse and valid JSON.
    r_ybig = fit_calibration_polynomial(x, 1e160 * y, degree=2)
    json.dumps(r_ybig, allow_nan=False)

    # Overflowing polynomial design or overflowing MLP MSE must raise clean ValueError.
    with pytest.raises(ValueError, match="overflowed"):
        fit_calibration_polynomial(np.linspace(-1.0, 1.0, 50), np.linspace(-1.0, 1.0, 50), degree=1500)
    with pytest.raises(ValueError, match="nonfinite|finite"):
        fit_calibration_mlp(x, 1e160 * y, validation_features=x, validation_reference=1e160 * y, hidden_units=4, max_iterations=5)
    with pytest.raises(ValueError, match="nonfinite|finite"):
        fit_calibration_mlp(x, y, validation_features=np.full((30, 2), 1e200), validation_reference=y, hidden_units=4, max_iterations=5)


def test_varpro_mlp_beats_poly5_on_soft_clipping_and_is_seed_stable():
    rng = np.random.default_rng(0)
    u_tr = rng.uniform(-0.92, 0.92, 1200)
    u_va = rng.uniform(-0.92, 0.92, 400)
    y_tr = np.tanh(1.6 * u_tr) / np.tanh(1.6)
    y_va = np.tanh(1.6 * u_va) / np.tanh(1.6)

    n = np.arange(4096)
    u_te = 0.85 * np.sin(2.0 * np.pi * (137 / 4096) * n + 0.3)
    y_te = np.tanh(1.6 * u_te) / np.tanh(1.6)

    poly5 = fit_calibration_polynomial(y_tr, u_tr, degree=5, ridge=1e-12)["model"]
    sndr_poly5 = analyze_spectrum(
        apply_calibration(y_te, poly5)["calibrated_signal"],
        win_type="boxcar", side_bin=0, create_plot=False,
    )["sndr_dbc"]

    # Check 3 independent seeds: VarPro should consistently beat Poly-5 by >20 dB.
    sndrs = []
    for seed in (1, 11, 29):
        fit = fit_calibration_mlp(
            y_tr, u_tr, validation_features=y_va, validation_reference=u_va,
            hidden_units=16, max_iterations=120, l2=1e-8, seed=seed,
        )
        chosen = fit["history"][fit["diagnostics"]["selected_iteration"]]
        assert chosen["validation_mse"] == min(row["validation_mse"] for row in fit["history"])
        model = json.loads(json.dumps(fit["model"], allow_nan=False))
        before = json.dumps(model, sort_keys=True)
        cal = apply_calibration(y_te, model)["calibrated_signal"]
        assert json.dumps(model, sort_keys=True) == before
        sndrs.append(
            analyze_spectrum(cal, win_type="boxcar", side_bin=0, create_plot=False)["sndr_dbc"]
        )
    assert min(sndrs) > sndr_poly5 + 20.0
    assert max(sndrs) - min(sndrs) < 8.0


def test_varpro_mlp_degenerate_linear_overparameterized_and_seed_none():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(40, 2))
    y_lin = 2.5 * x[:, 0] - 0.7 * x[:, 1] + 0.3

    # Exact linear target (zero residual): affine baseline holds exact precision.
    fit_lin = fit_calibration_mlp(
        x, y_lin, validation_features=x, validation_reference=y_lin,
        hidden_units=6, max_iterations=15, seed=None,
    )
    assert fit_lin["diagnostics"]["seed"] is None
    pred_lin = apply_calibration(x, fit_lin["model"])["calibrated_signal"]
    np.testing.assert_allclose(pred_lin, y_lin, atol=1e-9)

    # Overparameterized l2=0 (N < hidden_units + 1) remains finite.
    y_nl = y_lin + 0.1 * x[:, 0] ** 3
    fit_over = fit_calibration_mlp(
        x[:4], y_nl[:4], validation_features=x[4:12], validation_reference=y_nl[4:12],
        hidden_units=8, max_iterations=10, l2=0.0, seed=5,
    )
    assert np.isfinite(apply_calibration(x[12:], fit_over["model"])["calibrated_signal"]).all()


@pytest.mark.parametrize("unobserved_final", [False, True])
def test_mlp_history_records_final_point_once_and_keeps_earlier_best(monkeypatch, unobserved_final):
    x = np.linspace(-1.0, 1.0, 64)
    y = x + 0.2 * x**3

    def optimizer(fun, initial, *, callback, **kwargs):
        # Saturate every hidden neuron with huge weights/biases so validation worsens.
        bad = np.full_like(initial, 1e4)
        callback(bad)
        final = np.full_like(initial, 2e4) if unobserved_final else bad.copy()
        return SimpleNamespace(x=final, nit=1, success=False, message="controlled endpoint")

    monkeypatch.setattr(foreground, "minimize", optimizer)
    fitted = fit_calibration_mlp(
        x, y, validation_features=x, validation_reference=y, hidden_units=3, seed=1,
    )
    assert fitted["diagnostics"]["selected_iteration"] == 0
    assert len(fitted["history"]) == (3 if unobserved_final else 2)


# ---------------------------------------------------------------------------
# 4. Strict validation guards (bool, complex, bad shapes/models, np.integer)
# ---------------------------------------------------------------------------

def test_validation_guards_reject_booleans_complex_and_corrupted_models():
    x = np.linspace(-0.8, 0.8, 32)
    y = x + 0.05 * x**3
    poly_model = fit_calibration_polynomial(x, y, degree=1)["model"]
    mlp_model = fit_calibration_mlp(
        x, y, validation_features=x, validation_reference=y, hidden_units=4, max_iterations=5, seed=1
    )["model"]

    # numpy integer degree must work cleanly in apply_calibration.
    assert apply_calibration(x, {**poly_model, "degree": np.int64(1)})["calibrated_signal"].shape == (32,)

    bad_calls = [
        lambda: build_calibration_features([1.0, 2.0], history=-1),
        lambda: build_calibration_features([1.0, 2.0], history=True),
        lambda: build_calibration_features([1.0, 2.0], history=1, state=[[1.0, 2.0]]),
        lambda: fit_calibration_polynomial([1.0, np.nan], [1.0, 2.0]),
        lambda: fit_calibration_polynomial([1.0, 2.0], [1.0]),
        lambda: fit_calibration_polynomial([], []),
        lambda: fit_calibration_polynomial(x + 1j, y),
        lambda: fit_calibration_polynomial(x, y + 1j),
        lambda: fit_calibration_polynomial(x, y, degree=True),
        lambda: fit_calibration_polynomial(x, y, ridge=True),
        lambda: fit_calibration_polynomial(x, y, ridge=-1e-3),
        lambda: fit_calibration_polynomial(np.ones((5, 20)), np.ones(5), degree=8),
        lambda: fit_calibration_polynomial({"layout": {"channels": 1, "history": 0}}, np.zeros(3)),
        lambda: fit_calibration_mlp(x, y, validation_features=x, validation_reference=y, l2=True),
        lambda: fit_calibration_mlp(x, y, validation_features=x, validation_reference=y, seed=True),
        lambda: fit_calibration_mlp(x, y, validation_features=x, validation_reference=y, seed=-1),
        lambda: fit_calibration_mlp(x, y, validation_features=x, validation_reference=y, seed="bad"),
        lambda: fit_calibration_mlp(x, y, validation_features=x, validation_reference=y, hidden_units=True),
        lambda: fit_calibration_mlp(x, y, validation_features=x, validation_reference=y, max_iterations=False),
        lambda: apply_calibration(x, "not-a-dict"),
        lambda: apply_calibration([[1.0, 2.0]], poly_model),
        lambda: apply_calibration(x, {**poly_model, "schema_version": True}),
        lambda: apply_calibration(x, {**poly_model, "schema_version": 1.0}),
        lambda: apply_calibration(x, {**poly_model, "schema_version": 1 + 0j}),
        lambda: apply_calibration(x, {**poly_model, "schema_version": np.array([1])}),
        lambda: apply_calibration(x, {**poly_model, "schema_version": np.array([1, 2])}),
        lambda: apply_calibration(x, {**poly_model, "feature_count": True}),
        lambda: apply_calibration(x, {**poly_model, "degree": True}),
        lambda: apply_calibration(x, {**poly_model, "input_scale": [0.0]}),
        lambda: apply_calibration(x, {**poly_model, "coefficients": [1.0 + 1j, 0.0]}),
        lambda: apply_calibration(x, {**poly_model, "coefficients": [True, 1.0]}),
        lambda: apply_calibration(x, {**poly_model, "coefficients": np.array([True, False], dtype=object)}),
        lambda: apply_calibration(x, {**poly_model, "coefficients": ["1.0", "2.0"]}),
        lambda: apply_calibration(["1.0", "2.0"], poly_model),
        lambda: fit_calibration_polynomial([1.0, 2.0, 3.0], [True, False, True], degree=1),
        lambda: fit_calibration_polynomial([True, False, True], [0.0, 1.0, 0.0], degree=1),
        lambda: fit_calibration_polynomial(["1.0", "2.0", "3.0"], [1.0, 2.0, 3.0], degree=1),
        lambda: fit_calibration_polynomial([10**400, 1.0], [1.0, 2.0], degree=1),
        lambda: apply_calibration(x, {**mlp_model, "output_weights": [True, 1.0, 2.0, 3.0]}),
        lambda: apply_calibration(x, {**mlp_model, "residual_scale": True}),
        lambda: apply_calibration(x, {**mlp_model, "output_bias": False}),
        lambda: apply_calibration(x, {**mlp_model, "kind": "unknown"}),
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()


# ---------------------------------------------------------------------------
# 5. Packaged example smoke checks (redirecting output to tmp_path)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "module_name,png_name",
    [
        ("adctoolbox.examples.12_foreground.exp_cal03_foreground_poly_vs_mlp", "exp_cal03_foreground_poly_vs_mlp.png"),
        ("adctoolbox.examples.12_foreground.exp_cal11_combined_bitweight_and_nonlin", "exp_cal11_combined_bitweight_and_nonlin.png"),
    ],
)
def test_packaged_foreground_examples_run_zero_arg(monkeypatch, tmp_path, module_name, png_name):
    mod = importlib.import_module(module_name)
    monkeypatch.setattr(mod, "__file__", str(tmp_path / f"{mod.__name__.split('.')[-1]}.py"))
    mod.main()
    out_png = tmp_path / "output" / png_name
    assert out_png.is_file() and out_png.stat().st_size > 10_000
