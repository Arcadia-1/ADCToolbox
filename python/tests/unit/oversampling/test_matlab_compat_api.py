"""Oversampling core API and MATLAB grid-policy parity tests."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import pytest
from scipy import signal

from adctoolbox import ifilter, ntf_analyzer, sweep_performance_vs_osr
from adctoolbox.oversampling import ifilter as ifilter_from_submodule


def test_ifilter_keeps_requested_band_and_rejects_others():
    n = 64
    t = np.arange(n)
    in_band = np.sin(2 * np.pi * 3 * t / n)
    out_of_band = 0.25 * np.sin(2 * np.pi * 20 * t / n)
    x = in_band + out_of_band

    y = ifilter(x, [0, 0.1]).ravel()

    np.testing.assert_allclose(y, in_band, atol=1e-12)


def test_ifilter_matrix_orientation_matches_matlab_rule():
    n = 32
    t = np.arange(n)
    x1 = np.sin(2 * np.pi * 2 * t / n)
    x2 = np.sin(2 * np.pi * 10 * t / n)

    wide_input = np.vstack([x1, x2])
    y = ifilter_from_submodule(wide_input, [0, 0.2])

    assert y.shape == (n, 2)
    np.testing.assert_allclose(y[:, 0], x1, atol=1e-12)
    np.testing.assert_allclose(y[:, 1], 0.0, atol=1e-12)


def test_ifilter_rejects_invalid_frequency_bands():
    x = np.ones(16)

    for bands in ([[0.1, 0.6]], [[-0.1, 0.2]], [[0.1, 0.2, 0.3]]):
        with pytest.raises(ValueError):
            ifilter(x, bands)


def test_sweep_performance_vs_osr_matches_matlab_unmasked_semantics():
    n = 1024
    rng = np.random.default_rng(0)
    t = np.arange(n)
    data = 0.5 * np.sin(2 * np.pi * 0.05 * t) + 0.002 * rng.normal(size=n)
    osr = np.array([2, 4, 8, 16])

    res = sweep_performance_vs_osr(data, osr=osr, create_plot=False, mask_leakage=False)
    assert res["osr"].shape == (4,)
    assert np.all(np.isfinite(res["sndr"]))
    assert np.all(np.isfinite(res["sfdr"]))
    assert np.all(np.isfinite(res["enob"]))


def test_ntf_analyzer_matlab_and_python_grid_policies():
    ntf = signal.TransferFunction([1, -1], [1, 0], dt=1)

    default_policy = ntf_analyzer(ntf, 0, 0.5 / 16, is_plot=0, n_grid=2048)
    explicit_python_policy = ntf_analyzer(
        ntf, 0, 0.5 / 16, is_plot=0, n_grid=2048, grid_policy="python"
    )
    matlab_policy = ntf_analyzer(
        ntf, 0, 0.5 / 16, is_plot=0, n_grid=2048, grid_policy="matlab"
    )

    assert default_policy == explicit_python_policy
    assert abs(matlab_policy - explicit_python_policy) < 0.1
    fine_py = ntf_analyzer(ntf, 0, 0.5 / 16, is_plot=0, n_grid=20_000, grid_policy="python")
    fine_mat = ntf_analyzer(ntf, 0, 0.5 / 16, is_plot=0, n_grid=20_000, grid_policy="matlab")
    assert abs(fine_mat - fine_py) < 0.01


def test_ntf_analyzer_rejects_unknown_grid_policy():
    ntf = signal.TransferFunction([1, -1], [1, 0], dt=1)

    for kwargs in ({"grid_policy": "octave"}, {"n_grid": 0}):
        with pytest.raises(ValueError):
            ntf_analyzer(ntf, 0, 0.5 / 16, is_plot=0, **kwargs)
