"""Held-out physical forward-model check of the oversampling examples."""

from importlib import import_module

import matplotlib

matplotlib.use("Agg")


def test_inband_fit_improves_held_out_noise_shaping_capture():
    example = import_module(
        "adctoolbox.examples.10_oversampling.exp_o04_inband_weight_calibration")
    report, _ = example.run_comparison()
    metrics = report["metrics"]
    assert report["overload_samples"] == 0
    assert report["train_frequency_normalized"] != report["test_frequency_normalized"]
    assert metrics["In-band fit"]["sndr_dbc"] > metrics["Full-band fit"]["sndr_dbc"] + 15
    assert metrics["In-band fit"]["sndr_dbc"] > metrics["Analog-weight reference"]["sndr_dbc"] - 2


def test_oversampling_limits_and_diagnostics_example_runs(tmp_path):
    example = import_module(
        "adctoolbox.examples.10_oversampling."
        "exp_o05_oversampling_calibration_limits_and_diagnostics"
    )
    report = example.run_study()
    example.save_figures(report, tmp_path)
    png = tmp_path / "oversampling_calibration_limits_and_diagnostics.png"
    assert png.exists() and png.stat().st_size > 10_000

    blk = report["blocker_stopband_study"]
    assert blk["Shallow (45 dB)"]["held_out_sndr_db"] < blk["Analog reference"]["held_out_sndr_db"] - 80
    assert blk["Deep (140 dB)"]["held_out_sndr_db"] > blk["Default (beta=8.6)"]["held_out_sndr_db"] + 30
    assert blk["Deep (140 dB)"]["l2_weight_err"] < 0.02 * blk["Default (beta=8.6)"]["l2_weight_err"]
    assert blk["Deep (140 dB)"]["fit_inband_snr_db"] > blk["Default (beta=8.6)"]["fit_inband_snr_db"] + 50

    sweep = report["tone_placement_sweep"]
    assert sweep[0]["held_out_sndr_db"] - sweep[-1]["held_out_sndr_db"] > 3.0
    assert sweep[0]["held_out_sndr_db"] - min(r["held_out_sndr_db"] for r in sweep) > 6.0

    cond = report["inband_conditioning"]
    assert cond["6-bit NS-SAR"]["inband_rank_deficient"] is False
    assert cond["3-bit NS-SAR + 7-elem DWA"]["inband_rank_deficient"] is False
    assert cond["3-bit NS-SAR + 7-elem DWA"]["inband_snr_db"] > 55.0
    assert cond["NS-SAR + Nyquist col"]["inband_unobservable_bits"] == [6]
    assert cond["NS-SAR + (b0 + 0.5*nyq)"]["inband_rank_deficient"] is True

    af = report["auto_frequency_robustness"]
    for stats in af.values():
        assert stats["freq_error_bins"] < 1e-2
    assert af["Weak -54 dBFS L=3"]["rank_patch_applied"] is False
