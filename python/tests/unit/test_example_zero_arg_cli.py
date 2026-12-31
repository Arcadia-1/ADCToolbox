"""CLI regression tests for zero-arg defaults, --full presets, and output guards."""
import csv
import importlib
import json
import os
from pathlib import Path

import pytest


CAL01 = importlib.import_module("adctoolbox.examples.11_calibration.exp_cal01_dither_background")
CAL02 = importlib.import_module("adctoolbox.examples.11_calibration.exp_cal02_dither_coverage")
CAL06 = importlib.import_module("adctoolbox.examples.11_calibration.exp_cal06_joint_dither")
CAL07 = importlib.import_module("adctoolbox.examples.11_calibration.exp_cal07_joint_convergence")
CAL08 = importlib.import_module("adctoolbox.examples.11_calibration.exp_cal08_hdc_fixed")
CAL09 = importlib.import_module("adctoolbox.examples.11_calibration.exp_cal09_pn_architectures")
CAL03 = importlib.import_module("adctoolbox.examples.12_foreground.exp_cal03_foreground_nonlinear")
CAL05 = importlib.import_module("adctoolbox.examples.12_foreground.exp_cal05_foreground_excitation")
CAL10 = importlib.import_module("adctoolbox.examples.12_foreground.exp_cal10_foreground_bitweights")
CAL11 = importlib.import_module("adctoolbox.examples.12_foreground.exp_cal11_combined_foreground")


def test_cal01_explicit_output_rejects_nonempty_and_repeat_runs(tmp_path):
    # Non-empty directory with arbitrary user file must be rejected.
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "keep.txt").write_text("do not overwrite", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        CAL01.main([
            "--output", str(occupied), "--blocks", "64", "--block-size", "1024",
            "--foreground-blocks", "1", "--seeds", "11",
            "--scenarios", "constant", "--waveforms", "sine",
        ])
    assert exc.value.code == 2
    assert (occupied / "keep.txt").read_text(encoding="utf-8") == "do not overwrite"

    # Fresh explicit directory succeeds once, strips 'full', and rejects repeat overwrite.
    out = tmp_path / "cal01"
    argv = [
        "--output", str(out), "--blocks", "64", "--block-size", "1024",
        "--foreground-blocks", "1", "--seeds", "11",
        "--scenarios", "constant", "--waveforms", "sine",
    ]
    CAL01.main(argv)
    cfg = json.loads((out / "configuration.json").read_text(encoding="utf-8"))
    assert "full" not in cfg
    with pytest.raises(SystemExit) as exc2:
        CAL01.main(argv)
    assert exc2.value.code == 2


@pytest.mark.parametrize("mod", [CAL01, CAL02, CAL06, CAL07, CAL08, CAL09, CAL03, CAL05, CAL10, CAL11])
def test_explicit_output_rejects_regular_file_cleanly(mod, tmp_path):
    file_path = tmp_path / "not_a_dir.txt"
    file_path.write_text("hello", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        mod.main(["--output", str(file_path)])
    assert exc.value.code == 2
    assert file_path.read_text(encoding="utf-8") == "hello"


@pytest.mark.skipif(os.name == "nt", reason="Symlink privileges vary on Windows")
def test_explicit_output_rejects_broken_symlink_cleanly(tmp_path):
    broken = tmp_path / "broken_link"
    broken.symlink_to(tmp_path / "missing_target")
    with pytest.raises(SystemExit) as exc:
        CAL03.main(["--output", str(broken)])
    assert exc.value.code == 2
    assert broken.is_symlink()


def test_cal08_short_run_has_full_trajectory_and_valid_override_coupling(tmp_path, monkeypatch):
    # Verify short run produces 16 trajectory rows across both halves (not 1 row / blank figure).
    out = tmp_path / "hdc_short"
    rows, real_summary = CAL08.run_case(out, seed=101, kind="sine", total_log2=20, window_log2=16)
    assert len(rows) == 16
    assert rows[0]["block"] == 0 and rows[-1]["block"] == 15
    assert rows[0]["true_gain"] != rows[-1]["true_gain"]
    CAL08.plot(rows, out / "convergence.png")
    assert (out / "convergence.png").stat().st_size > 15_000

    # Verify CLI default coupling without running full simulation.
    captured = []

    def fake_run_case(output, seed, kind, total_log2, window_log2, **kwargs):
        captured.append((total_log2, window_log2, seed, kind))
        return rows, real_summary

    monkeypatch.setattr(CAL08, "run_case", fake_run_case)

    # 1. --window-log2 20 alone lifts total_log2 to 22 instead of failing.
    d1 = tmp_path / "w20"
    CAL08.main(["--output", str(d1), "--window-log2", "20"])
    assert captured[-1] == (22, 20, 101, "sine")
    cfg1 = json.loads((d1 / "config.json").read_text(encoding="utf-8"))
    assert "full" not in cfg1["arguments"]

    # 2. --full --total-log2 22 alone caps window_log2 to 20 instead of failing.
    d2 = tmp_path / "full_t22"
    CAL08.main(["--output", str(d2), "--full", "--total-log2", "22", "--seeds", "101", "--kinds", "sine"])
    assert captured[-1] == (22, 20, 101, "sine")

    # 3. --full with no overrides restores exact research defaults (27, 24, 3 seeds, 2 kinds).
    captured.clear()
    d3 = tmp_path / "full_defaults"
    CAL08.main(["--output", str(d3), "--full"])
    assert len(captured) == 6
    assert all(t == 27 and w == 24 for t, w, _, _ in captured)
    assert {s for _, _, s, _ in captured} == {101, 202, 303}
    assert {k for _, _, _, k in captured} == {"sine", "multitone"}


def test_cal07_short_long_blocks_emits_multiple_scaling_checkpoints(tmp_path):
    out = tmp_path / "conv"
    CAL07.main([
        "--output", str(out), "--blocks", "8", "--long-blocks", "32",
        "--block-size", "256", "--seeds", "101",
    ])
    with (out / "long_summary.csv").open(newline="", encoding="utf-8") as stream:
        blocks_seen = {int(row["blocks"]) for row in csv.DictReader(stream)}
    assert blocks_seen == {8, 16, 32}


def test_cal09_quick_and_full_flags_and_conflict(tmp_path):
    with pytest.raises(SystemExit) as exc:
        CAL09.main(["--quick", "--full", "--output", str(tmp_path / "conflict")])
    assert exc.value.code == 2

    out = tmp_path / "default_quick"
    CAL09.main(["--output", str(out)])
    cfg = json.loads((out / "configuration.json").read_text(encoding="utf-8"))
    assert cfg["quick"] is True
    assert cfg["seeds"] == [707]


def test_cal05_validation_order_corrupt_baseline_recovery_and_full_flag(tmp_path, monkeypatch):
    # Redirect CAL05's default output tree into tmp_path via monkeypatching __file__.
    fake_script = tmp_path / "exp_cal05_foreground_excitation.py"
    fake_script.write_text("# test stub\n", encoding="utf-8")
    monkeypatch.setattr(CAL05, "__file__", str(fake_script))

    default_baseline = tmp_path / "output" / "foreground_nonlinear"
    default_baseline.mkdir(parents=True)
    (default_baseline / "configuration.json").write_text("{corrupt", encoding="utf-8")
    (default_baseline / "summary.json").write_text("[]", encoding="utf-8")

    # 1. Explicit non-empty --output must fail BEFORE touching/regenerating default baseline.
    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    (nonempty / "marker.txt").write_text("keep", encoding="utf-8")
    called = []
    orig_cal03_main = CAL05.ex.main
    monkeypatch.setattr(CAL05.ex, "main", lambda argv=None: called.append(argv))
    with pytest.raises(SystemExit) as exc:
        CAL05.main(["--output", str(nonempty)])
    assert exc.value.code == 2
    assert called == []
    assert (default_baseline / "configuration.json").read_text(encoding="utf-8") == "{corrupt"

    # 2. --full combined with explicit --baseline is rejected.
    with pytest.raises(SystemExit) as exc2:
        CAL05.main(["--full", "--baseline", str(default_baseline), "--output", str(tmp_path / "o2")])
    assert exc2.value.code == 2

    # 3. Missing explicit --baseline is rejected with exit 2.
    with pytest.raises(SystemExit) as exc3:
        CAL05.main(["--baseline", str(tmp_path / "missing"), "--output", str(tmp_path / "o3")])
    assert exc3.value.code == 2

    # 4. Corrupt default baseline triggers regeneration cleanly on zero-arg run.
    def tiny_baseline(argv=None):
        called.append(argv)
        return orig_cal03_main([
            *argv, "--size", "1024", "--records", "4", "--validation-records", "2",
            "--iterations", "3", "--stride", "8", "--seeds", "11", "--plants", "static",
        ])

    monkeypatch.setattr(CAL05.ex, "main", tiny_baseline)
    CAL05.main([])
    assert called == [["--output", str(default_baseline)]]
    assert (tmp_path / "output" / "foreground_excitation" / "summary.json").is_file()

    # 5. Re-running with --full detects non-full default baseline and requests --full regeneration.
    called.clear()
    CAL05.main(["--full"])
    assert called == [["--full", "--output", str(default_baseline)]]


def test_cal10_validates_smooth_inputs_before_wiping_default_output(tmp_path, monkeypatch):
    fake_script = tmp_path / "exp_cal10_foreground_bitweights.py"
    fake_script.write_text("# test stub\n", encoding="utf-8")
    monkeypatch.setattr(CAL10, "__file__", str(fake_script))

    default_out = tmp_path / "output" / "foreground_bitweights"
    default_out.mkdir(parents=True)
    (default_out / "keep.txt").write_text("existing", encoding="utf-8")

    bad_base = tmp_path / "bad_base"
    bad_mix = tmp_path / "bad_mix"
    bad_base.mkdir()
    bad_mix.mkdir()
    (bad_base / "configuration.json").write_text(json.dumps({"plant_model": "legacy"}), encoding="utf-8")
    (bad_mix / "configuration.json").write_text(json.dumps({"plant_model": "legacy"}), encoding="utf-8")

    with pytest.raises(ValueError, match="Legacy/custom"):
        CAL10.main(["--smooth-baseline", str(bad_base), "--smooth-mixed", str(bad_mix)])
    assert (default_out / "keep.txt").read_text(encoding="utf-8") == "existing"


def test_cal03_and_cal11_strip_full_from_configuration_json(tmp_path):
    o3 = tmp_path / "cal03"
    CAL03.main([
        "--output", str(o3), "--size", "1024", "--records", "4",
        "--validation-records", "2", "--iterations", "3", "--stride", "8",
        "--seeds", "11", "--plants", "static",
    ])
    assert "full" not in json.loads((o3 / "configuration.json").read_text(encoding="utf-8"))

    o11 = tmp_path / "cal11"
    CAL11.main([
        "--output", str(o11), "--records", "4", "--validation-records", "2",
        "--size", "1024", "--iterations", "3", "--seeds", "11", "--architectures", "binary",
    ])
    assert "full" not in json.loads((o11 / "configuration.json").read_text(encoding="utf-8"))
