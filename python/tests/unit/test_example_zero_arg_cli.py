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


@pytest.mark.parametrize("mod", [CAL01, CAL02, CAL06, CAL07, CAL08, CAL09])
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
        CAL01.main(["--output", str(broken)])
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
