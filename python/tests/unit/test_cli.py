"""Unit tests for the adctoolbox-get-examples CLI."""

from pathlib import Path
import sys

import adctoolbox
from adctoolbox import cli


def test_copy_examples_skips_output_directories(tmp_path, monkeypatch):
    # Create a fake package root with an examples/ tree containing an output/ folder
    fake_pkg = tmp_path / "pkg" / "adctoolbox"
    ex_dir = fake_pkg / "examples" / "01_basic"
    out_dir = ex_dir / "output"
    out_dir.mkdir(parents=True)
    (ex_dir / "demo.py").write_text("print('ok')\n", encoding="utf-8")
    (ex_dir / "output_file").write_text("keep\n", encoding="utf-8")
    (out_dir / "stale.png").write_bytes(b"fake-png")
    (fake_pkg / "__init__.py").write_text("", encoding="utf-8")

    monkeypatch.setattr(adctoolbox, "__file__", str(fake_pkg / "__init__.py"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["adctoolbox-get-examples", "copied_ex"])

    cli.copy_examples()

    dest = tmp_path / "copied_ex"
    assert (dest / "01_basic" / "demo.py").exists()
    assert (dest / "01_basic" / "output_file").exists()
    assert not (dest / "01_basic" / "output").exists()
