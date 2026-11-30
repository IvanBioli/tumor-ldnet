import subprocess
import sys

from conftest import CONFIGS

from tumor_ldnet.cli import build_parser, main


def test_help_lists_stages():
    text = build_parser().format_help()
    assert "show-config" in text


def test_show_config(env_paths, capsys):
    assert main(["show-config", "-c", str(CONFIGS / "fkpp3d.yaml")]) == 0
    out = capsys.readouterr().out
    assert "case: fkpp3d" in out and "config hash" in out


def test_entry_point_module():
    out = subprocess.run(
        [sys.executable, "-m", "tumor_ldnet.cli", "--help"],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0 and "tumor-ldnet" in out.stdout
