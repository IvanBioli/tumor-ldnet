from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"
CASES = ("fkpp2d", "phasefield2d", "fkpp3d")


@pytest.fixture
def env_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("TUMOR_LDNET_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("TUMOR_LDNET_RUNS", str(tmp_path / "runs"))
    return tmp_path
