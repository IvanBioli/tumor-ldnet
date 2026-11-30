"""Smoke pipeline: every stage through the CLI on the tiny datasets in tests/data.

Run with ``pytest -m smoke``. Each case takes a few minutes. After the
pipeline, the results are bundled and the figures and the demo inversion
are run again from the bundle alone.
"""

import os

import pytest
from conftest import CONFIGS

from tumor_ldnet.cli import main
from tumor_ldnet.config import load_config

SMOKE = CONFIGS / "smoke"


def _run(config, *args):
    assert main([*args, "-c", str(config)]) == 0


@pytest.fixture
def smoke_env(tmp_path, monkeypatch):
    monkeypatch.chdir(CONFIGS.parent)  # the smoke configs point to tests/data
    monkeypatch.setenv("TUMOR_LDNET_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("TUMOR_LDNET_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("TUMOR_LDNET_USETEX", "0")
    return tmp_path


def _pipeline(case, runs):
    config = SMOKE / f"{case}.yaml"
    _run(config, "prepare-data")
    _run(config, "train-ldnet")
    _run(config, "postprocess-ldnet")
    _run(config, "train-encoder")
    _run(config, "map", "--target", "aggregate")
    _run(config, "calibrate", "design")
    for omega in load_config(config).calibration.omega_grid:
        _run(config, "calibrate", "fit", "--omega", f"{omega:g}")
    for step in ("coverage", "volume-error", "select"):
        _run(config, "calibrate", step)
    for target in ("caseA", "caseB"):
        _run(config, "map", "--target", target)
        _run(config, "laplace", "--target", target)
        _run(config, "nuts", "--target", target)
    _run(config, "figure-data")
    _run(config, "figures")
    figures = runs / case / "figures"
    assert (figures / "run_meta_figures.json").exists()
    return figures


def _from_bundle(case, tmp, monkeypatch, figures):
    """Bundle the results, then render the figures and run the demo from it alone."""
    from tumor_ldnet.archive import verify_bundle

    config = SMOKE / f"{case}.yaml"
    _run(config, "bundle", "--out", str(tmp / "bundle"))
    assert verify_bundle(tmp / "bundle" / case) == []
    monkeypatch.setenv("TUMOR_LDNET_RUNS", str(tmp / "bundle"))
    monkeypatch.setenv("TUMOR_LDNET_DATA", str(tmp / "no_data"))
    _run(config, "figures")
    for name in figures:
        assert os.path.exists(tmp / "bundle" / case / "figures" / name), name
    _run(config, "map", "--target", "demo")
    _run(config, "laplace", "--target", "demo")
    omega = load_config(config).inversion.tempering
    assert (tmp / "bundle" / case / f"omega{omega:g}" / "demo" / "laplace.npz").exists()


FIGURES_2D = (
    "boxplot_mean.pdf",
    "boxplot_inversion_final.pdf",
    "comparison_best.pdf",
    "case_grid.pdf",
    "case_joint_grid.pdf",
    "case_AB_forward_cellularity.pdf",
    "caseA_uncertainty_propagation.pdf",
    "encoder_error_cornerplot_noise0.10.pdf",
    "hmc_diagnostics/diagnostics_report.md",
)


@pytest.mark.smoke
@pytest.mark.parametrize("case", ["fkpp2d", "phasefield2d"])
def test_smoke_2d(case, smoke_env, monkeypatch):
    figures = _pipeline(case, smoke_env / "runs")
    for name in FIGURES_2D:
        assert os.path.exists(figures / name), name
    _from_bundle(case, smoke_env, monkeypatch, FIGURES_2D)


FIGURES_3D = (
    "boxplot_mean.pdf",
    "boxplot_inversion_final.pdf",
    "case_grid.pdf",
    "case_joint_grid.pdf",
    "case_AB_forward_cellularity.pdf",
    "hmc_diagnostics/diagnostics_report.md",
    "comparison_best_cutaway.pdf",
    "comparison_worst_cutaway.pdf",
    "caseA_uncertainty_slices.pdf",
    "caseB_uncertainty_slices.pdf",
    "case_AB_cutaway.pdf",
    "encoder_error_cornerplot_noise0.10.pdf",
)


@pytest.mark.smoke
def test_smoke_fkpp3d(smoke_env, monkeypatch):
    figures = _pipeline("fkpp3d", smoke_env / "runs")
    for name in FIGURES_3D:
        assert os.path.exists(figures / name), name
    _from_bundle("fkpp3d", smoke_env, monkeypatch, FIGURES_3D)
