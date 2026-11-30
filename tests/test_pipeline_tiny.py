"""End-to-end run of the stages on tiny synthetic 2D FKPP files (seconds)."""

import numpy as np
import pandas as pd
import pytest
from conftest import CONFIGS
from helpers import write_fkpp2d_sims

from tumor_ldnet import set_precision
from tumor_ldnet.config import load_config

TINY = [
    "data.split.train=[0, 4]",
    "data.split.valid=[4, 6]",
    "data.split.test=[6, 8]",
    "data.source_n=17",
    "data.grid=9",
    "data.n_times=7",
    "data.time_stride=2",
    "data.raw_time_max=12.0",
    "data.dt=2.0",
    "data.batch_size=2",
    "problem.time_constant=12.0",
    "ldnet.dyn={hidden: 6, layers: 2}",
    "ldnet.rec={hidden: 8, layers: 2, tanh_output: true, tanh_scale: 5.0}",
    "ldnet.train.batch_size=2",
    "ldnet.train.phases=[{adam: {iters: 3, lr: 0.01}}, {bfgs: {iters: 2}}, {ssbroyden: {iters: 2}}]",
    "ldnet.train.log_every=1",
    "encoder.arch.widths=[4, 8]",
    "encoder.arch.n_cells=[1, 1]",
    "encoder.arch.strides=[2, 2]",
    "encoder.arch.initial_channels=4",
    "encoder.arch.mlp_hidden=8",
    "encoder.time_samples={n: 4, first: 0, last: 6}",
    "encoder.train.epochs=4",
    "encoder.train.batch_size=8",
    "inversion.aggregate.obs_idx=[1, 3, 5]",
    "inversion.cases={sample: 1, noise: 0.1, A: [1, 3, 5], B: [3, 5]}",
    "inversion.map.maxiter=5",
    "inversion.nuts={chains: 1, warmup: 3, samples: 3, max_tree_depth: 3}",
    "inversion.laplace.n_samples=10",
    "calibration.omega_grid=[0.2, 1.0]",
    "calibration.design={n_obs: [3], first_window: [0, 2], last_window: [4, 5], draws: 2, draws_keep: 1, "
    "seed: 1, n_samples: 2}",
    "calibration.n_boot=50",
]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    import os

    root = tmp_path_factory.mktemp("tiny")
    os.environ["TUMOR_LDNET_DATA"] = str(root / "data")
    os.environ["TUMOR_LDNET_RUNS"] = str(root / "runs")
    write_fkpp2d_sims(root / "data" / "fkpp2d" / "fom", n_sims=8, n=17, n_times=13)
    cfg = load_config(CONFIGS / "fkpp2d.yaml", overrides=TINY)
    set_precision(cfg.precision)
    return cfg


def test_pipeline(tiny):
    from tumor_ldnet.data.prepare import prepare_data
    from tumor_ldnet.inference.stages import run_laplace, run_map, run_nuts_stage
    from tumor_ldnet.training.stages import (
        postprocess_ldnet,
        train_encoder,
        train_ldnet,
    )

    cfg = tiny
    prepare_data(cfg)
    train_ldnet(cfg)
    assert (cfg.runs_dir / "ldnet" / "params.npz").exists()
    summary = postprocess_ldnet(cfg)
    assert np.isfinite(summary["test_nrmse_global"])
    enc = train_encoder(cfg)
    assert set(enc.error_stats) == {0.0, 0.01, 0.05, 0.1}
    df = run_map(cfg, "aggregate")
    assert len(df) == 2 * 3 and np.isfinite(df["loss_final"]).all()
    run_map(cfg, "caseA")
    lap = run_laplace(cfg, "caseA")
    assert lap["Sigma_laplace"].shape == (12, 12)
    mcmc = run_nuts_stage(cfg, "caseA")
    assert mcmc.get_samples()["inp_parameters"].shape == (3, 2)
    assert (cfg.runs_dir / "omega0.2" / "caseA" / "nuts" / "posterior.nc").exists()
    rows = pd.read_csv(cfg.runs_dir / "omega0.2" / "caseA" / "map_results.csv")
    assert rows["map_space"].iloc[0] == "unconstrained_s0base_logit"


def test_q46_encoder_training_is_seeded(tiny):
    """Encoder training draws from a generator seeded by the config (Q46)."""
    from tumor_ldnet.io import load_params_npz
    from tumor_ldnet.training.stages import train_encoder

    path = tiny.runs_dir / "encoder" / "params.npz"
    first = load_params_npz(path)
    train_encoder(tiny)
    again = load_params_npz(path)
    assert first.keys() == again.keys()
    for k in first:
        np.testing.assert_array_equal(first[k], again[k], err_msg=k)


def test_calibration(tiny):
    from tumor_ldnet.calibration import coverage, fits, select, volume_error

    cfg = tiny
    configs = fits.write_design(cfg)
    assert len(configs) == 2
    for w in cfg.calibration.omega_grid:
        fits.run_fits(cfg, w)
    cov = coverage.run_coverage(cfg)
    assert [g["omega"] for g in cov["grid"]] == [0.2, 1.0]
    vol = volume_error.run_volume_error(cfg)
    assert set(vol) == {"0.2", "1"}
    sel = select.run_select(cfg)
    assert sel["omega"] in (0.2, 1.0)
    assert (cfg.runs_dir / "calibration" / "report.md").exists()


def test_figures(tiny, monkeypatch):
    from tumor_ldnet.figures.data import run_figure_data
    from tumor_ldnet.figures.registry import figures_for, render_figures
    from tumor_ldnet.inference.stages import run_laplace, run_map, run_nuts_stage

    monkeypatch.setenv("TUMOR_LDNET_USETEX", "0")
    cfg = tiny
    cfg.figures.n_propagate = 3
    for target in ("caseA", "caseB"):
        if not (cfg.runs_dir / "omega0.2" / target / "nuts" / "posterior.nc").exists():
            run_map(cfg, target)
            run_laplace(cfg, target)
            run_nuts_stage(cfg, target)
    run_figure_data(cfg)
    report = render_figures(cfg)
    assert set(report) == {f.name for f in figures_for(cfg)}
    skipped = {k: v for k, v in report.items() if "skipped" in v}
    assert not skipped, skipped
    for spec in figures_for(cfg):
        for name in spec.outputs:
            assert (cfg.runs_dir / "figures" / name).exists(), name
