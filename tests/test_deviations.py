"""Approved deviations from the original runs (DECISIONS.md): each is a setting
or a code path that is checked here (T16)."""

import pytest
from conftest import CASES, CONFIGS

from tumor_ldnet.config import load_config


def test_q22_volume_on_fom_mesh_is_strict(env_paths):
    """e_TV on the FOM mesh for all cases; no silent fallback when the FOM is missing."""
    from tumor_ldnet.metrics.tumor_volume import VolumeEvaluator

    for case in CASES:
        assert load_config(CONFIGS / f"{case}.yaml").metrics.volume_grid == "fom"
    cfg = load_config(CONFIGS / "fkpp2d.yaml")
    with pytest.raises(FileNotFoundError):
        VolumeEvaluator(cfg)
    assert not VolumeEvaluator(cfg, volume_grid="grid").uses_fom_mesh


def test_q32_one_statistics_source():
    """All inference stages read the encoder's own error statistics; lookup rules."""
    from tumor_ldnet.inference.problem import stats_for_noise

    stats = {0.0: "s0", 0.02: "s2", 0.05: "s5", 0.1: "s10"}
    assert stats_for_noise(stats, 0.05) == "s5"
    assert stats_for_noise(stats, 0.01) == "s0"  # exact: falls back to 0.0
    assert stats_for_noise(stats, 0.01, "nearest") == "s2"  # 3D as run
    assert stats_for_noise(stats, 0.035, "nearest") == "s5"  # ties go up


def test_q33_3d_schedule(env_paths):
    """As run: Adam, then SSBroyden with patience (BFGS ran out of memory)."""
    t = load_config(CONFIGS / "fkpp3d.yaml").ldnet.train
    kinds = [(p.kind, p.iters) for p in t.phases]
    assert kinds == [("adam", 2000), ("ssbroyden", 2000)]
    adam, ssb = t.phases
    assert (adam.lr, adam.lr_end) == (2e-3, 1e-4)
    assert ssb.patience == 100 and ssb.max_seconds_per_iter == 3600.0
    assert ssb.solver_rtol == 0 and ssb.solver_atol == 0  # A10


# NUTS as run: FKPP with 2000 warm-up iterations and NumPyro's default step size
NUTS_AS_RUN = {
    "fkpp2d": (2000, 5000, None, 4),
    "fkpp3d": (2000, 5000, None, 4),
    "phasefield2d": (5000, 5000, 0.01, 4),
}


@pytest.mark.parametrize("case", CASES)
def test_q39_interface_level_and_nuts_as_run(case, env_paths):
    cfg = load_config(CONFIGS / f"{case}.yaml")
    assert cfg.figures.interface_level == 0.1
    nuts = cfg.inversion.nuts
    assert (nuts.warmup, nuts.samples, nuts.step_size, nuts.chains) == NUTS_AS_RUN[case]
