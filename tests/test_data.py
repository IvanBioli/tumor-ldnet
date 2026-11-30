import numpy as np
import pytest
from conftest import CONFIGS
from helpers import write_fkpp2d_sims

from tumor_ldnet.config import load_config
from tumor_ldnet.data.normalization import (
    denormalize_output,
    denormalize_params,
    normalize_params,
    problem_dicts,
)
from tumor_ldnet.data.raw import regular_subgrid


def tiny_cfg(env_paths, **sets):
    overrides = [
        "data.split.train=[0, 2]",
        "data.split.valid=[2, 3]",
        "data.split.test=[3, 4]",
        "data.source_n=9",
        "data.grid=5",
        "data.n_times=4",
        "data.time_stride=2",
        "data.raw_time_max=6.0",
        "data.dt=2.0",
        "problem.time_constant=6.0",
    ] + [f"{k}={v}" for k, v in sets.items()]
    return load_config(CONFIGS / "fkpp2d.yaml", overrides=overrides)


def test_regular_subgrid():
    idx = regular_subgrid(9, 5, 2)
    assert idx.tolist()[:5] == [0, 2, 4, 6, 8]
    assert len(regular_subgrid(10, 4, 3)) == 64


def test_param_roundtrip(env_paths):
    cfg = load_config(CONFIGS / "fkpp2d.yaml")
    prob, norm = problem_dicts(cfg.problem)
    phys = np.array([[1e-4, 1e-2], [3e-3, 5e-2]])
    back = denormalize_params(normalize_params(phys, prob, norm), prob, norm)
    np.testing.assert_allclose(back, phys, rtol=1e-12)
    f = np.array([[[[-1.0], [0.0], [1.0]]]])
    np.testing.assert_allclose(
        denormalize_output(f, prob, norm)[0, 0, :, 0], [0, 0.5, 1]
    )


def test_prepare_and_load(env_paths):
    from tumor_ldnet.data.prepare import prepare_data
    from tumor_ldnet.data.processed import load_split

    write_fkpp2d_sims(env_paths / "data" / "fkpp2d" / "fom")
    cfg = tiny_cfg(env_paths)
    prepare_data(cfg)
    ds = load_split(cfg, "train")
    assert ds["out_fields"].shape == (2, 4, 25, 1)
    assert ds["points_full"].shape == (2, 4, 25, 2)
    assert np.all(np.abs(ds["points"]) <= 1) and ds["times"][-1] == pytest.approx(1.0)
    assert ds["sim_ids"].tolist() == [0, 1]
    one = load_split(cfg, "train", samples=[1])
    np.testing.assert_array_equal(one["out_fields"][0], ds["out_fields"][1])
    other = tiny_cfg(env_paths, **{"problem.params.k.max": 0.2})
    with pytest.raises(ValueError, match="do not match"):
        load_split(other, "train")
