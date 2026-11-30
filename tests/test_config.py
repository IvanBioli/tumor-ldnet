import pytest
import yaml
from conftest import CASES, CONFIGS

from tumor_ldnet.config import ConfigError, from_dict, load_config, load_raw


@pytest.mark.parametrize("case", CASES)
def test_paper_configs_validate(case, env_paths):
    cfg = load_config(CONFIGS / f"{case}.yaml")
    assert cfg.case == case
    assert cfg.paths.data == str(env_paths / "data" / case)
    assert cfg.paths.runs == str(env_paths / "runs" / case)
    kinds = [p.kind for p in cfg.ldnet.train.phases]
    # 3D as run: BFGS ran out of memory, so Adam was followed by SSBroyden only
    assert kinds == (
        ["adam", "ssbroyden"] if case == "fkpp3d" else ["adam", "bfgs", "ssbroyden"]
    )
    assert cfg.ldnet.train.keep == "last"


@pytest.mark.parametrize(
    "case,omega,precision,warmup,step_size",
    [
        ("fkpp2d", 0.2, "float64", 2000, None),
        ("phasefield2d", 0.21, "float64", 5000, 0.01),
        ("fkpp3d", 0.06, "float32", 2000, None),
    ],
)
def test_paper_values(case, omega, precision, warmup, step_size, env_paths):
    cfg = load_config(CONFIGS / f"{case}.yaml")
    assert cfg.inversion.tempering == omega
    assert cfg.precision == precision
    nuts = cfg.inversion.nuts
    assert nuts.warmup == warmup and nuts.step_size == step_size


def test_override_and_hash(env_paths):
    base = load_config(CONFIGS / "fkpp2d.yaml")
    cfg = load_config(CONFIGS / "fkpp2d.yaml", overrides=["inversion.tempering=0.5"])
    assert cfg.inversion.tempering == 0.5
    assert cfg.hash() != base.hash()
    assert load_config(CONFIGS / "fkpp2d.yaml").hash() == base.hash()


def test_fom_path(env_paths):
    cfg = load_config(CONFIGS / "fkpp2d.yaml")
    assert cfg.fom_dir == env_paths / "data" / "fkpp2d" / "fom"
    cfg = load_config(CONFIGS / "fkpp2d.yaml", overrides=["paths.fom=/raw/{case}"])
    assert str(cfg.fom_dir) == "/raw/fkpp2d"


def test_override_type_checked(env_paths):
    with pytest.raises(ConfigError, match="expected a number"):
        load_config(CONFIGS / "fkpp2d.yaml", overrides=["inversion.tempering=abc"])


def test_unknown_key_rejected(env_paths):
    raw = load_raw(CONFIGS / "fkpp2d.yaml")
    raw["inversion"]["temprering"] = 0.1
    with pytest.raises(ConfigError, match="unknown key"):
        from_dict(raw)


def test_missing_key_rejected(env_paths):
    raw = load_raw(CONFIGS / "fkpp2d.yaml")
    del raw["inversion"]["tempering"]
    with pytest.raises(ConfigError, match="required key is missing"):
        from_dict(raw)


def test_unset_env_var(monkeypatch):
    monkeypatch.delenv("TUMOR_LDNET_DATA", raising=False)
    monkeypatch.setenv("TUMOR_LDNET_RUNS", "/tmp/r")
    with pytest.raises(ConfigError, match="unresolved environment variable"):
        load_config(CONFIGS / "fkpp2d.yaml")


def test_overlay(tmp_path, env_paths):
    ov = tmp_path / "paths.yaml"
    ov.write_text(
        yaml.safe_dump({"paths": {"data": str(tmp_path / "d"), "runs": "{case}_runs"}})
    )
    cfg = load_config(CONFIGS / "phasefield2d.yaml", overlays=[ov])
    assert cfg.paths.data == str(tmp_path / "d")
    assert cfg.paths.runs == "phasefield2d_runs"


def test_phase_long_form(env_paths):
    raw = load_raw(CONFIGS / "fkpp2d.yaml")
    raw["ldnet"]["train"]["phases"] = [{"kind": "adam", "iters": 3, "lr": 0.1}]
    cfg = from_dict(raw)
    assert cfg.ldnet.train.phases[0].iters == 3


def test_latent_dim_covers_init_params(env_paths):
    with pytest.raises(ConfigError, match="latent_dim"):
        load_config(CONFIGS / "fkpp3d.yaml", overrides=["ldnet.latent_dim=4"])
