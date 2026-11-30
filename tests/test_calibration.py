import pytest
from conftest import CONFIGS

from tumor_ldnet.calibration.design import design_configs
from tumor_ldnet.calibration.select import select_omega
from tumor_ldnet.config import load_config

# Table tab:temper_coverage of the paper (coverage at 90%, volume error).
PAPER = {
    "fkpp2d": (
        {
            0.05: 0.813,
            0.1: 0.820,
            0.2: 0.807,
            0.35: 0.800,
            0.5: 0.793,
            0.7: 0.773,
            1.0: 0.713,
        },
        {
            0.05: 0.0368,
            0.1: 0.0323,
            0.2: 0.0300,
            0.35: 0.0458,
            0.5: 0.0452,
            0.7: 0.0451,
            1.0: 0.0611,
        },
        0.2,
    ),
    "phasefield2d": (
        {
            0.05: 0.893,
            0.1: 0.893,
            0.2: 0.887,
            0.35: 0.880,
            0.5: 0.867,
            0.7: 0.820,
            1.0: 0.773,
        },
        {
            0.05: 0.0065,
            0.1: 0.0058,
            0.2: 0.0051,
            0.35: 0.0043,
            0.5: 0.0042,
            0.7: 0.0038,
            1.0: 0.0037,
        },
        0.35,
    ),
    "fkpp3d": (
        {0.02: 0.800, 0.04: 0.820, 0.06: 0.800, 0.1: 0.800, 0.2: 0.640, 0.35: 0.560},
        {
            0.02: 0.0343,
            0.04: 0.0270,
            0.06: 0.0238,
            0.1: 0.0684,
            0.2: 0.0641,
            0.35: 0.0528,
        },
        0.06,
    ),
}


@pytest.mark.parametrize("case", sorted(PAPER))
def test_selection_rule_reproduces_paper(case):
    cov, vol, expected = PAPER[case]
    coverage = {
        "grid": [
            {
                "omega": w,
                "coverage": {
                    "0.1": {"coverage": c, "coverage_ci95": [c - 0.06, c + 0.05]}
                },
            }
            for w, c in cov.items()
        ]
    }
    volume = {"omegas": {f"{w:g}": {"omega": w, "mean": v} for w, v in vol.items()}}
    sel = select_omega(coverage, volume, 0.9, 0.02)
    assert sel["omega"] == expected


@pytest.mark.parametrize(
    "case,n", [("fkpp2d", 150), ("phasefield2d", 150), ("fkpp3d", 50)]
)
def test_design_sizes(case, n, env_paths):
    cfg = load_config(CONFIGS / f"{case}.yaml")
    configs = design_configs(cfg)
    assert len(configs) == n
    assert len({c.sample for c in configs}) == 50
    lo, hi = cfg.calibration.design.first_window
    assert all(lo <= c.obs[0] <= hi for c in configs)
