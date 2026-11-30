"""Stage ``calibrate fit``: MAP + Laplace for every design configuration.

Results go to ``calibration/fits/omega<w>/<config key>/`` (``map.json``,
``laplace.npz``). Existing results are skipped, so an interrupted run can be
resumed; ``--shard i/n`` splits the configurations over several processes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..io import read_json, write_json
from ..paths import calibration_dir, omega_tag
from .design import design_configs, load_configs, save_configs


def configs_path(cfg) -> Path:
    return calibration_dir(cfg) / "design.json"


def write_design(cfg):
    configs = design_configs(cfg)
    save_configs(configs_path(cfg), configs, cfg)
    print(f"{len(configs)} configurations -> {configs_path(cfg)}")
    return configs


def fits_dir(cfg, omega) -> Path:
    return calibration_dir(cfg) / "fits" / omega_tag(omega)


def run_fits(cfg, omega, shard=(0, 1)):
    from ..inference.laplace import laplace_approximation
    from ..inference.map import map_estimate, unconstrained_map
    from ..inference.stages import InverseContext

    path = configs_path(cfg)
    configs = load_configs(path) if path.exists() else write_design(cfg)
    i, n = shard
    configs = [c for k, c in enumerate(configs) if k % n == i]
    ctx = InverseContext(cfg)
    sigma = cfg.calibration.noise
    names = [p["name"] for p in ctx.dicts[0]["inp_parameters"]]
    for k, c in enumerate(configs):
        out = fits_dir(cfg, omega) / c.key
        if (out / "laplace.npz").exists():
            continue
        print(f"[{k + 1}/{len(configs)}] omega {omega:g}: {c.key}", flush=True)
        prob = ctx.problem(c.sample, list(c.obs), sigma, omega)
        if (out / "map.json").exists():
            row = read_json(out / "map.json")
        else:
            row = map_estimate(prob, c.sample, cfg.inversion.map, ctx.dicts, sigma)
            row["obs_time_idxs"] = "-".join(str(t) for t in c.obs)
            write_json(out / "map.json", row)
        lap = laplace_approximation(
            prob,
            unconstrained_map(row, prob.nl, names),
            cfg.inversion.laplace.n_samples,
            cfg.inversion.laplace.seed,
            ctx.dicts,
        )
        np.savez(
            out / "laplace.npz",
            Sigma_laplace=lap["Sigma_laplace"],
            laplace_mean=lap["laplace_mean"],
            laplace_inp_norm=lap["laplace_inp_norm"],
        )
