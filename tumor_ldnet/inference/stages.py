"""Stages ``map``, ``laplace`` and ``nuts``.

Targets:

* ``aggregate``: every test sample (or ``inversion.aggregate.samples``) at
  every noise level of ``inversion.noise_levels``, observed at
  ``inversion.aggregate.obs_idx``.
* ``caseA`` / ``caseB``: the case-study sample ``inversion.cases.sample`` at
  noise ``inversion.cases.noise`` with the schedules ``A`` / ``B``.
* ``demo``: as ``caseA``, but the sample is read from ``<runs>/demo/``
  (shipped with the released results), so no dataset is needed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.normalization import problem_dicts
from ..data.processed import load_sample, load_split
from ..io import RunMeta
from ..paths import demo_dir, target_dir
from ..training.stages import load_encoder, load_error_model, load_ldnet
from .laplace import laplace_approximation, save_laplace
from .map import map_estimate, unconstrained_map
from .nuts import init_from_map, run_nuts, save_posterior
from .problem import InversionProblem, observed_sample, stats_for_noise


def target_spec(cfg, target):
    """(list of test samples, observation schedule, list of noise levels)."""
    inv = cfg.inversion
    if target == "aggregate":
        return (
            inv.aggregate.samples,
            list(inv.aggregate.obs_idx),
            list(inv.noise_levels),
        )
    if target in ("caseA", "caseB", "demo"):
        obs = inv.cases.B if target == "caseB" else inv.cases.A
        return [inv.cases.sample], list(obs), [inv.cases.noise]
    raise ValueError(f"unknown target {target!r}")


class InverseContext:
    """Trained models and test data shared by the inference stages."""

    def __init__(self, cfg, demo=False):
        self.cfg = cfg
        self.demo = demo
        self.ldnet = load_ldnet(cfg)
        self.encoder = load_encoder(cfg)
        self.iid = load_error_model(cfg)
        self.dicts = problem_dicts(cfg.problem)
        self._test = {}

    def test_sample(self, idx):
        if idx not in self._test:
            if self.demo:
                self._test[idx] = load_sample(demo_dir(self.cfg) / "sample.npz")
            else:
                self._test[idx] = load_split(
                    self.cfg, "test", grid=self.cfg.infer_grid, samples=[idx]
                )
        return self._test[idx]

    def problem(self, sample_idx, obs, sigma, omega=None):
        cfg = self.cfg
        ds = self.test_sample(sample_idx)
        _, sample = observed_sample(
            ds, 0, obs, sigma, seed=cfg.inversion.noise_seed_offset + sample_idx
        )
        stats = stats_for_noise(
            self.encoder.error_stats, sigma, cfg.inversion.encoder_stats_lookup
        )
        chunk = cfg.inversion.map.time_chunk_size
        return InversionProblem(
            self.ldnet,
            self.encoder,
            sample,
            np.asarray(obs) - obs[0],
            stats,
            self.iid,
            sigma,
            cfg.inversion.tempering if omega is None else omega,
            time_chunk_size=chunk,
            remat=cfg.inversion.remat,
        )


def run_map(cfg, target, omega=None, samples=None, out_dir=None):
    """MAP for a target; writes ``map_results.csv`` (one row per sample and sigma)."""
    meta = RunMeta("map", cfg, target=target)
    ctx = InverseContext(cfg, demo=target == "demo")
    default_samples, obs, sigmas = target_spec(cfg, target)
    if samples is None:
        samples = default_samples
    if samples is None:
        samples = list(range(cfg.data.split.test[1] - cfg.data.split.test[0]))
    out = out_dir or target_dir(cfg, target, omega)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for sigma in sigmas:
        for s in samples:
            print(f"MAP: sample {s}, sigma {sigma}, obs {obs}", flush=True)
            row = map_estimate(
                ctx.problem(s, obs, sigma, omega),
                s,
                cfg.inversion.map,
                ctx.dicts,
                sigma,
                verbose=len(samples) < 2,
            )
            row["obs_time_idxs"] = "-".join(str(t) for t in obs)
            rows.append(row)
            pd.DataFrame(rows).to_csv(out / "map_results_partial.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(out / "map_results.csv", index=False)
    (out / "map_results_partial.csv").unlink(missing_ok=True)
    meta.write(
        out,
        filename="run_meta_map.json",
        obs=obs,
        noise_levels=sigmas,
        samples=list(samples),
    )
    return df


def load_map_row(path, sample_idx, sigma):
    df = pd.read_csv(path)
    sel = df[
        (df["sample_idx"] == sample_idx)
        & np.isclose(df["noise_std"].astype(float), float(sigma))
    ]
    if len(sel) == 0:
        raise RuntimeError(
            f"no MAP row for sample {sample_idx}, sigma {sigma} in {path}"
        )
    return sel.iloc[0]


def _case_problem(cfg, target, omega=None):
    ctx = InverseContext(cfg, demo=target == "demo")
    (sample,), obs, (sigma,) = target_spec(cfg, target)
    out = target_dir(cfg, target, omega)
    row = load_map_row(out / "map_results.csv", sample, sigma)
    prob = ctx.problem(sample, obs, sigma, omega)
    names = [p["name"] for p in ctx.dicts[0]["inp_parameters"]]
    return ctx, prob, unconstrained_map(row, prob.nl, names), sample, obs, sigma, out


def run_laplace(cfg, target, omega=None):
    meta = RunMeta("laplace", cfg, target=target)
    ctx, prob, x_map, sample, obs, sigma, out = _case_problem(cfg, target, omega)
    res = laplace_approximation(
        prob,
        x_map,
        cfg.inversion.laplace.n_samples,
        cfg.inversion.laplace.seed,
        ctx.dicts,
    )
    save_laplace(
        out / "laplace.npz",
        res,
        {
            "sample_idx": sample,
            "obs_time_idxs": obs,
            "noise_std": sigma,
            "tempering": float(prob.tempering),
        },
    )
    meta.write(out, filename="run_meta_laplace.json")
    return res


def run_nuts_stage(cfg, target, omega=None):
    meta = RunMeta("nuts", cfg, target=target)
    ctx, prob, x_map, sample, obs, sigma, out = _case_problem(cfg, target, omega)
    nuts_cfg = cfg.inversion.nuts
    if nuts_cfg.time_chunk_size != prob.time_chunk_size:
        prob.time_chunk_size = nuts_cfg.time_chunk_size
    mcmc = run_nuts(prob, init_from_map(x_map, prob.nl), nuts_cfg, seed=sample)
    (out / "nuts").mkdir(parents=True, exist_ok=True)
    save_posterior(mcmc, out / "nuts" / "posterior.nc")
    meta.write(
        out / "nuts",
        seed=sample,
        chains=nuts_cfg.chains,
        warmup=nuts_cfg.warmup,
        samples=nuts_cfg.samples,
        step_size=nuts_cfg.step_size,
    )
    return mcmc
