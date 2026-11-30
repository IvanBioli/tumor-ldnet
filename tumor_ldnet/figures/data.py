"""Stage ``figure-data``: everything the figures show, computed once.

The renderers (``tumor-ldnet figures``) read only these files and the case
inference results (``omega<w>/case{A,B}/``), so the figures can be redrawn
from the released results without the datasets.

Files in ``<runs>/figure_data/``:

* ``forward_metrics_{train,test}.csv``: per sample NRMSE (whole trajectory,
  time mean, final time), Dice, CCC and e_TV (time mean, final time).
* ``comparison_{best,worst}.npz``: FOM and LDNet fields on the FOM grid at
  five times. In 2D the best and worst test samples are the lowest and highest
  ``1 - CCC`` at the final time (a round tumour and a lobed one). In 3D they
  are the lowest and highest whole-trajectory NRMSE.
* ``inversion_metrics.csv``: per aggregate MAP, Dice, CCC and e_TV at the
  final time and averaged over the unseen window.
* ``encoder_errors.npz``: encoder errors on the validation snapshots at
  noise 0.1 and the fitted mean and covariance (corner plot).
* ``case{A,B}_forward_volume.npz``: tumor volume of 500 posterior draws.
* ``case{A,B}_uncertainty.npz``: FOM, MAP and true-parameter surrogate
  fields and posterior quantile fields at five times after the observations.

3D (cut-away views, A6) instead of the 2D comparison and uncertainty files:

* ``comparison_{best,worst}_cutaway.npz``: FOM and LDNet volumes on the
  processed grid at five nominal days, for the best and worst test sample.
* ``case{A,B}_uncertainty_slices.npz``: slices of the FOM, the MAP surrogate
  and the posterior occupancy ``P(y > level)`` through the tumor, and radial
  profiles with the 5-95% band of 500 posterior draws, at
  ``figures.slice_idx``.
* ``case{A,B}_cutaway.npz``: FOM, MAP and occupancy volumes at the last of
  those times and the occupancy on the cut-away's fine grid.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.datasets import slice_sample
from ..data.normalization import denormalize_output, denormalize_params, problem_dicts
from ..data.processed import load_split
from ..inference.problem import window
from ..io import write_json
from ..metrics.fields import ccc, dice_from_binary, threshold_mask
from ..metrics.inversion import final_metrics, map_parameters, unseen_metrics
from ..metrics.tumor_volume import (
    FOMMesh,
    GridVolume,
    VolumeEvaluator,
    volume_rel_error,
    with_points,
)
from ..paths import figure_data_dir, target_dir
from ..training.stages import load_encoder, load_ldnet
from ..training.train_encoder import to_images

N_COLS = 5
N_PROPAGATE_CHUNK = 8
OCC_LO, OCC_HI = 0.05, 0.95


def _phys(fields, dicts):
    return np.asarray(denormalize_output(fields, *dicts))


def _forward_batches(cfg, ldnet, ds):
    """LDNet roll-out of a split, ``figures.batch_size`` samples at a time."""
    b, n = cfg.figures.batch_size, ds["num_samples"]
    return np.concatenate(
        [
            np.array(
                ldnet.forward(
                    slice_sample(ds, np.arange(i, min(i + b, n))),
                    time_chunk_size=cfg.figures.time_chunk_size,
                )
            )
            for i in range(0, n, b)
        ]
    )


# --------------------------------------------------------------------------- #
# Forward accuracy (boxplots, tables, best / worst)
# --------------------------------------------------------------------------- #


def _split_metrics(cfg, ldnet, ds, first, split, ve, dicts):
    """Per-sample metrics of a chunk of a split (``first``: global index of its first sample)."""
    thr = cfg.metrics.threshold
    rom = _phys(_forward_batches(cfg, ldnet, ds), dicts)[..., 0]
    fom = _phys(ds["out_fields"], dicts)[..., 0]
    n, nt = fom.shape[:2]
    rng = np.maximum(fom.max(axis=(1, 2)) - fom.min(axis=(1, 2)), 1e-10)
    nrmse = np.sqrt(np.mean((rom - fom) ** 2, axis=(1, 2))) / rng
    nrmse_t = np.sqrt(np.mean((rom - fom) ** 2, axis=2)) / rng[:, None]
    dice = np.zeros((n, nt))
    cc = np.zeros((n, nt))
    for s in range(n):
        for t in range(nt):
            dice[s, t] = dice_from_binary(
                threshold_mask(rom[s, t], thr), threshold_mask(fom[s, t], thr)
            )
            cc[s, t] = ccc(fom[s, t], rom[s, t])
    points = np.asarray(ds["points"])
    if ve.uses_fom_mesh:
        etv = np.zeros((n, nt))
        for s in range(n):
            ref = ve.reference(split, first + s, points, fom[s])
            pred = ldnet.forward(
                with_points(slice_sample(ds, np.array([s])), ref["points"]),
                time_chunk_size=cfg.figures.time_chunk_size,
            )
            etv[s] = volume_rel_error(
                ref["volume"], ve.volumes(ref, _phys(pred, dicts)[0, :, :, 0])
            )
    else:
        grid = GridVolume(points)
        etv = volume_rel_error(grid.volume(fom, thr), grid.volume(rom, thr))
    return pd.DataFrame(
        {
            "index": first + np.arange(n),
            "sim_id": ds["sim_ids"],
            "nrmse": nrmse,
            "nrmse_mean": nrmse_t.mean(axis=1),
            "nrmse_final": nrmse_t[:, -1],
            "dice_mean": dice.mean(axis=1),
            "dice_final": dice[:, -1],
            "ccc_mean": cc.mean(axis=1),
            "ccc_final": cc[:, -1],
            "etv_mean": etv.mean(axis=1),
            "etv_final": etv[:, -1],
        }
    )


def forward_metrics(cfg, splits=("train", "test"), limit=None):
    """Per-sample accuracy of the LDNet on the given splits.

    The split is read and evaluated ``figures.batch_size`` samples at a time,
    so memory does not grow with the split (the 3D train split is ~23 GB).
    """
    from ..data.processed import split_size

    ldnet = load_ldnet(cfg)
    dicts = problem_dicts(cfg.problem)
    ve = VolumeEvaluator(cfg)
    out = figure_data_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    b = cfg.figures.batch_size
    results = {}
    for split in splits:
        n = split_size(cfg, split, grid=cfg.infer_grid)
        n = n if limit is None else min(n, limit)
        parts = []
        for first in range(0, n, b):
            ds = load_split(
                cfg,
                split,
                grid=cfg.infer_grid,
                samples=np.arange(first, min(first + b, n)),
            )
            parts.append(_split_metrics(cfg, ldnet, ds, first, split, ve, dicts))
        df = pd.concat(parts, ignore_index=True)
        df.to_csv(
            out / f"forward_metrics_{split}.csv", index=False, float_format="%.17g"
        )
        results[split] = df
        if split == "test":
            if cfg.problem.spatial_dim == 2:
                # Final-time concordance, not domain NRMSE: NRMSE calls a large
                # round tumour the worst case because the error is a long interface
                # ring. 1 - CCC at the last frame ranks a round tumour best and the
                # most lobed tumour worst.
                comparison_fields(cfg, ldnet, 1.0 - df["ccc_final"].to_numpy(), dicts)
            else:
                comparison_volumes(cfg, ldnet, df["nrmse"].to_numpy(), dicts)
    return results


def _best_worst(nrmse):
    return (("best", int(np.argmin(nrmse))), ("worst", int(np.argmax(nrmse))))


def comparison_fields(cfg, ldnet, rank_error, dicts):
    """Best / worst test sample on the FOM grid (raw files) at five times.

    ``rank_error`` is lower-is-better. For 2D phase field this is ``1 - CCC``
    at the final time.
    """
    dt = ldnet.spec.dt
    mesh = FOMMesh(cfg)
    for tag, i in _best_worst(rank_error):
        ds = load_split(cfg, "test", grid=cfg.infer_grid, samples=[i])
        t_idx = np.rint(np.linspace(0, ds["num_times"] - 1, N_COLS)).astype(int)
        values, nodes = mesh.load("test", i)
        n = int(round(np.sqrt(nodes.shape[0])))
        sample = with_points(ds, nodes)
        rom = np.clip(_phys(ldnet.forward(sample), dicts)[0, :, :, 0], 0.0, 1.0)
        np.savez(
            figure_data_dir(cfg) / f"comparison_{tag}.npz",
            fom=values[t_idx].reshape(N_COLS, n, n),
            rom=rom[t_idx].reshape(N_COLS, n, n),
            times_days=t_idx * dt,
            sample=i,
            nrmse=rank_error[i],
        )


def _save_comparison_volume(cfg, tag, sample, fom, rom, nrmse, dt):
    """Write ``comparison_<tag>_cutaway.npz``; ``fom``/``rom``: (times, n^3) physical."""
    n = cfg.infer_grid
    nt = fom.shape[0]
    days = np.rint(np.linspace(0.0, (nt - 1) * dt, N_COLS)).astype(int)
    t_idx = np.clip(np.rint(days / dt).astype(int), 0, nt - 1)
    np.savez(
        figure_data_dir(cfg) / f"comparison_{tag}_cutaway.npz",
        fom=fom[t_idx].reshape(N_COLS, n, n, n),
        rom=rom[t_idx].reshape(N_COLS, n, n, n),
        times_days=days,
        t_idx=t_idx,
        sample=sample,
        nrmse=nrmse,
    )


def comparison_volumes(cfg, ldnet, nrmse, dicts):
    """3D best / worst test sample on the processed grid (cut-away figure).

    Columns at the nominal days ``rint(linspace(0, T, 5))``, each at the
    closest time step.
    """
    if cfg.figures.forward_view != "cutaway":
        raise ValueError("3D: only figures.forward_view = cutaway is implemented")
    for tag, i in _best_worst(nrmse):
        ds = load_split(cfg, "test", grid=cfg.infer_grid, samples=[i])
        fom = _phys(ds["out_fields"], dicts)[0, :, :, 0]
        rom = _phys(_forward_batches(cfg, ldnet, ds), dicts)[0, :, :, 0]
        _save_comparison_volume(cfg, tag, i, fom, rom, nrmse[i], ldnet.spec.dt)


# --------------------------------------------------------------------------- #
# Aggregate inversion accuracy
# --------------------------------------------------------------------------- #


def inversion_metrics(cfg, omega=None):
    ldnet = load_ldnet(cfg)
    dicts = problem_dicts(cfg.problem)
    ve = VolumeEvaluator(cfg)
    thr = cfg.metrics.threshold
    df = pd.read_csv(target_dir(cfg, "aggregate", omega) / "map_results.csv")
    obs = list(cfg.inversion.aggregate.obs_idx)
    cache, rows = {}, []
    for _, row in df.iterrows():
        s = int(row["sample_idx"])
        if s not in cache:
            cache[s] = load_split(cfg, "test", grid=cfg.infer_grid, samples=[s])
        tc = cfg.figures.time_chunk_size
        fm = final_metrics(ldnet, cache[s], s, row, obs[0], dicts, thr, ve, tc)
        um = unseen_metrics(ldnet, cache[s], s, row, obs, dicts, thr, ve, tc)
        rows.append(
            {
                "sample_idx": s,
                "noise_std": float(row["noise_std"]),
                **fm,
                "dice_unseen_mean": float(np.mean(um["dice"])),
                "ccc_unseen_mean": float(np.mean(um["ccc"])),
                "volume_rel_error_unseen_mean": float(np.mean(um["etv"])),
            }
        )
    out = pd.DataFrame(rows)
    figure_data_dir(cfg).mkdir(parents=True, exist_ok=True)
    out.to_csv(
        figure_data_dir(cfg) / "inversion_metrics.csv",
        index=False,
        float_format="%.17g",
    )
    return out


# --------------------------------------------------------------------------- #
# Encoder errors (corner plot)
# --------------------------------------------------------------------------- #


def encoder_errors(cfg, sigma=0.1, limit=None):
    import jax.numpy as jnp

    ldnet = load_ldnet(cfg)
    enc = load_encoder(cfg)
    samples = None if limit is None else np.arange(limit)
    valid = load_split(cfg, "valid", grid=cfg.infer_grid, samples=samples)
    lat = ldnet.latents(valid, batch_size=cfg.data.batch_size)
    ts = cfg.encoder.time_samples
    win = (
        slice(0, lat.shape[1])
        if cfg.encoder.error_stats.snapshots == "all"
        else slice(ts.first, ts.last + 1)
    )
    images = to_images(
        np.asarray(valid["out_fields"]), cfg.infer_grid, cfg.problem.spatial_dim
    )[:, win]
    x = images.reshape(-1, *images.shape[2:]).copy()
    x = x + np.random.RandomState(seed=int(sigma * 1000)).normal(0, sigma, size=x.shape)
    module = enc.module()
    y_std, y_mean = np.array(enc.y_std), np.array(enc.y_mean)
    enc_all = np.concatenate(
        [
            np.array(module(jnp.array(x[i : i + 64]))) * y_std + y_mean
            for i in range(0, x.shape[0], 64)
        ]
    )
    errors = lat[:, win].reshape(-1, lat.shape[-1]) - enc_all
    stats = enc.error_stats[sigma]
    np.savez(
        figure_data_dir(cfg) / "encoder_errors.npz",
        errors=errors,
        mu=np.asarray(stats["mu"]),
        cov=np.asarray(stats["cov"]),
        sigma=sigma,
    )


# --------------------------------------------------------------------------- #
# Case studies: propagation of the posterior
# --------------------------------------------------------------------------- #


def _posterior(cfg, target, nl, n_par, omega=None):
    import arviz as az

    trace = az.from_netcdf(target_dir(cfg, target, omega) / "nuts" / "posterior.nc")
    inp = np.asarray(trace.posterior["inp_parameters"].values).reshape(-1, n_par)
    s0 = np.asarray(trace.posterior["s0"].values).reshape(-1, nl)
    return inp, s0


def _case_obs(cfg, target):
    return list(cfg.inversion.cases.A if target == "caseA" else cfg.inversion.cases.B)


def forward_volume(cfg, target, omega=None, n_fwd=None, pad_cells=10):
    """Tumor volume (mm^d) of posterior draws (``default_rng(42)``) over time."""
    import jax.numpy as jnp

    ldnet = load_ldnet(cfg)
    dicts = problem_dicts(cfg.problem)
    n_fwd = n_fwd or cfg.figures.n_propagate
    sample_idx = cfg.inversion.cases.sample
    obs = _case_obs(cfg, target)
    start = obs[0]
    ve = VolumeEvaluator(cfg)
    to_mm = ve.normalised_to_physical(cfg.figures.length_to_mm)
    full = load_split(cfg, "test", grid=cfg.infer_grid, samples=[sample_idx])
    inp, s0 = _posterior(cfg, target, ldnet.spec.latent_dim, ldnet.spec.n_params, omega)
    truth = _phys(full["out_fields"], dicts)[0, :, :, 0]
    ref = ve.reference(
        "test",
        sample_idx,
        np.asarray(full["points_full"])[0, 0],
        truth,
        pad_cells=pad_cells,
    )
    sfrom = with_points(window(full, start), ref["points"])
    pts = jnp.asarray(sfrom["points_full"])
    init_p = jnp.asarray(sfrom["init_parameters"])
    n_times = int(sfrom["num_times"])
    rng = np.random.default_rng(42)
    n_take = min(n_fwd, inp.shape[0])
    idx = rng.choice(inp.shape[0], size=n_take, replace=False)
    chunk = max(
        1,
        cfg.figures.propagate_chunk
        * np.asarray(full["points_full"]).shape[2]
        // len(ref["points"]),
    )
    volumes = np.empty((n_take, n_times))
    for c0 in range(0, n_take, chunk):
        c1 = min(c0 + chunk, n_take)
        sel, b = idx[c0:c1], c1 - c0
        ds = {
            "inp_parameters": jnp.asarray(inp[sel]),
            "init_parameters": jnp.repeat(init_p, b, axis=0),
            "points_full": jnp.repeat(pts, b, axis=0),
            "num_samples": b,
            "num_times": n_times,
        }
        pred = ldnet.forward(
            ds, s0=jnp.asarray(s0[sel]), time_chunk_size=cfg.figures.time_chunk_size
        )
        volumes[c0:c1] = ve.volumes(ref, _phys(np.asarray(pred), dicts)[..., 0]) * to_mm
    true_volume = ref["volume"][start:] * to_mm
    t_days = np.arange(start, start + n_times) * ldnet.spec.dt
    q05, q95 = np.percentile(volumes, 5, axis=0), np.percentile(volumes, 95, axis=0)
    true_phys = denormalize_params(np.asarray(full["inp_parameters"]), *dicts).ravel()
    meta = {
        "sample_idx": sample_idx,
        "obs_idx": obs,
        "n_propagated": n_take,
        "truth_inside_90": float(np.mean((true_volume >= q05) & (true_volume <= q95))),
        "ci90_width_final": float(q95[-1] - q05[-1]),
        "median_final": float(np.median(volumes, axis=0)[-1]),
        "truth_final": float(true_volume[-1]),
        "true_params": true_phys.tolist(),
        "volume_grid": ve.mode,
    }
    np.savez(
        figure_data_dir(cfg) / f"{target}_forward_volume.npz",
        volumes=volumes,
        true_volume=true_volume,
        t_days=t_days,
        obs_days=np.asarray(obs) * ldnet.spec.dt,
    )
    write_json(figure_data_dir(cfg) / f"{target}_forward_volume.json", meta)
    return meta


def plot_time_indices(cfg):
    t0 = max(max(cfg.inversion.cases.A), max(cfg.inversion.cases.B)) + 1
    return np.rint(np.linspace(t0, cfg.data.n_times - 1, N_COLS)).astype(int)


def uncertainty_fields(cfg, target, omega=None, n_fwd=None):
    """2D: FOM, MAP and true-parameter surrogate panels and posterior quantiles."""
    import jax.numpy as jnp

    ldnet = load_ldnet(cfg)
    dicts = problem_dicts(cfg.problem)
    n_fwd = n_fwd or cfg.figures.n_propagate
    sample_idx = cfg.inversion.cases.sample
    obs = _case_obs(cfg, target)
    start = obs[0]
    t_abs = plot_time_indices(cfg)
    full = load_split(cfg, "test", grid=cfg.infer_grid, samples=[sample_idx])
    pts = np.asarray(full["points_full"][0, 0])
    n = int(np.sqrt(pts.shape[0]))
    X, Y = pts[:, 0].reshape(n, n), pts[:, 1].reshape(n, n)
    fom = _phys(full["out_fields"], dicts)[0, :, :, 0]
    row = pd.read_csv(target_dir(cfg, target, omega) / "map_results.csv").iloc[0]
    inp_map, s0_map = map_parameters(row, dicts, ldnet.spec.latent_dim)
    sfrom = window(full, start)
    ds = dict(sfrom, inp_parameters=inp_map)
    map_pred = _phys(ldnet.forward(ds, s0=s0_map), dicts)[0, :, :, 0]
    true_pred = _phys(ldnet.forward(full), dicts)[0, :, :, 0]
    inp, s0 = _posterior(cfg, target, ldnet.spec.latent_dim, ldnet.spec.n_params, omega)
    rng = np.random.default_rng(0)
    n_take = min(n_fwd, inp.shape[0])
    idx = rng.choice(inp.shape[0], size=n_take, replace=False)
    t_rel = t_abs - start
    fields = np.empty((n_take, len(t_abs), n, n))
    pts_j, init_j = jnp.asarray(sfrom["points_full"]), jnp.asarray(
        sfrom["init_parameters"]
    )
    chunk = cfg.figures.propagate_chunk
    for c0 in range(0, n_take, chunk):
        c1 = min(c0 + chunk, n_take)
        sel, b = idx[c0:c1], c1 - c0
        bds = {
            "inp_parameters": jnp.asarray(inp[sel]),
            "init_parameters": jnp.repeat(init_j, b, axis=0),
            "points_full": jnp.repeat(pts_j, b, axis=0),
            "num_samples": b,
            "num_times": int(sfrom["num_times"]),
        }
        pred = _phys(np.asarray(ldnet.forward(bds, s0=jnp.asarray(s0[sel]))), dicts)
        for j, tr in enumerate(t_rel):
            fields[c0:c1, j] = pred[:, tr, :, 0].reshape(b, n, n)
    np.savez(
        figure_data_dir(cfg) / f"{target}_uncertainty.npz",
        X=X,
        Y=Y,
        t_abs=t_abs,
        t_days=t_abs * ldnet.spec.dt,
        obs=np.asarray(obs),
        fom=np.stack([fom[t].reshape(n, n) for t in t_abs]),
        map=np.stack([map_pred[t - start].reshape(n, n) for t in t_abs]),
        true_surrogate=np.stack([true_pred[t].reshape(n, n) for t in t_abs]),
        q_lo=np.quantile(fields, 1.0 - OCC_HI, axis=0),
        q_hi=np.quantile(fields, 1.0 - OCC_LO, axis=0),
        q_med=np.quantile(fields, 0.5, axis=0),
        n_propagated=n_take,
    )


def slice_time_indices(cfg):
    """Time indices of the 3D slice figure (default: 4 after the last observation)."""
    if cfg.figures.slice_idx:
        return np.asarray(cfg.figures.slice_idx, dtype=int)
    t0 = max(max(cfg.inversion.cases.A), max(cfg.inversion.cases.B)) + 1
    return np.linspace(t0, cfg.data.n_times - 1, 4, dtype=int)


def uncertainty_volumes(cfg, target, omega=None, n_fwd=None):
    """3D: slices, radial profiles and cut-away volumes at ``figures.slice_idx``.

    FOM and MAP surrogate on the processed grid, and ``n_propagate`` posterior
    draws (``default_rng(0)``, as in 2D) propagated from the first
    observation. The draws are reduced chunk by chunk (occupancy counts,
    radial profiles); only the last-time draws are kept (float32), for the
    occupancy on the cut-away's fine grid.
    """
    import jax.numpy as jnp

    from . import render3d as r3
    from . import uncertainty3d as u3

    ldnet = load_ldnet(cfg)
    dicts = problem_dicts(cfg.problem)
    n_fwd = n_fwd or cfg.figures.n_propagate
    level = cfg.figures.interface_level
    obs = _case_obs(cfg, target)
    start = obs[0]
    t_abs = slice_time_indices(cfg)
    t_rel = tuple(int(t - start) for t in t_abs)
    n = cfg.infer_grid
    origin, spacing = r3.grid_geometry(cfg.problem.domain, n)
    tc = cfg.figures.time_chunk_size
    full = load_split(cfg, "test", grid=n, samples=[cfg.inversion.cases.sample])
    fom = _phys(full["out_fields"], dicts)[0, :, :, 0][t_abs]
    row = pd.read_csv(target_dir(cfg, target, omega) / "map_results.csv").iloc[0]
    inp_map, s0_map = map_parameters(row, dicts, ldnet.spec.latent_dim)
    sfrom = window(full, start)
    ds = dict(sfrom, inp_parameters=inp_map, reconstruct_time_idxs=t_rel)
    rom = _phys(ldnet.forward(ds, s0=s0_map, time_chunk_size=tc), dicts)
    rom = rom[0, :, :, 0][list(t_rel)]
    fom_v = [r3.volume_from_flat(f, n) for f in fom]
    rom_v = [r3.volume_from_flat(f, n) for f in rom]

    inp, s0 = _posterior(cfg, target, ldnet.spec.latent_dim, ldnet.spec.n_params, omega)
    rng = np.random.default_rng(0)
    n_take = min(n_fwd, inp.shape[0])
    idx = rng.choice(inp.shape[0], size=n_take, replace=False)
    summary = u3.EnsembleSummary(fom_v, level, origin, spacing, n_take)
    pts = jnp.asarray(sfrom["points_full"])
    init_p = jnp.asarray(sfrom["init_parameters"])
    chunk = cfg.figures.propagate_chunk
    for c0 in range(0, n_take, chunk):
        c1 = min(c0 + chunk, n_take)
        sel, b = idx[c0:c1], c1 - c0
        bds = {
            "inp_parameters": jnp.asarray(inp[sel]),
            "init_parameters": jnp.repeat(init_p, b, axis=0),
            "points_full": jnp.repeat(pts, b, axis=0),
            "num_samples": b,
            "num_times": int(sfrom["num_times"]),
            "reconstruct_time_idxs": t_rel,
        }
        pred = ldnet.forward(bds, s0=jnp.asarray(s0[sel]), time_chunk_size=tc)
        summary.add(_phys(np.asarray(pred), dicts)[..., 0][:, list(t_rel)])
    _save_uncertainty_3d(cfg, target, t_abs, ldnet.spec.dt, obs, fom_v, rom_v, summary)


def _save_uncertainty_3d(cfg, target, t_abs, dt, obs, fom, rom, summary):
    """Write ``{target}_uncertainty_slices.npz`` and ``{target}_cutaway.npz``."""
    from . import render3d as r3
    from . import uncertainty3d as u3

    level = cfg.figures.interface_level
    origin, spacing = r3.grid_geometry(cfg.problem.domain, fom[0].shape[0])
    panels = u3.case_panels(fom, rom, summary, level, origin, spacing)
    np.savez(
        figure_data_dir(cfg) / f"{target}_uncertainty_slices.npz",
        t_abs=np.asarray(t_abs),
        t_days=np.asarray(t_abs) * dt,
        obs=np.asarray(obs),
        last_obs_day=max(obs) * dt,
        n_propagated=summary.count,
        **panels,
    )
    occ = summary.occupancy()[-1]
    sl, i0, i1 = r3.cutaway_crop(fom[-1], rom[-1], occ, level, OCC_LO)
    occ_fine = r3.upsample_occupancy(
        occ, sl, r3.CUTAWAY_UPSAMPLE, level, summary.last_draws()
    )
    np.savez(
        figure_data_dir(cfg) / f"{target}_cutaway.npz",
        fom=fom[-1].astype(np.float32),
        map=rom[-1].astype(np.float32),
        occ=occ,
        occ_fine=occ_fine,
        crop_lo=i0,
        crop_hi=i1,
        upsample=r3.CUTAWAY_UPSAMPLE,
        t_abs=int(t_abs[-1]),
        t_days=float(t_abs[-1]) * dt,
    )


def run_figure_data(cfg, only=None, limit=None):
    figure_data_dir(cfg).mkdir(parents=True, exist_ok=True)
    steps = {
        "forward": lambda: forward_metrics(cfg, limit=limit),
        "inversion": lambda: inversion_metrics(cfg),
        "encoder": lambda: encoder_errors(cfg, limit=limit),
        "forward_volume": lambda: [forward_volume(cfg, t) for t in ("caseA", "caseB")],
        "uncertainty": lambda: [uncertainty_fields(cfg, t) for t in ("caseA", "caseB")],
    }
    if cfg.problem.spatial_dim == 3:
        steps["uncertainty"] = lambda: [
            uncertainty_volumes(cfg, t) for t in ("caseA", "caseB")
        ]
    for name, fn in steps.items():
        if only is None or name in only:
            print(f"figure data: {name}", flush=True)
            fn()
