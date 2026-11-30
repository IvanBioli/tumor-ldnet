"""Stages ``train-ldnet``, ``postprocess-ldnet`` and ``train-encoder``."""

from __future__ import annotations

import csv

import numpy as np

from ..data.normalization import denormalize_output, problem_dicts
from ..data.processed import load_split
from ..io import RunMeta, read_json, write_json
from ..models.encoder import EncoderModel
from ..models.ldnet import LDNet, spec_from_config
from ..paths import encoder_dir, ldnet_dir
from .error_model import fit_iid_interface_model
from .losses import batched_loss, make_loss, mse
from .optimizers import Trainer
from .train_encoder import (
    encoder_error_stats,
    encoder_time_idxs,
    prepare_encoder_data_2d,
    subsample_and_flatten,
    to_images,
    train_encoder_2d,
    train_encoder_3d_synthetic,
)


def load_ldnet(cfg) -> LDNet:
    return LDNet.load(ldnet_dir(cfg))


def load_encoder(cfg) -> EncoderModel:
    return EncoderModel.load(encoder_dir(cfg))


def load_error_model(cfg) -> dict:
    return read_json(ldnet_dir(cfg) / "errorstats.json")["iid_interface_model"]


# --------------------------------------------------------------------------- #
# LDNet
# --------------------------------------------------------------------------- #


def train_ldnet(cfg, limit=None) -> LDNet:
    meta = RunMeta("train-ldnet", cfg)
    out = ldnet_dir(cfg)
    tc = cfg.ldnet.train
    samples = None if limit is None else np.arange(limit)
    train = load_split(cfg, "train", samples=samples)
    valid = load_split(cfg, "valid", samples=samples)
    model = LDNet(spec_from_config(cfg))
    fwd = model.forward_fn(time_chunk_size=tc.rec_time_chunk, remat=tc.rec_remat)
    base = make_loss(tc.loss)
    dg, rg = model.dyn_graph, model.rec_graph

    def loss_train(p):
        return batched_loss(
            p, train, train["out_fields"], dg, rg, fwd, tc.batch_size, base_loss=base
        )

    def loss_valid(p):
        return batched_loss(
            p, valid, valid["out_fields"], dg, rg, fwd, tc.batch_size, base_loss=mse
        )

    trainer = Trainer(
        model.params,
        loss_train,
        loss_valid,
        out_dir=out,
        log_every=tc.log_every,
        save_every=tc.save_every,
    )
    steps = trainer.run_phases(tc.phases)
    model.params = trainer.params
    model.save(out)
    meta.write(
        out,
        phase_steps=steps,
        final_loss_train=float(loss_train(model.params)),
        final_loss_valid=float(loss_valid(model.params)),
    )
    return model


def forward_in_batches(model, ds, batch_size):
    from ..data.datasets import slice_sample

    outs = []
    for i in range(0, ds["num_samples"], batch_size):
        batch = slice_sample(ds, np.arange(i, min(i + batch_size, ds["num_samples"])))
        outs.append(np.array(model.forward(batch)))
    return np.concatenate(outs, axis=0)


def nrmse_per_sample(fom, rom):
    """Time mean of the per-time RMSE, divided by the sample's FOM range."""
    rng = fom.max(axis=(1, 2)) - fom.min(axis=(1, 2))
    return (np.sqrt(np.mean((rom - fom) ** 2, axis=2)) / rng[:, None]).mean(axis=1)


def postprocess_ldnet(cfg, limit=None) -> dict:
    """Test NRMSE, error-model fit on the validation split, latent trajectories."""
    meta = RunMeta("postprocess-ldnet", cfg)
    out = ldnet_dir(cfg)
    model = load_ldnet(cfg)
    prob, norm = problem_dicts(cfg.problem)
    grid = cfg.infer_grid
    bs = cfg.data.batch_size
    samples = None if limit is None else np.arange(limit)
    test = load_split(cfg, "test", grid=grid, samples=samples)
    rom = forward_in_batches(model, test, bs)
    fom_phys = np.array(denormalize_output(test["out_fields"], prob, norm))[..., 0]
    rom_phys = np.array(denormalize_output(rom, prob, norm))[..., 0]
    per_sample = nrmse_per_sample(fom_phys, rom_phys)
    nrmse = float(
        np.sqrt(np.mean((rom_phys - fom_phys) ** 2))
        / (np.max(fom_phys) - np.min(fom_phys))
    )
    with open(out / "test_nrmse.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test_index", "sim_id", "nrmse"])
        for i, v in enumerate(per_sample):
            w.writerow([i, int(test["sim_ids"][i]), repr(float(v))])
    valid = load_split(cfg, "valid", grid=grid, samples=samples)
    rom_valid = forward_in_batches(model, valid, bs)
    phi = np.array(valid["out_fields"])
    stats = fit_iid_interface_model(phi, phi - rom_valid)
    field = cfg.problem.output.name
    write_json(
        out / "errorstats.json",
        {
            "iid_interface_model": stats,
            f"nrmse_{field}": nrmse,
            "fit_split": "valid",
            "grid": grid,
        },
    )
    latents = {}
    for split in ("train", "valid", "test"):
        ds = load_split(cfg, split, grid=cfg.data.grid, samples=samples)
        latents[split] = model.latents(ds, batch_size=bs)
    np.savez(out / "latents.npz", **latents)
    summary = {
        "test_nrmse_global": nrmse,
        "test_nrmse_median": float(np.median(per_sample)),
        "test_nrmse_min": float(per_sample.min()),
        "test_nrmse_max": float(per_sample.max()),
    }
    write_json(out / "postprocess.json", summary)
    meta.write(out, filename="run_meta_postprocess.json", **summary)
    print(f"test NRMSE: global {nrmse:.4e}, median {summary['test_nrmse_median']:.4e}")
    return summary


# --------------------------------------------------------------------------- #
# Encoder
# --------------------------------------------------------------------------- #


def _stat_window(cfg, n_times):
    ts = cfg.encoder.time_samples
    if cfg.encoder.error_stats.snapshots == "all":
        return slice(0, n_times)
    return slice(ts.first, ts.last + 1)


def train_encoder(cfg, limit=None) -> EncoderModel:
    meta = RunMeta("train-encoder", cfg)
    out = encoder_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    model = load_ldnet(cfg)
    grid, dim = cfg.infer_grid, cfg.problem.spatial_dim
    nl = cfg.ldnet.latent_dim
    with np.load(ldnet_dir(cfg) / "latents.npz") as z:
        latents = {k: z[k] for k in z.files}
    samples = None if limit is None else np.arange(limit)
    if limit is not None:
        latents = {k: v[:limit] for k, v in latents.items()}
    enc = EncoderModel(cfg.encoder.arch, nl, grid)
    noise = tuple(cfg.encoder.noise_stds)
    ts = cfg.encoder.time_samples
    if cfg.encoder.synthetic is None:
        splits = {
            s: np.asarray(load_split(cfg, s, grid=grid, samples=samples)["out_fields"])
            for s in ("train", "valid", "test")
        }
        t_idx = encoder_time_idxs(ts)
        data = prepare_encoder_data_2d(
            (splits["train"], latents["train"]),
            (splits["valid"], latents["valid"]),
            (splits["test"], latents["test"]),
            grid,
            t_idx,
            noise,
        )
        tr, va = train_encoder_2d(
            enc,
            model.rec_graph,
            model.params["reconstruction"],
            data,
            grid,
            nl,
            cfg.encoder.train,
            noise,
        )
        valid_images = to_images(splits["valid"], grid, dim)
        stats_batch = 32
    else:
        synth = cfg.encoder.synthetic
        y_mean = latents["train"].reshape(-1, nl).mean(axis=0)
        y_std = latents["train"].reshape(-1, nl).std(axis=0)
        t_idx = encoder_time_idxs(ts)
        valid = load_split(cfg, "valid", grid=grid, samples=samples)
        valid_images = to_images(np.asarray(valid["out_fields"]), grid, dim)
        x_valid, y_valid = subsample_and_flatten(valid_images, latents["valid"], t_idx)
        data = {
            "Y_mean": y_mean,
            "Y_std": y_std,
            "X_valid": x_valid,
            "Y_valid": (y_valid - y_mean) / y_std,
        }
        x_fom = y_fom = None
        if synth.fom_frac > 0:
            train = load_split(
                cfg,
                "train",
                grid=grid,
                samples=samples,
                times=slice(ts.first, ts.last + 1),
            )
            x_fom = to_images(np.asarray(train["out_fields"]), grid, dim).reshape(
                -1, *((grid,) * dim), 1
            )
            y_fom = (
                latents["train"][:, ts.first : ts.last + 1].reshape(-1, nl) - y_mean
            ) / y_std
        init_all = load_split(
            cfg, synth.range_source, grid=grid, samples=samples, times=slice(0, 1)
        )["init_parameters"]
        init_lo = np.clip(init_all.min(axis=0) - synth.init_pad, -1.0, 1.0)
        init_hi = np.clip(init_all.max(axis=0) + synth.init_pad, -1.0, 1.0)
        tr, va = train_encoder_3d_synthetic(
            enc,
            model,
            data,
            cfg.encoder.train,
            synth,
            noise,
            ts.first,
            ts.last,
            init_lo,
            init_hi,
            X_fom_train=x_fom,
            Y_fom_train=y_fom,
        )
        stats_batch = 8
    win = _stat_window(cfg, valid_images.shape[1])
    enc.error_stats = encoder_error_stats(
        enc,
        valid_images[:, win],
        latents["valid"][:, win],
        tuple(cfg.encoder.error_stats.noise_levels),
        stats_batch,
    )
    enc.save(out)
    with open(out / "train_log.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "loss_train", "loss_valid"])
        for i, (a, b) in enumerate(zip(tr, va)):
            w.writerow([i + 1, repr(a), repr(b)])
    meta.write(out, best_valid_loss=float(min(va)))
    return enc
