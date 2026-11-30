"""Encoder training and encoder error statistics.

Training targets are the LDNet latent states (standardized with the training
mean and std). The loss is ``weight_latent * MSE(latent) + weight_rec *
MSE(g(E(x)) - x)``, where ``g`` is the frozen LDNet reconstruction network
evaluated on the encoder grid. Optimizer: AdamW with a warm-up cosine
schedule; the parameters with the lowest validation loss are kept.

* **2D** (``train_encoder_2d``): a fixed training set of FOM snapshots plus
  noisy copies (``augment_with_noise``); at every step one noise level is
  drawn and Gaussian noise of that level is added to the whole batch.
* **3D** (``train_encoder_3d_synthetic``): every batch is generated on the fly
  by sampling parameters and initial conditions, rolling out the frozen
  LDNet dynamics and reconstructing the field; a fraction ``fom_frac`` of each
  batch is replaced by real FOM snapshots.

The random choices of the noise level (and of the FOM snapshots) per step
come from ``numpy.random.RandomState(seed)``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx


def encoder_time_idxs(ts) -> np.ndarray:
    """Snapshot indices ``linspace(first, last, n)`` rounded down."""
    return np.linspace(ts.first, ts.last, ts.n, dtype=int)


def subsample_and_flatten(out_fields, latent_states, time_idxs):
    of = out_fields[:, time_idxs]
    ls = latent_states[:, time_idxs]
    n, t = of.shape[0], of.shape[1]
    return of.reshape(n * t, *of.shape[2:]), ls.reshape(n * t, ls.shape[-1])


def augment_with_noise(X, Y, noise_stds):
    """Original data plus one noisy copy per level (fixed seed per level)."""
    X_np, Y_np = np.asarray(X), np.asarray(Y)
    xs, ys = [X_np], [Y_np]
    for std in noise_stds:
        rng = np.random.default_rng(seed=int(std * 1000))
        xs.append(X_np + rng.standard_normal(X_np.shape).astype(X_np.dtype) * std)
        ys.append(Y_np)
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def to_images(out_fields, grid, dim):
    """(n, t, n_points, 1) -> (n, t, grid, grid[, grid], 1)."""
    return out_fields.reshape(*out_fields.shape[:2], *((grid,) * dim), -1)


def prepare_encoder_data_2d(train, valid, test, grid, time_idxs, noise_stds):
    """Training arrays for the 2D encoder.

    ``train``/``valid``/``test`` are ``(out_fields, latent_states)`` pairs.
    """
    out = {}
    for name, (of, ls) in (("train", train), ("valid", valid), ("test", test)):
        X, Y = subsample_and_flatten(to_images(of, grid, 2), ls, time_idxs)
        out[name] = [X, Y]
    out["train"] = list(augment_with_noise(*out["train"], noise_stds=noise_stds))
    y_mean = out["train"][1].mean(axis=0)
    y_std = out["train"][1].std(axis=0)
    data = {"Y_mean": y_mean, "Y_std": y_std, "time_idxs_sub": time_idxs}
    for name in ("train", "valid", "test"):
        data[f"X_{name}"] = out[name][0]
        data[f"Y_{name}"] = (out[name][1] - y_mean) / y_std
    return data


def _grid_points(grid, dim):
    g = np.linspace(-1, 1, grid)
    if dim == 2:
        gx, gy = np.meshgrid(g, g)
        return jnp.array(np.stack([gx.ravel(), gy.ravel()], axis=-1))
    gx, gy, gz = np.meshgrid(g, g, g, indexing="ij")
    return jnp.asarray(np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1))


def train_encoder_2d(
    enc, rec_graph, rec_params, data, grid, num_latent_states, train_cfg, noise_stds
):
    """Train a 2D ``EncoderModel`` in place; returns (train, valid) loss curves."""
    X_train, Y_train = data["X_train"], data["Y_train"]
    y_mean, y_std = jnp.array(data["Y_mean"]), jnp.array(data["Y_std"])
    spatial_points = _grid_points(grid, 2)
    enc_graph, enc_params, enc_rest = enc.graph, enc.params, enc.rest
    batch_size, num_epochs = train_cfg.batch_size, train_cfg.epochs
    w_lat, w_rec = train_cfg.weight_latent, train_cfg.weight_rec
    n_train = X_train.shape[0]
    steps_per_epoch = n_train // batch_size
    total_steps = num_epochs * steps_per_epoch
    warmup = steps_per_epoch * (
        len(noise_stds) if train_cfg.warmup == "per_noise_copy" else 1
    )
    if total_steps <= warmup:
        raise ValueError(
            f"encoder.train: {num_epochs} epochs of {steps_per_epoch} steps do not exceed "
            f"the {warmup} warm-up steps (warmup: {train_cfg.warmup}); train for more epochs"
        )
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=train_cfg.lr_init,
        peak_value=train_cfg.lr_peak,
        warmup_steps=warmup,
        decay_steps=total_steps,
        end_value=train_cfg.lr_end,
    )
    optimizer = optax.adamw(learning_rate=schedule, weight_decay=train_cfg.weight_decay)
    opt_state = optimizer.init(enc_params)

    def reconstruct(pred_std):
        pred = pred_std * y_std + y_mean
        bs, n_pts = pred.shape[0], spatial_points.shape[0]
        states = jnp.broadcast_to(pred[:, None, :], (bs, n_pts, num_latent_states))
        pts = jnp.broadcast_to(spatial_points[None, :, :], (bs, n_pts, 2))
        out = nnx.merge(rec_graph, rec_params)(jnp.concatenate([states, pts], axis=-1))
        return out.reshape(bs, grid, grid, 1)

    def loss_of(params, x, y):
        pred_std = nnx.merge(enc_graph, params, enc_rest)(x)
        latent_loss = jnp.mean((pred_std - y) ** 2)
        rec_loss = jnp.mean((reconstruct(pred_std) - x) ** 2)
        return w_lat * latent_loss + w_rec * rec_loss

    @jax.jit
    def train_step(params, opt_state, x_batch, y_batch, noise_key, noise_std):
        def loss_fn(params):
            x_noisy = x_batch + jax.random.normal(noise_key, x_batch.shape) * noise_std
            return loss_of(params, x_noisy, y_batch)

        loss_val, grads = jax.value_and_grad(loss_fn)(params)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss_val

    eval_batch = jax.jit(loss_of)

    def eval_loss(params, x, y):
        total, n_batches = 0.0, 0
        for i in range(0, x.shape[0], batch_size):
            total += float(
                eval_batch(params, x[i : i + batch_size], y[i : i + batch_size])
            )
            n_batches += 1
        return total / n_batches

    X_train_j, Y_train_j = jnp.array(X_train), jnp.array(Y_train)
    X_valid_j, Y_valid_j = jnp.array(data["X_valid"]), jnp.array(data["Y_valid"])
    rng = np.random.RandomState(train_cfg.seed)
    key = jax.random.PRNGKey(train_cfg.shuffle_seed)
    best, best_params, train_losses, valid_losses = float("inf"), None, [], []
    for epoch in range(num_epochs):
        key, shuffle_key = jax.random.split(key)
        perm = jax.random.permutation(shuffle_key, n_train)
        Xs, Ys = X_train_j[perm], Y_train_j[perm]
        epoch_loss = 0.0
        for step in range(steps_per_epoch):
            key, noise_key = jax.random.split(key)
            noise_std = jnp.array(noise_stds[rng.randint(len(noise_stds))])
            s = step * batch_size
            enc_params, opt_state, batch_loss = train_step(
                enc_params,
                opt_state,
                Xs[s : s + batch_size],
                Ys[s : s + batch_size],
                noise_key,
                noise_std,
            )
            epoch_loss += float(batch_loss)
        epoch_loss /= steps_per_epoch
        val = float(eval_loss(enc_params, X_valid_j, Y_valid_j))
        train_losses.append(epoch_loss)
        valid_losses.append(val)
        if val < best:
            best = val
            best_params = jax.tree.map(lambda x: x.copy(), enc_params)
        print(
            f"  encoder epoch {epoch + 1:4d}/{num_epochs}  train {epoch_loss:.3e}  valid {val:.3e}",
            flush=True,
        )
    enc.params = best_params
    enc.y_mean, enc.y_std = np.asarray(data["Y_mean"]), np.asarray(data["Y_std"])
    return train_losses, valid_losses


def train_encoder_3d_synthetic(
    enc,
    ldnet,
    data,
    train_cfg,
    synth_cfg,
    noise_stds,
    t_min,
    t_max,
    init_lo,
    init_hi,
    X_fom_train=None,
    Y_fom_train=None,
):
    """Train a 3D ``EncoderModel`` on LDNet reconstructions generated on the fly.

    ``data`` holds ``Y_mean``, ``Y_std`` and the FOM validation arrays
    ``X_valid``, ``Y_valid`` (standardized). Returns the loss curves.
    """
    grid = enc.grid
    nl = ldnet.spec.latent_dim
    n_par = ldnet.spec.n_params
    n_init = len(init_lo)
    batch_size, num_epochs = train_cfg.batch_size, train_cfg.epochs
    steps_per_epoch = synth_cfg.steps_per_epoch
    y_mean, y_std = jnp.asarray(data["Y_mean"]), jnp.asarray(data["Y_std"])
    inp_lo, inp_hi = jnp.asarray(-np.ones(n_par)), jnp.asarray(np.ones(n_par))
    init_lo, init_hi = jnp.asarray(init_lo), jnp.asarray(init_hi)
    t_lo, t_hi_excl = int(t_min), int(t_max) + 1
    fom_frac = float(synth_cfg.fom_frac)
    use_fom = (
        fom_frac > 0.0
        and X_fom_train is not None
        and int(np.asarray(X_fom_train).shape[0]) > 0
    )
    n_fom = max(0, min(batch_size, int(round(fom_frac * batch_size)))) if use_fom else 0
    use_fom = n_fom > 0
    if use_fom:
        X_fom_np, Y_fom_np = np.asarray(X_fom_train), np.asarray(Y_fom_train)
        n_pool = int(X_fom_np.shape[0])
    grid_pts = _grid_points(grid, 3)
    dyn_graph, rec_graph = ldnet.dyn_graph, ldnet.rec_graph
    dyn_params, rec_params = nnx.State(ldnet.params["dynamics"]), nnx.State(
        ldnet.params["reconstruction"]
    )
    evolve = ldnet.evolve
    enc_graph, enc_params, enc_rest = enc.graph, enc.params, enc.rest

    total_steps = num_epochs * steps_per_epoch
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=train_cfg.lr_init,
        peak_value=train_cfg.lr_peak,
        warmup_steps=steps_per_epoch,
        decay_steps=total_steps,
        end_value=train_cfg.lr_end,
    )
    optimizer = optax.adamw(learning_rate=schedule, weight_decay=train_cfg.weight_decay)
    opt_state = optimizer.init(enc_params)

    def reconstruct(states):
        b, n = states.shape[0], grid_pts.shape[0]
        s = jnp.broadcast_to(states[:, None, :], (b, n, nl))
        g = jnp.broadcast_to(grid_pts[None, :, :], (b, n, grid_pts.shape[-1]))
        out = nnx.merge(rec_graph, rec_params)(jnp.concatenate([s, g], axis=-1))
        return out.reshape(b, grid, grid, grid, -1)

    def generate_batch(gen_key):
        k_inp, k_init, k_t = jax.random.split(gen_key, 3)
        inp_p = (
            jax.random.uniform(k_inp, (batch_size, n_par)) * (inp_hi - inp_lo) + inp_lo
        )
        init_p = (
            jax.random.uniform(k_init, (batch_size, n_init)) * (init_hi - init_lo)
            + init_lo
        )
        states = evolve(
            nnx.merge(dyn_graph, dyn_params),
            inp_p,
            batch_size,
            t_hi_excl,
            s0=None,
            init_parameters=init_p,
        )
        t_idx = jax.random.randint(k_t, (batch_size,), t_lo, t_hi_excl)
        s_true = states[jnp.arange(batch_size), t_idx]
        yhat = reconstruct(s_true)
        return jax.lax.stop_gradient(yhat), jax.lax.stop_gradient(
            (s_true - y_mean) / y_std
        )

    @jax.jit
    def train_step(params, opt_state, key, noise_std, x_fom, y_fom):
        gen_key, noise_key, drop_key = jax.random.split(key, 3)
        yhat, s_std = generate_batch(gen_key)
        if use_fom:
            yhat = jnp.concatenate([x_fom, yhat[n_fom:]], axis=0)
            s_std = jnp.concatenate([y_fom, s_std[n_fom:]], axis=0)

        def loss_fn(params):
            x_noisy = yhat + jax.random.normal(noise_key, yhat.shape) * noise_std
            pred_std = nnx.merge(enc_graph, params, enc_rest)(
                x_noisy, deterministic=False, dropout_key=drop_key
            )
            latent_loss = jnp.mean((pred_std - s_std) ** 2)
            rec_loss = jnp.mean((reconstruct(pred_std * y_std + y_mean) - x_noisy) ** 2)
            return (
                train_cfg.weight_latent * latent_loss + train_cfg.weight_rec * rec_loss
            )

        loss_val, grads = jax.value_and_grad(loss_fn)(params)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss_val

    @jax.jit
    def eval_batch(params, x, y):
        pred_std = nnx.merge(enc_graph, params, enc_rest)(x, deterministic=True)
        latent_loss = jnp.mean((pred_std - y) ** 2)
        rec_loss = jnp.mean((reconstruct(pred_std * y_std + y_mean) - x) ** 2)
        return train_cfg.weight_latent * latent_loss + train_cfg.weight_rec * rec_loss

    def eval_loss(params, x_np, y_np):
        total, n_batches = 0.0, 0
        for i in range(0, x_np.shape[0], batch_size):
            total += float(
                eval_batch(
                    params,
                    jnp.asarray(x_np[i : i + batch_size]),
                    jnp.asarray(y_np[i : i + batch_size]),
                )
            )
            n_batches += 1
        return total / n_batches

    empty_x = jnp.zeros((0, grid, grid, grid, 1), dtype=grid_pts.dtype)
    empty_y = jnp.zeros((0, nl), dtype=grid_pts.dtype)
    rng = np.random.RandomState(train_cfg.seed)
    key = jax.random.PRNGKey(train_cfg.shuffle_seed)
    best, best_params, train_losses, valid_losses = float("inf"), None, [], []
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for _ in range(steps_per_epoch):
            key, step_key = jax.random.split(key)
            noise_std = jnp.asarray(
                noise_stds[rng.randint(len(noise_stds))], dtype=grid_pts.dtype
            )
            if use_fom:
                idx = rng.randint(0, n_pool, size=n_fom)
                x_fom, y_fom = jnp.asarray(X_fom_np[idx]), jnp.asarray(Y_fom_np[idx])
            else:
                x_fom, y_fom = empty_x, empty_y
            enc_params, opt_state, batch_loss = train_step(
                enc_params, opt_state, step_key, noise_std, x_fom, y_fom
            )
            epoch_loss += float(batch_loss)
        epoch_loss /= steps_per_epoch
        val = float(eval_loss(enc_params, data["X_valid"], data["Y_valid"]))
        train_losses.append(epoch_loss)
        valid_losses.append(val)
        if val < best:
            best = val
            best_params = jax.tree.map(lambda x: x.copy(), enc_params)
        print(
            f"  encoder epoch {epoch + 1:4d}/{num_epochs}  train {epoch_loss:.3e}  valid {val:.3e}",
            flush=True,
        )
    enc.params = best_params
    enc.y_mean, enc.y_std = np.asarray(data["Y_mean"]), np.asarray(data["Y_std"])
    return train_losses, valid_losses


def encoder_error_stats(enc, images, latents, noise_levels, batch_size):
    """Mean, std and covariance of ``latent - E(field + noise)`` per noise level.

    ``images`` (n_samples, n_times, *grid, 1) and ``latents`` (n_samples,
    n_times, n_latent) are paired snapshots (validation split). The noise of
    level ``sigma`` comes from ``RandomState(int(1000 * sigma))``.
    """
    nl = latents.shape[-1]
    lat = latents.reshape(-1, nl)
    module = enc.module()
    y_std, y_mean = np.array(enc.y_std), np.array(enc.y_mean)
    stats = {}
    for level in noise_levels:
        x = images.reshape(-1, *images.shape[2:]).copy()
        if level > 0:
            x = x + np.random.RandomState(seed=int(level * 1000)).normal(
                0, level, size=x.shape
            )
        enc_all = np.concatenate(
            [
                np.array(module(jnp.array(x[i : i + batch_size]))) * y_std + y_mean
                for i in range(0, x.shape[0], batch_size)
            ],
            axis=0,
        )
        err = lat - enc_all
        stats[level] = {
            "mu": np.mean(err, axis=0),
            "sigma": np.std(err, axis=0),
            "cov": np.cov(err, rowvar=False),
        }
    return stats
