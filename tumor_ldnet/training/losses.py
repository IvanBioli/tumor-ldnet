"""LDNet training losses with mini-batch gradient accumulation.

``batched_loss`` evaluates a loss on a whole dataset in chunks of
``batch_size`` samples (bounded memory) and accumulates the gradient chunk by
chunk through a ``jax.custom_vjp``; the result equals the full-batch mean of
the per-chunk losses.

Pointwise losses (fields normalized to [-1, 1]):

* ``mse``: plain mean squared error.
* ``interface_mse`` (3D FKPP): a volume-balanced MSE (foreground and
  background errors normalized by their own soft volumes) plus ``gamma``
  times an MSE weighted by ``exp(-u^2 / (2 delta^2))``, which concentrates
  on the tumor interface ``u = 0``.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp


def mse(u_pred, u_true, range=1.0):
    return jnp.mean((u_pred - u_true) ** 2) / (range**2)


def volume_balanced_mse(beta=0.5, eps=1e-6):
    def _loss(u_pred, u_true, range=1.0):
        sq_err = (u_pred - u_true) ** 2 / (range**2)
        fg = jnp.clip((u_true + 1.0) / 2.0, 0.0, 1.0)
        bg = 1.0 - fg
        fg_mse = jnp.sum(fg * sq_err, axis=(-2, -1)) / (
            jnp.sum(fg, axis=(-2, -1)) + eps
        )
        bg_mse = jnp.sum(bg * sq_err, axis=(-2, -1)) / (
            jnp.sum(bg, axis=(-2, -1)) + eps
        )
        return jnp.mean(beta * fg_mse + (1.0 - beta) * bg_mse)

    return _loss


def interface_mse(delta=0.3, gamma=1.0, beta=0.5, eps=1e-6):
    base_fn = volume_balanced_mse(beta=beta, eps=eps)

    def _loss(u_pred, u_true, range=1.0):
        base = base_fn(u_pred, u_true, range)
        sq_err = (u_pred - u_true) ** 2 / (range**2)
        w_int = jnp.exp(-(u_true**2) / (2.0 * delta**2))
        int_mse = jnp.sum(w_int * sq_err, axis=(-2, -1)) / (
            jnp.sum(w_int, axis=(-2, -1)) + eps
        )
        return base + gamma * jnp.mean(int_mse)

    return _loss


def make_loss(loss_cfg):
    """Pointwise loss from a ``config.Loss``."""
    if loss_cfg.kind == "mse":
        return mse
    if loss_cfg.kind == "interface":
        return interface_mse(
            delta=loss_cfg.delta, gamma=loss_cfg.gamma, beta=loss_cfg.fg_beta
        )
    raise ValueError(f"unknown loss {loss_cfg.kind!r}")


# --------------------------------------------------------------------------- #
# Batched evaluation
# --------------------------------------------------------------------------- #


@eqx.filter_jit
def _loss_core(
    params,
    dataset,
    target_fields,
    dyn_graph,
    rec_graph,
    forward_fn,
    time_idxs=None,
    s0=None,
    base_loss=mse,
):
    output = forward_fn(params, dataset, dyn_graph, rec_graph, s0=s0)
    if time_idxs is None:
        return base_loss(output, target_fields)
    return base_loss(output[:, time_idxs, :, :], target_fields[:, time_idxs, :, :])


@eqx.filter_jit
def _batch_grad(
    params,
    batch_dataset,
    batch_targets,
    dyn_graph,
    rec_graph,
    forward_fn,
    time_idxs,
    s0,
    base_loss,
):
    return jax.grad(_loss_core)(
        params,
        batch_dataset,
        batch_targets,
        dyn_graph,
        rec_graph,
        forward_fn,
        time_idxs,
        s0,
        base_loss,
    )


def _chunk(dataset, start, end, batch_size):
    def take(key):
        v = dataset.get(key)
        return v[start:end] if v is not None else None

    return {
        "inp_parameters": dataset["inp_parameters"][start:end],
        "points_full": dataset["points_full"][start:end],
        "init_parameters": take("init_parameters"),
        "num_samples": batch_size,
        "num_times": dataset["num_times"],
    }


def _tree_add(a, b):
    return jax.tree.map(lambda x, y: x + y, a, b)


def _tree_scale(tree, scalar):
    return jax.tree.map(lambda x: x * scalar, tree)


def batched_loss(
    params,
    dataset,
    target_fields,
    dyn_graph,
    rec_graph,
    forward_fn,
    batch_size,
    time_idxs=None,
    s0=None,
    base_loss=mse,
):
    """Mean loss over chunks of ``batch_size`` samples, chunked gradient.

    ``batch_size`` must divide the number of samples (trailing samples are
    otherwise ignored, as in the original code).
    """

    def value(params, dataset, target_fields):
        n_batches = dataset["num_samples"] // batch_size
        if n_batches == 0:
            raise ValueError(
                f"{dataset['num_samples']} samples, fewer than the batch size {batch_size}"
            )
        total = 0.0
        for b in range(n_batches):
            s, e = b * batch_size, (b + 1) * batch_size
            total += _loss_core(
                params,
                _chunk(dataset, s, e, batch_size),
                target_fields[s:e],
                dyn_graph,
                rec_graph,
                forward_fn,
                time_idxs,
                s0,
                base_loss,
            )
        return total / n_batches

    @jax.custom_vjp
    def loss_fn(params, dataset, target_fields):
        return value(params, dataset, target_fields)

    def fwd(params, dataset, target_fields):
        return value(params, dataset, target_fields), (params, dataset, target_fields)

    def bwd(residuals, g):
        params, dataset, target_fields = residuals
        n_batches = dataset["num_samples"] // batch_size
        total = jax.tree.map(jnp.zeros_like, params)
        for b in range(n_batches):
            s, e = b * batch_size, (b + 1) * batch_size
            total = _tree_add(
                total,
                _batch_grad(
                    params,
                    _chunk(dataset, s, e, batch_size),
                    target_fields[s:e],
                    dyn_graph,
                    rec_graph,
                    forward_fn,
                    time_idxs,
                    s0,
                    base_loss,
                ),
            )
        grad = _tree_scale(_tree_scale(total, 1.0 / n_batches), g)
        return (grad, None, None)

    loss_fn.defvjp(fwd, bwd)
    return loss_fn(params, dataset, target_fields)
