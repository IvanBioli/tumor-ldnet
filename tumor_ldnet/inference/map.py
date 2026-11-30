"""Maximum a posteriori (MAP) estimation.

The MAP is the mode of the posterior density in the unconstrained chart
``x = [s0_base, logit theta]`` (the chart of the Laplace approximation and of
NUTS), found with SciPy's TNC or L-BFGS-B through ``jaxopt.ScipyMinimize``.
The start point is the encoder estimate for ``s0`` and a uniform draw for
``theta`` (key ``init_seed + sample_idx``). With ``n_retries > 0`` further
starts are tried while every candidate looks degenerate (a parameter pinned
to the edge of its box, or ``|s0_base|`` above ``s0_base_max``); a
non-degenerate candidate always wins over a degenerate one.
"""

from __future__ import annotations

from copy import deepcopy

import jax
import jax.numpy as jnp
import numpy as np
from jaxopt import ScipyMinimize

from ..data.normalization import denormalize_params
from .problem import MAP_SPACE, to_constrained, to_unconstrained


def run_optimizer(loss_fn, y0, maxiter, method, options):
    """Unbounded SciPy minimization (TNC uses ``maxfun = 2 * maxiter``)."""
    options = dict(options or {})
    if method == "tnc":
        options["maxfun"] = 2 * maxiter
    solver = ScipyMinimize(
        fun=loss_fn,
        method=method,
        maxiter=maxiter if method != "tnc" else None,
        callback=None,
        options=deepcopy(options),
    )
    return solver.run(y0)


def perturbed_start(y0_unc, nl, seed, start_idx, s0_jitter=0.5, eps=1e-6):
    """Alternative start: jittered ``s0_base``, uniform redraw of ``theta``."""
    key = jax.random.fold_in(jax.random.PRNGKey(seed), start_idx)
    key_s0, key_inp = jax.random.split(key)
    s0_base = y0_unc[:nl] + s0_jitter * jax.random.normal(key_s0, (nl,))
    inp = jax.random.uniform(
        key_inp, (y0_unc.shape[0] - nl,), minval=-1.0 + eps, maxval=1.0 - eps
    )
    return jnp.concatenate([s0_base, to_unconstrained(inp, eps=eps)])


def is_degenerate(inp_norm, s0_base, edge_tol=0.02, s0_base_max=3.0):
    at_edge = bool(np.any(np.abs(np.asarray(inp_norm)) > 1.0 - edge_tol))
    return at_edge or bool(np.max(np.abs(np.asarray(s0_base))) > s0_base_max)


def map_estimate(problem, sample_idx, map_cfg, problem_dicts, noise_std, verbose=False):
    """MAP for one observed sample; returns the result row (dict)."""
    nl, n_par = problem.nl, problem.n_par
    prob, norm = problem_dicts
    inp0 = jax.random.uniform(
        jax.random.PRNGKey(map_cfg.init_seed + sample_idx),
        shape=(1, n_par),
        minval=-1.0,
        maxval=1.0,
    )
    s0_init = problem.s0_encoded
    y0_flat = problem.flatten(s0_init, inp0)
    eps = 1e-6
    y0_unc = jnp.concatenate(
        [
            problem.base_from_s0(s0_init),
            to_unconstrained(jnp.clip(inp0.ravel(), -1.0 + eps, 1.0 - eps), eps=eps),
        ]
    )
    loss_unc = jax.jit(problem.map_objective)
    n_starts = max(1, int(map_cfg.n_starts))
    max_attempts = n_starts + max(0, int(map_cfg.n_retries))
    candidates = []
    while True:
        k = len(candidates)
        start = (
            y0_unc
            if k == 0
            else perturbed_start(y0_unc, nl, map_cfg.init_seed + sample_idx, k, eps=eps)
        )
        res = run_optimizer(
            loss_unc, start, map_cfg.maxiter, map_cfg.method, map_cfg.options
        )
        loss_k = float(loss_unc(res.params))
        degenerate = is_degenerate(
            to_constrained(res.params[nl:]),
            res.params[:nl],
            map_cfg.edge_tol,
            map_cfg.s0_base_max,
        )
        candidates.append((degenerate, loss_k, res))
        if max_attempts > 1 or verbose:
            print(
                f"    start {k}: loss={loss_k:.6e}{' [degenerate]' if degenerate else ''}",
                flush=True,
            )
        if len(candidates) >= n_starts and (
            any(not c[0] for c in candidates) or len(candidates) >= max_attempts
        ):
            break
    degenerate_best, loss_best, res_best = min(candidates, key=lambda c: (c[0], c[1]))
    x = res_best.params
    s0_base, z = x[:nl], x[nl:]
    s0_final = problem.s0_from_base(s0_base).reshape((1, nl))
    inp_final = to_constrained(z).reshape((1, n_par))
    y_final_flat = problem.flatten(s0_final, inp_final)

    names = [p["name"] for p in prob["inp_parameters"]]
    exact = denormalize_params(
        np.array(problem.sample["inp_parameters"]), prob, norm
    ).ravel()
    inv = denormalize_params(np.array(inp_final), prob, norm).ravel()
    iters = getattr(res_best.state, "iter_num", None)
    row = {
        "sample_idx": sample_idx,
        "noise_std": noise_std,
        "obs_time_idxs": None,
        "loss_initial": float(problem.neg_logpost(y0_flat)),
        "loss_final": float(problem.neg_logpost(y_final_flat)),
        "num_iterations": int(iters) if iters is not None else None,
    }
    for i, name in enumerate(names):
        row[f"{name}_exact"] = float(exact[i])
        row[f"{name}_inverted"] = float(inv[i])
        row[f"{name}_error"] = float(abs(inv[i] - exact[i]))
        row[f"{name}_rel_error"] = float(abs(inv[i] - exact[i]) / exact[i])
    for i, v in enumerate(np.asarray(s0_final).ravel()):
        row[f"s0_dim{i}"] = float(v)
    row.update(
        {
            "tempering": float(problem.tempering),
            "map_space": MAP_SPACE,
            "n_starts_run": len(candidates),
            "map_degenerate": bool(degenerate_best),
            "loss_unc_best": float(loss_best),
            "loss_unc_worst_start": float(max(c[1] for c in candidates)),
        }
    )
    for i, v in enumerate(np.asarray(s0_base).ravel()):
        row[f"s0_base_dim{i}"] = float(v)
    for i, name in enumerate(names):
        row[f"{name}_inverted_norm"] = float(np.asarray(inp_final).ravel()[i])
        row[f"{name}_inverted_unc"] = float(np.asarray(z).ravel()[i])
    return row


def unconstrained_map(row, nl, param_names):
    """``[s0_base, logit theta]`` of a stored MAP row (as a JAX array)."""
    if row.get("map_space", None) != MAP_SPACE:
        raise ValueError("MAP row is not in the unconstrained chart")
    s0_base = jnp.array([float(row[f"s0_base_dim{i}"]) for i in range(nl)])
    z = jnp.array([float(row[f"{n}_inverted_unc"]) for n in param_names])
    return jnp.concatenate([s0_base, z])
