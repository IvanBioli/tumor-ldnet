"""Laplace approximation of the posterior at the MAP.

In the unconstrained chart ``x = [s0_base, logit theta]`` the posterior is
approximated by ``N(x_MAP, (-H)^{-1})``, with ``H`` the Hessian of the
log-posterior density at the MAP (assembled column by column with automatic
differentiation, then symmetrized). Samples are drawn with
``numpy.random.default_rng(seed)`` and mapped back to ``s0`` and ``theta``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ..data.normalization import denormalize_params
from .problem import to_constrained


def hessian_columns(f, x):
    dim = int(x.shape[0])
    H = np.zeros((dim, dim))
    for col in range(dim):

        def _grad_col(x, c=col):
            return jax.grad(f)(x)[c]

        H[:, col] = np.array(jax.jit(jax.grad(_grad_col))(x))
    return 0.5 * (H + H.T)


def laplace_approximation(problem, x_map, n_samples, seed, problem_dicts) -> dict:
    """Covariance, condition number and samples of the Laplace approximation."""
    prob, norm = problem_dicts
    f = problem.log_posterior_unc()
    neg_H = np.array(-hessian_columns(f, x_map))
    eigs = np.linalg.eigvalsh(neg_H)
    cond = float(eigs.max() / max(eigs.min(), 1e-300))
    shift = 0.0
    if eigs.min() <= 0:
        shift = abs(eigs.min()) + 1e-8
        neg_H = neg_H + shift * np.eye(neg_H.shape[0])
    sigma = np.linalg.inv(neg_H)
    mean = np.array(x_map)
    flat = np.random.default_rng(seed).multivariate_normal(mean, sigma, size=n_samples)
    nl = problem.nl
    s0_base, inp_unc = flat[:, :nl], flat[:, nl:]
    inp_norm = np.array(to_constrained(jnp.array(inp_unc)))
    return {
        "Sigma_laplace": sigma,
        "laplace_mean": mean,
        "laplace_flat": flat,
        "laplace_s0_base": s0_base,
        "laplace_s0": np.array(problem.s0_loc) + s0_base @ np.array(problem.L).T,
        "laplace_inp_unc": inp_unc,
        "laplace_inp_norm": inp_norm,
        "laplace_inp_denorm": denormalize_params(inp_norm, prob, norm),
        "condition_number": cond,
        "eigenvalue_shift": shift,
    }


def save_laplace(path, result: dict, meta: dict) -> None:
    from ..io import write_json

    arrays = {k: np.asarray(v) for k, v in result.items() if isinstance(v, np.ndarray)}
    np.savez(path, **arrays)
    scalars = {k: v for k, v in result.items() if not isinstance(v, np.ndarray)}
    write_json(str(path).replace(".npz", ".json"), {**meta, **scalars})


def load_laplace(path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}
