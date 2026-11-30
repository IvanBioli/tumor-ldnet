"""NUTS sampling of the posterior in the reparametrized model.

NumPyro's NUTS on ``(s0_base, theta)``. The default mass matrix is block-dense,
``[s0_base]`` and ``[theta]`` separately; ``dense_mass: full`` uses one matrix
over both. Every chain starts at the MAP. The chains run
sequentially from ``PRNGKey(seed)``; samples are stored as an ArviZ netCDF
file (``posterior``: ``inp_parameters`` in [-1, 1], ``s0``, ``s0_base``).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from numpyro.infer import MCMC, NUTS
from numpyro.infer.initialization import init_to_value

from .problem import to_constrained


def init_from_map(x_map, nl):
    return {
        "s0_base": x_map[:nl],
        "inp_parameters": jnp.clip(to_constrained(x_map[nl:]), -1 + 1e-6, 1 - 1e-6),
    }


def run_nuts(
    problem,
    init_values,
    nuts_cfg,
    seed,
    progress_bar=True,
    extra_fields=("num_steps",),
):
    if nuts_cfg.dense_mass == "full":
        dense_mass = True
    elif nuts_cfg.dense_mass == "block":
        dense_mass = [("s0_base",), ("inp_parameters",)]
    else:
        raise ValueError(
            f"inversion.nuts.dense_mass must be 'block' or 'full', got {nuts_cfg.dense_mass!r}"
        )
    kwargs = dict(
        max_tree_depth=nuts_cfg.max_tree_depth,
        dense_mass=dense_mass,
        target_accept_prob=nuts_cfg.target_accept,
        init_strategy=init_to_value(values=init_values),
    )
    if nuts_cfg.step_size is not None:
        kwargs["step_size"] = nuts_cfg.step_size
    kernel = NUTS(problem.reparam_model, **kwargs)
    chain_method = nuts_cfg.chain_method if nuts_cfg.chains > 1 else "parallel"
    mcmc = MCMC(
        kernel,
        num_warmup=nuts_cfg.warmup,
        num_samples=nuts_cfg.samples,
        num_chains=nuts_cfg.chains,
        chain_method=chain_method,
        progress_bar=progress_bar,
    )
    mcmc.run(
        rng_key=jax.random.PRNGKey(seed),
        observed_data=problem.observed,
        extra_fields=tuple(extra_fields),
    )
    return mcmc


def save_posterior(mcmc, path) -> None:
    import arviz as az

    az.from_numpyro(mcmc).to_netcdf(str(path))
