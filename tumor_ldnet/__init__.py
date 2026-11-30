"""Uncertainty-aware tumor growth modeling with Latent Dynamics Networks.

Pipeline per test case: prepare data from FOM simulations, train the LDNet
surrogate, train the encoder on LDNet latent trajectories, infer parameters
(MAP, Laplace, NUTS) from noisy observations, calibrate the likelihood
tempering, and propagate the posterior to tumor-growth predictions.
"""

__version__ = "1.0.0"


def set_precision(precision: str) -> None:
    """Configure JAX for ``"float64"`` or ``"float32"``.

    Call this before creating any JAX array or loading a checkpoint.
    """
    import jax

    if precision not in ("float32", "float64"):
        raise ValueError(f"precision must be float32 or float64, got {precision!r}")
    jax.config.update("jax_enable_x64", precision == "float64")


def dtype_of(precision: str):
    import jax.numpy as jnp

    return jnp.float64 if precision == "float64" else jnp.float32
