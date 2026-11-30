"""The Bayesian inverse problem for one tumor and one observation schedule.

Observations: the (normalized) FOM trajectory of a test sample plus i.i.d.
Gaussian noise of standard deviation ``sigma``, observed at absolute time
indices ``obs = [tau_0, tau_1, ...]``. The LDNet is rolled out from the
first observation ``tau_0``; its initial latent state ``s0`` and the
normalized parameters ``theta`` are the unknowns.

Prior:
    ``theta ~ Uniform(-1, 1)^d``,
    ``s0 ~ N(E(y_obs(tau_0)) + mu_enc, Sigma_enc)`` (encoder error statistics).

Likelihood, for every later observation ``k >= 1`` and every grid point,
tempered by ``omega``:
    ``y_obs = y_hat + mu_i w + mu_h (1 - y_hat) + mu_t (1 + y_hat) + noise``,
    with ``w = 1 - y_hat^2`` and the noise covariance
    ``diag(sigma^2 + sigma_i^2 w^2) + [sigma_h (1 - y_hat), sigma_t (1 + y_hat)]
    [.]^T`` (a low-rank multivariate normal per time).

Unconstrained chart used by MAP, Laplace and NUTS:
    ``s0 = loc + L s0_base`` (``L L^T = Sigma_enc``), ``theta = 2 sigmoid(z) - 1``.
"""

from __future__ import annotations

from copy import deepcopy

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist

from ..data.datasets import add_observation_noise, slice_sample

MAP_SPACE = "unconstrained_s0base_logit"


# --------------------------------------------------------------------------- #
# Chart
# --------------------------------------------------------------------------- #


def to_unconstrained(x, eps=1e-6):
    x = jnp.clip(x, -1.0 + eps, 1.0 - eps)
    return jnp.log((x + 1.0) / (1.0 - x))


def to_constrained(z):
    return 2.0 * jax.nn.sigmoid(z) - 1.0


def log_det_jacobian(z):
    """log |d theta / d z| summed over components."""
    return jnp.sum(jnp.log(2.0) + jax.nn.log_sigmoid(z) + jax.nn.log_sigmoid(-z))


# --------------------------------------------------------------------------- #
# Observations
# --------------------------------------------------------------------------- #


def window(sample_full, start):
    """The sample from time index ``start`` on (times shifted to start at 0)."""
    out = deepcopy(sample_full)
    out["times"] = sample_full["times"][start:] - sample_full["times"][start]
    out["out_fields"] = sample_full["out_fields"][:, start:, :, :]
    out["points_full"] = sample_full["points_full"][:, start:, :, :]
    out["num_times"] = int(sample_full["num_times"] - start)
    return out


def clip_to_horizon(sample, obs_rel):
    """Roll out only up to the last observation; reconstruct only at ``obs_rel``."""
    obs_rel = np.asarray(obs_rel, dtype=int).ravel()
    last = int(obs_rel.max()) + 1
    out = dict(sample)
    out["num_times"] = last
    out["times"] = sample["times"][:last]
    out["out_fields"] = sample["out_fields"][:, :last]
    out["points_full"] = sample["points_full"][:, :last]
    out["reconstruct_time_idxs"] = tuple(int(i) for i in obs_rel.tolist())
    return out


def observed_sample(test_ds, row, obs, sigma, seed):
    """Noisy observed trajectory of one test sample, windowed and clipped.

    ``row`` indexes ``test_ds``; ``seed`` is the noise seed (the original
    runs used ``42 + test index``). Returns ``(sample_full_noisy, sample)``
    where ``sample`` starts at ``obs[0]`` and is clipped to the last
    observation.
    """
    full = slice_sample(test_ds, row)
    if sigma > 0:
        full = add_observation_noise(full, sigma, seed)
    obs_rel = np.asarray(obs) - obs[0]
    return full, clip_to_horizon(window(full, obs[0]), obs_rel)


def stats_for_noise(error_stats: dict, sigma: float, lookup="exact") -> dict:
    """Encoder error statistics for noise level ``sigma``.

    ``exact``: the matching key (falling back to ``0.0``); ``nearest``: the
    closest key (ties towards the larger level).
    """
    if lookup == "exact":
        if sigma in error_stats:
            return error_stats[sigma]
        return error_stats.get(sigma, error_stats.get(0.0))
    if sigma in error_stats:
        return error_stats[sigma]
    keys = [k for k in error_stats if isinstance(k, (int, float))]
    nearest = min(keys, key=lambda k: (abs(float(k) - float(sigma)), -float(k)))
    return error_stats[nearest]


# --------------------------------------------------------------------------- #
# Likelihood
# --------------------------------------------------------------------------- #


def _obs_site(pred_batch, obs_batch, iid, sigma_obs, tempering, n_times):
    w = (1.0 + pred_batch) * (1.0 - pred_batch)
    f0 = 1.0 - pred_batch
    f1 = 1.0 + pred_batch
    loc_correction = iid["mu_int"] * w + iid["mu0"] * f0 + iid["mu1"] * f1
    cov_factor = jnp.stack([iid["sigma0"] * f0, iid["sigma1"] * f1], axis=-1)
    cov_diag = sigma_obs**2 + iid["sigma_int"] ** 2 * w**2 + 1e-15
    with numpyro.handlers.scale(scale=tempering):
        with numpyro.plate("time", n_times):
            numpyro.sample(
                "obs",
                dist.LowRankMultivariateNormal(
                    loc=pred_batch + loc_correction,
                    cov_factor=cov_factor,
                    cov_diag=cov_diag,
                ),
                obs=obs_batch,
            )


def iid_constants(iid_interface_model: dict) -> dict:
    """Six error-model constants (Python floats) from the fitted statistics."""
    m = iid_interface_model
    return {
        "mu_int": float(m["interface"]["mean"]),
        "sigma_int": float(m["interface"]["std"]),
        "mu0": float(m["region0"]["mean"]),
        "sigma0": float(m["region0"]["std"]),
        "mu1": float(m["region1"]["mean"]),
        "sigma1": float(m["region1"]["std"]),
    }


class InversionProblem:
    """Posterior of ``(s0, theta)`` for one observed sample.

    Parameters
    ----------
    ldnet : models.LDNet
    encoder : callable, field snapshot (1, n_points, 1) -> latent (1, n_latent)
    sample : observed sample from :func:`observed_sample` (windowed, clipped)
    obs_rel : observation indices relative to the first observation
    enc_stats : {"mu", "cov"} encoder error statistics for this noise level
    iid_interface_model : fitted LDNet error model
    sigma : observation noise level
    tempering : likelihood tempering omega
    time_chunk_size, remat : memory options of the roll-out
    """

    def __init__(
        self,
        ldnet,
        encoder,
        sample,
        obs_rel,
        enc_stats,
        iid_interface_model,
        sigma,
        tempering,
        time_chunk_size=None,
        remat=False,
    ):
        self.ldnet = ldnet
        self.sample = sample
        self.obs_rel = jnp.asarray(obs_rel)
        self.observed = sample["out_fields"]
        self.sigma = float(sigma)
        self.tempering = tempering
        self.iid = iid_constants(iid_interface_model)
        self.time_chunk_size = time_chunk_size
        self.remat = remat
        nl = ldnet.spec.latent_dim
        self.nl, self.n_par = nl, sample["inp_parameters"].shape[-1]
        self.s0_encoded = encoder(sample["out_fields"][:, 0, :, :]).reshape(1, nl)
        self.enc_mu = jnp.array(enc_stats["mu"])
        self.enc_cov = jnp.array(enc_stats["cov"])
        self.prior_inp = dist.Uniform(
            low=-1.0 * jnp.ones(self.n_par), high=1.0 * jnp.ones(self.n_par)
        )
        self.prior_s0 = dist.MultivariateNormal(
            loc=self.s0_encoded.ravel() + self.enc_mu,
            covariance_matrix=1 * self.enc_cov,
        )
        self.s0_loc = self.prior_s0.loc
        self.L = jnp.linalg.cholesky(self.prior_s0.covariance_matrix)
        sel = self.observed[:, self.obs_rel, :, :][:, 1:, :, :]
        self.n_times = int(sel.shape[1])
        self.n_obs = sel.size
        self._sample_forward = deepcopy(sample)

    # Forward model ---------------------------------------------------------
    def forward(self, y_dict):
        s = self._sample_forward
        s["inp_parameters"] = y_dict["inp_parameters"]
        return self.ldnet.forward(
            s, s0=y_dict["s0"], time_chunk_size=self.time_chunk_size, remat=self.remat
        )

    def _likelihood(self, prediction, observed):
        pred = prediction[:, self.obs_rel, :, :][:, 1:, :, :][0, ..., 0]
        obs = observed[:, self.obs_rel, :, :][:, 1:, :, :][0, ..., 0]
        _obs_site(pred, obs, self.iid, self.sigma, self.tempering, self.n_times)

    # Models ----------------------------------------------------------------
    def map_model(self, observed_data):
        """Model in the constrained parameters (``inp_parameters``, ``s0``)."""
        y_dict = {
            "inp_parameters": numpyro.sample("inp_parameters", self.prior_inp).reshape(
                (1, -1)
            ),
            "s0": numpyro.sample("s0", self.prior_s0).reshape((1, -1)),
        }
        self._likelihood(self.forward(y_dict), observed_data)

    def reparam_model(self, observed_data):
        """Model with whitened ``s0 = loc + L s0_base`` (NUTS and Laplace)."""
        s0_base = numpyro.sample(
            "s0_base", dist.Normal(jnp.zeros(self.nl), jnp.ones(self.nl))
        )
        s0 = self.s0_loc + self.L @ s0_base
        numpyro.deterministic("s0", s0)
        inp = numpyro.sample(
            "inp_parameters", dist.Uniform(-jnp.ones(self.n_par), jnp.ones(self.n_par))
        )
        prediction = self.forward(
            {"s0": s0.reshape(1, -1), "inp_parameters": inp.reshape(1, -1)}
        )
        self._likelihood(prediction, observed_data)

    # Objectives ------------------------------------------------------------
    def flatten(self, s0, inp):
        return jnp.concatenate([s0.ravel(), inp.ravel()])

    def neg_logpost(self, y_flat):
        """``-log p(s0, theta | y) / n_obs`` in the constrained parameters."""
        params = {
            "s0": y_flat[: self.nl].reshape((1, self.nl)).ravel(),
            "inp_parameters": y_flat[self.nl :].reshape((1, self.n_par)).ravel(),
        }
        log_joint, _ = numpyro.infer.util.log_density(
            self.map_model, (self.observed,), {}, params
        )
        return -log_joint / self.n_obs

    def map_objective(self, x_unc):
        """MAP objective in the unconstrained chart (includes the log-Jacobian)."""
        s0 = (self.s0_loc + self.L @ x_unc[: self.nl]).reshape((1, self.nl))
        inp = to_constrained(x_unc[self.nl :]).reshape((1, self.n_par))
        return self.neg_logpost(self.flatten(s0, inp)) - log_det_jacobian(
            x_unc[self.nl :]
        ) / float(self.n_obs)

    def log_joint_reparam(self, s0_base, inp):
        conditioned = numpyro.handlers.condition(
            self.reparam_model, {"s0_base": s0_base, "inp_parameters": inp}
        )
        trace = numpyro.handlers.trace(conditioned).get_trace(self.observed)
        return sum(
            site["fn"].log_prob(site["value"]).sum()
            * (site["scale"] if site.get("scale") is not None else 1.0)
            for site in trace.values()
            if site["type"] == "sample"
        )

    def log_posterior_unc(self):
        """``x -> log p`` in the unconstrained chart (Laplace)."""
        lj = jax.jit(self.log_joint_reparam)

        def f(x):
            return lj(x[: self.nl], to_constrained(x[self.nl :])) + log_det_jacobian(
                x[self.nl :]
            )

        return f

    # Chart helpers ---------------------------------------------------------
    def s0_from_base(self, s0_base):
        return self.s0_loc + self.L @ s0_base

    def base_from_s0(self, s0):
        return jax.scipy.linalg.solve_triangular(
            self.L, s0.ravel() - self.s0_loc, lower=True
        )
