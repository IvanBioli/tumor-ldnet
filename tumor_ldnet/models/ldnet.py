"""Latent Dynamics Network (LDNet).

An LDNet has two networks:

* the **dynamics network** ``f`` evolves a latent state ``s`` with explicit
  Euler steps, ``s_{n+1} = s_n + (dt / t_base) f([s_n, theta])``, where
  ``theta`` are the (normalized) physical parameters;
* the **reconstruction network** ``g`` maps a latent state and a point ``x``
  to the field value, ``y(x, t_n) = g([s_n, x])``.

The initial state is zero except for its first entries, which hold the
normalized initial-condition descriptors (or a given ``s0``).

Adapted from the LDNets reference implementation (Regazzoni et al., 2024),
MIT License, Copyright (c) 2023 Francesco Regazzoni.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx


class DynamicsNetwork(nnx.Module):
    """Tanh MLP ``[s, theta] -> ds/dt``.

    The attribute names (``layers``, ``output_layer``) match the original
    code so that existing checkpoints load unchanged.
    """

    def __init__(
        self,
        rngs: nnx.Rngs,
        num_latent_states: int,
        num_inp_params: int,
        hidden_size: int,
        num_layers: int,
        param_dtype=jnp.float64,
    ):
        in_features = int(num_latent_states) + num_inp_params
        layers = [
            nnx.Linear(in_features, hidden_size, rngs=rngs, param_dtype=param_dtype)
        ]
        for _ in range(num_layers - 1):
            layers.append(
                nnx.Linear(hidden_size, hidden_size, rngs=rngs, param_dtype=param_dtype)
            )
        self.layers = nnx.List(layers)
        self.output_layer = nnx.Linear(
            hidden_size, int(num_latent_states), rngs=rngs, param_dtype=param_dtype
        )

    def __call__(self, x):
        for layer in self.layers:
            x = jnp.tanh(layer(x))
        return self.output_layer(x)


class ReconstructionNetwork(nnx.Module):
    """Tanh MLP ``[s, x] -> y``, optionally with Fourier features of ``x``.

    With ``fourier_num_freqs = L > 0`` the coordinates are expanded to
    ``[x, sin(2^k pi x), cos(2^k pi x)]_{k < L}`` (``x`` itself only if
    ``fourier_include_input``). With ``apply_tanh_to_output`` the output is
    ``tanh(tanh_profilescale * z)``, a field in [-1, 1].
    """

    def __init__(
        self,
        rngs: nnx.Rngs,
        num_latent_states: int,
        spatial_dim: int,
        hidden_size: int,
        num_layers: int,
        num_output_fields: int = 1,
        apply_tanh_to_output: bool = True,
        tanh_profilescale: float = 1.0,
        fourier_num_freqs: int = 0,
        fourier_include_input: bool = True,
        param_dtype=jnp.float64,
    ):
        self.spatial_dim = int(spatial_dim)
        self.fourier_num_freqs = int(fourier_num_freqs)
        self.fourier_include_input = bool(fourier_include_input)
        if self.fourier_num_freqs > 0:
            coord_features = self.spatial_dim * 2 * self.fourier_num_freqs
            if self.fourier_include_input:
                coord_features += self.spatial_dim
        else:
            coord_features = self.spatial_dim
        in_features = int(num_latent_states) + coord_features
        layers = [
            nnx.Linear(in_features, hidden_size, rngs=rngs, param_dtype=param_dtype)
        ]
        for _ in range(num_layers - 1):
            layers.append(
                nnx.Linear(hidden_size, hidden_size, rngs=rngs, param_dtype=param_dtype)
            )
        self.layers = nnx.List(layers)
        self.output_layer = nnx.Linear(
            hidden_size, num_output_fields, rngs=rngs, param_dtype=param_dtype
        )
        self.apply_tanh_to_output = apply_tanh_to_output
        self.tanh_profilescale = tanh_profilescale

    def _encode_coords(self, coords):
        freqs = (
            2.0 ** jnp.arange(self.fourier_num_freqs).astype(coords.dtype)
        ) * jnp.pi
        scaled = coords[..., None] * freqs
        sin = jnp.sin(scaled).reshape(*coords.shape[:-1], -1)
        cos = jnp.cos(scaled).reshape(*coords.shape[:-1], -1)
        if self.fourier_include_input:
            return jnp.concatenate([coords, sin, cos], axis=-1)
        return jnp.concatenate([sin, cos], axis=-1)

    def __call__(self, x):
        if self.fourier_num_freqs > 0:
            # The coordinates are the trailing spatial_dim columns.
            rest = x[..., : -self.spatial_dim]
            coords = x[..., -self.spatial_dim :]
            x = jnp.concatenate([rest, self._encode_coords(coords)], axis=-1)
        for layer in self.layers:
            x = jnp.tanh(layer(x))
        x = self.output_layer(x)
        if self.apply_tanh_to_output:
            x = jnp.tanh(x * self.tanh_profilescale)
        return x


def make_evolve(dt: float, dt_base: float, num_latent_states: int):
    """Explicit-Euler latent integrator (``jax.lax.scan`` over time steps).

    Returns ``evolve(dyn_model, inp_parameters, num_samples, num_times,
    s0=None, init_parameters=None)`` -> states ``(num_samples, num_times,
    num_latent_states)``.
    """
    dt_ratio = dt / dt_base

    def evolve(
        dyn_model, inp_parameters, num_samples, num_times, s0=None, init_parameters=None
    ):
        if s0 is None:
            initial_state = jnp.zeros((num_samples, int(num_latent_states)))
            if init_parameters is not None:
                num_init = init_parameters.shape[-1]
                initial_state = initial_state.at[:, :num_init].set(init_parameters)
        else:
            initial_state = s0

        def step_fn(state, _):
            inp = jnp.concatenate([state, inp_parameters], axis=-1)
            next_state = state + dt_ratio * dyn_model(inp)
            return next_state, next_state

        _, states_after = jax.lax.scan(
            step_fn, initial_state, None, length=num_times - 1
        )
        all_states = jnp.concatenate([initial_state[None, ...], states_after], axis=0)
        return jnp.transpose(all_states, (1, 0, 2))

    return evolve


def reconstruct_fields(
    rec_model,
    states,
    points_full,
    time_chunk_size=None,
    remat=False,
    reconstruct_time_idxs=None,
):
    """Evaluate the reconstruction network on ``points_full``.

    ``states`` (n_samples, n_times, n_latent); ``points_full`` (n_samples,
    n_times, n_points, spatial_dim). ``time_chunk_size`` and ``remat`` only
    bound memory. With ``reconstruct_time_idxs`` (Python ints) only those
    times are evaluated; the other time slots of the result are zero.
    """
    points_full = jnp.asarray(points_full)
    states = jnp.asarray(states)
    num_samples, num_times, num_points = points_full.shape[:3]
    num_latent_states = states.shape[-1]

    def _reconstruct_chunk(states_chunk, points_chunk):
        nt_chunk = states_chunk.shape[1]
        s_exp = jnp.broadcast_to(
            states_chunk[:, :, None, :],
            (num_samples, nt_chunk, num_points, num_latent_states),
        )
        return rec_model(jnp.concatenate([s_exp, points_chunk], axis=-1))

    chunk_fn = jax.checkpoint(_reconstruct_chunk) if remat else _reconstruct_chunk

    if reconstruct_time_idxs is not None:
        idxs = tuple(int(i) for i in reconstruct_time_idxs)
        recs = [chunk_fn(states[:, t : t + 1], points_full[:, t : t + 1]) for t in idxs]
        out = jnp.zeros(
            (num_samples, num_times, num_points, recs[0].shape[-1]), dtype=recs[0].dtype
        )
        for rec, t in zip(recs, idxs):
            out = out.at[:, t].set(rec[:, 0])
        return out

    if time_chunk_size is None or time_chunk_size >= num_times:
        return chunk_fn(states, points_full)

    chunks = [
        chunk_fn(
            states[:, t : t + time_chunk_size], points_full[:, t : t + time_chunk_size]
        )
        for t in range(0, num_times, time_chunk_size)
    ]
    return jnp.concatenate(chunks, axis=1)


def ldnet_forward(
    params,
    dataset,
    dyn_graph,
    rec_graph,
    evolve,
    s0=None,
    time_chunk_size=None,
    remat=False,
):
    """LDNet roll-out on a dataset dict.

    ``dataset`` needs ``inp_parameters``, ``points_full``, ``num_samples``,
    ``num_times`` and optionally ``init_parameters`` and
    ``reconstruct_time_idxs``. Returns (n_samples, n_times, n_points, 1).
    """
    dyn_model = nnx.merge(dyn_graph, params["dynamics"])
    rec_model = nnx.merge(rec_graph, params["reconstruction"])
    states = evolve(
        dyn_model,
        dataset.get("inp_parameters"),
        dataset["num_samples"],
        dataset["num_times"],
        s0=s0,
        init_parameters=dataset.get("init_parameters"),
    )
    return reconstruct_fields(
        rec_model,
        states,
        dataset["points_full"],
        time_chunk_size=time_chunk_size,
        remat=remat,
        reconstruct_time_idxs=dataset.get("reconstruct_time_idxs"),
    )


def latent_states(params, dyn_graph, evolve, dataset, batch_size):
    """Latent trajectories (n_samples, n_times, n_latent) of a dataset."""
    from ..data.datasets import slice_sample

    dyn_model = nnx.merge(dyn_graph, params["dynamics"])
    n = dataset["num_samples"]
    out = []
    for i in range(0, n, batch_size):
        batch = slice_sample(dataset, np.arange(i, min(i + batch_size, n)))
        states = evolve(
            dyn_model,
            batch.get("inp_parameters"),
            batch["num_samples"],
            batch["num_times"],
            s0=None,
            init_parameters=batch.get("init_parameters"),
        )
        out.append(np.array(states))
    return np.concatenate(out, axis=0)


# --------------------------------------------------------------------------- #
# Model container, construction and checkpoints
# --------------------------------------------------------------------------- #


@dataclasses.dataclass
class LDNetSpec:
    """Architecture and time stepping of an LDNet (saved as ``ldnet.json``)."""

    latent_dim: int
    n_params: int
    spatial_dim: int
    dyn_hidden: int
    dyn_layers: int
    rec_hidden: int
    rec_layers: int
    dt: float
    dt_base: float
    tanh_output: bool = True
    tanh_scale: float = 1.0
    fourier_freqs: int = 0
    fourier_include_input: bool = True
    precision: str = "float64"
    problem: dict | None = None  # (PROBLEM, NORMALIZATION) dictionaries
    normalization: dict | None = None

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def spec_from_config(cfg) -> LDNetSpec:
    from ..data.normalization import problem_dicts

    prob, norm = problem_dicts(cfg.problem)
    return LDNetSpec(
        latent_dim=cfg.ldnet.latent_dim,
        n_params=len(cfg.problem.params),
        spatial_dim=cfg.problem.spatial_dim,
        dyn_hidden=cfg.ldnet.dyn.hidden,
        dyn_layers=cfg.ldnet.dyn.layers,
        rec_hidden=cfg.ldnet.rec.hidden,
        rec_layers=cfg.ldnet.rec.layers,
        dt=(
            cfg.data.dt
            if cfg.data.dt is not None
            else cfg.problem.time_constant / (cfg.data.n_times - 1)
        ),
        dt_base=cfg.problem.time_constant,
        tanh_output=cfg.ldnet.rec.tanh_output,
        tanh_scale=cfg.ldnet.rec.tanh_scale,
        fourier_freqs=cfg.ldnet.rec.fourier_freqs,
        fourier_include_input=cfg.ldnet.rec.fourier_include_input,
        precision=cfg.precision,
        problem=prob,
        normalization=norm,
    )


def spec_from_legacy(config: dict, dt: float, precision: str) -> LDNetSpec:
    """Spec from a legacy ``*_ldnet_config_*.json`` (original code)."""
    return LDNetSpec(
        latent_dim=config["NUM_LATENT_STATES"],
        n_params=config.get("NUM_inp_PARAMS", config.get("NUM_INP_PARAMS")),
        spatial_dim=config["SPATIAL_DIM"],
        dyn_hidden=config["DYNAMICS_HIDDEN_SIZE"],
        dyn_layers=config["DYNAMICS_NUM_LAYERS"],
        rec_hidden=config["RECONSTRUCTION_HIDDEN_SIZE"],
        rec_layers=config["RECONSTRUCTION_NUM_LAYERS"],
        dt=dt,
        dt_base=config["NORMALIZATION"]["time"]["time_constant"],
        tanh_output=config["APPLY_TANH_TO_OUTPUT"],
        tanh_scale=config["TANH_PROFILESCALE"],
        fourier_freqs=config.get("FOURIER_NUM_FREQS", 0),
        fourier_include_input=config.get("FOURIER_INCLUDE_INPUT", True),
        precision=precision,
        problem=config["PROBLEM"],
        normalization=config["NORMALIZATION"],
    )


class LDNet:
    """An LDNet: graphs, parameters and the latent integrator.

    The networks are initialized with ``nnx.Rngs(0)`` (dynamics first, then
    reconstruction), as in the original training scripts.
    """

    def __init__(self, spec: LDNetSpec, params=None):
        import jax.numpy as jnp

        if spec.precision == "float64" and not jax.config.read("jax_enable_x64"):
            raise RuntimeError("float64 LDNet requested but jax_enable_x64 is off")
        self.spec = spec
        dtype = jnp.float64 if spec.precision == "float64" else jnp.float32
        rngs = nnx.Rngs(0)
        dyn = DynamicsNetwork(
            rngs,
            spec.latent_dim,
            spec.n_params,
            spec.dyn_hidden,
            spec.dyn_layers,
            param_dtype=dtype,
        )
        rec = ReconstructionNetwork(
            rngs,
            spec.latent_dim,
            spec.spatial_dim,
            spec.rec_hidden,
            spec.rec_layers,
            apply_tanh_to_output=spec.tanh_output,
            tanh_profilescale=spec.tanh_scale,
            fourier_num_freqs=spec.fourier_freqs,
            fourier_include_input=spec.fourier_include_input,
            param_dtype=dtype,
        )
        self.dyn_graph, dyn_params = nnx.split(dyn, nnx.Param)
        self.rec_graph, rec_params = nnx.split(rec, nnx.Param)
        self.params = (
            params
            if params is not None
            else {"dynamics": dyn_params, "reconstruction": rec_params}
        )
        self.evolve = make_evolve(spec.dt, spec.dt_base, spec.latent_dim)

    def template(self):
        """Freshly initialized parameters (structure and dtypes)."""
        return LDNet(self.spec).params

    def forward(self, dataset, params=None, s0=None, time_chunk_size=None, remat=False):
        return ldnet_forward(
            self.params if params is None else params,
            dataset,
            self.dyn_graph,
            self.rec_graph,
            self.evolve,
            s0=s0,
            time_chunk_size=time_chunk_size,
            remat=remat,
        )

    def forward_fn(self, time_chunk_size=None, remat=False):
        """``fn(params, dataset, dyn_graph, rec_graph, s0=None)`` for losses."""

        def fn(params, dataset, dyn_graph, rec_graph, s0=None):
            return ldnet_forward(
                params,
                dataset,
                dyn_graph,
                rec_graph,
                self.evolve,
                s0=s0,
                time_chunk_size=time_chunk_size,
                remat=remat,
            )

        return fn

    def latents(self, dataset, batch_size=5):
        return latent_states(
            self.params, self.dyn_graph, self.evolve, dataset, batch_size
        )

    # Checkpoints -----------------------------------------------------------
    def save(self, directory) -> None:
        from ..io import save_params, write_json

        directory = Path(directory)
        save_params(directory / "params.npz", self.params)
        write_json(directory / "ldnet.json", self.spec.to_dict())

    @classmethod
    def load(cls, directory) -> "LDNet":
        from ..io import load_params_npz, read_json, unflatten_into

        directory = Path(directory)
        spec = LDNetSpec(**read_json(directory / "ldnet.json"))
        model = cls(spec)
        model.params = unflatten_into(
            model.params, load_params_npz(directory / "params.npz")
        )
        return model

    @classmethod
    def from_legacy(cls, params_pkl, config_json, dt: float, precision: str) -> "LDNet":
        """Load a checkpoint written by the original code (trusted pickle)."""
        from ..io import load_pickle

        with open(config_json) as f:
            spec = spec_from_legacy(json.load(f), dt, precision)
        saved = load_pickle(params_pkl)
        params = {
            "dynamics": nnx.State(saved["dynamics"]),
            "reconstruction": nnx.State(saved["reconstruction"]),
        }
        if precision == "float32":
            import jax.numpy as jnp

            params = jax.tree.map(lambda x: jnp.asarray(x, dtype=jnp.float32), params)
        return cls(spec, params=params)
