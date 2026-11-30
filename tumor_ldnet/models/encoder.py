"""Convolutional encoders: field snapshot -> LDNet latent state.

The encoder maps one observed field (an image on the LDNet grid) to the
latent state of the LDNet at that time; it provides the prior on the initial
latent state of the inversion. The convolutional part is a residual CNN in 2D
or 3D: ``ConvLayer`` blocks grouped in ``ResConvBlock`` (the stride on the
last convolution of a block, the skip connection added before it, a 1x1
convolution on the skip path when the channel count changes), then a middle
convolution. Global average pooling followed by an MLP head outputs the
latent state. The 3D encoder adds a soft-argmax position branch (expected
coordinates of learned heat maps), concatenated to the pooled features, and
dropout in the MLP head during training.

Weights are float32 (the Flax default), also in double-precision runs.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx


class ConvLayer(nnx.Module):
    """Convolution (2D or 3D, 'same' padding) + optional ReLU."""

    def __init__(
        self,
        rngs,
        dim,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        use_relu=True,
    ):
        pad = kernel_size // 2
        self.conv = nnx.Conv(
            in_features=in_channels,
            out_features=out_channels,
            kernel_size=(kernel_size,) * dim,
            strides=(stride,) * dim,
            padding=((pad, pad),) * dim,
            rngs=rngs,
        )
        self.use_relu = use_relu

    def __call__(self, x):
        x = self.conv(x)
        return jax.nn.relu(x) if self.use_relu else x


class ResConvBlock(nnx.Module):
    """``n_cells`` convolutions; the last one has stride ``stride``.

    The skip connection (identity, or a 1x1 convolution when the channel
    count changes) is added before the strided convolution.
    """

    def __init__(self, rngs, dim, in_channels, out_channels, n_cells, stride):
        self.layers = nnx.List()
        ch = in_channels
        for i in range(n_cells):
            s = stride if i == n_cells - 1 else 1
            self.layers.append(
                ConvLayer(rngs, dim, ch, out_channels, kernel_size=3, stride=s)
            )
            ch = out_channels
        self.skip_pos = n_cells - 2 if stride > 1 else n_cells - 1
        if in_channels == out_channels:
            self.shortcut = None
        else:
            self.shortcut = ConvLayer(
                rngs,
                dim,
                in_channels,
                out_channels,
                kernel_size=1,
                stride=1,
                use_relu=False,
            )

    def __call__(self, x):
        skip_x = x if self.shortcut is None else self.shortcut(x)
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i == self.skip_pos:
                x = x + skip_x
        return x


class SoftArgmaxHead3D(nnx.Module):
    """1x1x1 projection to ``num_maps`` heat maps, spatial softmax, and the
    expected (x, y, z) of each map on [-1, 1]^3. Output (batch, 3 num_maps)."""

    def __init__(self, rngs, in_channels, num_maps):
        self.proj = nnx.Conv(
            in_features=in_channels,
            out_features=num_maps,
            kernel_size=(1, 1, 1),
            strides=(1, 1, 1),
            padding="VALID",
            rngs=rngs,
        )

    def __call__(self, x):
        h = self.proj(x)
        b, hgt, wid, dep, k = h.shape
        p = jax.nn.softmax(h.reshape(b, hgt * wid * dep, k), axis=1)
        gx, gy, gz = jnp.meshgrid(
            jnp.linspace(-1.0, 1.0, hgt),
            jnp.linspace(-1.0, 1.0, wid),
            jnp.linspace(-1.0, 1.0, dep),
            indexing="ij",
        )
        ex = jnp.sum(p * gx.reshape(-1)[None, :, None], axis=1)
        ey = jnp.sum(p * gy.reshape(-1)[None, :, None], axis=1)
        ez = jnp.sum(p * gz.reshape(-1)[None, :, None], axis=1)
        return jnp.concatenate([ex, ey, ez], axis=-1)


def _dropout(x, key, rate):
    keep = 1.0 - rate
    mask = jax.random.bernoulli(key, p=keep, shape=x.shape)
    return jnp.where(mask, x / keep, 0.0)


class Encoder(nnx.Module):
    """Residual CNN encoder with an MLP head, for 2D or 3D fields.

    Input (batch, H, W[, D], 1); output (batch, num_latent_states), the
    *standardized* latent state (multiply by the training std and add the
    mean, see ``EncoderModel``).
    """

    def __init__(
        self,
        rngs,
        dim,
        num_latent_states,
        widths,
        n_cells,
        strides,
        initial_channels,
        mlp_hidden,
        mlp_layers,
        num_pos_maps=0,
        dropout_rate=0.0,
        in_channels=1,
    ):
        self.first_conv = ConvLayer(
            rngs, dim, in_channels, initial_channels, kernel_size=3, stride=1
        )
        self.encoder_blocks = nnx.List()
        ch = initial_channels
        for width, nc, s in zip(widths, n_cells, strides):
            self.encoder_blocks.append(ResConvBlock(rngs, dim, ch, width, nc, s))
            ch = width
        self.mid_conv = ConvLayer(rngs, dim, ch, ch, kernel_size=3, stride=1)
        self.pos_head = (
            SoftArgmaxHead3D(rngs, ch, num_pos_maps) if num_pos_maps > 0 else None
        )
        self.dim = dim
        self.dropout_rate = float(dropout_rate)
        in_dim = ch + 3 * num_pos_maps
        layers = []
        for _ in range(mlp_layers):
            layers.append(nnx.Linear(in_dim, mlp_hidden, rngs=rngs))
            in_dim = mlp_hidden
        layers.append(nnx.Linear(in_dim, num_latent_states, rngs=rngs))
        self.mlp = nnx.List(layers)

    def __call__(self, x, *, deterministic=True, dropout_key=None):
        x = self.first_conv(x)
        for block in self.encoder_blocks:
            x = block(x)
        feat = self.mid_conv(x)
        h = jnp.mean(feat, axis=tuple(range(1, self.dim + 1)))
        if self.pos_head is not None:
            h = jnp.concatenate([h, self.pos_head(feat)], axis=-1)
        for i, layer in enumerate(self.mlp):
            h = layer(h)
            if i < len(self.mlp) - 1:
                h = jax.nn.relu(h)
                if (
                    self.dropout_rate > 0.0
                    and not deterministic
                    and dropout_key is not None
                ):
                    dropout_key, sub = jax.random.split(dropout_key)
                    h = _dropout(h, sub, self.dropout_rate)
        return h


def build_encoder(arch, num_latent_states) -> Encoder:
    """Encoder from a ``config.EncoderArch`` (initialized with nnx.Rngs(0))."""
    dim = {"conv2d": 2, "conv3d": 3}[arch.kind]
    return Encoder(
        nnx.Rngs(0),
        dim,
        num_latent_states,
        tuple(arch.widths),
        tuple(arch.n_cells),
        tuple(arch.strides),
        arch.initial_channels,
        arch.mlp_hidden,
        arch.mlp_layers,
        num_pos_maps=arch.num_pos_maps,
        dropout_rate=arch.dropout,
    )


class EncoderModel:
    """Trained encoder: graph, parameters and latent standardization.

    ``__call__(x)`` returns latent states in LDNet units; ``x`` is a batch of
    fields (batch, n_points, 1) on the encoder grid or images (batch, H, W[,
    D], 1).
    """

    def __init__(
        self,
        arch,
        num_latent_states,
        grid,
        params=None,
        y_mean=None,
        y_std=None,
        error_stats=None,
    ):
        self.arch = arch
        self.grid = int(grid)
        enc = build_encoder(arch, num_latent_states)
        self.graph, init_params, self.rest = nnx.split(enc, nnx.Param, ...)
        self.params = init_params if params is None else params
        # Kept as numpy arrays (their original dtype); converted on use.
        self.y_mean = None if y_mean is None else np.asarray(y_mean)
        self.y_std = None if y_std is None else np.asarray(y_std)
        self.error_stats = error_stats
        self.dim = enc.dim

    def module(self, params=None):
        return nnx.merge(
            self.graph, self.params if params is None else params, self.rest
        )

    def __call__(self, x):
        x = jnp.asarray(x)
        if x.ndim == 3:
            x = x.reshape(x.shape[0], *((self.grid,) * self.dim), -1)
        return self.module()(x) * jnp.array(self.y_std) + jnp.array(self.y_mean)

    # Checkpoints -----------------------------------------------------------
    def save(self, directory, extra=None) -> None:
        import dataclasses
        from pathlib import Path

        from ..io import save_params, write_json

        directory = Path(directory)
        save_params(directory / "params.npz", self.params)
        np.savez(
            directory / "standardization.npz",
            y_mean=np.asarray(self.y_mean),
            y_std=np.asarray(self.y_std),
        )
        payload = {
            "arch": dataclasses.asdict(self.arch),
            "grid": self.grid,
            "num_latent_states": int(np.asarray(self.y_mean).shape[0]),
        }
        payload.update(extra or {})
        write_json(directory / "encoder.json", payload)
        if self.error_stats is not None:
            save_error_stats(directory / "error_stats.npz", self.error_stats)

    @classmethod
    def load(cls, directory) -> "EncoderModel":
        from pathlib import Path

        from ..config import EncoderArch
        from ..io import load_params_npz, read_json, unflatten_into

        directory = Path(directory)
        meta = read_json(directory / "encoder.json")
        model = cls(
            EncoderArch(**meta["arch"]), meta["num_latent_states"], meta["grid"]
        )
        model.params = unflatten_into(
            model.params, load_params_npz(directory / "params.npz")
        )
        with np.load(directory / "standardization.npz") as z:
            model.y_mean, model.y_std = z["y_mean"], z["y_std"]
        if (directory / "error_stats.npz").exists():
            model.error_stats = load_error_stats(directory / "error_stats.npz")
        return model

    @classmethod
    def from_legacy(cls, arch, num_latent_states, grid, params_pkl) -> "EncoderModel":
        """Load ``encoder_params.pkl`` written by the original code."""
        from ..io import load_pickle

        saved = load_pickle(params_pkl)
        return cls(
            arch,
            num_latent_states,
            grid,
            params=nnx.State(saved["params"]),
            y_mean=saved["Y_mean"],
            y_std=saved["Y_std"],
            error_stats=saved.get("encoder_error_stats"),
        )


def save_error_stats(path, stats: dict) -> None:
    arrays = {}
    for level, s in stats.items():
        for k in ("mu", "sigma", "cov"):
            arrays[f"{float(level)!r}/{k}"] = np.asarray(s[k])
    np.savez(path, **arrays)


def load_error_stats(path) -> dict:
    out: dict = {}
    with np.load(path) as z:
        for key in z.files:
            level, k = key.split("/")
            out.setdefault(float(level), {})[k] = z[key]
    return out
