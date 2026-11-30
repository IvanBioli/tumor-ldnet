"""Reading and writing artefacts.

Two storage formats are supported:

* **Safe formats** (what this package writes): network parameters as ``.npz``
  with flat ``a/b/0/kernel`` keys, small metadata as JSON, tables as CSV,
  posterior samples as netCDF (ArviZ).
* **Legacy pickles** written by the original research code (LDNet / encoder
  parameters, error statistics, inversion result tables, Laplace results).
  They are read so that existing checkpoints can be used and converted
  (``tumor-ldnet bundle``). Only load pickles you trust.
"""

from __future__ import annotations

import datetime as _dt
import json
import pickle
import platform
import subprocess
import time
from importlib import metadata
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- #
# Parameter trees <-> flat arrays
# --------------------------------------------------------------------------- #


def _key_str(entry) -> str:
    for attr in ("key", "name", "idx"):
        if hasattr(entry, attr):
            return str(getattr(entry, attr))
    return str(entry)


def _path_key(path) -> str:
    key = "/".join(_key_str(p) for p in path)
    return key[: -len("/value")] if key.endswith("/value") else key


def flatten_tree(tree) -> dict[str, np.ndarray]:
    """Pytree -> {"a/b/0/kernel": array} with stable, name-based keys."""
    import jax

    flat, _ = jax.tree_util.tree_flatten_with_path(tree)
    return {_path_key(path): np.asarray(v) for path, v in flat}


def unflatten_into(template, flat: dict[str, np.ndarray]):
    """Fill the leaves of ``template`` (a pytree) from ``flat`` by key."""
    import jax
    import jax.numpy as jnp

    leaves, treedef = jax.tree_util.tree_flatten_with_path(template)
    out = []
    missing = []
    for path, leaf in leaves:
        key = _path_key(path)
        if key not in flat:
            missing.append(key)
            continue
        arr = flat[key]
        if tuple(arr.shape) != tuple(np.shape(leaf)):
            raise ValueError(f"{key}: shape {arr.shape} != expected {np.shape(leaf)}")
        out.append(jnp.asarray(arr, dtype=leaf.dtype))
    if missing:
        raise KeyError(f"missing parameters: {missing}")
    extra = set(flat) - {_path_key(path) for path, _ in leaves}
    if extra:
        raise KeyError(f"unexpected parameters: {sorted(extra)}")
    return jax.tree_util.tree_unflatten(treedef, out)


def save_params(path, tree, meta: dict | None = None) -> None:
    """Save a parameter pytree as ``.npz`` (plus optional JSON metadata)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **flatten_tree(tree))
    if meta is not None:
        write_json(path.with_suffix(".json"), meta)


def load_params_npz(path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


# --------------------------------------------------------------------------- #
# Legacy pickles
# --------------------------------------------------------------------------- #


def load_pickle(path):
    """Unpickle a trusted legacy file.

    Legacy parameter pickles hold ``jax.Array`` leaves; enable float64 in JAX
    before calling this for double-precision checkpoints, otherwise the
    arrays are silently cast to float32.
    """
    with open(path, "rb") as f:
        return pickle.load(f)


def legacy_param_dict(state) -> dict[str, np.ndarray]:
    """Flatten a legacy ``nnx.State`` (or nested dict) to path-keyed arrays."""
    from flax import nnx

    if not isinstance(state, nnx.State):
        state = nnx.State(state)
    return flatten_tree(state)


# --------------------------------------------------------------------------- #
# JSON and run metadata
# --------------------------------------------------------------------------- #


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def write_json(path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=_json_default)
        f.write("\n")


def read_json(path):
    with open(path) as f:
        return json.load(f)


_PACKAGES = (
    "jax",
    "jaxlib",
    "flax",
    "optax",
    "optimistix",
    "equinox",
    "jaxopt",
    "numpyro",
    "arviz",
    "numpy",
    "scipy",
)


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=Path(__file__).resolve().parent,
        )
        return (out.stdout.strip() or None) if out.returncode == 0 else None
    except Exception:
        return None


def package_versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for name in _PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out


class RunMeta:
    """Collects and writes ``run_meta.json`` for one stage.

    Records the stage, config hash and resolved config (without the local
    paths), git commit, package versions, device kind, seeds and wall time.
    No host or user names.
    """

    def __init__(self, stage: str, cfg=None, **extra):
        self.stage = stage
        self.cfg = cfg
        self.extra = dict(extra)
        self.t0 = time.time()

    def write(self, out_dir, filename="run_meta.json", **more) -> Path:
        import jax

        payload = {
            "stage": self.stage,
            "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "wall_time_s": round(time.time() - self.t0, 3),
            "git_commit": _git_commit(),
            "versions": package_versions(),
            "device": [d.device_kind for d in jax.devices()],
            "x64": bool(jax.config.read("jax_enable_x64")),
        }
        if self.cfg is not None:
            payload["case"] = self.cfg.case
            payload["config_hash"] = self.cfg.hash()
            payload["config"] = self.cfg.to_dict(paths=False)
        payload.update(self.extra)
        payload.update(more)
        path = Path(out_dir) / filename
        write_json(path, payload)
        return path
