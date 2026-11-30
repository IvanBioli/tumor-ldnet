"""Processed datasets on disk: ``<data>/processed/grid<N>/{train,valid,test}.h5``.

Each split file holds the normalized arrays ``out_fields`` (n_samples,
n_times, n_points, 1), ``inp_parameters``, ``init_parameters``, ``times``,
``points`` and the simulation ids. ``metadata.json`` next to them records
the normalization (problem dictionaries), grid, time step and axis order.
Loading checks the metadata against the configuration and refuses a
mismatch, so a model is never fed data normalized differently from the data
it was trained on.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from ..io import read_json, write_json
from .datasets import ensure_points_full
from .normalization import problem_dicts

SPLITS = ("train", "valid", "test")


def processed_dir(cfg, grid: int | None = None) -> Path:
    return cfg.data_dir / "processed" / f"grid{grid or cfg.data.grid}"


def expected_metadata(cfg, grid: int) -> dict:
    prob, norm = problem_dicts(cfg.problem)
    return {
        "case": cfg.case,
        "family": cfg.problem.family,
        "grid": int(grid),
        "source_n": int(cfg.data.source_n),
        "n_times": int(cfg.data.n_times),
        "axis_order": cfg.data.axis_order,
        "problem": prob,
        "normalization": norm,
    }


_CHECKED = ("family", "grid", "n_times", "axis_order", "problem", "normalization")


def check_metadata(meta: dict, cfg, grid: int) -> None:
    exp = expected_metadata(cfg, grid)
    bad = [k for k in _CHECKED if _canon(meta.get(k)) != _canon(exp[k])]
    if bad:
        raise ValueError(
            f"processed data in {processed_dir(cfg, grid)} do not match the configuration "
            f"({', '.join(bad)} differ). Re-run prepare-data or fix the configuration."
        )


def _canon(x):
    """Canonical form for comparisons (ints and floats compare by value)."""
    if isinstance(x, dict):
        return {k: _canon(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_canon(v) for v in x]
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return float(x)
    return x


class SplitWriter:
    """Write one split sample by sample (bounded memory)."""

    def __init__(self, path, n_samples, n_times, n_points, n_params, n_init, dtype):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.h5 = h5py.File(self.path, "w")
        self.h5.create_dataset(
            "out_fields",
            shape=(n_samples, n_times, n_points, 1),
            dtype=dtype,
            chunks=(1, n_times, n_points, 1),
        )
        self.h5.create_dataset(
            "inp_parameters", shape=(n_samples, n_params), dtype=dtype
        )
        if n_init:
            self.h5.create_dataset(
                "init_parameters", shape=(n_samples, n_init), dtype=dtype
            )
        self.h5.create_dataset("sim_ids", shape=(n_samples,), dtype=np.int64)
        self.i = 0

    def add(self, ds: dict, sim_id: int) -> None:
        if self.i == 0:
            self.h5.create_dataset("times", data=np.asarray(ds["times"]))
            self.h5.create_dataset("points", data=np.asarray(ds["points"]))
        self.h5["out_fields"][self.i] = ds["out_fields"][0]
        self.h5["inp_parameters"][self.i] = ds["inp_parameters"][0]
        if ds.get("init_parameters") is not None:
            self.h5["init_parameters"][self.i] = ds["init_parameters"][0]
        self.h5["sim_ids"][self.i] = sim_id
        self.i += 1

    def close(self) -> None:
        self.h5.close()


def load_split(
    cfg, split: str, grid: int | None = None, samples=None, times=None
) -> dict:
    """Load a processed split as a dataset dict.

    ``samples`` (indices) and ``times`` (a slice) restrict what is read.
    """
    grid = grid or cfg.data.grid
    directory = processed_dir(cfg, grid)
    check_metadata(read_json(directory / "metadata.json"), cfg, grid)
    with h5py.File(directory / f"{split}.h5", "r") as h5:
        n = h5["out_fields"].shape[0]
        sel = np.arange(n) if samples is None else np.atleast_1d(samples)
        order = np.argsort(sel)
        inv = np.argsort(order)

        def read(name):
            if name not in h5:
                return None
            return np.asarray(h5[name][np.sort(sel)])[inv]

        t = slice(None) if times is None else times
        ds = {
            "out_fields": np.asarray(h5["out_fields"][np.sort(sel), t])[inv],
            "inp_parameters": read("inp_parameters"),
            "init_parameters": read("init_parameters"),
            "sim_ids": read("sim_ids"),
            "times": np.asarray(h5["times"][t]),
            "points": np.asarray(h5["points"]),
        }
    ds["num_samples"] = int(ds["out_fields"].shape[0])
    ds["num_times"] = int(ds["out_fields"].shape[1])
    ds["num_points"] = int(ds["out_fields"].shape[2])
    return ensure_points_full(ds)


def split_size(cfg, split: str, grid: int | None = None) -> int:
    """Number of samples in a processed split."""
    grid = grid or cfg.data.grid
    with h5py.File(processed_dir(cfg, grid) / f"{split}.h5", "r") as h5:
        return int(h5["out_fields"].shape[0])


def write_metadata(cfg, grid: int, sim_ids: dict, extra: dict | None = None) -> None:
    meta = expected_metadata(cfg, grid)
    meta["dt"] = cfg.data.dt
    meta["splits"] = {k: [int(i) for i in v] for k, v in sim_ids.items()}
    if extra:
        meta.update(extra)
    write_json(processed_dir(cfg, grid) / "metadata.json", meta)


SAMPLE_KEYS = (
    "out_fields",
    "inp_parameters",
    "init_parameters",
    "sim_ids",
    "times",
    "points",
)


def save_sample(path, ds: dict, meta: dict) -> None:
    """Write a one-sample dataset (as returned by ``load_split``) to ``.npz`` + ``.json``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path, **{k: np.asarray(ds[k]) for k in SAMPLE_KEYS if ds.get(k) is not None}
    )
    write_json(path.with_suffix(".json"), meta)


def load_sample(path) -> dict:
    """Inverse of ``save_sample``: a dataset dict with one sample."""
    with np.load(path) as z:
        ds = {k: (z[k] if k in z.files else None) for k in SAMPLE_KEYS}
    ds["num_samples"] = int(ds["out_fields"].shape[0])
    ds["num_times"] = int(ds["out_fields"].shape[1])
    ds["num_points"] = int(ds["out_fields"].shape[2])
    return ensure_points_full(ds)
