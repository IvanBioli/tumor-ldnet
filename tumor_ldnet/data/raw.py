"""Readers for the raw full-order-model (FOM) simulation files.

File formats (one simulation per HDF5 file):

* **FKPP 2D** ``sim_XXXX.h5``: ``u_trajectory`` (n_times, N, N) and ``params``
  ``[D, k, theta, semiax_x, semiax_y, x0_init, y0_init]``. Snapshots are
  taken as equally spaced on [0, time_max].
* **FKPP 3D** ``sim_XXXX.h5``: ``u_trajectory`` (n_times, N, N, N), ``params``
  and ``param_names``. Snapshots equally spaced on [0, time_max]; they are
  linearly interpolated to the requested number of frames.
* **Phase field** ``prostate_cancer_data_*.h5``: attribute ``param_names``
  and ``save_interval`` (days between stored snapshots), group ``sim_XXXX``
  with ``phi_trajectory`` (n_times, N, N), ``mesh_x``, ``mesh_y`` and
  ``params``.

Each reader returns a raw (not normalized) dataset dict.
"""

from __future__ import annotations

import glob
import os
import re

import h5py
import numpy as np
from scipy import interpolate

FKPP2D_PARAMS = ["D", "k", "theta", "semiax_x", "semiax_y", "x0_init", "y0_init"]
FKPP3D_PARAMS = [
    "D",
    "k",
    "theta",
    "semiax_x",
    "semiax_y",
    "semiax_z",
    "x0_init",
    "y0_init",
    "z0_init",
]


def sorted_files(directory, pattern):
    """Files matching ``pattern`` sorted by the integers in their names."""
    files = glob.glob(os.path.join(str(directory), pattern))

    def key(f):
        return [int(n) for n in re.findall(r"\d+", os.path.basename(f))]

    return sorted(files, key=key)


def sim_id(path) -> int:
    """Simulation index of ``sim_XXXX.h5``."""
    m = re.search(r"sim_(\d+)\.h5$", os.path.basename(str(path)))
    if m is None:
        raise ValueError(f"not a sim_XXXX.h5 file: {path}")
    return int(m.group(1))


def regular_subgrid(source_n: int, n: int, dim: int) -> np.ndarray:
    """Flat indices of an n^dim regular subgrid of a source_n^dim node grid."""
    idx = np.linspace(0, source_n - 1, n, dtype=int)
    if dim == 2:
        xx, yy = np.meshgrid(idx, idx)
        return (yy * source_n + xx).ravel()
    xx, yy, zz = np.meshgrid(idx, idx, idx, indexing="ij")
    return (xx * source_n**2 + yy * source_n + zz).ravel()


def _stack(out_fields, inp, init, points, times):
    return {
        "points": points,
        "times": times,
        "out_fields": np.asarray(out_fields)[..., None],
        "inp_parameters": np.array(inp) if inp else None,
        "init_parameters": np.array(init) if init else None,
    }


def load_fkpp2d(
    files, param_names, init_param_names, domain, time_max, idx_points=None
):
    """Raw 2D FKPP dataset from a list of ``sim_XXXX.h5`` files."""
    pi = [FKPP2D_PARAMS.index(n) for n in param_names]
    ii = [FKPP2D_PARAMS.index(n) for n in init_param_names]
    fields, inp, init, n_grid = [], [], [], None
    for f in files:
        with h5py.File(f, "r") as h5:
            u = h5["u_trajectory"][:]
            params = h5["params"][:]
        if len(params) != len(FKPP2D_PARAMS):
            raise ValueError(
                f"{f}: expected {len(FKPP2D_PARAMS)} params, got {len(params)}"
            )
        n_t, n_grid, _ = u.shape
        u = u.reshape(n_t, -1)
        if idx_points is not None:
            u = u[:, idx_points]
        fields.append(u)
        inp.append(params[pi])
        if ii:
            init.append(params[ii])
    x = np.linspace(domain[0], domain[1], n_grid)
    X, Y = np.meshgrid(x, x)
    points = np.stack([X.ravel(), Y.ravel()], axis=1)
    if idx_points is not None:
        points = points[idx_points, :]
    times = np.linspace(0, time_max, len(fields[0]))
    return _stack(fields, inp, init, points, times)


def load_fkpp3d(
    files, param_names, init_param_names, domain, time_max, n_times, idx_points=None
):
    """Raw 3D FKPP dataset, linearly interpolated to ``n_times`` frames.

    The node coordinates are built with ``indexing="ij"`` over the three axes
    of ``u_trajectory`` as stored.
    """
    times_target = np.linspace(0, time_max, n_times)
    fields, inp, init, shape = [], [], [], None
    for f in files:
        with h5py.File(f, "r") as h5:
            u = h5["u_trajectory"][:]
            params = h5["params"][:]
            names = (
                [
                    n.decode() if isinstance(n, bytes) else n
                    for n in h5["param_names"][:]
                ]
                if "param_names" in h5
                else FKPP3D_PARAMS
            )
        n_t = u.shape[0]
        shape = u.shape[1:]
        u = u.reshape(n_t, -1)
        if idx_points is not None:
            u = u[:, idx_points]
        if n_t != n_times:
            u = interpolate.interp1d(np.linspace(0, time_max, n_t), u, axis=0)(
                times_target
            )
        fields.append(u)
        inp.append(params[[names.index(n) for n in param_names]])
        if init_param_names:
            init.append(params[[names.index(n) for n in init_param_names]])
    axes = [np.linspace(domain[0], domain[1], s) for s in shape]
    XX, YY, ZZ = np.meshgrid(*axes, indexing="ij")
    points = np.stack([XX.ravel(), YY.ravel(), ZZ.ravel()], axis=1)
    if idx_points is not None:
        points = points[idx_points, :]
    return _stack(fields, inp, init, points, times_target)


def load_phasefield(files, param_names, init_param_names, dt, n_times, idx_points=None):
    """Raw phase-field dataset with snapshots every ``dt`` days.

    The stride on the stored snapshots is ``dt / save_interval``, where
    ``save_interval`` is read from the file (1 day if absent).
    """
    fields, inp, init, points = [], [], [], None
    for f in files:
        with h5py.File(f, "r") as h5:
            all_names = [n.decode() for n in h5.attrs["param_names"]]
            save_interval = float(h5.attrs.get("save_interval", 1))
            (key,) = [k for k in h5.keys() if k.startswith("sim_")]
            phi = h5[key]["phi_trajectory"][:]
            params = h5[key]["params"][:]
            if points is None:
                mesh_x, mesh_y = h5[key]["mesh_x"][:], h5[key]["mesh_y"][:]
        stride = dt / save_interval
        if abs(stride - round(stride)) > 1e-9 or round(stride) < 1:
            raise ValueError(
                f"{f}: dt={dt} is not a multiple of save_interval={save_interval}"
            )
        u = phi.reshape(phi.shape[0], -1)
        if idx_points is not None:
            u = u[:, idx_points]
        u = u[np.arange(0, u.shape[0], int(round(stride)))[:n_times]]
        if u.shape[0] != n_times:
            raise ValueError(
                f"{f}: only {u.shape[0]} snapshots at dt={dt}, need {n_times}"
            )
        fields.append(u)
        inp.append(params[[all_names.index(n) for n in param_names]])
        if init_param_names:
            init.append(params[[all_names.index(n) for n in init_param_names]])
        if points is None:
            points = np.stack([mesh_x.ravel(), mesh_y.ravel()], axis=1)
            if idx_points is not None:
                points = points[idx_points, :]
    times = dt * np.arange(n_times)
    return _stack(fields, inp, init, points, times)
