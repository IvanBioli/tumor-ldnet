"""Stage ``prepare-data``: raw FOM ``.h5`` files -> processed datasets.

The raw files of a case live in ``<data>/fom/``. They are sorted by the
integers in their names and split by position (``data.split``). Each
simulation is subsampled on a regular grid, resampled in time, normalized
and written to ``<data>/processed/grid<N>/<split>.h5``.
"""

from __future__ import annotations

import numpy as np
from tqdm import tqdm

from .. import dtype_of
from .datasets import process_dataset
from .normalization import problem_dicts
from .processed import SPLITS, SplitWriter, processed_dir, write_metadata
from .raw import (
    load_fkpp2d,
    load_fkpp3d,
    load_phasefield,
    regular_subgrid,
    sim_id,
    sorted_files,
)


def raw_files(cfg) -> list[str]:
    files = sorted_files(cfg.fom_dir, cfg.data.raw_glob)
    if not files:
        raise FileNotFoundError(
            f"no files matching {cfg.data.raw_glob} in {cfg.fom_dir}"
        )
    return files


def split_files(cfg, files, split: str):
    lo, hi = getattr(cfg.data.split, split)
    if hi > len(files):
        raise ValueError(
            f"split {split} needs files [{lo}, {hi}) but only {len(files)} exist"
        )
    return files[lo:hi], list(range(lo, hi))


def load_raw_sample(cfg, path, idx_points):
    """Raw (not normalized) single-simulation dataset for ``path``."""
    p = cfg.problem
    params, init = list(p.params), list(p.init_params)
    if p.family == "fkpp" and p.spatial_dim == 2:
        return load_fkpp2d(
            [path], params, init, p.domain, cfg.data.raw_time_max, idx_points
        )
    if p.family == "fkpp" and p.spatial_dim == 3:
        return load_fkpp3d(
            [path],
            params,
            init,
            p.domain,
            cfg.data.raw_time_max,
            cfg.data.n_times,
            idx_points,
        )
    if p.family == "phasefield":
        return load_phasefield(
            [path], params, init, cfg.data.dt, cfg.data.n_times, idx_points
        )
    raise ValueError(f"unknown problem family {p.family!r} (dim {p.spatial_dim})")


def process_sample(cfg, raw: dict) -> dict:
    prob, norm = problem_dicts(cfg.problem)
    dt = None if cfg.problem.spatial_dim == 3 else cfg.data.dt
    return process_dataset(
        raw, prob, norm, dt=dt, interpolate_time=False, dtype=dtype_of(cfg.precision)
    )


def grids(cfg) -> list[int]:
    out = [cfg.data.grid]
    if cfg.data.infer_grid and cfg.data.infer_grid != cfg.data.grid:
        out.append(cfg.data.infer_grid)
    return out


def prepare_data(cfg, splits=SPLITS, grid_list=None, limit=None) -> None:
    """Write the processed splits for every grid of the case."""
    files = raw_files(cfg)
    for grid in grid_list or grids(cfg):
        idx_points = regular_subgrid(cfg.data.source_n, grid, cfg.problem.spatial_dim)
        ids = {}
        for split in splits:
            paths, positions = split_files(cfg, files, split)
            if limit is not None:
                paths, positions = paths[:limit], positions[:limit]
            writer = None
            ids[split] = []
            for path, pos in tqdm(
                list(zip(paths, positions)), desc=f"{split} (grid {grid})"
            ):
                ds = process_sample(cfg, load_raw_sample(cfg, path, idx_points))
                if writer is None:
                    writer = SplitWriter(
                        processed_dir(cfg, grid) / f"{split}.h5",
                        len(paths),
                        ds["num_times"],
                        ds["num_points"],
                        ds["inp_parameters"].shape[1],
                        (
                            0
                            if ds.get("init_parameters") is None
                            else ds["init_parameters"].shape[1]
                        ),
                        ds["out_fields"].dtype,
                    )
                sid = sim_id(path) if cfg.problem.family == "fkpp" else pos
                writer.add(ds, sid)
                ids[split].append(sid)
            if writer is not None:
                writer.close()
        write_metadata(cfg, grid, ids, extra={"idx_points_sha": _sha(idx_points)})


def _sha(a) -> str:
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]
