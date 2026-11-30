"""Tumor volume ``q_TV = |{x : y(x) > threshold}|``, computed exactly.

The measure is exact for the piecewise-linear (P1) interpolant of nodal
values on a rectilinear grid: each cell is split into simplices around its
main diagonal (2 triangles in 2D, 6 tetrahedra in 3D, as in DOLFIN's
``RectangleMesh(diagonal="right")`` and ``BoxMesh``), and the measure of the
superlevel set in a simplex has a closed form in its nodal values.

``metrics.volume_grid`` selects the grid:

* ``fom``: the FOM mesh (the raw simulation nodes); the LDNet is evaluated at
  the same nodes. The raw FOM files are required; there is no silent
  fallback.
* ``grid``: the sampling grid of the processed dataset.
"""

from __future__ import annotations

import itertools

import numpy as np


def _safe(x):
    return np.where(x > 0, x, 1.0)


def _fraction_below_tri(v, s):
    """Area fraction of {f < s} for f linear on a triangle; v sorted (..., 3)."""
    v0, v1, v2 = v[..., 0], v[..., 1], v[..., 2]
    low = (s - v0) ** 2 / _safe((v1 - v0) * (v2 - v0))
    high = 1.0 - (v2 - s) ** 2 / _safe((v2 - v0) * (v2 - v1))
    out = np.where(s <= v1, low, high)
    out = np.where(s <= v0, 0.0, out)
    return np.where(s >= v2, 1.0, out)


def _fraction_below_tet(v, s):
    """Volume fraction of {f < s} for f linear on a tetrahedron; v sorted (..., 4).

    The middle case (two nodes on each side) is the confluent divided
    difference of (s - v)_+^3, written so that tied nodal values are exact.
    """
    v0, v1, v2, v3 = (v[..., i] for i in range(4))
    low = (s - v0) ** 3 / _safe((v1 - v0) * (v2 - v0) * (v3 - v0))
    high = 1.0 - (v3 - s) ** 3 / _safe((v3 - v0) * (v3 - v1) * (v3 - v2))
    a, b, c, d = s - v1, s - v0, v2 - s, v3 - s
    d01 = -(a * a + a * b + b * b)
    d12 = -(a**3) / _safe(a + c)
    d012 = (d12 - d01) / _safe(b + c)
    d123 = -d12 / _safe(a + d)
    mid = -(d123 - d012) / _safe(b + d)
    out = np.where(s <= v1, low, np.where(s <= v2, mid, high))
    out = np.where(s <= v0, 0.0, out)
    return np.where(s >= v3, 1.0, out)


def _kuhn_simplices(dim):
    simplices = []
    for perm in itertools.permutations(range(dim)):
        corner = [0] * dim
        verts = [tuple(corner)]
        for axis in perm:
            corner[axis] = 1
            verts.append(tuple(corner))
        simplices.append(verts)
    return simplices


class GridVolume:
    """Exact P1 measure of {y > thr} for fields at the nodes of a rectilinear grid.

    ``points`` (N, d) must form a full grid (any order, any spacing); the
    measure is in the units of ``points``.
    """

    def __init__(self, points):
        points = np.asarray(points, dtype=float)
        self.dim = points.shape[1]
        self.axes = [np.unique(points[:, i]) for i in range(self.dim)]
        self.shape = tuple(a.size for a in self.axes)
        if int(np.prod(self.shape)) != points.shape[0]:
            raise ValueError(f"points do not form a full grid {self.shape}")
        idx = [np.searchsorted(a, points[:, i]) for i, a in enumerate(self.axes)]
        self.order = np.ravel_multi_index(idx, self.shape)
        widths = [np.diff(a) for a in self.axes]
        self.cell = widths[0]
        for w in widths[1:]:
            self.cell = np.multiply.outer(self.cell, w)
        self.simplices = _kuhn_simplices(self.dim)
        self.frac = _fraction_below_tri if self.dim == 2 else _fraction_below_tet

    def to_grid(self, values):
        values = np.asarray(values, dtype=float)
        grid = np.empty(values.shape[:-1] + (values.shape[-1],), dtype=float)
        grid[..., self.order] = values
        return grid.reshape(values.shape[:-1] + self.shape)

    def volume(self, values, thr):
        """Measure of {y > thr}; ``values`` (..., N) -> (...)."""
        grid = self.to_grid(values)
        lead = grid.shape[: -self.dim]
        flat = grid.reshape((-1,) + self.shape)
        out = np.empty(flat.shape[0])
        for k, g in enumerate(flat):
            out[k] = self._volume_one(g, thr)
        return out.reshape(lead)

    def _corner(self, g, offset):
        return g[tuple(slice(o, n - 1 + o) for o, n in zip(offset, self.shape))]

    def _volume_one(self, g, thr):
        corners = {
            off: self._corner(g, off)
            for off in itertools.product((0, 1), repeat=self.dim)
        }
        stack = np.stack(list(corners.values()))
        lo, hi = stack.min(axis=0), stack.max(axis=0)
        total = float(self.cell[lo > thr].sum())
        mixed = (lo <= thr) & (hi > thr)
        if not mixed.any():
            return total
        cell = self.cell[mixed]
        above = np.zeros(cell.shape)
        for verts in self.simplices:
            v = np.sort(np.stack([corners[o][mixed] for o in verts], axis=-1), axis=-1)
            above += 1.0 - self.frac(v, thr)
        return total + float((cell * above).sum() / len(self.simplices))


def volume_rel_error(vol_ref, vol_pred):
    """``|q_TV(pred) - q_TV(ref)| / q_TV(ref)``."""
    vol_ref = np.asarray(vol_ref, dtype=float)
    return np.abs(np.asarray(vol_pred, dtype=float) - vol_ref) / np.maximum(
        vol_ref, 1e-12
    )


def with_points(sample, points):
    """Copy of a dataset dict evaluated at ``points`` (M, d)."""
    out = dict(sample)
    full = np.asarray(sample["points_full"])
    points = np.asarray(points, dtype=full.dtype)
    out["points_full"] = np.ascontiguousarray(
        np.broadcast_to(points[None, None], full.shape[:2] + points.shape)
    )
    out["num_points"] = points.shape[0]
    return out


CROP_MIN_POINTS = 200_000  # crop meshes larger than this to a box around the tumor
CROP_THR = 0.01  # the box holds every node where the coarse field exceeds this


def _box_mask(src_points, src_values, dst_points, thr, pad_cells):
    src_points = np.asarray(src_points, dtype=float)
    hot = np.asarray(src_values).reshape(-1, src_points.shape[0]).max(axis=0) > thr
    if not hot.any():
        return np.ones(len(dst_points), dtype=bool)
    h = np.array(
        [np.diff(np.unique(src_points[:, i])).max() for i in range(src_points.shape[1])]
    )
    lo = src_points[hot].min(axis=0) - pad_cells * h
    hi = src_points[hot].max(axis=0) + pad_cells * h
    return np.all((dst_points >= lo) & (dst_points <= hi), axis=1)


class FOMMesh:
    """Full-resolution FOM nodes and values of the samples of one case."""

    def __init__(self, cfg):
        from ..data.prepare import raw_files

        self.cfg = cfg
        self.files = raw_files(cfg)

    def load(self, split, idx):
        """Physical FOM values (n_times, N) and normalized nodes (N, d)."""
        import dataclasses

        from ..data.normalization import denormalize_output, problem_dicts
        from ..data.prepare import load_raw_sample, process_sample

        cfg = self.cfg
        lo, _ = getattr(cfg.data.split, split)
        path = self.files[lo + int(idx)]
        raw = load_raw_sample(cfg, path, idx_points=None)
        if cfg.problem.spatial_dim == 3:  # the original loaded the 3D FOM in float32
            cfg = dataclasses.replace(cfg, precision="float32")
        ds = process_sample(cfg, raw)
        prob, norm = problem_dicts(cfg.problem)
        values = np.asarray(denormalize_output(ds["out_fields"], prob, norm))[
            0, :, :, 0
        ]
        return values, np.asarray(ds["points_full"][0, 0])


class VolumeEvaluator:
    """Tumor volumes of the reference and of predictions on the configured grid.

    ``reference(split, idx, points, truth)`` takes the sampling-grid nodes (N,
    d) and the physical FOM values (n_times, N) of one sample and returns the
    nodes where predictions must be evaluated and the reference volumes.
    """

    def __init__(self, cfg, threshold=None, volume_grid=None):
        self.cfg = cfg
        self.thr = float(cfg.metrics.threshold if threshold is None else threshold)
        self.mode = volume_grid or cfg.metrics.volume_grid
        if self.mode not in ("fom", "grid"):
            raise ValueError(
                f"metrics.volume_grid must be 'fom' or 'grid', got {self.mode!r}"
            )
        self.mesh = FOMMesh(cfg) if self.mode == "fom" else None
        self._grids, self._refs = {}, {}

    @property
    def uses_fom_mesh(self):
        return self.mode == "fom"

    def grid(self, points):
        points = np.asarray(points, dtype=float)
        key = (points.shape, points[0].tobytes(), points[-1].tobytes())
        if key not in self._grids:
            self._grids[key] = GridVolume(points)
        return self._grids[key]

    def reference(self, split, idx, points, truth, pad_cells=3.0):
        key = (split, int(idx), float(pad_cells))
        if key in self._refs:
            return self._refs[key]
        points, truth = np.asarray(points, dtype=float), np.asarray(truth, dtype=float)
        cropped = False
        if self.mesh is not None:
            values, nodes = self.mesh.load(split, idx)
            if nodes.shape[0] > CROP_MIN_POINTS:
                keep = _box_mask(points, truth, nodes, CROP_THR, pad_cells)
                values, nodes, cropped = values[:, keep], nodes[keep], True
        else:
            values, nodes = truth, points
        grid = self.grid(nodes)
        ref = {
            "points": nodes,
            "volume": grid.volume(values, self.thr),
            "grid": grid,
            "cropped": cropped,
        }
        self._refs[key] = ref
        return ref

    def volumes(self, ref, predictions):
        return ref["grid"].volume(predictions, self.thr)

    def touches_box(self, ref, predictions):
        """True if a cropped prediction exceeds the threshold on the box boundary."""
        if not ref["cropped"]:
            return False
        grid = ref["grid"]
        g = grid.to_grid(np.asarray(predictions).reshape(-1, len(ref["points"])))
        edge = np.zeros(grid.shape, dtype=bool)
        for ax in range(grid.dim):
            sl = [slice(None)] * grid.dim
            sl[ax] = 0
            edge[tuple(sl)] = True
            sl[ax] = -1
            edge[tuple(sl)] = True
        return bool((g[:, edge] > self.thr).any())

    def normalised_to_physical(self, length_to_mm=1.0):
        """Factor turning normalized measures into physical ones (mm^d)."""
        dom = self.cfg.problem.domain
        return float(
            ((dom[1] - dom[0]) / 2.0 * length_to_mm) ** self.cfg.problem.spatial_dim
        )
