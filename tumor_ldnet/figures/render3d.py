"""Cut-away renderers of the 3D FKPP figures (PyVista, matplotlib fallback).

Ported from the paper scripts' ``render_3d.py``, cut-away views only (A6):

* :func:`render_field_cutaway`: quarter-cut isosurface ``{y > level}`` with the
  cut faces coloured by a field (forward comparison);
* :func:`render_cutaway`: posterior occupancy shell opened by the same quarter
  cut, with the MAP and true interfaces on the cut faces (case cut-away).

Both return an RGB image that the figure code places in a matplotlib grid.

PyVista (optional extra ``viz3d``) renders off screen. :func:`pyvista` first
renders a small scene in a subprocess (a VTK without a usable OpenGL context
can abort the whole process) and then fixes the VTK window class it found
(EGL on a GPU, OSMesa otherwise) for this process. Without PyVista, if that
check fails, or with ``TUMOR_LDNET_RENDER3D=mpl``, the figures fall back to a
coarser matplotlib rendering of the same view (needs scikit-image).

Volumes are ``(n, n, n)`` arrays: the flat fields of the processed data
reshaped in C order (:func:`volume_from_flat`). Index axis ``k`` is drawn
along render axis ``k`` (x, y, z; z is up). With ``data.axis_order:
legacy_zyx`` these are the physical z, y, x axes (Q38).
"""

from __future__ import annotations

import os
import subprocess
import sys
import warnings
from typing import Optional

import numpy as np

# Paper palette.
C_MAP = "#D62728"
C_TRUE = "black"
C_BAND = "#2166AC"
C_FOM = "#595959"  # grey 0.35
C_TRUTH_FILL = "#C8C8C8"
# Cut-away occupancy fills (ColorBrewer Blues).
C_OCC_LO_FILL = "#C6DBEF"  # outer shell and band 0.05 < P(y > level) < 0.95
C_OCC_HI_FILL = "#4A90C8"  # legend colour of P(y > level) > 0.95
C_OCC_CORE_FILL = "#6BAED6"  # P(y > level) > 0.95 on the cut faces
C_OCC_RIM = "#08306B"  # outline of the shell where it is cut

# Cut-away camera, relative to the cut: ``azimuth`` rotates away from the
# bisector of the two cut planes about the vertical axis, ``elevation`` is in
# degrees above horizontal.
CUTAWAY_CAMERA = {"azimuth": 20.0, "elevation": 30.0}
CUTAWAY_UPSAMPLE = 4
# MAP / truth interface lines on the cut faces, relative to ``line_width``.
CUT_LINE_SCALE = 1.8

ISO_LEVEL_DEFAULT = 0.1
OCC_LO_DEFAULT = 0.05
OCC_HI_DEFAULT = 0.95

# PyVista ImageData orders points x-fastest.
_RAVEL_ORDER = "F"

_PROBE = """
import pyvista as pv
pl = pv.Plotter(off_screen=True, window_size=(16, 16))
pl.add_mesh(pv.Sphere())
pl.screenshot(return_img=True)
print(type(pl.ren_win).__name__)
pl.close()
"""
_PV = None  # None: not checked yet; False: matplotlib fallback


def _probe_window() -> Optional[str]:
    """VTK render-window class that renders off screen here, or None."""
    try:
        res = subprocess.run(
            [sys.executable, "-c", _PROBE],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    out = res.stdout.split()
    return out[-1] if res.returncode == 0 and out else None


def pyvista():
    """PyVista set up for off-screen rendering, or None (matplotlib fallback)."""
    global _PV
    if _PV is None:
        _PV = False
        pv = None
        if os.environ.get("TUMOR_LDNET_RENDER3D", "auto") != "mpl":
            try:
                import pyvista as pv
            except Exception:  # not installed, or VTK libraries missing
                pv = None
        if pv is not None:
            window = _probe_window()
            if window is None:
                warnings.warn(
                    "PyVista cannot render off screen here (no EGL or OSMesa); "
                    "using the matplotlib fallback for the 3D figures",
                    stacklevel=2,
                )
            else:
                # Skip VTK's attempt to open an X display first.
                os.environ.setdefault("VTK_DEFAULT_OPENGL_WINDOW", window)
                pv.OFF_SCREEN = True
                pv.global_theme.allow_empty_mesh = True
                _PV = pv
    return _PV or None


# --------------------------------------------------------------------------- #
# Volumes and geometry
# --------------------------------------------------------------------------- #


def volume_from_flat(field_flat: np.ndarray, n: int) -> np.ndarray:
    """``(n**3,)`` or ``(n, n, n)`` -> ``(n, n, n)`` float64."""
    arr = np.asarray(field_flat, dtype=float)
    if arr.ndim == 3:
        if arr.shape != (n, n, n):
            raise ValueError(f"expected ({n},{n},{n}), got {arr.shape}")
        return arr
    if arr.size != n**3:
        raise ValueError(f"flat field has {arr.size} voxels, expected {n**3}")
    return arr.reshape(n, n, n)


def occupancy_volume(
    fields: np.ndarray, threshold: float = ISO_LEVEL_DEFAULT
) -> np.ndarray:
    """Pointwise ``P(y > threshold)`` of an ensemble ``(S, n, n, n)``."""
    ens = np.asarray(fields, dtype=float)
    if ens.ndim != 4:
        raise ValueError(f"ensemble must be (S, n, n, n), got {ens.shape}")
    return np.mean(ens > threshold, axis=0)


def grid_geometry(domain, n: int):
    """``(origin, spacing)`` of an ``n^3`` node grid on ``[domain[0], domain[1]]^3``."""
    lo, hi = (float(v) for v in domain)
    h = (hi - lo) / max(n - 1, 1)
    return (lo, lo, lo), (h, h, h)


def _domain_geom(n: int, origin, spacing):
    if origin is None or spacing is None:
        o, s = grid_geometry((-50.0, 50.0), n)
        origin = o if origin is None else origin
        spacing = s if spacing is None else spacing
    return tuple(float(v) for v in origin), tuple(float(v) for v in spacing)


def grid_coords(n: int, origin=None, spacing=None) -> np.ndarray:
    """Physical coordinate of each index along one axis (all axes are equal)."""
    origin, spacing = _domain_geom(n, origin, spacing)
    return origin[0] + np.arange(n, dtype=float) * spacing[0]


def tumor_bounds(
    vols,
    level: float = ISO_LEVEL_DEFAULT,
    margin: float = 0.18,
    origin=None,
    spacing=None,
):
    """Physical ``(lo, hi)`` corners enclosing every ``vol > level``, padded.

    Panels framed on the full domain spend most of their pixels on background;
    framing on these bounds makes a small tumor legible.
    """
    vols = [np.asarray(v, dtype=float) for v in vols]
    n = vols[0].shape[0]
    origin, spacing = _domain_geom(n, origin, spacing)
    lo_i = np.full(3, np.inf)
    hi_i = np.full(3, -np.inf)
    for v in vols:
        mask = v > level
        if not mask.any():
            continue
        idx = np.array(np.nonzero(mask), dtype=float)
        lo_i = np.minimum(lo_i, idx.min(axis=1))
        hi_i = np.maximum(hi_i, idx.max(axis=1))
    if not np.isfinite(lo_i).all():
        lo_i, hi_i = np.zeros(3), np.full(3, float(n - 1))
    lo = np.asarray(origin) + lo_i * np.asarray(spacing)
    hi = np.asarray(origin) + hi_i * np.asarray(spacing)
    pad = margin * float(np.max(np.maximum(hi - lo, 1e-9)))
    return lo - pad, hi + pad


def centroid_physical(
    vol: np.ndarray, level: float = ISO_LEVEL_DEFAULT, origin=None, spacing=None
) -> np.ndarray:
    """Centroid of ``vol > level`` (domain centre if empty), physical coordinates."""
    vol = np.asarray(vol, dtype=float)
    n = vol.shape[0]
    origin, spacing = _domain_geom(n, origin, spacing)
    mask = vol > level
    if not mask.any():
        return np.asarray(origin) + np.asarray(spacing) * (n - 1) / 2.0
    idx = np.array(np.nonzero(mask), dtype=float).mean(axis=1)
    return np.asarray(origin) + idx * np.asarray(spacing)


def marching_surface(vol: np.ndarray, level: float, origin, spacing):
    """``(verts, faces)`` of ``{vol = level}`` in physical coordinates, or None."""
    try:
        from skimage.measure import marching_cubes
    except ImportError as exc:
        raise ImportError(
            "the matplotlib fallback of the 3D figures needs scikit-image "
            "(or install PyVista, extra 'viz3d')"
        ) from exc

    vol = np.asarray(vol, dtype=float)
    if not np.isfinite(vol).any() or float(np.nanmax(vol)) < level:
        return None
    try:
        verts, faces, *_ = marching_cubes(
            vol, level=level, spacing=spacing, allow_degenerate=True
        )
    except (ValueError, RuntimeError):
        return None
    if verts.size == 0 or faces.size == 0:
        return None
    return verts + np.asarray(origin, dtype=float), faces


# --------------------------------------------------------------------------- #
# Cut-away helpers
# --------------------------------------------------------------------------- #


def _cutaway_frame(clip_normal, camera: Optional[dict] = None):
    """Cut-plane normals ``(n1, n2)`` and the unit direction towards the camera.

    ``n1`` is *clip_normal* projected onto the horizontal plane; ``n2`` is the
    horizontal axis perpendicular to it. The removed notch is the quadrant
    where both signed distances are positive, and the camera sits on the
    bisector of that quadrant (rotated by ``camera["azimuth"]``) at
    ``camera["elevation"]`` degrees above horizontal, so both cut faces are
    seen at similar angles.
    """
    cam = dict(CUTAWAY_CAMERA)
    if camera:
        cam.update({k: v for k, v in camera.items() if k in ("azimuth", "elevation")})
    z = np.array([0.0, 0.0, 1.0])
    n1 = np.asarray(clip_normal, dtype=float)
    n1 = n1 - (n1 @ z) * z
    if np.linalg.norm(n1) < 1e-9:
        raise ValueError("clip_normal must have a horizontal component")
    n1 = n1 / np.linalg.norm(n1)
    n2 = np.cross(n1, z)
    bis = (n1 + n2) / np.linalg.norm(n1 + n2)
    az = np.deg2rad(float(cam["azimuth"]))
    bis = np.cos(az) * bis + np.sin(az) * np.cross(z, bis)
    el = np.deg2rad(float(cam["elevation"]))
    to_cam = np.cos(el) * bis + np.sin(el) * z
    return n1, n2, to_cam / np.linalg.norm(to_cam)


def _mpl_camera(to_cam) -> dict:
    return {
        "elevation": float(np.rad2deg(np.arcsin(to_cam[2]))),
        "azimuth": float(np.rad2deg(np.arctan2(to_cam[1], to_cam[0]))),
    }


def _pv_grid(pv, vols: dict, origin, spacing):
    """``ImageData`` holding several named point-data fields on one grid."""
    shape = next(iter(vols.values())).shape
    grid = pv.ImageData(dimensions=shape, origin=origin, spacing=spacing)
    for key, vol in vols.items():
        grid.point_data[key] = np.asarray(vol, dtype=float).ravel(order=_RAVEL_ORDER)
    return grid


def _screenshot(pl) -> np.ndarray:
    # No window_size here: resizing makes VTK refit the camera to all actors.
    img = pl.screenshot(return_img=True, transparent_background=False)
    pl.close()
    return np.asarray(img)


def _remove_near_quarter(pv, mesh, centre, n1, n2):
    """Clip away the quadrant ``{d.n1 > 0 and d.n2 > 0}`` with exact planar cuts."""
    mesh = mesh.copy(deep=True)
    d = np.asarray(mesh.points, dtype=float) - np.asarray(centre, dtype=float)
    mesh["s1"] = d @ n1
    mesh["s2"] = d @ n2
    far = mesh.clip_scalar(scalars="s1", value=0.0, invert=True)
    side = mesh.clip_scalar(scalars="s1", value=0.0, invert=False)
    if side.n_points:
        side = side.clip_scalar(scalars="s2", value=0.0, invert=True)

    def _poly(m):
        return m if isinstance(m, pv.PolyData) else m.extract_surface()

    parts = [_poly(p) for p in (far, side) if p.n_points]
    if not parts:
        return None
    out = parts[0] if len(parts) == 1 else pv.merge(parts, merge_points=True)
    return _poly(out).clean()


def _exposed_face(grid, centre, na, nb):
    """Half of the plane ``(centre, na)`` that lies inside the removed notch."""
    c = np.asarray(centre, dtype=float)
    face = grid.slice(
        normal=tuple(float(x) for x in na), origin=tuple(float(x) for x in c)
    )
    if face.n_points == 0:
        return None
    face["side"] = (np.asarray(face.points, dtype=float) - c) @ nb
    face = face.clip_scalar(scalars="side", value=0.0, invert=False)
    return face if face.n_points else None


def _add_shaded_face(pl, mesh, color, centre, nb, plane_gain, ao_len, ao_strength):
    """Flat cut face with baked shading: per-plane gain and corner occlusion.

    Colours are baked per vertex with lighting off, so they stay close to the
    legend.
    """
    import matplotlib.colors as mcolors

    base = np.asarray(mcolors.to_rgb(color), dtype=float)
    dist = np.abs((np.asarray(mesh.points, dtype=float) - centre) @ nb)
    ao = 1.0 - ao_strength * np.exp(-dist / max(ao_len, 1e-9))
    rgb = np.clip(base[None, :] * (plane_gain * ao)[:, None], 0.0, 1.0)
    mesh = mesh.copy(deep=True)
    mesh["rgb"] = (255.0 * rgb).astype(np.uint8)
    pl.add_mesh(mesh, scalars="rgb", rgb=True, lighting=False, show_scalar_bar=False)


def _lift(mesh, vec):
    """Translate a copy so stacked cut-face layers do not z-fight."""
    out = mesh.copy(deep=True)
    out.points = np.asarray(out.points, dtype=float) + np.asarray(vec, dtype=float)
    return out


def _crop_slices(mask, pad=3):
    """Index slices around ``mask``, padded, and the integer ``(i0, i1)`` corners."""
    idx = np.argwhere(np.asarray(mask, dtype=bool))
    if idx.size == 0:
        shape = np.asarray(mask).shape
        i0 = np.zeros(3, dtype=int)
        i1 = np.asarray(shape, dtype=int)
        return tuple(slice(0, s) for s in shape), i0, i1
    i0 = np.maximum(idx.min(0) - pad, 0)
    i1 = np.minimum(idx.max(0) + pad + 1, mask.shape)
    return (
        tuple(slice(int(a), int(b)) for a, b in zip(i0, i1)),
        i0.astype(int),
        i1.astype(int),
    )


def cutaway_crop(fom, rom, occupancy, level, occ_lo, pad=3):
    """Crop of :func:`render_cutaway`: ``(slices, i0, i1)`` around the tumor."""
    mask = (np.asarray(fom) > level) | (np.asarray(rom) > level)
    if occupancy is not None:
        mask = mask | (np.asarray(occupancy) > occ_lo)
    return _crop_slices(mask, pad=pad)


def _fine_geom(i0, i1, f, origin, spacing):
    """Physical origin/spacing of a crop after integer zoom by ``f``."""
    old = np.asarray(i1 - i0, dtype=float)
    new = old * float(f)
    sp = np.asarray(spacing, dtype=float) * (old - 1.0) / np.maximum(new - 1.0, 1.0)
    org = np.asarray(origin, dtype=float) + i0 * np.asarray(spacing, dtype=float)
    return tuple(float(x) for x in org), tuple(float(x) for x in sp)


def upsample_occupancy(occ_v, sl, factor, level, ensemble=None):
    """Occupancy on the cut-away's fine grid.

    With ``ensemble`` (an iterable of ``(n, n, n)`` or flat fields, in a fixed
    order): each draw is cropped to ``sl``, zoomed by ``factor`` (cubic) and
    thresholded at ``level``; the mean is lightly smoothed. Otherwise the
    smoothed coarse occupancy is zoomed (linear).
    """
    from scipy.ndimage import gaussian_filter, zoom

    occ_v = np.asarray(occ_v, dtype=float)
    if ensemble is not None:
        acc, n_s = None, 0
        for sample in ensemble:
            vol = np.asarray(sample, dtype=float).reshape(occ_v.shape)
            hit = (zoom(vol[sl], factor, order=3) > level).astype(np.float32)
            acc = hit if acc is None else acc + hit
            n_s += 1
        if acc is not None:
            return gaussian_filter(acc / float(n_s), sigma=0.5 * factor)
    return zoom(gaussian_filter(occ_v, 0.8)[sl], factor, order=1)


def _trim_white(img: np.ndarray, pad: int = 12, threshold: int = 250) -> np.ndarray:
    """Crop white margins but keep the render window's aspect ratio.

    The crop box is centred on the content and widened (padded with white if
    needed) so ``h / w`` equals the original image's; a panel sized for the
    render window then cannot stretch the image.
    """
    ink = img.min(axis=2) < threshold
    if not ink.any():
        return img
    rows = np.where(ink.any(axis=1))[0]
    cols = np.where(ink.any(axis=0))[0]
    h = int(rows.max() - rows.min()) + 1 + 2 * pad
    w = int(cols.max() - cols.min()) + 1 + 2 * pad
    aspect = img.shape[0] / img.shape[1]
    if h / w > aspect:
        w = int(np.ceil(h / aspect))
    else:
        h = int(np.ceil(w * aspect))
    rc = 0.5 * (rows.min() + rows.max())
    cc = 0.5 * (cols.min() + cols.max())
    r0, c0 = int(round(rc - h / 2)), int(round(cc - w / 2))
    out = np.full((h, w, img.shape[2]), 255, dtype=img.dtype)
    sr0, sc0 = max(r0, 0), max(c0, 0)
    sr1, sc1 = min(r0 + h, img.shape[0]), min(c0 + w, img.shape[1])
    out[sr0 - r0 : sr1 - r0, sc0 - c0 : sc1 - c0] = img[sr0:sr1, sc0:sc1]
    return out


def _dashed_lines(mesh, period: float, duty: float = 0.62):
    """Break a contour into dashes of physical length ``period``.

    Marching-cubes contours arrive as many short edges; they are chained into
    polylines first, then each polyline is split on/off.
    """
    import pyvista as pv

    if mesh is None or mesh.n_points == 0 or mesh.lines.size == 0:
        return mesh
    pts = np.asarray(mesh.points, dtype=float)
    raw = np.asarray(mesh.lines)
    edges = []
    i = 0
    while i < raw.size:
        n = int(raw[i])
        ids = [int(v) for v in raw[i + 1 : i + 1 + n]]
        i += 1 + n
        for a, b in zip(ids, ids[1:]):
            if a != b:
                edges.append((a, b))
    if not edges:
        return mesh

    unused = set(edges)
    nbrs: dict[int, list[int]] = {}
    for a, b in edges:
        nbrs.setdefault(a, []).append(b)
        nbrs.setdefault(b, []).append(a)

    def _take(a, b):
        for e in ((a, b), (b, a)):
            if e in unused:
                unused.remove(e)
                return True
        return False

    chains = []
    while unused:
        a, b = next(iter(unused))
        _take(a, b)
        chain = [a, b]
        for end in (0, -1):  # extend both ends until the component is exhausted
            while True:
                node = chain[end]
                nxt = next((v for v in nbrs.get(node, []) if _take(node, v)), None)
                if nxt is None:
                    break
                if end == 0:
                    chain.insert(0, nxt)
                else:
                    chain.append(nxt)
        chains.append(chain)

    on_len, off_len = period * duty, period * (1.0 - duty)
    out_pts, out_conn = [], []
    for chain in chains:
        drawing, phase, slot = True, 0.0, on_len
        pos = pts[chain[0]]
        for j in range(1, len(chain)):
            target = pts[chain[j]]
            step = target - pos
            length = float(np.linalg.norm(step))
            if length < 1e-12:
                pos = target
                continue
            direction = step / length
            left = length
            while left > 1e-10:
                take = min(left, max(slot - phase, 0.0))
                nxt = pos + direction * take
                if drawing and take > 1e-8:
                    out_conn.extend((2, len(out_pts), len(out_pts) + 1))
                    out_pts.extend((pos, nxt))
                phase += take
                if phase >= slot - 1e-9:
                    phase = 0.0
                    drawing = not drawing
                    slot = on_len if drawing else off_len
                pos = nxt
                left -= take
    if not out_pts:
        return mesh
    dashed = pv.PolyData(np.asarray(out_pts, dtype=float))
    dashed.lines = np.asarray(out_conn, dtype=np.int64)
    return dashed


# --------------------------------------------------------------------------- #
# Matplotlib fallback
# --------------------------------------------------------------------------- #


def _mpl_render(surfaces: list[dict], bounds, camera: dict, window_size):
    """Triangle soups (``Poly3DCollection``) in the box ``bounds = (lo, hi)``."""
    import matplotlib.colors as mcolors
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    w, h = window_size
    dpi = 100
    fig = Figure(figsize=(w / dpi, h / dpi), dpi=dpi, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1), projection="3d", facecolor="white")
    # One collection, so that the triangles of all surfaces are depth-sorted together.
    polys, fcs, ecs, lws = [], [], [], []
    for surf in surfaces:
        tris = surf["verts"][surf["faces"]]
        colors = surf.get("facecolors")
        fc = mcolors.to_rgba_array(
            surf.get("color", C_FOM) if colors is None else colors
        )
        fc = np.array(np.broadcast_to(fc, (len(tris), 4)))
        fc[:, 3] = surf.get("opacity", 0.85)
        ec = surf.get("edgecolor", "none")
        if isinstance(ec, str) and ec == "face":
            ec = fc
        elif isinstance(ec, str) and ec == "none":
            ec = np.zeros((len(tris), 4))
        else:
            ec = np.array(np.broadcast_to(mcolors.to_rgba_array(ec), (len(tris), 4)))
            ec[:, 3] = np.minimum(ec[:, 3], fc[:, 3])
        polys.append(tris)
        fcs.append(fc)
        ecs.append(ec)
        lws.append(np.full(len(tris), surf.get("linewidth", 0.05)))
    if polys:
        ax.add_collection3d(
            Poly3DCollection(
                np.concatenate(polys),
                facecolors=np.concatenate(fcs),
                edgecolors=np.concatenate(ecs),
                linewidths=np.concatenate(lws),
            )
        )
    lo, hi = (np.asarray(b, dtype=float) for b in bounds)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(tuple(np.maximum(hi - lo, 1e-9)))
    ax.view_init(elev=camera["elevation"], azim=camera["azimuth"])
    ax.set_axis_off()
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def _clip_notch_mpl(surface: dict, n1, n2, centre) -> Optional[dict]:
    """Drop the triangles inside the near quadrant."""
    verts, faces = surface["verts"], surface["faces"]
    d = verts - np.asarray(centre, dtype=float)
    s1 = (d @ np.asarray(n1))[faces].mean(axis=1)
    s2 = (d @ np.asarray(n2))[faces].mean(axis=1)
    keep = np.minimum(s1, s2) <= 0.0
    if not keep.any():
        return None
    out = dict(surface)
    out["faces"] = faces[keep]
    if out.get("facecolors") is not None:
        out["facecolors"] = np.asarray(out["facecolors"])[keep]
    return out


def _scalar_rgb(values, cmap, clim, log: bool) -> np.ndarray:
    """RGB bytes of ``values`` on one shared norm. PyVista must not rescale them."""
    rgba = _face_colors(values, cmap, clim, log)
    return (np.clip(rgba[:, :3], 0.0, 1.0) * 255.0).astype(np.uint8)


def _face_colors(values, cmap, clim, log: bool):
    import matplotlib as mpl
    import matplotlib.colors as mcolors

    vmin, vmax = float(clim[0]), float(clim[1])
    if log:
        norm = mcolors.LogNorm(vmin=max(vmin, 1e-12), vmax=max(vmax, vmin * 1.01))
        values = np.maximum(values, norm.vmin)
    else:
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    return mpl.colormaps[cmap](norm(values))


def _cut_face_mpl(vol, sc, origin, spacing, centre, nb, level, cmap, clim, log):
    """Exposed half plane ``{c + a nb + t e_z, a >= 0}``: quads where ``vol > level``.

    Matplotlib stand-in for the cut faces of :func:`render_field_cutaway`.
    """
    from scipy.interpolate import RegularGridInterpolator

    n = vol.shape[0]
    axes = [origin[k] + spacing[k] * np.arange(n) for k in range(3)]
    corners = np.array(np.meshgrid(*[(a[0], a[-1]) for a in axes])).reshape(3, -1).T
    c = np.asarray(centre, dtype=float)
    step = float(min(spacing))
    a = np.arange(0.0, max(float(((corners - c) @ nb).max()), 0.0) + step, step)
    t = np.arange(axes[2][0], axes[2][-1] + 0.5 * step, step)
    if a.size < 2 or t.size < 2:
        return None
    A, T = np.meshgrid(a, t, indexing="ij")
    verts = c[None, :] + A.reshape(-1, 1) * nb[None, :]
    verts[:, 2] = T.ravel()
    am, tm = 0.5 * (a[1:] + a[:-1]), 0.5 * (t[1:] + t[:-1])
    Am, Tm = np.meshgrid(am, tm, indexing="ij")
    mid = c[None, :] + Am.reshape(-1, 1) * nb[None, :]
    mid[:, 2] = Tm.ravel()
    kw = {"bounds_error": False, "fill_value": 0.0}
    inside = RegularGridInterpolator(axes, vol, **kw)(mid) > level
    if not inside.any():
        return None
    na_, nt_ = a.size, t.size
    i, j = np.meshgrid(np.arange(na_ - 1), np.arange(nt_ - 1), indexing="ij")
    v00 = (i * nt_ + j).ravel()
    v10, v01, v11 = v00 + nt_, v00 + 1, v00 + nt_ + 1
    quads = np.stack([v00, v10, v11, v01], axis=1)[inside]
    faces = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    colors = _face_colors(
        RegularGridInterpolator(axes, sc, **kw)(mid)[inside], cmap, clim, log
    )
    return {
        "verts": verts,
        "faces": faces,
        "facecolors": np.concatenate([colors, colors]),
        "opacity": 1.0,
        "edgecolor": "face",
        "linewidth": 0.3,
    }


# --------------------------------------------------------------------------- #
# Renderers
# --------------------------------------------------------------------------- #


def render_field_cutaway(
    field: np.ndarray,
    scalars: Optional[np.ndarray] = None,
    level: float = ISO_LEVEL_DEFAULT,
    cmap: str = "Greys",
    clim=(0.0, 1.0),
    log_scale: bool = False,
    cut_centre=None,
    view_centre=None,
    view_half: Optional[float] = None,
    clip_normal=(0.0, 1.0, 0.0),
    camera: Optional[dict] = None,
    window_size=(600, 600),
    shell_color: str = C_FOM,
    upsample: int = 2,
    origin=None,
    spacing=None,
) -> np.ndarray:
    """Quarter-cut isosurface ``{field > level}``, cut faces coloured by ``scalars``.

    Orthographic projection with the camera of :func:`_cutaway_frame`. Panels
    that share ``cut_centre``, ``view_centre`` and ``view_half`` (half-height
    of the view, physical units) are directly comparable. ``scalars``
    defaults to ``field``.
    """
    vol = np.asarray(field, dtype=float)
    sc = vol if scalars is None else np.asarray(scalars, dtype=float)
    n = vol.shape[0]
    origin, spacing = _domain_geom(n, origin, spacing)
    if cut_centre is None:
        cut_centre = centroid_physical(vol, level, origin, spacing)
    cut_centre = np.asarray(cut_centre, dtype=float)
    view_centre = cut_centre if view_centre is None else np.asarray(view_centre, float)
    n1, n2, to_cam = _cutaway_frame(clip_normal, camera)

    factor = max(int(upsample), 1)
    if factor > 1:
        from scipy.ndimage import zoom as nd_zoom

        vol = nd_zoom(vol, factor, order=1)
        sc = nd_zoom(sc, factor, order=1)
        i1 = np.array(vol.shape, dtype=float) / factor
        origin, spacing = _fine_geom(np.zeros(3), i1, factor, origin, spacing)
    if log_scale:
        sc = np.maximum(sc, float(clim[0]))
    half = float(view_half) if view_half is not None else 0.25 * spacing[0] * n

    pv = pyvista()
    if pv is None:
        surfaces = []
        s = marching_surface(vol, level, origin, spacing)
        if s is not None:
            shell = {"verts": s[0], "faces": s[1], "color": shell_color, "opacity": 1.0}
            shell = _clip_notch_mpl(shell, n1, n2, cut_centre)
            if shell is not None:
                surfaces.append(shell)
        for nb in (n2, n1):
            face = _cut_face_mpl(
                vol, sc, origin, spacing, cut_centre, nb, level, cmap, clim, log_scale
            )
            if face is not None:
                surfaces.append(face)
        bounds = (view_centre - half, view_centre + half)
        return _mpl_render(surfaces, bounds, _mpl_camera(to_cam), window_size)

    pl = pv.Plotter(off_screen=True, window_size=window_size)
    pl.set_background("white")
    grid = _pv_grid(pv, {"u": vol, "s": sc}, origin, spacing)
    if float(vol.max()) > level:
        iso = grid.contour(isosurfaces=[level], scalars="u", method="marching_cubes")
        if iso.n_points > 50:
            try:
                iso = iso.smooth_taubin(n_iter=8, pass_band=0.1)
            except Exception:
                pass
        cut = (
            _remove_near_quarter(pv, iso, cut_centre, n1, n2) if iso.n_points else None
        )
        if cut is not None and cut.n_points > 0:
            pl.add_mesh(
                cut,
                color=shell_color,
                smooth_shading=True,
                specular=0.15,
                ambient=0.3,
                reset_camera=False,
            )
        for na, nb in ((n1, n2), (n2, n1)):
            face = _exposed_face(grid, cut_centre, na, nb)
            if face is None:
                continue
            inside = face.clip_scalar(scalars="u", value=level, invert=False)
            if inside.n_points:
                painted = inside.copy(deep=True)
                painted.point_data["rgb"] = _scalar_rgb(
                    np.asarray(inside.point_data["s"]), cmap, clim, log_scale
                )
                pl.add_mesh(
                    painted,
                    scalars="rgb",
                    rgb=True,
                    lighting=False,
                    show_scalar_bar=False,
                    reset_camera=False,
                )

    cam = pl.camera
    cam.parallel_projection = True
    pos = view_centre + to_cam * 10.0 * half
    cam.SetFocalPoint(*(float(v) for v in view_centre))
    cam.SetPosition(*(float(v) for v in pos))
    cam.SetViewUp(0.0, 0.0, 1.0)
    cam.parallel_scale = half
    cam.is_set = True
    pl.reset_camera_clipping_range()
    try:
        pl.enable_anti_aliasing("ssaa")
    except Exception:
        pass
    return _screenshot(pl)


def render_cutaway(
    fom: np.ndarray,
    rom: np.ndarray,
    occupancy: Optional[np.ndarray],
    level: float = ISO_LEVEL_DEFAULT,
    occ_lo: float = OCC_LO_DEFAULT,
    occ_hi: float = OCC_HI_DEFAULT,
    clip_normal=(0.0, 1.0, 0.0),
    origin=None,
    spacing=None,
    camera: Optional[dict] = None,
    window_size=(1920, 1560),
    margin: float = 0.18,
    zoom: float = 1.0,
    ensemble=None,
    occupancy_fine: Optional[np.ndarray] = None,
    upsample: int = CUTAWAY_UPSAMPLE,
    line_width: float = 6.0,
    trim: bool = True,
    ao_strength: float = 0.22,
    ao_length: float = 0.25,
) -> np.ndarray:
    """Nested-shell cut-away of the posterior occupancy ``P(y > level)``.

    The outer shell ``P = occ_lo`` is opened by removing the near quarter
    (cut by two vertical planes through the true centroid). The cut faces show
    the band ``occ_lo < P < occ_hi`` and the core ``P > occ_hi`` with the MAP
    (solid) and true (dashed) interfaces as lines. The cut faces are shaded,
    not lit: the face turned towards the camera is slightly brighter, and both
    darken towards the corner where they meet (``ao_strength`` = maximum
    darkening, ``ao_length`` = falloff as a fraction of the tumor size).
    Without ``occupancy`` the truth ``y > level`` is shown instead.

    Fields are cropped to the tumor (:func:`cutaway_crop`) and cubically
    interpolated by ``upsample``; the occupancy on that fine grid is
    ``occupancy_fine`` if given (:func:`upsample_occupancy` of the same crop),
    else computed from ``ensemble`` (draws ``(S, n, n, n)``) or from the coarse
    ``occupancy``. ``camera`` takes ``azimuth`` and ``elevation`` (see
    :data:`CUTAWAY_CAMERA`); ``zoom`` > 1 magnifies.
    """
    from scipy.ndimage import zoom as nd_zoom

    fom_v = np.asarray(fom, dtype=float)
    rom_v = np.asarray(rom, dtype=float)
    n = fom_v.shape[0]
    if occupancy is None and ensemble is not None:
        occupancy = occupancy_volume(ensemble, threshold=level)
    occ_v = None if occupancy is None else np.asarray(occupancy, dtype=float)
    origin, spacing = _domain_geom(n, origin, spacing)
    centre = centroid_physical(fom_v, level, origin, spacing)
    lo, hi = tumor_bounds(
        [fom_v, rom_v] + ([] if occ_v is None else [occ_v]),
        min(level, occ_lo),
        margin,
        origin,
        spacing,
    )
    span = float(np.max(np.maximum(hi - lo, 1e-9)))
    n1, n2, to_cam = _cutaway_frame(clip_normal, camera)

    pv = pyvista()
    if pv is None:
        surfaces = []
        if occ_v is not None:
            for iso_p, opacity in ((occ_lo, 0.22), (occ_hi, 0.30)):
                s = marching_surface(occ_v, iso_p, origin, spacing)
                if s is not None:
                    surfaces.append(
                        {
                            "verts": s[0],
                            "faces": s[1],
                            "color": C_BAND,
                            "opacity": opacity,
                        }
                    )
        s = marching_surface(rom_v, level, origin, spacing)
        if s is not None:
            surfaces.append(
                {"verts": s[0], "faces": s[1], "color": C_MAP, "opacity": 0.55}
            )
        s = marching_surface(fom_v, level, origin, spacing)
        if s is not None:
            surfaces.append(
                {
                    "verts": s[0],
                    "faces": s[1],
                    "color": C_TRUTH_FILL,
                    "opacity": 0.55,
                    "edgecolor": C_TRUE,
                    "linewidth": 0.15,
                }
            )
        clipped = [_clip_notch_mpl(s, n1, n2, centre) for s in surfaces]
        clipped = [s for s in clipped if s is not None]
        return _mpl_render(clipped, (lo, hi), _mpl_camera(to_cam), window_size)

    sl, i0, i1 = cutaway_crop(fom_v, rom_v, occ_v, level, occ_lo)
    fom_f = nd_zoom(fom_v[sl], upsample, order=3)
    rom_f = nd_zoom(rom_v[sl], upsample, order=3)
    o_f, s_f = _fine_geom(i0, i1, upsample, origin, spacing)
    occ_f = None
    if occ_v is not None:
        if occupancy_fine is not None:
            occ_f = np.asarray(occupancy_fine)
            if occ_f.shape != fom_f.shape:
                raise ValueError(
                    f"occupancy_fine has shape {occ_f.shape}, the crop {fom_f.shape}"
                )
        else:
            occ_f = upsample_occupancy(occ_v, sl, upsample, level, ensemble)

    pl = pv.Plotter(off_screen=True, window_size=window_size, lighting="light kit")
    pl.set_background("white")
    try:
        pl.enable_anti_aliasing("ssaa")
    except Exception:
        pass

    c = np.asarray(centre, dtype=float)
    vols = {"fom": fom_f, "rom": rom_f}
    if occ_f is not None:
        vols["occ"] = occ_f
    grid = _pv_grid(pv, vols, o_f, s_f)

    # Outer body: occupancy hull if available, otherwise the truth surface.
    if occ_f is not None:
        outer, outer_iso, outer_fill, rim = "occ", occ_lo, C_OCC_LO_FILL, C_OCC_RIM
    else:
        outer, outer_iso, outer_fill, rim = "fom", level, C_TRUTH_FILL, C_TRUE
    if float(np.nanmax(grid[outer])) > outer_iso:
        hull = grid.contour([outer_iso], scalars=outer, method="marching_cubes")
        dome = None
        if hull.n_points:
            # A light Taubin pass removes the terracing of the finite ensemble;
            # it preserves volume, so the cut rim stays on the faces.
            hull = hull.smooth_taubin(n_iter=20, pass_band=0.1)
            dome = _remove_near_quarter(pv, hull, c, n1, n2)
        if dome is not None and dome.n_points:
            pl.add_mesh(
                dome,
                color=outer_fill,
                ambient=0.40,
                diffuse=0.60,
                specular=0.10,
                specular_power=30.0,
                smooth_shading=True,
            )

    # Cut faces, shaded so that the two planes read as a fold.
    lift = 0.05 * float(min(s_f))
    facing = {id(na): float(na @ to_cam) for na in (n1, n2)}
    f_max = max(max(facing.values()), 1e-9)
    for na, nb in ((n1, n2), (n2, n1)):
        face = _exposed_face(grid, c, na, nb)
        if face is None:
            continue
        shade = dict(
            centre=c,
            nb=nb,
            plane_gain=0.86 + 0.14 * facing[id(na)] / f_max,
            ao_len=ao_length * span,
            ao_strength=ao_strength,
        )
        if occ_f is not None:
            band = face.clip_scalar(scalars="occ", value=occ_lo, invert=False)
            if band.n_points:
                core = band.clip_scalar(scalars="occ", value=occ_hi, invert=False)
                band = band.clip_scalar(scalars="occ", value=occ_hi, invert=True)
                if band.n_points:
                    _add_shaded_face(pl, _lift(band, lift * na), C_OCC_LO_FILL, **shade)
                if core.n_points:
                    _add_shaded_face(
                        pl, _lift(core, lift * na), C_OCC_CORE_FILL, **shade
                    )
        else:
            body = face.clip_scalar(scalars="fom", value=level, invert=False)
            if body.n_points:
                _add_shaded_face(pl, _lift(body, lift * na), C_TRUTH_FILL, **shade)

        for name, iso, color, lw, dashed in (
            (outer, outer_iso, rim, 0.6, False),
            ("rom", level, C_MAP, CUT_LINE_SCALE, False),
            ("fom", level, C_TRUE, CUT_LINE_SCALE, True),
        ):
            line = face.contour([iso], scalars=name)
            if line.n_points:
                if dashed:
                    line = _dashed_lines(line, period=0.07 * span)
                pl.add_mesh(
                    _lift(line, 3.0 * lift * na),
                    color=color,
                    line_width=lw * line_width,
                    lighting=False,
                )

    # Vertical edge where the two cut faces meet, drawn only across the band
    # (inside the core it would poke through the core surface).
    zs = o_f[2] + s_f[2] * np.arange(grid.dimensions[2] * 2) / 2.0
    pts = np.column_stack([np.full_like(zs, c[0]), np.full_like(zs, c[1]), zs])
    vals = np.asarray(pv.PolyData(pts).sample(grid)[outer])
    on = vals > outer_iso
    if occ_f is not None:
        on &= vals < occ_hi
    for idx in np.split(
        np.flatnonzero(on), np.flatnonzero(np.diff(np.flatnonzero(on)) > 1) + 1
    ):
        if idx.size > 1:
            pl.add_mesh(
                pv.lines_from_points(pts[idx] + 3.0 * lift * (n1 + n2)),
                color=rim,
                line_width=0.6 * line_width,
                lighting=False,
            )

    pl.enable_parallel_projection()
    pl.camera_position = [tuple(c + 4.0 * span * to_cam), tuple(c), (0.0, 0.0, 1.0)]
    pl.camera.parallel_scale = 0.55 * span / max(zoom, 1e-6)
    pl.reset_camera_clipping_range()
    img = _screenshot(pl)
    return _trim_white(img) if trim else img
