"""Case figures (3D): predictive uncertainty as slices, radial profiles and a cut-away.

``case{A,B}_uncertainty_slices.pdf``, one column per time ``figures.slice_idx``:

1. slice through the true tumor at its centroid at the last plotted time
   (index axis 1 held fixed, one plane for all columns so that they show the
   growth), cropped to the tumor: true (dashed) and MAP (solid) interfaces at
   ``figures.interface_level`` and the pointwise occupancy band
   ``P(y > level) in (0.05, 0.95)`` of the posterior predictive;
2. profiles of ``y`` averaged over spherical shells about the true centroid:
   truth, MAP and the 5-95% band of the posterior draws' profiles, with the
   level (shells with fewer than 12 voxels are left blank).

``case_AB_cutaway.pdf``: :func:`render3d.render_cutaway` of both cases at the
last plotted time, side by side.

Ported from ``plot_uncertainty_propagation_3d_slices.py``. The arrays are
computed by ``figure-data`` with :class:`EnsembleSummary` and
:func:`case_panels`; the renderers read only those files.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..io import write_json
from ..paths import figure_data_dir, figures_dir
from . import render3d as r3
from . import style
from .style import LEGEND_PT, LINEWIDTH_IN, TITLE_PT

CASES = ("caseA", "caseB")
OCC_LO, OCC_HI = r3.OCC_LO_DEFAULT, r3.OCC_HI_DEFAULT
FIELD = "y"
# Index axis held fixed to form the slice plane (the tumor's largest section).
SLICE_AXIS = 1
CROP_MARGIN = 0.18
N_RADIAL_BINS = 60
RADIAL_REACH = 1.7  # profiles out to this multiple of the true tumor radius
MIN_BIN_COUNT = 12  # shells near r = 0 hold too few voxels to average
FIG_WIDTH = 8.2
ROW_SLICE_H = 2.05
ROW_PROFILE_H = 1.75
LEGEND_H = 0.5
CUTAWAY_PX = (1920, 1560)
CUTAWAY_FIGSIZE = (LINEWIDTH_IN, 3.15)
# Raster resolution of the cut-away images in the PDF (savefig dpi of the
# original script).
RASTER_DPI = 300


def _rc():
    """rcParams of the original script (inherited from the isosurface script)."""
    return {
        **style.rcparams(),
        "axes.titlesize": "large",
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.h_pad": 0.02,
        "figure.constrained_layout.w_pad": 0.02,
        "axes.linewidth": 0.6,
        "savefig.dpi": RASTER_DPI,
    }


def _text(s: str) -> str:
    """LaTeX-only markup removed when text is not set with LaTeX."""
    if style.usetex():
        return s
    return s.replace(r"\footnotesize ", "").replace(r"\,mm", " mm").replace(r"\%", "%")


def axis_names(cfg) -> tuple[str, str, str]:
    """Physical axis along each index axis of the volumes (Q38)."""
    return ("z", "y", "x") if cfg.data.axis_order == "legacy_zyx" else ("x", "y", "z")


# --------------------------------------------------------------------------- #
# Figure data
# --------------------------------------------------------------------------- #


def in_plane_axes(axis: int) -> tuple[int, int]:
    return tuple(a for a in (0, 1, 2) if a != axis)


def take_slice(vol: np.ndarray, axis: int, idx: int) -> np.ndarray:
    """Slice at ``idx`` along ``axis``, as ``[row, col]`` for ``contour``."""
    return np.take(np.asarray(vol), idx, axis=axis).T


def radial_profile_matrix(n: int, centre, coords, n_bins: int, r_max: float):
    """Sparse operator averaging a flat ``n^3`` field over spherical shells."""
    from scipy import sparse

    gx, gy, gz = np.meshgrid(coords, coords, coords, indexing="ij")
    r = np.sqrt(
        (gx - centre[0]) ** 2 + (gy - centre[1]) ** 2 + (gz - centre[2]) ** 2
    ).ravel()
    edges = np.linspace(0.0, r_max, n_bins + 1)
    bin_idx = np.clip(np.digitize(r, edges) - 1, 0, n_bins - 1)
    inside = r <= r_max
    bin_idx = bin_idx[inside]
    cols = np.nonzero(inside)[0]
    counts = np.bincount(bin_idx, minlength=n_bins).astype(float)
    safe = np.where(counts == 0, 1.0, counts)
    op = sparse.csr_matrix((1.0 / safe[bin_idx], (bin_idx, cols)), shape=(n_bins, n**3))
    return op, 0.5 * (edges[:-1] + edges[1:]), counts


def equivalent_radius(vol: np.ndarray, level: float, cell_volume: float) -> float:
    """Radius of the sphere with the volume of ``{vol > level}``."""
    count = int((np.asarray(vol) > level).sum())
    if count == 0:
        return 0.0
    return float((3.0 * count * cell_volume / (4.0 * np.pi)) ** (1.0 / 3.0))


def radial_operator(fom: np.ndarray, level: float, origin, spacing) -> dict:
    """Shell-averaging operator about the centroid of ``fom > level``."""
    n = fom.shape[0]
    coords = r3.grid_coords(n, origin, spacing)
    h = float(coords[1] - coords[0])
    r_true = equivalent_radius(fom, level, h**3)
    centre = r3.centroid_physical(fom, level, origin, spacing)
    op, r_mid, counts = radial_profile_matrix(
        n, centre, coords, N_RADIAL_BINS, max(RADIAL_REACH * r_true, 4.0 * h)
    )
    return {
        "op": op,
        "r_mid": r_mid,
        "sparse": counts < MIN_BIN_COUNT,
        "r_true": r_true,
    }


class EnsembleSummary:
    """Posterior-draw summaries at the plotted times, accumulated chunk by chunk.

    Keeps the occupancy counts ``#{y > level}``, the shell-averaged profile of
    every draw and the draws at the last time (float32, for the cut-away), so
    the full ensemble of 3D fields is never held in memory.
    """

    def __init__(self, fom, level: float, origin, spacing, n_draws: int):
        self.level = float(level)
        self.shape = fom[0].shape
        self.radial = [radial_operator(f, level, origin, spacing) for f in fom]
        size = int(np.prod(self.shape))
        self.hits = np.zeros((len(fom), size))
        self.profiles = np.empty((len(fom), n_draws, N_RADIAL_BINS))
        self.last = np.empty((n_draws, size), dtype=np.float32)
        self.count = 0

    def add(self, fields) -> None:
        """``fields``: ``(b, n_times, n^3)`` draws at the plotted times."""
        f = np.asarray(fields, dtype=np.float64)
        s = slice(self.count, self.count + f.shape[0])
        for j, rad in enumerate(self.radial):
            self.hits[j] += np.count_nonzero(f[:, j] > self.level, axis=0)
            self.profiles[j, s] = (rad["op"] @ f[:, j].astype(np.float32).T).T
        self.last[s] = f[:, -1]
        self.count = s.stop

    def occupancy(self) -> np.ndarray:
        """``P(y > level)`` per time, ``(n_times, n, n, n)``."""
        return (self.hits / self.count).reshape(-1, *self.shape)

    def profile_band(self) -> np.ndarray:
        """5% and 95% percentiles of the draws' profiles, ``(2, n_times, bins)``."""
        return np.percentile(self.profiles[:, : self.count], [5.0, 95.0], axis=1)

    def last_draws(self):
        return (v.reshape(self.shape) for v in self.last[: self.count])


def case_panels(fom, rom, summary: EnsembleSummary, level: float, origin, spacing):
    """Slices, crop box and radial profiles of one case (arrays for ``savez``)."""
    n = fom[0].shape[0]
    coords = r3.grid_coords(n, origin, spacing)
    h = float(coords[1] - coords[0])
    occ = summary.occupancy()
    centre_last = r3.centroid_physical(fom[-1], level, origin, spacing)
    plane = int(np.clip(round((centre_last[SLICE_AXIS] - coords[0]) / h), 0, n - 1))
    lo, hi = r3.tumor_bounds(
        list(fom) + list(rom) + list(occ), level, CROP_MARGIN, origin, spacing
    )
    band = summary.profile_band()

    def _profiles(prof):
        out = np.array(prof, dtype=float)
        for j, rad in enumerate(summary.radial):
            out[j, rad["sparse"]] = np.nan
        return out

    def _slices(vols):
        return np.stack([take_slice(v, SLICE_AXIS, plane) for v in vols])

    return {
        "coords": coords,
        "plane_idx": plane,
        "axes": np.asarray(in_plane_axes(SLICE_AXIS)),
        "lo": lo,
        "hi": hi,
        "fom_slice": _slices(fom),
        "map_slice": _slices(rom),
        "occ_slice": _slices(occ),
        "r_mid": np.stack([rad["r_mid"] for rad in summary.radial]),
        "prof_fom": _profiles(
            [rad["op"] @ f.ravel() for rad, f in zip(summary.radial, fom)]
        ),
        "prof_map": _profiles(
            [rad["op"] @ r.ravel() for rad, r in zip(summary.radial, rom)]
        ),
        "prof_lo": _profiles(band[0]),
        "prof_hi": _profiles(band[1]),
        "r_true": np.array([rad["r_true"] for rad in summary.radial]),
        "r_map": np.array([equivalent_radius(r, level, h**3) for r in rom]),
    }


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #


def _finite_max(a, default=-np.inf) -> float:
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return float(a.max()) if a.size else default


def plot_case_slices(d, level: float, path):
    coords = d["coords"]
    ax_r, ax_c = (int(a) for a in d["axes"])
    # Crop box, at least two cells wide (a one-voxel tumor on a coarse grid).
    mid = 0.5 * (d["lo"] + d["hi"])
    half = np.maximum(0.5 * (d["hi"] - d["lo"]), float(coords[1] - coords[0]))
    lo, hi = mid - half, mid + half
    n_cols = len(d["t_abs"])
    fig, axes = plt.subplots(
        2,
        n_cols,
        figsize=(FIG_WIDTH, ROW_SLICE_H + ROW_PROFILE_H + LEGEND_H),
        layout="constrained",
        squeeze=False,
    )
    X, Y = np.meshgrid(coords, coords, indexing="xy")
    prof_max = max(_finite_max(d["prof_hi"]), 1.0)
    for c in range(n_cols):
        t_day = float(d["t_days"][c])
        horizon = t_day - float(d["last_obs_day"])
        ax = axes[0, c]
        ax.set_title(
            _text(
                rf"$t = {t_day:.0f}\,\mathrm{{d}}$"
                "\n"
                rf"\footnotesize $+{horizon:.0f}\,\mathrm{{d}}$ after last obs."
            ),
            fontsize=9,
        )
        ax.contour(
            X,
            Y,
            d["map_slice"][c],
            levels=[level],
            colors=r3.C_MAP,
            linestyles="-",
            linewidths=1.5,
        )
        ax.contour(
            X,
            Y,
            d["fom_slice"][c],
            levels=[level],
            colors=r3.C_TRUE,
            linestyles="--",
            linewidths=1.2,
        )
        # Band last, so that it stays on top of the interfaces.
        ax.contourf(
            X,
            Y,
            d["occ_slice"][c],
            levels=[OCC_LO, OCC_HI],
            colors=[r3.C_BAND],
            alpha=0.45,
            zorder=3,
        )
        ax.set_xlim(lo[ax_r], hi[ax_r])
        ax.set_ylim(lo[ax_c], hi[ax_c])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)
            spine.set_color("0.7")

        axp = axes[1, c]
        r_mid = d["r_mid"][c]
        axp.plot(r_mid, d["prof_map"][c], color=r3.C_MAP, ls="-", lw=1.5)
        axp.plot(r_mid, d["prof_fom"][c], color=r3.C_TRUE, ls="--", lw=1.2)
        axp.fill_between(
            r_mid,
            d["prof_lo"][c],
            d["prof_hi"][c],
            color=r3.C_BAND,
            alpha=0.35,
            linewidth=0,
            zorder=3,
        )
        axp.axhline(level, color="0.45", ls=":", lw=0.8)
        axp.set_xlim(0.0, float(r_mid[-1]))
        axp.set_ylim(0.0, 1.05 * prof_max)
        axp.set_xlabel(r"radius (mm)", fontsize=8)
        axp.tick_params(labelsize=7)
        if c > 0:
            axp.set_yticklabels([])

    # Scale bar on the first slice (the domain box is cropped away).
    span = hi[ax_r] - lo[ax_r]
    bar = 10.0 if span > 25.0 else 5.0
    x0 = lo[ax_r] + 0.08 * span
    y0 = lo[ax_c] + 0.08 * (hi[ax_c] - lo[ax_c])
    axes[0, 0].plot(
        [x0, x0 + bar], [y0, y0], color="0.2", lw=1.6, solid_capstyle="butt"
    )
    axes[0, 0].text(
        x0 + bar / 2.0,
        y0 + 0.03 * (hi[ax_c] - lo[ax_c]),
        _text(rf"{bar:.0f}\,mm"),
        ha="center",
        va="bottom",
        fontsize=7,
        color="0.2",
    )
    axes[0, 0].set_ylabel("Mid-plane slice", fontsize=8.5)
    axes[1, 0].set_ylabel(rf"Radial profile  ${FIELD}$", fontsize=8.5)
    legend = [
        Line2D([0], [0], color=r3.C_MAP, lw=1.5, ls="-", label="MAP interface"),
        Line2D([0], [0], color=r3.C_TRUE, lw=1.2, ls="--", label="True interface"),
        Patch(
            facecolor=r3.C_BAND,
            alpha=0.45,
            edgecolor="none",
            label=_text(
                rf"HMC $P({FIELD}>{level:g})\in({OCC_LO:g},{OCC_HI:g})$ "
                r"/ 5--95\% profile band"
            ),
        ),
        Line2D(
            [0],
            [0],
            color="0.45",
            lw=0.8,
            ls=":",
            label=rf"detectability $\bar{{{FIELD}}}={level:g}$",
        ),
    ]
    fig.legend(handles=legend, loc="outside lower center", ncol=4, frameon=False)
    path = style.save(fig, path)
    plt.close(fig)
    return path


def render_slices(cfg):
    level = cfg.figures.interface_level
    names = axis_names(cfg)
    paths, meta = [], {"interface_level": level, "occupancy_band": [OCC_LO, OCC_HI]}
    with plt.rc_context(_rc()):
        for tag in CASES:
            d = dict(np.load(figure_data_dir(cfg) / f"{tag}_uncertainty_slices.npz"))
            paths.append(
                plot_case_slices(
                    d, level, figures_dir(cfg) / f"{tag}_uncertainty_slices.pdf"
                )
            )
            ax_r, ax_c = (int(a) for a in d["axes"])
            meta[tag] = {
                "t_abs": d["t_abs"].tolist(),
                "t_days": d["t_days"].tolist(),
                "n_propagated": int(d["n_propagated"]),
                "slice_plane": {
                    "normal": names[SLICE_AXIS],
                    "index": int(d["plane_idx"]),
                    "coordinate": float(d["coords"][int(d["plane_idx"])]),
                    "horizontal": names[ax_r],
                    "vertical": names[ax_c],
                },
                "equivalent_radius_truth": d["r_true"].tolist(),
                "equivalent_radius_map": d["r_map"].tolist(),
            }
    write_json(figures_dir(cfg) / "uncertainty_slices.json", meta)
    return paths


def _cutaway_legend(level):
    return [
        Line2D([0], [0], color=r3.C_TRUE, lw=2.0, ls="--", label="Truth"),
        Line2D([0], [0], color=r3.C_MAP, lw=2.0, label="MAP"),
        Patch(
            facecolor=r3.C_OCC_LO_FILL,
            edgecolor="none",
            label=rf"$P({FIELD}>{level:g})>{OCC_LO:g}$",
        ),
        Patch(
            facecolor=r3.C_OCC_HI_FILL,
            edgecolor="none",
            label=rf"$P({FIELD}>{level:g})>{OCC_HI:g}$",
        ),
    ]


def render_case_cutaway(cfg):
    level = cfg.figures.interface_level
    images, titles = [], []
    for tag in CASES:
        d = np.load(figure_data_dir(cfg) / f"{tag}_cutaway.npz")
        origin, spacing = r3.grid_geometry(cfg.problem.domain, d["fom"].shape[0])
        images.append(
            r3.render_cutaway(
                d["fom"],
                d["map"],
                d["occ"],
                level=level,
                occ_lo=OCC_LO,
                occ_hi=OCC_HI,
                origin=origin,
                spacing=spacing,
                camera=r3.CUTAWAY_CAMERA,
                window_size=CUTAWAY_PX,
                margin=CROP_MARGIN,
                occupancy_fine=d["occ_fine"],
            )
        )
        titles.append(rf"Case {tag[-1]}, $t = {float(d['t_days']):.0f}\,\mathrm{{d}}$")
    with plt.rc_context(_rc()):
        fig, axes = plt.subplots(1, 2, figsize=CUTAWAY_FIGSIZE, layout="constrained")
        for ax, img, title in zip(axes, images, titles):
            ax.imshow(img)
            ax.set_axis_off()
            ax.set_title(title, fontsize=TITLE_PT, pad=4)
        fig.legend(
            handles=_cutaway_legend(level),
            loc="outside lower center",
            ncol=4,
            frameon=False,
            fontsize=LEGEND_PT,
        )
        path = style.save(fig, figures_dir(cfg) / "case_AB_cutaway.pdf", dpi=RASTER_DPI)
        plt.close(fig)
    return [path]


def render(cfg):
    """Both slice figures and the cut-away pair."""
    return render_slices(cfg) + render_case_cutaway(cfg)
