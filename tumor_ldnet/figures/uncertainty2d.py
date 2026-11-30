"""Case figures (2D): surrogate accuracy and predictive interface uncertainty.

Per case, a 3 x 5 panel figure at five times after the last observation:

1. FOM field with the MAP interface (red);
2. ``|FOM - surrogate(MAP)|`` on a linear scale shared by both cases;
3. the pointwise 90% occupancy band of the posterior predictive (the region
   where ``P(y > level)`` is in (0.05, 0.95), between the quantile level sets
   ``{q_0.05 = level}`` and ``{q_0.95 = level}``), with the MAP and true
   interfaces. Optional magnified insets (``figures.band_insets``, which
   defaults to ``figures.zoom_insets``).

Fields are drawn with Gouraud shading, rasterized at 600 dpi.
"""

from __future__ import annotations

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..io import write_json
from ..paths import figure_data_dir, figures_dir
from . import style
from .style import LABEL_PT, TICK_PT, TITLE_PT, snapshot_figsize

VIEW_PAD = 0.5
BAND_INSET_SIZE = 0.32
BAND_INSET_MARGIN = 0.02
BAND_INSET_WINDOW = 0.11
LW_MAP = 1.3
LW_TRUE = 1.1
LW_BAND_EDGE = 0.6
Z_BAND = 3
BAND_UPSAMPLE = 8
FIELD_UPSAMPLE = 2
ERROR_UPSAMPLE = 4
CONTOUR_UPSAMPLE = 8
ROW_HEIGHT = 1.18
LEGEND_HEIGHT = 0.38
SHADING = "gouraud"
C_MAP_BOUNDARY = "#D62728"
C_TRUE_BOUNDARY = "black"
C_BAND = "#2166ac"
CMAP_PHI = "Greys"
CMAP_ERR = mcolors.LinearSegmentedColormap.from_list(
    "err_white", ["#ffffff", "#fdd0c0", "#fc8a6a", "#e0341a", "#99000d"]
)


def figsize_for(n_rows):
    return (snapshot_figsize(3)[0], ROW_HEIGHT * n_rows + LEGEND_HEIGHT)


def _rc():
    return {
        **style.rcparams(),
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.h_pad": 0.02,
        "figure.constrained_layout.w_pad": 0.02,
        "axes.linewidth": 1.0,
    }


def band_fields(q_lo, q_hi, q_med, level):
    return {
        "q_lo": q_lo,
        "q_hi": q_hi,
        "q_med": q_med,
        "indicator": np.minimum(q_hi - level, level - q_lo),
    }


def _upsample_field(X, Y, Z, factor=BAND_UPSAMPLE):
    """Bilinear upsampling on a structured grid (display only)."""
    if factor <= 1:
        return X, Y, np.asarray(Z, dtype=float)
    from scipy.interpolate import RegularGridInterpolator

    y1d, x1d = np.asarray(Y[:, 0], dtype=float), np.asarray(X[0, :], dtype=float)
    Z = np.asarray(Z, dtype=float)
    iy, ix = np.argsort(y1d), np.argsort(x1d)
    y_s, x_s = y1d[iy], x1d[ix]
    Z_s = Z[np.ix_(iy, ix)]
    y_f = np.linspace(y_s[0], y_s[-1], (y_s.size - 1) * factor + 1)
    x_f = np.linspace(x_s[0], x_s[-1], (x_s.size - 1) * factor + 1)
    interp = RegularGridInterpolator(
        (y_s, x_s), Z_s, bounds_error=False, fill_value=None
    )
    YY, XX = np.meshgrid(y_f, x_f, indexing="ij")
    Zf = interp(np.column_stack([YY.ravel(), XX.ravel()])).reshape(YY.shape)
    if y1d[0] > y1d[-1]:
        YY, XX, Zf = YY[::-1], XX[::-1], Zf[::-1]
    if x1d[0] > x1d[-1]:
        YY, XX, Zf = YY[:, ::-1], XX[:, ::-1], Zf[:, ::-1]
    return XX, YY, Zf


def _contour_interface(ax, X, Y, Z, **kwargs):
    Xu, Yu, Zu = _upsample_field(X, Y, Z, factor=CONTOUR_UPSAMPLE)
    ax.contour(Xu, Yu, Zu, **kwargs)


def draw_occupancy_band(ax, X, Y, bf, level):
    Xu, Yu, q_lo_u = _upsample_field(X, Y, bf["q_lo"])
    _, _, q_hi_u = _upsample_field(X, Y, bf["q_hi"])
    signed = np.minimum(q_hi_u - level, level - q_lo_u)
    if float(np.nanmax(signed)) <= 0.0:
        return
    ax.contourf(
        Xu,
        Yu,
        signed,
        levels=[0.0, float(np.nanmax(signed))],
        colors=[C_BAND],
        alpha=0.45,
        zorder=Z_BAND,
    )
    for q in (q_lo_u, q_hi_u):
        ax.contour(
            Xu,
            Yu,
            q,
            levels=[level],
            colors=[C_BAND],
            linewidths=LW_BAND_EDGE,
            alpha=0.85,
            zorder=Z_BAND,
        )


def view_box(X, Y, masks, pad=VIEW_PAD):
    """Square window around the union of the masks, clipped to the domain."""
    union = np.zeros_like(masks[0], dtype=bool)
    for m in masks:
        union |= np.asarray(m, dtype=bool)
    if not union.any():
        return float(X.min()), float(X.max()), float(Y.min()), float(Y.max())
    xs, ys = X[union], Y[union]
    x0, x1, y0, y1 = float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())
    half = 0.5 * max(x1 - x0, y1 - y0) * (1.0 + 2.0 * pad)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    return (
        max(cx - half, float(X.min())),
        min(cx + half, float(X.max())),
        max(cy - half, float(Y.min())),
        min(cy + half, float(Y.max())),
    )


def _inset_candidates():
    s, m = BAND_INSET_SIZE, BAND_INSET_MARGIN
    lo, hi = m, 1.0 - m - s
    corners = [(hi, lo), (hi, hi), (lo, lo), (lo, hi)]
    steps = np.linspace(lo, hi, 7)
    grid = [(fx, fy) for fx in steps for fy in steps if (fx, fy) not in corners]
    return [(fx, fy, s, s) for fx, fy in corners + grid]


def _rect_to_data(rect, box):
    x0, x1, y0, y1 = box
    fx, fy, w, h = rect
    return (
        x0 + fx * (x1 - x0),
        x0 + (fx + w) * (x1 - x0),
        y0 + fy * (y1 - y0),
        y0 + (fy + h) * (y1 - y0),
    )


def _inset_rect(X, Y, fom_c, rom_c, bf, box, level):
    from scipy.ndimage import binary_dilation, binary_erosion

    def _edge(m):
        return m & ~binary_erosion(m)

    lines = (bf["indicator"] > 0) | _edge(fom_c > level) | _edge(rom_c > level)
    mask = binary_dilation(lines, iterations=2)
    scored = []
    for rect in _inset_candidates():
        a0, a1, b0, b1 = _rect_to_data(rect, box)
        count = int(
            np.count_nonzero(mask & (X >= a0) & (X <= a1) & (Y >= b0) & (Y <= b1))
        )
        scored.append((count, rect))
    # Keep the inset in the lower-right corner across panels. Move it only when
    # that corner covers the interface and another corner is clearly clearer.
    preferred = _inset_candidates()[0]
    preferred_count = next(count for count, rect in scored if rect == preferred)
    best_count, best = min(scored, key=lambda item: item[0])
    if preferred_count <= best_count + 4:
        return preferred
    return best


def _band_inset(ax, X, Y, fom_c, rom_c, bf, box, rect, level):
    from contourpy import LineType, contour_generator

    x0, x1, y0, y1 = box
    half = 0.5 * BAND_INSET_WINDOW * (x1 - x0)
    a0, a1, b0, b1 = _rect_to_data(rect, box)
    centre = np.array([0.5 * (a0 + a1), 0.5 * (b0 + b1)])
    lines = contour_generator(x=X, y=Y, z=rom_c, line_type=LineType.Separate).lines(
        level
    )
    pts = np.concatenate([np.asarray(v, float) for v in lines]) if lines else None
    if pts is None or not len(pts):
        return
    clear = (
        (pts[:, 0] < a0 - half)
        | (pts[:, 0] > a1 + half)
        | (pts[:, 1] < b0 - half)
        | (pts[:, 1] > b1 + half)
    )
    if np.any(clear):
        pts = pts[clear]
    cx, cy = pts[np.argmin(np.hypot(*(pts - centre).T))]
    axins = ax.inset_axes(rect)
    axins.set_zorder(6)
    axins.set_facecolor("white")
    _contour_interface(
        axins,
        X,
        Y,
        rom_c,
        levels=[level],
        colors=[C_MAP_BOUNDARY],
        linewidths=LW_MAP,
        linestyles="-",
    )
    _contour_interface(
        axins,
        X,
        Y,
        fom_c,
        levels=[level],
        colors=[C_TRUE_BOUNDARY],
        linewidths=LW_TRUE,
        linestyles="--",
    )
    draw_occupancy_band(axins, X, Y, bf, level)
    axins.set_xlim(cx - half, cx + half)
    axins.set_ylim(cy - half, cy + half)
    axins.set_aspect("equal")
    axins.set_xticks([])
    axins.set_yticks([])
    for spine in axins.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color("0.35")
    ax.indicate_inset_zoom(axins, edgecolor="0.35", linewidth=0.5, alpha=0.9)


def plot_case(d, level, vmax_err, box, zoom_insets, path):
    X, Y = d["X"], d["Y"]
    fom, rom = d["fom"], d["map"]
    n_cols = fom.shape[0]
    err_norm = mcolors.Normalize(vmin=0.0, vmax=vmax_err)
    fig, axes = plt.subplots(
        3, n_cols, figsize=figsize_for(3), layout="constrained", squeeze=False
    )
    labels = [r"Reference Solution", r"Absolute Error", r"Interface uncertainty"]
    x0, x1, y0, y1 = box
    bands = []
    im_phi = im_err = None
    for col in range(n_cols):
        axes[0, col].set_title(
            rf"$t = {d['t_days'][col]:.0f}\,\mathrm{{d}}$", fontsize=TITLE_PT, pad=4
        )
        Xu, Yu, fu = _upsample_field(X, Y, fom[col], factor=FIELD_UPSAMPLE)
        im_phi = axes[0, col].pcolormesh(
            Xu,
            Yu,
            fu,
            cmap=CMAP_PHI,
            vmin=0.0,
            vmax=1.0,
            shading=SHADING,
            rasterized=True,
        )
        _contour_interface(
            axes[0, col],
            X,
            Y,
            rom[col],
            levels=[level],
            colors=[C_MAP_BOUNDARY],
            linewidths=LW_MAP,
            linestyles="-",
        )
        Xe, Ye, eu = _upsample_field(
            X, Y, np.abs(fom[col] - rom[col]), factor=ERROR_UPSAMPLE
        )
        im_err = axes[1, col].pcolormesh(
            Xe, Ye, eu, cmap=CMAP_ERR, norm=err_norm, shading=SHADING, rasterized=True
        )
        ax = axes[2, col]
        bf = band_fields(d["q_lo"][col], d["q_hi"][col], d["q_med"][col], level)
        _contour_interface(
            ax,
            X,
            Y,
            rom[col],
            levels=[level],
            colors=[C_MAP_BOUNDARY],
            linewidths=LW_MAP,
            linestyles="-",
        )
        _contour_interface(
            ax,
            X,
            Y,
            fom[col],
            levels=[level],
            colors=[C_TRUE_BOUNDARY],
            linewidths=LW_TRUE,
            linestyles="--",
        )
        draw_occupancy_band(ax, X, Y, bf, level)
        bands.append(bf)
    for r in range(3):
        axes[r, 0].set_ylabel(labels[r], fontsize=LABEL_PT)
        for c in range(n_cols):
            ax = axes[r, c]
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.8)
                spine.set_color("0.7")
    if zoom_insets:
        for c in range(n_cols):
            rect = _inset_rect(X, Y, fom[c], rom[c], bands[c], box, level)
            _band_inset(axes[2, c], X, Y, fom[c], rom[c], bands[c], box, rect, level)
    cb1 = fig.colorbar(
        im_phi, ax=axes[0, :].tolist(), fraction=0.032, pad=0.015, label=r"Solution"
    )
    cb2 = fig.colorbar(
        im_err,
        ax=axes[1, :].tolist(),
        fraction=0.032,
        pad=0.015,
        label=r"Absolute error",
    )
    for cb in (cb1, cb2):
        cb.ax.tick_params(labelsize=TICK_PT)
        cb.ax.yaxis.label.set_size(LABEL_PT)
    legend = [
        Line2D(
            [0], [0], color=C_TRUE_BOUNDARY, lw=LW_TRUE, ls="--", label="True interface"
        ),
        Line2D(
            [0], [0], color=C_MAP_BOUNDARY, lw=LW_MAP, ls="-", label="MAP interface"
        ),
        Patch(facecolor=C_BAND, alpha=0.45, edgecolor=C_BAND, label=r"HMC 90\% band"),
    ]
    fig.legend(handles=legend, loc="outside lower center", ncol=3, frameon=False)
    style.save(fig, path)
    plt.close(fig)


def render(cfg):
    level = cfg.figures.interface_level
    insets = cfg.figures.band_insets
    if insets is None:
        insets = cfg.figures.zoom_insets
    data = {
        t: dict(np.load(figure_data_dir(cfg) / f"{t}_uncertainty.npz"))
        for t in ("caseA", "caseB")
    }
    vmax_err = (
        max(float(np.abs(d["fom"] - d["map"]).max()) for d in data.values()) or 1e-6
    )
    masks = []
    for d in data.values():
        masks += [f > level for f in d["fom"]] + [f > level for f in d["map"]]
        masks += [
            band_fields(a, b, c, level)["indicator"] > 0
            for a, b, c in zip(d["q_lo"], d["q_hi"], d["q_med"])
        ]
    ref = data["caseA"]
    box = view_box(ref["X"], ref["Y"], masks)
    paths, meta = [], {"interface_level": level, "vmax_err": vmax_err, "box": list(box)}
    with plt.rc_context(_rc()):
        for tag, d in data.items():
            path = figures_dir(cfg) / f"{tag}_uncertainty_propagation.pdf"
            plot_case(d, level, vmax_err, box, insets, path)
            paths.append(path)
            map_err = [float(np.abs(a - b).max()) for a, b in zip(d["fom"], d["map"])]
            sur_err = [
                float(np.abs(a - b).max())
                for a, b in zip(d["fom"], d["true_surrogate"])
            ]
            meta[tag] = {
                "t_days": d["t_days"].tolist(),
                "max_abs_error_map": map_err,
                "max_abs_error_surrogate_true": sur_err,
            }
    write_json(figures_dir(cfg) / "uncertainty_propagation.json", meta)
    return paths
