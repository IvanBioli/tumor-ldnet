"""Forward comparison (3D): FOM, surrogate and error as quarter cut-aways.

``comparison_{best,worst}_cutaway.pdf``, for the best and worst test sample
by whole-trajectory NRMSE: 3 x 5 panels at five nominal days (0 to the end of
the horizon). Rows: FOM and surrogate, with the cut faces coloured by ``y``;
absolute error on the cut faces of the FOM tumor (log scale shared by both
figures). Orthographic view (:func:`render3d.render_field_cutaway`); every
panel of a figure shares the cut and the view (centroid and radius of the
final-time true tumor), so the growth reads at a fixed scale.

Ported from ``plot_forward_comparison_3d_cutaway.py``.
"""

from __future__ import annotations

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from ..io import write_json
from ..paths import figure_data_dir, figures_dir
from . import render3d as r3
from . import style
from .style import LABEL_PT, LINEWIDTH_IN, TICK_PT, TITLE_PT

PANEL_PX = (520, 520)
VIEW_MARGIN = 1.35  # view half-height / final-time tumor radius
ROW_IN = 1.12
LEGEND_IN = 0.3
C_SHELL = "#A6CEE3"  # light blue: off both the Greys field scale and the Reds error scale
VIEW_CAMERA = {"azimuth": 20.0, "elevation": 42.0}
# Raster resolution of the panels in the PDF (savefig dpi of the original).
RASTER_DPI = 300


def _rc():
    """The original script kept matplotlib's default sizes (all set explicitly)."""
    return {
        **style.rcparams(),
        "axes.titlesize": "large",
        "xtick.labelsize": "medium",
        "ytick.labelsize": "medium",
        "legend.fontsize": "medium",
    }


def error_limits(data) -> tuple[float, float]:
    """Log-scale limits of ``|FOM - surrogate|`` shared by the figures."""
    errs = np.concatenate([np.abs(d["fom"] - d["rom"]).ravel() for d in data])
    pos = errs[errs > 0]
    vmin = max(float(np.percentile(pos, 1)), 1e-5) if pos.size else 1e-5
    vmax = float(errs.max())
    return vmin, vmax if vmax > vmin else 10.0 * vmin


def shared_view(fom_last, level, origin, spacing) -> tuple[np.ndarray, float]:
    """Cut centre and view half-height from the final-time true tumor."""
    mask = np.asarray(fom_last) > level
    h = float(spacing[0])
    if not mask.any():
        n = mask.shape[0]
        return r3.centroid_physical(fom_last, level, origin, spacing), 0.25 * h * n
    idx = np.array(np.nonzero(mask), dtype=float)
    centre = np.asarray(origin) + idx.mean(axis=1) * np.asarray(spacing)
    radius = 0.5 * h * float(np.max(idx.max(axis=1) - idx.min(axis=1)))
    return centre, VIEW_MARGIN * max(radius, h)


def plot_sample(d, level, err_lim, origin, spacing, path):
    fom = np.asarray(d["fom"], dtype=float)
    rom = np.asarray(d["rom"], dtype=float)
    n_cols = fom.shape[0]
    centre, half = shared_view(fom[-1], level, origin, spacing)
    view = dict(
        cut_centre=centre,
        view_half=half,
        window_size=PANEL_PX,
        level=level,
        origin=origin,
        spacing=spacing,
        camera=VIEW_CAMERA,
    )
    fig, axes = plt.subplots(
        3,
        n_cols,
        figsize=(LINEWIDTH_IN, 3 * ROW_IN + LEGEND_IN),
        layout="constrained",
        squeeze=False,
    )
    for c in range(n_cols):
        imgs = (
            r3.render_field_cutaway(fom[c], shell_color=C_SHELL, **view),
            r3.render_field_cutaway(rom[c], shell_color=C_SHELL, **view),
            r3.render_field_cutaway(
                fom[c],
                scalars=np.abs(fom[c] - rom[c]),
                cmap="Reds",
                clim=err_lim,
                log_scale=True,
                shell_color=C_SHELL,
                **view,
            ),
        )
        for r, img in enumerate(imgs):
            ax = axes[r, c]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("0.7")
                spine.set_linewidth(0.8)
        axes[0, c].set_title(
            rf"$t = {int(d['times_days'][c]):d}\,\mathrm{{d}}$",
            fontsize=TITLE_PT,
            pad=3,
        )
    for r, label in enumerate(("FOM", "Surrogate", "Absolute error")):
        axes[r, 0].set_ylabel(label, fontsize=LABEL_PT)
    sm_y = plt.cm.ScalarMappable(cmap="Greys", norm=mcolors.Normalize(0.0, 1.0))
    cb = fig.colorbar(sm_y, ax=axes[:2, -1].tolist(), fraction=0.05, pad=0.02)
    cb.set_label(r"$y$", fontsize=LABEL_PT)
    cb.ax.tick_params(labelsize=TICK_PT)
    sm_e = plt.cm.ScalarMappable(cmap="Reds", norm=mcolors.LogNorm(*err_lim))
    cb = fig.colorbar(sm_e, ax=axes[2, -1], fraction=0.05, pad=0.02)
    cb.set_label("Absolute error", fontsize=LABEL_PT)
    cb.ax.tick_params(labelsize=TICK_PT)
    path = style.save(fig, path, dpi=RASTER_DPI)
    plt.close(fig)
    return path, {"cut_centre": centre.tolist(), "view_half": half}


def render(cfg):
    level = cfg.figures.interface_level
    data = {
        tag: dict(np.load(figure_data_dir(cfg) / f"comparison_{tag}_cutaway.npz"))
        for tag in ("best", "worst")
    }
    err_lim = error_limits(data.values())
    paths, meta = [], {"interface_level": level, "error_limits": list(err_lim)}
    with plt.rc_context(_rc()):
        for tag, d in data.items():
            origin, spacing = r3.grid_geometry(cfg.problem.domain, d["fom"].shape[1])
            path, view = plot_sample(
                d,
                level,
                err_lim,
                origin,
                spacing,
                figures_dir(cfg) / f"comparison_{tag}_cutaway.pdf",
            )
            paths.append(path)
            meta[tag] = {
                "sample": int(d["sample"]),
                "nrmse": float(d["nrmse"]),
                "t_idx": d["t_idx"].tolist(),
                "times_days": d["times_days"].tolist(),
                **view,
            }
    write_json(figures_dir(cfg) / "comparison_cutaway.json", meta)
    return paths
