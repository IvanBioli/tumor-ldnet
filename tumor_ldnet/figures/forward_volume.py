"""Case figure: posterior predictive of the tumor volume over time.

Each panel shows, for one case, the 90% and 50% central credible intervals
and the median of ``q_TV`` over the propagated posterior draws, the true
(FOM) trajectory and the observation times; shared axes for Case A and B.
With ``figures.zoom_insets`` an inset magnifies the end of the trajectory.
The combined figure ``case_AB_forward_cellularity.pdf`` is the one in the
paper.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from ..paths import figure_data_dir, figures_dir
from . import style
from .style import C_HMC, LEGEND_PT, LINEWIDTH_IN

FIGSIZE_SINGLE = (LINEWIDTH_IN, 2.45)
FIGSIZE_DOUBLE = (LINEWIDTH_IN, 2.7)
Y_PAD = 0.05
X_PAD_LEFT = 0.04
INSET_BOUNDS = (0.16, 0.51, 0.37, 0.42)
INSET_WINDOW = 0.06
C_TRUTH = "0.15"
C_OBS = "0.55"


def _rc():
    return {
        "text.usetex": style.usetex(),
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": "large",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": LEGEND_PT,
        "figure.figsize": FIGSIZE_SINGLE,
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.h_pad": 0.02,
        "figure.constrained_layout.w_pad": 0.02,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.grid": False,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "legend.frameon": False,
        "legend.handlelength": 1.7,
        "legend.handletextpad": 0.5,
        "legend.labelspacing": 0.35,
        "legend.borderaxespad": 0.3,
        "savefig.bbox": None,
        "savefig.pad_inches": 0.0,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.transparent": False,
    }


def _draw_bands(ax, volumes, true_volume, t_days, lw_scale=1.0):
    med = np.median(volumes, axis=0)
    q05, q95 = np.percentile(volumes, 5, axis=0), np.percentile(volumes, 95, axis=0)
    q25, q75 = np.percentile(volumes, 25, axis=0), np.percentile(volumes, 75, axis=0)
    ax.fill_between(t_days, q05, q95, color=C_HMC, alpha=0.15, lw=0, zorder=1)
    ax.fill_between(t_days, q25, q75, color=C_HMC, alpha=0.30, lw=0, zorder=2)
    (h_med,) = ax.plot(
        t_days, med, color=C_HMC, lw=1.5 * lw_scale, zorder=4, label="Median"
    )
    (h_true,) = ax.plot(
        t_days[: len(true_volume)],
        true_volume[: len(t_days)],
        color=C_TRUTH,
        ls=(0, (5, 1.6, 1, 1.6)),
        lw=1.1 * lw_scale,
        zorder=5,
        label="Truth",
    )
    return h_med, h_true


def _inset_window(data):
    """One time window and one y-range for every case inset.

    The window is the last fraction of the shared time axis. The y-range
    covers the posterior median and the truth, so a wide 90% band in one
    case does not flatten the other inset.
    """
    t_end = max(float(d["t_days"][-1]) for d in data.values())
    t_start = min(float(d["t_days"][0]) for d in data.values())
    t0 = t_end - INSET_WINDOW * (t_end - t_start)
    lo, hi = np.inf, -np.inf
    for d in data.values():
        t = np.asarray(d["t_days"], dtype=float)
        sel = t >= t0
        med = np.median(d["volumes"], axis=0)
        truth = np.asarray(d["true_volume"], dtype=float)
        n = min(len(truth), len(t))
        parts = [med[sel]]
        if np.any(sel[:n]):
            parts.append(truth[:n][sel[:n]])
        vals = np.concatenate(parts)
        lo, hi = min(lo, float(vals.min())), max(hi, float(vals.max()))
    pad = 0.12 * (hi - lo if hi > lo else max(abs(hi), 1.0))
    return (t0, t_end), (lo - pad, hi + pad)


def _draw_inset(ax, volumes, true_volume, t_days, xlim, ylim):
    axins = ax.inset_axes(INSET_BOUNDS)
    axins.set_facecolor("white")
    axins.set_zorder(6)
    _draw_bands(axins, volumes, true_volume, t_days, lw_scale=0.8)
    axins.set_xlim(*xlim)
    axins.set_ylim(*ylim)
    axins.xaxis.set_major_locator(MaxNLocator(nbins=3))
    axins.yaxis.set_major_locator(MaxNLocator(nbins=3))
    axins.tick_params(labelsize=7, pad=1, length=2)
    axins.yaxis.get_offset_text().set_fontsize(7)
    plt.setp(
        axins.get_xticklabels() + axins.get_yticklabels(),
        bbox=dict(facecolor="white", edgecolor="none", pad=0.5),
    )
    ax.indicate_inset_zoom(axins, edgecolor="0.35", linewidth=0.6, alpha=0.9)


def _draw_case(ax, d, ylim, xlim, y_label, zoom, inset_xlim=None, inset_ylim=None):
    h_med, h_true = _draw_bands(ax, d["volumes"], d["true_volume"], d["t_days"])
    for od in d["obs_days"]:
        ax.axvline(float(od), color=C_OBS, ls=(0, (1.2, 1.6)), lw=0.8, zorder=0)
    ax.set_xlabel("Time (days)")
    ax.set_ylabel(y_label)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.tick_params(pad=2)
    if zoom:
        _draw_inset(
            ax, d["volumes"], d["true_volume"], d["t_days"], inset_xlim, inset_ylim
        )
    return [
        Patch(facecolor=C_HMC, alpha=0.15, edgecolor="none", label=r"90\% CI"),
        Patch(facecolor=C_HMC, alpha=0.30, edgecolor="none", label=r"50\% CI"),
        h_med,
        h_true,
        Line2D(
            [0], [0], color=C_OBS, lw=0.8, ls=(0, (1.2, 1.6)), label=r"Observations"
        ),
    ]


def render(cfg):
    data = {
        t: dict(np.load(figure_data_dir(cfg) / f"{t}_forward_volume.npz"))
        for t in ("caseA", "caseB")
    }
    y_lo, y_hi, x_lo, x_hi = np.inf, -np.inf, np.inf, -np.inf
    for d in data.values():
        y_lo = min(
            y_lo,
            float(np.percentile(d["volumes"], 5, axis=0).min()),
            float(d["true_volume"].min()),
        )
        y_hi = max(
            y_hi,
            float(np.percentile(d["volumes"], 95, axis=0).max()),
            float(d["true_volume"].max()),
        )
        x_lo, x_hi = min(x_lo, float(d["t_days"][0])), max(x_hi, float(d["t_days"][-1]))
    pad = Y_PAD * (y_hi - y_lo + 1e-12)
    ylim, xlim = (y_lo - pad, y_hi + pad), (x_lo - X_PAD_LEFT * (x_hi - x_lo), x_hi)
    y_label = r"$q_{\mathrm{TV}}$ (mm$^%d$)" % cfg.problem.spatial_dim
    zoom = cfg.figures.zoom_insets
    inset_xlim, inset_ylim = _inset_window(data) if zoom else (None, None)
    paths = []
    with plt.rc_context(_rc()):
        for tag, d in data.items():
            fig, ax = plt.subplots(figsize=FIGSIZE_SINGLE, layout="constrained")
            ax.legend(
                handles=_draw_case(
                    ax, d, ylim, xlim, y_label, zoom, inset_xlim, inset_ylim
                ),
                loc="upper left",
            )
            paths.append(
                style.save(fig, figures_dir(cfg) / f"{tag}_forward_volume.pdf")
            )
            plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_DOUBLE, layout="constrained")
        for ax, (tag, d), title in zip(axes, data.items(), ("Case A", "Case B")):
            legend = _draw_case(
                ax, d, ylim, xlim, y_label, zoom, inset_xlim, inset_ylim
            )
            ax.set_title(title)
        fig.legend(handles=legend, loc="outside lower center", ncol=5)
        paths.append(
            style.save(fig, figures_dir(cfg) / "case_AB_forward_cellularity.pdf")
        )
        plt.close(fig)
    return paths
