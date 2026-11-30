"""Aggregate figures: best/worst comparison, accuracy boxplots, encoder corner plot."""

from __future__ import annotations

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..paths import figure_data_dir, figures_dir
from . import style
from .boxplots import (
    TITLE_CCC,
    TITLE_DICE,
    TITLE_NRMSE,
    TITLE_VOLUME,
    draw_forward_boxplots,
    draw_inversion_boxplots,
    write_box_stats,
)
from .style import COLOR_TEST, LABEL_PT, TICK_PT, TITLE_PT, snapshot_figsize

# Resolution of the raster parts (images, rasterized scatter) in the PDFs, as in
# the paper figures (figure.dpi of the original plotting script).
RASTER_DPI = 150


def comparison_best_worst(cfg):
    """FOM, surrogate and absolute error at five times (2D)."""
    data = {
        tag: np.load(figure_data_dir(cfg) / f"comparison_{tag}.npz")
        for tag in ("best", "worst")
    }
    errs = np.concatenate([np.abs(d["fom"] - d["rom"]).ravel() for d in data.values()])
    pos = errs[errs > 0]
    vmin = max(float(np.percentile(pos, 1)) if len(pos) > 0 else 1e-5, 1e-5)
    field_norm = mcolors.Normalize(vmin=0, vmax=1)
    err_norm = mcolors.LogNorm(vmin=vmin, vmax=float(errs.max()))
    lw = 1.0 if cfg.problem.family == "phasefield" else 0.8
    out = []
    for tag, d in data.items():
        fom, rom = d["fom"], d["rom"]
        err = np.abs(fom - rom)
        n_cols = fom.shape[0]
        with plt.rc_context(
            {
                "figure.constrained_layout.h_pad": 0.02,
                "figure.constrained_layout.w_pad": 0.02,
                "axes.linewidth": lw,
            }
        ):
            fig, axes = plt.subplots(
                3,
                n_cols,
                figsize=snapshot_figsize(3),
                layout="constrained",
                squeeze=False,
            )
        im_field = im_err = None
        for col in range(n_cols):
            ax0, ax1, ax2 = axes[0, col], axes[1, col], axes[2, col]
            im_field = ax0.imshow(
                fom[col],
                origin="lower",
                cmap="Greys",
                norm=field_norm,
                interpolation="bilinear",
            )
            ax1.imshow(
                rom[col],
                origin="lower",
                cmap="Greys",
                norm=field_norm,
                interpolation="bilinear",
            )
            im_err = ax2.imshow(
                err[col],
                origin="lower",
                cmap="Reds",
                norm=err_norm,
                interpolation="bilinear",
            )
            ax0.set_title(
                rf"$t = {d['times_days'][col]:.0f}\,\mathrm{{d}}$",
                fontsize=TITLE_PT,
                pad=4,
            )
            for ax in (ax0, ax1, ax2):
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_linewidth(lw)
                    spine.set_color("0.7")
        for row, label in enumerate(["FOM", "Surrogate", "Absolute error"]):
            axes[row, 0].set_ylabel(label, fontsize=LABEL_PT)
        cb1 = fig.colorbar(
            im_field,
            ax=axes[0:2, :].ravel().tolist(),
            fraction=0.032,
            pad=0.015,
            label=r"Solution",
        )
        cb2 = fig.colorbar(
            im_err,
            ax=axes[2, :].tolist(),
            fraction=0.032,
            pad=0.015,
            label=r"Absolute error",
        )
        for cb in (cb1, cb2):
            cb.ax.tick_params(labelsize=TICK_PT)
            cb.ax.yaxis.label.set_size(LABEL_PT)
        out.append(
            style.save(fig, figures_dir(cfg) / f"comparison_{tag}.pdf", dpi=RASTER_DPI)
        )
        plt.close(fig)
    return out


def boxplot_forward(cfg):
    """Per-sample NRMSE, 1 - Dice, 1 - CCC and e_TV (time means), train vs test."""
    tr = pd.read_csv(figure_data_dir(cfg) / "forward_metrics_train.csv")
    te = pd.read_csv(figure_data_dir(cfg) / "forward_metrics_test.csv")
    fig = draw_forward_boxplots(
        [
            (TITLE_NRMSE, "log", tr["nrmse_mean"].values, te["nrmse_mean"].values),
            (TITLE_DICE, "complement", tr["dice_mean"].values, te["dice_mean"].values),
            (TITLE_CCC, "complement", tr["ccc_mean"].values, te["ccc_mean"].values),
            (TITLE_VOLUME, "zero", tr["etv_mean"].values, te["etv_mean"].values),
        ]
    )
    path = style.save(fig, figures_dir(cfg) / "boxplot_mean.pdf")
    write_box_stats(fig, figures_dir(cfg) / "boxplot_mean_stats.csv")
    plt.close(fig)
    return [path]


def boxplot_inversion(cfg):
    """1 - Dice, 1 - CCC and e_TV at the final time of the aggregate MAPs, per noise level."""
    df = pd.read_csv(figure_data_dir(cfg) / "inversion_metrics.csv")
    levels = [nl for nl in sorted(df["noise_std"].unique()) if nl != 0]
    groups = [(rf"${nl:g}$", df[df["noise_std"] == nl]) for nl in levels]
    panels = [
        ("dice_final", COLOR_TEST, "complement", TITLE_DICE),
        ("ccc_final", COLOR_TEST, "complement", TITLE_CCC),
        ("volume_rel_error_final", COLOR_TEST, "zero", TITLE_VOLUME),
    ]
    fig = draw_inversion_boxplots(groups, panels)
    path = style.save(fig, figures_dir(cfg) / "boxplot_inversion_final.pdf")
    write_box_stats(fig, figures_dir(cfg) / "boxplot_inversion_final_stats.csv")
    plt.close(fig)
    return [path]


def encoder_corner(cfg):
    """Corner plot of the encoder error at noise 0.1 with the fitted Gaussian."""
    from scipy.stats import multivariate_normal, norm

    d = np.load(figure_data_dir(cfg) / "encoder_errors.npz")
    errs, mu, cov, sigma = d["errors"], d["mu"], d["cov"], float(d["sigma"])
    std_d = np.sqrt(np.diag(cov))
    outer = np.outer(std_d, std_d)
    outer[outer == 0] = 1.0
    corr = cov / outer
    K = errs.shape[1]
    fig, axes = plt.subplots(K, K, figsize=(18.0, 18.0))
    for i in range(K):
        for j in range(K):
            ax = axes[i, j]
            if i == j:
                x = np.linspace(errs[:, i].min(), errs[:, i].max(), 300)
                ax.hist(
                    errs[:, i],
                    bins=40,
                    density=True,
                    alpha=0.65,
                    color="steelblue",
                    edgecolor="none",
                )
                ax.plot(
                    x, norm.pdf(x, mu[i], np.sqrt(cov[i, i])), color="#c0392b", lw=1.2
                )
                ax.set_title(rf"$s_{{{i}}}$", fontsize=9)
            elif i > j:
                ax.scatter(
                    errs[:, j],
                    errs[:, i],
                    s=1.5,
                    alpha=0.25,
                    color="steelblue",
                    rasterized=True,
                )
                ax.axhline(0, color="gray", lw=0.5, ls="--", alpha=0.5)
                ax.axvline(0, color="gray", lw=0.5, ls="--", alpha=0.5)
                xr = np.linspace(errs[:, j].min(), errs[:, j].max(), 80)
                yr = np.linspace(errs[:, i].min(), errs[:, i].max(), 80)
                Xg, Yg = np.meshgrid(xr, yr)
                rv = multivariate_normal(
                    mean=mu[[j, i]], cov=cov[np.ix_([j, i], [j, i])]
                )
                ax.contour(
                    Xg,
                    Yg,
                    rv.pdf(np.dstack((Xg, Yg))),
                    colors="#c0392b",
                    linewidths=0.8,
                    alpha=0.8,
                )
            else:
                r = corr[i, j]
                ax.text(
                    0.5,
                    0.5,
                    rf"${r:+.2f}$",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=9 + int(abs(r) * 7),
                    fontweight="bold",
                    color=plt.cm.RdBu_r((r + 1) / 2),
                )
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
            if i < K - 1:
                ax.set_xticklabels([])
            else:
                ax.tick_params(axis="x", labelsize=6, rotation=45)
                if j <= i:
                    ax.set_xlabel(rf"$s_{{{j}}}$", fontsize=9)
            if j > 0:
                ax.set_yticklabels([])
            else:
                ax.tick_params(axis="y", labelsize=6)
                if j <= i:
                    ax.set_ylabel(rf"$s_{{{i}}}$", fontsize=9)
            if i < j:
                ax.set_xticks([])
                ax.set_yticks([])
    fig.suptitle(
        rf"Encoder error corner plot --- noise $\sigma = {sigma:.2f}$",
        fontsize=13,
        y=1.01,
    )
    plt.tight_layout()
    path = style.save(
        fig,
        figures_dir(cfg) / f"encoder_error_cornerplot_noise{sigma:.2f}.pdf",
        tight=True,
        dpi=200 if cfg.problem.spatial_dim == 3 else RASTER_DPI,  # as the originals
    )
    plt.close(fig)
    return [path]
