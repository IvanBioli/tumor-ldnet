"""Case figures: marginal and joint posteriors of the parameters, Case A vs B.

* ``case_grid.pdf``: one marginal per parameter and case. HMC: ArviZ KDE with
  boundary correction (``bw="experimental"``), in log10 coordinates for
  log-normalized parameters. Laplace: exact pushforward of the Gaussian in
  the logit chart, ``theta = 2 sigmoid(z) - 1``, to physical units.
* ``case_joint_grid.pdf``: joint posterior as 50% and 90% highest-density
  contours (HMC: reflection-corrected 2D Gaussian KDE; Laplace: exact
  bivariate pushforward), with truth and MAP; optional magnified insets.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter
from scipy.stats import gaussian_kde, multivariate_normal

from ..data.normalization import denormalize_params, problem_dicts
from ..data.processed import load_split
from ..paths import figures_dir, target_dir
from . import style
from .forward_volume import _rc
from .style import C_HMC, LEGEND_PT, LINEWIDTH_IN

C_LAP = "#EDB120"
C_TRUTH = "black"
C_MAP = "red"
C_HATCH = "0.55"
HEADROOM = 1.15
X_MARGIN = 0.05
N_KDE = 512
N_KDE_2D = 160
HPD_MASSES = (0.5, 0.9)
FIGSIZE_GRID = (LINEWIDTH_IN, 4.8)
FIGSIZE_JOINT_GRID = (LINEWIDTH_IN, 2.9)
_GRID_ROWS = (("caseA", "Case A"), ("caseB", "Case B"))
_LEGEND_ORDER_GRID = ("truth", "map", "hmc", "laplace", "infeasible")
_COL_LEFT_IN = 0.525
_COL_WIDTH_IN = 2.363
_COL_GAP_IN = 0.412
ZOOM_SIZE = (0.38, 0.40)
ZOOM_MARGIN = 0.03
ZOOM_MAX_FRACTION = 0.4
PARAM_TEX = {"D": r"$D$", "k": r"$k$", "rho": r"$\rho$", "A": r"$A$"}


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #


def true_params(cfg, target, dicts):
    """True parameters (physical) of the case sample: from the figure data
    (``<target>_forward_volume.json``, so the released results suffice), else
    from the processed test split."""
    from ..io import read_json
    from ..paths import figure_data_dir

    path = figure_data_dir(cfg) / f"{target}_forward_volume.json"
    if path.exists():
        return np.asarray(read_json(path)["true_params"], dtype=float)
    truth = load_split(
        cfg,
        "test",
        grid=cfg.infer_grid,
        samples=[cfg.inversion.cases.sample],
        times=slice(0, 1),
    )
    return denormalize_params(np.asarray(truth["inp_parameters"]), *dicts).ravel()


def load_case(cfg, target, omega=None):
    import arviz as az

    dicts = problem_dicts(cfg.problem)
    names = list(cfg.problem.params)
    n_par = len(names)
    d = target_dir(cfg, target, omega)
    trace = az.from_netcdf(d / "nuts" / "posterior.nc")
    inp_norm = np.asarray(trace.posterior["inp_parameters"].values).reshape(-1, n_par)
    with np.load(d / "laplace.npz") as z:
        lap_mean, lap_sigma_full = z["laplace_mean"], z["Sigma_laplace"]
    off = lap_mean.shape[0] - n_par
    mu, cov = lap_mean[off:].astype(float), lap_sigma_full[off:, off:].astype(float)
    sigma = np.sqrt(np.diag(cov))
    x_map = 2.0 / (1.0 + np.exp(-mu)) - 1.0
    return {
        "case_label": target,
        "mcmc_inp_denorm": denormalize_params(inp_norm, *dicts),
        "true_params_phys": true_params(cfg, target, dicts),
        "map_params_phys": denormalize_params(x_map[None, :], *dicts).ravel(),
        "lap_mu": mu,
        "lap_sigma": sigma,
        "lap_cov": cov,
        "laplace_usable": bool(np.all(sigma < 20.0)),
    }


# --------------------------------------------------------------------------- #
# Densities
# --------------------------------------------------------------------------- #


def bounded_kde(samples, x_grid, lo, hi, bw="experimental", lognorm=False):
    from arviz.stats.density_utils import kde as az_kde

    samples = np.asarray(samples, dtype=float).ravel()
    samples = samples[np.isfinite(samples)]
    x = np.asarray(x_grid, dtype=float)
    if samples.size < 2 or np.ptp(samples) == 0:  # no spread (e.g. a stuck short chain)
        return np.zeros_like(x)
    if lognorm:
        samples = samples[(samples > lo) & (samples < hi)]
        if samples.size < 2 or np.ptp(samples) == 0:
            return np.zeros_like(x)
        grid_u, dens_u = az_kde(
            np.log10(samples),
            bound_correction=True,
            custom_lims=(float(np.log10(lo)), float(np.log10(hi))),
            bw=bw,
            grid_len=N_KDE,
        )
        y = np.interp(
            np.log10(x), np.asarray(grid_u), np.asarray(dens_u), left=0.0, right=0.0
        )
    else:
        grid, dens = az_kde(
            samples,
            bound_correction=True,
            custom_lims=(float(lo), float(hi)),
            bw=bw,
            grid_len=N_KDE,
        )
        y = np.interp(x, grid, dens, left=0.0, right=0.0)
    y[(x < lo) | (x > hi)] = 0.0
    return y


def _phys_to_unit(p, lo, hi, lognorm):
    p = np.asarray(p, dtype=float)
    if lognorm:
        return (np.log10(p) - np.log10(lo)) / (np.log10(hi) - np.log10(lo))
    return (p - lo) / (hi - lo)


def laplace_marginal(p_grid, mu, sigma, lo, hi, lognorm=False, eps=1e-12):
    """Density of ``p`` when ``z ~ N(mu, sigma^2)`` and ``p = denormalize(2 sigmoid(z) - 1)``."""
    p = np.asarray(p_grid, dtype=float)
    u = _phys_to_unit(p, lo, hi, lognorm)
    inside = (p > lo) & (p < hi) & (u > eps) & (u < 1.0 - eps)
    y = np.zeros_like(p)
    uu = u[inside]
    z = np.log(uu / (1.0 - uu))
    if lognorm:
        log_jac = (
            -np.log(uu) - np.log1p(-uu) - np.log(p[inside]) - np.log(np.log(hi / lo))
        )
    else:
        log_jac = -np.log(hi - lo) - np.log(uu) - np.log1p(-uu)
    y[inside] = np.exp(
        -0.5 * ((z - mu) / sigma) ** 2
        - np.log(sigma)
        - 0.5 * np.log(2.0 * np.pi)
        + log_jac
    )
    return y


def _axis_lim(p_min, p_max, margin=X_MARGIN, lognorm=False):
    if lognorm:
        ratio = p_max / p_min
        return (p_min / (ratio**margin), p_max * (ratio**margin))
    span = p_max - p_min
    return (p_min - margin * span, p_max + margin * span)


def shared_axes(cases, idx, p_min, p_max, lognorm=False):
    xlim = _axis_lim(p_min, p_max, lognorm=lognorm)
    x_grid = (
        np.logspace(np.log10(p_min), np.log10(p_max), N_KDE)
        if lognorm
        else np.linspace(*xlim, N_KDE)
    )
    curves, peaks = {}, {}
    for case in cases:
        y_hmc = bounded_kde(
            case["mcmc_inp_denorm"][:, idx], x_grid, p_min, p_max, lognorm=lognorm
        )
        if case["laplace_usable"]:
            y_lap = laplace_marginal(
                x_grid,
                case["lap_mu"][idx],
                case["lap_sigma"][idx],
                p_min,
                p_max,
                lognorm,
            )
            if lognorm:
                y_lap = y_lap * x_grid * np.log(10.0)
        else:
            y_lap = np.zeros_like(x_grid)
        curves[(case["case_label"], "hmc")] = y_hmc
        curves[(case["case_label"], "laplace")] = y_lap
        peaks[case["case_label"]] = float(max(y_hmc.max(), y_lap.max()))
    # Parameter limits stay shared. Each case gets its own density scale, so a
    # tight posterior does not flatten the other case onto the baseline.
    ylims = {
        label: (0.0, HEADROOM * peak if peak > 0.0 else 1.0)
        for label, peak in peaks.items()
    }
    return xlim, ylims, x_grid, curves


def hmc_joint_kde(
    samples, rho_min, rho_max, A_min, A_max, rho_grid, A_grid, lognorm=(False, False)
):
    """Reflection-corrected 2D KDE (Scott bandwidth on the samples, grid reflected across the box edges)."""

    def coords(p0, p1):
        return np.vstack(
            [np.log10(p0) if lognorm[0] else p0, np.log10(p1) if lognorm[1] else p1]
        )

    samples = np.asarray(samples, dtype=float)
    inside = (
        (samples[:, 0] > rho_min)
        & (samples[:, 0] < rho_max)
        & (samples[:, 1] > A_min)
        & (samples[:, 1] < A_max)
    )
    samples = samples[inside]
    if samples.shape[0] < 5 or np.any(np.ptp(samples, axis=0) == 0):
        return np.zeros((A_grid.size, rho_grid.size))
    kde = gaussian_kde(coords(samples[:, 0], samples[:, 1]), bw_method="scott")
    RHO, AG = np.meshgrid(rho_grid, A_grid)
    pts = coords(RHO.ravel(), AG.ravel())
    lo0, hi0 = (
        (np.log10(rho_min), np.log10(rho_max)) if lognorm[0] else (rho_min, rho_max)
    )
    lo1, hi1 = (np.log10(A_min), np.log10(A_max)) if lognorm[1] else (A_min, A_max)
    Z = kde(pts)
    Z = Z + kde(np.vstack([2 * lo0 - pts[0], pts[1]]))
    Z = Z + kde(np.vstack([2 * hi0 - pts[0], pts[1]]))
    Z = Z + kde(np.vstack([pts[0], 2 * lo1 - pts[1]]))
    Z = Z + kde(np.vstack([pts[0], 2 * hi1 - pts[1]]))
    Z = Z.reshape(RHO.shape)
    Z[(RHO < rho_min) | (RHO > rho_max) | (AG < A_min) | (AG > A_max)] = 0.0
    return Z


def laplace_joint_density(
    rho_grid,
    A_grid,
    mu_z,
    cov_z,
    rho_min,
    rho_max,
    A_min,
    A_max,
    lognorm=(False, False),
    eps=1e-12,
):
    RHO, AG = np.meshgrid(rho_grid, A_grid)
    u_rho = _phys_to_unit(RHO, rho_min, rho_max, lognorm[0])
    u_A = _phys_to_unit(AG, A_min, A_max, lognorm[1])
    inside = (
        (RHO > rho_min)
        & (RHO < rho_max)
        & (AG > A_min)
        & (AG < A_max)
        & (u_rho > eps)
        & (u_rho < 1.0 - eps)
        & (u_A > eps)
        & (u_A < 1.0 - eps)
    )
    Z = np.zeros_like(RHO)
    ur, ua = u_rho[inside], u_A[inside]
    z_rho, z_A = np.log(ur / (1.0 - ur)), np.log(ua / (1.0 - ua))
    if lognorm[0]:
        j0 = (
            -np.log(ur)
            - np.log1p(-ur)
            - np.log(RHO[inside])
            - np.log(np.log(rho_max / rho_min))
        )
    else:
        j0 = -np.log(rho_max - rho_min) - np.log(ur) - np.log1p(-ur)
    if lognorm[1]:
        j1 = (
            -np.log(ua)
            - np.log1p(-ua)
            - np.log(AG[inside])
            - np.log(np.log(A_max / A_min))
        )
    else:
        j1 = -np.log(A_max - A_min) - np.log(ua) - np.log1p(-ua)
    mvn = multivariate_normal(mean=mu_z, cov=cov_z, allow_singular=True)
    Z[inside] = np.exp(mvn.logpdf(np.column_stack([z_rho, z_A])) + j0 + j1)
    return Z


def _hpd_levels(Z, cell_area, mass_fracs=HPD_MASSES):
    flat = Z.ravel()
    areas = np.broadcast_to(cell_area, Z.shape).ravel()
    order = np.argsort(flat)[::-1]
    csum = np.cumsum(flat[order] * areas[order])
    csum = csum / (csum[-1] if csum[-1] > 0 else 1.0)
    levels = [
        float(flat[order[min(int(np.searchsorted(csum, m)), len(order) - 1)]])
        for m in mass_fracs
    ]
    return sorted(set(levels))


def _grid_cell_areas(x_grid, y_grid, lognorm=(False, False)):
    x = np.log10(x_grid) if lognorm[0] else x_grid
    y = np.log10(y_grid) if lognorm[1] else y_grid
    return np.outer(np.gradient(y), np.gradient(x))


def _axis_grid(lo, hi, lognorm, n=N_KDE_2D):
    return (
        np.logspace(np.log10(lo), np.log10(hi), n)
        if lognorm
        else np.linspace(lo, hi, n)
    )


def _joint_densities(case, bounds, rho_grid, A_grid, lognorm):
    rho_min, rho_max, A_min, A_max = bounds
    cell_area = _grid_cell_areas(rho_grid, A_grid, lognorm=lognorm)
    RHO, AG = np.meshgrid(rho_grid, A_grid)
    Z_hmc = hmc_joint_kde(
        case["mcmc_inp_denorm"][:, [0, 1]],
        rho_min,
        rho_max,
        A_min,
        A_max,
        rho_grid,
        A_grid,
        lognorm=lognorm,
    )
    Z_lap = None
    if case["laplace_usable"]:
        Z_lap = laplace_joint_density(
            rho_grid,
            A_grid,
            case["lap_mu"],
            case["lap_cov"],
            rho_min,
            rho_max,
            A_min,
            A_max,
            lognorm=lognorm,
        )
        if lognorm[0]:
            Z_lap = Z_lap * RHO * np.log(10.0)
        if lognorm[1]:
            Z_lap = Z_lap * AG * np.log(10.0)
    return RHO, AG, Z_hmc, Z_lap, cell_area


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #


def _infeasible_handle():
    return Patch(
        facecolor="none",
        hatch="////",
        edgecolor=C_HATCH,
        linewidth=0.0,
        label="Infeasible",
    )


def _draw_marginal(
    ax, case, pname, idx, p_min, p_max, xlim, ylim, x_grid, curves, lognorm=False
):
    y_m = curves[(case["case_label"], "hmc")]
    y_l = curves[(case["case_label"], "laplace")]
    for x0, x1 in ((xlim[0], p_min), (p_max, xlim[1])):
        if x1 > x0 and x0 > 0:
            ax.axvspan(
                x0,
                x1,
                facecolor="none",
                hatch="////",
                edgecolor=C_HATCH,
                linewidth=0.0,
                zorder=0,
            )
    for xb in (p_min, p_max):
        ax.axvline(xb, color="0.35", lw=0.7, zorder=1)
    ax.fill_between(x_grid, y_m, color=C_HMC, alpha=0.20, linewidth=0, zorder=2)
    (h_hmc,) = ax.plot(x_grid, y_m, color=C_HMC, lw=1.5, label="HMC", zorder=4)
    if float(np.max(y_l)) > 0.0:
        (h_lap,) = ax.plot(
            x_grid,
            y_l,
            color=C_LAP,
            lw=1.4,
            ls=(0, (4.5, 2.0)),
            label="Laplace",
            zorder=5,
        )
    else:
        h_lap = Line2D(
            [], [], color=C_LAP, lw=1.4, ls=(0, (4.5, 2.0)), label="Laplace (n/a)"
        )
    h_true = ax.axvline(
        float(case["true_params_phys"][idx]),
        color=C_TRUTH,
        ls=(0, (5, 1.6, 1, 1.6)),
        lw=1.1,
        label="Truth",
        zorder=3,
    )
    h_map = ax.axvline(
        float(case["map_params_phys"][idx]),
        color=C_MAP,
        ls="-",
        lw=1.1,
        label="MAP",
        zorder=3,
    )
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.margins(y=0)
    ax.set_xlabel(PARAM_TEX.get(pname, pname))
    ax.set_ylabel("Density")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    if lognorm:
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=6))
        ax.xaxis.set_minor_formatter(NullFormatter())
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.tick_params(pad=2)
    return {
        "hmc": h_hmc,
        "laplace": h_lap,
        "truth": h_true,
        "map": h_map,
        "infeasible": _infeasible_handle(),
    }


def _case_column_axes(n_rows, height, bottom, top, hspace):
    fig = plt.figure(figsize=(LINEWIDTH_IN, height), layout="none")
    gs = fig.add_gridspec(
        n_rows,
        2,
        left=_COL_LEFT_IN / LINEWIDTH_IN,
        right=(_COL_LEFT_IN + 2 * _COL_WIDTH_IN + _COL_GAP_IN) / LINEWIDTH_IN,
        bottom=bottom,
        top=top,
        wspace=_COL_GAP_IN / _COL_WIDTH_IN,
        hspace=hspace,
    )
    return fig, [[fig.add_subplot(gs[r, c]) for c in range(2)] for r in range(n_rows)]


def _contour_joint(ax, RHO, AG, Z_hmc, Z_lap, cell_area, lw_scale=1.0):
    if Z_lap is not None and np.isfinite(Z_lap).any() and np.nanmax(Z_lap) > 0:
        levels = _hpd_levels(np.nan_to_num(Z_lap, nan=0.0), cell_area)
        if levels:
            ax.contour(
                RHO,
                AG,
                np.nan_to_num(Z_lap, nan=0.0),
                levels=levels,
                colors=[C_LAP],
                linewidths=1.2 * lw_scale,
                linestyles=[(0, (4.5, 2.0))],
                zorder=2,
            )
    if np.nanmax(Z_hmc) > 0:
        ax.contour(
            RHO,
            AG,
            Z_hmc,
            levels=_hpd_levels(Z_hmc, cell_area),
            colors=[C_HMC],
            linewidths=1.3 * lw_scale,
            zorder=3,
        )


def _joint_markers(ax, case, scale=1.0):
    h_true = ax.scatter(
        case["true_params_phys"][0],
        case["true_params_phys"][1],
        color=C_TRUTH,
        marker="*",
        s=90 * scale,
        zorder=5,
        label="Truth",
    )
    h_map = ax.scatter(
        case["map_params_phys"][0],
        case["map_params_phys"][1],
        color=C_MAP,
        marker="D",
        s=32 * scale,
        zorder=5,
        label="MAP",
    )
    return h_true, h_map


def _zoom_window(case, bounds, lognorm, mass=0.99, pad=0.15):
    rho_min, rho_max, A_min, A_max = bounds
    samples = np.asarray(case["mcmc_inp_denorm"][:, [0, 1]], dtype=float)
    tail = 0.5 * (1.0 - mass)
    lims = []
    for i, (lo_b, hi_b) in enumerate(((rho_min, rho_max), (A_min, A_max))):
        vals = list(np.quantile(samples[:, i], [tail, 1.0 - tail]))
        vals += [case["true_params_phys"][i], case["map_params_phys"][i]]
        to = np.log10 if lognorm[i] else (lambda v: v)
        back = (lambda v: 10.0**v) if lognorm[i] else (lambda v: v)
        lo, hi = to(min(vals)), to(max(vals))
        span = max(hi - lo, 1e-12)
        lims.append(
            (max(back(lo - pad * span), lo_b), min(back(hi + pad * span), hi_b))
        )
    return lims


def _axis_fraction(v, lim, log):
    lo, hi = lim
    if log:
        return (np.log10(v) - np.log10(lo)) / (np.log10(hi) - np.log10(lo))
    return (v - lo) / (hi - lo)


def _rects_overlap(a, b, pad=0.02):
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    return not (
        ax0 + aw + pad <= bx0
        or bx0 + bw + pad <= ax0
        or ay0 + ah + pad <= by0
        or by0 + bh + pad <= ay0
    )


def _inset_rect(xlim, ylim, src_xlim, src_ylim, lognorm):
    """Corner for the joint inset, upper left unless that covers the posterior."""
    sx = sorted(_axis_fraction(v, xlim, lognorm[0]) for v in src_xlim)
    sy = sorted(_axis_fraction(v, ylim, lognorm[1]) for v in src_ylim)
    src = (sx[0], sy[0], sx[1] - sx[0], sy[1] - sy[0])
    w, h = ZOOM_SIZE
    m = ZOOM_MARGIN
    corners = (
        (m, 1.0 - m - h, w, h),
        (1.0 - m - w, 1.0 - m - h, w, h),
        (m, m, w, h),
        (1.0 - m - w, m, w, h),
    )
    for rect in corners:
        if not _rects_overlap(rect, src):
            return rect
    return min(corners, key=lambda rect: _overlap_area(rect, src))


def _overlap_area(a, b):
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    dx = min(ax0 + aw, bx0 + bw) - max(ax0, bx0)
    dy = min(ay0 + ah, by0 + bh) - max(ay0, by0)
    if dx <= 0.0 or dy <= 0.0:
        return 0.0
    return dx * dy


def _draw_joint_zoom(ax, case, bounds, lognorm):
    (r0, r1), (a0, a1) = _zoom_window(case, bounds, lognorm)
    rho_min, rho_max, A_min, A_max = bounds
    spans = []
    for (lo, hi), (blo, bhi), log in (
        ((r0, r1), (rho_min, rho_max), lognorm[0]),
        ((a0, a1), (A_min, A_max), lognorm[1]),
    ):
        f = np.log10 if log else (lambda v: v)
        spans.append((f(hi) - f(lo)) / (f(bhi) - f(blo)))
    if max(spans) > ZOOM_MAX_FRACTION:
        return
    RHO, AG, Z_hmc, Z_lap, cell_area = _joint_densities(
        case,
        bounds,
        _axis_grid(r0, r1, lognorm[0]),
        _axis_grid(a0, a1, lognorm[1]),
        lognorm,
    )
    axins = ax.inset_axes(
        _inset_rect(ax.get_xlim(), ax.get_ylim(), (r0, r1), (a0, a1), lognorm)
    )
    axins.set_facecolor("white")
    axins.set_zorder(6)
    _contour_joint(axins, RHO, AG, Z_hmc, Z_lap, cell_area, lw_scale=0.8)
    _joint_markers(axins, case, scale=0.6)
    axins.set_xlim(r0, r1)
    axins.set_ylim(a0, a1)
    if lognorm[0]:
        axins.set_xscale("log")
    else:
        axins.xaxis.set_major_locator(MaxNLocator(nbins=3))
    if lognorm[1]:
        axins.set_yscale("log")
    else:
        axins.yaxis.set_major_locator(MaxNLocator(nbins=3))
    axins.tick_params(labelsize=6.5, pad=1, length=2)
    plt.setp(
        axins.get_xticklabels() + axins.get_yticklabels(),
        bbox=dict(facecolor="white", edgecolor="none", pad=0.4),
    )
    ax.indicate_inset_zoom(axins, edgecolor="0.35", linewidth=0.6, alpha=0.9)


def _draw_joint(
    ax, case, names, rho_min, rho_max, A_min, A_max, rho_lim, A_lim, lognorm, zoom
):
    RHO, AG, Z_hmc, Z_lap, cell_area = _joint_densities(
        case,
        (rho_min, rho_max, A_min, A_max),
        _axis_grid(rho_min, rho_max, lognorm[0]),
        _axis_grid(A_min, A_max, lognorm[1]),
        lognorm,
    )
    x0, x1 = rho_lim
    y0, y1 = A_lim
    for bx, by, bw, bh in (
        (x0, y0, rho_min - x0, y1 - y0),
        (rho_max, y0, x1 - rho_max, y1 - y0),
        (rho_min, y0, rho_max - rho_min, A_min - y0),
        (rho_min, A_max, rho_max - rho_min, y1 - A_max),
    ):
        if bw > 0 and bh > 0 and bx > 0 and by > 0:
            ax.add_patch(
                Rectangle(
                    (bx, by),
                    bw,
                    bh,
                    facecolor="none",
                    hatch="////",
                    edgecolor=C_HATCH,
                    linewidth=0.0,
                    zorder=0,
                )
            )
    ax.plot(
        [rho_min, rho_max, rho_max, rho_min, rho_min],
        [A_min, A_min, A_max, A_max, A_min],
        color="0.35",
        lw=0.7,
        zorder=1,
    )
    _contour_joint(ax, RHO, AG, Z_hmc, Z_lap, cell_area)
    h_true, h_map = _joint_markers(ax, case)
    ax.set_xlim(*rho_lim)
    ax.set_ylim(*A_lim)
    ax.set_xlabel(PARAM_TEX.get(names[0], names[0]))
    ax.set_ylabel(PARAM_TEX.get(names[1], names[1]))
    for axis, log, setter in (
        (ax.xaxis, lognorm[0], ax.set_xscale),
        (ax.yaxis, lognorm[1], ax.set_yscale),
    ):
        if log:
            setter("log")
            axis.set_major_locator(LogLocator(base=10, numticks=6))
            axis.set_minor_formatter(NullFormatter())
        else:
            axis.set_major_locator(MaxNLocator(nbins=5))
    ax.tick_params(pad=2)
    if zoom:
        _draw_joint_zoom(ax, case, (rho_min, rho_max, A_min, A_max), lognorm)
    h_lap = Line2D(
        [0],
        [0],
        color=C_LAP,
        lw=1.4,
        ls=(0, (4.5, 2.0)),
        label="Laplace" if Z_lap is not None else "Laplace (n/a)",
    )
    return {
        "hmc": Line2D([0], [0], color=C_HMC, lw=1.5, label="HMC"),
        "laplace": h_lap,
        "truth": h_true,
        "map": h_map,
        "infeasible": _infeasible_handle(),
    }


def render(cfg, omega=None):
    names = list(cfg.problem.params)
    bounds = {n: (float(r.min), float(r.max)) for n, r in cfg.problem.params.items()}
    logs = {n: bool(r.log) for n, r in cfg.problem.params.items()}
    cases = {t: load_case(cfg, t, omega) for t in ("caseA", "caseB")}
    shared = {}
    for idx, n in enumerate(names):
        xlim, ylims, x_grid, curves = shared_axes(
            list(cases.values()), idx, *bounds[n], lognorm=logs[n]
        )
        shared[n] = (xlim, ylims, x_grid, curves)
    paths = []
    with plt.rc_context(_rc()):
        fig, axes = _case_column_axes(
            2, FIGSIZE_GRID[1], bottom=0.20, top=0.92, hspace=0.42
        )
        handles = None
        for col, (tag, title) in enumerate(_GRID_ROWS):
            for row, (n, idx) in enumerate(((names[1], 1), (names[0], 0))):
                ax = axes[row][col]
                xlim, ylims, x_grid, curves = shared[n]
                h = _draw_marginal(
                    ax,
                    cases[tag],
                    n,
                    idx,
                    *bounds[n],
                    xlim,
                    ylims[tag],
                    x_grid,
                    curves,
                    logs[n],
                )
                handles = handles or h
                if row == 0:
                    ax.set_title(title, fontsize=10)
                if col != 0:
                    ax.set_ylabel("")
        fig.legend(
            handles=[handles[k] for k in _LEGEND_ORDER_GRID],
            loc="lower center",
            bbox_to_anchor=(0.5, 0.01),
            bbox_transform=fig.transFigure,
            ncol=3,
            frameon=False,
            fontsize=LEGEND_PT,
        )
        paths.append(style.save(fig, figures_dir(cfg) / "case_grid.pdf"))
        plt.close(fig)

        lognorm = (logs[names[0]], logs[names[1]])
        rho_lim = _axis_lim(*bounds[names[0]], lognorm=lognorm[0])
        A_lim = _axis_lim(*bounds[names[1]], lognorm=lognorm[1])
        fig, axes_grid = _case_column_axes(
            1, FIGSIZE_JOINT_GRID[1], bottom=0.30, top=0.88, hspace=0.0
        )
        handles = None
        for col, (ax, (tag, title)) in enumerate(zip(axes_grid[0], _GRID_ROWS)):
            h = _draw_joint(
                ax,
                cases[tag],
                names,
                *bounds[names[0]],
                *bounds[names[1]],
                rho_lim,
                A_lim,
                lognorm,
                cfg.figures.zoom_insets,
            )
            handles = handles or h
            ax.set_title(title)
            if col != 0:
                ax.set_ylabel("")
        fig.legend(
            handles=[handles[k] for k in _LEGEND_ORDER_GRID],
            loc="lower center",
            bbox_to_anchor=(0.5, 0.02),
            bbox_transform=fig.transFigure,
            ncol=3,
            frameon=False,
            fontsize=LEGEND_PT,
        )
        paths.append(style.save(fig, figures_dir(cfg) / "case_joint_grid.pdf"))
        plt.close(fig)
    return paths


def map_summary(cfg, omega=None) -> pd.DataFrame:
    """MAP, truth and posterior means and standard deviations (physical units)."""
    rows = []
    for tag in ("caseA", "caseB"):
        c = load_case(cfg, tag, omega)
        for i, n in enumerate(cfg.problem.params):
            rows.append(
                {
                    "case": tag,
                    "param": n,
                    "truth": c["true_params_phys"][i],
                    "map": c["map_params_phys"][i],
                    "hmc_mean": float(np.mean(c["mcmc_inp_denorm"][:, i])),
                    "hmc_std": float(np.std(c["mcmc_inp_denorm"][:, i])),
                }
            )
    return pd.DataFrame(rows)
